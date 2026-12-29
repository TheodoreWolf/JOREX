"""Spatially partitioned BSR assembly and distributed Fourier family solves.

The manual mesh axis owns test rows during assembly and complete mode
families during factorization. A family sees the full spatial graph, but
only its own principal blocks. Krylov vectors are replicated.
"""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import dissection, radial, schwarz
from .device_assembly import _chunk_schedule
from .linear import _krylov_mv, _KrylovResult, _matvec

AXIS = "jorex"


class SpatialShard(NamedTuple):
    """All array leaves are split along the leading dimension."""

    elements: jax.Array
    blocks: tuple
    rows: tuple
    penalties: tuple
    cols: jax.Array
    gather: jax.Array
    transpose: tuple


def _transpose_plan(layout, offsets, nb):
    """The element graph is symmetric. Only interface blocks must change owner."""
    ranks = len(offsets) - 1
    i = np.repeat(np.arange(len(layout.indptr) - 1), np.diff(layout.indptr))
    other = np.lexsort((i, layout.cols))
    if not np.array_equal(i, layout.cols[other]):
        raise ValueError("Expected a structurally symmetric mesh graph")
    owners = np.repeat(np.arange(ranks), np.diff(offsets))
    cross = owners != owners[other]
    edges = owners[cross] * ranks + owners[other[cross]]
    capacity = np.bincount(edges).max(initial=0)
    send = np.zeros((ranks * ranks, capacity), np.int32)
    receive = np.full_like(send, nb)
    local = np.full((ranks, nb), nb, np.int32)
    for rank in range(ranks):
        start, stop = offsets[rank : rank + 2]
        block = other[start:stop]
        owner = owners[block]
        local[rank, : len(block)] = np.where(owner == rank, block - start, nb)
        for peer in np.unique(owner):
            if peer != rank:
                idx = np.flatnonzero(owner == peer)
                send[rank * ranks + peer, : len(idx)] = idx
                receive[peer * ranks + rank, : len(idx)] = block[idx] - offsets[peer]
    return local.ravel(), send, receive


def _transpose(data, plan):
    local, send, receive = plan
    result = jnp.take(data, local, axis=0, mode="fill", fill_value=0.0)
    if send.shape[1]:
        halo = jax.lax.all_to_all(data[send], AXIS, split_axis=0, concat_axis=0)
        result = result.at[receive].set(halo, mode="drop")
    return result.swapaxes(-1, -2)


@dataclass(frozen=True)
class Exchange:
    ids: np.ndarray  # [rank, families, padded field and Fourier indices]
    weights: np.ndarray
    unpad: np.ndarray  # global BSR index -> padded rank-major block index
    diagonal: np.ndarray
    elements: tuple[int, ...]

    def communication(self, local_blocks, local_rows, width):
        """One-way peer payload per device, excluding local copies and protocol overhead."""
        ranks, count, m = self.ids.shape
        peers = 8 * (ranks - 1)
        return {
            "family_exchange_bytes_per_factorization": peers * count * local_blocks * m**2,
            "row_gather_bytes_per_matvec": peers * local_rows * width,
            "family_gather_bytes_per_application": peers * count * len(self.diagonal) * m,
        }


def partition(layout, groups, ranks, batch_size):
    """Partition contiguous test rows. Duplicate only incident elements at interfaces."""
    n = len(layout.indptr) - 1
    if ranks > min(n, len(groups.slots)):
        raise ValueError("Need at least one row and one mode family per device")
    # Split along BSR rows so interface entries retain their serial addition
    # order, including coincident vertices at a collapsed magnetic axis.
    limits = np.linspace(0, n, ranks + 1, dtype=np.int32)
    offsets = layout.indptr[limits]
    nr = int(np.diff(limits).max())
    nb = int(np.diff(offsets).max())
    owners = np.searchsorted(limits[1:], layout.ids, side="right")
    elements = [np.flatnonzero((owners == i).any(axis=1)) for i in range(ranks)]
    counts = tuple(map(len, elements))
    size = (max(counts) + batch_size - 1) // batch_size * batch_size
    # Padding repeats a valid element but contributes no rows or blocks.
    elem = np.zeros((ranks, size), np.int32)
    slots = np.full((ranks, size, 16, 16), nb, np.int32)
    ids = np.full((ranks, size, 16), nr, np.int32)
    cols = np.zeros((ranks, nb), np.int32)
    unpad = np.empty(len(layout.cols), np.int32)
    row_counts = np.diff(layout.indptr)
    gather = np.full((ranks, nr, row_counts.max()), nb, np.int32)
    diag, field, value = layout.penalties
    penalty_rank = np.searchsorted(offsets[1:], diag, side="right")
    length = np.bincount(penalty_rank, minlength=ranks).max()
    penalty_idx = np.full((ranks, length), nb, np.int32)
    fields = np.zeros_like(penalty_idx)
    penalties = np.zeros((ranks, length))
    for rank, selected in enumerate(elements):
        lo, hi = limits[rank : rank + 2]
        start, stop = offsets[rank : rank + 2]
        k = len(selected)
        elem[rank, :k] = selected
        owned = owners[selected] == rank
        slots[rank, :k] = np.where(owned[..., None], layout.slots[selected] - start, nb)
        ids[rank, :k] = np.where(owned, layout.ids[selected] - lo, nr)
        cols[rank, : stop - start] = layout.cols[start:stop]
        unpad[start:stop] = rank * nb + np.arange(stop - start)
        j = np.arange(gather.shape[-1])
        gather[rank, : hi - lo] = np.where(
            j < row_counts[lo:hi, None], layout.indptr[lo:hi, None] - start + j, nb
        )
        p = penalty_rank == rank
        k = int(p.sum())
        penalty_idx[rank, :k] = diag[p] - start
        fields[rank, :k] = field[p]
        penalties[rank, :k] = value[p]

    shard = SpatialShard(
        elem.ravel(),
        _chunk_schedule(slots.reshape(-1, 16, 16), batch_size, nb),
        _chunk_schedule(ids.reshape(-1, 16), batch_size, nr),
        (penalty_idx.ravel(), fields.ravel(), penalties.ravel()),
        cols.ravel(),
        gather.reshape(-1, gather.shape[-1]),
        _transpose_plan(layout, offsets, nb),
    )
    families = [g for batch, _ in groups.batches() for g in batch]
    weights = np.concatenate([w for _, w in groups.batches()])
    count = (len(families) + ranks - 1) // ranks
    field = np.arange(0, layout.width, groups.n_tor)
    m = max(map(len, families)) * len(field)
    selectors = np.full((ranks, count, m), layout.width, np.int32)
    scales = np.zeros((ranks, count))
    for rank, assigned in enumerate(np.array_split(np.arange(len(families)), ranks)):
        for j, i in enumerate(assigned):
            indices = (field[:, None] + families[i]).ravel()
            selectors[rank, j, : len(indices)] = indices
            scales[rank, j] = weights[i]
    exchange = Exchange(
        selectors,
        scales,
        unpad,
        layout.diagonal.astype(np.int32),
        counts,
    )
    # Record the positions of non-padding output rows in rank-major order.
    rows = np.concatenate([i * nr + np.arange(k) for i, k in enumerate(np.diff(limits))])
    return shard, exchange, rows.astype(np.int32)


def gather_rows(x, rows):
    """Restore global row order for the load and matrix-vector products."""
    return jax.lax.all_gather(x, AXIS, tiled=True, to="invarying")[rows]


def _redistribute(data, exchange):
    """Send principal blocks directly to their owner, discarding off-family entries."""
    width = data.shape[-1]
    ids = jnp.asarray(exchange.ids)
    ranks, count, m = ids.shape

    def select(idx):
        # Omitted slots are an uncoupled identity system with zero load.
        i = jnp.minimum(idx, width - 1)
        valid = idx < width
        return jnp.where(valid[:, None] & valid, data[:, i[:, None], i], 0.0)

    selected = jax.vmap(jax.vmap(select))(ids)
    received = jax.lax.all_to_all(selected, AXIS, split_axis=0, concat_axis=2, tiled=True)
    blocks = received.reshape(count, ranks * len(data), m, m)[:, exchange.unpad]
    rank = jax.lax.axis_index(AXIS)
    local = ids[rank]
    j = jnp.arange(m)
    blocks = blocks.at[:, exchange.diagonal[:, None], j, j].add(
        (local == width)[:, None, :].astype(data.dtype)
    )
    return blocks, local, jnp.asarray(exchange.weights)[rank]


def _factor(blocks, plan, groups):
    """Reuse JOREX's spatial solvers independently within each owned family."""
    if isinstance(plan, schwarz.Subdomains):
        return jax.vmap(partial(schwarz.factor, plan))(blocks)
    if isinstance(plan, dissection.Dissection):
        return blocks, jax.vmap(partial(dissection.factor, plan))(blocks)
    ordered = isinstance(plan, radial.GraphSlots)
    rings = plan.rings if ordered else plan
    cache = rings.gpu if groups.cache_inverse is None else groups.cache_inverse
    return jax.vmap(
        lambda b: radial._factor_rings(
            b,
            jnp.arange(b.shape[-1])[None, :],
            rings,
            transpose=False,
            cache_inverse=cache and not ordered and not groups.direct,
            previous=None,
            refresh=None,
        )
    )(blocks)


def _apply(plan, factors, b):
    if isinstance(plan, schwarz.Subdomains):
        return jax.vmap(partial(schwarz.apply, plan.restriction))(factors, b)
    if isinstance(plan, dissection.Dissection):
        return jax.vmap(partial(dissection.apply, plan))(*factors, b)
    rings = plan.rings if isinstance(plan, radial.GraphSlots) else plan
    return jax.vmap(lambda fac, rhs: radial._apply_rings(rings, fac, rhs[None])[0])(factors, b)


def _iterate(data, rhs, shard, rows, exchange, plan, groups, **options):
    """Run the original per-harmonic residual verification on replicated vectors."""
    width = data.shape[-1]
    operator = data, shard.cols, shard.gather
    blocks, local, weights = _redistribute(data, exchange)
    factors = radial.FamilyFactors(groups, _factor(blocks, plan, groups), None, None)
    ordered = isinstance(plan, radial.GraphSlots)
    active = np.flatnonzero(exchange.ids.ravel() != width)
    positions = exchange.ids.ravel()[active]

    def precondition(factors, vector):
        v = vector.reshape(-1, width)
        if ordered:
            v = v[plan.order]
        b = jnp.take(v, local, axis=1, mode="fill", fill_value=0.0)
        b = b.swapaxes(0, 1).reshape(len(local), -1)
        x = _apply(plan, factors.batches, b)
        x = x.reshape(len(local), len(v), -1) * weights[:, None, None]
        x = jax.lax.all_gather(x, AXIS, tiled=True, to="invarying")
        x = x.swapaxes(0, 1).reshape(len(v), -1)[:, active]
        if len(positions) == width:
            x = x[:, np.argsort(positions)]
        else:
            x = radial._sum_overlaps(x, positions)
        return (x[plan.inverse] if ordered else x).ravel()

    def matvec(x):
        return gather_rows(_matvec(operator, x).reshape(-1, width), rows).ravel()

    def sizes(x):
        peaks = jnp.pad(jnp.max(jnp.abs(data), axis=2), ((0, 1), (0, 0)))
        maximum = jnp.max(peaks[shard.gather], axis=1)
        terms = _matvec((jnp.abs(data), *operator[1:]), jnp.abs(x)).reshape(-1, width)
        return tuple(gather_rows(a, rows).ravel() for a in (maximum, terms))

    return _krylov_mv(matvec, factors, rhs, sizes, precondition=precondition, **options)


def solve(data, rhs, shard, rows, exchange, plan, groups, **options):
    """Implicit derivatives through the sharded solve, including its matrix entries."""
    constant = jax.lax.stop_gradient(data)

    def matvec(x):
        product = _matvec((data, shard.cols, shard.gather), x)
        return gather_rows(product.reshape(-1, data.shape[-1]), rows).ravel()

    def run(a, b):
        result = _iterate(a, b, shard, rows, exchange, plan, groups, **options)
        return jnp.where(result.status == 0, result.x, jnp.nan), result[1:]

    def backward(_, b):
        peak = jnp.max(jnp.abs(b))
        scale = jnp.where((peak > 0) & jnp.isfinite(peak), peak, 1.0)
        x, info = run(_transpose(constant, shard.transpose), b / scale)
        return jnp.where(peak == 0, jnp.zeros_like(b), x * scale), info

    x, info = jax.lax.custom_linear_solve(
        matvec, rhs, solve=lambda _, b: run(constant, b), transpose_solve=backward, has_aux=True
    )
    return _KrylovResult(x, *info)
