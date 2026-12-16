"""Mode-family LU on natural rings, reordered bands or a separator tree."""

from dataclasses import dataclass, replace
from functools import partial
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ..core.layout import VALID_FIELD_COUNTS
from . import dissection


def harmonic_counts(width):
    """Possible numbers of real Fourier slots for a field-block width."""
    counts = tuple(width // n for n in VALID_FIELD_COUNTS if width % n == 0 and (width // n) % 2)
    if not counts:
        raise ValueError("Expected six to ten fields times an odd number of harmonics")
    return counts


def block_harmonics(width, mode_families=None):
    """Distinguish e.g. 7 fields × 9 slots and 9 fields × 7 slots."""
    counts = harmonic_counts(width)
    if len(counts) == 1:
        return counts[0]
    if mode_families is None:
        raise ValueError("Ambiguous field block width. Specify mode_families for this spectrum")
    n_tor = mode_families.n_tor
    if n_tor not in counts:
        raise ValueError("Mode families do not match the field block width")
    return n_tor


@jax.tree_util.register_static
@dataclass(frozen=True)
class ModeFamilies:
    """Principal subsolves on zero-based Fourier slots, combined additively.

    For example, ((0, 1, 2), (0, 3, 4)) includes the mean in both solves.
    Weights multiply the whole solution of each family before summation.

    For Krylov solves on natural rings, cache_inverse=None caches equilibrated
    diagonal block inverses on GPUs and keeps pivoted LU factors elsewhere.
    Inversion trades extra work at refresh for much faster repeated applications.
    Set cache_inverse=False to keep LU if an ill-conditioned block is sensitive
    to rounding, or True to request the same cache on CPU. Direct solves always
    use pivoted LU.
    """

    slots: tuple[tuple[int, ...], ...]
    weights: tuple[float, ...] = ()
    direct: bool = False
    leaf_size: int | None = None
    cache_inverse: bool | None = None

    def __post_init__(self):
        groups = tuple(tuple(g) for g in self.slots)
        weights = tuple(self.weights) or (1.0,) * len(groups)
        if not groups or any(not g or len(set(g)) != len(g) for g in groups):
            raise ValueError("Expected nonempty families with distinct slots within each family")
        if any(
            isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for g in groups for i in g
        ):
            raise ValueError("Fourier slots must be nonnegative integers")
        if len(weights) != len(groups) or any(
            isinstance(w, bool) or not isinstance(w, Real) or not np.isfinite(w) or w <= 0
            for w in weights
        ):
            raise ValueError("Expected a finite positive weight for each family")
        if not isinstance(self.direct, bool):
            raise TypeError("direct must be a boolean")
        if self.cache_inverse is not None and not isinstance(self.cache_inverse, bool):
            raise TypeError("cache_inverse must be a boolean or None")
        if self.leaf_size is not None and (
            isinstance(self.leaf_size, bool)
            or not isinstance(self.leaf_size, Integral)
            or self.leaf_size < 1
        ):
            raise ValueError("Expected a positive integer dissection leaf size")
        if self.direct and weights != (1.0,):
            raise ValueError("A direct solve requires one unit-weight family")
        object.__setattr__(self, "slots", groups)
        object.__setattr__(self, "weights", weights)

    @classmethod
    def default(cls, n_tor, *, cache_inverse=None):
        """One mean solve, then one coupled cosine/sine solve per mode."""
        if n_tor < 1 or n_tor % 2 != 1:
            raise ValueError("n_tor must be positive and odd")
        groups = ((0,),) + tuple((i, i + 1) for i in range(1, n_tor, 2))
        return cls(groups, cache_inverse=cache_inverse)

    @classmethod
    def coupled(cls, n_tor):
        """Solve all modes together by block LU, without a Krylov iteration."""
        if n_tor < 1 or n_tor % 2 != 1:
            raise ValueError("n_tor must be positive and odd")
        return cls((tuple(range(n_tor)),), direct=True)

    def with_dissection(self, leaf_size=64):
        """Select nested dissection with a target leaf size in field-block rows."""
        return replace(self, leaf_size=leaf_size)

    @property
    def n_tor(self):
        return max(max(group) for group in self.slots) + 1

    def validate(self, n_tor):
        if {i for group in self.slots for i in group} != set(range(n_tor)):
            raise ValueError(f"Mode families must cover exactly the Fourier slots 0..{n_tor - 1}")

    def batches(self):
        """Group equal sizes so the compiled graph does not grow per mode."""
        for size in sorted({len(group) for group in self.slots}):
            ids = [i for i, group in enumerate(self.slots) if len(group) == size]
            yield (
                np.array([self.slots[i] for i in ids], np.int32),
                np.array([self.weights[i] for i in ids], np.float64),
            )


class GraphSlots(NamedTuple):
    scatter: tuple
    order: np.ndarray
    inverse: np.ndarray


class _GpuRingSlots(NamedTuple):
    """Carry the host's GPU plan as static pytree structure through jit and vmap."""

    band: np.ndarray
    ring: np.ndarray
    row: np.ndarray
    column: np.ndarray


class FamilyFactors(NamedTuple):
    groups: ModeFamilies
    batches: tuple
    order: jax.Array | None
    inverse: jax.Array | None
    plan: dissection.Dissection | None = None


def _graph_order(matrix, rows, cols):
    """Use the narrower of the native and reverse Cuthill-McKee orderings.

    Only connectivity is inspected on the host, once per solver session.
    Grouping consecutive rows by the half-bandwidth gives an exact block
    tridiagonal representation. The factorization still runs on device.
    """
    n = len(matrix.indptr) - 1
    graph = csr_matrix((np.ones(len(cols), np.int8), cols, matrix.indptr), shape=(n, n))
    order = reverse_cuthill_mckee(graph.maximum(graph.T), symmetric_mode=True)
    inverse = np.empty(n, np.int32)
    inverse[order] = np.arange(n)
    native = int(np.max(np.abs(rows - cols)))
    reordered = int(np.max(np.abs(inverse[rows] - inverse[cols])))
    if native <= reordered:
        order = inverse = np.arange(n, dtype=np.int32)
    return order, inverse, max(1, min(native, reordered))


def partition(matrix, ring_blocks=None, *, mode_families=None):
    """Plan the separator tree, natural rings or a reordering into adjacent bands."""
    n = len(matrix.indptr) - 1
    if mode_families is None:
        harmonic_counts(matrix.blocksize[0])
    else:
        block_harmonics(matrix.blocksize[0], mode_families)
    if n < 1 or matrix.blocksize[0] != matrix.blocksize[1]:
        raise ValueError("Expected square field blocks and a valid ring size")
    if mode_families is not None and mode_families.leaf_size is not None:
        plan = dissection.dissect(matrix, mode_families.leaf_size)
        return len(plan.levels), 0, plan
    i = np.repeat(np.arange(n, dtype=np.int32), np.diff(matrix.indptr))
    j = matrix.indices
    order = None
    if ring_blocks is None:
        order, inverse, ring_blocks = _graph_order(matrix, i, j)
        i, j = inverse[i], inverse[j]
    elif (
        not isinstance(ring_blocks, Integral)
        or isinstance(ring_blocks, bool)
        or not 0 < ring_blocks <= n
    ):
        raise ValueError("Expected square field blocks and a valid ring size")
    pad = (-n) % ring_blocks
    i, j = i + pad, j + pad
    ring = i // ring_blocks
    band = j // ring_blocks - ring + 1
    if np.any(abs(band - 1) > 1):
        raise ValueError("Matrix connects nonadjacent rings")
    slots = (band, ring, i % ring_blocks, j % ring_blocks)
    if order is not None:
        slots = GraphSlots(slots, order, inverse)
    else:
        target = jax.config.jax_default_device or jax.devices()[0]
        if getattr(target, "platform", target) == "gpu":
            slots = _GpuRingSlots(*slots)
    return (n + pad) // ring_blocks, pad, slots


def family_bands(data, slots, rings, pad, width, family):
    """Extract one principal mode family and its two immediate off-diagonals."""
    m = family.size
    blocks = data[:, family[:, None], family]
    bands = jnp.zeros((3, rings, width, width, m, m), dtype=data.dtype)
    bands = bands.at[slots].set(blocks, unique_indices=True)
    bands = bands.swapaxes(3, 4).reshape(3, rings, width * m, width * m)
    first = jnp.arange(pad * m)
    return bands.at[1, 0, first, first].set(1.0)


def factor(bands, *, cache_inverse=False):
    """Equilibrate and eliminate one radial ring at a time, reusing factors in GMRES."""

    # lower[j] and upper[j] multiply the unknowns at j-1 and j+1.
    peaks = jnp.max(jnp.abs(bands), axis=2)
    col = jnp.maximum(
        1e-20,
        jnp.maximum(
            peaks[1], jnp.maximum(jnp.roll(peaks[0], -1, axis=0), jnp.roll(peaks[2], 1, axis=0))
        ),
    )
    scales = jnp.stack((jnp.roll(col, 1, axis=0), col, jnp.roll(col, -1, axis=0)))
    bands = bands / scales[:, :, None, :]
    peaks = jnp.max(jnp.abs(bands), axis=3)
    row = jnp.maximum(peaks[0], jnp.maximum(peaks[1], peaks[2]))
    lower, diagonal, upper = bands / row[None, :, :, None]

    def reduce(previous, parts):
        left, center, right = parts
        lu = la.lu_factor(center - left @ previous)
        transformed = la.lu_solve(lu, right)
        # Repeated single-RHS triangular solves serialize the GPU. Cache the
        # inverse of this scaled Schur block in place of its LU pair. Keep the
        # Schur recurrence and unscaled residual correction unchanged.
        diagonal = la.lu_solve(lu, jnp.eye(len(right), dtype=right.dtype)) if cache_inverse else lu
        return transformed, (diagonal, transformed)

    _, (factors, right) = jax.lax.scan(reduce, jnp.zeros_like(upper[0]), (lower, diagonal, upper))
    return col, row, lower, factors, right


def _mv(a, x):
    return jnp.einsum("...ij,...j->...i", a, x)


def _solve(factored, rhs):
    col, row, lower, factors, right = factored

    def forward(y, parts):
        diagonal, left, b = parts
        v = b - left @ y
        # The factor tree fixes this choice at trace time, even inside a scan.
        z = la.lu_solve(diagonal, v) if isinstance(diagonal, tuple) else diagonal @ v
        return z, z

    def backward(x, parts):
        upper, y = parts
        z = y - upper @ x
        return z, z

    zero = jnp.zeros_like(rhs[0])
    _, y = jax.lax.scan(forward, zero, (factors, lower, rhs / row))
    _, x = jax.lax.scan(backward, zero, (right, y), reverse=True)
    return x / col


def apply_family(bands, factored, vector):
    # One residual correction is important for the small derivative DOFs
    # near the axis. Compute it in the original, unscaled equations.
    shape = bands.shape[1:3]
    pad = int(np.prod(shape)) - vector.size
    rhs = jnp.pad(vector, (pad, 0)).reshape(shape)
    x = _solve(factored, rhs)
    lower, diagonal, upper = bands
    residual = rhs - (
        _mv(lower, jnp.roll(x, 1, axis=0)) + _mv(diagonal, x) + _mv(upper, jnp.roll(x, -1, axis=0))
    )
    return (x + _solve(factored, residual)).ravel()[pad:]


def transpose_bands(bands):
    """Return the exact block-tridiagonal transpose of (lower, diagonal, upper)."""
    lower, diagonal, upper = bands
    return jnp.stack(
        (
            jnp.roll(upper, 1, axis=0).swapaxes(-1, -2),
            diagonal.swapaxes(-1, -2),
            jnp.roll(lower, -1, axis=0).swapaxes(-1, -2),
        )
    )


def _build_families(
    data, slots, *, rings, pad, ring_blocks, block_width, mode_families=None, transpose=False
):
    """Extract and factor principal mode families, optionally for the adjoint."""
    order = inverse = None
    if isinstance(slots, GraphSlots):
        slots, order, inverse = slots
        ring_blocks = (len(order) + pad) // rings
    n_tor = block_harmonics(block_width, mode_families)
    groups = mode_families or ModeFamilies.default(n_tor)
    groups.validate(n_tor)
    cache_inverse = groups.cache_inverse
    if cache_inverse is None:
        cache_inverse = isinstance(slots, _GpuRingSlots)
    cache_inverse = cache_inverse and order is None and not groups.direct
    plan = slots if isinstance(slots, dissection.Dissection) else None
    if (groups.leaf_size is not None) != (plan is not None):
        raise ValueError("Partition the matrix with the same mode families before factorization")
    if transpose and plan is not None:
        plan = dissection.transpose(plan)
    fields = jnp.arange(0, block_width, n_tor, dtype=jnp.int32)

    def build(group):
        ids = (fields[:, None] + group).ravel()
        if plan is not None:
            blocks = data[:, ids[:, None], ids]
            if transpose:
                blocks = blocks.swapaxes(-1, -2)
            return blocks, dissection.factor(plan, blocks)
        bands = family_bands(data, tuple(slots), rings, pad, ring_blocks, ids)
        if transpose:
            bands = transpose_bands(bands)
        return bands, factor(bands, cache_inverse=cache_inverse)

    batches = tuple(jax.vmap(build)(jnp.asarray(ids)) for ids, _ in groups.batches())
    return FamilyFactors(groups, batches, order, inverse, plan)


def _build_transpose_families(data, slots, **kwargs):
    return _build_families(data, slots, transpose=True, **kwargs)


_jit_build_families = partial(
    jax.jit, static_argnames=("rings", "pad", "ring_blocks", "block_width", "mode_families")
)(_build_families)


def build_preconditioner(matrix, ring_blocks, data, *, partitioned=None, mode_families=None):
    rings, pad, slots = (
        partition(matrix, ring_blocks, mode_families=mode_families)
        if partitioned is None
        else partitioned
    )
    return _jit_build_families(
        data,
        slots,
        rings=rings,
        pad=pad,
        ring_blocks=ring_blocks,
        block_width=matrix.blocksize[0],
        mode_families=mode_families,
    )


def apply(families, vector):
    """Apply all family inverses, summing contributions on overlapping slots."""
    groups, batches, order, inverse, plan = families
    solve_family = apply_family if plan is None else partial(dissection.apply, plan)
    if order is not None:
        vector = vector.reshape(len(order), -1)[order].ravel()
    n_tor = groups.n_tor
    v = vector.reshape(-1, n_tor)
    pieces, positions = [], []
    for (ids, weights), batch in zip(groups.batches(), batches, strict=True):
        b = v[:, ids].swapaxes(0, 1).reshape(len(ids), -1)
        result = jax.vmap(solve_family)(*batch, b).reshape(len(ids), len(v), -1)
        if not np.all(weights == 1):
            result = result * jnp.asarray(weights)[:, None, None]
        pieces.append(result.swapaxes(0, 1).reshape(len(v), -1))
        positions.append(ids.ravel())
    result = jnp.concatenate(pieces, axis=1)
    slots = np.concatenate(positions)
    if len(slots) == n_tor:
        result = result[:, np.argsort(slots)]
    else:
        result = _sum_overlaps(result, slots)
    if inverse is not None:
        result = result.reshape(len(inverse), -1)[inverse]
    return result.ravel()


def _sum_overlaps(result, slots):
    # Gather and reduce in a stable order even when different families overlap.
    count = np.bincount(slots)
    offset = count.cumsum() - count
    index = offset[:, None] + np.arange(count.max())
    order = np.argsort(slots, kind="stable")
    table = np.where(index < (offset + count)[:, None], order[index.clip(max=len(order) - 1)], -1)
    return jnp.pad(result, ((0, 0), (0, 1)))[:, table].sum(axis=-1)
