"""Mode-family preconditioners on rings, bands, separator trees or subdomains."""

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
from . import dissection, schwarz


def harmonic_counts(width):
    """Possible numbers of real Fourier slots for a field-block width."""
    counts = tuple(width // n for n in VALID_FIELD_COUNTS if width % n == 0 and (width // n) % 2)
    if not counts:
        raise ValueError("Expected six to eleven fields times an odd number of harmonics")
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
    subdomain_size: int | None = None
    subdomain_overlap: int | None = None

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
        if self.subdomain_size is None:
            if self.subdomain_overlap is not None:
                raise ValueError("Subdomain overlap requires a subdomain size")
        else:
            if self.direct or self.leaf_size is not None:
                raise ValueError("Subdomains cannot be combined with direct solves or dissection")
            if (
                isinstance(self.subdomain_size, bool)
                or not isinstance(self.subdomain_size, Integral)
                or self.subdomain_size < 1
            ):
                raise ValueError("Expected a positive integer subdomain size")
            if self.subdomain_overlap is None:
                object.__setattr__(self, "subdomain_overlap", self.subdomain_size)
            elif (
                isinstance(self.subdomain_overlap, bool)
                or not isinstance(self.subdomain_overlap, Integral)
                or self.subdomain_overlap < 0
            ):
                raise ValueError("Expected nonnegative integer subdomain overlap")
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

    def with_subdomains(self, size, overlap=None):
        """Select restricted additive Schwarz for Krylov solves.

        Each patch owns up to size field-block rows and includes at most
        overlap adjacent rows. The default overlap equals size. Set it to
        zero for block Jacobi. Per-family storage grows linearly for fixed
        size and overlap. The preconditioner always caches the owned rows
        of each local inverse.
        """
        if size is None:
            raise ValueError("Expected a positive integer subdomain size")
        return replace(self, subdomain_size=size, subdomain_overlap=overlap)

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


class _Band(NamedTuple):
    """One off-diagonal or diagonal band of every ring as padded rows.

    Rows hold at most `block.shape[-1]` blocks. The excess of the rare
    longer rows, such as the merged axis value, is summed from a spill list.
    """

    block: np.ndarray  # [rings, width, k] block ids, padded with the zero block
    column: np.ndarray  # [rings, width, k] block column in the source ring
    place: np.ndarray  # [rings, width] row of the spill sum, or `heavy` for none
    spill_block: np.ndarray  # [rings, heavy, s]
    spill_column: np.ndarray  # [rings, heavy, s]


def _band_table(rings, width, zero, ids, ring, row, column):
    order = np.lexsort((column, row, ring))
    ids, ring, row, column = ids[order], ring[order], row[order], column[order]
    counts = np.zeros((rings, width), np.int64)
    np.add.at(counts, (ring, row), 1)
    rank = np.arange(len(ids)) - np.concatenate(([0], np.cumsum(counts)))[ring * width + row]

    def slots(k):
        excess = np.maximum(counts - k, 0)
        return rings * (width * k + int((excess > 0).sum(axis=1).max()) * int(excess.max()))

    k = min(range(1, int(counts.max(initial=1)) + 1), key=slots)
    regular = rank < k
    block = np.full((rings, width, k), zero, np.int32)
    col = np.zeros((rings, width, k), np.int32)
    block[ring[regular], row[regular], rank[regular]] = ids[regular]
    col[ring[regular], row[regular], rank[regular]] = column[regular]
    excess = np.maximum(counts - k, 0)
    heavy = int((excess > 0).sum(axis=1).max())
    place = np.full((rings, width), heavy, np.int32)
    spill_block = np.full((rings, heavy, int(excess.max())), zero, np.int32)
    spill_column = np.zeros_like(spill_block)
    for r in range(rings):
        for slot, w in enumerate(np.flatnonzero(excess[r])):
            extra = (ring == r) & (row == w) & ~regular
            place[r, w] = slot
            spill_block[r, slot, : extra.sum()] = ids[extra]
            spill_column[r, slot, : extra.sum()] = column[extra]
    return _Band(block, col, place, spill_block, spill_column)


@jax.tree_util.register_static
class RingPlan:
    """Host tables for block-tridiagonal elimination over consecutive rings.

    Every block of the BSR matrix keeps its index. Indices after the stored
    blocks give unit diagonal blocks for the padding in front of the first
    ring, then one zero block that pads every table. The plan is static
    under jit and vmap, so its tables are compile-time constants.
    """

    def __init__(self, rings, width, pad, rows, cols, *, gpu=False):
        self.rings, self.width, self.pad, self.gpu = int(rings), int(width), int(pad), bool(gpu)
        self._rows, self._cols, self._transpose = rows, cols, None
        self.blocks = len(rows)
        # Padded flat block row and column of each stored block.
        self.target = np.concatenate((rows, np.arange(pad))).astype(np.int32)
        self.source = np.concatenate((cols, np.arange(pad))).astype(np.int32)
        self.zero = len(self.target)
        ids = np.arange(self.zero)
        ring = self.target // width
        band = self.source // width - ring + 1
        row, column = self.target % width, self.source % width
        self.dense = np.full((rings, 3, width, width), self.zero, np.int32)
        self.dense[ring, band, row, column] = ids
        self.bands = tuple(
            _band_table(rings, width, self.zero, *(a[band == k] for a in (ids, ring, row, column)))
            for k in range(3)
        )

    def transpose(self):
        """Plan the adjoint, whose blocks are the transposed originals."""
        if self._transpose is None:
            t = RingPlan(self.rings, self.width, self.pad, self._cols, self._rows, gpu=self.gpu)
            t._transpose, self._transpose = self, t
        return self._transpose


class GraphSlots(NamedTuple):
    rings: RingPlan
    order: np.ndarray
    inverse: np.ndarray


class RingFactors(NamedTuple):
    """One batch of equal-size families, in ring-major order for both sweeps.

    The original family blocks serve the residual correction and both
    off-diagonal products. Only the scaled diagonal Schur factors are dense.
    """

    blocks: jax.Array  # [families, zero + 1, m, m]
    col: jax.Array  # [rings, families, width, m]
    row: jax.Array  # [rings, families, width, m]
    schur: jax.Array | tuple  # flat inverses [rings, families * n * n] or a pivoted LU pair


class FamilyFactors(NamedTuple):
    groups: ModeFamilies
    batches: tuple
    order: jax.Array | None
    inverse: jax.Array | None
    plan: dissection.Dissection | schwarz.Restriction | None = None
    rings: RingPlan | None = None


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
    """Plan subdomains, a separator tree, natural rings or reordered bands."""
    n = len(matrix.indptr) - 1
    if mode_families is None:
        harmonic_counts(matrix.blocksize[0])
    else:
        block_harmonics(matrix.blocksize[0], mode_families)
    if n < 1 or matrix.blocksize[0] != matrix.blocksize[1]:
        raise ValueError("Expected square field blocks and a valid ring size")
    if mode_families is not None and mode_families.subdomain_size is not None:
        plan = schwarz.partition(
            matrix, mode_families.subdomain_size, mode_families.subdomain_overlap
        )
        return len(plan.entries), 0, plan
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
    if np.any(abs(j // ring_blocks - i // ring_blocks) > 1):
        raise ValueError("Matrix connects nonadjacent rings")
    rings = (n + pad) // ring_blocks
    target = jax.config.jax_default_device or jax.devices()[0]
    gpu = order is None and getattr(target, "platform", target) == "gpu"
    plan = RingPlan(rings, ring_blocks, pad, i, j, gpu=gpu)
    return rings, pad, plan if order is None else GraphSlots(plan, order, inverse)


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
    """Apply dense band factors from factor, e.g. for a single-field equilibrium."""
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


def _family_blocks(data, family, plan, transpose):
    """Copy the family blocks, then unit blocks for padding and the zero block."""
    blocks = jax.vmap(lambda ids: data[:, ids[:, None], ids])(family)
    if transpose:
        blocks = blocks.swapaxes(-1, -2)
    count, _, m, _ = blocks.shape
    unit = jnp.broadcast_to(jnp.eye(m, dtype=blocks.dtype), (count, plan.pad, m, m))
    return jnp.concatenate((blocks, unit, jnp.zeros_like(blocks[:, :1])), axis=1)


def _ring_scales(blocks, plan):
    """The column and row equilibration of factor, from the stored blocks.

    Maxima do not round, so these equal the scales of the dense bands.
    """
    a = jnp.abs(blocks[:, : plan.zero])
    count, _, m, _ = a.shape
    shape = (count, plan.rings * plan.width, m)
    col = jnp.maximum(1e-20, jnp.zeros(shape, a.dtype).at[:, plan.source].max(a.max(axis=2)))
    scaled = a / col[:, plan.source][:, :, None, :]
    row = jnp.zeros(shape, a.dtype).at[:, plan.target].max(scaled.max(axis=3))
    split = (count, plan.rings, plan.width, m)
    return col.reshape(split).swapaxes(0, 1), row.reshape(split).swapaxes(0, 1)


def _eliminate(blocks, col, row, plan, *, cache_inverse, previous=None, refresh=None):
    """Run the Schur recurrence of factor, assembling one ring at a time.

    Only the scaled diagonal factors are returned. The recurrence carries
    S^-1 U for one ring, and solves recompute it from the sparse U block.
    With previous factors, each ring overwrites its predecessor in place.
    """
    rings, width = plan.rings, plan.width
    count, m = blocks.shape[0], blocks.shape[-1]
    n = width * m
    cols, rows = col.reshape(rings, count, n), row.reshape(rings, count, n)

    def band(index, scale, rows):
        dense = blocks[:, index].transpose(0, 1, 3, 2, 4).reshape(count, n, n)
        return dense / scale[:, None, :] / rows[:, :, None]

    def reduce(previous, parts):
        index, before, center, after, rows = parts
        left = band(index[0], before, rows)
        lu = jax.vmap(la.lu_factor)(band(index[1], center, rows) - left @ previous)
        transformed = jax.vmap(la.lu_solve)(lu, band(index[2], after, rows))
        if not cache_inverse:
            return transformed, lu
        eye = jnp.eye(n, dtype=blocks.dtype)
        # Flat inverses leave XLA no layout choice inside a ring. Separate
        # matrix axes let it pick different layouts in the refresh and the
        # solves, then copy every factor between them.
        return transformed, jax.vmap(la.lu_solve, in_axes=(0, None))(lu, eye).reshape(-1)

    parts = (plan.dense, jnp.roll(cols, 1, axis=0), cols, jnp.roll(cols, -1, axis=0), rows)
    start = jnp.zeros((count, n, n), blocks.dtype)
    if previous is None:
        return jax.lax.scan(reduce, start, parts)[1]

    def overwrite(carry, parts):
        transformed, stored = carry
        j, parts = parts[0], parts[1:]
        transformed, diagonal = reduce(transformed, parts)
        if refresh is not None:
            diagonal = jax.tree.map(lambda a, b: jnp.where(refresh, a, b[j]), diagonal, stored)
        stored = jax.tree.map(lambda s, v: s.at[j].set(v), stored, diagonal)
        return (transformed, stored), None

    return jax.lax.scan(overwrite, (start, previous), (jnp.arange(rings),) + parts)[0][1]


def _band_product(blocks, table, x):
    """Multiply one ring's band by x[family, column, :] from the source ring."""
    block, column, place, spill_block, spill_column = table
    y = jnp.sum(blocks[:, block] * x[:, column][..., None, :], axis=(2, 4))
    if spill_block.shape[-2]:
        extra = jnp.sum(blocks[:, spill_block] * x[:, spill_column][..., None, :], axis=(2, 4))
        y = y + jnp.pad(extra, ((0, 0), (0, 1), (0, 0)))[:, place]
    return y


def _ring_solve(factors, plan, rhs):
    """Forward and backward block substitution in [rings, families, width, m]."""
    blocks, col, row, schur = factors
    count, width, m = rhs.shape[1:]

    def inverse(ring, v):
        # Index the stored Schur factors inside the loop instead of scanning
        # over them. Under vmap, scanning moves their batch axis, and XLA then
        # copies the whole factor array before every application.
        n = width * m
        v = v.reshape(count, n)
        diagonal = jax.tree.map(
            lambda a: jax.lax.dynamic_index_in_dim(a, ring, keepdims=False), schur
        )
        if isinstance(diagonal, tuple):
            return jax.vmap(la.lu_solve)(diagonal, v).reshape(count, width, m)
        return jnp.einsum("fij,fj->fi", diagonal.reshape(count, n, n), v).reshape(count, width, m)

    def forward(y, parts):
        ring, table, before, rows, b = parts
        z = inverse(ring, b - _band_product(blocks, table, y / before) / rows)
        return z, z

    def backward(x, parts):
        ring, table, after, rows, y = parts
        z = y - inverse(ring, _band_product(blocks, table, x / after) / rows)
        return z, z

    zero = jnp.zeros_like(rhs[0])
    rings = jnp.arange(plan.rings)
    before, after = jnp.roll(col, 1, axis=0), jnp.roll(col, -1, axis=0)
    _, y = jax.lax.scan(forward, zero, (rings, plan.bands[0], before, row, rhs / row))
    _, x = jax.lax.scan(backward, zero, (rings, plan.bands[2], after, row, y), reverse=True)
    return x / col


def _ring_residual(blocks, plan, rhs, x):
    """Return rhs - A x for the stored blocks, with all rings at once."""
    product = 0
    for shift, table in zip((1, 0, -1), plan.bands, strict=True):
        source = jnp.roll(x, shift, axis=0)
        product = product + jax.vmap(_band_product, in_axes=(None, 0, 0))(blocks, table, source)
    return rhs - product


def _apply_rings(plan, factors, vector):
    # One residual correction is important for the small derivative DOFs
    # near the axis. Compute it in the original, unscaled equations.
    count, m = factors.blocks.shape[0], factors.blocks.shape[-1]
    pad = plan.rings * plan.width * m - vector.shape[-1]
    shape = (count, plan.rings, plan.width, m)
    rhs = jnp.pad(vector, ((0, 0), (pad, 0))).reshape(shape).swapaxes(0, 1)
    x = _ring_solve(factors, plan, rhs)
    x = x + _ring_solve(factors, plan, _ring_residual(factors.blocks, plan, rhs, x))
    return x.swapaxes(0, 1).reshape(count, -1)[:, pad:]


def _factor_rings(data, family, plan, *, transpose, cache_inverse, previous, refresh):
    blocks = _family_blocks(data, family, plan, transpose)
    col, row = _ring_scales(blocks, plan)
    schur = _eliminate(
        blocks,
        col,
        row,
        plan,
        cache_inverse=cache_inverse,
        previous=None if previous is None else previous.schur,
        refresh=refresh,
    )
    if previous is not None and refresh is not None:
        blocks, col, row = (
            jnp.where(refresh, new, old) for new, old in zip((blocks, col, row), previous[:3])
        )
    return RingFactors(blocks, col, row, schur)


def _build_families(
    data,
    slots,
    *,
    rings,
    pad,
    ring_blocks,
    block_width,
    mode_families=None,
    transpose=False,
    previous=None,
    refresh=None,
):
    """Extract and factor principal mode families, optionally for the adjoint.

    Supply the factors of the last refresh as previous to overwrite their
    storage. A false refresh keeps them, e.g. for one member of a vmapped
    batch, without holding two sets of dense factors at once.
    """
    del rings, pad, ring_blocks  # Determined by the partition.
    order = inverse = None
    if isinstance(slots, GraphSlots):
        slots, order, inverse = slots
    n_tor = block_harmonics(block_width, mode_families)
    groups = mode_families or ModeFamilies.default(n_tor)
    groups.validate(n_tor)
    tree = isinstance(slots, dissection.Dissection)
    patches = isinstance(slots, schwarz.Subdomains)
    if (groups.leaf_size is not None) != tree or (groups.subdomain_size is not None) != patches:
        raise ValueError("Partition the matrix with the same mode families before factorization")
    fields = jnp.arange(0, block_width, n_tor, dtype=jnp.int32)
    families = [
        (fields[None, :, None] + jnp.asarray(ids)[:, None, :]).reshape(len(ids), -1)
        for ids, _ in groups.batches()
    ]
    if tree or patches:
        if patches:
            plan = slots.restriction
        else:
            plan = dissection.transpose(slots) if transpose else slots

        def build(ids):
            blocks = data[:, ids[:, None], ids]
            if patches:
                return schwarz.factor(slots, blocks, transpose=transpose)
            if transpose:
                blocks = blocks.swapaxes(-1, -2)
            return blocks, dissection.factor(plan, blocks)

        batches = tuple(jax.vmap(build)(ids) for ids in families)
        factors = FamilyFactors(groups, batches, order, inverse, plan)
        if previous is not None and refresh is not None:
            factors = jax.tree.map(lambda a, b: jnp.where(refresh, a, b), factors, previous)
        return factors
    plan = slots.transpose() if transpose else slots
    cache_inverse = groups.cache_inverse
    if cache_inverse is None:
        cache_inverse = plan.gpu
    cache_inverse = cache_inverse and order is None and not groups.direct
    prior = (None,) * len(families) if previous is None else previous.batches
    batches = tuple(
        _factor_rings(
            data,
            ids,
            plan,
            transpose=transpose,
            cache_inverse=cache_inverse,
            previous=old,
            refresh=refresh,
        )
        for ids, old in zip(families, prior, strict=True)
    )
    return FamilyFactors(groups, batches, order, inverse, None, plan)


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
    groups, batches, order, inverse, plan, rings = families
    if order is not None:
        vector = vector.reshape(len(order), -1)[order].ravel()
    n_tor = groups.n_tor
    v = vector.reshape(-1, n_tor)
    pieces, positions = [], []
    for (ids, weights), batch in zip(groups.batches(), batches, strict=True):
        b = v[:, ids].swapaxes(0, 1).reshape(len(ids), -1)
        if plan is None:
            result = _apply_rings(rings, batch, b)
        elif isinstance(plan, schwarz.Restriction):
            result = jax.vmap(partial(schwarz.apply, plan))(batch, b)
        else:
            result = jax.vmap(partial(dissection.apply, plan))(*batch, b)
        result = result.reshape(len(ids), len(v), -1)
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
