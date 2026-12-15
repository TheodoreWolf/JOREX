"""Nested dissection and device multifrontal LU for general field-block graphs.

Only symbolic ordering uses the host. The numerical factorization and both
triangular sweeps use a batch of fronts per level of the separator tree.
"""

from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path


class Fronts(NamedTuple):
    # Rows eliminated here and their neighbours in higher separators.
    pivots: np.ndarray
    border: np.ndarray
    # BSR entry indices for each front, excluding border-border pairs.
    entries: np.ndarray
    # Indices of the two children and mapping into each child's update.
    children: np.ndarray
    imports: np.ndarray


class Dissection(NamedTuple):
    """Symbolic factorization in elimination order, from leaves to root."""

    levels: tuple[Fronts, ...]
    rows: np.ndarray
    cols: np.ndarray
    row_entries: np.ndarray
    col_entries: np.ndarray

    @property
    def factor_blocks(self):
        """Stored dense blocks per family, including original residual data."""
        return len(self.rows) + sum(
            level.pivots.size * (level.pivots.shape[1] + 2 * level.border.shape[1])
            for level in self.levels
        )


def _split(graph):
    """Choose a thin, balanced breadth-first layer as the separator.

    Adjacent vertices can differ in distance by at most one. Deleting a
    whole layer therefore separates the two children even on a nonplanar
    graph. Account for disconnected components before computing distances.
    """
    n = graph.shape[0]
    count, labels = connected_components(graph, directed=False)
    if count > 1:
        sizes = np.bincount(labels)
        # Assign complete components to the lighter child. Eliminate one
        # pivot from the heavier child at the parent to avoid empty fronts.
        side = np.empty(count, np.int32)
        weights = [0, 0]
        for index in np.argsort(-sizes, kind="stable"):
            which = int(weights[1] < weights[0])
            side[index] = which
            weights[which] += sizes[index]
        left, right = [np.flatnonzero(side[labels] == k) for k in (0, 1)]
        if len(left) < len(right):
            left, right = right, left
        if len(left) < 2:
            return None
        return left[-1:], left[:-1], right

    def distance(start):
        return shortest_path(graph, method="D", indices=start, unweighted=True).astype(np.int32)

    seed = np.argmin(np.diff(graph.indptr))
    dist = distance(seed)
    best = None
    for _ in range(2):
        dist = distance(np.argmax(dist))
        sizes = np.bincount(dist)
        right = n - np.cumsum(sizes)
        left = n - sizes - right
        eligible = (left >= max(n // 5, 1)) & (right >= max(n // 5, 1))
        if not eligible.any():
            continue
        # Narrow separators reduce fill, but large sibling size differences
        # would require excessive padding in each numerical batch.
        cost = np.where(eligible, sizes + 0.35 * np.abs(left - right), np.inf)
        k = int(np.argmin(cost))
        if best is None or cost[k] < best[0]:
            best = cost[k], k, dist
    if best is None:
        return None
    _, k, dist = best
    return np.flatnonzero(dist == k), np.flatnonzero(dist < k), np.flatnonzero(dist > k)


def _padded_entries(rows, n):
    """Fixed reduction order for the unscaled residual and its transpose."""
    sizes = np.bincount(rows, minlength=n)
    starts = np.cumsum(sizes) - sizes
    indices = np.argsort(rows, kind="stable")
    offsets = np.arange(len(rows)) - np.repeat(starts, sizes)
    result = np.full((n, sizes.max()), len(rows), np.int32)
    result[rows[indices], offsets] = indices
    return result


def dissect(matrix, leaf_size=64):
    """Plan an exact factorization from a canonical block sparsity pattern.

    leaf_size is a target in field-block rows. A clique, or a piece with
    no useful separator, is factored intact. Numerical sparsity within one
    field block never changes this symbolic plan.
    """
    if isinstance(leaf_size, bool) or not isinstance(leaf_size, Integral) or leaf_size < 1:
        raise ValueError("Expected a positive integer dissection leaf size")
    n = len(matrix.indptr) - 1
    if n < 1 or not matrix.has_canonical_format or np.any(np.diff(matrix.indptr) == 0):
        raise ValueError("Expected a nonempty canonical block graph without empty rows")
    cols = np.asarray(matrix.indices, dtype=np.int32)
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(matrix.indptr))
    index = csr_matrix(
        (np.arange(1, len(cols) + 1, dtype=np.int32), cols, matrix.indptr), shape=(n, n)
    )
    pattern = index.copy()
    pattern.data.fill(1)
    graph = pattern.maximum(pattern.T)
    levels = []
    regions = [(np.arange(n, dtype=np.int32), 0)]
    while regions:
        following = []
        pieces = []
        for region, parent in regions:
            outside = np.setdiff1d(np.unique(graph[region].indices), region, assume_unique=True)
            split = _split(graph[region][:, region]) if len(region) > leaf_size else None
            if split is None:
                pivot = region
            else:
                separator, left, right = split
                pivot = region[separator]
                following.extend(((region[left], len(pieces)), (region[right], len(pieces))))
            pieces.append((pivot, outside, parent))

        width = max(len(p) for p, _, _ in pieces)
        external = max(len(u) for _, u, _ in pieces)
        total = width + external
        pivots = np.full((len(pieces), width), n, np.int32)
        border = np.full((len(pieces), external), n, np.int32)
        entries = np.full((len(pieces), total, total), len(cols), np.int32)
        children = np.full((len(pieces), 2), 2 * len(pieces), np.int32)
        imports = np.full((len(pieces), 2, total), n, np.int32)
        for j, (p, u, parent) in enumerate(pieces):
            pivots[j, : len(p)] = p
            border[j, : len(u)] = u
            # Insert each original block exactly once at the first of
            # its two endpoints to be eliminated. The bottom right part
            # of a front contains child contributions only.
            block = index[np.r_[p, u]][:, np.r_[p, u]].toarray()
            block[len(p) :, len(p) :] = 0
            ii, jj = np.nonzero(block)
            entries[
                j, ii + (ii >= len(p)) * (width - len(p)), jj + (jj >= len(p)) * (width - len(p))
            ] = block[ii, jj] - 1
            if levels:
                previous = levels[-1]
                where = np.r_[previous.pivots[parent], previous.border[parent]]
                lookup = {int(key): i for i, key in enumerate(where)}
                previous.children[parent, j % 2] = j
                local = [lookup[int(key)] for key in u]
                previous.imports[parent, j % 2, local] = np.arange(len(u))
        levels.append(Fronts(pivots, border, entries, children, imports))
        regions = following
    return Dissection(
        tuple(reversed(levels)), rows, cols, _padded_entries(rows, n), _padded_entries(cols, n)
    )


class FrontFactors(NamedTuple):
    lu: tuple[jax.Array, jax.Array]
    lower: jax.Array
    upper: jax.Array


class SparseFactors(NamedTuple):
    column: jax.Array
    row: jax.Array
    fronts: tuple[FrontFactors, ...]


def _take(x, indices):
    return jnp.take(x, indices, axis=0, mode="fill", fill_value=0.0)


def _dense(blocks):
    b, k, l, m, _ = blocks.shape
    return blocks.swapaxes(2, 3).reshape(b, k * m, l * m)


def _extend(front, level, update):
    # Each child contributes to its own subset of the parent's rows.
    # Padded or missing neighbours point outside the array and add zero.
    if update is None or update.shape[1] == 0:
        return front
    for side in range(2):
        rows = level.imports[:, side]
        ids = level.children[:, side]
        if front.ndim == 5:
            where = ids[:, None, None], rows[:, :, None], rows[:, None, :]
        else:
            where = ids[:, None], rows
        front = front + update.at[where].get(mode="fill", fill_value=0.0)
    return front


def _eliminate(level, blocks, update, n):
    batch, k = level.pivots.shape
    u, m = level.border.shape[1], blocks.shape[-1]
    front = _extend(_take(blocks, level.entries), level, update)
    pivot = _dense(front[:, :k, :k])
    # Pad only the pivot block with identity. Unused border slots
    # carry zero contribution to their parent.
    diagonal = jnp.arange(k * m)
    pivot = pivot.at[:, diagonal, diagonal].add(
        jnp.repeat(level.pivots == n, m, axis=1).astype(blocks.dtype)
    )
    lu = jax.vmap(la.lu_factor)(pivot)
    lower = _dense(front[:, k:, :k])
    upper = _dense(front[:, :k, k:])
    schur = front[:, k:, k:]
    if u:
        upper = jax.vmap(la.lu_solve)(lu, upper)
        product = (lower @ upper).reshape(batch, u, m, u, m).swapaxes(2, 3)
        schur = schur - product
    return FrontFactors(lu, lower, upper), schur


# Bound the temporary dense frontal workspace. Final factors and the
# Schur contributions to the next level still occupy the full level.
_FRONT_BYTES = 384 * 1024**2


def _eliminate_level(level, blocks, update, n):
    count, width = level.entries.shape[:2]
    per_front = (width * blocks.shape[-1]) ** 2 * blocks.dtype.itemsize
    batch = min(count, max(1, _FRONT_BYTES // per_front))
    if batch == count:
        return _eliminate(level, blocks, update, n)
    while count % batch:
        batch -= 1
    chunks = jax.tree.map(lambda x: x.reshape(count // batch, batch, *x.shape[1:]), level)
    result = jax.lax.map(lambda f: _eliminate(f, blocks, update, n), chunks)
    return jax.tree.map(lambda x: x.reshape(count, *x.shape[2:]), result)


def factor(plan: Dissection, blocks):
    """Equilibrate in the original coordinates and eliminate the fronts."""
    n, m = len(plan.row_entries), blocks.shape[-1]
    peaks = jnp.max(jnp.abs(blocks), axis=1)
    col = jnp.full((n, m), 1.0e-20, dtype=blocks.dtype).at[plan.cols].max(peaks)
    blocks = blocks / col[plan.cols, None, :]
    peaks = jnp.max(jnp.abs(blocks), axis=2)
    row = jnp.zeros_like(col).at[plan.rows].max(peaks)
    blocks = blocks / row[plan.rows, :, None]

    factors = []
    update = None
    for level in plan.levels:
        local, update = _eliminate_level(level, blocks, update, n)
        factors.append(local)
    return SparseFactors(col, row, tuple(factors))


def _solve(plan, factors, rhs):
    m = rhs.shape[1]
    rhs = rhs / factors.row
    update = None
    solutions = []
    for level, f in zip(plan.levels, factors.fronts, strict=True):
        batch, k = level.pivots.shape
        u = level.border.shape[1]
        b = _take(rhs, level.pivots)
        b = jnp.pad(b, ((0, 0), (0, u), (0, 0)))
        b = _extend(b, level, update)
        y = jax.vmap(la.lu_solve)(f.lu, b[:, :k].reshape(batch, k * m))
        solutions.append(y)
        update = b[:, k:] - jnp.einsum("bij,bj->bi", f.lower, y).reshape(batch, u, m)

    result = jnp.zeros_like(rhs)
    for level, f, y in zip(
        reversed(plan.levels), reversed(factors.fronts), reversed(solutions), strict=True
    ):
        batch, k = level.pivots.shape
        u = level.border.shape[1]
        if u:
            x = _take(result, level.border).reshape(batch, u * m)
            y = y - jnp.einsum("bij,bj->bi", f.upper, x)
        result = result.at[level.pivots].set(y.reshape(batch, k, m), mode="drop")
    return result / factors.column


def apply(plan: Dissection, blocks, factors, vector):
    """Apply the inverse and correct one residual in the original BSR system."""
    rhs = vector.reshape(factors.row.shape)
    x = _solve(plan, factors, rhs)
    terms = jnp.einsum("bij,bj->bi", blocks, x[plan.cols])
    residual = rhs - jnp.sum(_take(terms, plan.row_entries), axis=1)
    return (x + _solve(plan, factors, residual)).ravel()


def transpose(plan: Dissection):
    """Same separators and interfaces, with opposite local edge directions."""
    levels = tuple(level._replace(entries=level.entries.swapaxes(-1, -2)) for level in plan.levels)
    return Dissection(levels, plan.cols, plan.rows, plan.col_entries, plan.row_entries)
