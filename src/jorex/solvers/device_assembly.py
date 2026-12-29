"""Ordered JAX assembly for the fully device-side numerical solve.

Only the topology, boundary masks and schedules are computed on the host.
Each block gathers its contributions in the same order as numpy.add.at.
"""

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import bsr_matrix

from ..core.layout import FieldLayout
from ..physics.sheath import _NODAL_PENALTY, _Targets
from .assembly import _batches, _layout, _target_options, _target_terms


@dataclass(frozen=True)
class DeviceBSR:
    """Canonical BSR with host structure and device coefficients."""

    data: jax.Array
    indices: np.ndarray
    indptr: np.ndarray
    original_diagonal: jax.Array | None = None
    verified_finite: bool = False

    @property
    def blocksize(self):
        return self.data.shape[1:]

    @property
    def shape(self):
        n = (len(self.indptr) - 1) * self.blocksize[0]
        return (n, n)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def has_canonical_format(self):
        # _layout constructs sorted, unique BSR keys with np.unique.
        return True

    def host(self):
        """Materialize the matrix only for an explicitly requested certificate."""
        return bsr_matrix((np.asarray(self.data), self.indices, self.indptr), shape=self.shape)


def _bucket(order, start, sizes, mask):
    dest = np.flatnonzero(mask).astype(np.int32)
    if not len(dest):
        return None
    counts = sizes[dest].astype(np.int32)
    cap = int(counts.max())
    offsets = np.arange(cap, dtype=np.int32)[:, None]
    pos = np.minimum(offsets, counts[None, :] - 1)
    table = order[start[dest][None, :] + pos]
    return dest, table, counts


def _groups(index):
    """Partition outputs into bulk (<=4 contributors) and high-valence buckets.

    Separating low-valence interior/wall blocks from high-valence magnetic
    axis blocks avoids padding the bulk out to the axis count while keeping
    a fixed two-bucket structure with no Python loop over unique sizes.
    """
    labels = index.ravel()
    if labels.size > np.iinfo(np.int32).max:
        raise ValueError("Too many assembly contributions")
    sizes = np.bincount(labels)
    order = np.argsort(labels, kind="stable").astype(np.int32)
    start = sizes.cumsum() - sizes
    bulk = _bucket(order, start, sizes, (sizes > 0) & (sizes <= 4))
    high = _bucket(order, start, sizes, sizes > 4)
    return bulk, high


@jax.custom_jvp
def _positive_zero(x):
    """Canonicalize -0.0 to +0.0 while keeping unit derivatives at zero."""
    return jnp.where(x == 0, 0.0, x)


@_positive_zero.defjvp
def _positive_zero_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return _positive_zero(x), dx


def _reduce_bucket(local, bucket, vector, width, shape, linear_stride):
    dest, table, counts = bucket

    def add(i, total):
        index = table[i]
        if vector:
            x = local[index]
            active = (i < counts)[:, None]
        else:
            test, trial = (index // 16) % 16, index % 16
            x = local[index // 256, test, :, trial, :]
            if linear_stride:
                # The linear freeze is per element diagonal, before
                # coincident axis rows have been identified.
                field = jnp.arange(width)
                frozen = (field[:, None] == field) & (field % linear_stride == 0)
                x = jnp.where((test == trial)[:, None, None] & frozen, 1e15, x)
            active = (i < counts)[:, None, None]
        return jnp.where(active, (total + x), total)

    initial = jnp.zeros((len(dest), *shape), dtype=local.dtype)
    accumulated = jax.lax.fori_loop(0, table.shape[0], add, initial)
    return dest, _positive_zero(accumulated)


def _reduce(local, buckets, linear_stride):
    vector = local.ndim == 2
    width = local.shape[-1] // 16
    if not vector:
        local = local.reshape(-1, 16, width, 16, width)
    else:
        local = local.reshape(-1, width)
    bulk, high = buckets
    count = (0 if bulk is None else bulk[0].shape[0]) + (0 if high is None else high[0].shape[0])
    shape = (width,) if vector else (width, width)
    result = jnp.zeros((count, *shape), dtype=local.dtype)
    if bulk is not None:
        dest, values = _reduce_bucket(local, bulk, vector, width, shape, linear_stride)
        result = result.at[dest].set(values, indices_are_sorted=True, unique_indices=True)
    if high is not None:
        dest, values = _reduce_bucket(local, high, vector, width, shape, linear_stride)
        result = result.at[dest].set(values, indices_are_sorted=True, unique_indices=True)
    return result


def _scatter_targets(blocks, rhs, targets, edge, load):
    # A shared target node occurs once as a start and once as an end.
    # Separate these updates so there are no concurrent sums on the device.
    start = blocks.shape[-1] - load.shape[-1]
    for end in (slice(0, 2), slice(2, 4)):
        blocks = blocks.at[targets.slots[:, end], start:, :].add(edge[:, end])
        rhs = rhs.at[targets.rows[:, end], start:].add(load[:, end])
    return blocks, rhs


def _impose_nodal(blocks, rhs, nodal, scale_slots=None):
    if nodal is not None:
        blocks = blocks.at[nodal.slots, nodal.velocity, nodal.col_fields].set(
            nodal.coefficients, unique_indices=True
        )
        rhs = rhs.at[nodal.rows, nodal.velocity].set(nodal.load, unique_indices=True)
        if scale_slots is not None:
            # A 1e12 penalty in free temperature columns overwhelms the
            # thermal equations in column equilibration. Scale the entire
            # velocity row and its load together, preserving the solution.
            blocks = blocks.at[scale_slots[:, None], nodal.velocity].multiply(
                1 / _NODAL_PENALTY, unique_indices=True
            )
            rhs = rhs.at[nodal.rows, nodal.velocity].multiply(
                1 / _NODAL_PENALTY, unique_indices=True
            )
    return blocks, rhs


def _assemble(
    elements,
    loads,
    blocks,
    rows,
    penalties,
    diagonal,
    *,
    linear_stride,
    boundary=None,
    scale_slots=None,
):
    valid = jnp.isfinite(elements).all() & jnp.isfinite(loads).all()
    a = _reduce(elements, blocks, linear_stride)
    b = _reduce(loads, rows, 0)
    nodal = None
    if boundary is not None:
        targets, edge, load, nodal = boundary
        a, b = _scatter_targets(a, b, targets, edge, load)
    # Keep the complete diagonal before imposing penalties. Harmonic
    # corrections need the original diagonal at constrained rows.
    raw = None if diagonal is None else jnp.diagonal(a, axis1=1, axis2=2)[diagonal]
    diag, field, values = penalties
    a = a.at[diag, field, field].set(values, unique_indices=True)
    a, b = _impose_nodal(a, b, nodal, scale_slots)
    b = b.ravel()
    valid = valid & jnp.isfinite(a).all() & jnp.isfinite(b).all()
    return a, b, valid, raw


_jit_assemble = partial(jax.jit, static_argnames=("linear_stride",))(_assemble)


def _chunk_schedule(index_array, batch_size, n_out):
    """Build deterministic conflict-free bulk/high scatter schedules per chunk."""
    ne = len(index_array)
    batch = min(batch_size, ne)
    n_chunks = (ne + batch - 1) // batch
    bulk_list = []
    high_list = []
    for c in range(n_chunks):
        sl = index_array[c * batch : min((c + 1) * batch, ne)].ravel()
        order = np.argsort(sl, kind="stable").astype(np.int32)
        sorted_sl = sl[order]
        uniq, first_idx, cnts = np.unique(sorted_sl, return_index=True, return_counts=True)
        for sel, target in ((cnts <= 4, bulk_list), (cnts > 4, high_list)):
            # A spatial shard uses n_out for test rows owned by another
            # device. Never pad the high-valence bucket to that count.
            sel &= uniq < n_out
            dest = uniq[sel].astype(np.int32)
            counts = cnts[sel].astype(np.int32)
            starts = first_idx[sel].astype(np.int32)
            target.append((dest, starts, counts, order))

    def pack(items, cap_fixed=None):
        u_max = max((len(d) for d, _, _, _ in items), default=0)
        if u_max == 0:
            return None
        l_max = (
            cap_fixed
            if cap_fixed is not None
            else max(int(c.max()) for _, _, c, _ in items if len(c))
        )
        dests = np.full((n_chunks, u_max), n_out, dtype=np.int32)
        tables = np.zeros((n_chunks, l_max, u_max), dtype=np.int32)
        counts_arr = np.zeros((n_chunks, u_max), dtype=np.int32)
        offsets = np.arange(l_max, dtype=np.int32)[:, None]
        for c, (d, s, cnt, order) in enumerate(items):
            m = len(d)
            if not m:
                continue
            dests[c, :m] = d
            counts_arr[c, :m] = cnt
            pos = np.minimum(offsets, cnt[None, :] - 1)
            tables[c, :, :m] = order[s[None, :] + pos]
        return dests, tables, counts_arr

    return pack(bulk_list, cap_fixed=4), pack(high_list)


def _update_chunk_bucket(arr, flat_local, dest_c, table_c, counts_c, *, is_matrix):
    cur = arr.at[dest_c].get(mode="fill", fill_value=0.0)

    def add(i, total):
        x = flat_local[table_c[i]]
        active = (i < counts_c)[:, None, None] if is_matrix else (i < counts_c)[:, None]
        return jnp.where(active, (total + x), total)

    # Fuse the usual four ordered additions without expanding a long
    # high-valence axis sum into the compiled program.
    count = table_c.shape[0]
    updated = jax.lax.fori_loop(0, count, add, cur, unroll=count <= 4)
    return arr.at[dest_c].set(updated, mode="drop", unique_indices=True)


def _apply_chunk_schedule(arr, flat_local, schedule, c, *, is_matrix):
    bulk, high = schedule
    if bulk is not None:
        arr = _update_chunk_bucket(
            arr, flat_local, bulk[0][c], bulk[1][c], bulk[2][c], is_matrix=is_matrix
        )
    if high is not None:
        counts_c = high[2][c]
        arr = jax.lax.cond(
            jnp.any(counts_c > 0),
            lambda a: _update_chunk_bucket(
                a, flat_local, high[0][c], high[1][c], counts_c, is_matrix=is_matrix
            ),
            lambda a: a,
            arr,
        )
    return arr


def assemble_chunked(
    element_fn,
    per_element,
    block_schedule,
    row_schedule,
    penalties,
    diagonal=None,
    *,
    ne,
    n_blocks,
    n_rows,
    width,
    batch_size,
    linear_stride=0,
):
    """Evaluate elements in chunks via lax.fori_loop with deterministic conflict-free BSR scatter."""
    batch = min(batch_size, ne)
    n_chunks = (ne + batch - 1) // batch
    padded = n_chunks * batch
    idx = jnp.minimum(jnp.arange(padded, dtype=jnp.int32), ne - 1)
    chunked_data = jax.tree.map(
        lambda a: a[idx].reshape(n_chunks, batch, *a.shape[1:]), per_element
    )
    mask_chunks = (jnp.arange(padded, dtype=jnp.int32) < ne).reshape(n_chunks, batch)
    zero_diag = jnp.arange(0, 16 * width, linear_stride) if linear_stride else None

    def body(c, carry):
        blocks, rhs, valid = carry
        chunk = jax.tree.map(lambda a: a[c], chunked_data)
        mask = mask_chunks[c]
        mat, vec = jax.vmap(element_fn)(chunk)
        valid = (
            valid
            & jnp.all(jnp.where(mask[:, None, None], jnp.isfinite(mat), True))
            & jnp.all(jnp.where(mask[:, None], jnp.isfinite(vec), True))
        )
        if zero_diag is not None:
            mat = mat.at[:, zero_diag, zero_diag].set(1e15)
        local = mat.reshape(batch, 16, width, 16, width).swapaxes(2, 3).reshape(-1, width, width)
        load = vec.reshape(-1, width)
        blocks = _apply_chunk_schedule(blocks, local, block_schedule, c, is_matrix=True)
        rhs = _apply_chunk_schedule(rhs, load, row_schedule, c, is_matrix=False)
        return blocks, rhs, valid

    init_blocks = jnp.zeros((n_blocks, width, width), dtype=jnp.float64)
    init_rhs = jnp.zeros((n_rows, width), dtype=jnp.float64)
    blocks, rhs, valid = jax.lax.fori_loop(
        0, n_chunks, body, (init_blocks, init_rhs, jnp.bool_(True))
    )
    blocks = _positive_zero(blocks)
    rhs = _positive_zero(rhs)
    raw = None if diagonal is None else jnp.diagonal(blocks, axis1=1, axis2=2)[diagonal]
    diag, field, values = penalties
    blocks = blocks.at[diag, field, field].set(values, unique_indices=True)
    rhs = rhs.ravel()
    valid = valid & jnp.isfinite(blocks).all() & jnp.isfinite(rhs).all()
    return blocks, rhs, valid, raw


@dataclass(frozen=True)
class _DevicePlan:
    layout_spec: FieldLayout
    n_tor: int
    linear_run: bool
    fix_axis_nodes: bool
    driven_slots: tuple[int, ...]
    vertex: np.ndarray
    index: np.ndarray
    boundary: np.ndarray
    axis_zeros: np.ndarray
    layout: object
    slots: jax.Array
    ids: jax.Array
    penalties: tuple[jax.Array, jax.Array, jax.Array]
    diagonal: jax.Array
    chunk_schedules: dict
    target_regions: np.ndarray | None
    targets: _Targets | None
    open_neutrals: bool
    nodal: bool
    block_groups: tuple | None = None
    row_groups: tuple | None = None


_PLAN_CACHE: list[_DevicePlan] = []


@dataclass(frozen=True)
class _DeviceMesh:
    device: object
    x_host: np.ndarray
    vertex_host: np.ndarray
    size_host: np.ndarray
    edges_host: np.ndarray
    fprof_host: np.ndarray | None
    x: jax.Array
    vertex: jax.Array
    size: jax.Array
    edges: jax.Array
    fprof_eq: jax.Array | None


_MESH_CACHE: list[_DeviceMesh] = []


def _get_device_mesh(state, edges):
    """Cache static mesh arrays on the JAX device across host timesteps."""
    target = jax.config.jax_default_device or jax.devices()[0]
    for entry in _MESH_CACHE:
        if (
            entry.device == target
            and (entry.fprof_host is None) == (state.fprof_eq is None)
            and np.array_equal(entry.x_host, state.x)
            and np.array_equal(entry.vertex_host, state.vertex)
            and np.array_equal(entry.size_host, state.size)
            and np.array_equal(entry.edges_host, edges)
            and (entry.fprof_host is None or np.array_equal(entry.fprof_host, state.fprof_eq))
        ):
            return entry.x, entry.vertex, entry.size, entry.edges, entry.fprof_eq
    x_dev, vertex_dev, size_dev, edges_dev = jax.device_put(
        (state.x, state.vertex, state.size, edges)
    )
    fprof_dev = None if state.fprof_eq is None else jax.device_put(state.fprof_eq)
    entry = _DeviceMesh(
        x_dev.device,
        state.x.copy(),
        state.vertex.copy(),
        state.size.copy(),
        edges.copy(),
        None if state.fprof_eq is None else state.fprof_eq.copy(),
        x_dev,
        vertex_dev,
        size_dev,
        edges_dev,
        fprof_dev,
    )
    _MESH_CACHE.append(entry)
    if len(_MESH_CACHE) > 4:
        _MESH_CACHE.pop(0)
    return x_dev, vertex_dev, size_dev, edges_dev, fprof_dev


def _get_plan(
    state,
    *,
    linear_run=False,
    fix_axis_nodes=False,
    need_groups=False,
    driven_slots=(),
    open_targets=False,
    open_neutrals=False,
    nodal=False,
):
    target_regions = state.boundary_regions if open_targets else None
    axis_zeros = state.size[:, :, 2:] == 0
    for idx, plan in enumerate(_PLAN_CACHE):
        if (
            plan.layout_spec == state.layout
            and plan.n_tor == state.n_tor
            and plan.linear_run == linear_run
            and plan.fix_axis_nodes == fix_axis_nodes
            and plan.driven_slots == driven_slots
            and (plan.targets is not None) == open_targets
            and plan.open_neutrals == open_neutrals
            and plan.nodal == nodal
            and np.array_equal(plan.target_regions, target_regions)
            and np.array_equal(plan.vertex, state.vertex)
            and np.array_equal(plan.index, state.index)
            and np.array_equal(plan.boundary, state.boundary)
            and np.array_equal(plan.axis_zeros, axis_zeros)
        ):
            if need_groups and plan.block_groups is None:
                bg = _groups(plan.layout.slots)
                rg = _groups(plan.layout.ids)
                plan = replace(plan, block_groups=jax.device_put(bg), row_groups=jax.device_put(rg))
                _PLAN_CACHE[idx] = plan
            return plan
    layout = _layout(
        state,
        linear_run,
        fix_axis_nodes,
        driven_slots,
        open_targets=open_targets,
        open_neutrals=open_neutrals,
        nodal=nodal,
    )
    bg = rg = None
    if need_groups:
        bg = jax.device_put(_groups(layout.slots))
        rg = jax.device_put(_groups(layout.ids))
    plan = _DevicePlan(
        state.layout,
        state.n_tor,
        linear_run,
        fix_axis_nodes,
        driven_slots,
        state.vertex.copy(),
        state.index.copy(),
        state.boundary.copy(),
        axis_zeros.copy(),
        layout,
        jax.device_put(layout.slots.astype(np.int32)),
        jax.device_put(layout.ids.astype(np.int32)),
        jax.device_put(layout.penalties),
        jax.device_put(layout.diagonal.astype(np.int32)),
        {},
        None if target_regions is None else target_regions.copy(),
        jax.device_put(layout.targets),
        open_neutrals,
        nodal,
        bg,
        rg,
    )
    _PLAN_CACHE.append(plan)
    if len(_PLAN_CACHE) > 8:
        _PLAN_CACHE.pop(0)
    return plan


def _get_chunk_schedules(plan, batch_size):
    key = min(int(batch_size), len(plan.layout.ids))
    if key not in plan.chunk_schedules:
        n_blocks = len(plan.layout.cols)
        n_rows = len(plan.layout.indptr) - 1
        bs = jax.device_put(_chunk_schedule(plan.layout.slots, key, n_blocks))
        rs = jax.device_put(_chunk_schedule(plan.layout.ids, key, n_rows))
        plan.chunk_schedules[key] = (bs, rs)
    return plan.chunk_schedules[key]


def assemble(
    state,
    batches,
    *,
    linear_run=False,
    fix_axis_nodes=False,
    keep_diagonal=False,
    sheath_physics=None,
    scale_nodal=False,
):
    plan = _get_plan(
        state,
        linear_run=linear_run,
        fix_axis_nodes=fix_axis_nodes,
        need_groups=True,
        **_target_options(state, sheath_physics),
    )
    boundary = None
    if plan.targets is not None:
        boundary = (plan.targets, *_target_terms(state, plan.targets, sheath_physics))
    layout = plan.layout
    elements, loads = [], []
    for _, _, matrix, vector in _batches(batches, layout, jnp.asarray):
        elements.append(matrix)
        loads.append(vector)
    a, b, valid, raw = _jit_assemble(
        jnp.concatenate(elements),
        jnp.concatenate(loads),
        plan.block_groups,
        plan.row_groups,
        plan.penalties,
        plan.diagonal if keep_diagonal else None,
        boundary=boundary,
        scale_slots=plan.targets.row_slots if scale_nodal and plan.targets is not None else None,
        linear_stride=state.n_tor if linear_run else 0,
    )
    if not bool(valid):
        raise ValueError("Non-finite element contribution")
    return DeviceBSR(a, layout.cols, layout.indptr, raw, verified_finite=True), b
