"""Host-side tensor-product Bézier spaces and local dyadic subdivision."""

from dataclasses import dataclass, fields, replace
from functools import cache
from numbers import Integral

import jax
import numpy as np
from scipy.sparse import csr_matrix, eye, vstack

from .elements import _QUINTIC, _quintic_jets, cubic_basis
from .mesh import CubicMesh
from .restart import CubicRefinement, Restart

_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
_SIGNS = 1 - 2 * _CORNERS
_SIGNS = np.column_stack((np.ones(4), _SIGNS, _SIGNS.prod(axis=1)))
# Parent corners 0..3, then midpoints of directed sides 0..3, then the center.
_CHILDREN = np.array([[0, 4, 8, 7], [4, 1, 5, 8], [8, 5, 2, 6], [7, 8, 6, 3]])


def _sizes(cubic, order):
    if order == 3:
        return cubic
    ds, dt = np.array(_QUINTIC).T
    return cubic[..., 1, None] ** ds * cubic[..., 2, None] ** dt


@cache
def _midpoint_basis(order):
    """Rows convert the parent polynomial into positive-frame nodal offsets."""
    points = np.vstack(((_CORNERS + np.roll(_CORNERS, -1, axis=0)) / 2, [0.5, 0.5]))
    if order == 3:
        basis = np.asarray(jax.vmap(cubic_basis)(*points.T))[:, :4]
        factors = np.array([1, 3, 3, 9])
    else:
        basis = np.asarray(jax.vmap(_quintic_jets)(*points.T))
        factors = np.array([1, 5, 20])[np.array(_QUINTIC)].prod(axis=1)
    return basis / factors[None, :, None, None]


def _frame(mesh, cell, side):
    # Use the same endpoint on both sides, even on nonuniform grids. This
    # absorbs the ratio of parent normal widths into each child's size.
    if side == 4:
        return np.ones(4)
    other = (side + 1) % 4
    k = side if mesh.vertex[cell, side] < mesh.vertex[cell, other] else other
    return mesh.size[cell, k] * _SIGNS[k]


def _sample(mesh, order, nodes):
    """Sparse evaluation at (cell, side) pairs. Side 4 denotes the center."""
    cells, sides = np.array(nodes).T
    size = _sizes(mesh.size[cells], order)
    frame = _sizes(np.array([_frame(mesh, e, k) for e, k in nodes]), order)
    weights = _midpoint_basis(order)[sides] * size[:, None] / frame[:, :, None, None]
    d = size.shape[-1]
    i, j, v, k = np.nonzero(weights)
    columns = mesh.vertex[cells[i], v].astype(np.int64) * d + k
    return csr_matrix(
        (weights[i, j, v, k], (i * d + j, columns)), shape=(len(nodes) * d, len(mesh.x) * d)
    )


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _edges(vertex):
    edges = {}
    for cell, corners in enumerate(vertex):
        for k, a in enumerate(corners):
            key = _edge(a, corners[(k + 1) % 4])
            edges.setdefault(key, []).append((cell, k))
    return edges


def _check_pair(mesh, pair):
    """A constant normal scale ratio preserves both traces along the side."""
    (e, i), (f, j) = pair
    a, b = [i, (i + 1) % 4], [(j + 1) % 4, j]
    if j != (i + 2) % 4 or not np.array_equal(mesh.vertex[e, a], mesh.vertex[f, b]):
        raise ValueError("Refinement requires matching s,t frames across each edge")
    _check_scales(i, mesh.size[e, a] * _SIGNS[a], mesh.size[f, b] * _SIGNS[b])


def _check_scales(i, left, right):
    ratio = left / right
    if not np.allclose(ratio[:, 1 + i % 2], 1, rtol=1e-12, atol=0) or not np.allclose(
        ratio[0], ratio[1], rtol=1e-12, atol=0
    ):
        raise ValueError("Incompatible tangent or normal scales across a shared edge")


def _split_edges(mesh, edges, hanging):
    """Match each coarse side to two opposing fine sides, including their frames."""
    split = set()
    for key, midpoint in hanging.items():
        if len(edges.get(key, ())) != 1 or mesh.boundary[midpoint]:
            raise ValueError("Invalid hanging node or coarse edge")
        e, i = edges[key][0]
        j = (i + 1) % 4
        a, b = mesh.vertex[e, [i, j]]
        frame = _frame(mesh, e, i)
        sizes = [mesh.size[e, i] * _SIGNS[i], frame, mesh.size[e, j] * _SIGNS[j]]
        half = np.ones(4)
        half[[1 + i % 2, 3]] = 0.5
        for k, (u, v) in enumerate(((a, midpoint), (midpoint, b))):
            edge = _edge(u, v)
            if len(edges.get(edge, ())) != 1 or edge in split:
                raise ValueError("Missing or repeated hanging half-edge")
            f, side = edges[edge][0]
            pair = [(side + 1) % 4, side]
            if side != (i + 2) % 4 or not np.array_equal(mesh.vertex[f, pair], [u, v]):
                raise ValueError("Incompatible hanging edge orientation")
            _check_scales(i, sizes[k : k + 2] * half, mesh.size[f, pair] * _SIGNS[pair])
            split.add(edge)
        split.add(key)
    return split


def _axis_nodes(mesh):
    ids = mesh.index[mesh.vertex, 0]
    collapsed = ids == np.roll(ids, -1, axis=1)
    if collapsed[:, :3].any() or np.unique(ids[collapsed]).size != 1:
        raise ValueError("Expected a single polar axis on s=0 edges")
    axis = np.flatnonzero(mesh.index[:, 0] == ids[collapsed][0])
    corners = mesh.vertex[collapsed[:, 3]][:, [0, 3]]
    if (
        not np.array_equal(np.sort(corners[:, 0]), axis)
        or not np.array_equal(np.sort(corners[:, 1]), axis)
        or not np.allclose(mesh.x[axis, 0], mesh.x[axis[0], 0], atol=1e-13, rtol=0)
        or np.any(mesh.x[axis, 2] != 0)
        or np.linalg.matrix_rank(mesh.x[axis, 1]) != 2
    ):
        raise ValueError("Invalid collapsed polar geometry")
    return axis


def _balanced_selection(mesh, elements, edges, hanging):
    """Also split the coarse neighbor of any marked fine half-edge."""
    marked = set()
    for cell in elements:
        if (
            isinstance(cell, bool)
            or not isinstance(cell, Integral)
            or not 0 <= cell < len(mesh.vertex)
        ):
            raise ValueError("Expected zero-based leaf element indices")
        marked.add(int(cell))
    if not marked:
        raise ValueError("Select at least one leaf to refine")
    half_edges = {}
    for key, midpoint in hanging.items():
        for endpoint in key:
            half_edges[_edge(endpoint, midpoint)] = edges[key][0][0]

    pending = list(marked)
    while pending:
        corners = mesh.vertex[pending.pop()]
        for i, a in enumerate(corners):
            neighbor = half_edges.get(_edge(a, corners[(i + 1) % 4]))
            if neighbor is not None and neighbor not in marked:
                marked.add(neighbor)
                pending.append(neighbor)
    return marked, half_edges


def _constraints(mesh, order, axis, hanging):
    """Map independent blocks to native blocks, including the axis chain rule."""
    n = len(mesh.x)
    index = mesh.index if order == 3 else np.arange(n * 9).reshape(n, 9)
    count = int(index.max()) + 1
    active = np.ones(count, bool)
    active[index[axis, 1:]] = False
    mids = np.array(list(hanging.values()), dtype=int)
    active[index[mids]] = False
    rows = np.flatnonzero(active)
    columns = np.arange(len(rows))
    data = np.ones(len(rows))
    width = len(rows)
    if len(axis):
        # mod_axis_treatment.f90, axis_dof=3. Eliminate the unused fourth
        # unknown and express offsets as x_u . grad(f), 0, x_w . grad(f).
        rows = np.r_[rows, np.repeat(index[axis, 1:].ravel(), 2)]
        columns = np.r_[columns, np.tile([width, width + 1], 3 * len(axis))]
        data = np.r_[data, mesh.x[axis, 1:].ravel()]
        width += 2
    constraint = csr_matrix((data, (rows, columns)), shape=(count, width))
    constraint.eliminate_zeros()
    if hanging:
        # The 2:1 closure ensures both endpoints are independent of hanging
        # nodes. Compose with the axis map before inserting the new rows.
        if np.isin(list(hanging), mids).any():
            raise ValueError("Unbalanced mesh has dependent hanging endpoints")
        edges = _edges(mesh.vertex)
        samples = _sample(mesh, order, [edges[key][0] for key in hanging])
        projected = (samples @ constraint[index.ravel()]).tocoo()
        target = index[mids].ravel()[projected.row]
        constraint += csr_matrix((projected.data, (target, projected.col)), shape=constraint.shape)
    flags = np.array([3, 1, 2, 0, 1, 2, 0, 0, 0])[: index.shape[1]]
    wall = index[(mesh.boundary[:, None] & flags) != 0]
    return index, constraint, np.unique(constraint[wall].indices)


@dataclass(frozen=True)
class BezierSpace:
    """Field layout and sparse constraints on an unchanged cubic geometry.

    Build with bezier_space. The native block vector is constraint @ free.
    On subdivision, parent and origin map each leaf to its previous element
    at (s,t) = origin + scale * (s_child,t_child).
    """

    mesh: CubicMesh
    order: int
    polar_axis: bool
    index: np.ndarray
    size: np.ndarray
    constraint: csr_matrix
    wall: np.ndarray
    hanging: dict[tuple[int, int], int]
    parent: np.ndarray
    origin: np.ndarray
    scale: np.ndarray
    prolongation: csr_matrix
    _source: CubicMesh

    def expand(self, free):
        """Expand independent scalar or block coefficients to (node, degree, ...)."""
        free = np.asarray(free)
        if not free.ndim or free.shape[0] != self.constraint.shape[1]:
            raise ValueError("Incorrect number of independent coefficients")
        native = self.constraint @ free.reshape(len(free), -1)
        return native[self.index].reshape(*self.index.shape, *free.shape[1:])

    def prolong(self, coefficients):
        """Exactly restrict previous (node, degree, ...) data to the new leaves."""
        values = np.asarray(coefficients)
        if values.shape[:2] != (len(self._source.x), self.index.shape[1]):
            raise ValueError("Expected previous nodal coefficients of the same order")
        result = self.prolongation @ values.reshape(self.prolongation.shape[1], -1)
        return result.reshape(*self.index.shape, *values.shape[2:])

    def prolong_restart(self, state: Restart) -> Restart:
        """Transfer geometry, solution, history and constraints for host advance."""
        if self.order != 3 or not _same_mesh(state, self._source):
            raise ValueError("Expected a cubic restart matching the parent mesh")

        if state.refinement is not None:
            bezier_space(state, polar_axis=self.polar_axis)
        axis = _axis_nodes(self.mesh) if self.polar_axis else None

        def transfer(data):
            values = self.prolong(data)
            if axis is not None and np.any(values[axis, 0] != values[axis[0], 0]):
                # Some native restarts have nonzero angular derivatives.
                # Exact restriction can conflict with the shared value ID.
                raise ValueError("Restart polynomial has inconsistent values on the polar axis")
            return values

        refinement = None
        if self.polar_axis or self.hanging:
            triples = tuple(sorted((int(a), int(b), int(m)) for (a, b), m in self.hanging.items()))
            refinement = CubicRefinement(self.polar_axis, triples)
        return replace(
            state,
            **vars(self.mesh),
            refinement=refinement,
            values=transfer(state.values.swapaxes(1, 2)).swapaxes(1, 2),
            deltas=transfer(state.deltas.swapaxes(1, 2)).swapaxes(1, 2),
            fprof_eq=None if state.fprof_eq is None else transfer(state.fprof_eq),
        )

    def refine(self, elements):
        """Quarter selected zero-based leaves and balance adjacent edges 2:1."""
        mesh = self.mesh
        edges = _edges(mesh.vertex)
        marked, half_edges = _balanced_selection(mesh, elements, edges, self.hanging)

        midpoints = self.hanging.copy()
        hanging = self.hanging.copy()
        samples, axis_mids = [], []
        new_flags = []
        children, sizes = [], []
        for e in sorted(marked):
            corners = mesh.vertex[e]
            nodes = list(corners)
            frames = list(mesh.size[e] * _SIGNS)
            for i, a in enumerate(corners):
                b = corners[(i + 1) % 4]
                key = _edge(a, b)
                if key in self.hanging:
                    del hanging[key]  # coarse neighbor caught up
                elif key not in midpoints:
                    midpoint = len(mesh.x) + len(samples)
                    midpoints[key] = midpoint
                    samples.append((e, i))
                    flag = 0
                    if len(edges[key]) == 2:
                        if any(f not in marked for f, _ in edges[key]):
                            hanging[key] = midpoint
                    elif key in half_edges:
                        hanging[key] = midpoint
                    elif mesh.index[a, 0] == mesh.index[b, 0]:
                        axis_mids.append((midpoint, mesh.index[a, 0]))
                    else:
                        flag = 1 + i % 2
                    new_flags.append(flag)
                nodes.append(midpoints[key])
                frames.append(_frame(mesh, e, i))
            nodes.append(len(mesh.x) + len(samples))
            samples.append((e, 4))
            frames.append(np.ones(4))
            new_flags.append(0)
            children.extend(np.array(nodes)[_CHILDREN])
            sizes.extend(np.array(frames)[_CHILDREN] * _SIGNS * [1, 0.5, 0.5, 0.25])

        geom = _sample(mesh, 3, samples)
        x = np.vstack((mesh.x, (geom @ mesh.x.reshape(-1, 2)).reshape(-1, 4, 2)))
        extra = int(mesh.index.max()) + 1 + np.arange(4 * len(samples)).reshape(-1, 4)
        for node, shared in axis_mids:
            extra[node - len(mesh.x), 0] = shared
        index = np.vstack((mesh.index, extra), dtype=np.int64, casting="same_kind")
        if axis_mids:
            index = np.unique(index, return_inverse=True)[1].reshape(index.shape)

        split = np.zeros(len(mesh.vertex), bool)
        split[list(marked)] = True
        parent = np.repeat(np.arange(len(split)), np.where(split, 4, 1))
        fine = split[parent]
        vertex = np.asarray(mesh.vertex[parent], dtype=np.int64)
        size = np.asarray(mesh.size[parent], dtype=np.float64)
        vertex[fine], size[fine] = children, sizes
        origin = np.zeros((len(parent), 2))
        origin[fine] = np.tile(_CORNERS * 0.5, (len(marked), 1))
        regions = boundaries = None
        if mesh.regions is not None:
            regions = mesh.regions[parent]
            boundaries = mesh.boundary_regions[parent]
            # Child i touches parent sides i and i-1.
            keep = np.eye(4, dtype=bool)
            boundaries[fine] *= np.tile(keep | np.roll(keep, -1, axis=1), (len(marked), 1))
        boundary = np.concatenate((mesh.boundary, new_flags), dtype=np.int64)
        refined = CubicMesh(x, vertex, size, index, boundary, regions, boundaries)
        transfer = geom if self.order == 3 else _sample(mesh, self.order, samples)
        prolongation = vstack((eye(transfer.shape[1]), transfer), format="csr")
        return _space(
            refined,
            self.order,
            self.polar_axis,
            hanging,
            parent,
            origin,
            np.where(fine, 0.5, 1.0),
            prolongation,
            mesh,
        )


def _same_mesh(state, mesh):
    return all(np.array_equal(getattr(state, name), value) for name, value in vars(mesh).items())


def _space(mesh, order, polar_axis, hanging, parent, origin, scale, prolongation, source):
    axis = _axis_nodes(mesh) if polar_axis else np.empty(0, dtype=int)
    index, constraint, wall = _constraints(mesh, order, axis, hanging)
    return BezierSpace(
        mesh,
        order,
        polar_axis,
        index,
        _sizes(mesh.size, order),
        constraint,
        wall,
        hanging,
        parent,
        origin,
        scale,
        prolongation,
        source,
    )


def _check_fields(state, axis, hanging, edges):
    """Existing axis offsets are native. Only increments use the axis chain rule."""
    if hanging:
        mids = list(hanging.values())
        sample = _sample(state, 3, [edges[key][0] for key in hanging])
    for name in ("x", "values", "deltas", "fprof_eq"):
        data = getattr(state, name)
        if data is None:
            continue
        if data.ndim == 4:
            data = data.swapaxes(1, 2)
        # _axis_nodes already checks the geometric collapse to mesh tolerance.
        if name != "x" and len(axis) and np.any(data[axis, 0] != data[axis[0], 0]):
            raise ValueError(f"Inconsistent {name} on the polar axis")
        if hanging:
            expected = sample @ data.reshape(sample.shape[1], -1)
            if not np.allclose(
                data[mids].reshape(expected.shape), expected, rtol=1e-12, atol=1e-14
            ):
                raise ValueError(f"Inconsistent hanging node {name}")


def _restart_constraints(state, order, polar_axis):
    ref = state.refinement
    if ref is None:
        return {}, polar_axis
    if order != 3 or (polar_axis is not None and polar_axis != ref.polar_axis):
        raise ValueError("Cubic refinement disagrees with requested order or polar_axis")
    hanging = {(a, b): m for a, b, m in ref.hanging}
    nodes = len(state.x)
    if (
        len(hanging) != len(ref.hanging)
        or len(set(hanging.values())) != len(hanging)
        or any(not (0 <= a < b < nodes and 0 <= m < nodes) for (a, b), m in hanging.items())
    ):
        raise ValueError("Invalid or duplicate hanging nodes")
    return hanging, ref.polar_axis


def bezier_space(mesh: CubicMesh | Restart, *, order=3, polar_axis=None) -> BezierSpace:
    """Build a space on a conforming mesh or recover the leaves of a refined restart."""
    state = mesh if isinstance(mesh, Restart) else None
    hanging = {}
    if state is not None:
        mesh = CubicMesh(**{f.name: getattr(mesh, f.name) for f in fields(CubicMesh)})
        hanging, polar_axis = _restart_constraints(state, order, polar_axis)
    polar_axis = bool(polar_axis)
    if order not in (3, 5) or (polar_axis and order != 3):
        raise ValueError("Expected cubic or quintic fields, with cubic fields at a polar axis")
    axis = _axis_nodes(mesh) if polar_axis else np.empty(0, dtype=int)
    if np.any(np.diff(np.sort(mesh.vertex, axis=1), axis=1) == 0):
        raise ValueError("Each quadrilateral requires four distinct vertices")
    if np.unique(mesh.index).size != mesh.index.size - max(0, len(axis) - 1) or np.any(
        mesh.boundary[axis]
    ):
        raise ValueError("Shared degrees require a supported polar_axis=True mesh")
    if (
        np.any(mesh.size[..., 0] != 1)
        or np.any(mesh.size == 0)
        or not np.allclose(
            mesh.size[..., 3], mesh.size[..., 1] * mesh.size[..., 2], atol=0, rtol=1e-12
        )
    ):
        raise ValueError("Expected nonzero tensor-product sizes")
    edges = _edges(mesh.vertex)
    split = _split_edges(mesh, edges, hanging)
    for (a, b), pair in edges.items():
        if (a, b) in split:
            continue
        if len(pair) == 2:
            _check_pair(mesh, pair)
        elif len(pair) != 1 or (
            mesh.index[a, 0] != mesh.index[b, 0]
            and not mesh.boundary[a] & mesh.boundary[b] & (1 + pair[0][1] % 2)
        ):
            raise ValueError("Expected a conforming grid with marked exterior edges")
    if state is not None and state.refinement is not None:
        _check_fields(state, axis, hanging, edges)
    ne = len(mesh.vertex)
    total = len(mesh.x) * (4 if order == 3 else 9)
    return _space(
        mesh,
        order,
        polar_axis,
        hanging,
        np.arange(ne),
        np.zeros((ne, 2)),
        np.ones(ne),
        eye(total, format="csr"),
        mesh,
    )
