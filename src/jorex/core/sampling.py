"""Shared cubic Bézier mesh location, field sampling and edge-adjacency helpers."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.spatial import cKDTree

from .flux import fixed_boundary_fluxes
from .fourier import validate_spectrum
from .ordered_inputs import _basis


@dataclass(frozen=True)
class FieldSample:
    """Values at the supplied points, with vector components in (R, Z, phi) order."""

    rz: np.ndarray
    phi: np.ndarray
    fields: dict[str, np.ndarray]
    magnetic: np.ndarray
    velocity: np.ndarray
    psi_n: np.ndarray
    element: np.ndarray
    local: np.ndarray


def _validate(state, f0):
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    if state.full_mhd:
        if state.fprof_eq is None or f0 is not None:
            raise ValueError("Model 710 requires Fprof_eq instead of f0")
    elif isinstance(f0, bool) or not isinstance(f0, Real) or not np.isfinite(f0) or f0 == 0:
        raise ValueError("Supply a finite nonzero f0 for reduced MHD")


def _geometry(state):
    return (state.x[state.vertex] * state.size[..., None]).reshape(-1, 16, 2)


def _locate(geometry, rz, *, allow_loss=False):
    """Invert x(s,t) near each point. With allow_loss, return -1 for misses."""
    x = np.array([0.1, 0.5, 0.9])
    probes = _basis(np.repeat(x, 3), np.tile(x, 3))[0] @ geometry
    tree = cKDTree(probes.reshape(-1, 2))
    _, ind = tree.query(rz, k=min(36, tree.n))
    candidates = ind // 9
    params = np.stack((x[ind // 3 % 3], x[ind % 3]), axis=-1).reshape(-1, 2)
    target = np.repeat(rz, ind.shape[1], axis=0)
    patches = geometry[candidates.ravel()]
    for iteration in range(18):
        value, ds, dt = np.einsum("dqi,qif->dqf", _basis(*params.T)[:3], patches)
        dr, dz = (value - target).T
        error = np.hypot(dr, dz).reshape(ind.shape)
        if iteration == 17 or np.all(error.min(axis=1) < 2.0e-13):
            break
        rs, zs = ds.T
        rt, zt = dt.T
        jac = rs * zt - rt * zs
        step = np.stack((zt * dr - rt * dz, rs * dz - zs * dr), axis=1)
        step = np.divide(step, jac[:, None], out=np.zeros_like(step), where=jac[:, None] != 0)
        params = np.clip(params - step, 0.0, 1.0)
    missed = ~(error.min(axis=1) <= 1.0e-9)
    if not allow_loss and missed.any():
        bad = np.flatnonzero(missed)[0]
        raise ValueError(f"Point {bad} is outside the mesh or could not be located")
    take = np.arange(len(rz)) * ind.shape[1] + np.argmin(error, axis=1)
    return np.where(missed, -1, candidates.ravel()[take]), params[take]


def _angles(phi, state):
    k = np.asarray(state.mode_numbers[1:])
    phase = phi[..., None] * k
    modes = np.ones((*phi.shape, state.n_tor))
    derivative = np.zeros_like(modes)
    modes[..., 1::2], modes[..., 2::2] = np.cos(phase), np.sin(phase)
    derivative[..., 1::2], derivative[..., 2::2] = -k * modes[..., 2::2], k * modes[..., 1::2]
    return modes, derivative


def _flux_range(state):
    # A field on an open or monotone patch can be sampled even when there
    # is no magnetic axis. Normalized flux is undefined in that case.
    try:
        return fixed_boundary_fluxes(state)
    except ValueError:
        return np.nan, np.nan


def _sample(state, cells, uv, phi, f0, flux_range=None):
    """Sample a list of local coordinates with a common or per-point angle."""
    axis, bound = _flux_range(state) if flux_range is None else flux_range
    phi = np.broadcast_to(phi, (len(cells),))
    result = []
    for start in range(0, len(cells), 4096):
        idx = slice(start, start + 4096)
        vertex = state.vertex[cells[idx]]
        basis = _basis(*uv[idx].T)[:3] * state.size[cells[idx]].reshape(1, -1, 16)

        def interpolate(h, coeff):
            return np.einsum("dqi,qij->dqj", h, coeff)

        p, ds, dt = interpolate(basis, state.x[vertex].reshape(len(vertex), 16, 2))
        radius = p[:, 0]
        rs, zs = ds.T
        rt, zt = dt.T
        jac = rs * zt - rt * zs
        if np.any(radius <= 0) or np.any(jac < -1.0e-13):
            raise ValueError("Nonpositive radius or inverted element")
        # A polar element has a collapsed edge. Angular gradients there
        # have no unique local inverse. Retain the nodal fields and only
        # contributions independent of that inverse at such points.
        inv = np.divide(1.0, jac, out=np.zeros_like(jac), where=jac > 1.0e-14)[:, None]
        modes, derivative = _angles(phi[idx], state)
        coeff = (
            state.values[vertex]
            .transpose(0, 1, 3, 2, 4)
            .reshape(len(vertex), 16, -1, len(state.fields))
        )
        on_plane = np.einsum("qihf,qh->qif", coeff, modes)
        value, fs, ft = interpolate(basis, on_plane)
        fr = (zt[:, None] * fs - zs[:, None] * ft) * inv
        fz = (rs[:, None] * ft - rt[:, None] * fs) * inv
        if state.full_mhd:
            fp = np.einsum("qi,qihf,qh->qf", basis[0], coeff, derivative)
            f = np.sum(basis[0] * state.fprof_eq[vertex].reshape(len(vertex), 16), axis=1)
            b = np.stack(
                (
                    (fz[:, 0] - fp[:, 2]) / radius,
                    (fp[:, 1] - fr[:, 0]) / radius,
                    f / radius + fr[:, 2] - fz[:, 1],
                ),
                axis=1,
            )
            velocity = value[:, 3:6]
        else:
            b = np.stack((fz[:, 0] / radius, -fr[:, 0] / radius, f0 / radius), axis=1)
            velocity = np.stack(
                (-radius * fz[:, 1], radius * fr[:, 1], np.zeros_like(radius)), axis=1
            )
            if state.layout.vpar is not None:
                velocity += value[:, state.layout.vpar, None] * b
        result.append((p, value, b, velocity))
    rz, values, magnetic, velocity = (np.concatenate(a) for a in zip(*result, strict=True))
    norm = (values[:, 0] - axis) / (bound - axis)
    return FieldSample(
        rz, phi, dict(zip(state.fields, values.T, strict=True)), magnetic, velocity, norm, cells, uv
    )


def _edge_adjacency(vertex):
    """Pair directed edges, returning the adjacency table and unmatched edges."""
    adjacency = np.full((*vertex.shape, 2), -1, dtype=np.int32)
    edges = {}
    for element, row in enumerate(vertex):
        for side, a in enumerate(row):
            b = row[(side + 1) % 4]
            if a == b:
                continue
            if (a, b) in edges:
                raise ValueError("Inconsistent element orientation")
            if (b, a) in edges:
                other, face = edges.pop((b, a))
                adjacency[element, side] = other, face
                adjacency[other, face] = element, side
            else:
                edges[a, b] = element, side
    return adjacency, edges


def _neighbours(vertex):
    """Pair directed edges, excluding the collapsed edges on a polar axis."""
    return _edge_adjacency(vertex)[0]


def _edge_param(uv, face):
    """Parameter u in [0, 1] along directed edge `face` from corner `face` to `face+1`."""
    s, t = uv
    return float(np.clip((s, t, 1.0 - s, 1.0 - t)[face], 0.0, 1.0))


def _place_on_edge(u, side):
    """Convert parameter u in [0, 1] along directed edge `side` to local (s, t)."""
    return ((u, 0.0), (1.0, u), (1.0 - u, 1.0), (0.0, 1.0 - u))[side]


def _cross(uv, face, other):
    """Map a point on a directed edge into its oppositely oriented neighbour."""
    return _place_on_edge(1.0 - _edge_param(uv, face), other)
