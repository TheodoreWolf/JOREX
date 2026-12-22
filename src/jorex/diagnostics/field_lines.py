"""Interpolate cubic JOREK fields and trace magnetic lines through the mesh."""

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

from ..core.flux import fixed_boundary_fluxes
from ..core.fourier import validate_spectrum
from ..core.ordered_inputs import _basis
from ..core.restart import Restart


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


def _points(points, phi):
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if (
        points.ndim != 2
        or len(points) == 0
        or points.shape[1] not in (2, 3)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected finite (R,Z) or (R,Z,phi) points")
    if points.shape[1] == 3:
        if phi is not None:
            raise ValueError("Supply phi once, as a keyword or a third coordinate")
        phi = points[:, 2]
    phi = np.asarray(0.0 if phi is None else phi, dtype=float)
    if phi.shape not in ((), (len(points),)) or not np.isfinite(phi).all():
        raise ValueError("Expected a finite scalar phi or one angle per point")
    return points[:, :2], np.broadcast_to(phi, (len(points),))


def sample_fields(state: Restart, points, *, f0=None, phi=None) -> FieldSample:
    """Evaluate the full toroidal spectrum at physical points. Angles are radians.

    psi_n uses the current mean-field axis and separatrix or limiter. It is NaN if
    there is no closed core with a minimum of the mean poloidal flux.
    """
    _validate(state, f0)
    rz, phi = _points(points, phi)
    cells, uv = _locate(_geometry(state), rz)
    return _sample(state, cells, uv, phi, f0)


@dataclass(frozen=True)
class FieldLines:
    """Regular angular samples including seeds, plus exact stop locations.

    Each input row represents a line. Unreached samples beyond a limiter
    intersection are NaN. end contains (R,Z,phi) in metres and radians,
    and length is the integrated physical distance along each line.
    hit_region gives a BoundaryRegion label on tagged meshes, zero for
    unreached targets. It is None on untagged meshes.
    """

    r: np.ndarray
    z: np.ndarray
    phi: np.ndarray
    length: np.ndarray
    end: np.ndarray
    hit_wall: np.ndarray
    samples_per_period: int
    hit_region: np.ndarray | None = None

    @property
    def poincare(self):
        """R,Z at each successive field-period crossing, excluding the seeds."""
        skip = self.samples_per_period
        return np.stack([self.r[:, skip::skip], self.z[:, skip::skip]], axis=-1)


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


def _hanging_transitions(edges, hanging):
    """Build coarse<->fine edge transitions from unmatched directed edges and hanging triples."""
    split = {}
    for a, b, m in hanging:
        key = (a, b) if a < b else (b, a)
        if key in split or a == b or m in (a, b):
            raise ValueError("Invalid or duplicate hanging-node triple")
        split[key] = m

    def leaves(x, y, lo, hi, seen):
        key = (x, y) if x < y else (y, x)
        m = split.get(key)
        if m is None:
            if (x, y) not in edges:
                raise ValueError("Missing fine neighbour edge at hanging-node interface")
            other, face = edges[x, y]
            return [(lo, hi, other, face)]
        if key in seen:
            raise ValueError("Cyclic hanging-node definition")
        mid = 0.5 * (lo + hi)
        seen = seen | {key}
        # Directed segment x -> y runs from coarse parameter hi down to lo.
        return leaves(m, y, lo, mid, seen) + leaves(x, m, mid, hi, seen)

    transitions = {}
    for (p, q), (element, side) in edges.items():
        key = (p, q) if p < q else (q, p)
        if key not in split:
            continue
        # Opposite directed segment q -> p partitions [0, 1] in coarse parameter u.
        children = tuple(leaves(q, p, 0.0, 1.0, frozenset()))
        transitions[element, side] = (True, children)
        for lo, hi, other, face in children:
            if (other, face) in transitions:
                raise ValueError("Duplicate fine neighbour edge at hanging-node interface")
            transitions[other, face] = (False, (lo, hi, element, side))
    return transitions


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


def _cross_hanging(uv, face, transition):
    """Map a point across a coarse<->fine hanging-node interface."""
    coarse_to_fine, entries = transition
    u = _edge_param(uv, face)
    if coarse_to_fine:
        for lo, hi, other, new_side in entries:
            if u <= hi:
                u_other = float(np.clip((hi - u) / (hi - lo), 0.0, 1.0))
                return other, new_side, _place_on_edge(u_other, new_side)
        _, _, other, new_side = entries[-1]
        return other, new_side, _place_on_edge(0.0, new_side)
    lo, hi, other, new_side = entries
    u_other = float(np.clip(hi - (hi - lo) * u, 0.0, 1.0))
    return other, new_side, _place_on_edge(u_other, new_side)


def _edge(i):
    def event(phi, state):
        s, t, _ = state
        # solve_ivp otherwise reports a crossing on every step along
        # an edge, even for an exactly tangential field.
        return (t, 1.0 - s, 1.0 - t, s)[i] + 1.0e-13

    event.direction = -1
    event.terminal = True
    return event


_EDGES = tuple(_edge(i) for i in range(4))


def _line_patches(state):
    """Convert Bézier control offsets to polynomials in s,t once per mesh."""
    vertex = state.vertex
    fields = state.values[vertex, :, :, : 3 if state.full_mhd else 1].transpose(0, 1, 3, 2, 4)
    data = [state.x[vertex]]
    if state.full_mhd:
        data.append(state.fprof_eq[vertex, ..., None])
    data.append(fields.reshape(len(vertex), 4, 4, -1))
    coeff = np.concatenate(data, axis=-1) * state.size[..., None]
    order = np.array([[0, 2, 12, 14], [1, 3, 13, 15], [4, 6, 8, 10], [5, 7, 9, 11]])
    transform = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [-3.0, -6.0, 3.0, 3.0], [2.0, 3.0, -2.0, -3.0]]
    )
    return np.einsum(
        "is,jt,estk->eijk",
        transform,
        transform,
        coeff.reshape(len(vertex), 16, -1)[:, order],
        optimize=True,
    )


def _poly(patch, s, t):
    # Horner evaluation of the same polynomial for the position, potential
    # and their two first derivatives at every integrator stage.
    a, b, c, d = patch
    p = a + s * (b + s * (c + s * d))
    ds = b + s * (2 * c + 3 * s * d)
    return (
        p[0] + t * (p[1] + t * (p[2] + t * p[3])),
        ds[0] + t * (ds[1] + t * (ds[2] + t * ds[3])),
        p[1] + t * (2 * p[2] + 3 * t * p[3]),
    )


def _equations(patch, modes, f0, direction):
    def rhs(phi, y):
        p, ds, dt = _poly(patch, y[0], y[1])
        r = p[0]
        rs, zs = ds[:2]
        rt, zt = dt[:2]
        jac = rs * zt - rt * zs
        if jac == 0 or r <= 0:
            raise ValueError("Singular poloidal coordinates along a field line")
        phase = modes * phi
        cs, sn = np.cos(phase), np.sin(phase)
        if f0 is None:

            def synthesize(data):
                a = data[3:].reshape(-1, 3)
                return a[0] + cs @ a[1::2] + sn @ a[2::2]

            a = p[3:].reshape(-1, 3)
            _, arp, azp = (modes * cs) @ a[2::2] - (modes * sn) @ a[1::2]
            ps, ars, azs = synthesize(ds)
            pt, art, azt = synthesize(dt)
            bphi = p[2] / r + (zt * azs - zs * azt + rt * ars - rs * art) / jac
            if not np.isfinite(bphi) or abs(bphi) < 1.0e-12:
                raise ValueError("Toroidal field vanishes along a field line")
            # R B_R and R B_Z, including toroidal derivatives of A_R,A_Z.
            br = (rs * pt - rt * ps) / jac - azp
            bz = arp - (zt * ps - zs * pt) / jac
            dr, dz = br / bphi, bz / bphi
            du = (zt * dr - rt * dz) / jac
            dv = (rs * dz - zs * dr) / jac
        else:
            ps = ds[2] + cs @ ds[3::2] + sn @ ds[4::2]
            pt = dt[2] + cs @ dt[3::2] + sn @ dt[4::2]
            factor = r / (f0 * jac)
            du, dv = pt * factor, -ps * factor
            dr, dz = rs * du + rt * dv, zs * du + zt * dv
        return du, dv, direction * math.hypot(r, dr, dz)

    return rhs


def trace_field_lines(
    state: Restart,
    points,
    *,
    periods=1,
    phi=None,
    f0=None,
    direction=1,
    samples_per_period=1,
    rtol=1.0e-9,
    max_step=None,
) -> FieldLines:
    """Trace a static magnetic field in either direction in toroidal angle.

    Each period spans 2*pi/n_period radians. The DOP853 integrator uses
    local coordinates within each cubic element and terminates exactly on
    each outgoing edge. Pass (R,Z) seeds with an optional phi or (R,Z,phi)
    triples. For a full toroidal turn request state.n_period periods.
    """
    _validate(state, f0)
    for name, n in (("periods", periods), ("samples_per_period", samples_per_period)):
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
            raise ValueError(f"Expected positive integer {name}")
    if isinstance(direction, bool) or direction not in (-1, 1):
        raise ValueError("Expected direction +1 or -1")
    period = 2.0 * math.pi / state.n_period
    if max_step is None:
        max_step = period / max(32, 4 + 8 * (state.mode_numbers[-1] // state.n_period))
    for name, v in (("rtol", rtol), ("max_step", max_step)):
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"Expected positive finite {name}")
    rz, angles = _points(points, phi)
    cells, uv = _locate(_geometry(state), rz)
    # The value DOF identifies tied vertices across patch seams.
    dof = state.index[:, 0]
    adjacency, unmatched = _edge_adjacency(dof[state.vertex])
    transitions = (
        _hanging_transitions(
            unmatched,
            tuple((int(dof[a]), int(dof[b]), int(dof[m])) for a, b, m in state.refinement.hanging),
        )
        if state.refinement is not None and state.refinement.hanging
        else {}
    )
    patches = _line_patches(state)
    modes = np.asarray(state.mode_numbers[1:])
    offsets = np.linspace(0.0, period * periods, samples_per_period * periods + 1)
    coords = np.full((len(cells), len(offsets), 3), np.nan)
    coords[:, 0, :2] = rz
    coords[:, 0, 2] = angles
    end = np.empty((len(cells), 3))
    lengths = np.empty(len(cells))
    hit_wall = np.zeros(len(cells), dtype=bool)
    hit_region = None if state.boundary_regions is None else np.zeros(len(cells), dtype=np.int32)

    for i, element in enumerate(cells):
        start = angles[i]
        targets = start + direction * offsets
        angle = start
        y = (*uv[i], 0.0)
        next_sample = 1
        repeated = 0
        while next_sample < len(offsets):
            patch = patches[element]
            rhs = _equations(patch, modes, f0, direction)
            sol = solve_ivp(
                rhs,
                (angle, targets[-1]),
                y,
                method="DOP853",
                events=_EDGES,
                rtol=rtol,
                atol=rtol * 0.01,
                dense_output=True,
                max_step=max_step,
            )
            if not sol.success:
                raise ValueError(f"Could not advance field line {i}: {sol.message}")
            y = sol.y[:, -1]
            previous, angle = angle, sol.t[-1]
            stop = np.searchsorted(offsets, direction * (angle - start) + 1.0e-12, side="right")
            if stop > next_sample:
                indices = slice(next_sample, stop)
                s, t, _ = sol.sol(targets[indices])
                power = lambda a: np.stack([np.ones_like(a), a, a**2, a**3], axis=1)
                coords[i, indices, :2] = np.einsum(
                    "ns,nt,stc->nc", power(s), power(t), patch[:, :, :2]
                )
                coords[i, indices, 2] = targets[indices]
                next_sample = stop
            if sol.status == 0:
                break
            side = next(j for j, t in enumerate(sol.t_events) if len(t))
            element_index, new_side = adjacency[element, side]
            if element_index < 0:
                transition = transitions.get((element, side))
                if transition is None:
                    hit_wall[i] = True
                    if hit_region is not None:
                        hit_region[i] = state.boundary_regions[element, side]
                    break
                element_index, new_side, uv_next = _cross_hanging(y[:2], side, transition)
            else:
                uv_next = _cross(y[:2], side, new_side)
            repeated = repeated + 1 if abs(angle - previous) < 1.0e-13 else 0
            if repeated > 4:
                raise ValueError(f"Field line {i} is tangent to a singular mesh edge")
            y = (*uv_next, y[2])
            element = element_index
        end[i, :2] = _poly(patches[element], *y[:2])[0][:2]
        end[i, 2] = angle
        lengths[i] = y[2]
    return FieldLines(
        *np.moveaxis(coords, -1, 0), lengths, end, hit_wall, samples_per_period, hit_region
    )
