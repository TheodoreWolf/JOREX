"""Outward boundary traces and divertor heat loads on cubic reduced-MHD meshes."""

from dataclasses import dataclass, fields

import numpy as np

from ..core.elements import gauss4
from ..core.flux import fixed_boundary_fluxes, limiter_edges
from ..core.mesh import BoundaryRegion
from ..core.ordered_inputs import _basis
from ..core.sampling import _angles
from ..physics.two_temperature import _AMU, _MU_ZERO


def _units(state, physics, central_density, central_mass):
    if physics.layout != state.layout:
        raise ValueError("Supply matching MHD physics")
    settings = physics.two_temperature or physics.modular
    if central_density is None:
        central_density = getattr(settings, "central_density", 1.0)
    if central_mass is None:
        central_mass = getattr(settings, "central_mass", 2.01410177811)
    if not all(np.isfinite(x) and x > 0 for x in (central_density, central_mass)):
        raise ValueError("Expected positive finite central density and mass")
    n = central_density * 1e20
    return n, np.sqrt(_MU_ZERO * _AMU * central_mass * n)


@dataclass(frozen=True)
class _Trace:
    points: np.ndarray
    normal: np.ndarray
    dl: np.ndarray
    value: np.ndarray
    dr: np.ndarray
    dz: np.ndarray
    delta_psi: np.ndarray

    def magnetic(self, f0):
        return (
            np.column_stack((self.dz[0], -self.dr[0], np.full(len(self.dl), f0)))
            / self.points[:, :1]
        )


def _trace(state, cell, side, u, phi):
    """u increases counterclockwise around a positive element. dl is ds/du."""
    # Bound temporary storage when gathering many harmonics at every plane.
    chunk = max(1, 65536 // state.n_tor)
    if len(cell) > chunk:
        blocks = [
            _trace(
                state,
                cell[i : i + chunk],
                side[i : i + chunk],
                u[i : i + chunk],
                phi[i : i + chunk],
            )
            for i in range(0, len(cell), chunk)
        ]
        return _Trace(
            *(
                np.concatenate(
                    [getattr(b, f.name) for b in blocks],
                    axis=-1 if f.name in ("value", "dr", "dz") else 0,
                )
                for f in fields(_Trace)
            )
        )
    s = np.choose(side, (u, 1.0, 1 - u, 0.0))
    t = np.choose(side, (0.0, u, 1.0, 1 - u))
    basis = _basis(s, t)[:3] * state.size[cell].reshape(1, len(cell), 16)
    nodes = state.vertex[cell]
    rz, ds, dt = np.einsum("dqi,qij->dqj", basis, state.x[nodes].reshape(len(cell), 16, 2))
    rs, zs = ds.T
    rt, zt = dt.T
    jac = rs * zt - rt * zs
    if np.any(jac <= 0) or np.any(rz[:, 0] <= 0):
        raise ValueError("Invalid boundary Jacobian or radius")
    tangent = np.where((side % 2)[:, None] == 0, ds, dt) * np.where(side < 2, 1.0, -1.0)[:, None]
    dl = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / dl[:, None]
    hz = _angles(phi, state)[0]
    coeff = np.einsum("qvhif,qh->qvif", state.values[nodes], hz)
    v, fs, ft = np.einsum("dqi,qif->dfq", basis, coeff.reshape(len(cell), 16, len(state.fields)))
    delta = np.einsum("qvi,qvhi,qh->q", basis[0].reshape(-1, 4, 4), state.deltas[nodes, ..., 0], hz)
    return _Trace(
        np.column_stack((rz, phi)),
        normal,
        dl,
        v,
        (zt * fs - zs * ft) / jac,
        (rs * ft - rt * fs) / jac,
        delta,
    )


def _edges(state, targets_only):
    exterior = limiter_edges(state)
    if targets_only:
        if state.boundary_regions is None:
            raise ValueError("Target selection requires boundary region labels")
        targets = [tag for tag in BoundaryRegion if tag.name.endswith("_TARGET")]
        exterior &= np.isin(state.boundary_regions, targets)
    return np.where(exterior)


def _boundary_rule(state, targets_only=False):
    cell, side = _edges(state, targets_only)
    q, w = map(np.asarray, gauss4())
    phi = np.arange(state.n_plane) * (2 * np.pi / (state.n_plane * state.n_period))
    count = len(q) * len(phi)
    u = np.tile(np.repeat(q, len(phi)), len(cell))
    angles = np.tile(phi, len(cell) * len(q))
    cell, side = np.repeat(cell, count), np.repeat(side, count)
    trace = _trace(state, cell, side, u, angles)
    area = (
        2
        * np.pi
        / len(phi)
        * np.tile(np.repeat(w, len(phi)), len(cell) // count)
        * trace.dl
        * trace.points[:, 0]
    )
    return trace, area, cell, side


@dataclass(frozen=True)
class TargetHeatFlux:
    """Boundary samples. Fluxes are W/m², incidence is signed B·n/|B|."""

    points: np.ndarray  # R, Z, phi
    region: np.ndarray
    normal: np.ndarray  # R, Z
    incidence: np.ndarray
    parallel_heat_flux: np.ndarray
    surface_heat_flux: np.ndarray
    area: np.ndarray | None = None  # m², available for Gauss samples only


def strike_points(
    state,
    physics,
    *,
    phi=0.0,
    psi_sep=None,
    targets_only=None,
    central_density=None,
    central_mass=None,
):
    """Find isolated cubic crossings and evaluate the signed sheath heat load.

    Use the mean separatrix by default. Tagged meshes select only targets by
    default. A positive surface flux carries heat out of the plasma.
    """
    _, time = _units(state, physics, central_density, central_mass)
    if state.layout.vpar is None or state.impurities:
        raise ValueError("Sheath heat flux requires parallel flow without evolving impurities")
    angles = np.atleast_1d(np.asarray(phi, float))
    if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
        raise ValueError("Expected finite toroidal angles")
    if psi_sep is None:
        psi_sep = fixed_boundary_fluxes(state)[1]
    if not np.isfinite(psi_sep):
        raise ValueError("Expected finite separatrix flux")
    if targets_only is None:
        targets_only = state.boundary_regions is not None
    cells, sides = _edges(state, targets_only)
    # Hermite polynomial in directed edge parameter. Count a vertex shared
    # between two patches once, including the duplicated frames at a seam.
    nodes = state.vertex[cells[:, None], (sides[:, None] + np.arange(2)) % 4]
    slopes = 1 + sides % 2
    sizes = state.size[cells[:, None], (sides[:, None] + np.arange(2)) % 4, slopes[:, None]]
    values = state.values[nodes, :, :, 0]
    offsets = values[np.arange(len(nodes))[:, None], np.arange(2), :, slopes[:, None]]
    records = []
    for angle, hz in zip(angles, _angles(angles, state)[0], strict=True):
        seen = set()
        y = values[..., 0] @ hz - psi_sep
        dy = 3 * sizes * (offsets @ hz)
        # Endpoint offsets in a cubic Bézier patch point into the element.
        dy[:, 1] *= -1
        for i, (a, b) in enumerate(y):
            p, q = dy[i]
            coeff = [a, p, 3 * (b - a) - 2 * p - q, 2 * (a - b) + p + q]
            if np.max(np.abs(coeff)) <= 1e-14:
                continue
            last = -1.0
            for root in np.polynomial.polynomial.polyroots(coeff):
                u = float(root.real)
                if abs(root.imag) > 1e-8 or not -1e-9 <= u <= 1 + 1e-9 or u - last < 1e-8:
                    continue
                last = u
                if u < 1e-9 or u > 1 - 1e-9:
                    u = round(u)
                    key = state.index[nodes[i, u], 0]
                    if key in seen:
                        continue
                    seen.add(key)
                records.append((cells[i], sides[i], u, angle))
    if not records:
        return TargetHeatFlux(
            np.empty((0, 3)), np.empty(0, int), np.empty((0, 2)), *(np.empty(0) for _ in range(3))
        )
    c, s, u, angles = np.asarray(records).T
    c, s = c.astype(int), s.astype(int)
    trace = _trace(state, c, s, u, angles)
    return _heat_flux(state, physics, time, trace, c, s, None)


def target_heat_flux(state, physics, *, targets_only=None, central_density=None, central_mass=None):
    """Sample sheath flux and surface weights at four Gauss points on each edge per plane.

    Sum surface_heat_flux * area for signed power in watts over the full torus.
    Tagged meshes select divertor targets by default. Set targets_only=False
    to include the rest of the wall.
    """
    _, time = _units(state, physics, central_density, central_mass)
    if state.layout.vpar is None or state.impurities:
        raise ValueError("Sheath heat flux requires parallel flow without evolving impurities")
    if targets_only is None:
        targets_only = state.boundary_regions is not None
    trace, area, c, s = _boundary_rule(state, targets_only)
    return _heat_flux(state, physics, time, trace, c, s, area)


def _heat_flux(state, physics, time, trace, c, s, area):
    b = trace.magnetic(physics.f0)
    magnitude = np.linalg.norm(b, axis=1)
    bn = np.sum(b[:, :2] * trace.normal, axis=1)
    v = trace.value
    bc = physics.sheath

    def gamma(name, default):
        x = getattr(bc, name, None)
        return default if x is None else x

    if state.layout.two_temperature:
        temp = gamma("gamma_sheath_i", -0.111) * v[5] + gamma("gamma_sheath_e", 3.0) * v[7]
    else:
        temp = gamma("gamma_sheath", 4.5) * v[5]
    heat = v[4] * temp / (_MU_ZERO * time)
    regions = np.zeros_like(c) if state.boundary_regions is None else state.boundary_regions[c, s]
    return TargetHeatFlux(
        trace.points,
        regions,
        trace.normal,
        bn / magnitude,
        heat * np.abs(v[6]) * magnitude,
        1.5 * heat * v[6] * bn,
        area,
    )
