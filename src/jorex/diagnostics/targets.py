"""Outward boundary traces and divertor heat loads on cubic reduced-MHD meshes."""

from dataclasses import dataclass, fields
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.compensated import determinant, rounded
from ..core.elements import gauss4
from ..core.flux import fixed_boundary_fluxes, limiter_edges
from ..core.fourier import validate_spectrum
from ..core.mesh import BoundaryRegion
from ..core.sampling import _angles
from ..physics.two_temperature import _AMU, _MU_ZERO
from .synthetic import _point_fields, _point_geometry


def _units(state, physics, central_density, central_mass):
    if physics is None or physics.layout != state.layout:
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


def _trace_geometry(state, cell, side, u, phi):
    """u increases counterclockwise around a positive element. dl is ds/du."""
    s = np.choose(side, (u, 1.0, 1 - u, 0.0))
    t = np.choose(side, (0.0, u, 1.0, 1 - u))
    nodes, basis, rz, ds, dt, jac = _point_geometry(state, cell, s, t)
    if np.any(jac <= 0) or np.any(rz[:, 0] <= 0):
        raise ValueError("Invalid boundary Jacobian or radius")
    tangent = np.where((side % 2)[:, None] == 0, ds, dt) * np.where(side < 2, 1.0, -1.0)[:, None]
    dl = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / dl[:, None]
    return nodes, basis, rz, (*ds.T, *dt.T, jac), normal, dl, _angles(phi, state)[0]


def _trace(state, cell, side, u, phi):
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
    nodes, basis, rz, metric, normal, dl, hz = _trace_geometry(state, cell, side, u, phi)
    rs, zs, rt, zt, jac = metric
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


def _boundary_grid(state, targets_only):
    cell, side = _edges(state, targets_only)
    q, w = map(np.asarray, gauss4())
    phi = np.arange(state.n_plane) * (2 * np.pi / (state.n_plane * state.n_period))
    count = len(q) * len(phi)
    u = np.tile(np.repeat(q, len(phi)), len(cell))
    angles = np.tile(phi, len(cell) * len(q))
    weights = 2 * np.pi / len(phi) * np.tile(np.repeat(w, len(phi)), len(cell))
    return np.repeat(cell, count), np.repeat(side, count), u, angles, weights


def _boundary_rule(state, targets_only=False):
    cell, side, u, angles, weights = _boundary_grid(state, targets_only)
    trace = _trace(state, cell, side, u, angles)
    area = weights * trace.dl * trace.points[:, 0]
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


def _target_options(state, physics, central_density, central_mass, targets_only):
    _, time = _units(state, physics, central_density, central_mass)
    if state.layout.vpar is None or state.impurities:
        raise ValueError("Sheath heat flux requires parallel flow without evolving impurities")
    if targets_only is None:
        targets_only = state.boundary_regions is not None
    return time, targets_only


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
    time, targets_only = _target_options(
        state, physics, central_density, central_mass, targets_only
    )
    angles = np.atleast_1d(np.asarray(phi, float))
    if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
        raise ValueError("Expected finite toroidal angles")
    if psi_sep is None:
        psi_sep = fixed_boundary_fluxes(state)[1]
    if not np.isfinite(psi_sep):
        raise ValueError("Expected finite separatrix flux")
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
    time, targets_only = _target_options(
        state, physics, central_density, central_mass, targets_only
    )
    trace, area, c, s = _boundary_rule(state, targets_only)
    return _heat_flux(state, physics, time, trace, c, s, area)


def _sheath_heat(layout, physics, time, v):
    bc = physics.sheath

    def gamma(name, default):
        x = getattr(bc, name, None)
        return default if x is None else x

    if layout.two_temperature:
        temp = gamma("gamma_sheath_i", -0.111) * v[5] + gamma("gamma_sheath_e", 3.0) * v[7]
    else:
        temp = gamma("gamma_sheath", 4.5) * v[5]
    return v[4] * temp / (_MU_ZERO * time)


def _heat_flux(state, physics, time, trace, c, s, area):
    b = trace.magnetic(physics.f0)
    magnitude = np.linalg.norm(b, axis=1)
    bn = np.sum(b[:, :2] * trace.normal, axis=1)
    v = trace.value
    heat = _sheath_heat(state.layout, physics, time, v)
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


class DeviceTargetHeatFlux(NamedTuple):
    """Signed incidence, sheath fluxes and peaks in W/m², area in m² and power in W."""

    incidence: jax.Array
    parallel_heat_flux: jax.Array
    surface_heat_flux: jax.Array
    area: jax.Array
    region: jax.Array
    peak_parallel: jax.Array
    peak_surface: jax.Array
    total_power: jax.Array


def prepare_target_heat_flux(
    state, physics, *, targets_only=None, central_density=None, central_mass=None
):
    """Prepare boundary Gauss samples for repeated sheath heat-load observations.

    The returned measure(values, physics=None) accepts updated F0 and sheath
    coefficients. The mesh, field layout and density/mass normalization stay
    fixed. Positive surface flux carries heat out of the plasma.
    """
    time, targets_only = _target_options(
        state, physics, central_density, central_mass, targets_only
    )
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    c, s, u, angles, weights = _boundary_grid(state, targets_only)
    nodes, basis, rz, metric, normal, dl, hz = _trace_geometry(state, c, s, u, angles)
    area = weights * dl * rz[:, 0]
    regions = np.zeros_like(c) if state.boundary_regions is None else state.boundary_regions[c, s]
    nodes, basis, r, metric, normal, hz, area, region, time = jax.device_put(
        (nodes, basis, rz[:, 0], metric, normal, hz, area, regions.astype(np.int32), time)
    )
    rs, zs, rt, zt, jac = metric
    layout, default_physics = state.layout, physics

    def measure(values: jax.Array, physics=None) -> DeviceTargetHeatFlux:
        if physics is None:
            physics = default_physics
        v, fs, ft = _point_fields(jnp.asarray(values)[nodes], basis, hz)
        dr = determinant(zt, zs, ft[:, 0], fs[:, 0]) / rounded(jac)
        dz = determinant(rs, rt, fs[:, 0], ft[:, 0]) / rounded(jac)
        b = jnp.stack((dz, -dr, jnp.full_like(r, physics.f0)), axis=1) / rounded(r)[:, None]
        magnitude = jnp.linalg.norm(b, axis=1)
        bn = jnp.sum(rounded(b[:, :2] * normal), axis=1)
        heat = _sheath_heat(layout, physics, time, v.T)
        flow = v[:, layout.vpar]
        # Select a zero subgradient at stagnation, leaving signed power linear in flow.
        speed = jnp.where(flow == 0.0, 0.0, jnp.abs(flow))
        parallel = heat * speed * magnitude
        surface = 1.5 * heat * flow * bn
        return DeviceTargetHeatFlux(
            bn / magnitude,
            parallel,
            surface,
            area,
            region,
            jnp.max(parallel) if parallel.size else jnp.array(0.0),
            jnp.max(surface) if surface.size else jnp.array(0.0),
            jnp.sum(surface * area),
        )

    return measure
