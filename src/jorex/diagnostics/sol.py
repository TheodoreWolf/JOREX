"""Thermoelectric current on open field lines, following jorek2_SOLcurrent."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..core.flux import limiter_edges
from ..core.sampling import _geometry, _locate, _sample
from ..physics.modular import coulomb_log
from ..physics.two_temperature import _CHARGE, _ELECTRON_MASS, _MU_ZERO
from .balances import _density, _temperature
from .field_lines import _points, trace_field_lines
from .targets import _trace, _units


@dataclass(frozen=True)
class SOLCurrents:
    """Wall-to-wall current. Unconnected lines have NaN current and conductivity."""

    points: np.ndarray
    end: np.ndarray
    connected: np.ndarray
    length: np.ndarray
    incidence: np.ndarray
    conductivity: np.ndarray  # S/m
    pressure_term: np.ndarray
    normalized_current: np.ndarray
    parallel_current_density: np.ndarray  # A/m², hot to cold
    wall_current_density: np.ndarray  # A/m², out of starting wall
    current: np.ndarray | None  # A for each supplied surface area


def _solve_current(gamma, ratio_t, ratio_n, pressure, mass):
    """Stangeby 17.29 is strictly increasing between the two log singularities."""
    scale = ratio_n * np.sqrt(ratio_t)
    alpha = 0.5 * np.sqrt(mass / (np.pi * _ELECTRON_MASS))
    offset = (1 / ratio_t - 1) * (np.log(2 * alpha) - 0.71) - pressure

    def residual(x):
        return x + gamma * (offset + np.log1p(x) - np.log1p(-scale * x) / ratio_t)

    lower, upper = -1 + 1e-15, (1 - 1e-15) / scale
    if residual(lower) > 0 or residual(upper) < 0:
        raise ValueError("SOL current lies too close to a sheath singularity")
    return brentq(residual, lower, upper, xtol=1e-15)


def _integrate_line(state, p, line, length, n0, mass, incidence):
    cells, uv = _locate(_geometry(state), line[:, :2])
    sample = _sample(state, cells, uv, line[:, 2], p.f0, flux_range=(0.0, 1.0))
    rho, temp = sample.fields["rho"], sample.fields["T"]
    ne = _density(rho, p)
    t = _temperature(temp, p)
    unit = 2 * _CHARGE * _MU_ZERO * n0
    te = t / unit
    log = np.asarray(coulomb_log(ne, t, n0 * 1e-20, separate=False)[0])
    if np.any(log <= 0) or not np.isfinite(log).all() or np.any(ne <= 0):
        raise ValueError("SOL conductivity requires positive density and Coulomb logarithm")
    # Integrate nu_ei/ne on the traced path, including its final fractional step.
    collision = (
        0.51
        * _CHARGE**4
        * log
        / (3 * np.sqrt(_ELECTRON_MASS) * 8.854187817e-12**2 * (2 * np.pi * _CHARGE * te) ** 1.5)
    )
    speed = line[:, 0] * np.linalg.norm(sample.magnetic, axis=1) / np.abs(sample.magnetic[:, 2])
    dphi = np.abs(np.diff(line[:, 2]))
    ds = 0.5 * (speed[1:] + speed[:-1]) * dphi
    sigma = (
        1.975
        * _CHARGE**2
        / _ELECTRON_MASS
        * ds.sum()
        / (ds @ (0.5 * (collision[:-1] + collision[1:])))
    )
    # d(pe)/ne = e (dTe + Te dln(ne)). Use the same path in either
    # direction, avoiding a finite-difference gradient at element seams.
    integral = te[-1] - te[0] + 0.5 * (te[1:] + te[:-1]) @ np.diff(np.log(ne))
    temp_end = np.maximum(temp[[0, -1]] / unit, 0.1)
    dens_end = np.maximum(rho[[0, -1]] * n0, 1e16)
    hot = int(temp_end[1] >= temp_end[0])
    sign = 1 - 2 * hot
    th, nh = temp_end[hot], dens_end[hot]
    pressure = sign * integral / th
    sound = np.sqrt(2 * th * _CHARGE / mass)
    saturation = _CHARGE * nh * sound
    gamma = sigma * th / (length * saturation)
    normalized = _solve_current(
        gamma, th / temp_end[1 - hot], nh / dens_end[1 - hot], pressure, mass
    )
    j = normalized * saturation
    wall = sign * j * abs(incidence) * (line[0, 0] + line[-1, 0]) / (2 * line[0, 0])
    return sigma, pressure, normalized, j, wall


def sol_currents(
    state,
    physics,
    points,
    *,
    area=None,
    periods=10,
    samples_per_period=128,
    central_density=None,
    central_mass=None,
):
    """Trace inward from wall points (R,Z[,phi]) and solve the sheath equation.

    area is the represented surface area in m² per seed. The projection
    includes JOREK's mean-radius expansion correction. A line that exhausts
    its angular budget is marked unconnected, never treated as a cold target.
    """
    n0, time = _units(state, physics, central_density, central_mass)
    mass = time**2 / (_MU_ZERO * n0)
    if state.full_mhd or state.layout.two_temperature or state.impurities:
        raise ValueError(
            "SOL model requires single-temperature reduced MHD without evolving impurities"
        )
    rz, phi = _points(points, None)
    points = np.column_stack((rz, phi))
    if area is not None:
        area = np.broadcast_to(np.asarray(area, float), (len(points),))
        if np.any(area <= 0) or not np.isfinite(area).all():
            raise ValueError("Expected positive finite area per seed")
    cell, uv = _locate(_geometry(state), rz)
    s, t = uv.T
    on_edge = (np.column_stack((t, 1 - s, 1 - t, s)) < 1e-9) & limiter_edges(state)[cell]
    if np.any(on_edge.sum(axis=1) != 1):
        raise ValueError("Each SOL seed must be on a unique wall side")
    side = np.argmax(on_edge, axis=1)
    trace = _trace(state, cell, side, np.choose(side, (s, t, 1 - s, 1 - t)), phi)
    b = trace.magnetic(physics.f0)
    incidence = np.sum(b[:, :2] * trace.normal, axis=1) / np.linalg.norm(b, axis=1)
    if np.any(abs(incidence) < 1e-13):
        raise ValueError("Cannot launch an inward field line at grazing incidence")
    direction = -np.sign(incidence * physics.f0)
    end = np.empty_like(points)
    connected = np.zeros(len(points), bool)
    length = np.empty(len(points))
    result = np.full((len(points), 5), np.nan)
    for sign in (-1, 1):
        indices = np.flatnonzero(direction == sign)
        if not len(indices):
            continue
        lines = trace_field_lines(
            state,
            points[indices],
            f0=physics.f0,
            direction=sign,
            periods=periods,
            samples_per_period=samples_per_period,
        )
        end[indices], length[indices] = lines.end, lines.length
        connected[indices] = lines.hit_wall & (lines.length > 0)
        for i, k in enumerate(indices):
            if not connected[k]:
                continue
            samples = np.column_stack((lines.r[i], lines.z[i], lines.phi[i]))
            keep = np.isfinite(samples[:, 2]) & (abs(samples[:, 2] - end[k, 2]) > 1.0e-12)
            line = np.vstack((samples[keep], end[k]))
            result[k] = _integrate_line(state, physics, line, length[k], n0, mass, incidence[k])
    current = None if area is None else result[:, -1] * area
    return SOLCurrents(points, end, connected, length, incidence, *result.T, current)
