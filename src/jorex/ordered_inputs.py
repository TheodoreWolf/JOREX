"""Binary64 preprocessing for the circular tearing and internal kink kernels.

Host reference path. Keep the products and sums in Fortran order, including
the placement of the constants in the cubic basis, and call scalar libm.
"""

import math

import numpy as np

from .equilibrium import _boundary_flux
from .restart import Restart


def _line(x):
    """Factors (constant, first, second) for left/right values and offsets."""
    a = x - 1
    values = ((1, a * a, 1 + 2 * x), (3, a * a, x), (-1, x * x, 2 * x - 3), (-3, a, x * x))
    first = ((6, a, x), (3, a, 3 * x - 1), (-6, a, x), (-3, x, 3 * x - 2))
    second = ((6, 2 * x - 1, 1), (6, 3 * x - 2, 1), (-6, 2 * x - 1, 1), (-6, 3 * x - 1, 1))
    mixed = (first[0], (3, 1 - 4 * x + 3 * (x * x), 1), *first[2:])
    return values, first, second, mixed


def _basis(s, t):
    # mod_basisfunctions.f90 multiplies the numeric prefactor first, then
    # individual s factors and finally t factors, without grouping by axis.
    rows, cols = _line(s), _line(t)
    result = []
    for ds, dt in ((0, 0), (1, 0), (0, 1), (3, 3), (2, 0), (0, 2)):
        row = []
        for u, v in ((0, 0), (2, 0), (2, 2), (0, 2)):
            for i, j in ((u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)):
                ca, a, b = rows[ds][i]
                cb, c, d = cols[dt][j]
                # Equivalent polynomials with a different rounding sequence.
                if ds == 1 and i == 1 and v == 2:
                    a, b = b, a
                if dt == 1 and j == 1 and u == 2:
                    c, d = d, c
                if ds == 2 and i == 2 and j == 1:
                    ca, a = 2, 3 - 6 * s
                if dt == 2 and i == 1 and j == 2:
                    cb, c = 2, 3 - 6 * t
                row.append(ca * cb * a * b * c * d)
        result.append(np.stack(row, axis=-1))
    return np.stack(result)


def _quadrature():
    q = np.array([0.0694318442029735, 0.3300094782075720, 0.6699905217924280, 0.9305681557970265])
    points = np.stack((np.repeat(q, 4), np.tile(q, 4)), axis=1)
    return points, _basis(*points.T)


def _coordinates(rz, h):
    """Map the grid in the reference's serial vertex and degree order."""
    geometry = np.zeros((len(rz), 16, 2))
    for i in range(16):
        geometry += rz[:, i, None, :] * h[None, :, i, None]
    return geometry


def _interpolate(coeff, h, modes):
    """Interpolate a state or its history in the same FP64 accumulation order."""
    field = np.zeros((len(coeff), 16, 4, coeff.shape[-1]))
    for i in range(16):
        for k in range(3):
            field += coeff[:, i, k, None, None, :] * h[None, :, i, None, None] * modes[k, :, None]
    return field


def _axis_flux(psi, rz, points, basis):
    # find_axis.f90 scans degree first, then vertex. Each element contributes
    # its point of smallest physical gradient as a candidate for mnewtax.
    # The search radius includes the entire circular tearing mesh.
    partials = np.zeros((2, len(psi), 16, 3))
    coeff = np.concatenate((psi[..., None], rz), axis=-1)
    for i in np.arange(16).reshape(4, 4).T.flat:
        partials += basis[1:3, None, :, i, None] * coeff[None, :, i, None, :]
    (ps, xs, ys), (pt, xt, yt) = partials.transpose(0, 3, 1, 2)
    jac = xs * yt - xt * ys
    px, py = (ps * yt - pt * ys) / jac, (pt * xs - ps * xt) / jac
    # Match MINLOC's traversal order for ties, with element varying fastest.
    score = np.sqrt(px * px + py * py).reshape(-1, 4, 4)
    for _ in range(min(500, len(psi))):
        index = score.ravel(order="F").argmin()
        e, ms, mt = np.unravel_index(index, score.shape, order="F")
        score[e] = np.inf
        point = points[ms * 4 + mt]
        for _ in range(20):
            h = _basis(*point)
            flux = np.zeros(6)
            for i in range(16):
                flux += psi[e, i] * h[:, i]
            val, ds, dt, st, ss, tt = flux
            if abs(ds) + abs(dt) <= 1e-16:
                return val
            det = tt * ss - st * st
            if det == 0:
                step = np.array([-ds, -dt])
            else:
                step = np.array([st * dt - tt * ds, st * ds - ss * dt]) / det
            point = np.clip(point + np.clip(step, -0.25, 0.25), 0, 1)
            if np.abs(step).sum() <= 1e-8:
                val = 0.0
                for term in psi[e] * _basis(*point)[0]:
                    val += term
                return val
    raise ValueError("Could not locate a magnetic axis")


def _scalar_map(fn, x):
    return np.fromiter(map(fn, x.flat), dtype=np.float64, count=x.size).reshape(x.shape)


def _plane_basis():
    """The two four-plane transforms, including the scalar libm rounding."""
    angle = math.pi * np.arange(4) / 2
    c, s = _scalar_map(math.cos, angle), _scalar_map(math.sin, angle)
    return np.stack((np.ones(4), c, s)), np.stack((np.zeros(4), -s, c))


def _transport(temperature):
    t = np.abs(temperature)
    cold = t < 1e-8
    t[cold] = 5e-9 + 5e-9 * _scalar_map(math.exp, (t[cold] - 1e-8) / 5e-9)
    value = _scalar_map(lambda x: math.pow(x, -1.5), t / 1e-6)
    slope = _scalar_map(lambda x: math.pow(x, -2.5), t)
    return {
        "eta_T": 1e-6 * value,
        "visco_T": 1e-7 * value,
        "deta_dT": -1e-6 * 1.5 * slope * math.pow(1e-6, 1.5),
        "dvisco_dT": -1e-7 * 1.5 * slope * math.pow(1e-6, 1.5),
    }


def _current(r, psi, axis, boundary):
    """Fixed FF' and temperature profiles from tear_circ_199 at unit density."""
    width = boundary - axis
    norm = np.clip((psi - axis) / width, 0, 2)
    ffprime = 1.173 * (1.0 - norm) + 1.0 / _scalar_map(math.cosh, norm - 10) ** 2 / 2 / width
    profile = (1e-6 - 1e-8) * (1.0 - 0.8 * norm)
    derivative = (1e-6 - 1e-8) * (-0.8) / width
    attenuation = 0.5 - 0.5 * _scalar_map(math.tanh, norm - 5)
    d_attenuation = -1.0 / _scalar_map(math.cosh, norm - 5) ** 2 / 2 / width
    return ffprime - r * r * (derivative * attenuation + profile * d_attenuation)


def _plane_geometry(state: Restart):
    """Compute the equilibrium flux limits before the toroidal transforms."""
    if (state.n_tor, state.n_period, state.n_plane) != (3, 1, 4):
        raise ValueError("Expected three harmonics and four planes in one period")
    points, basis = _quadrature()
    n = len(state.vertex)
    size = state.size.reshape(n, 16)
    rz = state.x[state.vertex].reshape(n, 16, 2) * size[..., None]
    fields = len(state.fields)
    values = state.values[state.vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, 3, fields)
    coeff = values * size[:, :, None, None]
    psi = coeff[:, :, 0, 0]
    boundary = _boundary_flux(psi.reshape(n, 4, 4), state.boundary[state.vertex])
    axis = _axis_flux(psi, rz, points, basis)
    if not axis < boundary:
        raise ValueError("Expected the magnetic axis below the boundary flux")
    return size, rz, basis, coeff, axis, boundary


def interpolate_planes(state: Restart, *, second=False) -> dict[str, np.ndarray]:
    """Compute point data in (element, ms*4+mt, plane, field) order.

    The circular case uses three harmonics, four planes and a limiter at
    s=1. The magnetic axis uses the constant harmonic of psi, while the
    Model 199 current profile samples the first plane including perturbations.
    Model 710 optionally needs the Hessian for the curl of the magnetic field.
    """
    size, rz, basis, coeff, axis, boundary = _plane_geometry(state)
    hz, hp = _plane_basis()
    out = {
        "size": size,
        "HZ": hz,
        "HZ_p": hp,
        "psi_axis": np.asarray(axis),
        "psi_bnd": np.asarray(boundary),
    }
    operators = [("g", 0, hz), ("s", 1, hz), ("t", 2, hz), ("p", 0, hp)]
    if second:
        hpp = -hz.copy()
        hpp[0] = 0
        operators.extend(
            [
                ("st", 3, hz),
                ("ss", 4, hz),
                ("tt", 5, hz),
                ("sp", 1, hp),
                ("tp", 2, hp),
                ("pp", 0, hpp),
            ]
        )
    for name, index, modes in operators:
        h = basis[index]
        if "p" not in name:
            out["H" if name == "g" else "H_" + name] = h
            geometry = _coordinates(rz, h)
            out["x_" + name], out["y_" + name] = geometry.transpose(2, 0, 1)
        out["eq_" + name] = _interpolate(coeff, h, modes)
    out["xjac"] = out["x_s"] * out["y_t"] - out["x_t"] * out["y_s"]
    return out


def ordered_inputs(state: Restart) -> dict[str, np.ndarray]:
    """Prepare the fixed model 199 transport coefficients and equilibrium current."""
    if state.model != 199:
        raise ValueError("Expected model 199")
    out = interpolate_planes(state)
    axis, boundary = out["psi_axis"], out["psi_bnd"]
    out["current_source"] = _current(out["x_g"], out["eq_g"][:, :, 0, 0], axis, boundary)
    out.update(_transport(out["eq_g"][..., 5]))
    return out
