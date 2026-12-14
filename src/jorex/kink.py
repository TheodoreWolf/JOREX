"""Equilibrium field and current drive for the circular Model 710 examples."""

import math
from enum import Enum
from functools import lru_cache

import numpy as np

from .ordered_inputs import _interpolate, _plane_geometry, _scalar_map, interpolate_planes
from .restart import Restart


class CircularProfile(Enum):
    """Edge F, slope of the FF' polynomial and core and edge temperatures.

    These are the profiles in namelist/model710/{kink,tear}. Both use the
    same density, thermal slope, taper, FF' amplitude and edge perturbation.
    """

    KINK = 10.0, -1.0, 2e-3, 1e-8
    TEAR = 19.45, -0.7, 4.335e-4, 0.0

    def __init__(self, f0, slope, t0, t1):
        self.f0, self.slope, self.t0, self.t1 = f0, slope, t0, t1


def _derivative(x, y):
    """Three-point derivProf stencil, with one-sided endpoints."""
    i = np.arange(len(x))
    left = np.where(i == 0, 1, i - 1)
    right = np.where(i == 0, 2, np.where(i == len(x) - 1, i - 2, i + 1))
    a, b = x[left] - x, x[right] - x
    c0 = -1 / a - 1 / b
    c1 = -b / (a**2 - a * b)
    c2 = a / ((a - b) * b)
    return c1 * y[left] + c0 * y + c2 * y[right]


@lru_cache(maxsize=32)
def _table(profile=CircularProfile.KINK, ff_coef6=1.0):
    """Integrate (F²)' = 2FF' on normalized flux and impose F(1) = F0.

    The denormalized edge perturbation uses FF_coef(9) = 1. Apply the
    midpoint test in mod_F_profile, including its retries before the first
    accepted sample. JOREK extrapolates to zero from the first two samples.
    """

    def derivative(s):
        cosh = math.cosh(s - 10.0)
        return -(2.0 * (1.0 + profile.slope * s) + ff_coef6 / (cosh * cosh) / 2.0)

    x, f2 = [], []
    flux, value = 0.0, profile.f0**2
    step = 1e-6
    last = derivative(flux)
    reference = max(abs(last - derivative(1.0)), 1e-3)
    while flux < 1:
        edge = flux + step
        if edge > 1:
            edge, step = 1.0, 1.0 - flux
        current = derivative(edge)
        ff = derivative(edge - 0.5 * step)
        if edge < 1:
            error = abs(ff - (current + last) / 2) / reference
            if error > 0.005 and step / 2 >= 1e-7:
                step /= 2
                continue
            if error < 1e-6 and step * 2 <= 1e-3:
                step *= 2
                continue
        flux, last = edge, current
        value += 2 * ff * step
        x.append(flux)
        f2.append(value)
    x = np.array(x)
    square = np.array(f2) + (profile.f0**2 - value)
    if not np.all(np.isfinite(square) & (square > 0)):
        raise ValueError("The integrated F profile must have positive finite F²")
    # GNU Fortran in the parity build calls libm pow for **0.5, even
    # here. A one-ulp difference propagates into the neighboring slopes.
    f = _scalar_map(lambda v: math.pow(v, 0.5), square)
    grid = 1.5 * np.arange(300) / 299
    j = np.searchsorted(x, grid, side="right").clip(1, len(x) - 1)
    weight = (x[j] - grid) / (x[j] - x[j - 1])
    y = np.where(grid > 1, f[-1], f[j] + (f[j - 1] - f[j]) * weight)
    return grid, y, _derivative(grid, y)


def _profile(norm, width, profile=CircularProfile.KINK, ff_coef6=1.0):
    x, y, dy = _table(profile, ff_coef6)
    j = np.searchsorted(x, norm).clip(1, len(x) - 1)
    t = (norm - x[j - 1]) / (x[j] - x[j - 1])
    fm = y[j - 1] * (1 - t) + y[j] * t
    dfm = dy[j - 1] * (1 - t) + dy[j] * t
    f2 = width * (fm**2 - profile.f0**2) + profile.f0**2
    # The reference build calls scalar pow for both exponents. sqrt(x)
    # and 1/sqrt(x) can differ from those results by one ulp before the
    # subtraction of nearly identical plane integrals.
    f = _scalar_map(lambda v: math.pow(v, 0.5), f2)
    df = _scalar_map(lambda v: math.pow(v, -0.5), f2) * (fm * dfm)
    return f, df, fm, dfm


def current_source(
    r,
    psi,
    psi_r,
    psi_z,
    axis,
    boundary,
    initial_width,
    rank_one=None,
    *,
    profile=CircularProfile.KINK,
    ff_coef6=1.0,
):
    """Evaluate the equilibrium current in (R,Z,phi) order, with Jp scaled by R."""
    width = boundary - axis
    norm = (psi - axis) / width
    f, df, numerical_f, numerical_df = _profile(norm, width, profile, ff_coef6)
    norm = np.clip(norm, 0, 2)
    atten = 0.5 - 0.5 * _scalar_map(math.tanh, norm - 5.0)
    datten = -1.0 / _scalar_map(math.cosh, norm - 5.0) ** 2 / 2 / width

    def thermodynamic(core, edge, slope):
        profile = (core - edge) * (1.0 + slope * norm)
        gradient = (core - edge) * slope / width
        return profile * atten + edge, gradient * atten + profile * datten

    rho, drho = thermodynamic(1.0, 0.1, -1.0)
    temp, dtemp = thermodynamic(profile.t0, profile.t1, -0.8)
    pressure_term = r * r * (rho * dtemp + drho * temp)
    # The pinned two-rank executable reads num_Fprofile before broadcasting
    # Fprofile_file. Rank 1 therefore uses the tabulated derivative directly.
    # The two forms of F F' are algebraically equivalent, but their rounded
    # products enter a subtraction between almost identical toroidal planes.
    if rank_one is not None:
        f = np.where(rank_one[:, None, :], numerical_f[..., None], f[..., None])
        df = np.where(rank_one[:, None, :], numerical_df[..., None], df[..., None])
        psi_r, psi_z, r = psi_r[..., None], psi_z[..., None], r[..., None]
        pressure_term = pressure_term[..., None]
    jp = f * df + pressure_term
    jr = initial_width / width * psi_z * df / r
    jz = -initial_width / width * psi_r * df / r
    return np.stack((jr, jz, jp), axis=-1)


def _hessian(g, ds, dt, ss, st, tt, *, use_gradient):
    """Transform the Hessian in the order of the Model 710 geometry kernel.

    Test functions and the last five fields use already divided gradients
    in the Jacobian correction. Potentials and trials retain the numerator.
    """

    def metric(name):
        return g[name][..., None]

    xs, xt, ys, yt = (metric(key) for key in ("x_s", "x_t", "y_s", "y_t"))
    xss, xst, xtt = (metric("x_" + key) for key in ("ss", "st", "tt"))
    yss, yst, ytt = (metric("y_" + key) for key in ("ss", "st", "tt"))
    jac = metric("xjac")
    det2 = jac**2
    cross = xs * yt + xt * ys
    jr = (
        xss * yt**2 - yss * xt * yt - 2 * xst * ys * yt + yst * cross + xtt * ys**2 - ytt * xs * ys
    ) / jac
    jz = (
        ytt * xs**2 - xtt * ys * xs - 2 * yst * xt * xs + xst * cross + yss * xt**2 - xss * yt * xt
    ) / jac

    def diagonal(s, t, dss, dst, dtt, dj):
        num = (
            ss * t**2
            - 2 * st * s * t
            + tt * s**2
            + ds * (dst * t - dtt * s)
            + dt * (dst * s - dss * t)
        )
        grad = ds * t - dt * s
        correction = np.where(use_gradient, (grad / jac) * dj / jac, dj * grad / det2)
        return num / det2 - correction

    rr = diagonal(ys, yt, yss, yst, ytt, jr)
    zz = diagonal(xs, xt, xss, xst, xtt, -jz)
    rz = (
        -ss * yt * xt
        - tt * xs * ys
        + st * cross
        - ds * (xst * yt - xtt * ys)
        - dt * (xst * ys - xss * yt)
    ) / det2
    rz -= jr * (dt * xs - ds * xt) / det2
    return rr, rz, zz


def _plane_fields(metrics, jac, value, ds, dt, dp):
    """Transform all four planes with the same gradient arithmetic."""
    xs, xt, ys, yt = (x[..., None, None] for x in metrics)
    dr = (yt * ds - ys * dt) / jac[..., None, None]
    dz = (xs * dt - xt * ds) / jac[..., None, None]
    return np.stack((value, dr, dz, dp), axis=-2)


def restart_flux_width(state: Restart) -> float | None:
    """Return rank one's flux width for a new two-rank Model 710 process.

    At index one JOREK broadcasts the live flux limits at startup.
    After advancing the index, only rank zero restores the original
    limits from the history. At all other restart indices the two
    initial widths coincide. Compute once per process, not per step.
    """
    if state.model != 710:
        raise ValueError("Restart flux normalization requires Model 710")
    if state.index_now != 1:
        return None
    *_, axis, boundary = _plane_geometry(state)
    width = float(boundary - axis)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Expected a finite, positive restart flux width")
    return width


def kink_inputs(
    state: Restart,
    *,
    two_rank=False,
    second=False,
    history=False,
    profile=CircularProfile.KINK,
    ff_coef6=1.0,
    rank_one_flux_width: float | None = None,
):
    """Prepare point values, spatial derivatives, basis functions and frozen drive."""
    if state.model != 710 or state.fprof_eq is None:
        raise ValueError("Model 710 requires Fprof_eq")
    g = interpolate_planes(state, second=second)
    r, jac = g["x_g"], g["xjac"]
    if np.any(r <= 0) or np.any(jac <= 0):
        raise ValueError("Model 710 requires positive R and element Jacobians")

    def gradients(ds, dt):
        return (
            (g["y_t"][..., None] * ds - g["y_s"][..., None] * dt) / jac[..., None],
            (g["x_s"][..., None] * dt - g["x_t"][..., None] * ds) / jac[..., None],
        )

    n = len(r)
    size = g["size"]
    f = state.fprof_eq[state.vertex].reshape(n, 16) * size
    a3 = state.values[state.vertex, 0, :, 0].reshape(n, 16) * size

    def sample(coeff, basis):
        out = np.zeros_like(r)
        for k in range(16):
            out += coeff[:, k, None] * g[basis][None, :, k]
        return out

    psi = sample(a3, "H")
    dr, dz = gradients(sample(a3, "H_s")[..., None], sample(a3, "H_t")[..., None])
    axis, boundary = g["psi_axis"], g["psi_bnd"]
    initial = state.initial_flux_width
    if initial is None:
        if state.index_now != 0:
            raise ValueError("Missing initial flux width")
        initial = float(boundary - axis)
    rank_one = None
    source_width = initial
    if rank_one_flux_width is not None:
        if not two_rank or state.index_now < 1:
            raise ValueError("A separate flux width requires a two-rank restart")
        if not math.isfinite(rank_one_flux_width) or rank_one_flux_width <= 0:
            raise ValueError("Expected a finite, positive rank-one flux width")
    if two_rank:
        # distribute_nodes_elements.f90 assigns whole block rows, not elements.
        cut = (int(state.index.max()) + 1) // 2
        rank_one = state.index[state.vertex].reshape(n, 16) >= cut
        if rank_one_flux_width is not None:
            source_width = np.where(rank_one[:, None, :], rank_one_flux_width, initial)
    source = current_source(
        r,
        psi,
        dr[..., 0],
        dz[..., 0],
        axis,
        boundary,
        source_width,
        rank_one,
        profile=profile,
        ff_coef6=ff_coef6,
    )
    if rank_one is None:
        source = np.broadcast_to(source[:, :, None, :], (n, 16, 16, 3))
    v, vs, vt = (g[key][None, :, :] * size[:, None, :] for key in ("H", "H_s", "H_t"))
    vr, vz = gradients(vs, vt)
    metrics = g["x_s"], g["x_t"], g["y_s"], g["y_t"]
    shape = g["eq_g"].shape
    data = {
        "r": r,
        "jac": jac,
        "f": sample(f, "H"),
        "source": source,
        "basis": np.stack((v, vr, vz), axis=-1),
        "q": _plane_fields(metrics, jac, g["eq_g"], g["eq_s"], g["eq_t"], g["eq_p"]),
        "psi_norm": (psi - axis) / (boundary - axis),
    }
    if history:
        coeff = state.deltas[state.vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, 3, 8)
        data["previous"] = _interpolate(coeff * size[:, :, None, None], g["H"], g["HZ"])
    if second:
        keys = ("ss", "st", "tt")
        basis = tuple(g["H_" + key][None, :, :] * size[:, None, :] for key in keys)
        h2 = _hessian(g, vs, vt, *basis, use_gradient=False)
        data["basis2"] = np.stack(h2, axis=-1)
        vrr, _, vzz = _hessian(g, vs, vt, *basis, use_gradient=True)
        data["test_lap"] = vr / r[..., None] + vrr + vzz
        q2 = _hessian(
            g,
            *(g["eq_" + key].reshape(n, 16, -1) for key in ("s", "t", *keys)),
            use_gradient=np.arange(state.n_plane * len(state.fields)) % len(state.fields) >= 3,
        )
        qp = gradients(g["eq_sp"].reshape(n, 16, -1), g["eq_tp"].reshape(n, 16, -1))
        data["q2"] = np.stack([a.reshape(shape) for a in (*q2, *qp, g["eq_pp"])], axis=-2)
        # The curl uses the instantaneous flux width divided by its initial
        # value. The current drive above uses the inverse ratio.
        width = boundary - axis
        _, df, _, tabulated = _profile((psi - axis) / width, width, profile, ff_coef6)
        df = np.broadcast_to(df[..., None], source.shape[:-1])
        if rank_one is not None:
            df = np.where(rank_one[:, None, :], tabulated[..., None], df)
        data["fprime"] = df
        ratio = np.asarray(width / source_width)
        data["grad_f"] = ratio[..., None] * np.stack((dr, dz), axis=-1) * df[..., None]
    return data, initial
