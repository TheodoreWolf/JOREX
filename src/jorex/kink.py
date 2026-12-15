"""Equilibrium field and current drive for the circular Model 710 examples."""

import math
from enum import Enum
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from .compensated import two_product
from .equilibrium import _jit_circular_fluxes
from .ordered_inputs import _interpolate_device, interpolate_planes_device
from .restart import Restart

_rounded = jax.lax.optimization_barrier


def _exact_rsqrt(x):
    """Correctly rounded binary64 x**(-1/2) on both CPU and GPU."""
    y = 1.0 / jnp.sqrt(x)
    y2_hi, y2_lo = two_product(y, y)
    p_hi, p_lo = two_product(x, y2_hi)
    err = (1.0 - p_hi) - p_lo - _rounded(x * y2_lo)
    return y + _rounded(_rounded(0.5 * y) * err)


def _exact_tanh_neg(z):
    """High-accuracy tanh(z) for negative z (e.g. norm - 5 in [-5, -3])."""
    e = jnp.exp(2.0 * z)
    return -1.0 + _rounded(2.0 * e) / (1.0 + e)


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
    f = np.sqrt(square)
    grid = 1.5 * np.arange(300) / 299
    j = np.searchsorted(x, grid, side="right").clip(1, len(x) - 1)
    weight = (x[j] - grid) / (x[j] - x[j - 1])
    y = np.where(grid > 1, f[-1], f[j] + (f[j - 1] - f[j]) * weight)
    return grid, y, _derivative(grid, y)


def _profile_device(norm, width, grid, y, dy, f0):
    j = jnp.clip(jnp.searchsorted(grid, norm), 1, grid.shape[0] - 1)
    t = (norm - grid[j - 1]) / (grid[j] - grid[j - 1])
    fm = _rounded(y[j - 1] * (1.0 - t)) + _rounded(y[j] * t)
    dfm = _rounded(dy[j - 1] * (1.0 - t)) + _rounded(dy[j] * t)
    f2 = _rounded(width * (_rounded(fm * fm) - f0**2)) + f0**2
    f = jnp.sqrt(f2)
    df = _exact_rsqrt(f2) * _rounded(fm * dfm)
    return f, df, fm, dfm


def current_source_device(
    r,
    psi,
    psi_r,
    psi_z,
    axis,
    boundary,
    initial_width,
    rank_one,
    *,
    grid,
    y,
    dy,
    f0,
    t0,
    t1,
):
    """Evaluate the equilibrium current in (R,Z,phi) order on device, with Jp scaled by R."""
    width = boundary - axis
    norm = (psi - axis) / width
    f, df, numerical_f, numerical_df = _profile_device(norm, width, grid, y, dy, f0)
    norm = jnp.clip(norm, 0.0, 2.0)
    atten = 0.5 - _rounded(0.5 * _exact_tanh_neg(norm - 5.0))
    datten = -1.0 / _rounded(jnp.cosh(norm - 5.0) ** 2) / 2.0 / width

    def thermodynamic(core, edge, slope):
        profile = (core - edge) * (1.0 + _rounded(slope * norm))
        gradient = (core - edge) * slope / width
        return _rounded(profile * atten) + edge, _rounded(gradient * atten) + _rounded(
            profile * datten
        )

    rho, drho = thermodynamic(1.0, 0.1, -1.0)
    temp, dtemp = thermodynamic(t0, t1, -0.8)
    pressure_term = _rounded(r * r) * (_rounded(rho * dtemp) + _rounded(drho * temp))
    if rank_one is not None:
        f = jnp.where(rank_one[:, None, :], numerical_f[..., None], f[..., None])
        df = jnp.where(rank_one[:, None, :], numerical_df[..., None], df[..., None])
        psi_r, psi_z, r = psi_r[..., None], psi_z[..., None], r[..., None]
        pressure_term = pressure_term[..., None]
    jp = _rounded(f * df) + pressure_term
    jr = initial_width / width * psi_z * df / r
    jz = -initial_width / width * psi_r * df / r
    return jnp.stack((jr, jz, jp), axis=-1)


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
    grid, y, dy = _table(profile, ff_coef6)
    return np.asarray(
        current_source_device(
            jnp.asarray(r),
            jnp.asarray(psi),
            jnp.asarray(psi_r),
            jnp.asarray(psi_z),
            jnp.asarray(axis),
            jnp.asarray(boundary),
            jnp.asarray(initial_width),
            None if rank_one is None else jnp.asarray(rank_one),
            grid=jnp.asarray(grid),
            y=jnp.asarray(y),
            dy=jnp.asarray(dy),
            f0=profile.f0,
            t0=profile.t0,
            t1=profile.t1,
        )
    )


def _hessian_device(g, ds, dt, ss, st, tt, *, use_gradient):
    """Transform the Hessian in the order of the Model 710 geometry kernel."""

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
        correction = jnp.where(use_gradient, (grad / jac) * dj / jac, dj * grad / det2)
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


def _plane_fields_device(metrics, jac, value, ds, dt, dp):
    """Transform all four planes with the same gradient arithmetic."""
    xs, xt, ys, yt = (x[..., None, None] for x in metrics)
    dr = (_rounded(yt * ds) - _rounded(ys * dt)) / jac[..., None, None]
    dz = (_rounded(xs * dt) - _rounded(xt * ds)) / jac[..., None, None]
    return jnp.stack((value, dr, dz, dp), axis=-2)


def _sample_device(coeff, basis):
    zero = jnp.zeros((coeff.shape[0], 16), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, 16, lambda k, acc: acc + _rounded(coeff[:, k, None] * basis[None, :, k]), zero
    )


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
    if (state.n_tor, state.n_period, state.n_plane) != (3, 1, 4):
        raise ValueError("Expected three harmonics and four planes in one period")
    axis, boundary, has_outer = _jit_circular_fluxes(
        state.values, state.x, state.vertex, state.size, state.boundary
    )
    if not bool(has_outer):
        raise ValueError("Expected a circular mesh with boundary 2 on s=1")
    axis_val, bound_val = float(axis), float(boundary)
    if not math.isfinite(axis_val) or not math.isfinite(bound_val) or not axis_val < bound_val:
        raise ValueError("Expected the magnetic axis below the boundary flux")
    width = bound_val - axis_val
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Expected a finite, positive restart flux width")
    return width


def kink_inputs_device(
    values,
    deltas,
    x,
    fprof_eq,
    vertex,
    size,
    boundary,
    index,
    initial_flux_width,
    rank_one_flux_width,
    grid,
    y,
    dy,
    *,
    two_rank,
    second,
    history,
    f0,
    t0,
    t1,
):
    """Pure-JAX point values, spatial derivatives, basis functions and frozen drive."""
    g, has_outer, valid_flux = interpolate_planes_device(
        values, x, vertex, size, boundary, second=second
    )
    r, jac = g["x_g"], g["xjac"]
    valid_geom = jnp.all(r > 0) & jnp.all(jac > 0)

    def gradients(ds, dt):
        return (
            (_rounded(g["y_t"][..., None] * ds) - _rounded(g["y_s"][..., None] * dt))
            / jac[..., None],
            (_rounded(g["x_s"][..., None] * dt) - _rounded(g["x_t"][..., None] * ds))
            / jac[..., None],
        )

    n = r.shape[0]
    size_flat = g["size"]
    f = fprof_eq[vertex].reshape(n, 16) * size_flat
    a3 = values[vertex, 0, :, 0].reshape(n, 16) * size_flat

    psi = _sample_device(a3, g["H"])
    dr, dz = gradients(
        _sample_device(a3, g["H_s"])[..., None], _sample_device(a3, g["H_t"])[..., None]
    )
    axis, bound = g["psi_axis"], g["psi_bnd"]
    initial = jnp.where(initial_flux_width > 0.0, initial_flux_width, bound - axis)
    rank_one = None
    source_width = initial
    if two_rank:
        cut = (jnp.max(index) + 1) // 2
        rank_one = index[vertex].reshape(n, 16) >= cut
        source_width = jnp.where(
            rank_one_flux_width > 0.0,
            jnp.where(rank_one[:, None, :], rank_one_flux_width, initial),
            initial,
        )
    source = current_source_device(
        r,
        psi,
        dr[..., 0],
        dz[..., 0],
        axis,
        bound,
        source_width,
        rank_one,
        grid=grid,
        y=y,
        dy=dy,
        f0=f0,
        t0=t0,
        t1=t1,
    )
    if rank_one is None:
        source = jnp.broadcast_to(source[:, :, None, :], (n, 16, 16, 3))
    v, vs, vt = (g[key][None, :, :] * size_flat[:, None, :] for key in ("H", "H_s", "H_t"))
    vr, vz = gradients(vs, vt)
    metrics = g["x_s"], g["x_t"], g["y_s"], g["y_t"]
    shape = g["eq_g"].shape
    data = {
        "r": r,
        "jac": jac,
        "f": _sample_device(f, g["H"]),
        "source": source,
        "basis": jnp.stack((v, vr, vz), axis=-1),
        "q": _plane_fields_device(metrics, jac, g["eq_g"], g["eq_s"], g["eq_t"], g["eq_p"]),
        "psi_norm": (psi - axis) / (bound - axis),
    }
    if history:
        coeff = deltas[vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, 3, 8)
        data["previous"] = _interpolate_device(coeff * size_flat[:, :, None, None], g["H"], g["HZ"])
    if second:
        keys = ("ss", "st", "tt")
        basis_2 = tuple(g["H_" + key][None, :, :] * size_flat[:, None, :] for key in keys)
        h2 = _hessian_device(g, vs, vt, *basis_2, use_gradient=False)
        data["basis2"] = jnp.stack(h2, axis=-1)
        vrr, _, vzz = _hessian_device(g, vs, vt, *basis_2, use_gradient=True)
        data["test_lap"] = vr / r[..., None] + vrr + vzz
        use_grad = jnp.arange(4 * 8) % 8 >= 3
        q2 = _hessian_device(
            g,
            *(g["eq_" + key].reshape(n, 16, -1) for key in ("s", "t", *keys)),
            use_gradient=use_grad,
        )
        qp = gradients(g["eq_sp"].reshape(n, 16, -1), g["eq_tp"].reshape(n, 16, -1))
        data["q2"] = jnp.stack([a.reshape(shape) for a in (*q2, *qp, g["eq_pp"])], axis=-2)
        width = bound - axis
        _, df, _, tabulated = _profile_device((psi - axis) / width, width, grid, y, dy, f0)
        df = jnp.broadcast_to(df[..., None], source.shape[:-1])
        if rank_one is not None:
            df = jnp.where(rank_one[:, None, :], tabulated[..., None], df)
        data["fprime"] = df
        ratio = width / source_width
        data["grad_f"] = ratio[..., None] * jnp.stack((dr, dz), axis=-1) * df[..., None]
    return data, initial, has_outer, valid_flux, valid_geom


_jit_kink_inputs = partial(
    jax.jit,
    static_argnames=("two_rank", "second", "history", "f0", "t0", "t1"),
)(kink_inputs_device)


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
    if (state.n_tor, state.n_period, state.n_plane) != (3, 1, 4):
        raise ValueError("Expected three harmonics and four planes in one period")
    initial = state.initial_flux_width
    if initial is None and state.index_now != 0:
        raise ValueError("Missing initial flux width")
    if rank_one_flux_width is not None:
        if not two_rank or state.index_now < 1:
            raise ValueError("A separate flux width requires a two-rank restart")
        if not math.isfinite(rank_one_flux_width) or rank_one_flux_width <= 0:
            raise ValueError("Expected a finite, positive rank-one flux width")
    grid, y, dy = _table(profile, ff_coef6)
    data, init_out, has_outer, valid_flux, valid_geom = _jit_kink_inputs(
        state.values,
        state.deltas,
        state.x,
        state.fprof_eq,
        state.vertex,
        state.size,
        state.boundary,
        state.index,
        jnp.float64(0.0 if initial is None else initial),
        jnp.float64(0.0 if rank_one_flux_width is None else rank_one_flux_width),
        grid,
        y,
        dy,
        two_rank=bool(two_rank),
        second=bool(second),
        history=bool(history),
        f0=profile.f0,
        t0=profile.t0,
        t1=profile.t1,
    )
    if not bool(has_outer):
        raise ValueError("Expected a circular mesh with boundary 2 on s=1")
    if not bool(valid_flux):
        raise ValueError("Expected the magnetic axis below the boundary flux")
    if not bool(valid_geom):
        raise ValueError("Model 710 requires positive R and element Jacobians")
    return jax.device_get(data), float(init_out)
