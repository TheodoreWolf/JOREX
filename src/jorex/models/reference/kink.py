"""Equilibrium field and current drive for the circular Model 710 examples."""

import math
from enum import Enum
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from ...core.compensated import determinant, rounded, two_product
from ...core.flux import flux_search, profile_flux
from ...core.fourier import Spectrum, validate_spectrum
from ...core.layout import StateGeometryError
from ...core.ordered_inputs import _interpolate_device, _sample_planes, interpolate_planes_device
from ...core.restart import Restart
from ...physics.bootstrap import _bootstrap_surfaces, _full_delta
from ...physics.profiles import EquilibriumProfiles
from ...physics.profiles import derivative as _derivative
from ...physics.stabilization import element_length

__all__ = [
    "CircularProfile",
    "current_source",
    "kink_inputs",
    "kink_inputs_device",
]


def _exact_rsqrt(x):
    """Refine the reciprocal square root using the product residual."""
    y = 1.0 / jnp.sqrt(x)
    y2_hi, y2_lo = two_product(y, y)
    p_hi, p_lo = two_product(x, y2_hi)
    err = (1.0 - p_hi) - p_lo - (x * y2_lo)
    return y + ((0.5 * y) * err)


def _exact_tanh_neg(z):
    """High-accuracy tanh(z) for negative z (e.g. norm - 5 in [-5, -3])."""
    e = jnp.exp(2.0 * z)
    return -1.0 + (2.0 * e) / (1.0 + e)


class CircularProfile(Enum):
    """Edge F, slope of the FF' polynomial and core and edge temperatures.

    These are the profiles in namelist/model710/{kink,tear}. Both use the
    same density, thermal slope, taper, FF' amplitude and edge perturbation.
    """

    KINK = 10.0, -1.0, 2e-3, 1e-8
    TEAR = 19.45, -0.7, 4.335e-4, 0.0

    def __init__(self, f0, slope, t0, t1):
        self.f0, self.slope, self.t0, self.t1 = f0, slope, t0, t1


@lru_cache(maxsize=32)
def _table(profile=CircularProfile.KINK, ff_coef6=1.0, *, diverted=False):
    """Integrate (F²)' = 2FF' on normalized flux and impose F(1) = F0.

    The denormalized edge perturbation uses FF_coef(9) = 1. Apply the
    midpoint test in mod_F_profile, including its retries before the first
    accepted sample. JOREK extrapolates to zero from the first two samples.
    On diverted grids integrate continuously across the separatrix up to
    normalized flux 2 instead of clamping F to F0 in the SOL.
    """

    if isinstance(profile, EquilibriumProfiles) and profile.fprofile is not None:
        return tuple(
            np.asarray(a)
            for a in (profile.fprofile.x, profile.fprofile.y, profile.fprofile._tables[:, 1])
        )

    def derivative(s):
        if isinstance(profile, EquilibriumProfiles):
            return -float(profile.ffprime.evaluate(s, 1.0, xp=np)[0])
        cosh = math.cosh(s - 10.0)
        return -(2.0 * (1.0 + profile.slope * s) + ff_coef6 / (cosh * cosh) / 2.0)

    limit = 2.0 if diverted else 1.0
    x, f2 = [], []
    flux, value = 0.0, profile.f0**2
    value_at_one = value
    step = 1e-6
    last = derivative(flux)
    reference = max(abs(last - derivative(1.0)), 1e-3)
    if diverted:
        reference = max(reference, abs(derivative(limit) - derivative(1.0)))
    while flux < limit:
        target = 1.0 if flux < 1.0 else limit
        edge = flux + step
        if edge > target:
            edge, step = target, target - flux
        current = derivative(edge)
        ff = derivative(edge - 0.5 * step)
        if edge < target:
            error = abs(ff - (current + last) / 2) / reference
            if error > 0.005 and step / 2 >= 1e-7:
                step /= 2
                continue
            if error < 1e-6 and step * 2 <= 1e-3:
                step *= 2
                continue
        flux, last = edge, current
        value += 2 * ff * step
        if flux == 1.0:
            value_at_one = value
            if diverted:
                step = 1e-6
        x.append(flux)
        f2.append(value)
    x = np.array(x)
    square = np.array(f2) + (profile.f0**2 - value_at_one)
    if not np.all(np.isfinite(square) & (square > 0)):
        raise ValueError("The integrated F profile must have positive finite F²")
    f = np.sqrt(square)
    grid = (2.0 * np.arange(400) / 399) if diverted else (1.5 * np.arange(300) / 299)
    j = np.searchsorted(x, grid, side="right").clip(1, len(x) - 1)
    weight = (x[j] - grid) / (x[j] - x[j - 1])
    y = f[j] + (f[j - 1] - f[j]) * weight
    if not diverted:
        y = np.where(grid > 1, f[-1], y)
    return grid, y, _derivative(grid, y)


@lru_cache(maxsize=32)
def _table_device_for(profile, ff_coef6, diverted, device):
    return jax.device_put(_table(profile, ff_coef6, diverted=diverted))


def _table_device(profile=CircularProfile.KINK, ff_coef6=1.0, *, diverted=False):
    """Cached device copy of the integrated F(psi_N) table."""
    target = jax.config.jax_default_device or jax.devices()[0]
    return _table_device_for(profile, ff_coef6, diverted, target)


def _profile_device(norm, width, grid, y, dy, f0):
    j = jnp.clip(jnp.searchsorted(grid, norm), 1, grid.shape[0] - 1)
    t = (norm - grid[j - 1]) / (grid[j] - grid[j - 1])
    fm = rounded(y[j - 1] * (1.0 - t)) + rounded(y[j] * t)
    dfm = rounded(dy[j - 1] * (1.0 - t)) + rounded(dy[j] * t)
    f2 = rounded(width * (rounded(fm * fm) - f0**2)) + f0**2
    f = jnp.sqrt(f2)
    df = _exact_rsqrt(f2) * (fm * dfm)
    # mod_F_profile preserves the sign of the imposed toroidal field.
    sign = jnp.where(f0 < 0, -1.0, 1.0)
    return sign * f, sign * df, fm, dfm


def _current_drive(
    r,
    psi,
    psi_r,
    psi_z,
    axis,
    boundary,
    initial_width,
    *,
    grid,
    y,
    dy,
    f0,
    t0,
    t1,
    profiles=None,
):
    """Evaluate the equilibrium current in (R,Z,phi) order on device, with Jp scaled by R."""
    width = boundary - axis
    norm = (psi - axis) / width
    if profiles is not None and profiles.fprofile is not None:
        # F is specified in field units on normalized flux. Unlike
        # integrated FFprime there is no flux-width scaling of F².
        f = profiles.fprofile.sample(norm, cubic=True)
        df = profiles.fprofile.sample(norm, 1, cubic=True) / width
        initial_width = width
    else:
        f, df, _, _ = _profile_device(norm, width, grid, y, dy, f0)
    norm = jnp.clip(norm, 0.0, 2.0)
    atten = 0.5 - rounded(0.5 * _exact_tanh_neg(norm - 5.0))
    datten = -1.0 / rounded(jnp.cosh(norm - 5.0) ** 2) / 2.0 / width

    def thermodynamic(core, edge, slope):
        profile = (core - edge) * (1.0 + rounded(slope * norm))
        gradient = (core - edge) * slope / width
        return rounded(profile * atten) + edge, rounded(gradient * atten) + rounded(
            profile * datten
        )

    if profiles is None:
        rho, drho = thermodynamic(1.0, 0.1, -1.0)
        temp, dtemp = thermodynamic(t0, t1, -0.8)
        dp = rounded(rho * dtemp) + rounded(drho * temp)
    else:
        dp = profiles.pressure_gradient(norm, width)
    pressure_term = rounded(rounded(r * r) * dp)
    jp = rounded(f * df) + pressure_term
    jr = initial_width / width * psi_z * df / r
    jz = -initial_width / width * psi_r * df / r
    return jnp.stack((jr, jz, jp), axis=-1), df, initial_width


def current_source(
    r,
    psi,
    psi_r,
    psi_z,
    axis,
    boundary,
    initial_width,
    *,
    profile=CircularProfile.KINK,
    ff_coef6=1.0,
    diverted=False,
):
    """Evaluate the equilibrium current in (R,Z,phi) order, with Jp scaled by R."""
    grid, y, dy = _table(profile, ff_coef6, diverted=diverted)
    return np.asarray(
        _current_drive(
            jnp.asarray(r),
            jnp.asarray(psi),
            jnp.asarray(psi_r),
            jnp.asarray(psi_z),
            jnp.asarray(axis),
            jnp.asarray(boundary),
            jnp.asarray(initial_width),
            grid=jnp.asarray(grid),
            y=jnp.asarray(y),
            dy=jnp.asarray(dy),
            f0=profile.f0,
            t0=profile.t0,
            t1=profile.t1,
            profiles=profile if isinstance(profile, EquilibriumProfiles) else None,
        )[0]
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
    """Transform all planes with the same gradient arithmetic."""
    xs, xt, ys, yt = (x[..., None, None] for x in metrics)
    dr = determinant(ds, dt, ys, yt) / jac[..., None, None]
    dz = determinant(xs, xt, ds, dt) / jac[..., None, None]
    return jnp.stack((value, dr, dz, dp), axis=-2)


def _sample_device(coeff, basis):
    zero = jnp.zeros((coeff.shape[0], 16), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, 16, lambda k, acc: acc + rounded(coeff[:, k, None] * basis[None, :, k]), zero
    )


def kink_inputs_device(
    values,
    deltas,
    x,
    fprof_eq,
    vertex,
    size,
    boundary,
    initial_flux_width,
    grid,
    y,
    dy,
    *,
    second,
    history,
    f0,
    t0,
    t1,
    profiles=None,
    bootstrap=None,
    keep_current=True,
    n_plane=4,
    n_period=1,
    modes=None,
    element_ids=None,
):
    """Pure-JAX point values, spatial derivatives, basis functions and frozen drive."""
    n_tor = values.shape[1]
    g, has_outer, valid_flux = interpolate_planes_device(
        values,
        x,
        vertex,
        size,
        boundary,
        second=second,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
        element_ids=element_ids,
    )
    all_vertex, all_size = vertex, size
    if element_ids is not None:
        vertex, size = vertex[element_ids], size[element_ids]
    r, jac = g["x_g"], g["xjac"]
    valid_geom = jnp.all(r > 0) & jnp.all(jac > 0)

    def gradients(ds, dt):
        return (
            determinant(ds, dt, g["y_s"][..., None], g["y_t"][..., None]) / jac[..., None],
            determinant(g["x_s"][..., None], g["x_t"][..., None], ds, dt) / jac[..., None],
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
    source, df, source_width = _current_drive(
        r,
        psi,
        dr[..., 0],
        dz[..., 0],
        axis,
        bound,
        initial,
        grid=grid,
        y=y,
        dy=dy,
        f0=f0,
        t0=t0,
        t1=t1,
        profiles=profiles,
    )
    df = df[..., None]
    source = jnp.broadcast_to(source[:, :, None, :], (n, 16, 16, 3))
    v, vs, vt = (g[key][None, :, :] * size_flat[:, None, :] for key in ("H", "H_s", "H_t"))
    vr, vz = gradients(vs, vt)
    metrics = g["x_s"], g["x_t"], g["y_s"], g["y_t"]
    shape = g["eq_g"].shape
    data = {
        "length": element_length(x[vertex, 0]),
        "r": r,
        "jac": jac,
        "f": _sample_device(f, g["H"]),
        "source": source,
        "basis": jnp.stack((v, vr, vz), axis=-1),
        "q": _plane_fields_device(metrics, jac, g["eq_g"], g["eq_s"], g["eq_t"], g["eq_p"]),
        "psi_norm": (psi - axis) / (bound - axis),
    }
    if "saddles" in g:
        data["profile_flux"] = profile_flux(data["psi_norm"], g["y_g"], g["saddles"])
    if bootstrap is not None:
        if profiles is None:
            raise ValueError("Bootstrap requires equilibrium profiles")
        surfaces = _bootstrap_surfaces(
            values[all_vertex, 0, :, 0] * all_size,
            x[all_vertex] * all_size[..., None],
            boundary,
            f0,
            bootstrap,
            fprof_eq[all_vertex] * all_size,
        )
        delta = _full_delta(
            data, dr[..., 0], dz[..., 0], axis, bound - axis, surfaces, profiles, bootstrap
        )
        base = source if keep_current else jnp.zeros_like(source)
        data["source"] = base.at[..., 2].add(delta[..., None])
    if profiles is not None and profiles.rotation is not None:
        profile = profiles.rotation
        if profile.table is not None or abs(profile.core) >= 1.0e-12:
            velocity, slope = profile.evaluate(data["psi_norm"], bound - axis)
            data["rotation"] = jnp.stack(
                (velocity, slope * dr[..., 0], slope * dz[..., 0]), axis=-1
            )
    legacy = (n_tor, n_plane, n_period) == (3, 4, 1)
    if not legacy:
        data["spectrum"] = Spectrum(n_tor, n_period, modes)
    if history:
        coeff = deltas[vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, n_tor, values.shape[-1])
        coeff = coeff * size_flat[:, :, None, None]
        data["previous"] = (
            _interpolate_device(coeff, g["H"], g["HZ"])
            if legacy
            else _sample_planes(coeff, g["H"], n_plane, n_period, modes=modes)
        )
    if second:
        keys = ("ss", "st", "tt")
        basis_2 = tuple(g["H_" + key][None, :, :] * size_flat[:, None, :] for key in keys)
        h2 = _hessian_device(g, vs, vt, *basis_2, use_gradient=False)
        data["basis2"] = jnp.stack(h2, axis=-1)
        vrr, _, vzz = _hessian_device(g, vs, vt, *basis_2, use_gradient=True)
        data["test_lap"] = vr / r[..., None] + vrr + vzz
        nf = values.shape[-1]
        use_grad = jnp.arange(n_plane * nf) % nf >= 3
        q2 = _hessian_device(
            g,
            *(g["eq_" + key].reshape(n, 16, -1) for key in ("s", "t", *keys)),
            use_gradient=use_grad,
        )
        qp = gradients(g["eq_sp"].reshape(n, 16, -1), g["eq_tp"].reshape(n, 16, -1))
        data["q2"] = jnp.stack([a.reshape(shape) for a in (*q2, *qp, g["eq_pp"])], axis=-2)
        width = bound - axis
        df = jnp.broadcast_to(df, source.shape[:-1])
        data["fprime"] = df
        ratio = width / source_width
        data["grad_f"] = ratio[..., None] * jnp.stack((dr, dz), axis=-1) * df[..., None]
    return data, initial, has_outer, valid_flux, valid_geom


_jit_kink_inputs = partial(
    jax.jit,
    static_argnames=(
        "second",
        "history",
        "f0",
        "t0",
        "t1",
        "profiles",
        "bootstrap",
        "keep_current",
        "n_plane",
        "n_period",
        "modes",
    ),
)(kink_inputs_device)


def kink_inputs(
    state: Restart,
    *,
    second=False,
    history=False,
    profile=CircularProfile.KINK,
    ff_coef6=1.0,
    bootstrap=None,
    keep_current=True,
):
    """Prepare point values, spatial derivatives, basis functions and frozen drive."""
    if not state.full_mhd or state.fprof_eq is None:
        raise ValueError("Model 710 requires Fprof_eq")
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    initial = state.initial_flux_width
    if initial is None and state.index_now != 0:
        raise ValueError("Missing initial flux width")
    grid, y, dy = _table(profile, ff_coef6, diverted=state.regions is not None)
    data, init_out, has_outer, valid_flux, valid_geom = _jit_kink_inputs(
        state.values,
        state.deltas,
        state.x,
        state.fprof_eq,
        state.vertex,
        state.size,
        flux_search(state),
        jnp.float64(0.0 if initial is None else initial),
        grid,
        y,
        dy,
        second=bool(second),
        history=bool(history),
        f0=profile.f0,
        t0=profile.t0,
        t1=profile.t1,
        profiles=profile if isinstance(profile, EquilibriumProfiles) else None,
        bootstrap=bootstrap,
        keep_current=keep_current,
        n_plane=state.n_plane,
        n_period=state.n_period,
        modes=state.modes,
    )
    has_outer_val, valid_flux_val, valid_geom_val, init_val = jax.device_get(
        (has_outer, valid_flux, valid_geom, init_out)
    )
    if not bool(has_outer_val):
        raise ValueError("Expected at least one marked exterior boundary edge")
    if not bool(valid_flux_val):
        raise StateGeometryError("Expected the magnetic axis below the boundary flux")
    if not bool(valid_geom_val):
        raise ValueError("Model 710 requires positive R and element Jacobians")
    return jax.device_get(data), float(init_val)
