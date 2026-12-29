"""Binary64 preprocessing for the circular tearing and internal kink kernels.

Provides pure-JAX device preprocessing (vectorized over operators via vmap and
fori_loop) plus host dict wrappers matching the original array layout.
"""

import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from .compensated import determinant, rounded
from .flux import _axis_flux, _boundary_flux_device, _diverted_locations, flux_search
from .fourier import Spectrum, synthesize, validate_spectrum
from .layout import StateGeometryError
from .restart import Restart

_BASIS_DS = np.array([0, 1, 0, 3, 2, 0], dtype=np.int32)[:, None]
_BASIS_DT = np.array([0, 0, 1, 3, 0, 2], dtype=np.int32)[:, None]
_BASIS_U = np.array([0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0], dtype=np.int32)[None, :]
_BASIS_V = np.array([0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.int32)[None, :]
_BASIS_I = _BASIS_U + np.tile(np.array([0, 1, 0, 1], dtype=np.int32), 4)[None, :]
_BASIS_J = _BASIS_V + np.tile(np.array([0, 0, 1, 1], dtype=np.int32), 4)[None, :]
_SWAP_S = (_BASIS_DS == 1) & (_BASIS_I == 1) & (_BASIS_V == 2)
_SWAP_T = (_BASIS_DT == 1) & (_BASIS_J == 1) & (_BASIS_U == 2)
_ALT_S = (_BASIS_DS == 2) & (_BASIS_I == 2) & (_BASIS_J == 1)
_ALT_T = (_BASIS_DT == 2) & (_BASIS_I == 1) & (_BASIS_J == 2)
_DEGREE_FIRST = np.arange(16, dtype=np.int32).reshape(4, 4).T.ravel()


def _line_jax(x):
    a = x - 1.0
    a2 = a * a
    x2 = x * x
    one = jnp.ones_like(x)
    c = jnp.array(
        [
            [1.0, 3.0, -1.0, -3.0],
            [6.0, 3.0, -6.0, -3.0],
            [6.0, 6.0, -6.0, -6.0],
            [6.0, 3.0, -6.0, -3.0],
        ],
        dtype=jnp.float64,
    )
    f1 = jnp.array(
        [
            [a2, a2, x2, a],
            [a, a, a, x],
            [
                (2.0 * x) - 1.0,
                rounded(3.0 * x) - 2.0,
                (2.0 * x) - 1.0,
                rounded(3.0 * x) - 1.0,
            ],
            [a, 1.0 - (4.0 * x) + rounded(3.0 * x2), a, x],
        ],
        dtype=jnp.float64,
    )
    f2 = jnp.array(
        [
            [1.0 + (2.0 * x), x, (2.0 * x) - 3.0, x2],
            [x, rounded(3.0 * x) - 1.0, x, rounded(3.0 * x) - 2.0],
            [one, one, one, one],
            [x, one, x, rounded(3.0 * x) - 2.0],
        ],
        dtype=jnp.float64,
    )
    return c, f1, f2


def _basis_jax(s, t):
    """Vectorized pure-JAX cubic basis matching mod_basisfunctions.f90 rounding."""
    rc, ra, rb = _line_jax(s)
    cc, cd, ce = _line_jax(t)
    ca, a, b = rc[_BASIS_DS, _BASIS_I], ra[_BASIS_DS, _BASIS_I], rb[_BASIS_DS, _BASIS_I]
    cb, c, d = cc[_BASIS_DT, _BASIS_J], cd[_BASIS_DT, _BASIS_J], ce[_BASIS_DT, _BASIS_J]
    a_sw, b_sw = jnp.where(_SWAP_S, b, a), jnp.where(_SWAP_S, a, b)
    c_sw, d_sw = jnp.where(_SWAP_T, d, c), jnp.where(_SWAP_T, c, d)
    alt_s = 3.0 - rounded(6.0 * s)
    alt_t = 3.0 - rounded(6.0 * t)
    ca = jnp.where(_ALT_S, 2.0, ca)
    a_sw = jnp.where(_ALT_S, alt_s, a_sw)
    cb = jnp.where(_ALT_T, 2.0, cb)
    c_sw = jnp.where(_ALT_T, alt_t, c_sw)
    return ((((ca * cb) * a_sw) * b_sw) * c_sw) * d_sw


def _axis_flux_device(psi16, rz16, points, basis):
    """Pure-JAX vmap + fori_loop magnetic axis finder matching find_axis.f90."""
    order = jnp.asarray(_DEGREE_FIRST)
    coeff = jnp.concatenate((psi16[..., None], rz16), axis=-1)

    def accum_grad(idx, acc):
        i = order[idx]
        return acc + (basis[1:3, None, :, i, None] * coeff[None, :, i, None, :])

    partials = jax.lax.fori_loop(0, 16, accum_grad, jnp.zeros((2, psi16.shape[0], 16, 3)))
    ps, xs, ys = partials[0, :, :, 0], partials[0, :, :, 1], partials[0, :, :, 2]
    pt, xt, yt = partials[1, :, :, 0], partials[1, :, :, 1], partials[1, :, :, 2]
    jac = (xs * yt) - (xt * ys)
    px = ((ps * yt) - (pt * ys)) / jac
    py = ((pt * xs) - (ps * xt)) / jac
    score = jnp.sqrt((px * px) + (py * py))
    starts = points[jnp.argmin(score, axis=1)]

    def newton(p16, start):
        def step(_, carry):
            point, done, saved_val = carry
            h = _basis_jax(point[0], point[1])
            flux = jax.lax.fori_loop(
                0, 16, lambda i, acc: acc + rounded(p16[i] * h[:, i]), jnp.zeros(6)
            )
            val, ds, dt, st, ss, tt = flux
            hit_res = (~done) & (jnp.abs(ds) + jnp.abs(dt) <= 1e-16)
            det = determinant(tt, st, st, ss)
            num = jnp.array([determinant(st, tt, ds, dt), determinant(st, ss, dt, ds)])
            ch = jnp.where(det == 0, -jnp.array([ds, dt]), num / jnp.where(det == 0, 1.0, det))
            trial = jnp.clip(point + jnp.clip(ch, -0.25, 0.25), 0.0, 1.0)
            done_after = done | hit_res | (jnp.abs(ch).sum() <= 1e-8)
            new_point = jnp.where(done | hit_res, point, trial)
            new_val = jnp.where(hit_res, val, saved_val)
            return new_point, done_after, new_val

        point, conv, saved_val = jax.lax.fori_loop(0, 20, step, (start, jnp.bool_(False), jnp.nan))
        h0 = _basis_jax(point[0], point[1])[0]
        eval_val = jax.lax.fori_loop(
            0, 16, lambda i, acc: acc + rounded(p16[i] * h0[i]), jnp.float64(0.0)
        )
        return jnp.where(jnp.isnan(saved_val), eval_val, saved_val), conv

    vals, conv = jax.vmap(newton)(psi16, starts)
    scores = jnp.where(conv, score.min(axis=1), jnp.inf)
    return jnp.where(jnp.isfinite(scores.min()), vals[jnp.argmin(scores)], jnp.nan)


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
    # Keep object/Fraction compatibility for magnetic._rule().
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


@lru_cache(maxsize=1)
def _quadrature():
    q = np.array([0.0694318442029735, 0.3300094782075720, 0.6699905217924280, 0.9305681557970265])
    points = np.stack((np.repeat(q, 4), np.tile(q, 4)), axis=1)
    return points, _basis(*points.T)


@lru_cache(maxsize=32)
def _plane_basis(n_tor=3, n_plane=4, n_period=1, modes=None):
    """Tabulate a mean and real cosine/sine pairs over one toroidal period."""
    numbers = validate_spectrum(n_tor, n_plane, n_period, modes)
    if (n_tor, n_plane, n_period) != (3, 4, 1):
        k = np.asarray(numbers[1:])[:, None]
        phase = (2 * np.pi / n_plane) * (k // n_period) * np.arange(n_plane)
        hz = np.ones((n_tor, n_plane))
        hp = np.zeros_like(hz)
        hz[1::2], hz[2::2] = np.cos(phase), np.sin(phase)
        hp[1::2], hp[2::2] = -k * hz[2::2], k * hz[1::2]
        return hz, hp
    angle = math.pi * np.arange(4) / 2
    c = np.array([math.cos(a) for a in angle], dtype=np.float64)
    s = np.array([math.sin(a) for a in angle], dtype=np.float64)
    return np.stack((np.ones(4), c, s)), np.stack((np.zeros(4), -s, c))


def _coordinates_device(rz, h):
    """Map the grid in serial vertex and degree order on the JAX device."""
    zero = jnp.zeros((rz.shape[0], 16, 2), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, 16, lambda i, acc: acc + rounded(rz[:, i, None, :] * h[None, :, i, None]), zero
    )


def _interpolate_device(coeff, h, modes):
    """Interpolate a state or its history in Fortran FP64 accumulation order."""
    zero = jnp.zeros((coeff.shape[0], 16, 4, coeff.shape[-1]), dtype=jnp.float64)

    def add(i, acc):
        hi = h[None, :, i, None, None]
        # The four cardinal planes require the same equilibrium products
        # before applying the signs of the sine and cosine perturbations.
        for mode in range(3):
            value = rounded(coeff[:, i, mode, None, None, :] * hi)
            acc += rounded(value * modes[mode, :, None])
        return acc

    return jax.lax.fori_loop(0, 16, add, zero)


def _transport_device(temperature):
    t = jnp.abs(temperature)
    cold = t < 1e-8
    offset = jnp.minimum(t - 1e-8, 0.0) / 5e-9
    t = jnp.where(cold, 5e-9 + 5e-9 * jnp.exp(offset), t)
    t_scaled = t / 1e-6
    value = 1.0 / (t_scaled * jnp.sqrt(t_scaled))
    slope = 1.0 / (t * t * jnp.sqrt(t))
    scale = 1e-6 * math.sqrt(1e-6)
    return {
        "eta_T": 1e-6 * value,
        "visco_T": 1e-7 * value,
        "deta_dT": -1e-6 * 1.5 * slope * scale,
        "dvisco_dT": -1e-7 * 1.5 * slope * scale,
    }


def _current_device(r, psi, axis, boundary):
    """Fixed FF' and temperature profiles from tear_circ_199 at unit density."""
    width = boundary - axis
    norm = jnp.clip((psi - axis) / width, 0.0, 2.0)
    ffprime = 1.173 * (1.0 - norm) + 1.0 / jnp.cosh(norm - 10.0) ** 2 / 2.0 / width
    profile = (1e-6 - 1e-8) * (1.0 - 0.8 * norm)
    derivative = (1e-6 - 1e-8) * (-0.8) / width
    attenuation = 0.5 - 0.5 * jnp.tanh(norm - 5.0)
    d_attenuation = -1.0 / jnp.cosh(norm - 5.0) ** 2 / 2.0 / width
    return ffprime - r * r * (derivative * attenuation + profile * d_attenuation)


def _sample_planes(coeff, basis, n_plane, n_period, derivative=0, modes=None):
    slots = jnp.einsum("...qi,eihf->...eqfh", basis, coeff)
    return synthesize(slots, n_plane, n_period, derivative=derivative, modes=modes).swapaxes(-1, -2)


def interpolate_planes_device(
    values,
    x,
    vertex,
    size,
    boundary,
    *,
    second=False,
    n_plane=4,
    n_period=1,
    modes=None,
    element_ids=None,
):
    """Pure-JAX point data in (element, ms*4+mt, plane, field) order."""
    n = vertex.shape[0]
    basis = jnp.asarray(_quadrature()[1])
    n_tor = values.shape[1]
    hz_np, hp_np = _plane_basis(n_tor, n_plane, n_period, modes)
    hz = jnp.asarray(hz_np)
    hp = jnp.asarray(hp_np)

    size_flat = size.reshape(n, 16)
    rz_grid = x[vertex] * size[..., None]
    rz_flat = rz_grid.reshape(n, 16, 2)
    psi_grid = values[vertex, 0, :, 0] * size
    edges = boundary[vertex] if boundary.ndim == 1 else boundary
    if edges.shape[1] == 3:
        locations, saddles = _diverted_locations(psi_grid, rz_grid, edges, include_saddles=True)
        axis, bound, has_outer = locations[0], locations[3], jnp.array(True)
    else:
        bound, has_outer = _boundary_flux_device(psi_grid, edges)
        axis = None
    if axis is None and (n_tor, n_plane, n_period) == (3, 4, 1):
        # Keep ordered arithmetic for the original four-plane captures.
        axis = _axis_flux_device(
            psi_grid.reshape(n, 16), rz_flat, jnp.asarray(_quadrature()[0]), basis
        )
        axis = jax.lax.cond(
            jnp.isfinite(axis) & (axis < bound),
            lambda: axis,
            lambda: _axis_flux(psi_grid, rz_grid, bound),
        )
    elif axis is None:
        axis = _axis_flux(psi_grid, rz_grid, bound)
    valid_flux = jnp.isfinite(axis) & jnp.isfinite(bound) & (axis < bound)

    # Flux limits are global. Restrict the much larger Fourier transforms
    # and quadrature data to the elements incident on this device's rows.
    if element_ids is not None:
        vertex = vertex[element_ids]
        size_flat, rz_flat = size_flat[element_ids], rz_flat[element_ids]
        n = len(element_ids)
    vals = values[vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, n_tor, -1)
    coeff = vals * size_flat[:, :, None, None]

    out = {
        "size": size_flat,
        "HZ": hz,
        "HZ_p": hp,
        "psi_axis": axis,
        "psi_bnd": bound,
    }
    if edges.shape[1] == 3:
        out["saddles"] = saddles

    if second:
        mode = (jnp.arange(n_tor) + 1) // 2 * n_period
        if modes is not None:
            mode = jnp.asarray(modes)[(jnp.arange(n_tor) + 1) // 2]
        hpp = -hz * (mode[:, None] ** 2)
        geom_names = ("g", "s", "t", "st", "ss", "tt")
        geom_basis = basis
        field_names = ("g", "s", "t", "p", "st", "ss", "tt", "sp", "tp", "pp")
        field_basis = basis[jnp.array([0, 1, 2, 0, 3, 4, 5, 1, 2, 0])]
        field_modes = jnp.stack((hz, hz, hz, hp, hz, hz, hz, hp, hp, hpp), axis=0)
    else:
        geom_names = ("g", "s", "t")
        geom_basis = basis[:3]
        field_names = ("g", "s", "t", "p")
        field_basis = basis[jnp.array([0, 1, 2, 0])]
        field_modes = jnp.stack((hz, hz, hz, hp), axis=0)

    geom_all = jax.vmap(_coordinates_device, in_axes=(None, 0))(rz_flat, geom_basis)
    for idx, name in enumerate(geom_names):
        out["H" if name == "g" else "H_" + name] = geom_basis[idx]
        out["x_" + name] = geom_all[idx, :, :, 0]
        out["y_" + name] = geom_all[idx, :, :, 1]

    if (n_tor, n_plane, n_period) == (3, 4, 1):
        eq_all = jax.vmap(_interpolate_device, in_axes=(None, 0, 0))(
            coeff, field_basis, field_modes
        )
        for idx, name in enumerate(field_names):
            out["eq_" + name] = eq_all[idx]
    else:
        samples = _sample_planes(coeff, geom_basis, n_plane, n_period, modes=modes)
        for idx, name in enumerate(geom_names):
            out["eq_" + name] = samples[idx]
        if second:
            out["eq_p"], out["eq_sp"], out["eq_tp"] = _sample_planes(
                coeff, basis[:3], n_plane, n_period, 1, modes=modes
            )
            out["eq_pp"] = _sample_planes(coeff, basis[0], n_plane, n_period, 2, modes=modes)
        else:
            out["eq_p"] = _sample_planes(coeff, basis[0], n_plane, n_period, 1, modes=modes)

    out["xjac"] = determinant(out["x_s"], out["x_t"], out["y_s"], out["y_t"])
    return out, has_outer, valid_flux


def ordered_inputs_device(
    values, x, vertex, size, boundary, *, n_plane=4, n_period=1, modes=None, element_ids=None
):
    """Pure-JAX fixed Model 199 transport coefficients and equilibrium current."""
    out, has_outer, valid_flux = interpolate_planes_device(
        values,
        x,
        vertex,
        size,
        boundary,
        second=False,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
        element_ids=element_ids,
    )
    out["current_source"] = _current_device(
        out["x_g"], out["eq_g"][:, :, 0, 0], out["psi_axis"], out["psi_bnd"]
    )
    out.update(_transport_device(out["eq_g"][..., 5]))
    if (values.shape[1], n_period) != (3, 1) or modes is not None:
        out["spectrum"] = Spectrum(values.shape[1], n_period, modes)
    return out, has_outer, valid_flux


_jit_interpolate_planes = partial(
    jax.jit, static_argnames=("second", "n_plane", "n_period", "modes")
)(interpolate_planes_device)
_jit_ordered_inputs = jax.jit(
    ordered_inputs_device, static_argnames=("n_plane", "n_period", "modes")
)


def interpolate_planes(state: Restart, *, second=False) -> dict[str, np.ndarray]:
    """Compute point data in (element, ms*4+mt, plane, field) order.

    The circular case uses a limiter at s=1. The magnetic axis uses the constant harmonic of psi, while the
    Model 199 current profile samples the first plane including perturbations.
    Model 710 optionally needs the Hessian for the curl of the magnetic field.
    """
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    out, has_outer, valid_flux = _jit_interpolate_planes(
        state.values,
        state.x,
        state.vertex,
        state.size,
        flux_search(state),
        second=second,
        n_plane=state.n_plane,
        n_period=state.n_period,
        modes=state.modes,
    )
    has_outer_val, valid_flux_val = jax.device_get((has_outer, valid_flux))
    if not bool(has_outer_val):
        raise ValueError("Expected at least one marked exterior boundary edge")
    if not bool(valid_flux_val):
        raise StateGeometryError("Expected the magnetic axis below the boundary flux")
    return jax.device_get(out)


def ordered_inputs(state: Restart) -> dict[str, np.ndarray]:
    """Prepare the fixed model 199 transport coefficients and equilibrium current."""
    if state.model != 199:
        raise ValueError("Expected model 199")
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    out, has_outer, valid_flux = _jit_ordered_inputs(
        state.values,
        state.x,
        state.vertex,
        state.size,
        flux_search(state),
        n_plane=state.n_plane,
        n_period=state.n_period,
        modes=state.modes,
    )
    has_outer_val, valid_flux_val = jax.device_get((has_outer, valid_flux))
    if not bool(has_outer_val):
        raise ValueError("Expected at least one marked exterior boundary edge")
    if not bool(valid_flux_val):
        raise StateGeometryError("Expected the magnetic axis below the boundary flux")
    return jax.device_get(out)


def _surface_tree(coeff, center, axis_flux, width):
    """Index cells in sqrt(normalized flux) and geometric polar angle."""
    from scipy.spatial import cKDTree

    middle = _basis(0.5, 0.5)[0] @ coeff
    offset = middle[:, :2] - center
    rho = np.sqrt(np.maximum(0.0, (middle[:, 2] - axis_flux) / width))
    return cKDTree(offset * (rho / np.maximum(1.0e-20, np.linalg.norm(offset, axis=1)))[:, None])


def _intersections(coeff, tree, center, direction, fraction, width, *, outward=False):
    """Intersect radial rays with the bicubic isoflux curves.

    Newton's equations in (s,t) fix flux and the displacement perpendicular
    to the ray. Trying adjacent elements handles roots at a seam without
    extrapolating an element polynomial beyond its domain. With outward=True,
    keep only intersections where flux increases along the ray and select the
    innermost crossing, excluding disconnected private-flux branches.
    """
    target = fraction[:, None] * direction
    normal = direction[:, ::-1] * np.array([-1.0, 1.0])
    _, candidates = tree.query(target, k=min(len(coeff), 24 if outward else 12))
    candidates = candidates.reshape(len(target), -1)
    nc = candidates.shape[1]
    patches = coeff[candidates.ravel()]
    point = np.full((len(patches), 2), 0.5)
    ray = np.repeat(direction, nc, axis=0)
    side = np.repeat(normal, nc, axis=0)
    psi = np.repeat(width * (fraction**2 - 1.0), nc)
    for iteration in range(16):
        data = np.einsum("dqi,qif->dqf", _basis(*point.T), patches)
        value, ds, dt = data[:3]
        error = value[:, 2] - psi
        offset = ((value[:, :2] - center) * side).sum(axis=1)
        along = ((value[:, :2] - center) * ray).sum(axis=1)
        valid = along > 0
        if outward:
            rs, zs, ps = ds.T
            rt, zt, pt = dt.T
            jac = rs * zt - rt * zs
            radial = ((ps * zt - pt * zs) * ray[:, 0] + (pt * rs - ps * rt) * ray[:, 1]) / np.where(
                jac > 0, jac, 1.0
            )
            valid = valid & (jac > 0) & (radial > 0)
        residual = np.where(valid, np.hypot(error / width, offset), np.inf).reshape(-1, nc)
        if iteration == 15 or (not outward and np.all(residual.min(axis=1) < 1.0e-12)):
            break
        us = (ds[:, :2] * side).sum(axis=1)
        ut = (dt[:, :2] * side).sum(axis=1)
        det = ds[:, 2] * ut - dt[:, 2] * us
        delta = np.stack((dt[:, 2] * offset - ut * error, us * error - ds[:, 2] * offset), axis=1)
        delta = np.divide(delta, det[:, None], out=np.zeros_like(delta), where=det[:, None] != 0)
        point = np.clip(point + np.clip(delta, -0.5, 0.5), 0.0, 1.0)
    if np.any(residual.min(axis=1) > 1.0e-8):
        raise ValueError("Could not find closed flux surfaces on all rays")
    if outward:
        choice = np.argmin(np.where(residual < 1.0e-8, along.reshape(-1, nc), np.inf), axis=1)
    else:
        choice = np.argmin(residual, axis=1)
    take = np.arange(len(target)) * nc + choice
    return data[:, take], candidates.ravel()[take], point[take]
