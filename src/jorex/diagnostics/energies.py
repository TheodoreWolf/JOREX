"""Harmonic magnetic and kinetic energies in the order of diagnostics/energy.f90."""

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import gauss4
from ..core.fourier import differentiate, validate_spectrum
from ..core.ordered_inputs import _quadrature
from ..core.restart import Restart


def _sample(coeff, h):
    """Interpolate the 16 scaled coefficients in vertex and degree order."""
    zero = jnp.zeros((len(coeff), 16, *coeff.shape[2:]), dtype=coeff.dtype)

    def add(i, total):
        return total + (coeff[:, i, None] * h[:, i, None, None])

    return jax.lax.fori_loop(0, 16, add, zero)


def _coords(rz, h):
    zero = jnp.zeros((rz.shape[0], 16, 2), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, 16, lambda i, acc: acc + (rz[:, i, None, :] * h[None, :, i, None]), zero
    )


def _dot(a, b):
    products = a * b
    return products[..., 0] + products[..., 1] + products[..., 2]


def _terms(coeff, f, basis, r, xs, xt, ys, yt, jac, w, n_period, modes):
    h, hs, ht = basis
    full = f is not None
    count = 3 if full else 2
    ds = _sample(coeff[..., :count], hs)
    dt = _sample(coeff[..., :count], ht)
    dr = ((yt * ds) - (ys * dt)) / jac
    dz = ((xs * dt) - (xt * ds)) / jac
    if not full:
        rho = jnp.abs(_sample(coeff[:, :, :1, 4:5], h)[..., 0])
        grad2 = (dr * dr) + (dz * dz)
        mag = grad2[..., 0] * jac[..., 0] * w / r
        kin = rho * grad2[..., 1] * (r * r * r) * jac[..., 0] * w
        return mag, kin, None

    v = _sample(coeff, h)
    dp = differentiate(v[..., 1:3].swapaxes(-1, -2), n_period, modes=modes).swapaxes(-1, -2)
    br = (dz[..., 0] - dp[..., 1]) / r
    bz = (dp[..., 0] - dr[..., 0]) / r
    bp = dr[..., 2] - dz[..., 1]
    bp = bp.at[:, :, 0].add(_sample(f, h)[:, :, 0, 0] / r[:, :, 0])
    factor = (2.0 * jnp.pi) * r * jac[..., 0] * w
    b = jnp.stack((br, bz, bp), axis=-1)
    mag = (0.5 * _dot(b, b)) * factor
    velocity = v[..., 3:6]
    rho = v[..., 6]
    kin = (0.5 * factor * rho[:, :, :1]) * _dot(velocity, velocity)
    # The density harmonic couples to the mean velocity. JOREK adds
    # this as a separate term after each Gauss point's kinetic energy.
    cross = rho * _dot(velocity[:, :, :1], velocity)
    extra = 0.5 * factor * (cross + cross)
    return mag, kin, extra.at[:, :, 0].set(0.0)


def _total_device(terms):
    result = jnp.sum(terms.reshape(-1, terms.shape[-1]), axis=0)
    return result.at[1:].multiply(0.5)


def _harmonic_energies_device(values, x, vertex, size, fprof_eq, basis, n_period=1, modes=None):
    n = vertex.shape[0]
    size_flat = size.reshape(n, 16)
    rz = x[vertex].reshape(n, 16, 2) * size_flat[..., None]
    geom = jax.vmap(_coords, in_axes=(None, 0))(rz, basis)
    r = geom[0, :, :, :1]
    xs, ys = geom[1, :, :, 0], geom[1, :, :, 1]
    xt, yt = geom[2, :, :, 0], geom[2, :, :, 1]
    jac = xs * yt - xt * ys
    valid_geom = jnp.all(r > 0) & jnp.all(jac > 0)
    f = (
        None
        if fprof_eq is None
        else (fprof_eq[vertex].reshape(n, 16) * size_flat)[:, :, None, None]
    )
    vals = values[vertex].transpose(0, 1, 3, 2, 4)
    coeff = vals.reshape(n, 16, values.shape[1], -1) * size_flat[:, :, None, None]
    weights = gauss4()[1]
    w = jnp.outer(weights, weights).reshape(16, 1)
    mag, kin, extra = _terms(
        coeff,
        f,
        basis,
        r,
        xs[:, :, None, None],
        xt[:, :, None, None],
        ys[:, :, None, None],
        yt[:, :, None, None],
        jac[:, :, None, None],
        w,
        n_period,
        modes,
    )
    if extra is not None:
        kin = jnp.stack((kin, extra), axis=-2)
    energy = jnp.stack((_total_device(mag), _total_device(kin)))
    return energy, valid_geom


_jit_harmonic_energies = jax.jit(_harmonic_energies_device, static_argnames=("n_period", "modes"))


def harmonic_energies(state: Restart) -> np.ndarray:
    """Return the (2, n_tor) binary64 table corresponding to HDF5 energies[-1].

    Rows are magnetic and kinetic energy. The first column is the mean.
    Each subsequent cosine/sine pair sums to the energy of that mode.
    This uses the normalizations of the circular JOREK models, which
    differ between reduced and full MHD.
    """
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    if state.model not in (199, 303, 401, 600, 710, 750) or state.values.shape[1:] != (
        state.n_tor,
        4,
        len(state.fields),
    ):
        raise ValueError(
            "Expected Model 199, 303, 401, 600, 710 or 750 with matching Fourier coefficients"
        )
    fprof = None
    if state.full_mhd:
        if state.fprof_eq is None:
            raise ValueError("Model 710 requires Fprof_eq")
        fprof = state.fprof_eq
    basis = _quadrature()[1][:3]
    energy, valid_geom = jax.device_get(
        _jit_harmonic_energies(
            state.values,
            state.x,
            state.vertex,
            state.size,
            fprof,
            basis,
            state.n_period,
            state.modes,
        )
    )
    if not bool(valid_geom):
        raise ValueError("Expected positive R and element Jacobians")
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite harmonic energy")
    return energy


def modal_energies(state: Restart) -> np.ndarray:
    """Sum the real cosine/sine pairs into energies in state.mode_numbers order."""
    result = harmonic_energies(state)
    return np.column_stack((result[:, 0], result[:, 1::2] + result[:, 2::2]))
