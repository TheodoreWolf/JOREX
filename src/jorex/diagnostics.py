"""Harmonic magnetic and kinetic energies in the order of diagnostics/energy.f90."""

import jax
import jax.numpy as jnp
import numpy as np

from .elements import gauss4
from .ordered_inputs import _quadrature
from .restart import Restart

_rounded = jax.lax.optimization_barrier


def _sample(coeff, h):
    """Interpolate the 16 scaled coefficients in vertex and degree order."""
    zero = jnp.zeros((len(coeff), 16, *coeff.shape[2:]), dtype=coeff.dtype)

    def add(i, total):
        return total + _rounded(coeff[:, i, None] * h[:, i, None, None])

    return jax.lax.fori_loop(0, 16, add, zero)


def _coords(rz, h):
    zero = jnp.zeros((rz.shape[0], 16, 2), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, 16, lambda i, acc: acc + _rounded(rz[:, i, None, :] * h[None, :, i, None]), zero
    )


def _dot(a, b):
    products = _rounded(a * b)
    return products[..., 0] + products[..., 1] + products[..., 2]


def _terms(coeff, f, basis, r, xs, xt, ys, yt, jac, w):
    h, hs, ht = basis
    full = coeff.shape[-1] == 8
    count = 3 if full else 2
    ds = _sample(coeff[..., :count], hs)
    dt = _sample(coeff[..., :count], ht)
    dr = (_rounded(yt * ds) - _rounded(ys * dt)) / jac
    dz = (_rounded(xs * dt) - _rounded(xt * ds)) / jac
    if not full:
        rho = jnp.abs(_sample(coeff[:, :, :1, 4:5], h)[..., 0])
        grad2 = _rounded(dr * dr) + _rounded(dz * dz)
        mag = grad2[..., 0] * jac[..., 0] * w / r
        kin = rho * grad2[..., 1] * (r * r * r) * jac[..., 0] * w
        return mag, kin, None

    v = _sample(coeff, h)
    # d/dphi of (mean, cosine, sine) for one toroidal period.
    a = v[..., 1:3]
    dp = jnp.stack((jnp.zeros_like(a[:, :, 0]), a[:, :, 2], -a[:, :, 1]), axis=2)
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
    cross = _rounded(rho * _dot(velocity[:, :, :1], velocity))
    extra = 0.5 * factor * (cross + cross)
    return mag, kin, extra.at[:, :, 0].set(0.0)


def _total_device(terms):
    result = jnp.sum(terms.reshape(-1, 3), axis=0)
    return result.at[1:].multiply(0.5)


def _harmonic_energies_device(values, x, vertex, size, fprof_eq, basis):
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
    coeff = vals.reshape(n, 16, 3, -1) * size_flat[:, :, None, None]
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
    )
    if extra is not None:
        kin = jnp.stack((kin, extra), axis=-2)
    energy = jnp.stack((_total_device(mag), _total_device(kin)))
    return energy, valid_geom


_jit_harmonic_energies = jax.jit(_harmonic_energies_device)


def harmonic_energies(state: Restart) -> np.ndarray:
    """Return the (2, 3) binary64 table corresponding to HDF5 energies[-1].

    Rows are magnetic and kinetic energy, columns mean, cosine and sine.
    The sum of the last two columns is the corresponding n=1 energy.
    This uses the normalizations of the circular JOREK models, which
    differ between reduced and full MHD.
    """
    if state.model not in (199, 710) or (state.n_tor, state.n_period) != (3, 1):
        raise ValueError("Expected circular Model 199 or 710 with harmonics n=0,1")
    fprof = None
    if state.model == 710:
        if state.fprof_eq is None:
            raise ValueError("Model 710 requires Fprof_eq")
        fprof = state.fprof_eq
    basis = _quadrature()[1][:3]
    energy, valid_geom = jax.device_get(
        _jit_harmonic_energies(state.values, state.x, state.vertex, state.size, fprof, basis)
    )
    if not bool(valid_geom):
        raise ValueError("Expected positive R and element Jacobians")
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite harmonic energy")
    return energy
