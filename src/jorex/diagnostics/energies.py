"""Harmonic magnetic and kinetic energies in the order of diagnostics/energy.f90."""

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import gauss4
from ..core.fourier import differentiate, validate_spectrum
from ..core.layout import check_bool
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
        rho = _sample(coeff[:, :, :1, 4:5], h)[..., 0]
        # Use the symmetric derivative of |rho| at zero density.
        rho = jnp.where(rho == 0.0, 0.0, jnp.abs(rho))
        grad2 = (dr * dr) + (dz * dz)
        mag = grad2[..., 0] * jac[..., 0] * w / r
        kin = rho * grad2[..., 1] * (r * r * r) * jac[..., 0] * w
        return mag, kin, None

    v = _sample(coeff, h)
    dp = differentiate(v[..., 1:3].swapaxes(-1, -2), n_period, modes=modes).swapaxes(-1, -2)
    br = (dz[..., 0] - dp[..., 1]) / r
    bz = (dp[..., 0] - dr[..., 0]) / r
    bp = dr[..., 2] - dz[..., 1]
    bp = bp.at[:, :, 0].add(f)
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


@jax.jit
def _energy_geometry(x, vertex, size, fprof_eq, basis):
    n = vertex.shape[0]
    size_flat = size.reshape(n, 16)
    rz = x[vertex].reshape(n, 16, 2) * size_flat[..., None]
    geom = jax.vmap(_coords, in_axes=(None, 0))(rz, basis)
    r = geom[0, :, :, :1]
    xs, ys = geom[1, :, :, 0], geom[1, :, :, 1]
    xt, yt = geom[2, :, :, 0], geom[2, :, :, 1]
    jac = xs * yt - xt * ys
    valid_geom = jnp.all(r > 0) & jnp.all(jac > 0)
    f = None
    if fprof_eq is not None:
        profile = (fprof_eq[vertex].reshape(n, 16) * size_flat)[:, :, None, None]
        f = _sample(profile, basis[0])[:, :, 0, 0] / r[:, :, 0]
    weights = gauss4()[1]
    w = jnp.outer(weights, weights).reshape(16, 1)
    geometry = (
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
    return (vertex, size_flat, geometry), valid_geom


def _harmonic_energies_device(values, vertex, size_flat, geometry, n_period=1, modes=None):
    vals = values[vertex].transpose(0, 1, 3, 2, 4)
    coeff = vals.reshape(len(vertex), 16, values.shape[1], -1) * size_flat[:, :, None, None]
    mag, kin, extra = _terms(coeff, *geometry, n_period, modes)
    if extra is not None:
        kin = jnp.stack((kin, extra), axis=-2)
    return jnp.stack((_total_device(mag), _total_device(kin)))


_jit_harmonic_energies = jax.jit(_harmonic_energies_device, static_argnames=("n_period", "modes"))


def prepare_modal_energies(state: Restart, *, harmonic=False):
    """Prepare magnetic and kinetic energies for evolving coefficients on this mesh.

    The returned function maps values to a (2, n_modes) JAX array in
    state.mode_numbers order. Set harmonic=True to keep the cosine and
    sine columns separate, as in harmonic_energies.
    """
    check_bool(harmonic, "harmonic")
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    if state.model not in (199, 303, 401, 600, 710, 750) or state.values.shape != (
        len(state.x),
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
    mesh, valid_geom = _energy_geometry(
        *jax.device_put((state.x, state.vertex, state.size, fprof, _quadrature()[1][:3]))
    )
    if not bool(valid_geom):
        raise ValueError("Expected positive R and element Jacobians")
    n_period, modes = state.n_period, state.modes

    def energies(values: jax.Array) -> jax.Array:
        result = _jit_harmonic_energies(values, *mesh, n_period, modes)
        if harmonic:
            return result
        return jnp.concatenate((result[:, :1], result[:, 1::2] + result[:, 2::2]), axis=1)

    return energies


def harmonic_energies(state: Restart) -> np.ndarray:
    """Return the (2, n_tor) binary64 table corresponding to HDF5 energies[-1].

    Rows are magnetic and kinetic energy. The first column is the mean.
    Each subsequent cosine/sine pair sums to the energy of that mode.
    This uses the normalizations of the circular JOREK models, which
    differ between reduced and full MHD.
    """
    energies = prepare_modal_energies(state, harmonic=True)
    energy = jax.device_get(energies(state.values))
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite harmonic energy")
    return energy


def modal_energies(state: Restart) -> np.ndarray:
    """Sum the real cosine/sine pairs into energies in state.mode_numbers order."""
    result = harmonic_energies(state)
    return np.column_stack((result[:, 0], result[:, 1::2] + result[:, 2::2]))
