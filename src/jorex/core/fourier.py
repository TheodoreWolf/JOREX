"""Real toroidal synthesis, differentiation and weak-form projection."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np


@jax.tree_util.register_static
@dataclass(frozen=True)
class Spectrum:
    """Static metadata carried with plane data through vmap and chunking."""

    n_tor: int = 3
    n_period: int = 1
    modes: tuple[int, ...] | None = None


def physical_modes(n_tor, n_period, modes=None):
    """Physical toroidal numbers in storage order, including the mean."""
    if isinstance(n_period, bool) or not isinstance(n_period, Integral) or n_period < 1:
        raise ValueError("Require a positive integer n_period")
    if isinstance(n_tor, bool) or not isinstance(n_tor, Integral) or n_tor < 1 or n_tor % 2 == 0:
        raise ValueError("n_tor must be positive and odd")
    if modes is None:
        return tuple(i * n_period for i in range(n_tor // 2 + 1))
    if len(modes) != n_tor // 2 + 1:
        raise ValueError("modes must contain the mean and one number per n_tor pair")
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in modes):
        raise ValueError("modes must contain integer physical mode numbers")
    if modes[0] != 0 or any(a >= b for a, b in pairwise(modes)):
        raise ValueError("modes must be strictly increasing and start at zero")
    if any(i % n_period for i in modes):
        raise ValueError("modes must be multiples of n_period")
    return tuple(map(int, modes))


def _radix4(planes):
    """Return Re F0, Re F1, Im F1, Re F2 of the unnormalized forward DFT."""
    a, b, c, d = planes
    even = a + c
    odd = b + d
    return even + odd, a - c, d - b, even - odd


def cardinal_sum(p, n, k, kn, rp, rk):
    """Direct projection of a single element at 0, π/2, π and 3π/2.

    At each node only one of cos(phi) and sin(phi) is nonzero. Pairing
    opposite planes first treats the two axes identically, even for a
    perturbation small enough to be lost in a sum with the mean. The four
    inputs are the plain, trial-phi, test-phi and mixed products.
    """
    even, odd = p[0] + p[2], p[1] + p[3]
    cosine, sine = p[0] - p[2], p[1] - p[3]
    zz = even + odd
    zc, zs = cosine - (n[1] - n[3]), sine + (n[0] - n[2])
    cz, sz = cosine - (k[1] - k[3]), sine + (k[0] - k[2])
    cc, ss = even + (kn[1] + kn[3]), odd + (kn[0] + kn[2])
    cs = (n[0] + n[2]) - (k[1] + k[3])
    sc = (k[0] + k[2]) - (n[1] + n[3])
    size = p.shape[-1]
    blocks = jnp.stack((zz, zc, zs, cz, cc, cs, sz, sc, ss), axis=-1)
    matrix = blocks.reshape(size, size, 3, 3).swapaxes(1, 2).reshape(3 * size, 3 * size)
    mean = (rp[0] + rp[2]) + (rp[1] + rp[3])
    cosine = (rp[0] - rp[2]) - (rk[1] - rk[3])
    sine = (rp[1] - rp[3]) + (rk[0] - rk[2])
    return matrix, jnp.stack((mean, cosine, sine), axis=-1).ravel()


def _combine_four(p, n, k, kn, rp, rk, nn, xp):
    """Combine plane integrals in the order of model199/mod_elt_matrix_fft.f90.

    The four (..., 4, size, size) matrices multiply undifferentiated, trial-phi,
    test-phi and doubly differentiated basis products, respectively. The two
    (..., 4, size) RHS arrays use the test basis and its phi derivative. Each
    output DOF carries (constant, cosine, sine) as its fastest varying index.
    An optional nn matrix multiplies the second phi derivative of the trial.
    Use the default JAX backend for jit/vmap or pass xp=numpy for CPU diagnostics.
    """
    batch = p.shape[:-3]
    size = p.shape[-1]

    def transform(a):
        return _radix4(xp.moveaxis(a, len(batch), 0))

    p0, pc, pi, p2 = transform(p)
    n0, nc, ni, n2 = transform(n)
    k0, kc, ki, k2 = transform(k)
    kn0, _, _, kn2 = transform(kn)

    # Sum and difference frequencies for each pair of real harmonics.
    # The zero-mode sine slot overlaps the cosine slot in the Fortran loops.
    # In cc and sc, keep the resulting add/subtract pairs: removing them
    # changes rounding when a small existing entry meets a large contribution.
    zz = p0 + p0
    zc = pc + pc + ni + ni
    zs = -pi - pi + nc + nc
    cz = pc + pc + ki + ki
    cc = p2 + p0 + nc - nc + kc - kc - kn2 + kn0
    cs = n2 + n0 + k2 - k0
    sz = -pi - pi + kc + kc
    sc = n2 - n0 - ki + ki + k2 + k0
    ss = -p2 + p0 + kn2 + kn0
    if nn is not None:
        if nn.shape != p.shape or nn.dtype != xp.float64:
            raise ValueError("Expected an FP64 second-derivative plane matrix matching p")
        # Only the two n=1 trial harmonics survive differentiation twice.
        # Accumulate the two frequencies separately, including the overlap
        # of the constant sine slot with the first cosine slot.
        a0, ac, ai, a2 = transform(nn)
        zc, zs = zc - ac - ac, zs + ai + ai
        cc, ss = cc + ai - ai - a2 - a0, ss + a2 - a0
        cs = cs + ac - ac
    pairs = xp.stack((zz, zc, zs, cz, cc, cs, sz, sc, ss), axis=-1)
    pairs = pairs.reshape(*batch, size, size, 3, 3).swapaxes(-3, -2)
    matrix = 0.5 * pairs.reshape(*batch, 3 * size, 3 * size)

    r0, rc, ri, _ = transform(rp)
    _, dc, di, _ = transform(rk)
    rhs = xp.stack((r0, rc + di, -ri + dc), axis=-1)
    return matrix, rhs.reshape(*batch, 3 * size)


def validate_spectrum(n_tor, n_plane, n_period, modes=None):
    """A real spectrum consists of the mean and complete cosine/sine pairs."""
    numbers = physical_modes(n_tor, n_period, modes)
    if isinstance(n_plane, bool) or not isinstance(n_plane, Integral) or n_plane < n_tor:
        raise ValueError("Require an integer n_plane >= n_tor")
    if 2 * (numbers[-1] // n_period) >= n_plane:
        raise ValueError("n_plane must resolve both components of the highest mode")
    return numbers


def resolve_spectrum(n_tor=None, n_plane=None, n_period=1, modes=None):
    """Infer startup defaults from the packed count and highest FFT bin."""
    if n_tor is None:
        n_tor = 3 if modes is None else 2 * len(modes) - 1
    if n_plane is None:
        highest = physical_modes(n_tor, n_period, modes)[-1] // n_period
        n_plane = max(1, 4 * highest)
    numbers = validate_spectrum(n_tor, n_plane, n_period, modes)
    # Keep the fast contiguous path, including existing four-plane arithmetic.
    if numbers == physical_modes(n_tor, n_period):
        numbers = None
    return n_tor, n_plane, n_period, numbers


def differentiate(coeff, n_period=1, *, modes=None):
    """Differentiate real Fourier coefficients along their last axis."""
    n_tor = coeff.shape[-1]
    k = (
        jnp.arange(1, n_tor // 2 + 1) * n_period
        if modes is None
        else jnp.asarray(physical_modes(n_tor, n_period, modes)[1:])
    )
    pairs = jnp.stack((coeff[..., 2::2] * k, -coeff[..., 1::2] * k), axis=-1)
    return jnp.concatenate(
        (jnp.zeros_like(coeff[..., :1]), pairs.reshape(coeff.shape[:-1] + (n_tor - 1,))), axis=-1
    )


def synthesize(coeff, n_plane, n_period=1, *, derivative=0, modes=None):
    """Sample the last axis on one period, with optional physical phi derivatives."""
    n_tor = coeff.shape[-1]
    numbers = validate_spectrum(n_tor, n_plane, n_period, modes)
    if derivative not in (0, 1, 2):
        raise ValueError("Expected derivative order 0, 1 or 2")
    if n_tor == 1:
        mean = coeff if derivative == 0 else jnp.zeros_like(coeff)
        return jnp.broadcast_to(mean, (*coeff.shape[:-1], n_plane))
    pairs = (coeff[..., 1::2] - 1j * coeff[..., 2::2]) * 0.5
    if derivative:
        pairs = pairs * (1j * jnp.asarray(numbers[1:])) ** derivative
    mean = jnp.zeros_like(coeff[..., :1]) if derivative else coeff[..., :1]
    spectrum = jnp.concatenate((mean, pairs), axis=-1)
    if modes is not None:
        bins = np.asarray(numbers) // n_period
        padded = jnp.zeros((*coeff.shape[:-1], n_plane // 2 + 1), dtype=spectrum.dtype)
        spectrum = padded.at[..., bins].set(spectrum, indices_are_sorted=True, unique_indices=True)
    return jnp.fft.irfft(spectrum, n=n_plane, norm="forward")


@lru_cache(maxsize=64)
def _products(n_tor, n_plane, n_period, test_order, trial_order, modes):
    """Frequency indices and factors for products of two real Fourier bases.

    If the sum frequency is outside the resolved half spectrum JOREK drops
    that term, rather than wrapping it back into a lower Jacobian mode.
    """
    slots = np.arange(n_tor)
    mode = np.asarray(modes)[(slots + 1) // 2] // n_period
    sine = (slots > 0) & (slots % 2 == 0)

    def derivative(order):
        k = mode * n_period
        if order == 0:
            return sine, np.ones_like(k)
        if order == 1:
            return ~sine, np.where(sine, k, -k)
        return sine, -(k * k)

    a, da = derivative(test_order)
    b, db = derivative(trial_order)
    a, b = a[:, None], b[None, :]
    scale = da[:, None] * db[None, :] * 0.5
    # Equal trig functions use Re FFT. Mixed products use -Im FFT.
    mixed = a != b
    plus = mode[:, None] + mode[None, :]
    minus = mode[:, None] - mode[None, :]
    plus_weight = np.where(a & b, -scale, scale)
    minus_weight = np.where(~a & b, -scale, scale)
    sign = np.where(mixed, -1, 1)
    i = 2 * np.minimum(plus, n_plane // 2) + mixed
    j = 2 * np.abs(minus) + mixed
    return (
        i.astype(np.int32),
        j.astype(np.int32),
        sign * plus_weight * (plus <= n_plane // 2),
        sign * minus_weight * np.where(mixed, np.sign(minus), 1),
    )


@lru_cache(maxsize=32)
def _projection_matrix(n_tor, n_plane, n_period, modes):
    """Map four real FFTs, each with interleaved real and imaginary bins, to mode pairs."""
    unit = np.eye(2 * (n_plane // 2 + 1))
    weights = []
    for test, trial in ((0, 0), (0, 1), (1, 0), (1, 1)):
        i, j, wi, wj = _products(n_tor, n_plane, n_period, test, trial, modes)
        weights.append(unit[:, i] * wi + unit[:, j] * wj)
    return np.concatenate(weights)


def _packed_projection(p, n, k, kn, n_tor, n_period, modes):
    # Keep the FFT's cancellation of the mean. Only the combination of
    # frequency bins becomes a dense product with constant coefficients.
    pack = jnp.stack((p, n, k, kn), axis=-4)
    fft = jnp.fft.rfft(jnp.moveaxis(pack, (-4, -3), (-2, -1)), axis=-1)
    bins = jnp.stack((fft.real, fft.imag), axis=-1).reshape(*fft.shape[:-2], -1)
    weights = _projection_matrix(n_tor, p.shape[-3], n_period, modes)
    return jnp.einsum("...ijb,bmn->...imjn", bins, weights)


def combine(p, n, k, kn, rp, rk, nn=None, *, n_tor=3, n_period=1, modes=None, xp=jnp, packed=False):
    """Project plane matrices and loads onto JOREK's real Fourier basis.

    The plane axis precedes the final two matrix axes or final vector axis.
    The four matrices multiply plain, trial-phi, test-phi and mixed basis
    products. Optional nn multiplies a second trial-phi derivative. JOREK
    sums over planes, so the forward FFT is unnormalized. Set packed for
    short JAX transforms that allow reassociation of the frequency sums.
    """
    batch, planes, size = p.shape[:-3], p.shape[-3], p.shape[-1]
    numbers = validate_spectrum(n_tor, planes, n_period, modes)
    if any(a.shape != (*batch, planes, size, size) for a in (p, n, k, kn)):
        raise ValueError("Expected matching square plane matrices")
    if any(a.shape != (*batch, planes, size) for a in (rp, rk)):
        raise ValueError("Expected matching plane vectors")
    if any(a.dtype != xp.float64 for a in (p, n, k, kn, rp, rk)):
        raise TypeError("Fourier assembly requires float64 plane integrals")
    if nn is not None and (nn.shape != p.shape or nn.dtype != xp.float64):
        raise ValueError("Expected an FP64 second-derivative plane matrix matching p")
    if (n_tor, planes, n_period) == (3, 4, 1):
        return _combine_four(p, n, k, kn, rp, rk, nn, xp)
    if n_tor == 1:
        return xp.sum(p, axis=-3), xp.sum(rp, axis=-2)

    def project(a, test, trial):
        fft = xp.fft.rfft(xp.moveaxis(a, -3, -1), axis=-1)
        bins = xp.stack((fft.real, fft.imag), axis=-1).reshape(*batch, size, size, -1)
        i, j, wi, wj = _products(n_tor, planes, n_period, test, trial, numbers)
        return bins[..., i] * wi + bins[..., j] * wj

    # The dense table grows as O(planes * n_tor**2). Use sparse gathers
    # for larger spectra and for the optional second-derivative matrix.
    if packed and xp is jnp and nn is None and planes <= 16:
        matrix = _packed_projection(p, n, k, kn, n_tor, n_period, numbers)
    else:
        matrix = project(p, 0, 0) + project(n, 0, 1) + project(k, 1, 0) + project(kn, 1, 1)
        if nn is not None:
            matrix += project(nn, 0, 2)
        matrix = matrix.swapaxes(-3, -2)
    matrix = matrix.reshape(*batch, size * n_tor, size * n_tor)
    bins = slice(len(numbers)) if modes is None else np.asarray(numbers) // n_period
    plain = xp.fft.rfft(rp, axis=-2)[..., bins, :]
    phi = xp.fft.rfft(rk, axis=-2)[..., bins, :]
    freq = xp.asarray(numbers)
    load = plain - 1j * freq[:, None] * phi
    pairs = xp.stack((load.real, -load.imag), axis=-2).reshape(*batch, n_tor + 1, size)
    rhs = xp.concatenate((pairs[..., :1, :], pairs[..., 2:, :]), axis=-2)
    return matrix, rhs.swapaxes(-1, -2).reshape(*batch, size * n_tor)
