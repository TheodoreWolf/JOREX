"""Unaligned mean, per-harmonic and total field norms with compensated quadrature.

This measures the stored field in the cubic representation. Use
diagnostics.harmonic_energies to reproduce JOREK's evaluation order.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache, partial
from math import frexp, inf, isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.compensated import two_product, two_sum
from ..core.elements import gauss4
from ..core.fourier import validate_spectrum
from ..core.ordered_inputs import _basis
from ..core.restart import Restart


class _Twofold(NamedTuple):
    """Leading value and low rounding tail for compensated quadrature."""

    high: jax.Array
    low: jax.Array

    def __neg__(self):
        return _Twofold(-self.high, -self.low)

    def __add__(self, other):
        if isinstance(other, _Twofold):
            value, error = two_sum(self.high, other.high)
            tail = error + (self.low + other.low)
        else:
            value, error = two_sum(self.high, other)
            tail = self.low + error
        return _Twofold(*two_sum(value, tail))

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if isinstance(other, _Twofold):
            value, error = two_product(self.high, other.high)
            tail = error + (self.high * other.low + self.low * other.high)
        else:
            value, error = two_product(self.high, other)
            tail = error + self.low * other
        return _Twofold(*two_sum(value, tail))

    __rmul__ = __mul__

    def __truediv__(self, other):
        divisor = other.high if isinstance(other, _Twofold) else other
        q = jax.lax.optimization_barrier(self.high / divisor)
        product = other * q if isinstance(other, _Twofold) else _Twofold(*two_product(other, q))
        correction = (self - product).high / divisor
        return _Twofold(*two_sum(q, correction))

    def at(self, *index):
        return _Twofold(self.high[index], self.low[index])

    def map(self, fn):
        return _Twofold(fn(self.high), fn(self.low))


_PI = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986"
)


@dataclass(frozen=True)
class MagneticNorms:
    """Unaligned energy norms with relative error measured against the reference."""

    reference: float
    trial: float
    absolute: float
    relative: float


@dataclass(frozen=True)
class MagneticFit:
    """Additional comparisons of two complex harmonics. All errors are dimensionless.

    Phase is the argument of the projection, using cosine minus i times sine.
    Rotation preserves amplitude. Shape removes the best complex multiple of
    the reference and uses the trial norm as denominator. Undefined quantities
    are None, e.g. phase for a zero field, or phase share at zero error.
    """

    norms: MagneticNorms
    amplitude_ratio: float | None
    phase_degrees: float | None
    coherence: float | None
    shape: float | None
    rotated_relative: float | None
    phase_share: float | None


@dataclass(frozen=True)
class MagneticComparison:
    """Mean and total norms and the fit for each nonzero physical mode."""

    mean: MagneticNorms
    first: MagneticFit | None
    total: MagneticNorms
    modes: dict[int, MagneticFit]


def _parts(x):
    high = x.astype(np.float64)
    low = (x - np.vectorize(Fraction)(high)).astype(np.float64)
    return _Twofold(high, low)


@lru_cache(maxsize=1)
def _rule():
    # Exact rational polynomials at JOREK's binary64 Gauss nodes. Only
    # 16 points, independent of the mesh. Keep residuals of the products
    # too, as the gradients of the potential can almost cancel.
    x, w = (np.vectorize(Fraction)(np.asarray(v)) for v in gauss4())
    h = _basis(np.repeat(x, 4), np.tile(x, 4))[:3]
    return _parts(h), _parts(np.outer(w, w).ravel())


def _integrate(a, axes=(0, 1, 3)):
    def add(x, y):
        return tuple(_Twofold(*x) + _Twofold(*y))

    # Keep the columns for reference, trial and difference separate.
    return _Twofold(*jax.lax.reduce(tuple(a), (0.0, 0.0), add, axes))


def _alignment(comp, weight, ref_square):
    # Fit the complex multiple of the reference to the trial and to
    # trial - reference. The latter retains even a sub-ulp change in
    # phase. Orthogonalize pointwise to avoid subtracting two energies.
    x = comp.map(lambda a: a[:, :, :, :1])
    ix = x.map(lambda a: jnp.stack((a[..., 1], -a[..., 0]), axis=-1))
    y = comp.map(lambda a: a[:, :, :, 1:])
    w = weight.map(lambda a: a[None])
    axes = (0, 1, 2, 4)
    real = _integrate(w * (x * y), axes=axes)
    imag = _integrate(w * (ix * y), axes=axes)
    safe = _Twofold(jnp.where(ref_square.high == 0, 1.0, ref_square.high), ref_square.low)
    u = (real / safe).map(lambda a: a[None, None, None, :, None])
    v = (imag / safe).map(lambda a: a[None, None, None, :, None])
    residual = y - (x * u + ix * v)
    return real, imag, _integrate(w * (residual * residual), axes=axes)


def _stack_twofold(parts):
    return _Twofold(
        jnp.stack(tuple(p.high for p in parts), axis=0),
        jnp.stack(tuple(p.low for p in parts), axis=0),
    )


def _energy(coeff, size, basis, weights, mode, *, fit, mean):
    # Reconstruct geometry and all three sets of magnetic coefficients in
    # the same loop. Coefficients are exact high/low input differences.
    c = coeff * size[:, :, None]
    zero = jnp.zeros((len(size), 3, 16, c.high.shape[-1]), dtype=jnp.float64)

    def accumulate(i, acc):
        data = c.map(lambda v: v[:, i, None, None, :])
        shape = basis.map(lambda v: v[None, :, :, i, None])
        return acc + data * shape

    u = jax.lax.fori_loop(0, 16, accumulate, _Twofold(zero, zero))

    def part(d, k):
        return u.map(lambda v: v[:, d, :, k, None, None])

    r = part(0, 0)
    rs, zs, rt, zt = part(1, 0), part(1, 1), part(2, 0), part(2, 1)
    jac = rs * zt - rt * zs
    # Element, derivative, Gauss point, comparison, Fourier slot, potential.
    slots = 1 if mean else 2
    values = u.map(lambda x: x[..., 2:].reshape(len(size), 3, 16, 3, slots, -1))

    def field(d, k):
        return values.map(lambda v: v[:, d, ..., k])

    def dr(k):
        return (zt * field(1, k) - zs * field(2, k)) / jac

    def dz(k):
        return (rs * field(2, k) - rt * field(1, k)) / jac

    def dp(k):
        return field(0, k).map(lambda x: jnp.stack((x[..., 1], -x[..., 0]), axis=-1)) * mode

    factor = weights.map(lambda v: v[None, :, None, None]) * jac
    if values.high.shape[-1] > 1:
        if mean:
            br = dz(0) / r
            bz = dr(0).map(lambda a: -a) / r
            bp = dr(2) - dz(1) + field(0, 3) / r
        else:
            br = (dz(0) - dp(2)) / r
            bz = (dp(1) - dr(0)) / r
            bp = dr(2) - dz(1)
        value = factor * r * (br * br + bz * bz + bp * bp)
        components, weight = _stack_twofold((br, bz, bp)), factor * r
    else:
        a, b = dr(0), dz(0)
        value = factor * (a * a + b * b) / r
        components, weight = _stack_twofold((a, b)), factor / r
    square = _integrate(value)
    aligned = _alignment(components, weight, square.at(0)) if fit else None
    return square, jnp.all((jac.high > 0) & (r.high > 0)), aligned


_jit_energy = partial(jax.jit, static_argnames=("fit", "mean"))(_energy)


def _normalized(x):
    power = frexp(float(abs(x.high).max()))[1]
    return x.map(lambda y: np.ldexp(y, -power)), power


def _pack(actual, expected, *, harmonic):
    mean = harmonic == 0
    width = 3 if expected.full_mhd else 1
    shape = (len(expected.x), 1 if mean else 2, 4, width)

    def coefficients(s):
        slot = slice(0, 1) if mean else slice(2 * harmonic - 1, 2 * harmonic + 1)
        a = s.values[:, slot, :, :width]
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Expected matching finite binary64 magnetic coefficients")
        if mean and width == 3:
            f = s.fprof_eq
            if (
                f is None
                or f.shape != (len(s.x), 4)
                or f.dtype != np.float64
                or not np.isfinite(f).all()
            ):
                raise ValueError("Expected a finite Model 710 equilibrium profile")
            return np.concatenate((a, f[:, None, :, None]), axis=-1)
        return a

    x, y = map(coefficients, (actual, expected))
    # TwoSum before interpolation preserves tiny discrepancies, including
    # changes smaller than the spacing of an interpolated field value.
    with np.errstate(over="raise", invalid="raise"):
        d = x - y
        z = d - x
        tail = (x - (d - z)) - (y + z)
        zero = np.zeros_like(y)
        fields = [_Twofold(y, zero), _Twofold(x, zero), _Twofold(d, tail)]
        data, powers = zip(*map(_normalized, fields), strict=True)
    v = expected.vertex
    coord = expected.x[v].reshape(len(v), 16, 2)

    def merge(pos):
        m = np.stack([pair[pos] for pair in data], axis=3)
        m = m[v].transpose(0, 1, 3, 4, 2, 5).reshape(len(v), 16, -1)
        return np.concatenate([np.zeros_like(coord) if pos else coord, m], axis=2)

    return _Twofold(merge(0), merge(1)), powers


def first_harmonic_norms(actual: Restart, expected: Restart) -> MagneticNorms:
    """Measure the first nonzero harmonic field difference on a shared circular mesh.

    Use JOREK's four-point Gauss rule and normalizations for Models 199
    and 710. Compute the curl, geometric map and integrated squares with
    two binary64 parts on the JAX device. Scale the three inputs separately
    by powers of two to avoid underflow when squaring small differences.
    The final three square roots and ratio are evaluated on the host.
    The result estimates the norm without certifying the rounding.
    """
    return _measure(actual, expected, fit=False)


def first_harmonic_fit(actual: Restart, expected: Restart) -> MagneticFit:
    """Measure phase, amplitude, shape and the error after a single rigid rotation."""
    return _measure(actual, expected, fit=True)


def magnetic_comparison(actual: Restart, expected: Restart) -> MagneticComparison:
    """Compare all harmonics and their unaligned sum on the same mesh.

    In Model 710 the mean includes the toroidal equilibrium field from
    each restart. Model 199 uses the poloidal energy from the flux. Sum
    the modal energies before rounding any norms or relative errors.
    """
    return _measure(actual, expected, fit=True, include_mean=True)


def _squares(actual, expected, *, fit, harmonic):
    mean = harmonic == 0
    c, powers = _pack(actual, expected, harmonic=harmonic)
    size = expected.size.reshape(-1, 16)
    energy, valid, aligned = jax.device_get(
        _jit_energy(c, size, *_rule(), float(expected.mode_numbers[harmonic]), fit=fit, mean=mean)
    )
    if not valid or not np.isfinite(energy).all() or (energy.high < 0).any():
        raise ValueError("Invalid magnetic quadrature")
    factor = _PI if expected.full_mhd else Decimal(1)
    if not mean:
        factor /= 2
    squares = []
    for hi, lo, power in zip(*energy, powers, strict=True):
        square = Decimal(float(hi)) + Decimal(float(lo))
        squares.append(factor * square * (Decimal(2) ** (2 * power)))
    return squares, aligned, factor, powers


def _norms(squares):
    magnitudes = tuple(z.sqrt() for z in squares)
    ref, _, delta = magnitudes
    relative = float(delta / ref) if ref else (inf if delta else 0.0)
    values = tuple(map(float, magnitudes))
    if not all(map(isfinite, values)):
        raise ValueError("Nonfinite magnetic norm")
    return MagneticNorms(*values, relative), magnitudes


def _measure(actual, expected, *, fit, include_mean=False):
    validate_spectrum(expected.n_tor, expected.n_plane, expected.n_period, expected.modes)
    if expected.model not in (199, 303, 401, 600, 710, 750):
        raise ValueError("Expected Model 199, 303, 401 or 710")
    if not include_mean and expected.n_tor < 3:
        raise ValueError("First-harmonic comparison requires a nonzero toroidal mode")
    if actual.values.shape[1] != actual.n_tor or expected.values.shape[1] != expected.n_tor:
        raise ValueError("Magnetic coefficient count must match n_tor")
    for k in ("model", "n_tor", "n_period", "n_plane", "mode_numbers", "vertex", "size", "x"):
        if not np.array_equal(getattr(actual, k), getattr(expected, k)):
            raise ValueError(f"Magnetic comparison mismatch in {k}")
    # Keep both parts through the final square roots and rescaling. An
    # early rounding here would spoil ratios close to a tolerance boundary.
    with localcontext(Context(prec=72)):
        modes = {}
        if include_mean:
            mean, *_ = _squares(actual, expected, fit=False, harmonic=0)
            total = mean.copy()
        for harmonic in range(1, expected.n_tor // 2 + 1):
            squares, aligned, factor, powers = _squares(
                actual, expected, fit=fit, harmonic=harmonic
            )
            norms, magnitudes = _norms(squares)
            if not fit:
                return norms
            result = _fit(norms, aligned, magnitudes, factor, powers)
            if not include_mean:
                return result
            modes[expected.mode_numbers[harmonic]] = result
            total = [a + b for a, b in zip(squares, total, strict=True)]
        return MagneticComparison(
            _norms(mean)[0], next(iter(modes.values()), None), _norms(total)[0], modes
        )


def _angle_degrees(y, x):
    """Decimal atan2 for an angle small enough to expose rounding in the overlap."""
    if not y:
        return (0.0 if x > 0 else 180.0) if x else None
    if not x:
        return 90.0 if y > 0 else -90.0
    a, b = abs(y), abs(x)
    z = min(a, b) / max(a, b)
    # Five half-angle reductions give |z| <= tan(pi/128). The first
    # omitted term of the arctangent series is then below 1e-76.
    for _ in range(5):
        z /= 1 + (1 + z * z).sqrt()
    term = z
    radians = z
    for n in range(3, 49, 2):
        term *= -(z * z)
        radians += term / n
    angle = (32 * 180) * radians / _PI
    if a > b:
        angle = 90 - angle
    if x < 0:
        angle = 180 - angle
    return float(angle if y > 0 else -angle)


def _fit(norms, aligned, magnitudes, factor, powers):
    r, t, d = magnitudes
    if not r or not t:
        return MagneticFit(norms, None, None, None, None, None, None)
    if not d:
        return MagneticFit(norms, 1.0, 0.0, 1.0, 0.0, 0.0, None)
    # The fields used for each product were individually scaled. When
    # they are close, fit their difference to preserve small rotations.
    j = int(d < t)
    scale = Decimal(2) ** powers[1 + j]
    weight = factor * (Decimal(2) ** powers[0]) * scale
    real, imag, orthogonal = (
        Decimal(float(pair.high[j])) + Decimal(float(pair.low[j])) for pair in aligned
    )
    x, y = weight * real, weight * imag
    delta = (2 * x + d * d) / (r + t) if j else t - r
    if j:
        x += r * r
    overlap = (x * x + y * y).sqrt()
    phase = _angle_degrees(y, x)
    shape = (factor * orthogonal).sqrt() * scale / t
    coherence = overlap / (r * t)
    # 1 - cos(theta) loses small rotations. Rationalize this difference
    # and compute the aligned distance from the orthogonal component.
    gain = y * y / (overlap + x) if x > 0 else overlap - x
    share = 2 * gain / (d * d)
    rotated = (delta * delta + 2 * r * t * shape * shape / (1 + coherence)).sqrt() / r
    return MagneticFit(
        norms, float(t / r), phase, float(coherence), float(shape), float(rotated), float(share)
    )
