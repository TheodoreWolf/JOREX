"""Check positive density and temperature throughout a cubic Fourier state."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.restart import Restart


@dataclass(frozen=True)
class PositiveBounds:
    """Conservative lower bounds over every element and toroidal angle."""

    density: float
    temperature: float  # Minimum over all evolved temperatures


class PositivityError(RuntimeError):
    """A negative field was found or strict positivity could not be established."""


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _controls(c, outward):
    # Each vertex supplies a value and three scaled offsets into the
    # element. Only additions are needed to obtain the Bernstein net.
    p, u, v, w = np.moveaxis(outward(c), 2, 0)
    pu = outward(p + u)
    vertices = np.stack((p, pu, outward(p + v), outward(pu + outward(v + w))), axis=2)
    order = [[0, 2, 14, 12], [1, 3, 15, 13], [5, 7, 11, 9], [4, 6, 10, 8]]
    return vertices.reshape(len(c), 16, c.shape[-2], c.shape[-1])[:, order]


def _bisect(c, axis, outward):
    """Outward de Casteljau subdivision with a shared midpoint."""
    p = np.moveaxis(c, axis, 0)

    def half(v):
        return outward(outward(v[:-1] + v[1:]) * 0.5)

    a = half(p)
    b = half(a)
    (middle,) = half(b)
    return (
        np.stack((p[0], a[0], b[0], middle), axis=axis),
        np.stack((middle, b[1], a[2], p[3]), axis=axis),
    )


@lru_cache(maxsize=12)
def _circle(modes, n):
    """Enclose sine/cosine on a rational grid, including the antipodal half.

    z = (n + i*j)^2 / (n^2 + j^2) has angle 2 atan(j/n). Adjacent
    samples are at most 2/n radians apart. Use exact integer powers until
    the final division, avoiding assumptions about libm trig rounding.
    """
    table = np.empty((2 * len(modes), 4 * n))
    for i, j in enumerate(range(-n, n)):
        x, y, d = n * n - j * j, 2 * n * j, n * n + j * j
        a, b, c = 1, 0, 1
        prev = 0
        for k, mode in enumerate(modes):
            for _ in range(prev, mode):
                a, b, c = a * x - b * y, a * y + b * x, c * d
            table[2 * k, i], table[2 * k + 1, i] = a / c, b / c
            prev = mode
    sign = np.repeat((-1.0) ** np.asarray(modes), 2)
    table[:, 2 * n :] = table[:, : 2 * n] * sign[:, None]
    return _down(table), _up(table)


def _angular_bounds(lo, hi, curvature, n, modes):
    """Bound the minimum on the whole torus and at the sampled angles."""
    # lo and hi are (control, slot). Limit temporary storage for large meshes.
    grid_lo, grid_hi = _circle(modes, n)
    lower, upper = np.empty(len(lo)), np.empty(len(lo))
    for start in range(0, len(lo), 128):
        s = slice(start, start + 128)
        low, high = lo[s, :1], hi[s, :1]
        for i, (c, d) in enumerate(zip(grid_lo, grid_hi, strict=True), 1):
            a, b = lo[s, i : i + 1], hi[s, i : i + 1]
            terms = (a * c, a * d, b * c, b * d)
            low = _down(low + _down(np.minimum.reduce(terms)))
            high = _up(high + _up(np.maximum.reduce(terms)))
        # The linear interpolant over a gap h overestimates the true
        # minimum by at most max|f''| h²/8. A sampled upper bound can
        # prove negativity only at a corner, not an interior control.
        lower[s] = _down(low.min(axis=1) - _up(curvature[s] / (2 * n * n)))
        upper[s] = high.min(axis=1)
    return lower, upper


def _minima(lo, hi, modes):
    mean = lo[..., 0, :]
    upper = hi[..., 0, :].copy()
    if lo.shape[-2] == 1:
        return mean.min(axis=(1, 2)), upper
    # First use the triangle inequality. For one pair this bound is sharp.
    extent = np.maximum(abs(lo[..., 1:, :]), abs(hi[..., 1:, :]))
    b, c = extent[..., ::2, :], extent[..., 1::2, :]
    squared = _up(_up(b * b) + _up(c * c))
    radius = _up(_up(np.sqrt(np.maximum(squared, np.finfo(float).tiny))))
    if not np.all(_down(radius * radius) >= squared):
        raise PositivityError("Unable to enclose the harmonic amplitudes")
    lower = mean.copy()
    curvature = np.zeros_like(mean)
    for k, amplitude in zip(modes, np.moveaxis(radius, -2, 0), strict=True):
        lower = _down(lower - amplitude)
        curvature = _up(curvature + _up(k * k * amplitude))
    if lo.shape[-2] == 3:
        harmonic = np.maximum(0.0, np.maximum(lo[..., 1:, :], -hi[..., 1:, :]))
        b, c = np.moveaxis(harmonic, -2, 0)
        negative = _down(_down(b * b) + _down(c * c)) > _up(np.maximum(0.0, upper) ** 2)
        upper[negative] = -np.inf
    else:
        # Higher harmonics need not attain their individual minima at the
        # same angle. Tighten only the controls the envelope could not prove.
        for n in (8, 32, 128, 512):
            bad = (lower <= 0) & (upper > 0) & (curvature > np.finfo(float).tiny ** 0.5)
            if not bad.any():
                break
            left, right = _angular_bounds(
                lo.swapaxes(-1, -2)[bad], hi.swapaxes(-1, -2)[bad], curvature[bad], n, modes
            )
            lower[bad] = np.maximum(lower[bad], left)
            upper[bad] = np.minimum(upper[bad], right)
    return lower.min(axis=(1, 2)), upper


def _check(lo, hi, ids, level, s, t, modes):
    lower, upper = _minima(lo, hi, modes)
    needs = (lower <= 0).any(axis=1)
    if not needs.any():
        return lower.min(axis=0)
    result = lower[~needs].min(axis=0, initial=np.inf)
    lo, hi, ids = lo[needs], hi[needs], ids[needs]
    negative = upper[needs, ::3, ::3] < 0
    if negative.any():
        e, i, j, k = np.argwhere(negative)[0]
        name = (
            ("density", "temperature")
            if lo.shape[-1] == 2
            else ("density", "ion temperature", "electron temperature")
        )[k]
        h = 2.0**-level
        raise PositivityError(
            f"Negative {name} at some toroidal angle in element {ids[e] + 1} "
            f"at (s, t) = ({s + i * h:g}, {t + j * h:g})"
        )
    if level == 8:
        raise PositivityError(
            f"Could not establish positive density and temperature in element {ids[0] + 1}"
        )
    # Subdivide all coefficients before bounding the amplitudes again.
    # This also tightens the bound when the phase varies across the cell.
    h = 2.0 ** (-level - 1)
    for i, (l, u) in enumerate(zip(_bisect(lo, 1, _down), _bisect(hi, 1, _up), strict=True)):
        for j, (v, w) in enumerate(zip(_bisect(l, 2, _down), _bisect(u, 2, _up), strict=True)):
            child = _check(v, w, ids, level + 1, s + i * h, t + j * h, modes)
            result = np.minimum(result, child)
    return result


def positive_bounds(
    state: Restart, *, density_floor: float = 0.0, temperature_floor: float = 0.0
) -> PositiveBounds:
    """Prove strict positivity of ρ and T on the stored cubic fields.

    The host check uses outward binary64 intervals. It raises PositivityError
    for a negative witness or an unresolved bound after eight subdivisions.
    Element numbers in failures start at one. Assumes round-to-nearest with
    gradual underflow. Optional nonnegative floors are strict lower limits.
    The returned bounds are in the original field units.
    """
    for limit in (density_floor, temperature_floor):
        if not np.isfinite(limit) or limit < 0:
            raise ValueError("Expected finite, nonnegative positivity floors")
    if (
        state.n_tor < 1
        or state.n_tor % 2 == 0
        or state.values.shape[1] != state.n_tor
        or state.values.shape[-1] != len(state.fields)
    ):
        raise ValueError("Positivity requires a mean and matching complete cosine/sine pairs")
    indices = state.layout.thermal_indices
    values = state.values[..., indices]
    if (
        values.dtype != np.float64
        or state.size.dtype != np.float64
        or not len(state.vertex)
        or values.shape[1:] != (state.n_tor, 4, len(indices))
        or state.size.shape != (len(state.vertex), 4, 4)
        or not np.isfinite(values).all()
        or not np.isfinite(state.size).all()
    ):
        raise ValueError("Expected finite binary64 cubic coefficients and element scales")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            c = values[state.vertex].transpose(0, 1, 3, 2, 4) * state.size[..., None, None]
            modes = tuple(k // state.n_period for k in state.mode_numbers[1:])
            lo, hi = _controls(c, _down), _controls(c, _up)
            if density_floor or temperature_floor:
                # Subtract a spatially constant floor only from the Fourier
                # means. Subdivision can then resolve a marginal first bound.
                floors = np.array([density_floor] + [temperature_floor] * (len(indices) - 1))
                lo[..., 0, :] = _down(lo[..., 0, :] - floors)
                hi[..., 0, :] = _up(hi[..., 0, :] - floors)
            bounds = _check(lo, hi, np.arange(len(c)), 0, 0.0, 0.0, modes)
            if density_floor or temperature_floor:
                bounds = _down(bounds + floors)
    except PositivityError as exc:
        if density_floor or temperature_floor:
            raise PositivityError(f"Positivity relative to requested floors: {exc}") from exc
        raise
    except FloatingPointError as exc:
        raise PositivityError("Unable to enclose density and temperature") from exc
    return PositiveBounds(float(bounds[0]), float(bounds[1:].min()))
