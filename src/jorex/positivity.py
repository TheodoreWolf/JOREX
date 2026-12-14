"""Check positive density and temperature throughout a cubic n=0,1 state."""

from dataclasses import dataclass

import numpy as np

from .restart import Restart


@dataclass(frozen=True)
class PositiveBounds:
    """Conservative lower bounds over every element and toroidal angle."""

    density: float
    temperature: float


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
    return vertices.reshape(len(c), 16, 3, 2)[:, order]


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


def _minima(lo, hi):
    # Each control has minimum a - hypot(b, c) over the full torus.
    # The weights are nonnegative and sum to one on the closed square.
    b, c = np.moveaxis(np.maximum(abs(lo[..., 1:, :]), abs(hi[..., 1:, :])), -2, 0)
    squared = _up(_up(b * b) + _up(c * c))
    radius = _up(_up(np.sqrt(np.maximum(squared, np.finfo(float).tiny))))
    if not np.all(_down(radius * radius) >= squared):
        raise PositivityError("Unable to enclose the first harmonic amplitude")
    return _down(lo[..., 0, :] - radius).min(axis=(1, 2))


def _check(lo, hi, ids, level, s, t):
    lower = _minima(lo, hi)
    needs = (lower <= 0).any(axis=1)
    if not needs.any():
        return lower.min(axis=0)
    result = lower[~needs].min(axis=0, initial=np.inf)
    lo, hi, ids = lo[needs], hi[needs], ids[needs]

    # Only corner controls are point values. Prove a negative minimum
    # there using an upper bound on the mean and a lower one on b²+c².
    a = hi[:, ::3, ::3, 0, :]
    harmonic = np.maximum(0.0, np.maximum(lo[:, ::3, ::3, 1:, :], -hi[:, ::3, ::3, 1:, :]))
    b, c = np.moveaxis(harmonic, -2, 0)
    negative = (a < 0) | (_down(_down(b * b) + _down(c * c)) > _up(np.maximum(0.0, a) ** 2))
    if negative.any():
        e, i, j, k = np.argwhere(negative)[0]
        name = ("density", "temperature")[k]
        h = 2.0**-level
        raise PositivityError(
            f"Negative {name} at some toroidal angle in element {ids[e] + 1} "
            f"at (s, t) = ({s + i * h:g}, {t + j * h:g})"
        )
    if level == 8:
        raise PositivityError(
            f"Could not establish positive density and temperature in element {ids[0] + 1}"
        )
    # Subdivide the three harmonics before bounding the radius again.
    # This also tightens the bound when the phase varies across the cell.
    h = 2.0 ** (-level - 1)
    for i, (l, u) in enumerate(zip(_bisect(lo, 1, _down), _bisect(hi, 1, _up), strict=True)):
        for j, (v, w) in enumerate(zip(_bisect(l, 2, _down), _bisect(u, 2, _up), strict=True)):
            child = _check(v, w, ids, level + 1, s + i * h, t + j * h)
            result = np.minimum(result, child)
    return result


def positive_bounds(state: Restart) -> PositiveBounds:
    """Prove strict positivity of ρ and T on the stored cubic fields.

    The host check uses outward binary64 intervals. It raises PositivityError
    for a negative witness or an unresolved bound after eight subdivisions.
    Element numbers in failures start at one. Assumes round-to-nearest with
    gradual underflow.
    """
    if state.n_tor != 3 or state.fields[-2:] != ("rho", "T"):
        raise ValueError("Positivity requires the mean and one cosine/sine pair")
    values = state.values[..., -2:]
    if (
        values.dtype != np.float64
        or state.size.dtype != np.float64
        or not len(state.vertex)
        or values.shape[1:] != (3, 4, 2)
        or state.size.shape != (len(state.vertex), 4, 4)
        or not np.isfinite(values).all()
        or not np.isfinite(state.size).all()
    ):
        raise ValueError("Expected finite binary64 cubic coefficients and element scales")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            c = values[state.vertex].transpose(0, 1, 3, 2, 4) * state.size[..., None, None]
            bounds = _check(_controls(c, _down), _controls(c, _up), np.arange(len(c)), 0, 0.0, 0.0)
    except FloatingPointError as exc:
        raise PositivityError("Unable to enclose density and temperature") from exc
    return PositiveBounds(float(bounds[0]), float(bounds[1]))
