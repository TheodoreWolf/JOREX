"""Normalized-flux profiles shared by the JOREK input and weak forms.

JOREK interpolates *separate* tables of values and three-point derivatives.
Differentiating its piecewise linear interpolant gives a different current
drive. Keep those two operations distinct, including on nonuniform meshes.
"""

import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def derivative(x, y):
    """Three-point derivProf stencil with one-sided endpoints."""
    if len(x) == 2:
        return np.full_like(y, (y[1] - y[0]) / (x[1] - x[0]))
    i = np.arange(len(x))
    left = np.where(i == 0, 1, i - 1)
    right = np.where(i == 0, 2, np.where(i == len(x) - 1, i - 2, i + 1))
    a, b = x[left] - x, x[right] - x
    c0 = -1 / a - 1 / b
    c1 = -b / (a**2 - a * b)
    c2 = a / ((a - b) * b)
    return c1 * y[left] + c0 * y + c2 * y[right]


@jax.tree_util.register_static
@dataclass(frozen=True)
class NumericalProfile:
    """A scalar table on strictly increasing normalized poloidal flux.

    The first and last intervals extend linearly outside the grid. Values
    are static input data. Evaluation is differentiable with respect to flux.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self):
        x, y = np.asarray(self.x, dtype=float), np.asarray(self.y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
            raise ValueError("Expected at least two normalized-flux/value pairs")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or (np.diff(x) <= 0).any():
            raise ValueError("Expected finite profile samples on strictly increasing flux")
        object.__setattr__(self, "x", tuple(x.tolist()))
        object.__setattr__(self, "y", tuple(y.tolist()))

    @cached_property
    def _tables(self):
        x = np.asarray(self.x)
        y = np.asarray(self.y)
        # Subtract the edge before differencing, as in read_num_profiles.
        d1 = derivative(x, y - y[-1])
        d2 = derivative(x, d1)
        return np.stack((y, d1, d2, derivative(x, d2)), axis=-1)

    def sample(self, flux, order=0, *, cubic=False, xp=jnp):
        """Interpolate a value or derivative with respect to normalized flux.

        By default use JOREK's linear lookup of the requested derivative.
        With cubic=True evaluate one Hermite polynomial or its derivatives
        using the same endpoint values and slopes.
        """
        if order not in (0, 1, 2, 3):
            raise ValueError("Expected a derivative order from 0 through 3")
        x, table = xp.asarray(self.x), xp.asarray(self._tables)
        flux = xp.asarray(flux, dtype=xp.float64)
        i = xp.clip(xp.searchsorted(x, flux), 1, len(self.x) - 1)
        h = x[i] - x[i - 1]
        t = (flux - x[i - 1]) / h
        if not cubic:
            return table[i - 1, order] * (1.0 - t) + table[i, order] * t
        a, b = table[i - 1, 0], h * table[i - 1, 1]
        delta = table[i, 0] - a
        c = 3 * delta - 2 * b - h * table[i, 1]
        d = -2 * delta + b + h * table[i, 1]
        if order == 1:
            return (b + t * (2 * c + 3 * d * t)) / h
        if order == 2:
            return (2 * c + 6 * d * t) / h**2
        if order == 3:
            return 6 * d / h**3
        return a + t * (b + t * (c + t * d))


def read_profile(path, *, neo=False, nonnegative=False):
    """Read a JOREK two-column file, or both (amu, aki) columns for neo_file."""
    rows = []
    path = Path(path)
    for number, line in enumerate(path.read_text().splitlines(), 1):
        text = line.partition("!")[0].partition("#")[0].replace(",", " ").strip()
        if not text:
            continue
        try:
            row = [float(a.lower().replace("d", "e")) for a in text.split()]
            if len(row) != (3 if neo else 2):
                raise ValueError
        except ValueError as exc:
            raise ValueError(
                f"Invalid {path} row {number}, expected {3 if neo else 2} numbers"
            ) from exc
        rows.append(row)
    if len(rows) < (3 if neo else 2):
        raise ValueError(f"Too few samples in {path}")
    x, *ys = np.array(rows).T
    if nonnegative and np.min(ys) < 0:
        raise ValueError(f"Negative values in {path}")
    result = tuple(NumericalProfile(x, y) for y in ys)
    return result if neo else result[0]


@dataclass(frozen=True)
class FluxProfile:
    """Analytical core polynomial with a tanh taper, or its tabulated replacement.

    The optional FF' perturbation is (amplitude, center, width, normalized).
    """

    core: float
    edge: float
    coefficients: tuple[float, float, float, float, float]
    perturbation: tuple[float, float, float, bool] | None = None
    table: NumericalProfile | None = None

    def __post_init__(self):
        if len(self.coefficients) != 5 or not all(
            math.isfinite(v) for v in (self.core, self.edge, *self.coefficients)
        ):
            raise ValueError("Expected finite core, edge and five profile coefficients")
        if self.table is None and self.coefficients[3] <= 0:
            raise ValueError("Profile taper width must be positive")
        if self.perturbation is not None:
            a, x, w, _ = self.perturbation
            if not all(map(math.isfinite, (a, x, w))) or w <= 0:
                raise ValueError("Expected finite FF' perturbation with positive width")

    def evaluate(self, s, width, *, xp=jnp, curvature=False, third=False):
        """Return the value and physical flux derivatives up to order 1, 2 or 3."""
        curvature = curvature or third
        s = xp.clip(s, 0.0, 2.0)
        if self.table is not None:
            value = self.table.sample(s, xp=xp)
            slope = self.table.sample(s, 1, xp=xp)
            result = value, slope / width
            if curvature:
                result = (*result, self.table.sample(s, 2, xp=xp) / width**2)
            if third:
                result = (*result, self.table.sample(s, 3, xp=xp) / width**3)
            return result
        a, b, c, sigma, center = self.coefficients
        scale = self.core - self.edge
        value = scale * (1 + s * (a + s * (b + s * c)))
        slope = scale * (a + s * (2 * b + s * 3 * c))
        if curvature:
            second = scale * (2 * b + 6 * c * s)
        if third:
            cubic = scale * 6 * c
        if self.perturbation is not None:
            amplitude, location, spread, normalized = self.perturbation
            z = xp.clip((s - location) / spread, -350.0, 350.0)
            peak = amplitude / (2 * spread) / xp.cosh(z) ** 2
            if not normalized:
                peak = peak / width
            value = value + peak
            slope = slope - 2 * peak * xp.tanh(z) / spread
            if curvature:
                second = second + peak * (6 * xp.tanh(z) ** 2 - 2) / spread**2
            if third:
                t = xp.tanh(z)
                cubic = cubic + peak * (16 * t - 24 * t**3) / spread**3
        z = xp.clip((s - center) / sigma, -40.0, 40.0)
        taper = 0.5 - 0.5 * xp.tanh(z)
        dtaper = -0.5 / (sigma * xp.cosh(z) ** 2)
        result = self.edge + value * taper, (slope * taper + value * dtaper) / width
        if curvature:
            d2taper = -2 * dtaper * xp.tanh(z) / sigma
            result = (*result, (second * taper + 2 * slope * dtaper + value * d2taper) / width**2)
        if third:
            d3taper = dtaper * (6 * xp.tanh(z) ** 2 - 2) / sigma**2
            d3 = cubic * taper + 3 * second * dtaper + 3 * slope * d2taper + value * d3taper
            result = (*result, d3 / width**3)
        return result


@dataclass(frozen=True)
class EquilibriumProfiles:
    """Flux functions for the fixed-boundary pressure and current drive."""

    f0: float
    density: FluxProfile
    temperature: FluxProfile
    ffprime: FluxProfile
    # For Model 401 temperature denotes Ti. The force balance uses Ti + Te.
    electron_temperature: FluxProfile | None = None
    # Parallel-flow target in 303/401, toroidal velocity target in 710.
    # This profile enters initialization and momentum transport only.
    rotation: FluxProfile | None = None
    # Direct R B_phi versus normalized flux. The edge fixes the reference
    # field unless a separate normalization is supplied in the namelist.
    fprofile: NumericalProfile | None = None
    # Reduced MHD uses Phi = F0 u. This target sets the initial flow but
    # does not contribute to the static Grad–Shafranov force balance.
    potential: FluxProfile | None = None
    # Initial density only. Diffusive neutrals have no equilibrium pressure.
    neutral_density: FluxProfile | None = None

    def magnetic_drive(self, normalized, width, *, xp=jnp, curvature=False):
        """Evaluate the signed Grad–Shafranov drive −F dF/dψ.

        For a prescribed F table use derivatives of the same Hermite
        interpolant as the induction equation, in physical flux units.
        """
        if self.fprofile is None:
            return self.ffprime.evaluate(normalized, width, xp=xp, curvature=curvature)

        def derivative(order):
            return self.fprofile.sample(normalized, order, cubic=True, xp=xp) / width**order

        f, d, dd = (derivative(k) for k in range(3))
        result = -f * d, -(d * d + f * dd)
        if curvature:
            return (*result, -(3 * d * dd + f * derivative(3)))
        return result

    def total_temperature(self, normalized, width, **options):
        ion = self.temperature.evaluate(normalized, width, **options)
        if self.electron_temperature is None:
            return ion
        electron = self.electron_temperature.evaluate(normalized, width, **options)
        return tuple(i + e for i, e in zip(ion, electron, strict=True))

    @property
    def t0(self):
        return self.temperature.core + (
            self.electron_temperature.core if self.electron_temperature else 0.0
        )

    @property
    def t1(self):
        return self.temperature.edge + (
            self.electron_temperature.edge if self.electron_temperature else 0.0
        )

    def pressure_gradient(self, normalized, width, *, xp=jnp):
        rho, drho = self.density.evaluate(normalized, width, xp=xp)
        temp, dtemp = self.total_temperature(normalized, width, xp=xp)
        return rho * dtemp + drho * temp

    def current(self, radius, normalized, width, *, xp=jnp):
        ffprime, _ = self.magnetic_drive(normalized, width, xp=xp)
        return ffprime - radius**2 * self.pressure_gradient(normalized, width, xp=xp)


@dataclass(frozen=True)
class Diffusivity:
    """Shape of D_perp or ZK_perp, including the outer Model 710 shoulder."""

    fraction: float = 0.0
    offset: float = 0.0
    width: float = 99.0
    center: float = 99.0
    outer: float = 0.0
    table: NumericalProfile | None = None

    def __post_init__(self):
        if (
            not all(
                math.isfinite(x)
                for x in (self.fraction, self.offset, self.width, self.center, self.outer)
            )
            or self.width <= 0
        ):
            raise ValueError("Expected finite diffusivity coefficients and positive width")

    def evaluate(self, s, base):
        if self.table is not None:
            return self.table.sample(s)
        a = 0.5 - 0.5 * jnp.tanh((s - self.center) / self.width)
        b = 0.5 - 0.5 * jnp.tanh((self.center + self.offset - s) / self.width)
        return base * (1 - self.fraction + self.fraction * a) + self.outer * self.fraction * b


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Neoclassical:
    """Poloidal friction coefficient and target-flow coefficient on closed surfaces.

    A three-column profile overrides the two constants. The active flux
    interval is model specific. Reduced MHD regularizes the field denominator
    at the axis, while Model 710 excludes the axis and outermost surfaces.
    """

    amu: float = 0.0
    aki: float = 0.0
    table: tuple[NumericalProfile, NumericalProfile] | None = None

    def tree_flatten(self):
        return (self.amu, self.aki), self.table

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = object.__new__(cls)
        object.__setattr__(obj, "amu", children[0])
        object.__setattr__(obj, "aki", children[1])
        object.__setattr__(obj, "table", aux_data)
        return obj

    def __post_init__(self):
        for name in ("amu", "aki"):
            value = getattr(self, name)
            if not isinstance(value, (jax.Array, jax.core.Tracer)) and (
                isinstance(value, bool)
                or not math.isfinite(value)
                or (name == "amu" and value < 0.0)
            ):
                raise ValueError(f"Invalid neoclassical coefficient {name}")
        if self.table is not None and (
            not isinstance(self.table, tuple)
            or len(self.table) != 2
            or not all(isinstance(t, NumericalProfile) for t in self.table)
            or self.table[0].x != self.table[1].x
            or min(self.table[0].y) < 0.0
        ):
            raise ValueError("Expected paired amu and aki profiles with nonnegative amu")

    def evaluate(self, flux, *, full=False):
        if self.table is None:
            mu, ki = self.amu, self.aki
        else:
            mu, ki = (t.sample(jnp.clip(flux, 0.0, 2.0)) for t in self.table)
            mu, ki = (jnp.where(flux > 1.0, 0.0, v) for v in (mu, ki))
        if full:
            mu = jnp.where((flux >= 0.1) & (flux <= 0.995), mu, 0.0)
        return mu, ki
