"""JOREK injection laws and fixed, interval-averaged reduced-MHD sources."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.fourier import synthesize
from ..core.layout import is_jax_value
from . import projected
from .two_temperature import _AMU, _CHARGE, _MU_ZERO


def _safe_pow(x, power):
    """Positive-part power with a zero derivative at depletion and in vacuum."""
    if not is_jax_value(x):
        return max(x, 0.0) ** power
    positive = x > 0.0
    return jnp.where(positive, jnp.where(positive, x, 1.0) ** power, 0.0)


def parks_rate(radius, density, te_ev, central_density=1.0, central_mass=2.01410177811):
    """pellet_source2 NGS ablation in atoms/s, for SI radius, density and Te in eV."""
    n0 = central_density * 1e20
    scale = _MU_ZERO * central_mass * _AMU * n0
    time = jnp.sqrt(scale) if is_jax_value(scale) else math.sqrt(scale)
    temperature = te_ev * _CHARGE * _MU_ZERO * n0
    volume = 4 * math.pi / 3 * radius**3
    return (
        2.01e4
        * central_density**-0.81
        * _safe_pow(temperature, 1.64)
        * _safe_pow(density / n0, 0.33)
        * _safe_pow(volume, 0.44)
        * math.sqrt(2)
        * 1e20
        / time
    )


def spi_rate(radius, density, te_ev, *, model=1, species="D2", fraction=0.0, field=0.0):
    """update_spi models 1–3, in atoms/s. Radius in m, density in m⁻³, B in T.

    Pass main-equivalent mass density for model 1 and electron density for
    models 2–3. Fraction is the atomic fraction of Ne or Ar in a D shard.
    Model and species are static. Supply valid mixtures for traced fractions.
    """
    if species not in ("D2", "Ne", "Ar") or (not is_jax_value(fraction) and not 0 <= fraction <= 1):
        raise ValueError("Expected a D2, Ne or Ar shard and fraction in [0, 1]")
    if not is_jax_value(fraction) and (
        (species == "D2" and fraction) or (0 < fraction < 1 and (species == "Ar" or model == 2))
    ):
        raise ValueError("Unsupported shard mixture for this ablation law")
    if (
        species == "D2"
        and isinstance(fraction, jax.Array)
        and not isinstance(fraction, jax.core.Tracer)
        and bool(np.any(np.asarray(fraction) != 0))
    ):
        raise ValueError("Unsupported shard mixture for this ablation law")
    device = any(map(is_jax_value, (radius, density, te_ev, fraction, field)))
    if device:
        radius, density, te_ev, fraction, field = jnp.broadcast_arrays(
            radius, density, te_ev, fraction, field
        )
    if model == 1:
        return (
            4.12e16 * _safe_pow(radius, 4 / 3) * _safe_pow(density, 1 / 3) * _safe_pow(te_ev, 1.64)
        )
    if model == 2:
        r_cm, n_cm = radius * 100, density * 1e-6
        deuterium = (
            3.9e14 * _safe_pow(r_cm, 1.455) * _safe_pow(n_cm, 0.455) * _safe_pow(te_ev, 1.679)
        )
        if species == "D2" or (not device and not fraction):
            return deuterium
        if species == "Ar":
            impurity = (
                2.5e13 * _safe_pow(r_cm, 1.451) * _safe_pow(n_cm, 0.451) * _safe_pow(te_ev, 1.679)
            )
        else:
            impurity = (
                1.94e14
                * _safe_pow(r_cm, 1.44)
                * _safe_pow(n_cm, 0.45)
                * _safe_pow(te_ev, 1.72)
                * 0.02**-0.16
                * 20**-0.28
                * 10**-0.56
                * (2 / 3) ** 0.28
            )
        return jnp.where(fraction != 0, impurity, deuterium) if device else impurity
    if model != 3:
        raise ValueError("Expected SPI ablation model 1, 2 or 3")
    if species == "Ne":
        tan = jnp.tan if device else math.tan
        factor = (27.0837 + tan(1.48709 * (1 - fraction) / (1 + fraction))) / (
            20.183 * fraction + 2.0141 * (1 - fraction)
        )
    elif species == "D2":
        factor = 39.0023 * 2 / 4.0282
    else:
        factor = 39.0023 * 2 / 4.0282
        if device:
            factor = jnp.where(fraction != 0, 36.6337 / 39.948, factor)
        elif fraction:
            factor = 36.6337 / 39.948
    magnitude = abs(field)
    if device:
        reduction = (2 / jnp.where(magnitude > 2, magnitude, 2.0)) ** 0.843
    else:
        reduction = (2 / magnitude) ** 0.843 if magnitude > 2 else 1.0
    return (
        factor
        * 6.02214076e23
        * _safe_pow(radius / 0.002, 4 / 3)
        * _safe_pow(density / 1e20, 1 / 3)
        * _safe_pow(te_ev / 2000, 5 / 3)
        * reduction
    )


def jet_rate(seconds, *, pressure, area, length, correction, species="D2"):
    """JET DMV in atoms/s, pressure in bar. Time from t_ns, including JOREK shift."""
    if seconds < 0:
        return 0.0
    n, mass, count = {"D2": (5, 0.004, 2), "Ne": (3, 0.020, 1), "Ar": (3, 0.040, 1)}[species]
    sound = math.sqrt(8.3145 * 293 / mass * (1 + 2 / n))
    # The binomial in mod_injection_source differentiates x(1-1/x)^(n+1).
    x = n * sound * (seconds + length / (3 * sound)) / length
    flux = (n / (n + 1)) ** (n + 1) * sound * (1 - 1 / x) ** n * (1 + n / x)
    return count * pressure * 1e5 / (1.3806488e-23 * 293) * area * correction * flux


def asdex_rate(seconds, *, pressure, area, volume, mass=20.2, opening=1.5e-3):
    """ASDEX MGI atoms/s. Preserve JOREK's post-opening exponential verbatim."""
    if seconds < 0:
        return 0.0
    k = 1.666
    speed = (2 / (1 + k)) ** (1 / (k - 1)) * math.sqrt(2 * k / (k + 1) * 8314.4 * 293 / mass)
    gamma = area / volume * speed
    atoms = pressure * volume * 1e5 * 6.02e23 / (8.3144 * 293)
    if seconds < opening:
        return atoms * gamma * seconds / opening * math.exp(-(seconds**2) * gamma / (2 * opening))
    return atoms * gamma * math.exp(-(seconds - opening) * gamma - opening / (2 * gamma))


class Clouds(NamedTuple):
    """Separable Gaussian envelopes and normalized peak rates on physical planes."""

    r: np.ndarray | jax.Array
    z: np.ndarray | jax.Array
    width: np.ndarray | jax.Array
    background: np.ndarray | jax.Array
    impurity: np.ndarray | jax.Array

    def sample(self, r, z):
        distance2 = (r[:, None] - self.r) ** 2 + (z[:, None] - self.z) ** 2
        shape = jnp.exp(-distance2 / self.width**2)
        return shape @ self.background, shape @ self.impurity


class Annuli(NamedTuple):
    """Model 305/306 eccurrent_source, with optional co-located heating.

    Each row of toroidal, if supplied, weights both loads on physical planes.
    """

    r_geo: np.ndarray | jax.Array
    radius: np.ndarray | jax.Array
    width: np.ndarray | jax.Array
    current: np.ndarray | jax.Array
    heat: np.ndarray | jax.Array
    toroidal: np.ndarray | jax.Array | None = None

    def sample(self, r, z):
        radius = jnp.hypot(r[:, None] - self.r_geo, z[:, None])
        shape = jnp.exp(-0.5 * ((radius - self.radius) / self.width) ** 2)
        if self.toroidal is None:
            return (shape @ self.current)[:, None], (shape @ self.heat)[:, None]
        current = jnp.einsum("qa,a,ap->qp", shape, self.current, self.toroidal)
        heat = jnp.einsum("qa,a,ap->qp", shape, self.heat, self.toroidal)
        return current, heat


class ParallelCurrent(NamedTuple):
    """Summed nodal ECCD fields and their trial increment for the induction row."""

    current: np.ndarray
    increment: np.ndarray

    def check_shape(self, nodes, harmonics):
        projected.check_shape(self, "ECCD", nodes, harmonics)

    def sample(self, vertex, h, n_tor, n_plane, n_period, modes):
        if vertex is None:
            self.check_shape(4, n_tor)
        slots = jnp.stack([h[:, 0] @ projected.coefficients(f, vertex, n_tor) for f in self])
        return synthesize(slots, n_plane, n_period, modes=modes)


class ActuatorSources(NamedTuple):
    """Frozen interval loads from host or device actuator helpers."""

    clouds: Clouds | None
    annuli: Annuli | None
    parallel: ParallelCurrent | None = None

    def apply(self, profiles, r, z, n_plane):
        if self.clouds is not None:
            if self.clouds.background.shape[1] != n_plane:
                raise ValueError("Injection data and plasma plane counts differ")
            main, impurity = self.clouds.sample(r, z)
            if profiles.neutrals is None:
                profiles = profiles._replace(particles=profiles.particles + main)
            else:
                profiles = profiles._replace(neutral_injection=main)
            imp = profiles.impurity
            if imp is not None:
                profiles = profiles._replace(impurity=imp._replace(source=imp.source + impurity))
        if self.annuli is not None:
            if self.annuli.toroidal is not None and self.annuli.toroidal.shape[1] != n_plane:
                raise ValueError("ECCD toroidal weights and plasma plane counts differ")
            current, heat = self.annuli.sample(r, z)
            profiles = profiles._replace(current=profiles.current + current)
            split = profiles.species
            if split is None:
                profiles = profiles._replace(heat=profiles.heat + heat)
            else:
                electron = split.electron._replace(source=split.electron.source + heat)
                profiles = profiles._replace(species=split._replace(electron=electron))
        return profiles
