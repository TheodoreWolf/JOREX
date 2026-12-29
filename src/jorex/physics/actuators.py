"""JOREK injection laws and fixed, interval-averaged reduced-MHD sources."""

import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..core.fourier import synthesize
from . import projected
from .two_temperature import _AMU, _CHARGE, _MU_ZERO


def parks_rate(radius, density, te_ev, central_density=1.0, central_mass=2.01410177811):
    """pellet_source2 NGS ablation in atoms/s, for SI radius, density and Te in eV."""
    n0 = central_density * 1e20
    time = math.sqrt(_MU_ZERO * central_mass * _AMU * n0)
    temperature = max(te_ev, 0.0) * _CHARGE * _MU_ZERO * n0
    volume = 4 * math.pi / 3 * radius**3
    return (
        2.01e4
        * central_density**-0.81
        * temperature**1.64
        * (max(density, 0.0) / n0) ** 0.33
        * volume**0.44
        * math.sqrt(2)
        * 1e20
        / time
    )


def spi_rate(radius, density, te_ev, *, model=1, species="D2", fraction=0.0, field=0.0):
    """update_spi models 1–3, in atoms/s. Radius in m, density in m⁻³, B in T.

    Pass main-equivalent mass density for model 1 and electron density for
    models 2–3. Fraction is the atomic fraction of Ne or Ar in a D shard.
    """
    if species not in ("D2", "Ne", "Ar") or not 0 <= fraction <= 1:
        raise ValueError("Expected a D2, Ne or Ar shard and fraction in [0, 1]")
    if (species == "D2" and fraction) or (0 < fraction < 1 and (species == "Ar" or model == 2)):
        raise ValueError("Unsupported shard mixture for this ablation law")
    n, t = max(density, 0.0), max(te_ev, 0.0)
    if model == 1:
        return 4.12e16 * radius ** (4 / 3) * n ** (1 / 3) * t**1.64
    if model == 2:
        r_cm, n_cm = radius * 100, n * 1e-6
        if not fraction:
            return 3.9e14 * r_cm**1.455 * n_cm**0.455 * t**1.679
        if species == "Ar":
            return 2.5e13 * r_cm**1.451 * n_cm**0.451 * t**1.679
        return (
            1.94e14
            * r_cm**1.44
            * n_cm**0.45
            * t**1.72
            * 0.02**-0.16
            * 20**-0.28
            * 10**-0.56
            * (2 / 3) ** 0.28
        )
    if model != 3:
        raise ValueError("Expected SPI ablation model 1, 2 or 3")
    if species == "Ne":
        factor = (27.0837 + math.tan(1.48709 * (1 - fraction) / (1 + fraction))) / (
            20.183 * fraction + 2.0141 * (1 - fraction)
        )
    elif fraction:
        factor = 36.6337 / 39.948
    else:
        factor = 39.0023 * 2 / 4.0282
    reduction = (2 / abs(field)) ** 0.843 if abs(field) > 2 else 1.0
    return (
        factor
        * 6.02214076e23
        * (radius / 0.002) ** (4 / 3)
        * (n / 1e20) ** (1 / 3)
        * (t / 2000) ** (5 / 3)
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

    r: np.ndarray
    z: np.ndarray
    width: np.ndarray
    background: np.ndarray
    impurity: np.ndarray

    def sample(self, r, z):
        distance2 = (r[:, None] - self.r) ** 2 + (z[:, None] - self.z) ** 2
        shape = jnp.exp(-distance2 / self.width**2)
        return shape @ self.background, shape @ self.impurity


class Annuli(NamedTuple):
    """Model 305/306 eccurrent_source, with optional co-located heating."""

    r_geo: np.ndarray
    radius: np.ndarray
    width: np.ndarray
    current: np.ndarray
    heat: np.ndarray

    def sample(self, r, z):
        radius = jnp.hypot(r[:, None] - self.r_geo, z[:, None])
        shape = jnp.exp(-0.5 * ((radius - self.radius) / self.width) ** 2)
        return (shape @ self.current)[:, None], (shape @ self.heat)[:, None]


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
    """Frozen interval loads. Construct via stepping.actuators.prepare_actuators."""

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
            current, heat = self.annuli.sample(r, z)
            profiles = profiles._replace(current=profiles.current + current)
            split = profiles.species
            if split is None:
                profiles = profiles._replace(heat=profiles.heat + heat)
            else:
                electron = split.electron._replace(source=split.electron.source + heat)
                profiles = profiles._replace(species=split._replace(electron=electron))
        return profiles
