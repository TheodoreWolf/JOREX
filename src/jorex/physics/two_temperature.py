"""Ion and electron heat transport and collisional exchange in reduced MHD."""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.layout import check_real, flatten_active_fields, unflatten_fields
from .profiles import Diffusivity
from .sources import heat_source, validate_gaussians
from .transport import corr_neg_temp

# JOREK models/constants.f90. Temperatures in the state are normalized.
_MU_ZERO = 4.0e-7 * math.pi
_CHARGE = 1.602176565e-19
_AMU = 1.660539040e-27
_ELECTRON_MASS = 9.10938291e-31


def _validate(value, name, *, positive=False):
    if isinstance(value, (jax.Array, jax.core.Tracer)):
        return
    if (
        isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"Invalid two-temperature coefficient {name}")


_SPECIES_DYNAMIC = ("t_0", "zk_par", "zk_perp", "heat", "gaussians", "heat_center", "heat_width")
_SPECIES_STATIC = ("diffusivity",)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SpeciesHeat:
    """Conductivities, central reference temperature and heat sources for one species."""

    t_0: float = 5.0e-7
    zk_par: float = 1.0
    zk_perp: float = 1.0e-5
    heat: float = 0.0
    gaussians: tuple[tuple[float, float, float], ...] = ()
    diffusivity: Diffusivity | None = None
    # Model 600 can set distinct radial heating envelopes for Ti and Te.
    heat_center: float | None = None
    heat_width: float | None = None

    def source(self, flux, physics):
        center = physics.heat_center if self.heat_center is None else self.heat_center
        width = physics.heat_width if self.heat_width is None else self.heat_width
        return heat_source(flux, self.heat, center, width, self.gaussians)

    def tree_flatten(self):
        return flatten_active_fields(
            self, _SPECIES_DYNAMIC, _SPECIES_STATIC, sequence_fields=("gaussians",)
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return unflatten_fields(cls, aux_data, children)

    def validate(self):
        _validate(self.t_0, "t_0", positive=True)
        for name in ("zk_par", "zk_perp"):
            _validate(getattr(self, name), name)
        if not isinstance(self.heat, (jax.Array, jax.core.Tracer)) and not math.isfinite(self.heat):
            raise ValueError("Expected finite species heating")
        validate_gaussians(self.gaussians)
        if self.heat_center is not None:
            check_real(self.heat_center, "species heat center")
        if self.heat_width is not None:
            check_real(self.heat_width, "species heat width", positive=True)
        if self.diffusivity is not None and not isinstance(self.diffusivity, Diffusivity):
            raise TypeError("Expected species heat diffusivity")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TwoTemperature:
    """Model 401 uses p = rho (Ti + Te) and a separate heat flux for each species.

    central_density is in units of 10^20 m^-3 and central_mass in atomic mass
    units. The electron temperature sets the resistivity and viscosity.
    """

    ion: SpeciesHeat = SpeciesHeat()
    electron: SpeciesHeat = SpeciesHeat()
    central_density: float = 1.0
    central_mass: float = 2.01410177811
    thermalization: bool = field(default=True, metadata={"static": True})

    def validate(self):
        for name in ("central_density", "central_mass"):
            _validate(getattr(self, name), name, positive=True)
        if not isinstance(self.thermalization, bool):
            raise TypeError("thermalization must be boolean")
        for species in (self.ion, self.electron):
            if not isinstance(species, SpeciesHeat):
                raise TypeError("Expected SpeciesHeat settings for each species")
            species.validate()


class _HeatPoint(NamedTuple):
    parallel: float
    derivative: float
    perpendicular: float
    source: float


class Exchange(NamedTuple):
    """Electron heating and JOREK's implicit slopes in corrected variables."""

    heating: float
    density: float
    ion: float
    electron: float


class _SpeciesPoint(NamedTuple):
    ion: _HeatPoint
    electron: _HeatPoint
    exchange: Exchange | None
    ti: float
    te: float


def electron_ion_exchange(rho, ti, te, settings: TwoTemperature, *, per_particle=False) -> Exchange:
    """Electron heating for positive corrected rho, Ti and Te.

    Models 401 and 750 use the rate per volume. The pure-plasma branch of
    Model 600 uses the per-particle rate in both pressure equations.
    JOREK holds the Coulomb logarithm fixed in the implicit matrix. The
    derivative of the *trajectory* still sees its dependence on the state.
    """
    if not settings.thermalization:
        return Exchange(0.0, 0.0, 0.0, 0.0)
    n_ref = 1.0e20 * settings.central_density
    m_i = _AMU * settings.central_mass
    unit = _CHARGE * _MU_ZERO * n_ref
    density_cm = jnp.maximum(rho * n_ref, 1.0e16) * 1.0e-6
    coulomb = 23.0 - 0.5 * jnp.log(density_cm) + 1.5 * jnp.log(te / unit)
    weighted = _ELECTRON_MASS * ti + m_i * te
    # Combine the mass and temperature factors with the conversion from
    # inverse seconds to normalized inverse time before applying the rate.
    frequency = (
        1.8e-19
        * jnp.sqrt(1.0e6 * _ELECTRON_MASS * m_i)
        * (1.0e-6 * n_ref * rho)
        * jnp.maximum(coulomb, 0.0)
        * (1.0e3 * weighted / unit) ** (-1.5)
        * jnp.sqrt(_MU_ZERO * m_i * n_ref)
    )
    rate = frequency if per_particle else frequency * rho
    heating = rate * (ti - te)
    density_slope = heating / rho if per_particle else 2.0 * frequency * (ti - te)
    return Exchange(
        heating,
        density_slope,
        rate - 1.5 * _ELECTRON_MASS * heating / weighted,
        -rate - 1.5 * m_i * heating / weighted,
    )


def species_coefficients(fields, flux, physics, *, source_flux=None):
    """Evaluate both heat fluxes and exchange once on the nonlinear state."""
    cfg, flow = physics.two_temperature, physics.parallel

    def corrected(value, edge, threshold, coefs):
        def f(x):
            return corr_neg_temp(x, t_1=edge, t_min_neg=threshold, corr_neg_temp_coef=coefs)

        return jax.jvp(f, (value,), (jnp.ones_like(value),))

    def species(temp, model, cutoffs):
        scale = 0.5 if physics.impurity is not None else 1.0
        t, dt = corrected(
            temp, scale * physics.t_1, scale * physics.t_min_neg, physics.corr_neg_temp_coef
        )
        parallel, slope = model.zk_par, 0.0
        if flow.zkpar_t_dependent:
            value = parallel * (t / model.t_0) ** 2.5
            slope = jnp.where(value > flow.zk_par_max, 0.0, 2.5 * value * dt / t)
            parallel = jnp.minimum(value, flow.zk_par_max)
        perp = model.zk_perp
        if model.diffusivity is not None:
            perp = model.diffusivity.evaluate(flux, perp)
        if cutoffs is not None:
            perp = cutoffs.perpendicular_value(temp, perp)
            parallel, slope = cutoffs.parallel_value(
                temp,
                parallel,
                slope,
                model.zk_par,
                model.t_0,
                flow.zkpar_t_dependent,
                physics.cutoffs,
                physics.modular,
            )
        heating = model.source((flux if source_flux is None else source_flux)[:, :1], physics)
        return _HeatPoint(parallel, slope, perp, heating), t, dt

    limits = physics.cutoffs
    ion, ti, dti = species(fields[..., 5], cfg.ion, limits and limits.heat)
    electron, te, dte = species(fields[..., 7], cfg.electron, limits and limits.electron)
    slopes = None
    if physics.impurity is None:
        # Evolving mixtures use their own charge-weighted exchange.
        rho, drho = corrected(fields[..., 4], flow.rho_1, flow.rho_min_neg, flow.corr_neg_dens_coef)
        ex = electron_ion_exchange(rho, ti, te, cfg, per_particle=physics.model == 600)
        slopes = Exchange(ex.heating, ex.density * drho, ex.ion * dti, ex.electron * dte)
    return _SpeciesPoint(ion, electron, slopes, ti, te)
