"""Fixed background radiators in the Model 600 pressure equation."""

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.layout import check_real
from .adas import CoronalRadiation
from .profiles import NumericalProfile
from .transport import corr_neg_temp
from .two_temperature import _AMU, _CHARGE, _MU_ZERO


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BackgroundImpurity:
    """Density in m⁻³, atomic data and an optional normalized flux profile.

    Pass a table from read_adas, or explicitly pass None for the JOREK
    analytic argon fit. Only the ADAS path supports a nonuniform density.
    """

    density: float
    table: CoronalRadiation | None
    profile: NumericalProfile | None = field(default=None, metadata={"static": True})

    def validate(self):
        check_real(self.density, "nimp_bg", nonnegative=True)
        if self.table is not None and not isinstance(self.table, CoronalRadiation):
            raise TypeError("Expected a coronal radiation table from read_adas")
        if self.profile is not None:
            if self.table is None:
                raise ValueError("A background profile requires ADAS")
            if not isinstance(self.profile, NumericalProfile) or min(self.profile.y) < 0:
                raise ValueError("Expected a nonnegative background density profile")


class RadiationPoint(NamedTuple):
    """Normalized frad_bg and its matrix slope before multiplying by rho."""

    rate: jax.Array
    slope: jax.Array


def background_radiation(raw, density, flux, physics):
    """Evaluate Model 600 construct_radiation_parameters at quadrature points.

    raw is T (Ti + Te) or Te in JOREK units. The cutoff uses uncorrected
    Te, whereas the atomic lookup uses the continued temperature.
    """
    settings = physics.modular
    split = physics.two_temperature
    normalization = settings if split is None else split
    n0 = normalization.central_density * 1.0e20
    mass = normalization.central_mass * _AMU
    unit = _CHARGE * _MU_ZERO * n0
    scale = (5.0 / 3.0 - 1.0) * _MU_ZERO**1.5 * jnp.sqrt(mass) * n0**2.5

    def correct(t):
        return corr_neg_temp(
            t,
            t_1=physics.t_1,
            t_min_neg=physics.t_min_neg,
            corr_neg_temp_coef=physics.corr_neg_temp_coef,
        )

    total = raw if split is None else 2.0 * raw
    corrected, derivative = jax.jvp(correct, (total,), (jnp.ones_like(total),))
    te = corrected / (2.0 * unit)
    if settings.impurities[0].table is None:
        # JOREK's analytic argon branch has no ADAS cutoffs. Its prescribed
        # slope uses the shared-temperature factor even with separate Te.
        # The zero-temperature limit of both the fit and its slope is zero.
        impurity = settings.impurities[0]
        active = (impurity.density > 1.0e-16) & (te > 0)
        te = jnp.where(active, te, 1.0)
        offset = jnp.log(te / 20.0)
        weight = jnp.where(active, scale * (impurity.density / n0), 0.0)
        rate = weight * 2.4e-31 * jnp.exp(-((offset / 0.8) ** 2))
        return RadiationPoint(rate, -rate * offset / (0.8**2 * unit * te))

    ne = density * n0
    active = (ne > settings.ne_si_min) & (total / (2.0 * unit) > settings.te_ev_min)
    rate = slope = 0.0
    for impurity in settings.impurities:
        fraction = impurity.density / n0
        if impurity.profile is not None:
            fraction *= impurity.profile.sample(flux)
        weight = jnp.where(active & (fraction > 0), scale * fraction, 0.0)
        # mod_elt_matrix_fft multiplies by dT0_corr_dT, which is zero in
        # the Ti/Te build. The force still depends on Te in both builds.
        value, grad = impurity.table.coefficient(
            jnp.where(active, ne, 1.0e18), jnp.where(active, te, 1.0), tangent=split is None
        )
        rate += weight * value
        slope += weight * grad
    return RadiationPoint(rate, slope * derivative / (2.0 * unit))
