"""Model 600 diffusive deuterium and the prescribed pressure linearization."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .neutrals import FluidNeutrals, NeutralRates
from .transport import corr_neg_temp
from .two_temperature import _AMU, _CHARGE, _MU_ZERO

# mod_atomic_coeff_deuterium.f90, default fixed-density (10^20 m^-3) fits.
# Coefficients in descending powers of log10(Te / eV), in cm³-based units.
_ION = (0.018942148, -0.283846021, 1.694045818, -5.164073876, 7.925697878, -12.17397177)
_REC = (-0.000523617, 0.037488784, -0.312405179, 0.883520589, -2.046497531, -11.74749202)
_LINE = (0.026279151, -0.367640092, 1.992770100, -5.378600323, 7.350832521, -29.45315695)
_CONT = (0.000692804, 0.009293147, -0.191315426, 1.047258967, -1.981527194, -29.44512748)


def deuterium_rates(te, central_density, central_mass):
    """Normalized ionization, recombination, line and uncorrected continuum rates."""
    n0 = central_density * 1.0e20
    time = jnp.sqrt(_MU_ZERO * central_mass * _AMU * n0)
    ev = te / (_CHARGE * _MU_ZERO * n0)
    cold = ev < 0.2
    # Keep recombination at its 0.2 eV value below the fit range. JOREK
    # retains the one-sided derivatives at the endpoints of the interval.
    x = jnp.log10(jnp.where(cold, 0.2, jnp.where(ev > 1.0e4, 1.0e4, ev)))

    def fit(coefficients):
        y = coefficients[0]
        for c in coefficients[1:]:
            y = y * x + c
        return 10.0 ** (y - 6.0)

    particle = time * n0
    radiation = (2.0 / 3.0) * _MU_ZERO * n0 * particle
    return (
        jnp.where(cold, 0.0, particle * fit(_ION)),
        particle * fit(_REC),
        jnp.where(cold, 0.0, radiation * fit(_LINE)),
        jnp.where(cold, 0.0, radiation * fit(_CONT)),
    )


class NeutralPoint(NamedTuple):
    gas: FluidNeutrals
    ionization_energy: jax.Array
    corrected_density: jax.Array
    rates: NeutralRates
    slopes: NeutralRates


def neutral_coefficients(fields, physics):
    """Evaluate background rates and slopes once per plane and quadrature point."""
    gas, m, flow = physics.neutrals, physics.modular, physics.parallel
    layout = physics.layout
    norm = physics.two_temperature if layout.two_temperature else m
    rho, rn = fields[..., layout.rho], fields[..., layout.rhon]
    fraction = 1.0 if layout.two_temperature else 0.5
    te = fraction * fields[..., layout.te]
    rn_corr = corr_neg_temp(
        rn, t_1=flow.rho_1, t_min_neg=flow.rho_min_neg, corr_neg_temp_coef=(0.0, 1.0e-5)
    )
    n0 = norm.central_density * 1.0e20
    cost = gas.ksi_ion * n0

    def rates(t):
        ion, rec, line, cont = deuterium_rates(t, norm.central_density, norm.central_mass)
        active = rho >= m.rho_min
        ion = jnp.where(active & (rn >= m.rn0_min), ion, 0.0)
        rec = jnp.where(active, rec, 0.0)
        # The dielectronic cascade energy stays in the electron fluid.
        return ion, rec, line, cont - rec * cost

    values, slopes = jax.jvp(rates, (te,), (jnp.full_like(te, fraction),))

    # Analytic fixed argon background. The prescribed matrix uses half
    # the electron-temperature slope for either thermal layout.
    corrected = 0.5 * corr_neg_temp(
        2.0 * te,
        t_1=physics.t_1,
        t_min_neg=physics.t_min_neg,
        corr_neg_temp_coef=physics.corr_neg_temp_coef,
    )
    corrected = jnp.maximum(corrected, 1.0e-30)
    log = jnp.log(corrected / (20.0 * _CHARGE * _MU_ZERO * n0))
    time = jnp.sqrt(_MU_ZERO * norm.central_mass * _AMU * n0)
    bg = (2.0 / 3.0) * _MU_ZERO * time * n0 * gas.nimp_bg * 2.4e-31 * jnp.exp(-((log / 0.8) ** 2))
    dbg = -bg * log / (0.8**2 * corrected)
    return NeutralPoint(gas, cost, rn_corr, NeutralRates(*values, bg), NeutralRates(*slopes, dbg))


class NeutralSources(NamedTuple):
    plasma: jax.Array
    neutral: jax.Array
    loading: jax.Array
    ionization: jax.Array
    ion_loss: jax.Array
    electron_loss: jax.Array


def neutral_sources(
    point, rho, rn, ti, rho_corr, drn, dtemp, *, separate, impurity=None, rimp=0.0, dimp=0.0
):
    """Return net production, ionization and the two thermal pressure sinks.

    rho and rn are uncorrected trial values. rho_corr is the corrected
    plasma density. drn and dtemp are increments relative to the quadrature
    background. ti is Ti or total T.
    """
    rate = jax.tree.map(lambda x, dx: x + dtemp * dx, point.rates, point.slopes)
    electrons = rho
    ne_corr = main_corr = rho_corr
    if impurity is not None:
        electrons += impurity.alpha_e * rimp
        # The deuterium energy terms omit the impurity column in the
        # matrix. The momentum loading includes the charge slope.
        alpha = impurity.alpha_e + dtemp * impurity.dalpha
        ne_corr += alpha * impurity.density
        main_corr -= impurity.density
    ionization = electrons * rn * rate.ionization
    production = ionization - electrons * (rho - rimp) * rate.recombination
    neutral = loading = production
    ionization_cost = ionization
    if impurity is not None:
        charge_change = dtemp * impurity.dalpha * rimp
        loading += charge_change * (rn * rate.ionization - (rho - rimp) * rate.recombination)
        ionization_cost = (rho + alpha * (rimp - dimp)) * rn * rate.ionization
        if separate:
            ionization += charge_change * rn * rate.ionization
        else:
            # The shared-temperature neutral row lags the impurity
            # correction in the T column of the two reaction rates.
            neutral += dtemp * (
                (rho - electrons) * rn * point.slopes.ionization
                + (electrons * (rho - rimp) - rho**2) * point.slopes.recombination
            )
    # JOREK varies corrected densities with unit slope in the radiation
    # terms. In the Te row the rhon column uses the raw plasma density.
    rn_corr = point.corrected_density + drn
    line = ne_corr * rn_corr
    if separate:
        line += (electrons - ne_corr) * drn
    electron_loss = point.ionization_energy * ionization_cost + line * rate.line
    electron_loss += ne_corr * (main_corr * rate.continuum + rate.background)
    # The Ti row lags the recombination coefficient in the Te column.
    if separate:
        ion_loss = ti * rho_corr**2 * point.rates.recombination
    else:
        ion_loss = (1.0 / 3.0) * ti * rho_corr**2 * rate.recombination
    return NeutralSources(production, neutral, loading, ionization, ion_loss, electron_loss)
