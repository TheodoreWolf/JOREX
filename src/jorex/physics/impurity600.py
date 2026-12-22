"""Model 600 coronal impurity, charge-dependent transport and energy transfer."""

import warnings
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.layout import check_real
from .adas import CoronalRadiation
from .impurities import RadiationPoint
from .profiles import Diffusivity
from .transport import corr_neg_temp, reduced_temperature
from .two_temperature import _AMU, _CHARGE, _ELECTRON_MASS, _MU_ZERO


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Impurity600:
    """One transported impurity mass density, included in total rho."""

    table: CoronalRadiation
    d_perp: float = 1.0e-5
    d_par: float = 0.0
    dn_perp_num: float = 0.0
    constant_source: float = 0.0
    density_threshold: float = -1.0e3
    total_threshold: float = 0.0
    diffusivity: Diffusivity | None = field(default=None, metadata={"static": True})

    def validate(self):
        if not isinstance(self.table, CoronalRadiation):
            raise TypeError("Expected an impurity table from read_adas")
        if self.diffusivity is not None and not isinstance(self.diffusivity, Diffusivity):
            raise TypeError("Expected Diffusivity for impurity transport")
        for name in ("d_perp", "d_par", "dn_perp_num"):
            check_real(getattr(self, name), name, nonnegative=True)
        for name in ("constant_source", "density_threshold", "total_threshold"):
            check_real(getattr(self, name), name)
        if self.table.species not in ("Ar", "Ne"):
            warnings.warn(
                f"Model 600 impurity species {self.table.species!r} has no explicit atomic mass "
                "in JOREK; falling back to 2.0 u (D2 mass)",
                RuntimeWarning,
                stacklevel=2,
            )

    def diffusion(self, fields, flux, d, d_par, cutoffs):
        """Apply the main, impurity and total mass thresholds in JOREK order."""
        rho, imp = fields[..., 4], fields[..., -1]
        di, dpi = self.d_perp, self.d_par
        if self.diffusivity is not None:
            di = self.diffusivity.evaluate(flux, di)
        threshold, replacement = cutoffs.density if cutoffs else (0.0, 1.0e-5)
        main = rho - imp < threshold
        total = (rho < self.total_threshold) & ~main
        trace = (imp < self.density_threshold) | total
        return (
            jnp.where(main | total, replacement, d),
            jnp.where(main | total, replacement, d_par),
            jnp.where(trace, replacement, di),
            jnp.where(trace, replacement, dpi),
        )


def mass_factors(species, central_mass):
    """construct_imp_charge_states uses a legacy mass ratio for Ne and Ar."""
    if species in ("Ar", "Ne"):
        mass = 40.0 if species == "Ar" else 20.0
        return mass, central_mass / mass * (2.0 / 2.01455279245)
    # The pinned model falls back to D2 for every other ADAS species.
    return 2.0, central_mass / 2.0


class ImpurityExchange(NamedTuple):
    heating: jax.Array
    density: jax.Array
    impurity: jax.Array
    ion: jax.Array
    electron: jax.Array


class IonizationPotential(NamedTuple):
    main: jax.Array
    impurity: jax.Array
    slope: jax.Array


class ImpurityPoint(NamedTuple):
    density: jax.Array
    total_density_slope: jax.Array
    electron_density: jax.Array
    alpha_i: jax.Array
    alpha_e: jax.Array
    dalpha: jax.Array
    d2alpha: jax.Array
    radiation: RadiationPoint
    potential: IonizationPotential | None
    exchange: ImpurityExchange | None
    source: jax.Array
    d_perp: jax.Array
    d_par: jax.Array


class ResistivityFactor(NamedTuple):
    """Multiplier and implicit slopes relative to the scaled resistivity."""

    value: jax.Array
    density: jax.Array
    impurity: jax.Array
    temperature: jax.Array


def _value_slope(fun, x):
    return jax.jvp(fun, (x,), (jnp.ones_like(x),))


def _thermalization(settings, mass, ratio, ion, electron, total, impurity, ne, mixture, charge):
    """construct_thermalization_terms, freezing both logarithms in the matrix."""
    ti, dti = ion
    te, dte = electron
    rho, drho = total
    imp, dimp = impurity
    alpha, dalpha = mixture
    z, z2, dz2 = charge
    n0 = settings.central_density * 1.0e20
    unit = _CHARGE * _MU_ZERO * n0
    main_mass = settings.central_mass * _AMU
    time = jnp.sqrt(_MU_ZERO * main_mass * n0)
    n_cm = jnp.maximum(ne * n0, 1.0e16) * 1.0e-6
    ev = te / unit

    def collision(m, charge, density):
        log = jnp.where(
            ev < 10.0 * charge**2,
            23.0 - jnp.log(jnp.sqrt(n_cm) * jnp.maximum(charge, 1e-30) * ev**-1.5),
            24.0 - jnp.log(jnp.sqrt(n_cm) / ev),
        )
        weighted = _ELECTRON_MASS * ti + m * te
        rate = (
            1.8e-19
            * jnp.sqrt(1.0e6 * _ELECTRON_MASS * m)
            * n0
            * 1.0e-6
            * log
            * (1.0e3 * weighted / unit) ** -1.5
            * time
        )
        freq = jnp.maximum(rate * density, 0.0)
        slope = -1.5 * freq / weighted
        return freq, rate, slope * _ELECTRON_MASS * dti, slope * m * dte

    bg, dbg, bti, bte = collision(main_mass, 1.0, rho - imp)
    dbg = jnp.where(rho > imp, dbg, 0.0)
    trace, dtrace, iti, ite = collision(mass * _AMU, z, z2 * ratio * imp)
    ite += trace * dz2 / jnp.maximum(z2, 1.0e-8)
    nu = bg + trace
    diff = ti - te
    heating = ImpurityExchange(
        nu * diff * ne,
        (dbg * ne + nu) * diff * drho,
        ((dtrace * ratio * z2 - dbg) * ne + nu * alpha) * diff * dimp,
        ((bti + iti) * diff + nu * dti) * ne,
        ((bte + ite) * diff - nu * dte) * ne + nu * diff * dalpha * imp,
    )
    return jax.tree.map(lambda x: jnp.where(ne < 0, 0.0, x), heating)


def _resistivity(rho, drho, imp, dimp, ne, alpha, dalpha, ratio, z2, dz2, charge):
    """Spitzer multiplier and prescribed d(eta_coef)/dZeff terms."""
    denominator = corr_neg_temp(ne, t_1=1.0e-3, corr_neg_temp_coef=(0.1, 0.1))
    raw = (rho + (ratio * z2 - 1.0) * imp) / denominator
    zeff = jnp.clip(raw, 1.0, charge)

    def scale(z):
        return z * (1.0 + 1.198 * z + 0.222 * z**2) / (1.0 + 2.966 * z + 0.753 * z**2)

    value, derivative = _value_slope(lambda z: scale(z) / scale(1.0), zeff)
    slope = jnp.where(raw == zeff, derivative / denominator, 0.0)
    return ResistivityFactor(
        value,
        slope * (1.0 - zeff) * drho,
        slope * (ratio * z2 - 1.0 - zeff * alpha) * dimp,
        slope * imp * (ratio * dz2 - zeff * dalpha),
    )


def impurity_coefficients(fields, physics, d_perp, d_par):
    """Evaluate charge at fixed density, then radiation at local electron density."""
    flow, m, split = physics.parallel, physics.modular, physics.two_temperature
    settings = physics.impurity
    table = settings.table
    norm = m if split is None else split
    mass, ratio = mass_factors(table.species, norm.central_mass)
    n0 = norm.central_density * 1e20
    unit = _CHARGE * _MU_ZERO * n0

    def density(x, coefs):
        return corr_neg_temp(
            x, t_1=flow.rho_1, t_min_neg=flow.rho_min_neg, corr_neg_temp_coef=coefs
        )

    rho, drho = _value_slope(lambda x: density(x, flow.corr_neg_dens_coef), fields[..., 4])
    imp, dimp = _value_slope(lambda x: density(x, (0.0, 1e-5)), fields[..., -1])
    raw = fields[..., physics.layout.te]
    fraction = 0.5 if split is None else 1.0

    def temperature(t):
        return reduced_temperature(t, physics)

    corrected, derivative = _value_slope(temperature, raw)
    te, dte = fraction * corrected, fraction * derivative
    curvature = fraction * _value_slope(lambda t: _value_slope(temperature, t)[1], raw)[1]
    ev = te / unit
    z, dz, ddz, z2, dz2, cost, dcost = table.charge_moments(ev)
    z = jnp.where(ev < 0.1, 0.0, z)
    alpha = ratio * z - 1.0
    dalpha = jnp.where(ev < 0.1, 0.0, ratio * dz * dte / unit)
    # The pinned second derivative multiplies by the continuation curvature.
    d2alpha = jnp.where(ev < 0.1, 0.0, ratio * ddz * curvature / unit**2)
    ne = rho + alpha * imp
    charge = table.fractions.shape[-1] - 1
    dz2 = dz2 * dte / unit
    resistivity = _resistivity(rho, drho, imp, dimp, ne, alpha, dalpha, ratio, z2, dz2, charge)

    active = (
        (ne * n0 > m.ne_si_min) & (raw * fraction / unit > m.te_ev_min) & (fields[..., -1] > 0.0)
    )
    rate, grad = table.coefficient(jnp.where(active, ne * n0, 1e18), jnp.where(active, ev, 1.0))
    scale = (2.0 / 3.0) * _MU_ZERO**1.5 * jnp.sqrt(norm.central_mass * _AMU) * n0**2.5 * ratio
    # radiation_function_linear already converts eV to T or Te. Model 600
    # multiplies by dTe0_corr_dT as well, including another 1/2 for shared T.
    radiation = RadiationPoint(
        jnp.where(active, scale * rate, 0.0),
        jnp.where(active, scale * grad * fraction * dte / unit, 0.0),
    )
    potential = None
    if table.ionization is not None:
        potential = IonizationPotential(13.6 * unit, cost * ratio * unit, dcost * ratio * dte)
    exchange = None
    if split is not None and split.thermalization:
        ti, dti = _value_slope(temperature, fields[..., 5])
        exchange = _thermalization(
            split,
            mass,
            ratio,
            (ti, dti),
            (te, dte),
            (rho, drho),
            (imp, dimp),
            ne,
            (alpha, dalpha),
            (z, z2, dz2),
        )
    point = ImpurityPoint(
        imp,
        drho,
        ne,
        ratio - 1.0,
        alpha,
        dalpha,
        d2alpha,
        radiation,
        potential,
        exchange,
        settings.constant_source,
        d_perp,
        d_par,
    )
    return point, resistivity


@jax.jit
def impurity_integrands(values, physics, psi_n=None):
    """Return thermal density factors, W/m³ radiated and J/m³ ionization for Model 600.

    Matches diagnostics/mod_integrals3D.f90: uses exact central_mass / A without
    the legacy evolution ratio, uncorrected Te_eV for background ADAS species,
    and no 0.1 eV cutoff on the diagnostic charge moment.
    """
    flow, m, split = physics.parallel, physics.modular, physics.two_temperature
    table = physics.impurity.table
    norm = m if split is None else split
    n0 = norm.central_density * 1.0e20
    unit = _CHARGE * _MU_ZERO * n0
    ratio = norm.central_mass / {"Ar": 40.0, "Ne": 20.0}.get(table.species, 2.0)

    layout = physics.layout
    rho = values[layout.rho]
    ri = values[layout.rhoimp]
    rho_corr = corr_neg_temp(
        rho,
        t_1=flow.rho_1,
        t_min_neg=flow.rho_min_neg,
        corr_neg_temp_coef=flow.corr_neg_dens_coef,
    )
    ri_corr = corr_neg_temp(
        ri,
        t_1=flow.rho_1,
        t_min_neg=flow.rho_min_neg,
        corr_neg_temp_coef=(0.0, 1.0e-5),
    )

    fraction = 1.0 if split is not None else 0.5
    raw_t = values[layout.te]
    raw_ev = fraction * raw_t / unit
    corr_ev = fraction * reduced_temperature(raw_t, physics) / unit
    z, _, _, _, _, cost, _ = table.charge_moments(corr_ev)

    alpha_i = ratio - 1.0
    alpha_e = ratio * z - 1.0
    if split is not None:
        ni = rho + alpha_i * ri
        ne = rho + alpha_e * ri
    else:
        ni = ne = rho + 0.5 * (alpha_i + alpha_e) * ri

    ne_si = jnp.maximum((rho_corr + alpha_e * ri_corr) * n0, 1.0e16)
    enabled = (ne_si > m.ne_si_min) & (raw_ev > m.te_ev_min)
    main_active = enabled & (ri > m.rn0_min)
    main_rate, _ = table.coefficient(
        ne_si, jnp.where(main_active, jnp.maximum(corr_ev, 1.0e-30), 1.0), tangent=False
    )
    power = jnp.where(main_active, main_rate * ratio * ri_corr * n0, 0.0)
    raw_te = jnp.where(enabled, raw_ev, 1.0)
    for item in m.impurities:
        if item.table is not None:
            bg_density = item.density
            if item.profile is not None:
                if psi_n is None:
                    raise ValueError(
                        "Normalized flux is required for profiled background impurities"
                    )
                bg_density = bg_density * item.profile.sample(psi_n)
            bg_active = enabled & (bg_density > 0.0)
            rate, _ = item.table.coefficient(
                ne_si, jnp.where(bg_active, raw_te, 1.0), tangent=False
            )
            power += jnp.where(bg_active, bg_density * rate, 0.0)
    power = jnp.where(enabled, ne_si * power, 0.0)

    if table.ionization is not None:
        energy = (ri * cost * ratio + (rho - ri) * 13.6) * _CHARGE * n0
    else:
        energy = jnp.zeros_like(rho)
    return ni, ne, power, energy
