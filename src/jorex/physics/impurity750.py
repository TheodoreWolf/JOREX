"""Evolving impurity mass density and local coronal equilibrium in Model 750."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from ..core.layout import check_real, flatten_active_fields, unflatten_fields
from .adas import _LOG_N, _LOG_T, _SPECIES, CoronalRadiation, _interval
from .impurities import BackgroundImpurity
from .profiles import Diffusivity
from .transport import corr_neg_temp
from .two_temperature import _AMU, _CHARGE, _MU_ZERO

_K_BOLTZ = 1.3806488e-23


def read_ionization_energies(directory, species):
    """Read the optional ionNN_x.dat or ion_x.dat charge ladder, in eV."""
    suffix, charge = _SPECIES[species]
    for name in (suffix, suffix[2:]):
        path = Path(directory) / f"ion{name}.dat"
        if path.is_file():
            rows = path.read_text(encoding="ascii").replace("D", "E").replace("d", "e")
            data = np.loadtxt(rows.splitlines(), ndmin=2)
            if (
                data.shape != (charge, 2)
                or not np.array_equal(data[:, 0], np.arange(charge))
                or not np.isfinite(data).all()
                or np.any(data[:, 1] < 0)
            ):
                raise ValueError(
                    f"Expected consecutive stages 0 to {charge - 1} and energies in {path}"
                )
            return tuple(map(float, data[:, 1]))
    return ()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Impurity750:
    """One transported species, with optional additional uniform radiators.

    The main table supplies radiation and the species used for the mass ratio.
    JOREK computes charge moments from the first ADAS table, even when the
    main species comes later. In that case supply it as charge_table.
    """

    table: CoronalRadiation
    d_perp_imp: float = 1.0e-5
    d_par_imp: float = 0.0
    ne_si_min: float = 1.0e18
    te_ev_min: float = 5.0
    backgrounds: tuple[BackgroundImpurity, ...] = ()
    charge_table: CoronalRadiation | None = None
    diffusivity: Diffusivity | None = None
    ionization_energies: tuple[float, ...] = ()
    main_ionization_energies: tuple[float, ...] = ()
    constant_imp_source: float = 0.0
    dn_perp_num: float = 0.0

    def tree_flatten(self):
        return flatten_active_fields(
            self,
            (
                "d_perp_imp",
                "d_par_imp",
                "ne_si_min",
                "te_ev_min",
                "backgrounds",
                "constant_imp_source",
                "dn_perp_num",
            ),
            (
                "table",
                "charge_table",
                "diffusivity",
                "ionization_energies",
                "main_ionization_energies",
            ),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return unflatten_fields(cls, aux_data, children)

    @property
    def charge_data(self):
        return self.table if self.charge_table is None else self.charge_table

    def validate(self):
        if not isinstance(self.table, CoronalRadiation) or not isinstance(
            self.charge_data, CoronalRadiation
        ):
            raise TypeError("Model 750 impurities require ADAS data from read_adas")
        for key in (
            "d_perp_imp",
            "d_par_imp",
            "ne_si_min",
            "te_ev_min",
            "dn_perp_num",
            "constant_imp_source",
        ):
            check_real(getattr(self, key), key, nonnegative=True)
        if self.diffusivity is not None and not isinstance(self.diffusivity, Diffusivity):
            raise TypeError("Expected a perpendicular impurity diffusivity profile")
        if len(self.backgrounds) > 4:
            raise ValueError("At most four additional background species are supported")
        for item in self.backgrounds:
            if not isinstance(item, BackgroundImpurity):
                raise TypeError("Expected BackgroundImpurity settings")
            item.validate()
            if item.profile is not None:
                raise ValueError("Model 750 uses uniform background species only")
            if item.table is None and (len(self.backgrounds) != 1 or self.table.species != "Ar"):
                raise ValueError("The analytic argon term requires one Ar table")
        for energies, table in (
            (self.ionization_energies, self.charge_data),
            (self.main_ionization_energies, self.table),
        ):
            if not isinstance(energies, tuple) or (
                energies and len(energies) != table.fractions.shape[-1] - 1
            ):
                raise ValueError("Expected one ionization energy per charge transition")
            for energy in energies:
                check_real(energy, "ionization energy", nonnegative=True)


class ChargeState(NamedTuple):
    ratio: float
    alpha_i: float
    alpha_e: float
    dalpha_e: float
    d2alpha_e: float
    ne: float
    rhoimp: float
    zeff: float
    dzeff: float
    energy: float
    denergy: float
    hydrogen: float

    def thermal(self, separate):
        if separate:
            return self.alpha_e, self.dalpha_e, self.d2alpha_e
        return (self.alpha_i + self.alpha_e) * 0.5, self.dalpha_e * 0.5, self.d2alpha_e * 0.5


@lru_cache(maxsize=8)
def _charge_grid(data, energies):
    # construct_imp_charge_states interpolates at exactly 10^20 m^-3, a
    # coronal grid point. Reduce the charge ladders on the host before JIT.
    i = np.searchsorted(_LOG_N, 20.0)
    fractions, derivatives = data.fractions[i], data.d_fractions[i]
    z = np.arange(fractions.shape[-1], dtype=float)
    potential = np.cumsum((0.0, *energies)) if energies else np.zeros_like(z)
    weights = np.stack((z, z * z, potential), axis=1)
    moments = fractions @ weights
    slopes = derivatives @ weights
    # The pinned matrix uses the raw /K² value without converting to
    # normalized temperature, even when the first derivative is disabled.
    spline = CubicSpline(_LOG_T, moments[:, 0], bc_type="natural")
    t = 10.0**_LOG_T
    curvature = (spline(_LOG_T, 2) / (np.log(10.0) * t) ** 2 - slopes[:, 0] / t) * (
        _K_BOLTZ / _CHARGE
    ) ** 2
    return np.column_stack((moments, slopes, curvature))


def _normalization(physics):
    split = physics.two_temperature
    settings = physics.modular if split is None else split
    n0 = settings.central_density * 1.0e20
    unit = _CHARGE * _MU_ZERO * n0
    return n0, unit, settings.central_mass


def charge_state(values, physics, *, diagnostic=False):
    """Charge moments, pressure multipliers and ionization energies at one point."""
    cfg = physics.impurity
    separate = physics.two_temperature is not None
    _, unit, mass = _normalization(physics)
    # construct_imp_charge_states defaults to the D2 mass for other labels.
    ratio = mass / {"Ar": 40.0, "Ne": 20.0}.get(cfg.table.species, 2.0)
    temp = jnp.maximum(values[8 if separate else 7], 1.0e-12)
    te = temp / (unit if separate else 2.0 * unit)
    data = cfg.table if diagnostic else cfg.charge_data
    energies = cfg.ionization_energies if data is cfg.charge_data else cfg.main_ionization_energies
    grid = jnp.asarray(_charge_grid(data, energies))
    j, w, _ = _interval(_LOG_T, jnp.log10(te))
    moments = grid[j - 1] + jnp.clip(w, 0.0, 1.0)[..., None] * (grid[j] - grid[j - 1])
    z, z2, energy, dz, dz2, denergy, d2z = jnp.moveaxis(moments, -1, 0)
    if not diagnostic:
        z, dz, d2z = (jnp.where(te < 0.1, 0.0, x) for x in (z, dz, d2z))
    # dTe0_corr_dT is 1 for shared T and 0 for separate Te. This is
    # independent of the factor of two in the temperature lookup.
    convert = 0.0 if separate else 1.0 / unit
    ai, ae, dae = ratio - 1.0, ratio * z - 1.0, ratio * dz * convert
    rho = jnp.maximum(values[6], 1.0e-12)
    ri = jnp.maximum(values[-1], 1.0e-12)
    ne = rho + ae * ri
    denom = ne if separate else rho + (ai + ae) * 0.5 * ri
    denom = jnp.where(denom == 0.0, 1.0e-12, denom)
    zeff = (rho + (ratio * z2 - 1.0) * ri) / denom
    dzeff = (ratio * dz2 * convert - zeff * dae) * ri / denom
    upper = data.fractions.shape[-1] - 1
    dzeff = jnp.where((zeff >= 1.0) & (zeff <= upper), dzeff, 0.0)
    return ChargeState(
        ratio,
        ai,
        ae,
        dae,
        ratio * d2z,
        ne,
        ri,
        jnp.clip(zeff, 1.0, upper),
        dzeff,
        energy * unit * ratio,
        denergy * unit * ratio * convert,
        13.6 * unit if energies else 0.0,
    )


def radiation_loss(values, base, charge, physics, *, implicit):
    """Pressure sink and, in the inner solve, the prescribed trial variation."""
    cfg = physics.impurity
    separate = physics.two_temperature is not None
    n0, unit, mass = _normalization(physics)
    t_unit = unit if separate else 2.0 * unit
    raw = base[8 if separate else 7]
    delta = values[8 if separate else 7] - raw
    te = jnp.maximum(raw, 1.0e-12) / t_unit
    ne = charge.ne * n0
    scale = (physics.gamma - 1.0) * _MU_ZERO**1.5 * jnp.sqrt(mass * _AMU) * n0**2.5
    enabled = (ne > cfg.ne_si_min) & (raw / t_unit > cfg.te_ev_min)

    def coefficient(table, weight, active, tangent):
        rate, slope = table.coefficient(
            jnp.where(active, ne, 1.0e18), jnp.where(active, te, 1.0), tangent=tangent
        )
        factor = jnp.where(active, scale * weight, 0.0)
        return rate * factor, slope * factor / t_unit

    loss, slope = coefficient(
        cfg.table, charge.ratio, enabled & (base[-1] > 0), implicit and not separate
    )
    bg = dbg = 0.0
    for item in cfg.backgrounds:
        if item.table is None:
            offset = jnp.log(te / 20.0)
            bg = scale * item.density / n0 * 2.4e-31 * jnp.exp(-((offset / 0.8) ** 2))
            dbg = -bg * offset / (0.8**2 * unit * te)
        else:
            rate, grad = coefficient(
                item.table, item.density / n0, enabled & (item.density > 0), implicit
            )
            bg += rate
            dbg += grad
    rho, ri = values[6], values[-1]
    alpha = charge.alpha_e + charge.dalpha_e * delta
    # Qjac multiplies the background slope by alpha_e*rhoimp alone.
    # With neutrals JOREK also adds rho_corr*frad_bg in the neutral branch.
    result = (rho + alpha * ri) * (ri * (loss + slope * delta) + bg) + alpha * ri * dbg * delta
    if physics.neutrals is not None:
        result += jnp.maximum(rho, 1.0e-12) * (bg + delta * dbg)
    return result


@jax.jit
def impurity_integrands(values, physics):
    """Return thermal density factors, W/m³ radiated and J/m³ ionization.

    As in mod_integrals3D the diagnostic charge lookup uses the main
    species. The element matrix instead always takes the first table.
    """
    cfg = physics.impurity
    n0, unit, _ = _normalization(physics)
    separate = physics.two_temperature is not None
    it = 8 if separate else 7
    factor = 2.0 if separate else 1.0
    raw = values[it] * factor / (2.0 * unit)
    corrected = corr_neg_temp(values[it] * factor, t_1=physics.profile.t1) / factor
    te = jnp.maximum(corrected, 1.0e-12) * factor / (2.0 * unit)
    charge = charge_state(values.at[it].set(corrected), physics, diagnostic=True)
    rho, ri = values[6], values[-1]
    if physics.two_temperature is not None:
        ni = rho + charge.alpha_i * ri
        ne = rho + charge.alpha_e * ri
    else:
        ni = ne = rho + charge.thermal(False)[0] * ri

    # mod_integrals3D uses smooth density floors, a separate rn0_min
    # threshold and SI coefficients even when the residual uses a fit.
    edge = getattr(getattr(physics.profile, "density", None), "edge", 1.0)
    main = corr_neg_temp(rho, t_1=edge)
    impurity = corr_neg_temp(ri, t_1=edge, corr_neg_temp_coef=(0.0, 1.0e-5))
    density = jnp.maximum(n0 * (main + charge.alpha_e * impurity), 1.0e16)
    enabled = (density > cfg.ne_si_min) & (raw > cfg.te_ev_min)
    rate, _ = cfg.table.coefficient(density, te, tangent=False)
    power = jnp.where(ri > 1.0e-8, rate * charge.ratio * impurity * n0, 0.0)
    for item in cfg.backgrounds:
        if item.table is not None:
            rate, _ = item.table.coefficient(density, te, tangent=False)
            power += item.density * rate
    power = jnp.where(enabled, density * power, 0.0)
    energy = (ri * charge.energy + (rho - ri) * charge.hydrogen) / _MU_ZERO
    return ni, ne, power, energy
