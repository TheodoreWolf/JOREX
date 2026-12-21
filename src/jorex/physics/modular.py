"""Transport and background radiation for the modular JOREK models."""

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.layout import (
    check_bool,
    check_real,
    flatten_active_fields,
    is_jax_value,
    unflatten_fields,
)
from .impurities import BackgroundImpurity, RadiationPoint, background_radiation
from .profiles import NumericalProfile
from .transport import core_tanh, reduced_temperature
from .two_temperature import _CHARGE, _MU_ZERO


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ModularTransport:
    """Model 600 transport in JOREK units.

    Positive v_pinch_gauss is inward for either sign of the flux width.
    A numerical table replaces the Gaussian. The two heating coefficients
    are independent of the coefficients in the momentum equations.
    """

    central_density: float = 1.0
    v_pinch_gauss: float = 0.0
    v_pinch_psin: float = 0.0
    v_pinch_sig: float = 1.0
    visco_heating: float = 0.0
    visco_par_heating: float = 0.0
    t_min: float = 1.0e-20
    t_max_visco: float = 1.0e99
    eta_coul_log_dep: bool = field(default=True, metadata={"static": True})
    visco_old_setup: bool = field(default=False, metadata={"static": True})
    pinch_table: NumericalProfile | None = field(default=None, metadata={"static": True})
    # None maintains the equilibrium current on open field lines as well.
    current_cutoff: tuple[float, float, float] | None = None
    # eta_num_prof supplies (center, width) for a multiplicative profile.
    # Perpendicular profiles add (amplitude, center, width) to their bases.
    eta_num_prof: tuple[float, float] | None = None
    d_perp_num_tanh: tuple[float, float, float] | None = None
    zk_perp_num_tanh: tuple[float, float, float] | None = None
    zk_i_perp_num: float = 0.0
    zk_e_perp_num: float = 0.0
    zk_i_perp_num_tanh: tuple[float, float, float] | None = None
    zk_e_perp_num_tanh: tuple[float, float, float] | None = None
    # Model 600 atomic normalization and density cutoffs.
    central_mass: float = 2.01410177811
    rho_min: float = 1.0e-20
    rn0_min: float = 1.0e-8

    impurities: tuple[BackgroundImpurity, ...] = ()
    ne_si_min: float = 1.0e18
    te_ev_min: float = 5.0

    def validate(self):
        check_real(self.ne_si_min, "ne_si_min", nonnegative=True)
        check_real(self.te_ev_min, "te_ev_min", nonnegative=True)
        if len(self.impurities) > 5:
            raise ValueError("Model 600 supports at most five background impurities")
        for impurity in self.impurities:
            if not isinstance(impurity, BackgroundImpurity):
                raise TypeError("Expected BackgroundImpurity settings")
            impurity.validate()
            if impurity.table is None and len(self.impurities) > 1:
                raise ValueError("Multiple background impurities require ADAS")
        for k in ("eta_coul_log_dep", "visco_old_setup"):
            check_bool(getattr(self, k), k)
        if self.pinch_table is not None and not isinstance(self.pinch_table, NumericalProfile):
            raise TypeError("Expected a normalized-flux profile for the pinch")
        for k in ("central_density", "central_mass", "v_pinch_sig", "t_min", "t_max_visco"):
            check_real(getattr(self, k), k, positive=True)
        for k in (
            "visco_heating",
            "visco_par_heating",
            "zk_i_perp_num",
            "zk_e_perp_num",
            "rho_min",
            "rn0_min",
        ):
            check_real(getattr(self, k), k, nonnegative=True)
        for k in ("v_pinch_gauss", "v_pinch_psin"):
            check_real(getattr(self, k), k)
        for key in (
            "eta_num_prof",
            "d_perp_num_tanh",
            "zk_perp_num_tanh",
            "zk_i_perp_num_tanh",
            "zk_e_perp_num_tanh",
        ):
            shape = getattr(self, key)
            if shape is None:
                continue
            size = 2 if key == "eta_num_prof" else 3
            if not isinstance(shape, tuple) or len(shape) != size:
                raise ValueError(f"Expected {size} coefficients for {key}")
            if size == 3:
                check_real(shape[0], key)
            check_real(shape[-2], key)
            check_real(shape[-1], f"{key} width", positive=True)

        if self.current_cutoff is not None:
            if not isinstance(self.current_cutoff, tuple) or len(self.current_cutoff) != 3:
                raise ValueError("Expected current_cutoff=(center, flux width, vertical width)")
            center, width, height = self.current_cutoff
            check_real(center, "keep_current_psin_cutoff")
            check_real(width, "keep_current_psin_sig", positive=True)
            check_real(height, "keep_current_z_sig", positive=True)

    def validate_heat_layout(self, flow, *, split):
        """Avoid accepting coefficients that the selected heat equations ignore."""
        if split:
            if self.zk_perp_num_tanh is not None or (
                not is_jax_value(flow.zk_perp_num) and flow.zk_perp_num
            ):
                raise ValueError("Use zk_i_perp_num and zk_e_perp_num for split Model 600")
        elif (
            self.zk_i_perp_num_tanh is not None
            or self.zk_e_perp_num_tanh is not None
            or any(not is_jax_value(x) and x for x in (self.zk_i_perp_num, self.zk_e_perp_num))
        ):
            raise ValueError("Use zk_perp_num for single-temperature Model 600")

    def current_mask(self, normalized, z, saddles):
        """JOREK current.f90 confines the maintained drive, including in private flux."""
        if self.current_cutoff is None:
            return jnp.ones_like(normalized)
        center, width, height = self.current_cutoff
        mask = 0.5 * (1 - jnp.tanh((normalized - center) / width))
        if saddles is not None:
            (_, zl, lower), (_, zu, upper) = saddles
            mask *= jnp.where(lower != 0, 0.5 * (1 - jnp.tanh((zl - z) / height)), 1.0)
            mask *= jnp.where(upper != 0, 0.5 * (1 - jnp.tanh((z - zu) / height)), 1.0)
        return mask

    def pinch(self, normalized, width):
        if self.pinch_table is None:
            speed = self.v_pinch_gauss * jnp.exp(
                -(((normalized - self.v_pinch_psin) / self.v_pinch_sig) ** 2)
            )
        else:
            speed = self.pinch_table.sample(normalized)
        return jnp.sign(width) * speed

    def perpendicular_hyperdiffusion(self, flux, flow, *, split):
        """Density and heat coefficients in field order, before the R weight."""

        def evaluate(base, shape):
            if shape is None:
                return base
            amplitude, center, width = shape
            return base + amplitude * core_tanh(flux, center, width)

        density = evaluate(flow.d_perp_num, self.d_perp_num_tanh)
        if split:
            return (
                density,
                evaluate(self.zk_i_perp_num, self.zk_i_perp_num_tanh),
                evaluate(self.zk_e_perp_num, self.zk_e_perp_num_tanh),
            )
        return density, evaluate(flow.zk_perp_num, self.zk_perp_num_tanh)


class ModularPoint(NamedTuple):
    pinch: jax.Array
    heating: jax.Array
    d_heating: jax.Array
    par_heating: jax.Array
    d_eta_drho: jax.Array
    d_ohm_drho: jax.Array
    # Physical poloidal gradient of d²u/dphi². Absent in the old setup.
    grad_pp: tuple[jax.Array, jax.Array] | None
    radiation: RadiationPoint | None = None
    d_eta_dimp: jax.Array = 0.0
    d_ohm_dimp: jax.Array = 0.0


def coulomb_log(density, temperature, central_density, *, separate):
    """Electron-ion logarithm and slopes w.r.t. normalized density and T or Te."""
    unit = (_CHARGE * _MU_ZERO * 1.0e20) * central_density
    # Single-temperature states evolve the sum Ti + Te.
    te = temperature / (unit if separate else 2 * unit)
    n_cm = density * (central_density * 1.0e14)
    cold = te < 10.0
    scale = jnp.where(cold, 1.5, 1.0)
    log = (
        jnp.where(cold, 23.0, 24.1513)
        + scale * jnp.log(te)
        - 0.5 * jnp.log(jnp.maximum(n_cm, 1.0e10))
    )
    return (
        log,
        scale / temperature,
        -0.5 / jnp.maximum(density, 1.0e-4 / central_density) * (n_cm >= 1.0e10),
    )


def viscosity_temperature(raw, corrected, settings):
    """JOREK compares the raw T or Te to the limits, retaining equality."""
    return jnp.where(
        raw < settings.t_min,
        settings.t_min,
        jnp.where(raw > settings.t_max_visco, settings.t_max_visco, corrected),
    )


def modular_coefficients(
    fields, density, norm, width, coeff, physics, grad_pp, *, impurity=None, charge=None
):
    """Include the viscosity limits, heating and normalized Spitzer correction."""
    m = physics.modular
    split = physics.two_temperature
    raw = fields[..., 5 if split is None else 7]
    axis = physics.t_0 if split is None else split.electron.t_0
    corrected = reduced_temperature(raw, physics)
    if physics.visco_t_dependent:
        temperature = viscosity_temperature(raw, corrected, m)
        factor = (temperature / axis) ** -1.5
        slope = jnp.where((raw < m.t_min) | (raw > m.t_max_visco), 0.0, -1.5 * factor / temperature)
    else:
        factor, slope = 1.0, 0.0

    # The prescribed matrix uses slopes of the temperature power law at
    # the continued temperature. Hold the transport fixed below T_min.
    eta, ohm = coeff.eta_T, coeff.eta_T_ohm
    d_eta, d_ohm = coeff.deta_dT, coeff.deta_dT_ohm
    if physics.eta_t_dependent:
        low = raw < m.t_min
        factor_min = (m.t_min / axis) ** -1.5
        eta = jnp.where(low, physics.eta * factor_min, eta)
        ohm = jnp.where(low, physics.eta_ohmic * factor_min, ohm)
        d_eta = jnp.where(low, 0.0, d_eta)
        d_ohm = jnp.where(low, 0.0, d_ohm)
    d_eta_drho, d_ohm_drho = 0.0, 0.0
    d_eta_dimp, d_ohm_dimp = 0.0, 0.0
    ne = density
    if impurity is not None:
        ne = impurity.electron_density
        if physics.eta_t_dependent:
            # mod_plasma_functions scales eta before forming the charge slopes.
            eta, ohm = eta * charge.value, ohm * charge.value
            d_eta = d_eta * charge.value + eta * charge.temperature
            d_ohm = d_ohm * charge.value + ohm * charge.temperature
            d_eta_drho, d_ohm_drho = eta * charge.density, ohm * charge.density
            d_eta_dimp, d_ohm_dimp = eta * charge.impurity, ohm * charge.impurity
    if m.eta_coul_log_dep:
        central = m.central_density if split is None else split.central_density
        log, d_temp, d_density = coulomb_log(ne, corrected, central, separate=split is not None)
        core, _, _ = coulomb_log(1.0, axis, central, separate=split is not None)
        # A nonpositive logarithm is outside the collision model. Do not
        # accept an anti-diffusive step or flip the sign of resistivity.
        ratio = jnp.where((log > 0) & (core > 0), log / core, jnp.nan)
        d_temp = jnp.where(raw < corrected, 0.0, d_temp) / core
        if impurity is not None:
            # JOREK retains the density slope even at its logarithm floor.
            dn = -0.5 / jnp.maximum(ne, 1e-4 / central) / core
            d_temp += dn * impurity.dalpha * impurity.density
            d_imp = jnp.where(fields[..., -1] < impurity.density, 0.0, dn * impurity.alpha_e)
            d_density = jnp.where(fields[..., 4] < density, 0.0, dn)
            eta, ohm = eta * ratio, ohm * ratio
            d_eta_dimp = d_eta_dimp * ratio + eta * d_imp
            d_ohm_dimp = d_ohm_dimp * ratio + ohm * d_imp
        else:
            d_density = jnp.where(fields[..., 4] < density, 0.0, d_density) / core
        d_eta_drho = d_eta_drho * ratio + eta * d_density
        d_ohm_drho = d_ohm_drho * ratio + ohm * d_density
        d_eta = d_eta * ratio + eta * d_temp
        d_ohm = d_ohm * ratio + ohm * d_temp
        if impurity is None:
            eta, ohm = eta * ratio, ohm * ratio
    coeff = coeff._replace(
        eta_T=eta,
        eta_T_ohm=ohm,
        deta_dT=d_eta,
        deta_dT_ohm=d_ohm,
        visco_T=physics.visco * factor,
        dvisco_dT=physics.visco * slope,
    )
    point = ModularPoint(
        m.pinch(norm, width),
        m.visco_heating * factor,
        m.visco_heating * slope,
        m.visco_par_heating,
        d_eta_drho,
        d_ohm_drho,
        grad_pp,
        background_radiation(raw, ne, norm, physics) if m.impurities else None,
        d_eta_dimp,
        d_ohm_dimp,
    )
    return coeff, point


_FULL_TRANSPORT_DYNAMIC = (
    "central_density",
    "t_min",
    "t_max_visco",
    "t_max_eta_ohm",
    "zk_i_perp_num",
    "zk_e_perp_num",
    "central_mass",
)
_FULL_TRANSPORT_STATIC = ("eta_coul_log_dep", "jorek_hyper_resistivity")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FullTransport:
    """Transport controls for Model 750, with optional separate temperatures."""

    central_density: float = 1.0
    t_min: float = 1.0e-20
    t_max_visco: float = 1.0e99
    t_max_eta_ohm: float = 1.0e99
    zk_i_perp_num: float = 0.0
    zk_e_perp_num: float = 0.0
    eta_coul_log_dep: bool = True

    # Model 750 reads a positive eta_num as a positive bilaplacian on
    # the RHS. Keep the dissipative convention in the Python API.
    jorek_hyper_resistivity: bool = False
    central_mass: float = 2.01410177811

    def tree_flatten(self):
        return flatten_active_fields(self, _FULL_TRANSPORT_DYNAMIC, _FULL_TRANSPORT_STATIC)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return unflatten_fields(cls, aux_data, children)

    def validate(self):
        for key in ("eta_coul_log_dep", "jorek_hyper_resistivity"):
            check_bool(getattr(self, key), key)
        for k in ("central_density", "central_mass", "t_min", "t_max_visco", "t_max_eta_ohm"):
            check_real(getattr(self, k), k, positive=True)
        for k in ("zk_i_perp_num", "zk_e_perp_num"):
            check_real(getattr(self, k), k, nonnegative=True)


def full_resistivity(
    temp, density, physics, coefficient, *, ohmic=False, background=None, charge=None
):
    """Return eta and its temperature slope for the full-MHD weak curl.

    An explicit background selects the prescribed JOREK trial variation.
    Only the inner field derivative uses its tabulated slopes. Differentiating
    a complete timestep still sees each coefficient's background dependence.
    """
    trial = temp
    if background is not None:
        temp = background
    m = physics.modular
    split = physics.two_temperature
    core = physics.profile.t0 if split is None else split.electron.t_0
    corrected = jnp.maximum(temp, 1.0e-12)
    eta, slope, curvature = coefficient, 0.0, 0.0
    if physics.eta_t_dependent:
        limit = m.t_max_eta_ohm if ohmic else physics.t_max_eta
        t = jnp.where(temp < m.t_min, m.t_min, jnp.minimum(limit, corrected))
        eta = coefficient * (t / core) ** -1.5
        slope = jnp.where((temp < m.t_min) | (corrected > limit), 0.0, -1.5 * eta / t)
        if background is not None:
            curvature = -2.5 * slope / t
    if charge is not None:
        density = charge.ne
        if physics.eta_t_dependent:
            # mod_plasma_functions scales eta before forming the Zeff
            # slope, and omits the second derivative of the charge factor.
            def correction(z):
                return (z * (1.0 + 1.198 * z + 0.222 * z**2) / (1.0 + 2.966 * z + 0.753 * z**2)) / (
                    2.42 / 4.719
                )

            factor, derivative = jax.jvp(correction, (charge.zeff,), (charge.dzeff,))
            eta = eta * factor
            slope = slope * factor + eta * derivative
            curvature = curvature * factor + 2.0 * slope * derivative
    if m.eta_coul_log_dep:
        central = m.central_density if split is None else split.central_density
        log, dtemp, _ = coulomb_log(density, corrected, central, separate=split is not None)
        ref, _, _ = coulomb_log(1.0, core, central, separate=split is not None)
        ratio = jnp.where((log > 0) & (ref > 0), log / ref, jnp.nan)
        # The prescribed 750 weak curl uses the already scaled eta in
        # the derivative of the Coulomb factor. See the upstream probe.
        temp_term = eta * ratio if physics.jorek_linearization else eta
        dtemp = jnp.where(temp < corrected, 0.0, dtemp) / ref
        if charge is not None:
            # The density floor in coulomb_log_ei is in cm^-3.
            dn = charge.dalpha_e * charge.rhoimp / jnp.maximum(density, 1.0e-4 / central)
            dtemp -= 0.5 * dn / ref
        slope = slope * ratio + temp_term * dtemp
        eta = eta * ratio
        if background is not None:
            # mod_plasma_functions.f90:112-120 applies only one eV
            # conversion in the second derivative of the logarithm.
            unit = _CHARGE * _MU_ZERO * central * 1.0e20 * (2 if split is None else 1)
            second_log = -(unit / corrected) * dtemp
            if charge is not None:
                second_log += 0.5 * (dn**2 - unit / corrected * dn) / ref
            curvature = curvature * ratio + 2.0 * slope * dtemp + eta * second_log
    if background is not None:
        delta = trial - background
        return eta + delta * slope, slope + delta * curvature
    return eta, slope
