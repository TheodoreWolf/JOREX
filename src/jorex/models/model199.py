"""Local reduced-MHD weak forms for JOREK Models 199, 303, 401 and 600.

The configurable kernel projects plane integrals with real Fourier transforms.
The independent direct quadrature below is useful for checking the weak form.
The field order is psi, u, zj, w, rho, T, followed by Vpar for Model 303.
Model 401 replaces T with Ti and appends Te. The integration measure follows
models/model199/mod_elt_matrix.f90, including the *sum* over toroidal planes.
"""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.elements import cubic_basis, fourier_basis, gauss4
from ..core.flux import profile_flux
from ..core.fourier import combine, synthesize, validate_spectrum
from ..core.interpolation import interpolate
from ..core.layout import FieldLayout
from ..core.layout import is_jax_value as _is_jax_value
from ..physics.actuators import ActuatorSources
from ..physics.bootstrap import Bootstrap, _bootstrap_delta
from ..physics.charge_exchange import ChargeExchangeFeedback
from ..physics.cutoffs import TransportCutoffs
from ..physics.impurity600 import Impurity600, ImpurityPoint, impurity_coefficients
from ..physics.modular import ModularPoint, ModularTransport, modular_coefficients
from ..physics.neutral600 import NeutralPoint, neutral_coefficients, neutral_sources
from ..physics.neutrals import FluidNeutrals
from ..physics.profiles import Diffusivity, EquilibriumProfiles, Neoclassical
from ..physics.runaways import RunawayMoments, _RunawayPoint
from ..physics.sheath import Sheath
from ..physics.sources import sources, validate_gaussians
from ..physics.transport import (
    corr_neg_temp,
    hyper_coefficients,
    reduced_temperature,
    transport,
    vertical_taper,
)
from ..physics.two_temperature import TwoTemperature, _SpeciesPoint, species_coefficients

_REDUCED_DYNAMIC_FIELDS = (
    "eta",
    "eta_num",
    "visco_num",
    "visco",
    "eta_ohmic",
    "d_par",
    "d_perp",
    "zk_par",
    "zk_perp",
    "f0",
    "theta",
    "zeta",
    "t_0",
    "t_1",
    "t_min_neg",
    "t_max_eta",
    "t_max_eta_ohm",
    "particles",
    "heat",
    "edge_particles",
    "particle_center",
    "particle_width",
    "edge_center",
    "edge_width",
    "heat_center",
    "heat_width",
    "particle_gaussians",
    "heat_gaussians",
    "ff_coef",
    "t_slope",
    "parallel",
    "two_temperature",
    "neoclassical",
    "modular",
    "neutrals",
    "impurity",
    "nu_phi_source",
    "cutoffs",
    "sheath",
    "runaways",
    "charge_exchange",
    "actuation",
)
_REDUCED_STATIC_FIELDS = (
    "eta_t_dependent",
    "visco_t_dependent",
    "corr_neg_temp_coef",
    "linear_run",
    "fix_axis_nodes",
    "keep_current",
    "equilibrium",
    "particle_diffusivity",
    "heat_diffusivity",
    "bootstrap",
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ParallelFlow:
    """Parallel velocity and pressure transport for Models 303, 401 and 600.

    Vpar is the coefficient of B in the parallel velocity. The heat
    equation advances pressure through the variations of both rho and T.
    """

    visco_par: float = 1.0e-5
    visco_par_num: float = 0.0
    d_perp_num: float = 0.0
    zk_perp_num: float = 0.0
    zk_par_max: float = 1.0e20
    rho_1: float = 1.0
    rho_min_neg: float = -1.0e12
    zkpar_t_dependent: bool = field(default=True, metadata={"static": True})
    normalized_velocity_profile: bool = field(default=True, metadata={"static": True})
    corr_neg_dens_coef: tuple[float, float] = field(default=(0.5, 0.5), metadata={"static": True})

    # None omits Hessian channels in the ordinary pressure-wave kernel.
    tau_ic: float | None = None
    wdia: bool = field(default=False, metadata={"static": True})
    # Taylor-Galerkin coefficients in the model's equation order.
    tgnum: tuple[float, ...] | None = None
    eta_num_t_dependent: bool = field(default=False, metadata={"static": True})
    visco_num_t_dependent: bool = field(default=False, metadata={"static": True})

    def validate(self):
        if (
            self.tau_ic is not None
            and not _is_jax_value(self.tau_ic)
            and (isinstance(self.tau_ic, bool) or not math.isfinite(self.tau_ic))
        ):
            raise ValueError("Expected finite tau_ic")
        if self.tgnum is not None and (
            not isinstance(self.tgnum, tuple)
            or any(
                not _is_jax_value(x) and (isinstance(x, bool) or not math.isfinite(x) or x < 0)
                for x in self.tgnum
            )
        ):
            raise ValueError("Expected nonnegative Taylor-Galerkin coefficients")
        for key in (
            "zkpar_t_dependent",
            "normalized_velocity_profile",
            "wdia",
            "eta_num_t_dependent",
            "visco_num_t_dependent",
        ):
            if not isinstance(getattr(self, key), bool):
                raise TypeError(f"{key} must be boolean")
        for key in (
            "visco_par",
            "visco_par_num",
            "d_perp_num",
            "zk_perp_num",
            "zk_par_max",
            "rho_1",
            "rho_min_neg",
        ):
            value = getattr(self, key)
            if not _is_jax_value(value) and (
                isinstance(value, bool)
                or not math.isfinite(value)
                or (key != "rho_min_neg" and value < 0)
            ):
                raise ValueError(f"Invalid parallel flow parameter {key}")
        if (
            not isinstance(self.corr_neg_dens_coef, tuple)
            or len(self.corr_neg_dens_coef) != 2
            or any(not math.isfinite(v) or v < 0 for v in self.corr_neg_dens_coef)
        ):
            raise ValueError("Expected two nonnegative density correction coefficients")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ReducedMHD:
    """Configurable Model 199, 303, 401 or 600 coefficients in normalized JOREK units.

    Defaults match the circular tearing case (tear_circ_199). Continuous scalar
    fields are registered as JAX pytree leaves so trajectories can be
    differentiated w.r.t. transport, time-integration, and source parameters.
    """

    eta: float = 1e-6
    eta_num: float = 0.0
    visco_num: float = 0.0
    visco: float = 1e-7
    eta_ohmic: float = 0.0
    d_par: float = 0.0
    d_perp: float = 1e-7
    zk_par: float = 1.0
    zk_perp: float = 1e-7
    f0: float = 10.0
    theta: float = 0.5
    zeta: float = 0.0
    t_0: float = 1e-6
    t_1: float = 1e-8
    t_min_neg: float = -1e12
    t_max_eta: float = 1e99
    t_max_eta_ohm: float = 1e99
    particles: float = 0.0
    heat: float = 0.0
    edge_particles: float = 0.0
    particle_center: float = 100.0
    particle_width: float = 0.1
    edge_center: float = 0.98
    edge_width: float = 0.01
    heat_center: float = 1.0
    heat_width: float = 0.1
    particle_gaussians: tuple[tuple[float, float, float], ...] = ()
    heat_gaussians: tuple[tuple[float, float, float], ...] = ()
    linear_run: bool = False
    fix_axis_nodes: bool = False
    keep_current: bool = True
    equilibrium: EquilibriumProfiles | None = None
    particle_diffusivity: Diffusivity | None = None
    heat_diffusivity: Diffusivity | None = None
    ff_coef: float = 1.173
    t_slope: float = -0.8
    eta_t_dependent: bool = True
    visco_t_dependent: bool = True
    corr_neg_temp_coef: tuple[float, float] = (0.5, 0.5)

    parallel: ParallelFlow | None = None
    # For 401 the species' own conductivities and heat sources replace
    # zk_par/zk_perp, heat, heat_gaussians and heat_diffusivity above.
    two_temperature: TwoTemperature | None = None
    neoclassical: Neoclassical | None = None
    bootstrap: Bootstrap | None = None
    modular: ModularTransport | None = None
    # Relax the poloidal flow toward equilibrium.potential / F0.
    nu_phi_source: float = 0.0
    cutoffs: TransportCutoffs | None = None
    sheath: Sheath | None = None
    neutrals: FluidNeutrals | None = None
    runaways: RunawayMoments | None = None
    charge_exchange: ChargeExchangeFeedback | None = None
    impurity: Impurity600 | None = None
    actuation: ActuatorSources | None = None

    @property
    def projected_fields(self):
        current = None if self.actuation is None else self.actuation.parallel
        return self.runaways, self.charge_exchange, current

    @property
    def has_projected_fields(self):
        return any(fields is not None for fields in self.projected_fields)

    def check_projected_fields(self, nodes, harmonics):
        for fields in self.projected_fields:
            if fields is not None:
                fields.check_shape(nodes, harmonics)

    @property
    def layout(self) -> FieldLayout:
        return FieldLayout.from_physics(self)

    @property
    def n_fields(self):
        return self.layout.n_fields

    @property
    def model(self):
        if self.modular is not None:
            return 600
        if self.two_temperature is not None:
            return 401
        return 199 if self.parallel is None else 303

    @classmethod
    def tearing(cls, **overrides):
        """Preset matching tear_circ_199 with optional parameter overrides."""
        return cls(**overrides)

    def tree_flatten(self):
        children = tuple(getattr(self, name) for name in _REDUCED_DYNAMIC_FIELDS)
        aux_data = tuple(getattr(self, name) for name in _REDUCED_STATIC_FIELDS)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = object.__new__(cls)
        for name, value in zip(_REDUCED_DYNAMIC_FIELDS, children, strict=True):
            object.__setattr__(obj, name, value)
        for name, value in zip(_REDUCED_STATIC_FIELDS, aux_data, strict=True):
            object.__setattr__(obj, name, value)
        return obj

    def __post_init__(self):
        if self.cutoffs is not None:
            if not isinstance(self.cutoffs, TransportCutoffs):
                raise TypeError("Expected TransportCutoffs")
            self.cutoffs.validate()
        if self.equilibrium is not None and not isinstance(self.equilibrium, EquilibriumProfiles):
            raise TypeError("Expected equilibrium profiles")
        if self.equilibrium is not None and self.equilibrium.potential is not None:
            if not _is_jax_value(self.f0) and self.f0 == 0:
                raise ValueError("A potential profile requires nonzero F0")
        elif not _is_jax_value(self.nu_phi_source) and self.nu_phi_source:
            raise ValueError("nu_phi_source requires a potential profile")
        if self.bootstrap is not None:
            if not isinstance(self.bootstrap, Bootstrap):
                raise TypeError("Expected bootstrap parameters")
            if self.parallel is None or self.equilibrium is None:
                raise ValueError("Bootstrap requires Model 303 or 401 and equilibrium profiles")
        for shape in (self.particle_diffusivity, self.heat_diffusivity):
            if shape is not None and not isinstance(shape, Diffusivity):
                raise TypeError("Expected a perpendicular diffusivity profile")
        for name in (
            "eta_t_dependent",
            "visco_t_dependent",
            "linear_run",
            "fix_axis_nodes",
            "keep_current",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        if (
            not isinstance(self.corr_neg_temp_coef, tuple)
            or len(self.corr_neg_temp_coef) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
                for v in self.corr_neg_temp_coef
            )
        ):
            raise ValueError("corr_neg_temp_coef must be a pair of finite nonnegative numbers")
        if self.modular is not None:
            if self.parallel is None or not isinstance(self.modular, ModularTransport):
                raise ValueError("Model 600 requires ParallelFlow and ModularTransport")
            self.modular.validate()
        if self.impurity is not None:
            if self.modular is None or not isinstance(self.impurity, Impurity600):
                raise ValueError("Evolving impurities require Model 600 and Impurity600 settings")
            self.impurity.validate()
            if self.parallel.tau_ic is not None or self.sheath is not None:
                raise ValueError("Model 600 impurities require fixed walls and tauIC=0")
            if len(self.modular.impurities) > 4 or any(
                bg.table is None for bg in self.modular.impurities
            ):
                raise ValueError("Evolving impurities allow up to four ADAS backgrounds")
        if self.neutrals is not None:
            if self.modular is None:
                raise ValueError("Reduced fluid neutrals require Model 600")
            if not isinstance(self.neutrals, FluidNeutrals):
                raise TypeError("Expected FluidNeutrals settings")
            self.neutrals.validate()
            if (
                (self.modular.impurities or self.impurity is not None)
                and not _is_jax_value(self.neutrals.nimp_bg)
                and self.neutrals.nimp_bg
            ):
                raise ValueError(
                    "Specify background cooling only once in ModularTransport.impurities"
                )
        if self.runaways is not None:
            if self.modular is None:
                raise ValueError("Prescribed runaway moments require Model 600")
            if not isinstance(self.runaways, RunawayMoments):
                raise TypeError("Expected RunawayMoments for Model 600")
            self.runaways.validate()
        if self.charge_exchange is not None:
            if self.modular is None or self.neutrals is not None or self.impurity is not None:
                raise ValueError(
                    "Kinetic charge exchange requires Model 600 without fluid neutrals "
                    "or evolving fluid impurities"
                )
            if not isinstance(self.charge_exchange, ChargeExchangeFeedback):
                raise TypeError("Expected projected ChargeExchangeFeedback")
            self.charge_exchange.validate()
        if self.neoclassical is not None and (
            self.parallel is None or not isinstance(self.neoclassical, Neoclassical)
        ):
            raise ValueError("Neoclassical friction requires a parallel velocity and coefficients")
        if self.parallel is not None:
            if not isinstance(self.parallel, ParallelFlow):
                raise TypeError("Expected ParallelFlow settings for Model 303")
            self.parallel.validate()
            if self.modular is not None:
                self.modular.validate_heat_layout(
                    self.parallel, split=self.two_temperature is not None
                )
            if self.parallel.tgnum is not None:
                if len(self.parallel.tgnum) != self.n_fields:
                    raise ValueError("Expected one tgnum coefficient per model equation")
                if self.neutrals is not None:
                    coefficient = self.parallel.tgnum[self.layout.rhon]
                    if not _is_jax_value(coefficient) and coefficient:
                        raise ValueError("Neutral Taylor-Galerkin stabilization is unsupported")
        if self.two_temperature is not None:
            if self.parallel is None or not isinstance(self.two_temperature, TwoTemperature):
                raise ValueError("Model 401 requires both ParallelFlow and TwoTemperature")
            self.two_temperature.validate()
            if self.equilibrium is not None and self.equilibrium.electron_temperature is None:
                raise ValueError("Model 401 needs both ion and electron profiles")
        if self.sheath is not None:
            if not isinstance(self.sheath, Sheath):
                raise TypeError("Expected Sheath settings")
            self.sheath.validate(self.layout)
            if self.linear_run:
                raise ValueError("Mach-one targets require an evolving axisymmetric background")
            if self.bootstrap is not None:
                raise ValueError("Sheath targets are incompatible with nested-surface bootstrap")
        if self.actuation is not None and not isinstance(self.actuation, ActuatorSources):
            raise TypeError("Expected ActuatorSources")
        validate_gaussians(self.particle_gaussians, self.heat_gaussians)
        for name in _REDUCED_DYNAMIC_FIELDS:
            if name.endswith("_gaussians") or name in (
                "parallel",
                "two_temperature",
                "neoclassical",
                "modular",
                "cutoffs",
                "sheath",
                "neutrals",
                "impurity",
                "runaways",
                "charge_exchange",
                "actuation",
            ):
                continue
            val = getattr(self, name)
            if _is_jax_value(val):
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Expected finite model 199 parameter for {name}")
        if not _is_jax_value(self.theta) and not 0 <= self.theta <= 1:
            raise ValueError("Invalid theta")
        if not _is_jax_value(self.zeta) and not 0 <= self.zeta <= 0.5:
            raise ValueError("Expected 0 <= zeta <= 0.5")
        for name in (
            "t_0",
            "t_1",
            "t_max_eta",
            "t_max_eta_ohm",
            "particle_width",
            "heat_width",
            "edge_width",
        ):
            val = getattr(self, name)
            if not _is_jax_value(val) and val <= 0:
                raise ValueError(f"Expected positive {name}")
        for name in (
            "eta",
            "eta_num",
            "visco_num",
            "visco",
            "eta_ohmic",
            "d_par",
            "d_perp",
            "zk_par",
            "zk_perp",
            "nu_phi_source",
        ):
            val = getattr(self, name)
            if not _is_jax_value(val) and val < 0:
                raise ValueError(f"Negative transport coefficient: {name}")


class Parameters(NamedTuple):
    """Time integration and transport. Coefficients are in normalized JOREK units.

    Pass effective transport values at the current state. Each parameter can be
    a scalar or an array broadcastable to (4 Gauss s, 4 Gauss t, n_plane).
    """

    dt: float
    dt_prev: float
    theta: float
    zeta: float
    f0: float
    eta: float
    eta_num: float
    visco: float
    eta_ohmic: float
    d_par: float
    d_perp: float
    zk_par: float
    zk_perp: float


class _ParallelPoint(NamedTuple):
    density: float
    dconductivity: float
    viscosity: float
    radial_viscosity: float
    neoclassical: tuple[float, float] | None = None
    rotation_gradient: float = 0.0
    tau_ic: float | None = None
    viscosity_curvature: float | None = None
    tgnum: tuple[float, ...] | None = None


class Profiles(NamedTuple):
    """Frozen sources and local temperature slopes, on the same grid as Parameters."""

    current: float = 0.0
    particles: float = 0.0
    heat: float = 0.0
    deta_dT: float = 0.0
    dvisco_dT: float = 0.0
    deta_ohmic_dT: float = 0.0
    parallel: _ParallelPoint | None = None
    species: _SpeciesPoint | None = None
    modular: ModularPoint | None = None
    # Relaxation rate and the two element derivatives of the target u.
    potential: tuple[float, float, float] | None = None
    deta_num_dT: float | None = None
    neutrals: NeutralPoint | None = None
    impurity: ImpurityPoint | None = None
    runaways: _RunawayPoint | None = None
    charge_exchange: ChargeExchangeFeedback | None = None
    neutral_injection: float = 0.0
    eccd_increment: float | None = None


_ZERO_PROFILES = Profiles()


def _quadrature(x, size, n_tor, n_plane, n_period, modes=None):
    """Test functions and geometry, flattened in (s, t, plane) order."""
    if x.shape != (4, 4, 2) or size.shape != (4, 4):
        raise ValueError("Expected x (4, 4, 2) and size (4, 4)")
    validate_spectrum(n_tor, n_plane, n_period, modes)
    points, weights = gauss4()
    h = jax.vmap(cubic_basis)(jnp.repeat(points, 4), jnp.tile(points, 4))
    rz = jax.vmap(lambda b: interpolate(x[:, None], size, b)[:3, 0])(h)
    phi = 2 * jnp.pi * jnp.arange(n_plane) / n_plane / n_period
    fourier = jax.vmap(lambda p: fourier_basis(p, n_tor, n_period, modes=modes))(phi)
    # Channels are value, d/ds, d/dt, d/dphi. The last channel uses H, dHZ.
    poloidal = h[:, [0, 1, 2, 0]] * size
    toroidal = fourier[:, [0, 0, 0, 1]]
    test = jnp.einsum("qcvd,pch->qpcvdh", poloidal, toroidal)
    w = jnp.outer(weights, weights).reshape(-1)
    return (
        test.reshape(-1, 4, 16 * n_tor),
        jnp.repeat(rz, n_plane, axis=0),
        jnp.repeat(w, n_plane),
    )


def _samples(test, values):
    # Keep harmonics adjacent inside each (vertex, degree) block.
    return test @ values.transpose(0, 2, 1, 3).reshape(-1, 6)


def _point_system(change, state, previous, rz, p, profiles):
    """Return a function to linearize and the RHS at a single integration point.

    Use value, two parametric gradients and a toroidal derivative.
    Diamagnetic drift adds three physical poloidal Hessian entries before
    the toroidal derivative. This channel count is independent of the modes.
    """
    (radius, _), (rs, zs), (rt, zt) = rz
    jac = rs * zt - rt * zs

    def gradient(ds, dt):
        return (zt * ds - zs * dt) / jac, (rs * dt - rt * ds) / jac

    v, vs, vt, *test_hessian, vp = jnp.eye(state.shape[0], dtype=jnp.float64)
    vr, vz = gradient(vs, vt)
    # Fortran takes the absolute values of the background rho and T only.
    # The trial variations and spatial derivatives keep their original signs.
    flow, split = profiles.parallel, profiles.species
    neutrals = profiles.neutrals
    imp = profiles.impurity
    base = state.at[0, 4:].set(jnp.abs(state[0, 4:])) if flow is None else state
    value, ds, dt, *hessian, dp = base + change
    dr, dz = gradient(ds, dt)
    psi, u, j, w, rho, temp, vpar = range(7)
    r2 = radius**2
    rho_hat = r2 * value[rho]
    rho_hat_r = 2 * radius * value[rho] + r2 * dr[rho]
    rho_hat_z = r2 * dz[rho]
    te = 7 if split is not None else temp
    rhon = 8 if split is not None else 7
    ri = rhon + int(neutrals is not None)

    if imp is not None:
        # Vary each tabulated quantity with its prescribed matrix slope.
        alpha_e = imp.alpha_e + imp.dalpha * change[0, te]
        dalpha = imp.dalpha + imp.d2alpha * change[0, te]
        imp_corr = imp.density + change[0, ri]
        ne_corr = flow.density + change[0, rho] + alpha_e * imp_corr

    def mixture(i):
        if split is None:
            return 0.5 * (imp.alpha_i + alpha_e), 0.5 * dalpha
        if i == te:
            return alpha_e, dalpha
        return imp.alpha_i, 0.0

    def pressure_density(i):
        if imp is None:
            return value[rho]
        return value[rho] + mixture(i)[0] * value[ri]

    def pressure_derivative(derivative, field, *, background=None):
        result = derivative[rho] * value[field] + value[rho] * derivative[field]
        if imp is not None:
            a, da = mixture(field)
            result += (
                a * derivative[ri] * value[field]
                + (a + da * value[field]) * value[ri] * derivative[field]
            )
            if background is not None and split is None:
                # construct_pressure uses Te=T/2 in alpha_e_bis. The T
                # column of the matrix uses the combined alpha_imp_bis.
                result -= 0.25 * imp.dalpha * base[0, temp] * value[ri] * background[temp]
        return result

    ps = pressure_derivative(ds, temp, background=base[1])
    pt = pressure_derivative(dt, temp, background=base[2])
    if split is not None:
        ps += pressure_derivative(ds, te)
        pt += pressure_derivative(dt, te)
    b2 = (p.f0**2 + dr[psi] ** 2 + dz[psi] ** 2) / r2
    eta = p.eta + profiles.deta_dT * change[0, te]
    eta_num = p.eta_num
    if profiles.deta_num_dT is not None:
        eta_num += profiles.deta_num_dT * change[0, te]
    viscosity = p.visco + profiles.dvisco_dT * change[0, te]
    ohmic = p.eta_ohmic + profiles.deta_ohmic_dT * change[0, te]
    modular = profiles.modular
    if modular is not None:
        eta += modular.d_eta_drho * change[0, rho]
        ohmic += modular.d_ohm_drho * change[0, rho]
        if imp is not None:
            eta += modular.d_eta_dimp * change[0, ri]
            ohmic += modular.d_ohm_dimp * change[0, ri]

    def bracket(a, b):
        return ds[a] * dt[b] - dt[a] * ds[b]

    def dot_grad(a):
        return vr * dr[a] + vz * dz[a]

    def along_b(fr, fz, fp):
        return (p.f0 / radius * fp + fr * dz[psi] - fz * dr[psi]) / radius

    def transport(a, parallel, perpendicular):
        parallel_product = along_b(vr, vz, vp) * along_b(dr[a], dz[a], dp[a])
        isotropic = dot_grad(a) + vp * dp[a] / r2
        return radius * (
            (parallel - perpendicular) / b2 * parallel_product + perpendicular * isotropic
        )

    # Without diamagnetic drift Model 600 evolves momentum in conservative
    # form. Both the new increment and the Gear history contain V d(rho).
    conservative = modular is not None and flow.tau_ic is None

    def mass(increment, *, history=False):
        ur, uz = gradient(increment[1, u], increment[2, u])
        zero = jnp.zeros_like(v)
        # JOREK uses raw R² rho in the poloidal Gear load, even when
        # the matrix and the modular parallel and thermal loads use rho_corr.
        inertial = base[0, rho] if flow is None or history else flow.density
        poloidal = -(radius**3) * inertial * (vr * ur + vz * uz)
        if conservative:
            ur0, uz0 = gradient(base[1, u], base[2, u])
            poloidal -= radius**3 * increment[0, rho] * (vr * ur0 + vz * uz0)
        terms = (
            v * increment[0, psi] / radius,
            poloidal,
            zero,
            zero,
            v * radius * increment[0, rho],
        )
        if flow is None:
            return jac * jnp.stack((*terms, v * radius * increment[0, temp]), axis=-1)
        # The parallel equation evolves rho B · d(Vpar B)/dt with the
        # leading toroidal inertia and the poloidal flux variation.
        psr, psz = gradient(base[1, psi], base[2, psi])
        dpr, dpz = gradient(increment[1, psi], increment[2, psi])
        parallel_mass = flow.density if split is not None or modular is not None else inertial
        momentum = parallel_mass * p.f0**2 * increment[0, vpar]
        if conservative:
            momentum += base[0, vpar] * p.f0**2 * increment[0, rho]
        coupled_mass = flow.density if split is not None or modular is not None else base[0, rho]
        momentum += coupled_mass * base[0, vpar] * (psr * dpr + psz * dpz)

        def pressure_mass(index, temperature):
            if imp is not None:
                temperature = base[0, index]
            result = parallel_mass * increment[0, index] + temperature * increment[0, rho]
            if imp is not None:
                a, da = mixture(index)
                t = base[0, index]
                result += (
                    imp.density * (a + t * da) * increment[0, index] + a * t * increment[0, ri]
                )
                if index == te and imp.potential is not None:
                    e = imp.potential
                    result += (2.0 / 3.0) * (
                        e.main * increment[0, rho]
                        + (e.impurity - e.main) * increment[0, ri]
                        + base[0, ri] * e.slope * increment[0, te]
                    )
            return v * radius * result

        ion = pressure_mass(temp, base[0, temp] if split is None else split.ti)
        terms = (*terms, ion, v * momentum / radius)
        if split is not None:
            terms = (*terms, pressure_mass(te, split.te))
        if neutrals is not None:
            terms = (*terms, v * radius * increment[0, rhon])
        if imp is not None:
            terms = (*terms, v * radius * increment[0, ri])
        return jac * jnp.stack(terms, axis=-1)

    # Poloidal brackets are already multiplied by the signed mapping Jacobian.
    induction = (
        v * eta * (value[j] - profiles.current) / radius * jac
        + v * bracket(psi, u)
        - v * p.f0 / radius * dp[u] * jac
        + eta_num * dot_grad(j) * jac
    )
    if profiles.eccd_increment is not None:
        # Move the current-increment column to the RHS in the coupled
        # block iteration. Only the old current multiplies d(eta)/dT.
        induction -= v * p.eta * p.theta * profiles.eccd_increment / radius * jac
    speed2 = r2 * (dr[u] ** 2 + dz[u] ** 2)
    # The default modular viscosity uses the full cylindrical stress. Its
    # second toroidal trial derivative is assembled separately below.
    stress_r, stress_z = dr[w], dz[w]
    if modular is not None and modular.grad_pp is not None:
        stress_r = r2 * dr[w] + 2 * radius * value[w] + modular.grad_pp[0]
        stress_z = r2 * dz[w] + modular.grad_pp[1]
    momentum = (
        -0.5 * speed2 * (vr * rho_hat_z - vz * rho_hat_r) * jac
        - rho_hat * r2 * value[w] * (vs * dt[u] - vt * ds[u])
        + v * bracket(psi, j)
        - viscosity * radius * (vr * stress_r + vz * stress_z) * jac
        - v * p.f0 / radius * dp[j] * jac
        + r2 * (vs * pt - vt * ps)
    )
    if profiles.potential is not None:
        # Adapt the Model 183 relaxation to u = Phi/F0. The poloidal
        # inertia has a minus sign. Freeze the target, varying u and rho.
        rate, target_s, target_t = profiles.potential
        target_r, target_z = gradient(target_s, target_t)
        slip = vr * (dr[u] - target_r) + vz * (dz[u] - target_z)
        momentum += rate * radius**3 * value[rho] * slip * jac
    current = -(dot_grad(psi) + v * value[j]) / radius * jac
    vorticity = -(dot_grad(u) + v * value[w]) * radius * jac
    density = (
        v * radius * profiles.particles * jac
        + v * r2 * bracket(rho, u)
        + 2 * v * radius * value[rho] * dz[u] * jac
        - transport(rho, p.d_par, p.d_perp) * jac
    )
    gm1 = 5.0 / 3.0 - 1.0
    thermal_current = value[j]
    if profiles.runaways is not None:
        # Model 600 REP uses the physical Z derivative of P_par + P_perp.
        # The prescribed moments have no trial variation. The resistivity
        # and thermal current still vary in the implicit heating term.
        rep = profiles.runaways
        _, pressure_z = gradient(rep.pressure_s, rep.pressure_t)
        momentum -= v * pressure_z * radius * jac
        thermal_current -= rep.j_phi
    ohmic_heat = gm1 * ohmic * (thermal_current / radius) ** 2
    heating = v * radius * jac * (profiles.heat + ohmic_heat)
    if flow is None:
        temperature = (
            heating
            + v * r2 * bracket(temp, u)
            + 2 * gm1 * v * radius * value[temp] * dz[u] * jac
            - transport(temp, p.zk_par, p.zk_perp) * jac
        )
        forcing = jnp.stack(
            (induction, momentum, current, vorticity, density, temperature), axis=-1
        )
    else:
        # The pressure equation accounts for the variation of both rho
        # and T. Only the total pressure accelerates the parallel flow.
        def along(i):
            return along_b(dr[i], dz[i], dp[i])

        def along_pressure(i, *, momentum=False):
            if imp is None:
                return value[rho] * along(i) + value[i] * along(rho)
            background = None
            if momentum and split is None:
                br, bz = gradient(base[1], base[2])
                background = along_b(br, bz, base[-1])
            return pressure_derivative(along_b(dr, dz, dp), i, background=background)

        gamma = gm1 + 1
        velocity = value[vpar]
        compression = along(vpar)
        parallel_divergence = velocity * along(rho) + value[rho] * compression
        if conservative:
            # Divergence of the advective mass flux, without sources,
            # diffusion or the prescribed pinch.
            loading = parallel_divergence - (rho_hat_r * dz[u] - rho_hat_z * dr[u]) / radius
        else:
            loading = profiles.particles
        if neutrals is not None:
            # Diffusive neutrals are stationary. Both momentum equations
            # include the net particle loading even in conservative form.
            reactions = neutral_sources(
                neutrals,
                value[rho],
                value[rhon],
                value[temp],
                flow.density + change[0, rho],
                change[0, rhon],
                change[0, te],
                separate=split is not None,
                impurity=imp,
                rimp=value[ri] if imp is not None else 0.0,
                dimp=change[0, ri] if imp is not None else 0.0,
            )
            loading += reactions.loading
            density += v * radius * jac * reactions.plasma
            gas = neutrals.gas
            neutral = (
                -radius
                * jac
                * (
                    v * (reactions.neutral - profiles.neutral_injection)
                    + gas.d_neutral_x * vr * dr[rhon]
                    + gas.d_neutral_y * vz * dz[rhon]
                    + gas.d_neutral_p * vp * dp[rhon] / r2
                )
            )
        momentum += radius**3 * loading * dot_grad(u) * jac
        density -= v * radius * jac * parallel_divergence
        bp_grad = along_pressure(temp, momentum=True)
        if imp is not None:
            # rho includes impurity mass. Replace only the portion of its
            # diffusive flux carried by the separately transported species.
            diffusion = transport(ri, imp.d_par, imp.d_perp) * jac
            density += (
                v * radius * jac * imp.source + transport(ri, p.d_par, p.d_perp) * jac - diffusion
            )
            impurity = (
                v * r2 * bracket(ri, u)
                + v
                * radius
                * jac
                * (imp.source + value[ri] * (2 * dz[u] - compression) - velocity * along(ri))
                - diffusion
            )

        def pressure_equation(i, kpar, slope, kperp, source):
            poloidal = pressure_derivative(ds, i) * dt[u] - pressure_derivative(dt, i) * ds[u]
            thermal = kpar + slope * change[0, i]
            return (
                source
                + v * r2 * poloidal
                + v
                * radius
                * jac
                * (
                    gamma * pressure_density(i) * value[i] * (2 * dz[u] - compression)
                    - velocity * along_pressure(i)
                )
                - transport(i, thermal, kperp) * jac
            )

        if split is None:
            energy = pressure_equation(temp, p.zk_par, flow.dconductivity, p.zk_perp, heating)
        else:
            bp_grad += along_pressure(te)
            ex = imp.exchange if imp is not None else split.exchange
            # Use equal and opposite source and matrix contributions, so
            # the transfer cancels when the two pressure equations are added.
            transfer = 0.0
            if ex is not None:
                transfer = (
                    ex.heating
                    + ex.density * change[0, rho]
                    + ex.ion * change[0, temp]
                    + ex.electron * change[0, te]
                )
                if imp is not None:
                    transfer += ex.impurity * change[0, ri]
            ion, elec = split.ion, split.electron
            energy = pressure_equation(
                temp,
                ion.parallel,
                ion.derivative,
                ion.perpendicular,
                v * radius * jac * (ion.source - transfer),
            )
            electrons = pressure_equation(
                te,
                elec.parallel,
                elec.derivative,
                elec.perpendicular,
                v * radius * jac * (elec.source + transfer + ohmic_heat),
            )
        # Integrate the parallel kinetic pressure gradient by parts.
        parallel = (
            radius
            * jac
            * (
                -v * (bp_grad + loading * velocity * b2)
                + 0.5 * velocity**2 * b2 * (value[rho] * along_b(vr, vz, vp) + v * along(rho))
                - flow.viscosity * dot_grad(vpar)
                - flow.radial_viscosity * vr * velocity
                + flow.rotation_gradient * dot_grad(psi)
            )
        )
        if modular is not None:
            # Thermalize stationary volume sources once, including impurity loading.
            particle_source = profiles.particles if imp is None else profiles.particles + imp.source
            energy += 0.5 * gm1 * v * radius * jac * (speed2 + velocity**2 * b2) * particle_source
            if imp is not None:
                rate, slope = imp.radiation
                ne = ne_corr
                if split is not None:
                    ne += (imp.total_density_slope - 1.0) * change[0, rho]
                loss = v * radius * jac * ne * imp_corr * (rate + slope * change[0, te])
                if imp.potential is not None:
                    # The potential is carried with each mass flux. There
                    # is no corresponding energy source for cold injection.
                    e = imp.potential

                    def advect(i):
                        return v * (r2 * bracket(i, u) - radius * jac * velocity * along(i))

                    def flux(i):
                        return (
                            advect(i)
                            + v * radius * jac * value[i] * (2 * dz[u] - compression)
                            - jac * transport(i, p.d_par, p.d_perp)
                        )

                    loss -= gm1 * (
                        e.main * (flux(rho) - flux(ri))
                        + e.impurity * (impurity - v * radius * jac * imp.source)
                        + e.slope * value[ri] * advect(te)
                    )
                if split is None:
                    # In the shared T RHS only, the poloidal parallel-flow
                    # term uses rn0 in place of rimp0 (JOREK line 2013).
                    a = 0.5 * (imp.alpha_i + imp.alpha_e + imp.dalpha * base[0, temp])
                    rn = base[0, rhon] if neutrals is not None else 0.0
                    energy += (
                        v
                        * base[0, vpar]
                        * (base[0, ri] - rn)
                        * a
                        * (base[1, temp] * base[2, psi] - base[2, temp] * base[1, psi])
                    )
                    # The toroidal Vpar column in the shared T matrix
                    # compresses rho alone (amat_n, JOREK line 4372).
                    energy += (
                        v
                        * gamma
                        * base[0, temp]
                        * base[0, ri]
                        * 0.5
                        * (imp.alpha_i + imp.alpha_e)
                        * p.f0
                        / radius
                        * change[-1, vpar]
                        * jac
                    )
                    energy -= loss
                else:
                    electrons -= loss
            if modular.radiation is not None:
                # The density variation acts only on the explicit rho
                # prefactor. ADAS density dependence is frozen in the matrix.
                rate, slope = modular.radiation
                cooling = (
                    v
                    * radius
                    * jac
                    * (
                        (flow.density + change[0, rho] if imp is None else ne_corr) * rate
                        + (flow.density if imp is None else imp.electron_density)
                        * slope
                        * change[0, te]
                    )
                )
                if split is None:
                    energy -= cooling
                else:
                    electrons -= cooling

            # Freeze the direction of the prescribed pinch in the matrix.
            # The density equation is in conservative form. Its companion
            # in the velocity equation advects the parallel velocity.
            pr, pz = gradient(base[1, psi], base[2, psi])
            pinch = (
                modular.pinch
                * value[rho]
                * radius
                * jac
                / jnp.sqrt(jnp.maximum(pr**2 + pz**2, 1.0e-30))
            )
            density -= pinch * (pr * vr + pz * vz)
            parallel += v * pinch * (pr * dr[vpar] + pz * dz[vpar])

            # Viscosity deposits energy in ions, or in the combined
            # pressure for a single T. Keep the parallel flux term after
            # integrating the viscous work by parts.
            heat_mu = modular.heating + modular.d_heating * change[0, te]
            energy += (
                gm1
                * radius
                * jac
                * (
                    modular.par_heating
                    * (v * (dr[vpar] ** 2 + dz[vpar] ** 2) + velocity * dot_grad(vpar))
                    - v * heat_mu * (dr[u] * stress_r + dz[u] * stress_z)
                )
            )

        if profiles.charge_exchange is not None:
            # CX transfers parallel momentum and energy, with zero mass
            # source. The work of the momentum transfer varies with vpar.
            cx = profiles.charge_exchange
            parallel += v * radius * jac * cx.momentum
            energy += v * radius * jac * cx.pressure(velocity, gamma)

        if neutrals is not None:
            friction = 0.5 * gm1 * (speed2 + velocity**2 * b2) * reactions.ionization
            energy += v * radius * jac * (friction - reactions.ion_loss)
            if split is None:
                energy -= v * radius * jac * reactions.electron_loss
            else:
                electrons -= v * radius * jac * reactions.electron_loss

        if flow.tgnum is not None:
            # Taylor-Galerkin stabilization. The outer residual multiplies
            # the force by dt, giving the dt² term in the discrete update.
            tg = flow.tgnum
            scale = 0.25 * p.dt * jac
            across_test = vr * dz[u] - vz * dr[u]
            along_test = along_b(vr, vz, vp)

            def across(i):
                return dr[i] * dz[u] - dz[i] * dr[u]

            def regularization(i):
                return scale * (
                    radius**3 * across(i) * across_test
                    + radius * velocity**2 * along(i) * along_test
                )

            momentum -= tg[1] * scale * rho_hat * radius**3 * across(w) * across_test
            drho = regularization(rho)
            density -= tg[4] * drho
            if imp is not None:
                dimp = regularization(ri)
                impurity -= tg[ri] * dimp

            def stabilize(i):
                result = value[i] * drho + value[rho] * regularization(i)
                if imp is not None:
                    a, da = mixture(i)
                    result += a * value[i] * dimp + (a + da * value[i]) * value[
                        ri
                    ] * regularization(i)
                return result

            energy -= tg[5] * stabilize(temp)
            parallel -= (
                tg[6]
                * scale
                * radius
                * velocity**2
                * b2
                * along(vpar)
                * (value[rho] * along_test + v * along(rho))
            )
            if split is not None:
                electrons -= tg[7] * stabilize(te)

        if flow.tau_ic is not None:
            # A single T represents Ti + Te, with equal species temperatures.
            # In Model 401 induction uses Pe, while the drift in the ion
            # momentum and continuity equations is driven by Pi.
            tau = flow.tau_ic if split is None else 2 * flow.tau_ic
            n = flow.density + change[0, rho]
            pi_s, pi_t = pressure_derivative(ds, temp), pressure_derivative(dt, temp)
            pi_r, pi_z = gradient(pi_s, pi_t)
            pe_s, pe_t = pressure_derivative(ds, te), pressure_derivative(dt, te)
            toroidal = p.f0 / radius
            induction += (
                v
                * tau
                * toroidal**2
                / (n * b2)
                * (pe_s * dt[psi] - pe_t * ds[psi] + toroidal * jac * pressure_derivative(dp, te))
            )
            rr, rz_cross, zz = hessian
            pi_rr = pressure_derivative(rr, temp) + 2 * dr[rho] * dr[temp]
            pi_rz = pressure_derivative(rz_cross, temp) + dr[rho] * dz[temp] + dz[rho] * dr[temp]
            pi_zz = pressure_derivative(zz, temp) + 2 * dz[rho] * dz[temp]
            gyro = rz_cross[u] * (pi_rr - pi_zz) - pi_rz * (rr[u] - zz[u])
            momentum -= (
                tau
                * radius**3
                * (
                    v * radius * (pi_s * dt[w] - pi_t * ds[w] + gyro * jac)
                    + pi_z * dot_grad(u) * jac
                )
            )
            density += 2 * v * tau * radius * pi_z * jac
            if flow.viscosity_curvature is not None:
                vrr, _, vzz = test_hessian
                w_dia = (
                    tau
                    / n
                    * (pi_rr + pi_r / radius + pi_zz - (dr[rho] * pi_r + dz[rho] * pi_z) / n)
                )
                dmu = profiles.dvisco_dT + flow.viscosity_curvature * change[0, te]
                momentum += (
                    radius
                    * jac
                    * w_dia
                    * (dmu * dot_grad(temp) + viscosity * (vrr + vr / radius + vzz))
                )

        if flow.neoclassical is not None:
            mu, ki = flow.neoclassical
            poloidal = (dr[psi] ** 2 + dz[psi] ** 2) / r2
            scale = poloidal + 1.0e-3
            drive = value[rho] * (dr[psi] * dr[u] + dz[psi] * dz[u] - velocity * poloidal)
            if flow.tau_ic is not None:
                drive += tau * (
                    dr[psi] * pi_r
                    + dz[psi] * pi_z
                    + ki * value[rho] * (dr[psi] * dr[temp] + dz[psi] * dz[temp])
                )
            force = mu * b2 * radius * jac * drive / scale
            parallel += v * force
            momentum += dot_grad(psi) * force / scale
        terms = (induction, momentum, current, vorticity, density, energy, parallel)
        if split is not None:
            terms = (*terms, electrons)
        if neutrals is not None:
            terms = (*terms, neutral)
        if imp is not None:
            terms = (*terms, impurity)
        forcing = jnp.stack(terms, axis=-1)
    zeta = p.zeta * 2 * p.dt / (p.dt + p.dt_prev)
    # The two elliptic constraints do not use the time integration factors.
    evolution = (jnp.arange(forcing.shape[-1]) // 2) != 1
    rhs = jnp.where(evolution, p.dt, 1.0) * forcing + zeta * mass(
        previous * p.dt / p.dt_prev, history=True
    )
    lhs = (1 + zeta) * mass(change) - jnp.where(evolution, p.theta * p.dt, 1.0) * forcing
    if imp is not None and imp.potential is not None:
        # The dE_ion/dT diffusive flux column is fully implicit for any theta.
        lhs = lhs.at[:, te].add(gm1 * p.dt * imp.potential.slope * change[0, te] * diffusion)
    return lhs, rhs


def _element_from_quad(test, rz, weights, values, deltas, params, profiles, n_plane, *, linearize):
    n_tor = values.shape[1]
    state = _samples(test, values)
    previous = _samples(test, deltas)

    def on_grid(a):
        return jnp.broadcast_to(jnp.asarray(a, jnp.float64), (4, 4, n_plane)).reshape(-1)

    args = (
        jnp.zeros_like(state),
        state,
        previous,
        rz,
        jax.tree.map(on_grid, params),
        jax.tree.map(on_grid, profiles),
    )
    point_fn = jax.jacfwd(_point_system, has_aux=True) if linearize else _point_system
    tangent, rhs = jax.vmap(point_fn)(*args)
    # JOREK numbers the harmonic fastest, then field, degree and vertex.
    weighted = test * weights[:, None, None]
    rhs = jnp.einsum("qri,qrf->if", weighted, rhs).reshape(16, n_tor, 6)
    rhs = rhs.transpose(0, 2, 1).reshape(-1)
    if not linearize:
        return rhs
    matrix = jnp.einsum("qri,qrfcg,qcj->ifjg", weighted, tangent, test)
    matrix = matrix.reshape(16, n_tor, 6, 16, n_tor, 6).transpose(0, 2, 1, 3, 5, 4)
    return matrix.reshape(rhs.size, rhs.size), rhs


def _element(
    values, deltas, x, size, params, profiles, n_plane, n_period, *, modes=None, linearize
):
    if values.ndim != 4 or values.shape[0] != 4 or values.shape[2:] != (4, 6):
        raise ValueError("Expected values (4, harmonics, 4, 6)")
    if deltas.shape != values.shape:
        raise ValueError("deltas must have the same shape as values")
    if values.dtype != jnp.float64 or deltas.dtype != jnp.float64:
        raise TypeError("Model 199 requires float64 coefficients")
    n_tor = values.shape[1]
    test, rz, weights = _quadrature(x, size, n_tor, n_plane, n_period, modes)
    return _element_from_quad(
        test, rz, weights, values, deltas, params, profiles, n_plane, linearize=linearize
    )


def _reduced_current_source(
    radius, psi, psi_axis, psi_bnd, physics: ReducedMHD, *, z=None, saddles=None
):
    if not physics.keep_current:
        return jnp.zeros_like(psi)
    width = psi_bnd - psi_axis
    normalized = jnp.clip((psi - psi_axis) / width, 0.0, 2.0)
    eq = physics.equilibrium
    if eq is not None:
        if saddles is None:
            return eq.current(radius, normalized, width)
        # current.f90 calls density, temperature and FFprime *before*
        # applying the optional Model 600 confinement mask. Each profile
        # adds its edge offset after the vertical taper, at fixed Z.
        broad = vertical_taper(z, saddles, 0.1)
        narrow = vertical_taper(z, saddles, 0.05)
        rho, drho = eq.density.evaluate(normalized, width)
        temp, dtemp = eq.total_temperature(normalized, width)
        ffprime, _ = eq.magnetic_drive(normalized, width)
        rho = eq.density.edge + (rho - eq.density.edge) * broad
        temp = eq.t1 + (temp - eq.t1) * narrow
        if eq.fprofile is None:
            ffprime = eq.ffprime.edge + (ffprime - eq.ffprime.edge) * broad
        return ffprime - radius**2 * (rho * dtemp * narrow + drho * broad * temp)
    ffprime = physics.ff_coef * (1.0 - normalized) + 0.5 / jnp.cosh(normalized - 10.0) ** 2 / width
    arg = normalized - 5.0
    dtemp = (
        (physics.t_0 - physics.t_1)
        / width
        * (
            physics.t_slope * (0.5 - 0.5 * jnp.tanh(arg))
            - (1.0 + physics.t_slope * normalized) * 0.5 / jnp.cosh(arg) ** 2
        )
    )
    if saddles is not None:
        ffprime *= vertical_taper(z, saddles, 0.1)
        dtemp *= vertical_taper(z, saddles, 0.05)
    return ffprime - radius**2 * dtemp


def _curved_derivatives(h, rz):
    """Remove the curvature of the coordinate map from (st, ss, tt)."""
    (rs, zs), (rt, zt) = rz.transpose(1, 2, 0)[1:3]
    jac = rs * zt - rt * zs
    dr = (zt[:, None] * h[:, 1] - zs[:, None] * h[:, 2]) / jac[:, None]
    dz = (rs[:, None] * h[:, 2] - rt[:, None] * h[:, 1]) / jac[:, None]
    # Subtract the second derivatives of the coordinate map before
    # contracting the physical Hessian with the inverse metric.
    corrected = h[:, 3:] - jnp.einsum("qcd,qdi->qci", rz[:, 3:], jnp.stack((dr, dz), axis=1))
    return dr, corrected, jac


def _poloidal_hessian(h, rz):
    """Transform the covariant Hessian to (RR, RZ, ZZ) on a curved element."""
    (rs, zs), (rt, zt) = rz.transpose(1, 2, 0)[1:3]
    _, covariant, jac = _curved_derivatives(h, rz)
    # H_RZ = J^(-T) H_st J^(-1) in matrix notation.
    metric = jnp.stack(
        (
            jnp.stack((-2 * zs * zt, zt**2, zs**2), axis=1),
            jnp.stack((rs * zt + rt * zs, -rt * zt, -rs * zs), axis=1),
            jnp.stack((-2 * rs * rt, rt**2, rs**2), axis=1),
        ),
        axis=1,
    )
    return (metric @ covariant) / jac[:, None, None] ** 2


def _laplacian(h, rz):
    """Poloidal cylindrical Laplacian of each trial on the curved element."""
    (r, _), (rs, zs), (rt, zt) = rz.T.swapaxes(0, 1)[:3]
    dr, corrected, jac = _curved_derivatives(h, rz)
    metric = jnp.stack((-2 * (rs * rt + zs * zt), rt**2 + zt**2, rs**2 + zs**2), axis=1)
    lap = jnp.einsum("qc,qci->qi", metric, corrected) / jac[:, None] ** 2
    return lap + dr / r[:, None], jac


def _plane_system(h, rz, weights, state, previous, params, profiles):
    """Form one fixed-size linearization per plane, independent of slot count."""
    points, n_plane = state.shape[:2]
    width = h.shape[-1] * state.shape[-1]

    def on_grid(a):
        return jnp.broadcast_to(jnp.asarray(a, jnp.float64), (points, n_plane))

    point = jax.jacfwd(_point_system, has_aux=True)
    planes = jax.vmap(point, in_axes=(0, 0, 0, None, 0, 0))
    tangent, rhs = jax.vmap(planes)(
        jnp.zeros_like(state),
        state,
        previous,
        rz[:, :3],
        jax.tree.map(on_grid, params),
        jax.tree.map(on_grid, profiles),
    )
    # Split off the phi derivative channel. It uses the value basis H
    # poloidally and the derivative of the real Fourier basis toroidally.
    bases = (h[:, : state.shape[2] - 1], h[:, :1])
    channels = (slice(None, -1), slice(-1, None))

    def matrix(a, b):
        block = tangent[:, :, channels[a], :, channels[b], :]
        weighted = bases[a] * weights[:, None, None]
        return jnp.einsum("qri,qprfcg,qcj->pifjg", weighted, block, bases[b]).reshape(
            n_plane, width, width
        )

    def load(a):
        weighted = bases[a] * weights[:, None, None]
        return jnp.einsum("qri,qprf->pif", weighted, rhs[:, :, channels[a]]).reshape(n_plane, width)

    return matrix(0, 0), matrix(0, 1), matrix(1, 0), matrix(1, 1), load(0), load(1)


def _toroidal_stress(h, rz, weights, values, n_plane, n_period, modes):
    """Gradient of u and of its second phi derivative at quadrature points."""
    (_, _), (rs, zs), (rt, zt) = rz[:, :3].transpose(1, 2, 0)
    jac = rs * zt - rt * zs
    ds, dt = h[:, 1], h[:, 2]
    grad = (
        jnp.stack(
            (zt[:, None] * ds - zs[:, None] * dt, rs[:, None] * dt - rt[:, None] * ds), axis=1
        )
        / jac[:, None, None]
    )
    u = values[..., 1].transpose(0, 2, 1).reshape(16, -1)
    coeff = grad @ u
    pp = synthesize(coeff, n_plane, n_period, modes=modes, derivative=2)
    return (
        (pp[:, 0], pp[:, 1]),
        grad,
        synthesize(coeff, n_plane, n_period, modes=modes),
        weights * jac * rz[:, 0, 0],
    )


def _stress_tangent(matrix, geometry, h, viscosity, heating, dt_theta, nf):
    """Assemble only the two nonzero blocks that multiply d²/dphi²."""
    _, grad, velocity, volume = geometry
    measure = dt_theta * volume[:, None]
    momentum = jnp.einsum("qki,qp,qkj->pij", grad, measure * viscosity, grad)
    energy = (5.0 / 3.0 - 1.0) * jnp.einsum(
        "qi,qp,qkp,qkj->pij", h[:, 0], measure * heating, velocity, grad
    )
    out = jnp.zeros_like(matrix)
    out = out.at[:, 1::nf, 1::nf].set(momentum)
    return out.at[:, 5::nf, 1::nf].set(energy)


def reduced_element_system(
    values,
    deltas,
    x,
    size,
    psi_axis,
    psi_bnd,
    dt,
    dt_prev,
    physics: ReducedMHD,
    *,
    bootstrap_table=None,
    saddles=None,
    vertex=None,
    n_plane=4,
    n_period=1,
    modes=None,
):
    """Assemble one reduced MHD element, optionally including parallel flow.

    For global runaway moments pass the four node indices in ``vertex``.
    Without indices the moments must already be local to this element.
    """
    nf = physics.n_fields
    if values.ndim != 4 or values.shape[0] != 4 or values.shape[2:] != (4, nf):
        raise ValueError(f"Expected values (4, harmonics, 4, {nf})")
    if deltas.shape != values.shape:
        raise ValueError("deltas must have the same shape as values")
    if values.dtype != jnp.float64 or deltas.dtype != jnp.float64:
        raise TypeError("Model 199 requires float64 coefficients")
    n_tor = values.shape[1]
    validate_spectrum(n_tor, n_plane, n_period, modes)
    points, w = gauss4()
    weights = jnp.outer(w, w).ravel()
    h = jax.vmap(cubic_basis)(jnp.repeat(points, 4), jnp.tile(points, 4))
    h = (h * size).reshape(16, 6, 16)
    rz = h @ x.reshape(16, 2)
    return _reduced_from_quad(
        values,
        deltas,
        h,
        rz,
        weights,
        psi_axis,
        psi_bnd,
        dt,
        dt_prev,
        physics,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
        bootstrap_table=bootstrap_table,
        saddles=saddles,
        vertex=vertex,
    )


def _reduced_from_quad(
    values,
    deltas,
    h,
    rz,
    weights,
    psi_axis,
    psi_bnd,
    dt,
    dt_prev,
    physics,
    *,
    n_plane,
    n_period,
    modes,
    bootstrap_table=None,
    saddles=None,
    vertex=None,
):
    """Assemble with scaled field basis h and independently tabulated geometry rz."""
    flow = physics.parallel
    split = physics.two_temperature
    nf = physics.n_fields
    n_tor = values.shape[1]
    blocks = h.shape[-1]
    poloidal_basis = h[:, :3]
    if flow is not None and flow.tau_ic is not None:
        poloidal_basis = jnp.concatenate((poloidal_basis, _poloidal_hessian(h, rz)), axis=1)

    def sample(a):
        coeff = a.transpose(0, 2, 3, 1).reshape(blocks, nf, n_tor)
        slots = jnp.einsum("qci,ifh->qcfh", poloidal_basis, coeff)
        poloidal = synthesize(slots, n_plane, n_period, modes=modes)
        phi = synthesize(slots[:, :1], n_plane, n_period, modes=modes, derivative=1)
        return jnp.concatenate((poloidal, phi), axis=1).transpose(0, 3, 1, 2)

    state, previous = sample(values), sample(deltas)
    fields = state[:, :, 0]
    radius = rz[:, 0, 0]
    cutoffs = physics.cutoffs
    raw = fields[..., 5 if split is None else 7]
    # In the evolving mixture both species are continued on the total
    # temperature scale before evaluating the electron resistivity.
    scale = 0.5 if physics.impurity is not None and split is not None else 1.0
    coeff = transport(
        raw,
        signed=flow is not None,
        t_min=cutoffs.t_min if cutoffs is not None and physics.model in (303, 401) else None,
        eta=physics.eta,
        visco=physics.visco,
        eta_ohmic=physics.eta_ohmic,
        t_0=physics.t_0 if split is None else split.electron.t_0,
        t_1=scale * physics.t_1,
        t_min_neg=scale * physics.t_min_neg,
        corr_neg_temp_coef=physics.corr_neg_temp_coef,
        t_max_eta=physics.t_max_eta,
        t_max_eta_ohm=physics.t_max_eta_ohm,
        eta_t_dependent=physics.eta_t_dependent,
        visco_t_dependent=physics.visco_t_dependent,
    )
    psi = fields[:, 0, 0]
    z = rz[:, 0, 1]
    current = _reduced_current_source(radius, psi, psi_axis, psi_bnd, physics, z=z, saddles=saddles)
    # The drive uses the first toroidal plane. Perpendicular transport
    # samples the local flux on every plane, including the private regions.
    norm = (fields[..., 0] - psi_axis) / (psi_bnd - psi_axis)
    coordinates = profile_flux(norm, z[:, None], saddles)
    particles, heat = sources(coordinates.source[:, 0], physics)
    if physics.modular is not None and physics.modular.current_cutoff is not None:
        current *= physics.modular.current_mask(norm[:, 0], z, saddles)
    eta_num, deta_num, visco_num = hyper_coefficients(raw, coordinates.diffusion, physics)
    current = current[:, None]
    if physics.bootstrap is not None:
        current = current + _bootstrap_delta(
            state, rz, norm, psi_bnd - psi_axis, bootstrap_table, physics
        )
    runaways = None
    if physics.runaways is not None:
        runaways = physics.runaways._sample(vertex, h, n_tor, n_plane, n_period, modes)
        # keep_current_prof suppresses only the REP correction in induction.
        if not physics.keep_current:
            current = current + runaways.j_phi
    d, k = physics.d_perp, physics.zk_perp
    if physics.particle_diffusivity is not None:
        d = physics.particle_diffusivity.evaluate(coordinates.diffusion, d)
    if physics.heat_diffusivity is not None:
        k = physics.heat_diffusivity.evaluate(coordinates.diffusion, k)
    d_par = physics.d_par
    impurity = charge = None
    if physics.impurity is not None:
        d, d_par, di, dpi = physics.impurity.diffusion(fields, norm, d, d_par, cutoffs)
        impurity, charge = impurity_coefficients(fields, physics, di, dpi)
    if cutoffs is not None:
        # Model 199 takes magnitudes of the background, unlike the flow models.
        rho, temp = fields[..., 4], fields[..., 5]
        if flow is None:
            rho, temp = jnp.abs(rho), jnp.abs(temp)
        threshold, replacement = cutoffs.density
        if impurity is None:
            d = jnp.where(rho < threshold, replacement, d)
            if physics.modular is not None:
                d_par = jnp.where(rho < threshold, replacement, d_par)
        if split is None:
            k = cutoffs.heat.perpendicular_value(temp, k)
    parallel = None
    zk_par = physics.zk_par
    species = (
        None
        if split is None
        else species_coefficients(
            fields, coordinates.diffusion, physics, source_flux=coordinates.source
        )
    )
    modular = stress = None
    if flow is not None:
        density = corr_neg_temp(
            fields[..., 4],
            t_1=flow.rho_1,
            t_min_neg=flow.rho_min_neg,
            corr_neg_temp_coef=flow.corr_neg_dens_coef,
        )
        if physics.modular is not None:
            if not physics.modular.visco_old_setup:
                stress = _toroidal_stress(h, rz, weights, values, n_plane, n_period, modes)
            coeff, modular = modular_coefficients(
                fields,
                density,
                coordinates.diffusion,
                psi_bnd - psi_axis,
                coeff,
                physics,
                None if stress is None else stress[0],
                impurity=impurity,
                charge=charge,
            )
        slope = 0.0
        if split is None and flow.zkpar_t_dependent:
            corrected = corr_neg_temp(
                fields[..., 5],
                t_1=physics.t_1,
                t_min_neg=physics.t_min_neg,
                corr_neg_temp_coef=physics.corr_neg_temp_coef,
            )
            zk_par = zk_par * (corrected / physics.t_0) ** 2.5
            slope = jnp.where(zk_par > flow.zk_par_max, 0.0, 2.5 * zk_par / corrected)
            zk_par = jnp.minimum(zk_par, flow.zk_par_max)
        if cutoffs is not None and split is None:
            zk_par, slope = cutoffs.heat.parallel_value(
                fields[..., 5],
                zk_par,
                slope,
                physics.zk_par,
                physics.t_0,
                flow.zkpar_t_dependent,
                cutoffs,
                physics.modular,
            )
        viscosity, radial = flow.visco_par, 0.0
        if not flow.normalized_velocity_profile:
            viscosity = viscosity * (physics.f0 / radius[:, None]) ** 2
            radial = -2 * viscosity / radius[:, None]
        neo = None if physics.neoclassical is None else physics.neoclassical.evaluate(norm[:, :1])
        rotation = physics.equilibrium.rotation if physics.equilibrium is not None else None
        gradient = 0.0
        if rotation is not None and (rotation.table is not None or abs(rotation.core) >= 1.0e-12):
            # Sample the target on plane one, varying grad(psi) in each
            # trial direction while holding dV/dpsi fixed in the matrix.
            _, dv = rotation.evaluate(norm[:, :1], psi_bnd - psi_axis)
            scale = 1.0 if flow.normalized_velocity_profile else 2 * jnp.pi * physics.f0
            gradient = flow.visco_par * scale * dv
        curvature = None
        if flow.tau_ic is not None and flow.wdia:
            temperature = reduced_temperature(raw, physics)
            curvature = -2.5 * coeff.dvisco_dT / temperature
        parallel = _ParallelPoint(
            density, slope, viscosity, radial, neo, gradient, flow.tau_ic, curvature, flow.tgnum
        )
    params = Parameters(
        dt=dt,
        dt_prev=dt_prev,
        theta=physics.theta,
        zeta=physics.zeta,
        f0=physics.f0,
        eta=coeff.eta_T,
        eta_num=eta_num,
        visco=coeff.visco_T,
        eta_ohmic=coeff.eta_T_ohm,
        d_par=d_par,
        d_perp=d,
        zk_par=zk_par,
        zk_perp=k,
    )
    potential = None
    if physics.equilibrium is not None and physics.equilibrium.potential is not None:
        # A flux-surface target is axisymmetric even with perturbed psi.
        # Interpolate only the mean, avoiding a plane-dependent forcing.
        flux, flux_s, flux_t = (h[:, :3] @ values[:, 0, :, 0].reshape(blocks)).T
        width = psi_bnd - psi_axis
        _, slope = physics.equilibrium.potential.evaluate((flux - psi_axis) / width, width)
        du = slope / physics.f0
        potential = physics.nu_phi_source, (du * flux_s)[:, None], (du * flux_t)[:, None]
    profiles = Profiles(
        current=current,
        particles=particles[:, None],
        heat=heat[:, None],
        deta_dT=coeff.deta_dT,
        deta_num_dT=deta_num,
        dvisco_dT=coeff.dvisco_dT,
        deta_ohmic_dT=coeff.deta_dT_ohm,
        parallel=parallel,
        species=species,
        modular=modular,
        potential=potential,
        impurity=impurity,
        neutrals=neutral_coefficients(fields, physics) if physics.neutrals is not None else None,
        runaways=runaways,
        charge_exchange=(
            physics.charge_exchange._sample(vertex, h, n_tor, n_plane, n_period, modes)
            if physics.charge_exchange is not None
            else None
        ),
    )
    if physics.actuation is not None:
        profiles = physics.actuation.apply(profiles, radius, z, n_plane)
        if physics.actuation.parallel is not None:
            old, increment = physics.actuation.parallel.sample(
                vertex, h, n_tor, n_plane, n_period, modes
            )
            profiles = profiles._replace(current=profiles.current + old, eccd_increment=increment)
    p, n, k, kn, rp, rk = _plane_system(
        poloidal_basis, rz, weights, state, previous, params, profiles
    )
    lap, jac = _laplacian(h, rz)

    def biharmonic(matrix, load, row, col, coefficient, measure):
        field = values[..., col].transpose(0, 2, 1).reshape(blocks, n_tor)
        if jnp.ndim(coefficient) == 2:
            # Multiply on physical planes so a perturbed coefficient couples
            # harmonics. Only the diffused field varies in the implicit solve.
            hyper = jnp.einsum("qi,qp,qj->pij", lap, measure[:, None] * coefficient, lap)
            planes = synthesize(field, n_plane, n_period, modes=modes)
            force = jnp.einsum("pij,jp->pi", hyper, planes)
        else:
            hyper = (lap.T * (measure * coefficient)) @ lap
            force = synthesize(hyper @ field, n_plane, n_period, modes=modes).T
        matrix = matrix.at[:, row::nf, col::nf].add(physics.theta * hyper)
        load = load.at[:, row::nf].add(-force)
        return matrix, load

    measure = weights * jac * dt
    p, rp = biharmonic(p, rp, 1, 3, visco_num, measure)
    if flow is not None:
        if physics.modular is None:
            coefficients = (flow.d_perp_num, flow.zk_perp_num)
            if split is not None:
                coefficients += (flow.zk_perp_num,)
        else:
            coefficients = physics.modular.perpendicular_hyperdiffusion(
                coordinates.diffusion, flow, split=split is not None
            )
        volume = measure * radius
        indices = (4, 5) if split is None else (4, 5, 7)
        for index, nu in zip(indices, coefficients, strict=True):
            p, rp = biharmonic(p, rp, index, index, nu, volume)
        p, rp = biharmonic(p, rp, 6, 6, flow.visco_par_num, volume)
        if physics.neutrals is not None:
            rn = physics.layout.rhon
            p, rp = biharmonic(p, rp, rn, rn, physics.neutrals.dn_perp_num, volume)
        if physics.impurity is not None:
            ri = physics.layout.rhoimp
            p, rp = biharmonic(p, rp, ri, ri, physics.impurity.dn_perp_num, volume)
    nn = None
    if stress is not None:
        nn = _stress_tangent(p, stress, h, coeff.visco_T, modular.heating, dt * physics.theta, nf)
    return combine(p, n, k, kn, rp, rk, nn, n_tor=n_tor, n_period=n_period, modes=modes)


def element_system(
    values, deltas, x, size, params, profiles=_ZERO_PROFILES, *, n_plane=4, n_period=1, modes=None
):
    """Assemble (ELM, RHS) for one element, with static plane count and period.

    Gather values and deltas as (vertex, harmonic, degree, field), x as
    (vertex, degree, R/Z), and size as (vertex, degree). Geometry must be
    regular at all quadrature points. Both time steps must be positive.
    """
    return _element(
        values, deltas, x, size, params, profiles, n_plane, n_period, modes=modes, linearize=True
    )


def element_rhs(
    values, deltas, x, size, params, profiles=_ZERO_PROFILES, *, n_plane=4, n_period=1, modes=None
):
    """Same quadrature as element_system without forming the local tangent."""
    return _element(
        values, deltas, x, size, params, profiles, n_plane, n_period, modes=modes, linearize=False
    )
