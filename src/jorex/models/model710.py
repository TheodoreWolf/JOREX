"""Compressible full MHD on a torus (JOREK Models 710 and 750).

The poloidal basis has 16 functions. Each carries A3, AR, AZ, uR, uZ, up,
rho and T or Ti and Te, in that order. The velocity's phi component is physical, while
A3 multiplies grad(phi). Derivatives are with respect to R, Z and phi.
"""

import math
from dataclasses import dataclass, field
from functools import partial
from operator import itemgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.compensated import determinant, rounded
from ..core.elements import gauss4
from ..core.flux import ProfileFlux
from ..core.fourier import Spectrum, cardinal_sum, combine
from ..core.layout import FieldLayout, flatten_active_fields, unflatten_fields
from ..core.layout import is_active as _is_active
from ..core.layout import is_jax_value as _is_jax_value
from ..physics.bootstrap import Bootstrap
from ..physics.cutoffs import TransportCutoffs
from ..physics.impurity750 import Impurity750, charge_state, radiation_loss
from ..physics.modular import FullTransport, coulomb_log, full_resistivity, viscosity_temperature
from ..physics.neutrals import FluidNeutrals, neutral_sources
from ..physics.ohmic import heating, second_phi
from ..physics.profiles import Diffusivity, EquilibriumProfiles, Neoclassical
from ..physics.sources import sources, validate_gaussians
from ..physics.stabilization import Stabilization, shock_diffusivity, vms_point, vms_timescale
from ..physics.two_temperature import TwoTemperature, electron_ion_exchange
from . import model710_tangents as tangents
from .reference.kink import CircularProfile

_FULL_DYNAMIC_FIELDS = (
    "eta",
    "eta_ohmic",
    "eta_araz_const",
    "viscosity",
    "d_perp",
    "d_parallel",
    "k_perp",
    "k_parallel",
    "eta_num",
    "visco_num",
    "d_perp_num",
    "k_perp_num",
    "t_max_eta",
    "k_parallel_max",
    "gamma",
    "theta",
    "zeta",
    "tau_ic",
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
    "neoclassical",
    "two_temperature",
    "modular",
    "neutrals",
    "impurity",
    "cutoffs",
    "stabilization",
)
_FULL_STATIC_FIELDS = (
    "eta_t_dependent",
    "viscosity_t_dependent",
    "k_t_dependent",
    "eta_araz_on",
    "eta_araz_simple",
    "tau_ic_araz_on",
    "jorek_linearization",
    "linear_run",
    "keep_current",
    "fix_axis_nodes",
    "profile",
    "ff_coef6",
    "particle_diffusivity",
    "heat_diffusivity",
    "bootstrap",
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FullMHD:
    """Coefficients in normalized units for the circular Model 710 examples.

    The default is the kink. Use FullMHD.tearing() for namelist/model710/tear.
    With jorek_linearization=False, use the residual derivatives
    at fixed equilibrium instead of the pinned implicit matrix conventions.
    Gaussian sources are tuples of (amplitude, flux center, width).
    As in JOREK, linear_run freezes n=0 but retains harmonic couplings.
    fix_axis_nodes requires a grid generated with the same option.
    """

    eta: float = 1e-5
    eta_ohmic: float = 0.0
    viscosity: float = 0.0
    d_perp: float = 0.0
    d_parallel: float = 0.0
    k_perp: float = 0.0
    k_parallel: float = 0.0
    eta_num: float = 0.0
    visco_num: float = 0.0
    d_perp_num: float = 0.0
    k_perp_num: float = 0.0
    eta_t_dependent: bool = False
    viscosity_t_dependent: bool = False
    k_t_dependent: bool = False
    t_max_eta: float = 1e99
    k_parallel_max: float = 1e20
    gamma: float = 5.0 / 3.0
    theta: float = 0.5
    zeta: float = 0.0
    tau_ic: float = 0.0
    particles: float = 0.0
    heat: float = 0.0
    edge_particles: float = 0.0
    particle_center: float = 1.0
    particle_width: float = 0.1
    edge_center: float = 0.98
    edge_width: float = 0.01
    heat_center: float = 1.0
    heat_width: float = 0.1
    particle_gaussians: tuple[tuple[float, float, float], ...] = ()
    heat_gaussians: tuple[tuple[float, float, float], ...] = ()
    jorek_linearization: bool = True
    linear_run: bool = False
    keep_current: bool = True
    fix_axis_nodes: bool = False
    profile: CircularProfile | EquilibriumProfiles = CircularProfile.KINK
    particle_diffusivity: Diffusivity | None = None
    heat_diffusivity: Diffusivity | None = None
    # A default physics repr is also the settings key of older checkpoints.
    # Record a non-default FF' perturbation explicitly in the session data.
    ff_coef6: float = field(default=1.0, repr=False)
    # Resistive and diamagnetic switches for the two poloidal components
    # of the vector potential. A3 retains the main transport parameters.
    eta_araz_on: bool = True
    eta_araz_simple: bool = False
    eta_araz_const: float = 0.0
    tau_ic_araz_on: bool = True
    neoclassical: Neoclassical | None = None
    bootstrap: Bootstrap | None = None
    two_temperature: TwoTemperature | None = None
    modular: FullTransport | None = None
    neutrals: FluidNeutrals | None = None
    cutoffs: TransportCutoffs | None = None
    impurity: Impurity750 | None = None
    stabilization: Stabilization | None = None

    @property
    def model(self):
        return 750 if self.modular is not None else 710

    @property
    def layout(self) -> FieldLayout:
        return FieldLayout.from_physics(self)

    @property
    def n_fields(self):
        return self.layout.n_fields

    @classmethod
    def tearing(cls, **overrides):
        """Nonlinear tearing with the public equilibrium and parallel heat conduction."""
        settings = {
            "eta": 1e-6,
            "viscosity": 1e-8,
            "d_perp": 1e-8,
            "k_perp": 1e-8,
            "k_parallel": 1.0,
            "k_t_dependent": True,
        }
        return cls(profile=CircularProfile.TEAR, **(settings | overrides))

    def tree_flatten(self):
        # Keep exact Python zero scalars in aux_data so optional terms
        # (Ohmic heating, hyperdiffusion, Gear history, drift, sources) stay
        # compiled out unless enabled. Pass jnp.float64(0.0) to differentiate
        # w.r.t. a zero-valued parameter.
        return flatten_active_fields(
            self,
            _FULL_DYNAMIC_FIELDS,
            _FULL_STATIC_FIELDS,
            sequence_fields=("heat_gaussians", "particle_gaussians"),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return unflatten_fields(cls, aux_data, children)

    def __post_init__(self):
        if isinstance(self.ff_coef6, bool) or not isinstance(self.ff_coef6, (int, float)):
            raise TypeError("ff_coef6 must be a real coefficient")
        if not isinstance(self.profile, (CircularProfile, EquilibriumProfiles)):
            raise TypeError("Expected a circular Model 710 equilibrium profile")
        if isinstance(self.profile, EquilibriumProfiles) and self.profile.potential is not None:
            raise ValueError("Phi profiles require a reduced model with a stream function")
        if self.two_temperature is not None:
            if not isinstance(self.two_temperature, TwoTemperature):
                raise TypeError("Expected TwoTemperature for separate species")
            self.two_temperature.validate()
            if self.modular is None:
                object.__setattr__(
                    self,
                    "modular",
                    FullTransport(central_density=self.two_temperature.central_density),
                )
        if self.neutrals is not None:
            if not isinstance(self.neutrals, FluidNeutrals):
                raise TypeError("Expected FluidNeutrals settings")
            self.neutrals.validate()
            if self.modular is None:
                object.__setattr__(self, "modular", FullTransport())
        if self.impurity is not None:
            if not isinstance(self.impurity, Impurity750):
                raise TypeError("Expected Impurity750 settings")
            self.impurity.validate()
            if self.neutrals is not None and _is_active(self.neutrals.nimp_bg):
                raise ValueError("Specify Model 750 backgrounds on the evolving impurity only")
            if self.modular is None:
                object.__setattr__(self, "modular", FullTransport())
        if self.modular is not None:
            if not isinstance(self.modular, FullTransport):
                raise TypeError("Expected FullTransport for Model 750")
            self.modular.validate()
        if isinstance(self.profile, EquilibriumProfiles) and (
            (self.two_temperature is None) != (self.profile.electron_temperature is None)
        ):
            raise ValueError("Full MHD temperature fields must match the equilibrium profiles")
        if self.cutoffs is not None:
            if not isinstance(self.cutoffs, TransportCutoffs):
                raise TypeError("Expected TransportCutoffs")
            self.cutoffs.validate()
        if self.stabilization is not None:
            if not isinstance(self.stabilization, Stabilization):
                raise TypeError("Expected Model 750 Stabilization")
            self.stabilization.validate(self.layout)
        for k, x in vars(self).items():
            if k in (
                "two_temperature",
                "modular",
                "neutrals",
                "impurity",
                "cutoffs",
                "stabilization",
            ):
                continue
            if k == "bootstrap":
                if x is not None:
                    if not isinstance(x, Bootstrap):
                        raise TypeError("Expected bootstrap parameters")
                    if not isinstance(self.profile, EquilibriumProfiles):
                        raise ValueError("Bootstrap requires equilibrium profiles")
                    if self.two_temperature is not None:
                        raise ValueError("Bootstrap is unsupported in two-temperature Model 750")
                continue
            if k == "neoclassical":
                if x is not None and not isinstance(x, Neoclassical):
                    raise TypeError("Expected Neoclassical friction coefficients")
                continue
            if k.endswith("_diffusivity"):
                if x is not None and not isinstance(x, Diffusivity):
                    raise TypeError("Expected a perpendicular diffusivity profile")
                continue
            if k == "profile" or k.endswith("_gaussians") or _is_jax_value(x):
                continue
            if not math.isfinite(x):
                raise ValueError("Expected finite model 710 parameters")
        for name in (
            "eta_t_dependent",
            "viscosity_t_dependent",
            "k_t_dependent",
            "eta_araz_on",
            "eta_araz_simple",
            "tau_ic_araz_on",
            "jorek_linearization",
            "linear_run",
            "keep_current",
            "fix_axis_nodes",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        if self.eta_araz_on and not _is_jax_value(self.eta_araz_const) and self.eta_araz_const:
            raise ValueError("Set eta_araz_on=False to use eta_araz_const")
        validate_gaussians(self.particle_gaussians, self.heat_gaussians)
        for width in (self.particle_width, self.heat_width, self.edge_width):
            if not _is_jax_value(width) and width <= 0:
                raise ValueError("Expected positive source widths")
        if (not _is_jax_value(self.gamma) and self.gamma <= 1) or (
            not _is_jax_value(self.theta) and not 0 <= self.theta <= 1
        ):
            raise ValueError("Invalid gamma or theta")
        if not _is_jax_value(self.zeta) and not 0 <= self.zeta <= 0.5:
            raise ValueError("Expected 0 <= zeta <= 0.5")
        if (not _is_jax_value(self.t_max_eta) and self.t_max_eta <= 0) or (
            not _is_jax_value(self.k_parallel_max) and self.k_parallel_max < 0
        ):
            raise ValueError("Invalid transport limits")
        for value in (
            self.eta,
            self.eta_ohmic,
            self.eta_araz_const,
            self.viscosity,
            self.d_perp,
            self.d_parallel,
            self.k_perp,
            self.k_parallel,
            self.eta_num,
            self.visco_num,
            self.d_perp_num,
            self.k_perp_num,
        ):
            if not _is_jax_value(value) and value < 0:
                raise ValueError("Negative transport coefficient")

    @property
    def use_vms(self):
        return self.stabilization is not None and bool(self.stabilization.vms)

    @property
    def hyperdiffusion(self):
        if self.impurity is not None and _is_active(self.impurity.dn_perp_num):
            return True
        if self.neutrals is not None and _is_active(self.neutrals.dn_perp_num):
            return True
        if self.two_temperature is not None and (
            _is_active(self.modular.zk_i_perp_num) or _is_active(self.modular.zk_e_perp_num)
        ):
            return True
        return any(
            _is_active(v) for v in (self.eta_num, self.visco_num, self.d_perp_num, self.k_perp_num)
        )

    @property
    def has_sources(self):
        return bool(
            _is_active(self.particles)
            or _is_active(self.heat)
            or _is_active(self.edge_particles)
            or self.particle_gaussians
            or self.heat_gaussians
        )


def _transport_temperature(temp, p):
    """Model 710 evaluates the coefficient and its slope at the floored T."""
    corrected = jnp.maximum(temp, 1e-12)
    if p.jorek_linearization:
        # The implicit Fortran matrix uses the local slope even below the floor.
        return jax.lax.stop_gradient(corrected) + (temp - jax.lax.stop_gradient(temp))
    return corrected


def _resistivity(temp, p, coefficient):
    """Return eta and d(eta)/dT for induction or Ohmic heating."""
    if not p.eta_t_dependent:
        return coefficient, 0.0
    t = _transport_temperature(temp, p)
    capped = t > p.t_max_eta
    t_eff = jnp.where(capped, p.t_max_eta, t) / p.profile.t0
    eta = coefficient / (t_eff * jnp.sqrt(t_eff))
    slope = -coefficient * 1.5 / (t * t * jnp.sqrt(t)) * (p.profile.t0 * math.sqrt(p.profile.t0))
    if p.cutoffs is not None:
        low = temp < p.cutoffs.t_min
        eta = jnp.where(low, coefficient * (p.cutoffs.t_min / p.profile.t0) ** -1.5, eta)
        capped = capped | low
    return eta, jnp.where(capped, 0.0, slope)


def magnetic_field(q, r, f):
    """Curl of A plus the equilibrium toroidal field. q has shape (4, 8)."""
    _, dr, dz, dp = q[:4]
    return jnp.array([(dz[0] - dp[2]) / r, (dp[1] - dr[0]) / r, (dr[2] - dz[1]) + f / r])


def weak_form(
    q, r, f, source, basis, physics=FullMHD(), psi_norm=None, *, rotation=None, length=None
):
    """Return coefficients multiplying a test harmonic and its phi derivative.

    q contains values and (R,Z,phi) derivatives for one quadrature point
    and plane. basis has columns (v,v_R,v_Z), source has (JR,JZ,R*Jphi)
    for each test function. Optional rotation holds the target toroidal
    speed and its (R,Z) derivatives. Profiles are frozen in the implicit solve.
    For hyperdiffusion append a poloidal Laplacian to q and to each basis
    row. For shock capturing pass the element length. VMS and Ohmic
    heating need the full Hessian and are added in plane_integrals.
    """
    return _weak_form(
        q, r, f, source, basis, physics, psi_norm, implicit=False, rotation=rotation, length=length
    )


def _neo_force(q, r, f, p, flux):
    """Poloidal force density, including the ion diamagnetic velocity."""
    if flux is None:
        raise ValueError("Neoclassical friction requires normalized flux")
    mu, ki = p.neoclassical.evaluate(flux, full=True)
    ur, uz, _, rho, temp = q[0, 3:8]
    br, bz, bp = magnetic_field(q, r, f)
    btheta2 = jnp.maximum(br**2 + bz**2, 1.0e-20)
    b2 = br**2 + bz**2 + bp**2
    mismatch = br * ur + bz * uz
    if _is_active(p.tau_ic):
        # Project B x grad(p) onto the poloidal field. The two toroidal
        # gradient terms cancel in this projection.
        pr, pz = temp * q[1:3, 6] + rho * q[1:3, 7]
        factor = p.tau_ic * p.profile.f0 * bp / b2
        if p.modular is not None and p.two_temperature is None:
            factor *= 0.5
        mismatch += factor * (bz * pr - br * pz) / jnp.maximum(rho, 1.0e-12)
        mismatch -= factor * ki * (br * q[2, 7] - bz * q[1, 7])
    scale = mu * rho * b2 * mismatch / btheta2**2
    return scale * br, scale * bz


def _weak_form(
    q, r, f, source, basis, p, psi_norm, *, implicit, background=None, rotation=None, length=None
):
    q = jnp.asarray(q)
    diffusion = source_flux = psi_norm
    if isinstance(psi_norm, ProfileFlux):
        diffusion, source_flux = psi_norm
    u, dr, dz, dp = q[:4]
    ur, uz, up, rho, temp = u[3:8]
    split = p.two_temperature
    te = 7 if split is None else 8
    electron = u[te]
    br, bz, bp = magnetic_field(q, r, f)
    v, vr, vz = basis.T[:3]
    jr, jz, jp = (source if p.keep_current or p.bootstrap is not None else jnp.zeros_like(source)).T
    # Round the equilibrium stress products consistently before subtracting
    # the magnetic tension. The perturbation can be many orders smaller.
    b2 = rounded(bp * bp) + rounded(br * br) + rounded(bz * bz)
    bg = rounded(br * vr) + rounded(bz * vz)
    bk = bp * v / r
    pressure = rho * temp if split is None else rho * (temp + electron)
    adv = tangents.advect(u[3:6], dr, dz, dp, r)
    div = dr[3] + ur / r + dz[4] + dp[5] / r
    div_r = vr + v / r
    zero = jnp.zeros_like(v)

    # Resistive induction, with the current integrated by parts. In the
    # toroidal equation the extra R in A3 gives the 2v + R v_R term.
    fixed = implicit and p.jorek_linearization
    base_fields = background if fixed else q
    sc = p.stabilization if not p.use_vms else None
    if sc is not None:
        if length is None:
            raise ValueError("Shock capturing requires the element length")
        # JOREK computes tau_sc before the trial loop, freezing the sensor in
        # the linearized step for both single- and two-temperature Model 750.
        tau_sc = shock_diffusivity(background if implicit else q, r, length, p, source_flux)
    charge = charge_state(base_fields[0], p) if p.impurity is not None else None
    variable_eta = p.eta_t_dependent or (p.modular is not None and p.modular.eta_coul_log_dep)
    if p.modular is None:
        eta, deta = _resistivity(temp, p, p.eta)
    else:
        # The 750 matrix holds the density in the logarithm fixed.
        n = base_fields[0, 6]
        eta, deta = full_resistivity(
            electron,
            jnp.maximum(n, 1.0e-12),
            p,
            p.eta,
            background=background[0, te] if fixed else None,
            charge=charge,
        )
    ar = rounded(v * determinant(uz, up, bz, bp))
    az = rounded(v * determinant(up, ur, bp, br))
    a3 = rounded(r * v * determinant(ur, uz, br, bz))
    up2 = tangents.implicit_square(up) if implicit and p.jorek_linearization else up**2
    cr = -v * rho * (adv[3] - up2 / r)
    cz = -v * rho * adv[4]
    cp = -v * rho * (adv[5] + ur * up / r)
    density = -v * ((rho * div) + adv[6])
    ion_pressure = pressure if split is None else rho * temp
    energy = v * (-(rho * adv[7]) - (temp * adv[6]) - (p.gamma * ion_pressure * div))
    if split is not None:
        electrons = v * (-(rho * adv[8]) - (electron * adv[6]) - (p.gamma * rho * electron * div))
        # The pinned 750 build evaluates this transfer explicitly in the
        # implicit matrix. The outer trajectory derivative still sees it.
        base = background if implicit and p.jorek_linearization else q
        rate = electron_ion_exchange(*jnp.maximum(base[0, 6:9], 1.0e-12), split).heating
        energy -= v * rate
        electrons += v * rate
    elif p.modular is not None and implicit and p.jorek_linearization:
        # Optional compatibility with the single-T radial column in
        # model750/mod_elt_matrix_fft.f90:4159. The physical force uses T.
        energy += 0.5 * v * temp * dr[6] * (ur - background[0, 3])
    if _is_active(p.tau_ic):
        pr, pz, pp = tangents.product(q[1:4, 6], temp) + tangents.product(rho, q[1:4, 7])
        density_floor = jnp.maximum(rho, 1e-12)
        field = jnp.array([br, bz, bp])
        along = tangents.advect(field, dr, dz, dp, r)
        parallel = tangents.product(rho, along[te]) + tangents.product(electron, along[6])
        tau = p.tau_ic
        if p.modular is not None and split is None:
            tau = 0.5 * tau
        weight = (v * tau) * p.profile.f0
        if p.tau_ic_araz_on:
            ar = tangents.drift_induction(ar, weight, density_floor, b2, 1.0, br, parallel)
            az = tangents.drift_induction(az, weight, density_floor, b2, 1.0, bz, parallel)
        a3 = tangents.drift_induction(a3, weight, density_floor, b2, r, bp, parallel)
        cross = jnp.array(
            [
                tangents.product(bz, pp) - tangents.product(r * bp, pz),
                tangents.product(r * bp, pr) - tangents.product(br, pp),
                tangents.product(br, pz) - tangents.product(bz, pr),
            ]
        )
        velocity = tangents.drift_velocity(
            tau * p.profile.f0, jnp.array([r, r, 1.0]), density_floor, b2, cross
        )
        wr, wz, wp = velocity
        drift = tangents.advect(velocity, dr, dz, dp, r)
        cr = tangents.add_product(cr, -(drift[3] - wp * up / r), v * rho)
        cz = tangents.add_product(cz, -drift[4], v * rho)
        cp = tangents.add_product(cp, -(drift[5] + wp * ur / r), v * rho)
        density = tangents.add_product(density, rho, (wr * vr) + (wz * vz))
        # Qjac_k(rho,rho) differentiates the drift velocity alone (line 2865).
        prefactor = jax.lax.stop_gradient(rho) if p.jorek_linearization else rho
        density_k = prefactor * (wp * v / r)
    else:
        density_k = zero

    if variable_eta:
        # Integrating eta curl(B) by parts also differentiates eta. The JVP
        # then includes d²eta/dT² as well as the trial temperature gradients.
        er, ez, ep = tangents.product(deta, q[1:4, te])
    # In the simplified resistive term the equilibrium toroidal field and
    # its compensating poloidal current are both omitted. The full field
    # is still used by ideal induction, force balance and transport.
    bp_res = dr[2] - dz[1] if p.eta_araz_simple else bp
    if p.eta_araz_on:
        if variable_eta:
            ar += tangents.product(v, tangents.product(ez, bp_res) - ep * bz / r)
            az += tangents.product(v, tangents.product(ep / r, br) - tangents.product(er, bp_res))
        ar = ar + rounded(eta * (vz * bp_res))
        az = az - rounded(eta * (vr * bp_res))
        if not p.eta_araz_simple:
            ar += rounded(eta * v * jr)
            az += rounded(eta * v * jz)
        ar_k, az_k = -eta * (v * bz / r), eta * (v * br / r)
    else:
        # The alternate constant acts only on the poloidal derivatives.
        ar += p.eta_araz_const * (vz * bp_res)
        az -= p.eta_araz_const * (vr * bp_res)
        ar_k, az_k = zero, zero
    # The equilibrium current almost cancels the two resistive terms.
    # Keep the same product rounding on both sides of the balance.
    a3 = a3 - rounded(eta * vz * r * br) + rounded(eta * (2 * v + r * vr) * bz)
    drive = rounded(eta * v * jp)
    if variable_eta:
        # The temperature trial adds the equilibrium current before grad(eta).
        varying = rounded(r * v * (tangents.product(er, bz) - tangents.product(ez, br)))
        a3 = (a3 + drive + varying) if implicit else (a3 + varying + drive)
    else:
        a3 += drive

    # Maxwell stress in cylindrical coordinates. JOREK uses the projection
    # along B for the third momentum equation, so (J x B) drops out of it.
    lorentz_r = -tangents.product(br, bg) - rounded(bp**2 * v / r) + rounded(div_r * (0.5 * b2))
    lorentz_z = -tangents.product(bz, bg) + rounded(vz * (0.5 * b2))
    mr = rounded(cr) + rounded(div_r * pressure) + lorentz_r
    mz = rounded(cz) + rounded(vz * pressure) + lorentz_z
    if _is_active(p.tau_ic):
        mp = tangents.parallel_force(jnp.array([br, bz, bp]), jnp.stack((cr, cz, cp)))
    else:
        mp = tangents.product(br, cr) + tangents.product(bz, cz) + tangents.product(bp, cp)
    mr_k, mz_k, mp_k = -(br * bk), -(bz * bk), (pressure * bk)
    if _is_active(p.viscosity) or (sc is not None and _is_active(sc.visco_sc_num)):
        # ViscType 22, div and curl form of the vector Laplacian.
        a = dr[4] - dz[3]
        b = dp[3] - up - (r * dr[5])
        c = (r * dz[5]) - dp[4]
        if rotation is not None:
            # In ViscType 22 the torque relaxes the toroidal speed
            # toward V(psi). Use the curl of U - V e_phi.
            speed, speed_r, speed_z = rotation
            b += speed + r * speed_r
            c -= r * speed_z
        sr = -(div_r * div) + (vz * a)
        sz = -(vz * div) - (vr * a)
        sp = -(vz / r * c) + (div_r / r * b)
        sr_k, sz_k, sp_k = -v / r**2 * b, v / r**2 * c, -v / r * div
        mu = p.viscosity
        if p.viscosity_t_dependent:
            mu_axis = p.profile.t0 if split is None else split.electron.t_0
            if implicit and p.jorek_linearization:
                # Only the trial derivative ignores the 1e-12 continuation.
                base = background[0, te]
                t_mu = jnp.maximum(base, 1.0e-12) + (electron - base)
            else:
                t_mu = jnp.maximum(electron, 1.0e-12)
            if p.modular is not None:
                t_mu = viscosity_temperature(electron, t_mu, p.modular)
            elif p.cutoffs is not None:
                t_mu = jnp.where(electron < p.cutoffs.t_min, p.cutoffs.t_min, t_mu)
            t_mu = t_mu / mu_axis
            mu = mu / (t_mu * jnp.sqrt(t_mu))
        if sc is not None:
            mu += sc.visco_sc_num * tau_sc
        mr, mz = mr + (mu * sr), mz + (mu * sz)
        mr_k, mz_k = mr_k + (mu * sr_k), mz_k + (mu * sz_k)
        fields = jnp.array([br, bz, bp])
        stresses = jnp.stack((sr, sz, sp))
        stresses_k = jnp.stack((sr_k, sz_k, sp_k))

        def add_visc(i, acc):
            mp_acc, mp_k_acc = acc
            return (
                mp_acc + (fields[i] * mu * stresses[i]),
                mp_k_acc + (fields[i] * mu * stresses_k[i]),
            )

        mp, mp_k = jax.lax.fori_loop(0, 3, add_visc, (mp, zero))
        mp_k += rounded(pressure * bk)
    mp += rounded(pressure * bg)
    if p.neoclassical is not None:
        # JOREK 710 treats the friction explicitly but differentiates its
        # projection onto B. Freeze only the inner trial variation. A
        # derivative of the full timestep must still see the background.
        base = background if background is not None and p.jorek_linearization else q
        fr, fz = _neo_force(base, r, f, p, diffusion)
        mr -= v * fr
        mz -= v * fz
        mp -= v * (br * fr + bz * fz)
    if p.has_sources:
        if psi_norm is None:
            raise ValueError("Source profiles require normalized flux")
        particles, heat = sources(source_flux, p)
        mr -= v * particles * ur
        mz -= v * particles * uz
        mp -= (
            v
            * particles
            * (tangents.product(br, ur) + tangents.product(bz, uz) + tangents.product(bp, up))
        )
        density = (density) + (v * particles)
        if split is None:
            energy = (energy) + (v * heat)
            if p.modular is not None:
                energy += v * (p.gamma - 1.0) * 0.5 * particles * (ur**2 + uz**2 + up**2)

    def diffuse(i, perp, parallel, term, term_k, *, fields=q):
        di_r, di_z, di_p = fields[1:4, i]
        bg_i = rounded(br * di_r) + rounded(bz * di_z) + rounded(bp * di_p / r)
        grad = (di_r * vr) + (di_z * vz)
        grad_k = (di_p / r) * (v / r)
        return (
            tangents.field_diffusion((term) - (perp * grad), parallel - perp, bg, bg_i, b2),
            tangents.field_diffusion((term_k) - (perp * grad_k), parallel - perp, bk, bg_i, b2),
        )

    energy_k = zero
    d, k = p.d_perp, p.k_perp
    if p.particle_diffusivity is not None or p.heat_diffusivity is not None:
        if psi_norm is None:
            raise ValueError("Diffusivity profiles require normalized flux")
        if p.particle_diffusivity is not None:
            d = p.particle_diffusivity.evaluate(diffusion, d)
        if p.heat_diffusivity is not None:
            k = p.heat_diffusivity.evaluate(diffusion, k)
    d_par = p.d_parallel
    if sc is not None:
        d += sc.d_perp_sc_num * tau_sc
        d_par += sc.d_par_sc_num * tau_sc
    if _is_active(d) or _is_active(d_par):
        density, density_k = diffuse(6, d, d_par, density, density_k)
    if split is not None:

        def heat_flux(index, settings, term):
            perp = settings.zk_perp
            parallel = settings.zk_par
            if settings.diffusivity is not None:
                if psi_norm is None:
                    raise ValueError("Species conductivity requires normalized flux")
                perp = settings.diffusivity.evaluate(diffusion, perp)
            t = background[0, index] if implicit and p.jorek_linearization else u[index]
            if p.k_t_dependent:
                # Model 750 sets dTi0_corr_dT and dTe0_corr_dT to zero.
                # Freeze kappa in the inner solve, retaining its response
                # to the evolved background in the outer derivative.
                temperature = jnp.maximum(t, 1.0e-12) / settings.t_0
                parallel = jnp.minimum(parallel * temperature**2.5, p.k_parallel_max)
            if p.cutoffs is not None:
                limits = p.cutoffs.heat if index == 7 else p.cutoffs.electron
                parallel, _ = limits.parallel_value(
                    t,
                    parallel,
                    0.0,
                    settings.zk_par,
                    settings.t_0,
                    p.k_t_dependent,
                    p.cutoffs,
                    p.modular,
                )
            if _is_active(settings.heat) or settings.gaussians:
                if psi_norm is None:
                    raise ValueError("Species heating requires normalized flux")
                term += v * settings.source(source_flux, p)
            if sc is not None:
                perp += (sc.zk_i_perp_sc_num if index == 7 else sc.zk_e_perp_sc_num) * tau_sc
                parallel += (sc.zk_i_par_sc_num if index == 7 else sc.zk_e_par_sc_num) * tau_sc
            return diffuse(index, perp, parallel, term, zero)

        energy, energy_k = heat_flux(7, split.ion, energy)
        electrons, electron_k = heat_flux(8, split.electron, electrons)
    elif _is_active(k) or _is_active(p.k_parallel) or p.cutoffs is not None or sc is not None:
        parallel = p.k_parallel
        if p.k_t_dependent:
            t_k = _transport_temperature(temp, p) / p.profile.t0
            parallel = parallel * (t_k * t_k * jnp.sqrt(t_k))
            parallel = jnp.where(parallel > p.k_parallel_max, p.k_parallel_max, parallel)
        if p.cutoffs is not None:
            parallel, _ = p.cutoffs.heat.parallel_value(
                temp,
                parallel,
                0.0,
                p.k_parallel,
                p.profile.t0,
                p.k_t_dependent,
                p.cutoffs,
                p.modular,
            )
        if sc is not None:
            k += sc.zk_perp_sc_num * tau_sc
            parallel += sc.zk_par_sc_num * tau_sc
        energy, energy_k = diffuse(7, k, parallel, energy, zero)
    if p.neutrals is not None:
        # At rest, ionized particles dilute velocity. The parallel
        # momentum test uses B dot u, just as in the inertial term.
        base = background[0] if implicit and p.jorek_linearization else None
        production, loss = neutral_sources(u, p, base)
        change = v * production
        density += change
        mr -= change * ur
        mz -= change * uz
        mp -= change * (br * ur + bz * uz + bp * up)
        if split is None:
            energy -= v * loss
        else:
            electrons -= v * loss
        n = p.neutrals
        rn = p.layout.rhon
        neutral = -change - n.d_neutral_x * dr[rn] * vr - n.d_neutral_y * dz[rn] * vz
        neutral_k = -n.d_neutral_p * dp[rn] * v / r**2
    if p.impurity is not None:
        cfg = p.impurity
        ri = u[-1]
        di = cfg.d_perp_imp
        if cfg.diffusivity is not None:
            if diffusion is None:
                raise ValueError("Impurity diffusivity requires normalized flux")
            di = cfg.diffusivity.evaluate(diffusion, di)
        imp_flux, imp_flux_k = diffuse(-1, di, cfg.d_par_imp, zero, zero)
        displaced, displaced_k = diffuse(-1, d, p.d_parallel, zero, zero)
        # Total mass contains both the main plasma and the impurity.
        # Transport the former with D and the latter with D_imp.
        added = v * cfg.constant_imp_source
        density += added + imp_flux - displaced
        density_k += imp_flux_k - displaced_k
        if fixed:
            # 750:3672 repeats the main diffusion in the rho trial column.
            extra, extra_k = diffuse(6, d, p.d_parallel, zero, zero, fields=q - background)
            density += extra
            density_k += extra_k
        ri_corr = charge.rhoimp + (ri - base_fields[0, -1])
        impurity = added + imp_flux - v * (ri_corr * div + adv[-1])

        alpha, slope, second = charge.thermal(split is not None)
        delta = electron - base_fields[0, te]
        alpha += slope * delta
        slope += second * delta
        pf = ri * alpha * electron
        thermal = -v * (
            ri * (alpha + electron * slope) * adv[te]
            + electron * alpha * adv[-1]
            + p.gamma * pf * div
        )
        if fixed and split is None:
            # Qjac_n(T,T) uses the inactive Te trial for this one term.
            thermal += v * ri * electron * slope * up * (dp[te] - background[3, te]) / r
        thermal -= v * radiation_loss(u, base_fields[0], charge, p, implicit=fixed)
        if split is not None:
            pif = ri * charge.alpha_i * temp
            energy -= v * (charge.alpha_i * (ri * adv[7] + temp * adv[-1]) + p.gamma * pif * div)
            pf += pif
        # In the parallel momentum row the impurity pressure multiplies
        # the background field, without an additional magnetic trial.
        bi_r, bi_z, bi_p = magnetic_field(base_fields, r, f)
        mr += div_r * pf - added * ur
        mz += vz * pf - added * uz
        mp += pf * (bi_r * vr + bi_z * vz) - added * (br * ur + bz * uz + bp * up)
        mp_k += pf * bi_p * v / r
        speed2 = ur**2 + uz**2 + up**2
        if fixed and split is None:
            speed2 = jnp.sum(base_fields[0, 3:6] ** 2)
        energy += added * (p.gamma - 1.0) * 0.5 * speed2

        if cfg.charge_data.ionization:
            # Ionization potential is carried with each density flux.
            e = charge.energy + delta * charge.denergy
            h = charge.hydrogen
            main, main_k = diffuse(6, d, p.d_parallel, zero, zero, fields=base_fields)
            main, main_k = main - displaced, main_k - displaced_k
            bulk = tangents.advect(u[3:6], *base_fields[1:4], r)[6]
            thermal += (p.gamma - 1.0) * (
                e * imp_flux
                + h * main
                - v
                * (
                    ri * charge.denergy * adv[te]
                    + e * adv[-1]
                    + h * (bulk - adv[-1])
                    + (ri * e + (rho - ri) * h) * div
                )
            )
            thermal_k = (p.gamma - 1.0) * (e * imp_flux_k + h * main_k)
            if fixed:
                # The H background uses D_par-D_imp only in the poloidal
                # trial. The shared-T kn block repeats the toroidal term.
                poloidal = (
                    (d - di)
                    * (br * (dr[-1] - background[1, -1]) + bz * (dz[-1] - background[2, -1]))
                    / b2
                )
                thermal += (p.gamma - 1.0) * h * bg * poloidal
                thermal_k += (p.gamma - 1.0) * h * bk * poloidal
                if split is None:
                    thermal_k += (
                        (p.gamma - 1.0)
                        * h
                        * (d + (p.d_parallel - d) * bp**2 / b2)
                        * v
                        * (dp[-1] - background[3, -1])
                        / r**2
                    )
                    thermal += (
                        0.5
                        * v
                        * (p.gamma - 1.0)
                        * charge.denergy
                        * adv[te]
                        * (ri - background[0, -1])
                    )
                else:
                    # Qjac(Ti,u) alone also includes the E_ion term.
                    du = u[3:6] - background[0, 3:6]
                    ddiv = (
                        dr[3]
                        + dz[4]
                        + dp[5] / r
                        + du[0] / r
                        - background[1, 3]
                        - background[2, 4]
                        - background[3, 5] / r
                    )
                    energy -= (
                        v
                        * (p.gamma - 1.0)
                        * e
                        * (tangents.advect(du, dr, dz, dp, r)[-1] + ri * ddiv)
                    )
            if split is None:
                energy_k += thermal_k
            else:
                electron_k += thermal_k
        if split is None:
            energy += thermal
        else:
            electrons += thermal
    terms = (a3, ar, az, mr, mz, mp, density, energy)
    phi = (zero, ar_k, az_k, mr_k, mz_k, mp_k, density_k, energy_k)
    if split is not None:
        terms = (*terms, electrons)
        phi = (*phi, electron_k)
    if p.neutrals is not None:
        terms = (*terms, neutral)
        phi = (*phi, neutral_k)
    if p.impurity is not None:
        terms = (*terms, impurity)
        phi = (*phi, imp_flux_k)
    plain = jnp.stack(terms, axis=-1)
    if p.hyperdiffusion:
        if q.shape[0] != 5 or basis.shape[1] != 4:
            raise ValueError("Fourth-order diffusion requires poloidal Laplacians")
        lap = q[4]
        parallel = tangents.parallel_laplacian(
            p.visco_num * basis[:, 3], jnp.array([br, bz, bp]), lap[3:6]
        )
        magnetic = (
            -p.eta_num if p.modular is not None and p.modular.jorek_hyper_resistivity else p.eta_num
        )
        poloidal = magnetic if p.eta_araz_on else 0.0
        thermal = (
            [p.k_perp_num] if split is None else [p.modular.zk_i_perp_num, p.modular.zk_e_perp_num]
        )
        if p.neutrals is not None:
            thermal.append(p.neutrals.dn_perp_num)
        if p.impurity is not None:
            thermal.append(p.impurity.dn_perp_num)
        nu = jnp.asarray(
            [magnetic, poloidal, poloidal] + [p.visco_num] * 3 + [p.d_perp_num] + thermal,
            dtype=jnp.float64,
        )
        plain -= basis[:, 3, None] * nu * lap
        plain = plain.at[:, 5].set(mp - (parallel))
    return jnp.stack((plain, jnp.stack(phi, axis=-1)))


def mass_matrix(q, r, f, *, neutrals=False, physics=None, history=False):
    """Time derivative of A, velocity, density and pressure at fixed background."""
    if physics is not None:
        neutrals = physics.neutrals is not None
    impurity = physics is not None and physics.impurity is not None
    extra = int(neutrals) + int(impurity)
    end = q.shape[-1] - extra
    rho, *temperatures = jnp.maximum(q[0, 6:end], 1e-12)
    m = jnp.diag(
        jnp.array([1.0, 1.0, 1.0, rho, rho, 0.0, 1.0] + [rho] * len(temperatures) + [1.0] * extra)
    )
    m = m.at[5, 3:6].set(magnetic_field(q, r, f) * rho)
    m = m.at[7:end, 6].set(jnp.stack(temperatures))
    if not impurity:
        return m
    charge = charge_state(q[0], physics)
    separate = physics.two_temperature is not None
    te = end - 1
    alpha, slope, _ = charge.thermal(separate)
    ri = charge.rhoimp
    temp = temperatures[-1]
    energy = (physics.gamma - 1.0) * charge.energy
    hydrogen = (physics.gamma - 1.0) * charge.hydrogen
    if history and separate:
        # Pvec_prev(Ti,Te) uses raw densities and temperatures.
        ri, temp = q[0, -1], q[0, te]
    if separate:
        ti = q[0, 7] if history else temperatures[0]
        m = m.at[7, 7].add(ri * charge.alpha_i)
        m = m.at[7, -1].set(ti * charge.alpha_i + (0.0 if history else energy))
    denergy = (physics.gamma - 1.0) * charge.denergy
    m = m.at[te, te].add(ri * (alpha + slope * temp) + (ri if history else q[0, -1]) * denergy)
    m = m.at[te, 6].add(hydrogen)
    return m.at[te, -1].set(temp * alpha + energy - hydrogen)


def _point(q, r, f, source, basis, physics, psi_norm=None, rotation=None, length=None):
    def residual(fields):
        out = _weak_form(
            fields,
            r,
            f,
            source,
            basis,
            physics,
            psi_norm,
            implicit=True,
            background=q,
            rotation=rotation,
            length=length,
        )
        return out, out

    derivative, rhs = jax.jacfwd(residual, has_aux=True)(q)
    if physics.eta_t_dependent:
        rhs = weak_form(q, r, f, source, basis, physics, psi_norm, rotation=rotation, length=length)
    if physics.jorek_linearization and _is_active(physics.tau_ic):
        # Qjac_n(AR,rho) uses a negative sign for d_phi rho (line 2426).
        derivative = derivative.at[0, :, 1, 3, 6].multiply(-1.0)
    return derivative, rhs, mass_matrix(q, r, f, physics=physics)


def _trial_mass(q, r, f, basis, *, neutrals=False, physics=None):
    """Include the test and trial factors in the order used by model 710."""
    v = basis[:, 0, None]
    h = v.T
    if physics is not None and physics.impurity is not None:
        m = mass_matrix(q, r, f, physics=physics)
        return (v * h)[:, None, :, None] * m[None, :, None, :]
    end = q.shape[-1] - int(neutrals)
    rho, *temperatures = jnp.maximum(q[0, 6:end], 1e-12)
    br, bz, bp = magnetic_field(q, r, f)
    unit = v * h
    weighted = v * rho * h
    diagonal = jnp.stack(
        (unit, unit, unit, weighted, weighted, v * bp * rho * h, unit)
        + (weighted,) * len(temperatures)
        + ((unit,) if neutrals else ()),
        axis=-1,
    )
    m = diagonal[..., None] * jnp.eye(q.shape[-1])
    m = m.at[:, :, 5, 3].set(v * br * rho * h)
    m = m.at[:, :, 5, 4].set(v * bz * rho * h)
    m = m.at[:, :, 7:end, 6].set(unit[..., None] * jnp.stack(temperatures))
    return m.transpose(0, 2, 1, 3)


def _trial_point(
    q, r, f, source, basis, physics, psi_norm, trial_basis, rotation=None, length=None
):
    """Differentiate along each trial function before summing force terms.

    Contracting a field Jacobian with the basis afterwards changes where
    FP64 rounds, especially when the two Maxwell stresses nearly cancel.
    The linear map is shared by all trial functions at this point.
    """

    def residual(fields):
        return _weak_form(
            fields,
            r,
            f,
            source,
            basis,
            physics,
            psi_norm,
            implicit=True,
            background=q,
            rotation=rotation,
            length=length,
        )

    _, linear = jax.linearize(residual, q)

    def trial(h):
        def apply(field):
            ordinary = jnp.zeros_like(q).at[:3].set(h[:3, None] * field)
            if physics.hyperdiffusion:
                ordinary = ordinary.at[4].set(h[3] * field)
            toroidal = jnp.zeros_like(q).at[3].set(h[0] * field)
            return linear(ordinary), linear(toroidal)

        return jax.vmap(apply, out_axes=-1)(jnp.eye(q.shape[-1]))

    a, b = jax.vmap(trial, out_axes=-2)(trial_basis)
    if physics.jorek_linearization and _is_active(physics.tau_ic):
        b = b.at[0, :, 1, :, 6].multiply(-1.0)
    return jnp.stack((a[0], b[0], a[1], b[1])), _trial_mass(
        q, r, f, basis, neutrals=physics.neutrals is not None, physics=physics
    )


def _history(q, r, f, basis, previous, *, neutrals=False, physics=None):
    """Multiply the stored increment in test, density, field, increment order."""
    v = basis[:, 0]
    if physics is not None and physics.impurity is not None:
        return v[:, None] * (mass_matrix(q, r, f, physics=physics, history=True) @ previous)
    end = q.shape[-1] - int(neutrals)
    rho, *temperatures = jnp.maximum(q[0, 6:end], 1e-12)
    br, bz, bp = magnetic_field(q, r, f)
    vrho = v * rho
    parallel = (vrho * br * previous[3]) + (vrho * bz * previous[4]) + (vrho * bp * previous[5])
    pressure = tuple(
        (vrho * previous[i]) + (v * temp * previous[6]) for i, temp in enumerate(temperatures, 7)
    )
    return jnp.stack(
        (
            v * previous[0],
            v * previous[1],
            v * previous[2],
            vrho * previous[3],
            vrho * previous[4],
            parallel,
            v * previous[6],
            *pressure,
            *((v * previous[-1],) if neutrals else ()),
        ),
        axis=-1,
    )


class GearStep(NamedTuple):
    """JOREK's variable-step Gear coefficients for a change of timestep."""

    zeta: float
    previous: float

    @classmethod
    def from_steps(cls, zeta, dt, previous):
        # Preserve mod_elt_matrix_fft's parenthesization. Multiplying by
        # the ratio first can change the effective coefficient by one ulp.
        value = zeta * 2.0 * dt / (dt + previous)
        if not (0 < value <= 1 and math.isfinite(previous) and previous > 0):
            raise ValueError("Invalid Gear timestep ratio")
        return cls(value, previous)

    def history(self, mass, dt):
        return mass * self.zeta * dt / self.previous


def _project_jacobian(data, q, tests, trials, weights, dt, zeta, physics):
    """Integrate the Model 750 Jacobian using four batched matrix products.

    The weak form is linear in the test function, and its linearization is
    also linear in the trial function. Differentiate in value and derivative
    coordinates once per point, before expanding to 16 by 16 basis pairs.
    The residual still uses the original test functions and summation order.
    """
    unit_tests = jnp.eye(tests.shape[-1], dtype=q.dtype)

    def coefficients(fields, r, f, source, flux, rotation):
        jac, _, mass = _point(
            fields, r, f, source, unit_tests, physics, flux, rotation, data.get("length")
        )
        # Only the product of undifferentiated test and trial carries mass.
        return (-dt * physics.theta * jac).at[0, 0, :, 0, :].add((1 + zeta) * mass)

    planes = jax.vmap(coefficients, in_axes=(0, None, None, None, None, None))
    coeff = jax.vmap(planes)(
        q, data["r"], data["f"], data["source"], data["psi_norm"], data.get("rotation")
    )
    # Field rows are value, R, Z, phi and optionally the poloidal Laplacian.
    ordinary = coeff[..., :3, :]
    if physics.hyperdiffusion:
        ordinary = jnp.concatenate((ordinary, coeff[..., 4:, :]), axis=-2)
    phi = coeff[..., 3:4, :]
    width = tests.shape[1] * q.shape[-1]

    def project(test, trial, matrix):
        # Contract quadrature q and derivative coordinates a,b. The free
        # indices are plane p, test i and field f, trial j and field g.
        products = weights[:, None, None, None, None] * test[:, :, :, None, None]
        products = products * trial[:, None, None, :, :]
        blocks = jnp.einsum("qiajb,qpafbg->pifjg", products, matrix)
        return blocks.reshape(q.shape[1], width, width)

    # Toroidal derivatives multiply only the poloidal basis value.
    return (
        project(tests, trials, ordinary[:, :, 0]),
        project(tests, trials[:, :, :1], phi[:, :, 0]),
        project(tests[:, :, :1], trials, ordinary[:, :, 1, :1]),
        project(tests[:, :, :1], trials[:, :, :1], phi[:, :, 1, :1]),
    )


def plane_integrals(data, dt, physics=FullMHD(), *, gear=None):
    """Integrate all test and trial products on the 4x4 poloidal quadrature."""
    r, jac, basis = data["r"], data["jac"], data["basis"]
    if "profile_flux" in data:
        data = {**data, "psi_norm": data["profile_flux"]}

    length = data.get("length")

    def point(q, r, f, source, h, psi_norm, rotation):
        return _weak_form(
            q, r, f, source, h, physics, psi_norm, implicit=False, rotation=rotation, length=length
        )

    def trial(q, r, f, source, h, psi_norm, trial_basis, rotation):
        return _trial_point(q, r, f, source, h, physics, psi_norm, trial_basis, rotation, length)

    per_plane = jax.vmap(point, in_axes=(0, None, None, None, None, None, None))
    trial_planes = jax.vmap(trial, in_axes=(0, None, None, None, None, None, None, None))
    q, tests, trials = data["q"], basis, basis
    n_plane = q.shape[1]
    nf = q.shape[-1]
    width = 16 * nf
    te = 7 if physics.two_temperature is None else 8
    if physics.hyperdiffusion:
        lap = q[:, :, 1, :] / r[:, None, None] + data["q2"][:, :, 0, :] + data["q2"][:, :, 2, :]
        lap_trial = basis[:, :, 1] / r[:, None] + data["basis2"][:, :, 0] + data["basis2"][:, :, 2]
        q = jnp.concatenate((q, lap[:, :, None, :]), axis=2)
        trials = jnp.concatenate((basis, lap_trial[:, :, None]), axis=2)
        tests = jnp.concatenate((basis, data["test_lap"][:, :, None]), axis=2)
    rotation = data.get("rotation")
    rhs = jax.vmap(per_plane)(q, r, data["f"], data["source"], tests, data["psi_norm"], rotation)
    if physics.use_vms:
        # In 638fdb26 add_vms_to_rhs is gated by use_vms whereas
        # add_vms_to_elm is gated by use_sc. For standalone VMS the
        # contribution is therefore explicit in the linearized step.
        if length is None or "q2" not in data:
            raise ValueError("Model 750 VMS requires the element length and second derivatives")
        field = jax.vmap(jax.vmap(magnetic_field, in_axes=(0, None, None)))(data["q"], r, data["f"])
        timescale = vms_timescale(data["q"], field, length, physics.gamma)

        def stabilize(q, q2, r, f, magnetic, source, h, grad_f, flux):
            neo = jnp.zeros(3)
            if physics.neoclassical is not None:
                profile = flux[0] if isinstance(flux, ProfileFlux) else flux
                neo = jnp.array([*_neo_force(q, r, f, physics, profile), 0.0])
            return vms_point(
                q, q2, r, f, magnetic, source, h, grad_f, flux, timescale, physics, neo
            )

        over_planes = jax.vmap(stabilize, in_axes=(0, 0, None, None, 0, None, None, None, None))
        rhs += jax.vmap(over_planes)(
            data["q"],
            data["q2"],
            r,
            data["f"],
            field,
            data["source"],
            basis,
            data["grad_f"],
            data["psi_norm"],
        )
    weights = gauss4()[1]
    w = jnp.outer(weights, weights).ravel()
    if _is_active(physics.eta_ohmic):
        impurity_column = physics.impurity is not None and physics.modular.eta_coul_log_dep

        def heat_point(q, q2, r, h, h2, grad, df, f):
            charge = charge_state(q[0], physics) if physics.impurity is not None else None
            if physics.modular is None:
                eta, slope = _resistivity(q[0, te], physics, physics.eta_ohmic)
            else:
                eta, slope = full_resistivity(
                    q[0, te],
                    jnp.maximum(q[0, 6], 1.0e-12),
                    physics,
                    physics.eta_ohmic,
                    ohmic=True,
                    charge=charge,
                )
            heat = heating(q, q2, r, h, h2, grad, df, eta, slope, physics, f)
            if not impurity_column:
                return heat
            # Only the impurity density column includes d(ln Lambda)/dn
            # in the pinned Ohmic pressure term. Both Zeff density slopes
            # are multiplied by zero correction derivatives.
            source, hp, hn, hnn = heat
            split = physics.two_temperature
            core = physics.profile.t0 if split is None else split.electron.t_0
            central = physics.modular.central_density if split is None else split.central_density
            ref, _, _ = coulomb_log(1.0, core, central, separate=split is not None)
            dne = jnp.where(q[0, -1] >= 1.0e-12, charge.alpha_e, 0.0)
            ratio = -0.5 * dne / (ref * jnp.maximum(charge.ne, 1.0e-4 / central))
            column = source[:, None] * ratio * h[:, 0]
            return source, jnp.concatenate((hp, column[..., None]), axis=-1), hn, hnn

        by_plane = jax.vmap(heat_point, in_axes=(0, 0, None, None, None, None, None, None))
        heat, hp, hn, hnn = jax.vmap(by_plane)(
            data["q"],
            data["q2"],
            r,
            basis,
            data["basis2"],
            data["grad_f"],
            data["fprime"],
            data["f"],
        )
        rhs = rhs.at[:, :, 0, :, te].add(heat)
    term = dt * rhs
    zeta = physics.zeta if gear is None else gear.zeta
    if _is_active(physics.zeta):
        previous = jax.vmap(
            partial(_history, neutrals=physics.neutrals is not None, physics=physics),
            in_axes=(0, None, None, None, 0),
        )
        prev = jax.vmap(previous)(q, r, data["f"], basis, data["previous"])
        # Keep tstep/tstep_prev even at fixed dt. The intermediate product rounds.
        previous_dt = dt if gear is None else gear.previous
        term = term.at[:, :, 0].add(zeta * prev * dt / previous_dt)
    term = term * w[:, None, None, None, None]
    term = term * r[:, None, None, None, None] * jac[:, None, None, None, None]
    rp, rk = (
        jax.lax.fori_loop(1, 16, lambda i, acc: acc + term[i], term[0])
        .transpose(1, 0, 2, 3)
        .reshape(2, n_plane, width)
    )

    # Test-dependent drives, archived 710 matrices and the extra derivatives
    # of Ohmic heating use the ordered trial-by-trial calculation below.
    if (
        physics.modular is not None
        and data["source"].ndim == 2
        and not _is_active(physics.eta_ohmic)
    ):
        blocks = _project_jacobian(data, q, tests, trials, w * r * jac, dt, zeta, physics)
        return (*blocks, rp, rk)

    def step(i, acc):
        # Keep only one point's trial matrices live at a time.
        derivative, m = trial_planes(
            q[i],
            r[i],
            data["f"][i],
            data["source"][i],
            tests[i],
            jax.tree.map(lambda a: a[i], data["psi_norm"]),
            trials[i],
            None if rotation is None else rotation[i],
        )
        if _is_active(physics.eta_ohmic):
            derivative = derivative.at[:, 0, :, te, :, :3].add(hp[i, ..., :3])
            derivative = derivative.at[:, 0, :, te, :, te].add(hp[i, ..., 3])
            derivative = derivative.at[:, 1, :, te, :, :3].add(hn[i])
            if impurity_column:
                derivative = derivative.at[:, 0, :, te, :, -1].add(hp[i, ..., 4])
        # Round the mass and transport blocks separately before adding.
        # Near equilibrium, their small difference drives the weak modes.
        mats = rounded((-dt * physics.theta) * derivative)
        mats = mats.at[:, 0].add(rounded((1 + zeta) * m))
        blocks = mats.swapaxes(0, 1).reshape(4, n_plane, width, width)
        return acc + rounded(w[i] * blocks * r[i] * jac[i])

    p, n, k, kn = jax.lax.fori_loop(0, 16, step, jnp.zeros((4, n_plane, width, width)))
    if _is_active(physics.eta_ohmic):
        block = second_phi(hnn, dt, w, r, jac, physics)
        nn = jnp.zeros_like(p).reshape(n_plane, 16, nf, 16, nf)
        nn = nn.at[:, :, te, :, 1:3].set(block).reshape(p.shape)
        return p, n, k, kn, rp, rk, nn
    return p, n, k, kn, rp, rk


def _element_system(element, dt, physics, cardinal, gear=None):
    terms = plane_integrals(element, dt, physics, gear=gear)
    spectrum = element.get("spectrum", Spectrum())
    if cardinal:
        if spectrum != Spectrum() or terms[0].shape[0] != 4 or len(terms) != 6:
            raise ValueError("Cardinal projection requires n=0,1 on four planes without heating")
        return cardinal_sum(*terms)
    return combine(
        *terms,
        n_tor=spectrum.n_tor,
        n_period=spectrum.n_period,
        modes=spectrum.modes,
        packed=physics.modular is not None,
    )


def _batch(data, dt, physics, cardinal, gear=None):
    return jax.vmap(lambda element: _element_system(element, dt, physics, cardinal, gear))(data)


_jit_batch = partial(jax.jit, static_argnames=("cardinal",))(_batch)


def element_systems(data, dt, physics=FullMHD(), *, batch_size=8, cardinal=False, gear=None):
    """Evaluate all Model 710 elements in pure JAX using jax.lax.map."""
    return jax.lax.map(
        lambda element: _element_system(element, dt, physics, cardinal, gear),
        data,
        batch_size=batch_size,
    )


def batches(data, dt, physics=FullMHD(), batch_size=8, *, cardinal=False, gear=None):
    """Stream FP64 full MHD element systems in global assembly order."""
    if batch_size < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Expected positive batch size and timestep")
    if cardinal and _is_active(physics.eta_ohmic):
        raise ValueError("Direct four-plane projection does not include second phi derivatives")
    count = len(data["r"])
    for start in range(0, count, batch_size):
        ids = np.minimum(start + np.arange(batch_size), count - 1)
        a, b = _jit_batch(jax.tree.map(itemgetter(ids), data), dt, physics, cardinal, gear)
        size = min(batch_size, count - start)
        yield start, a[:size], b[:size]
