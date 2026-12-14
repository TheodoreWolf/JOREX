"""Single-temperature, compressible full MHD on a torus (JOREK model 710).

The poloidal basis has 16 functions. Each carries A3, AR, AZ, uR, uZ, up,
rho and T, in that order. The velocity's phi component is physical, while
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

from . import model710_tangents as tangents
from .elements import gauss4
from .fourier import cardinal_sum, combine
from .kink import CircularProfile
from .ohmic import heating, second_phi
from .ordered_inputs import _scalar_map


@dataclass(frozen=True)
class FullMHD:
    """Coefficients in normalized units for the circular Model 710 examples.

    The default is the kink. Use FullMHD.tearing() for namelist/model710/tear.
    Use two_rank=True to reproduce the current profile in the pinned MPI
    regression. With jorek_linearization=False, use the residual derivatives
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
    particle_gaussians: tuple[tuple[float, float, float], ...] = ()
    heat_gaussians: tuple[tuple[float, float, float], ...] = ()
    two_rank: bool = False
    jorek_linearization: bool = True
    linear_run: bool = False
    fix_axis_nodes: bool = False
    profile: CircularProfile = CircularProfile.KINK
    # A default physics repr is also the settings key of older checkpoints.
    # Record a non-default FF' perturbation explicitly in the session data.
    ff_coef6: float = field(default=1.0, repr=False)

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

    def __post_init__(self):
        if isinstance(self.ff_coef6, bool) or not isinstance(self.ff_coef6, (int, float)):
            raise TypeError("ff_coef6 must be a real coefficient")
        if not isinstance(self.profile, CircularProfile):
            raise TypeError("Expected a circular Model 710 equilibrium profile")
        if not all(
            math.isfinite(x)
            for k, x in vars(self).items()
            if k != "profile" and not k.endswith("_gaussians")
        ):
            raise ValueError("Expected finite model 710 parameters")
        for name in (
            "eta_t_dependent",
            "viscosity_t_dependent",
            "k_t_dependent",
            "two_rank",
            "jorek_linearization",
            "linear_run",
            "fix_axis_nodes",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        for peaks in (self.particle_gaussians, self.heat_gaussians):
            if not isinstance(peaks, tuple) or len(peaks) > 5:
                raise ValueError("Specify up to five Gaussian sources as a tuple")
            for peak in peaks:
                if (
                    not isinstance(peak, tuple)
                    or len(peak) != 3
                    or not all(map(math.isfinite, peak))
                    or peak[2] <= 0
                ):
                    raise ValueError("Expected (amplitude, normalized flux, positive width)")
        if self.gamma <= 1 or not 0 <= self.theta <= 1:
            raise ValueError("Invalid gamma or theta")
        if not 0 <= self.zeta <= 0.5:
            raise ValueError("Expected 0 <= zeta <= 0.5")
        if self.t_max_eta <= 0 or self.k_parallel_max < 0:
            raise ValueError("Invalid transport limits")
        if (
            min(
                self.eta,
                self.eta_ohmic,
                self.viscosity,
                self.d_perp,
                self.d_parallel,
                self.k_perp,
                self.k_parallel,
                self.eta_num,
                self.visco_num,
                self.d_perp_num,
                self.k_perp_num,
            )
            < 0
        ):
            raise ValueError("Negative transport coefficient")

    @property
    def hyperdiffusion(self):
        return any((self.eta_num, self.visco_num, self.d_perp_num, self.k_perp_num))

    @property
    def has_sources(self):
        return bool(
            self.particles
            or self.heat
            or self.edge_particles
            or self.particle_gaussians
            or self.heat_gaussians
        )


def sources(psi_norm, physics):
    """Core, edge and Gaussian sources from model710/mod_sources.f90."""
    return _sources(psi_norm, physics, jnp.tanh, jnp.exp)


def _sources(psi_norm, physics, tanh, exp):
    core = 0.5 - 0.5 * tanh((psi_norm - 1.0) / 0.1)
    edge = 0.5 + 0.5 * tanh((psi_norm - 0.98) / 0.01)
    particles = physics.particles * core + physics.edge_particles * edge
    heat = physics.heat * core
    for amplitude, center, width in physics.particle_gaussians:
        particles += amplitude * exp(-((psi_norm - center) ** 2) / (width**2))
    for amplitude, center, width in physics.heat_gaussians:
        heat += amplitude * exp(-((psi_norm - center) ** 2) / (width**2))
    return particles, heat


def _coefficients(data, p):
    """Evaluate scalar libm profiles on the host alongside the equilibrium.

    Keep the slopes as well as the values, since the implicit matrix
    differentiates the transport coefficients at each plane and point.
    """
    if not (p.eta_t_dependent or p.viscosity_t_dependent or p.k_t_dependent or p.has_sources):
        return {}
    out = {}
    temp = np.maximum(data["q"][..., 0, 7], 1e-12)

    def power(x, n):
        return _scalar_map(lambda value: math.pow(value, n), x)

    if p.eta_t_dependent:
        capped = temp > p.t_max_eta
        scale = power(np.minimum(temp, p.t_max_eta) / p.profile.t0, -1.5)
        first = power(temp, -2.5)
        second = power(temp, -3.5)
        for name, coefficient in (("eta", p.eta), ("ohmic", p.eta_ohmic)):
            out[name] = coefficient * scale
            slope = -coefficient * 1.5 * first * math.pow(p.profile.t0, 1.5)
            out["d" + name] = np.where(capped, 0, slope)
        out["d2eta"] = np.where(capped, 0, p.eta * 3.75 * second * math.pow(p.profile.t0, 1.5))
    if p.viscosity_t_dependent:
        out["mu"] = p.viscosity * power(temp / p.profile.t0, -1.5)
        out["dmu"] = -p.viscosity * 1.5 * power(temp, -2.5) * math.pow(p.profile.t0, 1.5)
    if p.k_t_dependent:
        parallel = p.k_parallel * power(temp / p.profile.t0, 2.5)
        slope = p.k_parallel * 2.5 * power(temp, 1.5) * math.pow(p.profile.t0, -2.5)
        capped = parallel > p.k_parallel_max
        out["k"] = np.where(capped, p.k_parallel_max, parallel)
        out["dk"] = np.where(capped, 0, slope)
    if p.has_sources:
        particles, heat = _sources(
            data["psi_norm"],
            p,
            lambda x: _scalar_map(math.tanh, x),
            lambda x: _scalar_map(math.exp, x),
        )
        out["particles"] = np.broadcast_to(particles[..., None], temp.shape)
        out["heat"] = np.broadcast_to(heat[..., None], temp.shape)
    return out


def _local_coefficient(temp, value, slope, p):
    """Attach a local slope to the precomputed value for the implicit JVP."""
    t = _transport_temperature(temp, p)
    return value + (t - jax.lax.stop_gradient(t)) * slope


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
    eta = coefficient * (jnp.where(capped, p.t_max_eta, t) / p.profile.t0) ** -1.5
    slope = -coefficient * 1.5 * t**-2.5 * p.profile.t0**1.5
    return eta, jnp.where(capped, 0.0, slope)


def magnetic_field(q, r, f):
    """Curl of A plus the equilibrium toroidal field. q has shape (4, 8)."""
    _, dr, dz, dp = q[:4]
    return jnp.array([(dz[0] - dp[2]) / r, (dp[1] - dr[0]) / r, (dr[2] - dz[1]) + f / r])


def weak_form(q, r, f, source, basis, physics=FullMHD(), psi_norm=None):
    """Return coefficients multiplying a test harmonic and its phi derivative.

    q contains values and (R,Z,phi) derivatives for one quadrature point
    and plane. basis has columns (v,v_R,v_Z), source has (JR,JZ,R*Jphi)
    for each test function. Profiles are frozen during the implicit solve.
    For hyperdiffusion append a poloidal Laplacian to q and to each basis
    row. Ohmic heating needs the full Hessian and is added in plane_integrals.
    """
    return _weak_form(q, r, f, source, basis, physics, psi_norm, implicit=False)


def _weak_form(q, r, f, source, basis, p, psi_norm, *, implicit, coeff=None):
    q = jnp.asarray(q)
    u, dr, dz, dp = q[:4]
    ur, uz, up, rho, temp = u[3:]
    br, bz, bp = magnetic_field(q, r, f)
    v, vr, vz = basis.T[:3]
    jr, jz, jp = source.T
    # Prevent contraction across the large, nearly cancelling Maxwell stresses.
    rounded = jax.lax.optimization_barrier
    b2 = rounded(bp * bp) + rounded(br * br) + rounded(bz * bz)
    bg = rounded(br * vr) + rounded(bz * vz)
    bk = bp * v / r
    pressure = rounded(rho * temp)
    adv = tangents.advect(u[3:6], dr, dz, dp, r)
    div = dr[3] + ur / r + dz[4] + dp[5] / r
    div_r = vr + v / r
    zero = jnp.zeros_like(v)

    # Resistive induction, with the current integrated by parts. In the
    # toroidal equation the extra R in A3 gives the 2v + R v_R term.
    if coeff and p.eta_t_dependent:
        eta = _local_coefficient(temp, coeff["eta"], coeff["deta"], p)
        deta = _local_coefficient(temp, coeff["deta"], coeff["d2eta"], p)
    else:
        eta, deta = _resistivity(temp, p, p.eta)
    ar = rounded(v * (rounded(uz * bp) - rounded(up * bz)))
    az = rounded(v * (rounded(up * br) - rounded(ur * bp)))
    a3 = rounded(r * v * (rounded(ur * bz) - rounded(uz * br)))
    up2 = tangents.implicit_square(up) if implicit and p.jorek_linearization else up**2
    cr = -v * rho * (adv[3] - up2 / r)
    cz = -v * rho * adv[4]
    cp = -v * rho * (adv[5] + ur * up / r)
    density = -v * (rounded(rho * div) + adv[6])
    energy = v * (
        -rounded(rho * adv[7]) - rounded(temp * adv[6]) - rounded(p.gamma * pressure * div)
    )
    if p.tau_ic:
        pr, pz, pp = tangents.product(q[1:4, 6], temp) + tangents.product(rho, q[1:4, 7])
        density_floor = jnp.maximum(rho, 1e-12)
        field = jnp.array([br, bz, bp])
        along = tangents.advect(field, dr, dz, dp, r)
        parallel = tangents.product(rho, along[7]) + tangents.product(temp, along[6])
        weight = rounded(rounded(v * p.tau_ic) * p.profile.f0)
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
            p.tau_ic * p.profile.f0, jnp.array([r, r, 1.0]), density_floor, b2, cross
        )
        wr, wz, wp = velocity
        drift = tangents.advect(velocity, dr, dz, dp, r)
        cr = tangents.add_product(cr, -(drift[3] - wp * up / r), v * rho)
        cz = tangents.add_product(cz, -drift[4], v * rho)
        cp = tangents.add_product(cp, -(drift[5] + wp * ur / r), v * rho)
        density = tangents.add_product(density, rho, rounded(wr * vr) + rounded(wz * vz))
        # Qjac_k(rho,rho) differentiates the drift velocity alone (line 2865).
        prefactor = jax.lax.stop_gradient(rho) if p.jorek_linearization else rho
        density_k = prefactor * (wp * v / r)
    else:
        density_k = zero

    if p.eta_t_dependent:
        # Integrating eta curl(B) by parts also differentiates eta. The JVP
        # then includes d²eta/dT² as well as the trial temperature gradients.
        # The tangent of each product needs its own rounding as both the
        # coefficient and the gradient depend on the temperature trial.
        er, ez, ep = tangents.product(deta, q[1:4, 7])
        ar += tangents.product(v, tangents.product(ez, bp) - ep * bz / r)
        az += tangents.product(v, tangents.product(ep / r, br) - tangents.product(er, bp))
    ar = ar + rounded(eta * (vz * bp)) + rounded(eta * v * jr)
    az = az - rounded(eta * (vr * bp)) + rounded(eta * v * jz)
    a3 = a3 - rounded(eta * vz * r * br) + rounded(eta * (2 * v + r * vr) * bz)
    drive = rounded(eta * v * jp)
    if p.eta_t_dependent:
        # The temperature trial adds the equilibrium current before grad(eta).
        varying = rounded(r * v * (tangents.product(er, bz) - tangents.product(ez, br)))
        a3 = (a3 + drive + varying) if implicit else (a3 + varying + drive)
    else:
        a3 += drive
    ar_k, az_k = -eta * (v * bz / r), eta * (v * br / r)

    # Maxwell stress in cylindrical coordinates. JOREK uses the projection
    # along B for the third momentum equation, so (J x B) drops out of it.
    lorentz_r = -tangents.product(br, bg) - rounded(bp**2 * v / r) + rounded(div_r * (0.5 * b2))
    lorentz_z = -tangents.product(bz, bg) + rounded(vz * (0.5 * b2))
    mr = rounded(cr) + rounded(div_r * pressure) + lorentz_r
    mz = rounded(cz) + rounded(vz * pressure) + lorentz_z
    if p.tau_ic:
        mp = tangents.parallel_force(jnp.array([br, bz, bp]), jnp.stack((cr, cz, cp)))
    else:
        mp = tangents.product(br, cr) + tangents.product(bz, cz) + tangents.product(bp, cp)
    # Round the ideal terms before adding viscosity. Fusing these products
    # with the stress changes the weak harmonics on FMA-capable CPUs.
    mr_k, mz_k, mp_k = -rounded(br * bk), -rounded(bz * bk), rounded(pressure * bk)
    if p.viscosity:
        # ViscType 22, div and curl form of the vector Laplacian.
        a = dr[4] - dz[3]
        b = dp[3] - up - rounded(r * dr[5])
        c = rounded(r * dz[5]) - dp[4]
        sr = -rounded(div_r * div) + rounded(vz * a)
        sz = -rounded(vz * div) - rounded(vr * a)
        sp = -rounded(vz / r * c) + rounded(div_r / r * b)
        sr_k, sz_k, sp_k = -v / r**2 * b, v / r**2 * c, -v / r * div
        mu = p.viscosity
        if coeff and p.viscosity_t_dependent:
            mu = _local_coefficient(temp, coeff["mu"], coeff["dmu"], p)
        elif p.viscosity_t_dependent:
            mu *= (_transport_temperature(temp, p) / p.profile.t0) ** -1.5
        mr, mz = mr + rounded(mu * sr), mz + rounded(mu * sz)
        mr_k, mz_k = mr_k + rounded(mu * sr_k), mz_k + rounded(mu * sz_k)
        mp_k = zero
        for field, stress, stress_k in ((br, sr, sr_k), (bz, sz, sz_k), (bp, sp, sp_k)):
            mp += rounded(field * mu * stress)
            mp_k += rounded(field * mu * stress_k)
        mp_k += rounded(pressure * bk)
    mp += rounded(pressure * bg)
    if p.has_sources:
        if psi_norm is None:
            raise ValueError("Source profiles require normalized flux")
        particles, heat = (coeff["particles"], coeff["heat"]) if coeff else sources(psi_norm, p)
        mr -= rounded(v * particles * ur)
        mz -= rounded(v * particles * uz)
        mp -= rounded(
            v
            * particles
            * (tangents.product(br, ur) + tangents.product(bz, uz) + tangents.product(bp, up))
        )
        density = rounded(density) + rounded(v * particles)
        energy = rounded(energy) + rounded(v * heat)

    def diffuse(i, perp, parallel, term, term_k):
        bg_i = rounded(br * dr[i]) + rounded(bz * dz[i]) + rounded(bp * dp[i] / r)
        grad = rounded(dr[i] * vr) + rounded(dz[i] * vz)
        grad_k = (dp[i] / r) * (v / r)
        return (
            tangents.field_diffusion(
                rounded(term) - rounded(perp * grad), parallel - perp, bg, bg_i, b2
            ),
            tangents.field_diffusion(
                rounded(term_k) - rounded(perp * grad_k), parallel - perp, bk, bg_i, b2
            ),
        )

    energy_k = zero
    if p.d_perp or p.d_parallel:
        density, density_k = diffuse(6, p.d_perp, p.d_parallel, density, density_k)
    if p.k_perp or p.k_parallel:
        parallel = p.k_parallel
        if coeff and p.k_t_dependent:
            parallel = _local_coefficient(temp, coeff["k"], coeff["dk"], p)
        elif p.k_t_dependent:
            parallel *= (_transport_temperature(temp, p) / p.profile.t0) ** 2.5
            parallel = jnp.where(parallel > p.k_parallel_max, p.k_parallel_max, parallel)
        energy, energy_k = diffuse(7, p.k_perp, parallel, energy, zero)
    plain = jnp.stack((a3, ar, az, mr, mz, mp, density, energy), axis=-1)
    if p.hyperdiffusion:
        if q.shape[0] != 5 or basis.shape[1] != 4:
            raise ValueError("Fourth-order diffusion requires poloidal Laplacians")
        lap = q[4]
        parallel = tangents.parallel_laplacian(
            p.visco_num * basis[:, 3], jnp.array([br, bz, bp]), lap[3:6]
        )
        nu = jnp.array([p.eta_num] * 3 + [p.visco_num] * 3 + [p.d_perp_num, p.k_perp_num])
        plain -= rounded(basis[:, 3, None] * nu * lap)
        plain = plain.at[:, 5].set(mp - rounded(parallel))
    phi = jnp.stack((zero, ar_k, az_k, mr_k, mz_k, mp_k, density_k, energy_k), axis=-1)
    return jnp.stack((plain, phi))


def mass_matrix(q, r, f):
    """Time derivative of A, velocity, density and pressure at fixed background."""
    rho, temp = jnp.maximum(q[0, 6:], 1e-12)
    m = jnp.diag(jnp.array([1.0, 1.0, 1.0, rho, rho, 0.0, 1.0, rho]))
    m = m.at[5, 3:6].set(magnetic_field(q, r, f) * rho)
    return m.at[7, 6].set(temp)


def _point(q, r, f, source, basis, physics, psi_norm=None):
    def residual(fields):
        out = _weak_form(fields, r, f, source, basis, physics, psi_norm, implicit=True)
        return out, out

    derivative, rhs = jax.jacfwd(residual, has_aux=True)(q)
    if physics.eta_t_dependent:
        rhs = weak_form(q, r, f, source, basis, physics, psi_norm)
    if physics.jorek_linearization and physics.tau_ic:
        # Qjac_n(AR,rho) uses a negative sign for d_phi rho (line 2426).
        derivative = derivative.at[0, :, 1, 3, 6].multiply(-1.0)
    return derivative, rhs, mass_matrix(q, r, f)


def _trial_mass(q, r, f, basis):
    """Include the test and trial factors in the order used by model 710."""
    v = basis[:, 0, None]
    h = v.T
    rho, temp = jnp.maximum(q[0, 6:], 1e-12)
    br, bz, bp = magnetic_field(q, r, f)
    unit = v * h
    weighted = v * rho * h
    diagonal = jnp.stack(
        (unit, unit, unit, weighted, weighted, v * bp * rho * h, unit, weighted), axis=-1
    )
    m = diagonal[..., None] * jnp.eye(8)
    m = m.at[:, :, 5, 3].set(v * br * rho * h)
    m = m.at[:, :, 5, 4].set(v * bz * rho * h)
    m = m.at[:, :, 7, 6].set(unit * temp)
    return m.transpose(0, 2, 1, 3)


def _trial_point(q, r, f, source, basis, physics, psi_norm, trial_basis, coeff):
    """Differentiate along each trial function before summing force terms.

    Contracting a field Jacobian with the basis afterwards changes where
    FP64 rounds, especially when the two Maxwell stresses nearly cancel.
    The linear map is shared by all trial functions at this point.
    """

    def residual(fields):
        return _weak_form(
            fields, r, f, source, basis, physics, psi_norm, implicit=True, coeff=coeff
        )

    _, linear = jax.linearize(residual, q)

    def trial(h):
        def apply(field):
            ordinary = jnp.zeros_like(q).at[:3].set(h[:3, None] * field)
            if physics.hyperdiffusion:
                ordinary = ordinary.at[4].set(h[3] * field)
            toroidal = jnp.zeros_like(q).at[3].set(h[0] * field)
            return linear(ordinary), linear(toroidal)

        return jax.vmap(apply, out_axes=-1)(jnp.eye(8))

    a, b = jax.vmap(trial, out_axes=-2)(trial_basis)
    if physics.jorek_linearization and physics.tau_ic:
        b = b.at[0, :, 1, :, 6].multiply(-1.0)
    return jnp.stack((a[0], b[0], a[1], b[1])), _trial_mass(q, r, f, basis)


def _history(q, r, f, basis, previous):
    """Multiply the stored increment in test, density, field, increment order."""
    rounded = jax.lax.optimization_barrier
    v = basis[:, 0]
    rho, temp = jnp.maximum(q[0, 6:], 1e-12)
    br, bz, bp = magnetic_field(q, r, f)
    vrho = v * rho
    parallel = (
        rounded(vrho * br * previous[3])
        + rounded(vrho * bz * previous[4])
        + rounded(vrho * bp * previous[5])
    )
    pressure = rounded(vrho * previous[7]) + rounded(v * temp * previous[6])
    return jnp.stack(
        (
            v * previous[0],
            v * previous[1],
            v * previous[2],
            vrho * previous[3],
            vrho * previous[4],
            parallel,
            v * previous[6],
            pressure,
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


def plane_integrals(data, dt, physics=FullMHD(), *, gear=None):
    """Integrate all test and trial products on the 4x4 poloidal quadrature."""
    r, jac, basis = data["r"], data["jac"], data["basis"]

    def point(q, r, f, source, h, psi_norm, coeff):
        return _weak_form(q, r, f, source, h, physics, psi_norm, implicit=False, coeff=coeff)

    def trial(q, r, f, source, h, psi_norm, trial_basis, coeff):
        return _trial_point(q, r, f, source, h, physics, psi_norm, trial_basis, coeff)

    per_plane = jax.vmap(point, in_axes=(0, None, None, None, None, None, 0))
    trial_planes = jax.vmap(trial, in_axes=(0, None, None, None, None, None, None, 0))
    q, tests, trials = data["q"], basis, basis
    if physics.hyperdiffusion:
        lap = q[:, :, 1, :] / r[:, None, None] + data["q2"][:, :, 0, :] + data["q2"][:, :, 2, :]
        lap_trial = basis[:, :, 1] / r[:, None] + data["basis2"][:, :, 0] + data["basis2"][:, :, 2]
        q = jnp.concatenate((q, lap[:, :, None, :]), axis=2)
        trials = jnp.concatenate((basis, lap_trial[:, :, None]), axis=2)
        tests = jnp.concatenate((basis, data["test_lap"][:, :, None]), axis=2)
    coeff = data.get("coeff", {})
    rounded = jax.lax.optimization_barrier
    rhs = jax.vmap(per_plane)(q, r, data["f"], data["source"], tests, data["psi_norm"], coeff)
    weights = gauss4()[1]
    w = jnp.outer(weights, weights).ravel()
    if physics.eta_ohmic:

        def heat_point(q, q2, r, h, h2, grad, df, c, f):
            if c and physics.eta_t_dependent:
                eta, slope = c["ohmic"], c["dohmic"]
            else:
                eta, slope = _resistivity(q[0, 7], physics, physics.eta_ohmic)
            return heating(q, q2, r, h, h2, grad, df, eta, slope, physics, f)

        by_plane = jax.vmap(heat_point, in_axes=(0, 0, None, None, None, None, None, 0, None))
        heat, hp, hn, hnn = jax.vmap(by_plane)(
            data["q"],
            data["q2"],
            r,
            basis,
            data["basis2"],
            data["grad_f"],
            data["fprime"],
            coeff,
            data["f"],
        )
        rhs = rhs.at[:, :, 0, :, 7].add(rounded(heat))
    term = rounded(dt * rhs)
    zeta = physics.zeta if gear is None else gear.zeta
    if physics.zeta:
        previous = jax.vmap(_history, in_axes=(0, None, None, None, 0))
        prev = jax.vmap(previous)(q, r, data["f"], basis, data["previous"])
        # Keep tstep/tstep_prev even at fixed dt. The intermediate product rounds.
        previous_dt = dt if gear is None else gear.previous
        term = term.at[:, :, 0].add(zeta * prev * dt / previous_dt)
    term = term * w[:, None, None, None, None]
    term = rounded(term * r[:, None, None, None, None] * jac[:, None, None, None, None])
    rp, rk = (
        jax.lax.fori_loop(1, 16, lambda i, acc: acc + term[i], term[0])
        .transpose(1, 0, 2, 3)
        .reshape(2, 4, 128)
    )

    def step(i, acc):
        # Keep only one point's trial matrices live at a time.
        derivative, m = trial_planes(
            q[i],
            r[i],
            data["f"][i],
            data["source"][i],
            tests[i],
            data["psi_norm"][i],
            trials[i],
            {k: arr[i] for k, arr in coeff.items()},
        )
        if physics.eta_ohmic:
            derivative = derivative.at[:, 0, :, 7, :, :3].add(rounded(hp[i, ..., :3]))
            derivative = derivative.at[:, 0, :, 7, :, 7].add(rounded(hp[i, ..., 3]))
            derivative = derivative.at[:, 1, :, 7, :, :3].add(rounded(hn[i]))
        mats = rounded((-dt * physics.theta) * derivative)
        mats = mats.at[:, 0].add(rounded((1 + zeta) * m))
        blocks = mats.swapaxes(0, 1).reshape(4, 4, 128, 128)
        return acc + rounded(w[i] * blocks * r[i] * jac[i])

    p, n, k, kn = jax.lax.fori_loop(0, 16, step, jnp.zeros((4, 4, 128, 128)))
    if physics.eta_ohmic:
        block = second_phi(hnn, dt, w, r, jac, physics)
        nn = jnp.zeros_like(p).reshape(4, 16, 8, 16, 8)
        nn = nn.at[:, :, 7, :, 1:3].set(block).reshape(p.shape)
        return p, n, k, kn, rp, rk, nn
    return p, n, k, kn, rp, rk


@partial(jax.jit, static_argnames=("physics", "cardinal"))
def _batch(data, dt, physics, cardinal, gear=None):
    project = cardinal_sum if cardinal else combine
    return jax.vmap(lambda element: project(*plane_integrals(element, dt, physics, gear=gear)))(
        data
    )


def batches(data, dt, physics=FullMHD(), batch_size=8, *, cardinal=False, gear=None):
    """Stream FP64 full MHD element systems in global assembly order."""
    if batch_size < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Expected positive batch size and timestep")
    if cardinal and physics.eta_ohmic:
        raise ValueError("Direct four-plane projection does not include second phi derivatives")
    count = len(data["r"])
    coeff = _coefficients(data, physics)
    if coeff:
        data = dict(data, coeff=coeff)
    for start in range(0, count, batch_size):
        ids = np.minimum(start + np.arange(batch_size), count - 1)
        a, b = _batch(jax.tree.map(itemgetter(ids), data), dt, physics, cardinal, gear)
        size = min(batch_size, count - start)
        yield start, a[:size], b[:size]
