"""Model 750 shock detection and variational multiscale (VMS) residuals.

The formulation follows JOREK 638fdb26, model750/mod_elt_matrix_fft.f90,
calculate_sc_quantities and add_vms_to_rhs. Coordinates are R, Z and phi.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..core.flux import ProfileFlux
from ..core.layout import check_bool, check_real, flatten_active_fields, is_active, unflatten_fields
from .modular import full_resistivity, viscosity_temperature
from .ohmic import current_density
from .sources import sources
from .two_temperature import electron_ion_exchange

_SHOCK_FIELDS = (
    "visco_sc_num",
    "d_perp_sc_num",
    "d_par_sc_num",
    "zk_perp_sc_num",
    "zk_par_sc_num",
    "zk_i_perp_sc_num",
    "zk_i_par_sc_num",
    "zk_e_perp_sc_num",
    "zk_e_par_sc_num",
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Stabilization:
    """Model 750 coefficients for one stabilization scheme.

    Supply nonnegative numerical transport multipliers to enable shock
    capturing. For VMS supply a tuple in the restart's field order. The
    explicit VMS option follows the standalone use_vms branch in JOREK.
    """

    visco_sc_num: float = 0.0
    d_perp_sc_num: float = 0.0
    d_par_sc_num: float = 0.0
    zk_perp_sc_num: float = 0.0
    zk_par_sc_num: float = 0.0
    zk_i_perp_sc_num: float = 0.0
    zk_i_par_sc_num: float = 0.0
    zk_e_perp_sc_num: float = 0.0
    zk_e_par_sc_num: float = 0.0
    add_sources_in_sc: bool = False
    vms: tuple[float, ...] = ()

    def tree_flatten(self):
        return flatten_active_fields(
            self, (*_SHOCK_FIELDS, "vms"), ("add_sources_in_sc",), sequence_fields=("vms",)
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return unflatten_fields(cls, aux_data, children)

    def __post_init__(self):
        check_bool(self.add_sources_in_sc, "add_sources_in_sc")
        for name in _SHOCK_FIELDS:
            check_real(getattr(self, name), name, nonnegative=True)
        if not isinstance(self.vms, tuple):
            raise TypeError("Expected a tuple of VMS coefficients in field order")
        for coefficient in self.vms:
            check_real(coefficient, "VMS coefficient", nonnegative=True)
        if self.vms and (
            any(is_active(getattr(self, name)) for name in _SHOCK_FIELDS) or self.add_sources_in_sc
        ):
            raise ValueError("Combined use_sc and use_vms requires a different implicit operator")

    def validate(self, layout):
        if layout.model != 750 or layout.neutrals or layout.impurities:
            raise ValueError("Stabilization requires Model 750 without extra species")
        if self.vms and len(self.vms) != layout.n_fields:
            raise ValueError(f"Expected one VMS coefficient per field in {layout.fields}")
        inactive = _SHOCK_FIELDS[3:5] if layout.two_temperature else _SHOCK_FIELDS[5:]
        for name in inactive:
            if is_active(getattr(self, name)):
                raise ValueError(f"{name} is incompatible with this Model 750 temperature layout")


def _norm(x):
    """Euclidean norm with a zero subgradient at rest."""
    square = jnp.sum(x * x, axis=-1)
    return jnp.where(square == 0, 0.0, jnp.sqrt(jnp.where(square == 0, 1.0, square)))


def element_length(corners):
    """Minimum distance between opposite edge midpoints of a quadrilateral."""
    a, b, c, d = jnp.moveaxis(corners, -2, 0)
    return 0.5 * jnp.minimum(_norm((a + b) - (c + d)), _norm((b + c) - (d + a)))


def _heating(flux, p):
    particles, heat = sources(flux, p)
    if p.two_temperature is None:
        return particles, jnp.array([heat])
    split = p.two_temperature
    return particles, jnp.array([split.ion.source(flux, p), split.electron.source(flux, p)])


def _pressure(q, r):
    u, dr, dz, dp = q[:4]
    rho, temp = u[6], u[7:].sum()
    gradient = temp * q[1:4, 6] + rho * q[1:4, 7:].sum(axis=-1)
    gradient = gradient.at[2].divide(r)
    div = dr[3] + dz[4] + (u[3] + dp[5]) / r
    return rho, temp, gradient, div


def shock_diffusivity(q, r, length, p, flux):
    """Pressure-gradient sensor times the local compressive residual."""
    rho, temperature, gradient, div = _pressure(q, r)
    n = jnp.maximum(rho, 1e-12)
    corrected = n * jnp.maximum(q[0, 7:], 1e-12).sum()
    # The temperature residual uses the corrected density, while the
    # pressure sensor and compression retain the physical density.
    grad_t = q[1:4, 7:].sum(axis=-1).at[2].divide(r)
    advected = gradient + (n - rho) * grad_t
    rate = jnp.abs(q[0, 3:6] @ advected + p.gamma * rho * temperature * div)
    if p.stabilization.add_sources_in_sc:
        particles, heating = _heating(flux, p)
        rate += jnp.abs(temperature * particles + heating.sum())
    return length**3 * rate * _norm(gradient) / corrected**2


def vms_timescale(q, magnetic, length, gamma):
    """Element crossing time based on the maximum wave plus flow speed."""
    u = q[..., 0, :]
    pressure = u[..., 6] * u[..., 7:].sum(axis=-1)
    speed2 = (gamma * pressure + (magnetic**2).sum(axis=-1)) / jnp.maximum(u[..., 6], 1e-3)
    maximum = (jnp.sqrt(jnp.abs(speed2)) + _norm(u[..., 3:6])).max()
    return length / jnp.maximum(maximum, 1e-30)


def vms_point(q, q2, r, f, magnetic, source, basis, grad_f, flux, scale, p, neo_force):
    """Contract the strong residual with the first-derivative VMS test operator.

    The weak form stores two blocks, for a test harmonic and its toroidal
    derivative. Apply the B projection only to the third momentum row.
    """
    u, dr, dz, dp = q
    ur, uz, up = velocity = u[3:6]
    rho, temperature, grad_p, div = _pressure(q, r)
    temp = u[7:]
    split = p.two_temperature
    n = jnp.maximum(rho, 1e-12)
    diffusion = source_flux = flux
    if isinstance(flux, ProfileFlux):
        diffusion, source_flux = flux
    particles, heat = _heating(source_flux, p)
    br, bz, bp = magnetic
    rr, _, zz, _, _, pp = q2
    lap = dr / r + rr + zz + pp / r**2
    adv = ur * dr + uz * dz + up * dp / r
    jr, jz, jp = current_density(q, q2, r, grad_f, f)
    sr, sz, sp = (source if p.keep_current or p.bootstrap is not None else jnp.zeros_like(source)).T
    if p.eta_araz_simple:
        sr = jnp.zeros_like(sr)
        sz = jnp.zeros_like(sz)
    eta, _ = full_resistivity(temp[-1], n, p, p.eta)
    # The pinned VMS residual uses the stored current source directly in
    # the A3 equation, including the extra R outside the difference.
    ar = -(uz * bp - up * bz) + eta * (jr - sr)
    az = -(up * br - ur * bp) + eta * (jz - sz)
    a3 = r * (-(ur * bz - uz * br) + eta * (jp - sp))
    flow = velocity
    if is_active(p.tau_ic):
        grad = q[1:4, 6, None] * temp + rho * q[1:4, 7:]
        grad = grad.at[2].divide(r)
        if split is None:
            grad *= 0.5
        factor = p.tau_ic * p.profile.f0 / (n * (magnetic @ magnetic))
        flow = velocity + factor * jnp.cross(magnetic, grad[:, 0])
        parallel = factor * (magnetic @ grad[:, -1])
        if p.tau_ic_araz_on:
            ar -= br * parallel
            az -= bz * parallel
        a3 -= r * bp * parallel

    # JOREK's strong viscosity uses U/R in this residual.
    stress = velocity / r + rr[3:6] + zz[3:6] + pp[3:6] / r**2
    stress += jnp.array([-2 * dp[5] / r - ur / r**2, 0.0, 2 * dp[3] / r - up / r**2])
    mu = p.viscosity
    if p.viscosity_t_dependent:
        axis = p.profile.t0 if split is None else split.electron.t_0
        corrected = viscosity_temperature(temp[-1], jnp.maximum(temp[-1], 1e-12), p.modular)
        mu *= (corrected / axis) ** -1.5
    inertia = flow[0] * dr[3:6] + flow[1] * dz[3:6] + flow[2] * dp[3:6] / r
    inertia += flow[2] * jnp.array([-up, 0.0, ur]) / r
    mr, mz, mp = rho * inertia + grad_p - mu * stress + particles * velocity - neo_force
    diffusivity = p.d_perp
    if p.particle_diffusivity is not None:
        diffusivity = p.particle_diffusivity.evaluate(diffusion, diffusivity)
    mass = adv[6] + rho * div - diffusivity * lap[6]
    energy = rho * adv[7:] + temp * adv[6] + p.gamma * rho * temp * div - heat
    if split is None:
        conductivity = p.k_perp
        if p.heat_diffusivity is not None:
            conductivity = p.heat_diffusivity.evaluate(diffusion, conductivity)
        energy -= (p.gamma - 1) * 0.5 * (velocity @ velocity) * particles
    else:
        conductivity = jnp.array(
            [
                s.zk_perp if s.diffusivity is None else s.diffusivity.evaluate(diffusion, s.zk_perp)
                for s in (split.ion, split.electron)
            ]
        )
        exchange = electron_ion_exchange(n, *jnp.maximum(temp, 1e-12), split).heating
        energy += jnp.array([exchange, -exchange])
    energy -= conductivity * lap[7:]
    if is_active(p.eta_ohmic):
        ohmic, _ = full_resistivity(temp[-1], n, p, p.eta_ohmic, ohmic=True)
        # Each test receives the local current evaluated with its own F gradient.
        heat_j = (p.gamma - 1) * ohmic * (jr**2 + jz**2 + jp**2)
    else:
        heat_j = 0.0

    v, vr, vz = basis.T
    k = v / r
    gradient = vr * mr + vz * mz
    conv = ur * vr + uz * vz
    pressure = temperature * mass + rho * energy.sum() - rho * heat_j
    r_plain = rho * (mr * conv + mp * up * k) + (vr + k) * pressure
    z_plain = rho * mz * conv + vz * pressure
    p_plain = rho * (mp * conv - mr * up * k)
    r_phi = rho * mr * up * k
    z_phi = rho * mz * up * k
    p_phi = rho * mp * up * k + k * pressure
    plain = [
        a3 * (conv + ur * k),
        uz * vz * ar - uz * vr * az - up * vr / r * a3,
        ur * vr * az - ur * vz * ar - up * vz / r * a3,
        r_plain,
        z_plain,
        br * r_plain + bz * z_plain + bp * p_plain,
        rho * gradient + conv * mass,
    ]
    phi = [
        -v * (ur * ar + uz * az),
        up * k * ar,
        up * k * az,
        r_phi,
        z_phi,
        br * r_phi + bz * z_phi + bp * p_phi,
        k * (rho * mp + up * mass),
    ]
    for i, t in enumerate(temp):
        transport = t * mass + rho * (energy[i] - (heat_j if i == len(temp) - 1 else 0))
        plain.append(p.gamma * rho * t * gradient + conv * transport)
        phi.append(k * (p.gamma * rho * t * mp + up * transport))
    return (
        -scale
        * jnp.asarray(p.stabilization.vms)
        * jnp.stack((jnp.stack(plain, axis=-1), jnp.stack(phi, axis=-1)))
    )
