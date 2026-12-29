"""Single-temperature stellarator reduced MHD in JOREK's (R, Z, phi) frame.

Weak coefficients multiply the value, three physical gradient components
and cylindrical Laplacian of the test function. The unknowns, in order, are
Psi, Phi, zj, w, rho, T and optionally vpar. See model183/mod_equations.f90.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class StellaratorPhysics(NamedTuple):
    gamma: float = 5 / 3
    eta: float = 0.0
    eta_ohmic: float = 0.0
    visco: float = 0.0
    d_perp: float = 0.0
    d_par: float = 0.0
    k_perp: float = 0.0
    k_par: float = 0.0
    visco_par: float = 0.0
    visco_par_par: float = 0.0
    eta_num: float = 0.0
    visco_num: float = 0.0
    visco_par_num: float = 0.0
    k_perp_num: float = 0.0


def _terms(value, gradient, lap=0.0):
    return jnp.concatenate((jnp.atleast_1d(value), gradient, jnp.atleast_1d(lap)))


def _fields(q, vacuum):
    b2 = vacuum @ vacuum
    magnetic = vacuum + jnp.cross(q[1:4, 0], vacuum)
    return b2, magnetic, magnetic @ magnetic


def forces(q, vacuum, grad_b2, equilibrium, physics):
    """Model 183 RHS per unit volume and time, including the two algebraic rows.

    equilibrium holds the rho and T jets subtracted in the transport terms.
    The vacuum field is grad(chi), grad_b2 is grad(|grad(chi)|²).
    """
    p = physics
    b2, magnetic, total2 = _fields(q, vacuum)
    _, _, j, w, rho, temp = q[0, :6]
    gpsi, gphi, gj, gw, grho, gt = q[1:4, :6].T
    if q.shape[1] == 7:
        vpar, gvpar = q[0, 6], q[1:4, 6]
    else:
        vpar, gvpar = 0.0, jnp.zeros_like(vacuum)

    def perp(g):
        return g - vacuum * (vacuum @ g / b2)

    def transport(g, perpendicular, parallel):
        return perpendicular * g + (parallel - perpendicular) * magnetic * (magnetic @ g / total2)

    exb = jnp.cross(gphi, vacuum) / b2
    div_v = magnetic @ gvpar - exb @ grad_b2 / b2
    velocity = exb + vpar * magnetic
    div_rhov = velocity @ grho + rho * div_v
    gp = temp * grho + rho * gt
    grad_ratio = (grho - rho * grad_b2 / b2) / b2
    # The sign of the Phi row includes the integration by parts on inertia.
    induction = _terms(magnetic @ gphi / b2 + p.eta * j, p.eta_num * perp(gj))
    momentum = _terms(
        magnetic @ gj,
        0.5 * (exb @ exb) * jnp.cross(grad_ratio, vacuum)
        + rho * w * exb / b2
        + div_rhov * perp(gphi) / b2
        - p.visco * perp(gw)
        - jnp.cross(gp, vacuum) / b2,
        -p.visco_num * q[4, 3],
    )
    current = _terms(-b2 * j, -b2 * perp(gpsi))
    vorticity = _terms(-w, -perp(gphi))
    diff = q[:, 4:6] - equilibrium
    particles = transport(diff[1:4, 0], p.d_perp, p.d_par)
    heat = transport(diff[1:4, 1], p.k_perp, p.k_par)
    density = _terms(-div_rhov, -particles)
    pressure = _terms(
        -velocity @ gp - p.gamma * rho * temp * div_v + (p.gamma - 1) * p.eta_ohmic * b2 * j * j,
        -heat - temp * particles,
        -p.k_perp_num * diff[4, 1],
    )
    result = (induction, momentum, current, vorticity, density, pressure)
    if q.shape[1] == 7:
        kinetic = 0.5 * vpar**2 * total2
        parallel = _terms(
            kinetic * (magnetic @ grho) - div_rhov * vpar * total2 - magnetic @ gp,
            kinetic * rho * magnetic - transport(gvpar, p.visco_par, p.visco_par_par),
            -p.visco_par_num * q[4, 6],
        )
        result += (parallel,)
    return jnp.stack(result, axis=1)


def inertia(q, dq, vacuum):
    """Time derivative terms, linear in the increment with starting-state inertia."""
    b2, magnetic, total2 = _fields(q, vacuum)
    rho, temp = q[0, 4:6]
    drho = dq[0, 4]
    v = -(rho * dq[1:4, 1] + drho * q[1:4, 1]) / b2
    out = jnp.zeros_like(q).at[1:4, 1].set(v - vacuum * (vacuum @ v / b2))
    terms = (dq[0, 0], 0.0, 0.0, 0.0, drho, rho * dq[0, 5] + temp * drho)
    if q.shape[1] == 7:
        db = jnp.cross(dq[1:4, 0], vacuum)
        terms += (total2 * (rho * dq[0, 6] + drho * q[0, 6]) + rho * q[0, 6] * (magnetic @ db),)
    return out.at[0].set(jnp.stack(terms))


def point_system(q, history, vacuum, grad_b2, equilibrium, physics, dt, theta, zeta):
    """Linearized increment system at one Gauss point, including Gear history."""
    scale = jnp.where((jnp.arange(q.shape[1]) // 2) == 1, 1.0, dt)

    def residual(change):
        f = forces(q + change, vacuum, grad_b2, equilibrium, physics)
        return (1 + zeta) * inertia(q, change, vacuum) - theta * scale * f, f

    matrix, f = jax.jacfwd(residual, has_aux=True)(jnp.zeros_like(q))
    return matrix, scale * f + zeta * inertia(q, history, vacuum)


point_systems = jax.jit(jax.vmap(point_system, in_axes=(0, 0, 0, 0, 0, None, None, None, None)))
