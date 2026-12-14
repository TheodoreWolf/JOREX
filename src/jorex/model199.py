"""Local reduced-MHD weak form for cubic JOREK model 199 elements.

This implements direct toroidal quadrature with axisymmetric geometry and
visco_num = 0. There are no boundary terms or global constraints here.
The field order is psi, u, zj, w, rho, T. The integration measure follows
models/model199/mod_elt_matrix.f90, including the *sum* over toroidal planes.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .elements import cubic_basis, fourier_basis, gauss4
from .interpolation import interpolate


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


class Profiles(NamedTuple):
    """Frozen sources and local temperature slopes, on the same grid as Parameters."""

    current: float = 0.0
    particles: float = 0.0
    heat: float = 0.0
    deta_dT: float = 0.0
    dvisco_dT: float = 0.0
    deta_ohmic_dT: float = 0.0


_ZERO_PROFILES = Profiles()


def _quadrature(x, size, n_tor, n_plane, n_period):
    """Test functions and geometry, flattened in (s, t, plane) order."""
    if x.shape != (4, 4, 2) or size.shape != (4, 4):
        raise ValueError("Expected x (4, 4, 2) and size (4, 4)")
    if n_plane < n_tor or n_period < 1:
        raise ValueError("Require n_plane >= n_tor and n_period >= 1")
    points, weights = gauss4()
    h = jax.vmap(cubic_basis)(jnp.repeat(points, 4), jnp.tile(points, 4))
    rz = jax.vmap(lambda b: interpolate(x[:, None], size, b)[:3, 0])(h)
    phi = 2 * jnp.pi * jnp.arange(n_plane) / n_plane / n_period
    fourier = jax.vmap(lambda p: fourier_basis(p, n_tor, n_period))(phi)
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

    Work in four test channels instead of looping over 48 test functions.
    The local tangent is only (4,6,4,6), independent of the number of modes.
    """
    (radius, _), (rs, zs), (rt, zt) = rz
    jac = rs * zt - rt * zs

    def gradient(ds, dt):
        return (zt * ds - zs * dt) / jac, (rs * dt - rt * ds) / jac

    v, vs, vt, vp = jnp.eye(4, dtype=jnp.float64)
    vr, vz = gradient(vs, vt)
    # Fortran takes the absolute values of the background rho and T only.
    # The trial variations and spatial derivatives keep their original signs.
    base = state.at[0, 4:].set(jnp.abs(state[0, 4:]))
    value, ds, dt, dp = base + change
    dr, dz = gradient(ds, dt)
    psi, u, j, w, rho, temp = range(6)
    r2 = radius**2
    rho_hat = r2 * value[rho]
    rho_hat_r = 2 * radius * value[rho] + r2 * dr[rho]
    rho_hat_z = r2 * dz[rho]
    ps = ds[rho] * value[temp] + value[rho] * ds[temp]
    pt = dt[rho] * value[temp] + value[rho] * dt[temp]
    b2 = (p.f0**2 + dr[psi] ** 2 + dz[psi] ** 2) / r2
    eta = p.eta + profiles.deta_dT * change[0, temp]
    viscosity = p.visco + profiles.dvisco_dT * change[0, temp]
    ohmic = p.eta_ohmic + profiles.deta_ohmic_dT * change[0, temp]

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

    def mass(increment):
        # JOREK freezes density in the momentum time derivative.
        ur, uz = gradient(increment[1, u], increment[2, u])
        zero = jnp.zeros_like(v)
        return jac * jnp.stack(
            (
                v * increment[0, psi] / radius,
                -(radius**3) * base[0, rho] * (vr * ur + vz * uz),
                zero,
                zero,
                v * radius * increment[0, rho],
                v * radius * increment[0, temp],
            ),
            axis=-1,
        )

    # Poloidal brackets are already multiplied by the signed mapping Jacobian.
    induction = (
        v * eta * (value[j] - profiles.current) / radius * jac
        + v * bracket(psi, u)
        - v * p.f0 / radius * dp[u] * jac
        + p.eta_num * dot_grad(j) * jac
    )
    speed2 = r2 * (dr[u] ** 2 + dz[u] ** 2)
    momentum = (
        -0.5 * speed2 * (vr * rho_hat_z - vz * rho_hat_r) * jac
        - rho_hat * r2 * value[w] * (vs * dt[u] - vt * ds[u])
        + v * bracket(psi, j)
        - viscosity * radius * dot_grad(w) * jac
        - v * p.f0 / radius * dp[j] * jac
        + r2 * (vs * pt - vt * ps)
    )
    current = -(dot_grad(psi) + v * value[j]) / radius * jac
    vorticity = -(dot_grad(u) + v * value[w]) * radius * jac
    density = (
        v * radius * profiles.particles * jac
        + v * r2 * bracket(rho, u)
        + 2 * v * radius * value[rho] * dz[u] * jac
        - transport(rho, p.d_par, p.d_perp) * jac
    )
    gm1 = 5.0 / 3.0 - 1.0
    temperature = (
        v * radius * profiles.heat * jac
        + v * r2 * bracket(temp, u)
        + 2 * gm1 * v * radius * value[temp] * dz[u] * jac
        - transport(temp, p.zk_par, p.zk_perp) * jac
        + v * gm1 * ohmic * (value[j] / radius) ** 2 * radius * jac
    )
    forcing = jnp.stack((induction, momentum, current, vorticity, density, temperature), axis=-1)
    zeta = p.zeta * 2 * p.dt / (p.dt + p.dt_prev)
    # The two elliptic constraints do not use the time integration factors.
    evolution = jnp.array([True, True, False, False, True, True])
    rhs = jnp.where(evolution, p.dt, 1.0) * forcing + zeta * mass(previous * p.dt / p.dt_prev)
    lhs = (1 + zeta) * mass(change) - jnp.where(evolution, p.theta * p.dt, 1.0) * forcing
    return lhs, rhs


def _element(values, deltas, x, size, params, profiles, n_plane, n_period, *, linearize):
    if values.ndim != 4 or values.shape[0] != 4 or values.shape[2:] != (4, 6):
        raise ValueError("Expected values (4, harmonics, 4, 6)")
    if deltas.shape != values.shape:
        raise ValueError("deltas must have the same shape as values")
    if values.dtype != jnp.float64 or deltas.dtype != jnp.float64:
        raise TypeError("Model 199 requires float64 coefficients")
    n_tor = values.shape[1]
    test, rz, weights = _quadrature(x, size, n_tor, n_plane, n_period)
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


def element_system(
    values, deltas, x, size, params, profiles=_ZERO_PROFILES, *, n_plane=4, n_period=1
):
    """Assemble (ELM, RHS) for one element, with static plane count and period.

    Gather values and deltas as (vertex, harmonic, degree, field), x as
    (vertex, degree, R/Z), and size as (vertex, degree). Geometry must be
    regular at all quadrature points. Both time steps must be positive.
    """
    return _element(values, deltas, x, size, params, profiles, n_plane, n_period, linearize=True)


def element_rhs(values, deltas, x, size, params, profiles=_ZERO_PROFILES, *, n_plane=4, n_period=1):
    """Same quadrature as element_system without forming the local tangent."""
    return _element(values, deltas, x, size, params, profiles, n_plane, n_period, linearize=False)
