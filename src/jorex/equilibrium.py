"""Assembly-time flux normalization for the circular model 199 restart."""

import jax
import jax.numpy as jnp
import numpy as np

from .elements import cubic_basis, gauss4
from .restart import Restart


def _stationary_point(psi, start):
    """Clipped Newton solve for the zero of (psi_s, psi_t) in one element."""

    def step(_, carry):
        point, done = carry
        basis = cubic_basis(*point)
        _, ds, dt, st, ss, tt = jnp.einsum("cvd,vd->c", basis, psi)
        det = tt * ss - st * st
        change = jnp.array([st * dt - tt * ds, st * ds - ss * dt])
        change = jnp.where(det == 0, -jnp.array([ds, dt]), change / jnp.where(det == 0, 1, det))
        # Match solvers/mnewtax.f90: check the residual before the update,
        # and the original step length after updating with the bounded step.
        done = done | (jnp.abs(ds) + jnp.abs(dt) <= 1e-16)
        trial = jnp.clip(point + jnp.clip(change, -0.25, 0.25), 0, 1)
        return jnp.where(done, point, trial), done | (jnp.abs(change).sum() <= 1e-8)

    point, converged = jax.lax.fori_loop(0, 20, step, (start, False))
    return jnp.sum(cubic_basis(*point)[0] * psi), converged


def _axis_flux(psi, rz):
    # diagnostics/find_axis.f90 ranks elements by the smallest physical
    # gradient at a Gauss point. The search radius covers this entire mesh.
    q, _ = gauss4()
    points = jnp.stack((jnp.tile(q, 4), jnp.repeat(q, 4)), axis=1)
    basis = jax.vmap(cubic_basis)(*points.T)[:, 1:3]
    ds, dt = jnp.einsum("qcvd,evd->ceq", basis, psi)
    (rs, zs), (rt, zt) = jnp.einsum("qcvd,evdf->cfeq", basis, rz)
    jac = rs * zt - rt * zs
    norm = jnp.hypot(ds * zt - dt * zs, dt * rs - ds * rt) / jnp.abs(jac)
    # Try the best point from each element in parallel. Keep the first
    # successful element in gradient order, even if other roots have lower psi.
    starts = points[jnp.argmin(norm, axis=1)]
    flux, converged = jax.vmap(_stationary_point)(psi, starts)
    scores = jnp.where(converged, norm.min(axis=1), jnp.inf)
    return jnp.where(jnp.isfinite(scores.min()), flux[jnp.argmin(scores)], jnp.nan)


def _boundary_flux_device(psi, boundary):
    """Vectorized minimum of the cubic on outer edges (s=1), including extrema between nodes."""
    is_outer = (boundary[:, 1] == 2) & (boundary[:, 2] == 2)
    # The two tangent coefficients are offsets *into* the edge.
    left, right = psi[:, 1, 0], psi[:, 2, 0]
    u, v = psi[:, 1, 2], psi[:, 2, 2]
    a = 2.0 * (left - right) + 3.0 * (u - v)
    b = 3.0 * (right - left + v - 2.0 * u)
    c = 3.0 * u
    a3 = 3.0 * a
    disc = b * b - a3 * c
    sqrt_d = jnp.sqrt(jnp.maximum(disc, 0.0))
    q = -(b + jnp.where(b >= 0.0, sqrt_d, -sqrt_d))
    t1 = q / jnp.where(a3 == 0.0, 1.0, a3)
    t2 = c / jnp.where(q == 0.0, 1.0, q)
    p1 = ((a * t1 + b) * t1 + c) * t1 + left
    p2 = ((a * t2 + b) * t2 + c) * t2 + left
    ok = is_outer & (disc >= 0.0)
    cand0 = jnp.where(is_outer, jnp.minimum(left, right), jnp.inf)
    cand1 = jnp.where(ok & (a3 != 0.0) & (t1 > 0.0) & (t1 < 1.0), p1, jnp.inf)
    cand2 = jnp.where(ok & (q != 0.0) & (t2 > 0.0) & (t2 < 1.0), p2, jnp.inf)
    minimum = jnp.min(jnp.minimum(cand0, jnp.minimum(cand1, cand2)))
    return minimum, jnp.any(is_outer)


def _boundary_flux(psi, boundary):
    """Minimize the cubic on outer edges (s=1), including extrema between nodes."""
    minimum, has_outer = _jit_boundary_flux(jnp.asarray(psi), jnp.asarray(boundary))
    if not bool(has_outer):
        raise ValueError("Expected a circular mesh with boundary 2 on s=1")
    return float(minimum)


def _circular_fluxes_device(values, x, vertex, size, boundary):
    psi = values[vertex, 0, :, 0] * size
    rz = x[vertex] * size[..., None]
    bound, has_outer = _boundary_flux_device(psi, boundary[vertex])
    axis = _axis_flux(psi, rz)
    return axis, bound, has_outer


_jit_boundary_flux = jax.jit(_boundary_flux_device)
_jit_circular_fluxes = jax.jit(_circular_fluxes_device)


def circular_fluxes(state: Restart) -> tuple[float, float]:
    """Find (psi_axis, psi_bnd) from the present n=0 field of tear_circ_199.

    This assumes a minimum on the magnetic axis and an outer limiter without
    X-points or private flux regions. The stored diagnostic histories lag the
    restart by one step and cannot supply the fluxes for the next assembly.
    """
    axis, boundary, has_outer = _jit_circular_fluxes(
        state.values, state.x, state.vertex, state.size, state.boundary
    )
    if not bool(has_outer):
        raise ValueError("Expected a circular mesh with boundary 2 on s=1")
    axis_val, bound_val = float(axis), float(boundary)
    if not np.isfinite(axis_val) or not axis_val < bound_val:
        raise ValueError("Could not locate a magnetic axis below the boundary flux")
    return axis_val, bound_val
