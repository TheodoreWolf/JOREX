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


@jax.jit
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


def _boundary_flux(psi, boundary):
    """Minimize the cubic on outer edges (s=1), including extrema between nodes."""
    edges = psi[(boundary[:, 1] == 2) & (boundary[:, 2] == 2)]
    if len(edges) == 0:
        raise ValueError("Expected a circular mesh with boundary 2 on s=1")
    minimum = edges[:, 1:3, 0].min()
    for edge in edges:
        # The two tangent coefficients are offsets *into* the edge.
        left, right = edge[1:3, 0]
        u, v = edge[1:3, 2]
        a = 2 * (left - right) + 3 * (u - v)
        b = 3 * (right - left + v - 2 * u)
        c = 3 * u
        for root in np.roots([3 * a, 2 * b, c]):
            if root.imag == 0 and 0 < root.real < 1:
                t = root.real
                minimum = min(minimum, ((a * t + b) * t + c) * t + left)
    return minimum


def circular_fluxes(state: Restart) -> tuple[float, float]:
    """Find (psi_axis, psi_bnd) from the present n=0 field of tear_circ_199.

    This assumes a minimum on the magnetic axis and an outer limiter without
    X-points or private flux regions. The stored diagnostic histories lag the
    restart by one step and cannot supply the fluxes for the next assembly.
    """
    psi = state.values[state.vertex, 0, :, 0] * state.size
    rz = state.x[state.vertex] * state.size[..., None]
    boundary = _boundary_flux(psi, state.boundary[state.vertex])
    axis = float(_axis_flux(psi, rz))
    if not np.isfinite(axis) or not axis < boundary:
        raise ValueError("Could not locate a magnetic axis below the boundary flux")
    return axis, float(boundary)
