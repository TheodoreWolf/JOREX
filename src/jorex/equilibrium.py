"""Flux normalization on unrefined, fixed-boundary bicubic meshes."""

import jax
import jax.numpy as jnp
import numpy as np

from .elements import cubic_basis, gauss4
from .restart import Restart


def _stationary_point(psi, start):
    """Clipped Newton solve for the zero of (psi_s, psi_t) in one element."""

    def step(_, carry):
        point, done, best_point, best_error = carry
        basis = cubic_basis(*point)
        _, ds, dt, st, ss, tt = jnp.einsum("cvd,vd->c", basis, psi)
        det = tt * ss - st * st
        change = jnp.array([st * dt - tt * ds, st * ds - ss * dt])
        change = jnp.where(det == 0, -jnp.array([ds, dt]), change / jnp.where(det == 0, 1, det))
        # Match solvers/mnewtax.f90: check the residual before the update,
        # and the original step length after updating with the bounded step.
        error = jnp.abs(ds) + jnp.abs(dt)
        done = done | (error <= 1e-16)
        trial = jnp.clip(point + jnp.clip(change, -0.25, 0.25), 0, 1)
        point = jnp.where(done, point, trial)
        # mnewtax keeps the bounded update corresponding to the smallest
        # pre-update residual, even if the root straddles an element edge.
        best_point = jnp.where(error < best_error, point, best_point)
        return (
            point,
            done | (jnp.abs(change).sum() <= 1e-8),
            best_point,
            jnp.minimum(error, best_error),
        )

    point, converged, best_point, _ = jax.lax.fori_loop(0, 20, step, (start, False, start, jnp.inf))
    point = jnp.where(converged, point, best_point)
    return jnp.sum(cubic_basis(*point)[0] * psi), converged, point


def _axis_location(psi, rz):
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
    flux, converged, roots = jax.vmap(_stationary_point)(psi, starts)
    scores = jnp.where(converged, norm.min(axis=1), jnp.inf)
    # As in find_axis.f90, if every attempt failed, recover the best
    # iterate from the element with the smallest initial physical gradient.
    # The caller must still check finite geometry and a positive flux span.
    best = jnp.where(jnp.isfinite(scores.min()), jnp.argmin(scores), jnp.argmin(norm.min(axis=1)))
    return jnp.where(jnp.isfinite(norm.min()), flux[best], jnp.nan), best, roots[best]


def _axis_flux(psi, rz):
    return _axis_location(psi, rz)[0]


_TANGENT = np.array([1, 2, 1, 2], dtype=np.int32)


def limiter_edges(state: Restart) -> np.ndarray:
    """Select marked exterior edges, excluding interior edges between wall nodes.

    The edge from vertex i to i+1 is tangent to s for i=0,2 and t for
    i=1,3. The corresponding boundary flag must be set at both ends.
    """
    a = np.asarray(state.vertex, dtype=np.int64)
    b = np.roll(a, -1, axis=1)
    if not np.isin(state.boundary, (0, 1, 2, 3)).all():
        raise ValueError("Unsupported boundary marker")
    keys = np.minimum(a, b) * len(state.x) + np.maximum(a, b)
    _, ids, counts = np.unique(keys.ravel(), return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("More than two elements share an edge")
    exterior = counts[ids].reshape(a.shape) == 1
    return exterior & ((state.boundary[a] & state.boundary[b] & _TANGENT) != 0)


def _boundary_candidates(psi, boundary):
    """Minimum on marked cubic edges, including extrema between vertices."""
    if boundary.dtype == jnp.bool_:
        is_outer = boundary
    else:
        # Local, single-element evaluations may pass vertex markers.
        is_outer = (boundary & jnp.roll(boundary, -1, axis=1) & _TANGENT) != 0
    # size already orients the two tangent offsets into each edge.
    left = psi[:, :, 0]
    right = jnp.roll(left, -1, axis=1)
    i = jnp.arange(4)
    u, v = psi[:, i, _TANGENT], psi[:, (i + 1) % 4, _TANGENT]
    a = 2.0 * (left - right) + 3.0 * (u - v)
    b = 3.0 * (right - left + v - 2.0 * u)
    c = 3.0 * u
    a3 = 3.0 * a
    disc = b * b - a3 * c
    # Double-where keeps d/dx sqrt(x) finite when disc <= 0 (e.g. flat boundary).
    pos_disc = disc > 0.0
    sqrt_d = jnp.where(pos_disc, jnp.sqrt(jnp.where(pos_disc, disc, 1.0)), 0.0)
    q = -(b + jnp.where(b >= 0.0, sqrt_d, -sqrt_d))
    t1 = q / jnp.where(a3 == 0.0, 1.0, a3)
    t2 = c / jnp.where(q == 0.0, 1.0, q)
    p1 = ((a * t1 + b) * t1 + c) * t1 + left
    p2 = ((a * t2 + b) * t2 + c) * t2 + left
    ok = is_outer & (disc >= 0.0)
    cand0 = jnp.where(is_outer, jnp.minimum(left, right), jnp.inf)
    cand1 = jnp.where(ok & (a3 != 0.0) & (t1 > 0.0) & (t1 < 1.0), p1, jnp.inf)
    cand2 = jnp.where(ok & (q != 0.0) & (t2 > 0.0) & (t2 < 1.0), p2, jnp.inf)
    return (cand0, cand1, cand2), (left > right, t1, t2), jnp.any(is_outer)


def _boundary_flux_device(psi, boundary):
    (a, b, c), _, active = _boundary_candidates(psi, boundary)
    return jnp.min(jnp.minimum(a, jnp.minimum(b, c))), active


@jax.jit
def _flux_locations(psi, rz, edges):
    """Flux and physical coordinates at the magnetic axis and limiter contact."""
    axis, cell, uv = _axis_location(psi, rz)
    axis_rz = jnp.einsum("vd,vdj->j", cubic_basis(*uv)[0], rz[cell])
    values, positions, _ = _boundary_candidates(psi, edges)
    values = jnp.stack(values)
    k, cell, side = jnp.unravel_index(jnp.argmin(values), values.shape)
    p = jnp.stack(positions)[k, cell, side]
    s = jnp.array([p, 1.0, 1.0 - p, 0.0])[side]
    t = jnp.array([0.0, p, 1.0, 1.0 - p])[side]
    bnd_rz = jnp.einsum("vd,vdj->j", cubic_basis(s, t)[0], rz[cell])
    return jnp.array([axis, *axis_rz, values[k, cell, side], *bnd_rz])


def _boundary_flux(psi, boundary):
    """Minimize the cubic on marked edges, including extrema between nodes."""
    minimum, has_outer = jax.device_get(_jit_boundary_flux(jnp.asarray(psi), jnp.asarray(boundary)))
    if not bool(has_outer):
        raise ValueError("Expected at least one marked exterior boundary edge")
    return float(minimum)


def _circular_fluxes_device(values, x, vertex, size, boundary):
    psi = values[vertex, 0, :, 0] * size
    rz = x[vertex] * size[..., None]
    edges = boundary[vertex] if boundary.ndim == 1 else boundary
    bound, has_outer = _boundary_flux_device(psi, edges)
    axis = _axis_flux(psi, rz)
    return axis, bound, has_outer


_jit_boundary_flux = jax.jit(_boundary_flux_device)
_jit_circular_fluxes = jax.jit(_circular_fluxes_device)


def fixed_boundary_fluxes(state: Restart) -> tuple[float, float]:
    """Find (psi_axis, psi_bnd) from the present n=0 field.

    This assumes a minimum on the magnetic axis and an outer limiter without
    X-points or private flux regions. The stored diagnostic histories lag the
    restart by one step and cannot supply the fluxes for the next assembly.
    """
    axis, boundary, has_outer = jax.device_get(
        _jit_circular_fluxes(state.values, state.x, state.vertex, state.size, limiter_edges(state))
    )
    if not bool(has_outer):
        raise ValueError("Expected at least one marked exterior boundary edge")
    axis_val, bound_val = float(axis), float(boundary)
    if not np.isfinite(axis_val) or not axis_val < bound_val:
        raise ValueError("Could not locate a magnetic axis below the boundary flux")
    return axis_val, bound_val


# Backwards-compatible name used by existing circular cases.
circular_fluxes = fixed_boundary_fluxes
