"""Flux normalization on fixed-boundary bicubic meshes."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .elements import cubic_basis, gauss4
from .layout import StateGeometryError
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


def _axis_location(psi, rz, bound=None):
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
    if bound is not None:
        # After subdivision, a stationary limiter corner can rank ahead
        # of the axis. Keep the first converged root below the wall flux.
        interior = jnp.where(flux < bound, scores, jnp.inf)
        scores = jnp.where(jnp.isfinite(interior.min()), interior, scores)
    # As in find_axis.f90, if every attempt failed, recover the best
    # iterate from the element with the smallest initial physical gradient.
    # The caller must still check finite geometry and a positive flux span.
    best = jnp.where(jnp.isfinite(scores.min()), jnp.argmin(scores), jnp.argmin(norm.min(axis=1)))
    return jnp.where(jnp.isfinite(norm.min()), flux[best], jnp.nan), best, roots[best]


def _axis_flux(psi, rz, bound=None):
    return _axis_location(psi, rz, bound)[0]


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
    if isinstance(state, Restart) and state.refinement is not None:
        # A split interface also has one incidence per edge. The midpoint
        # is unmarked, but both endpoints of the long side can be on walls.
        split = [u * len(state.x) + v for u, v, _ in state.refinement.hanging]
        exterior &= ~np.isin(keys, split)
    return exterior & ((state.boundary[a] & state.boundary[b] & _TANGENT) != 0)


def flux_search(state: Restart) -> np.ndarray:
    """Static search data for limiter contact or diverted critical points.

    On a diverted grid the physical wall includes private flux, whose
    minimum is *below* the separatrix. Identify sectors incident on the
    collapsed axis or an X-point by their tied value degrees of freedom.
    The latter have four frames, with no collapsed edge.
    """
    wall = limiter_edges(state)
    if state.regions is None:
        return wall
    if not np.array_equal(wall, state.boundary_regions != 0):
        raise ValueError("Inconsistent physical boundary regions")
    values = state.index[:, 0]
    tied = np.bincount(values)[values] > 1
    corners = values[state.vertex]
    collapsed = corners == np.roll(corners, -1, axis=1)
    axis = np.isin(corners, corners[collapsed])
    saddle = tied[state.vertex] & ~axis
    if not np.any(axis) or not np.any(saddle):
        raise ValueError("Expected a collapsed magnetic axis and shared X-point vertices")
    # (element, corner, group) seeds. Group zero identifies the axis,
    # and all eight sectors at each X-point share a positive group ID.
    cell, corner = np.where(collapsed | saddle)
    groups = np.unique(corners[saddle])
    if len(groups) > 2:
        raise ValueError("Expected a single- or double-null mesh")
    group = np.where(saddle[cell, corner], 1 + np.searchsorted(groups, corners[cell, corner]), 0)
    return np.column_stack((cell, corner, group)).astype(np.int32)


def _seam_candidates(psi, rz, corner):
    """Find 1D stationary points on the two edges incident on each corner.

    Four cubic frames meet at an X-point with C0 continuity across radial
    seams. When a perturbation moves the saddle onto a seam crease, 2D Newton
    clips against the edge; checking the 1D quadratic roots of the tangential
    derivative recovers the saddle location and flux along the seam.
    """
    uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])[corner]
    u0, v0 = uv[:, 0], uv[:, 1]

    def roots_1d(y0, y1, d0, d1):
        a = 2.0 * (y0 - y1) + d0 + d1
        b = 3.0 * (y1 - y0) - 2.0 * d0 - d1
        c = d0
        a3 = 3.0 * a
        disc = b * b - a3 * c
        pos = disc > 0.0
        sq = jnp.where(pos, jnp.sqrt(jnp.where(pos, disc, 1.0)), 0.0)
        q = -(b + jnp.where(b >= 0.0, sq, -sq))
        r1 = q / jnp.where(a3 == 0.0, 1.0, a3)
        r2 = c / jnp.where(q == 0.0, 1.0, q)
        ok1 = pos & (a3 != 0.0) & (r1 > 0.0) & (r1 < 1.0)
        ok2 = pos & (q != 0.0) & (r2 > 0.0) & (r2 < 1.0)
        return jnp.stack((r1, r2), axis=-1), jnp.stack((ok1, ok2), axis=-1)

    b_s0 = jax.vmap(cubic_basis)(jnp.zeros_like(v0), v0)
    b_s1 = jax.vmap(cubic_basis)(jnp.ones_like(v0), v0)
    sr, sok = roots_1d(
        jnp.einsum("nvd,nvd->n", b_s0[:, 0], psi),
        jnp.einsum("nvd,nvd->n", b_s1[:, 0], psi),
        jnp.einsum("nvd,nvd->n", b_s0[:, 1], psi),
        jnp.einsum("nvd,nvd->n", b_s1[:, 1], psi),
    )
    b_t0 = jax.vmap(cubic_basis)(u0, jnp.zeros_like(u0))
    b_t1 = jax.vmap(cubic_basis)(u0, jnp.ones_like(u0))
    tr, tok = roots_1d(
        jnp.einsum("nvd,nvd->n", b_t0[:, 0], psi),
        jnp.einsum("nvd,nvd->n", b_t1[:, 0], psi),
        jnp.einsum("nvd,nvd->n", b_t0[:, 2], psi),
        jnp.einsum("nvd,nvd->n", b_t1[:, 2], psi),
    )
    pts = jnp.concatenate(
        (
            jnp.stack((sr, jnp.broadcast_to(v0[:, None], sr.shape)), axis=-1),
            jnp.stack((jnp.broadcast_to(u0[:, None], tr.shape), tr), axis=-1),
        ),
        axis=1,
    )
    valid = jnp.concatenate((sok, tok), axis=1)
    pts_safe = jnp.clip(pts, 0.0, 1.0)
    bas = jax.vmap(jax.vmap(cubic_basis))(pts_safe[..., 0], pts_safe[..., 1])
    val, ds, dt, st, ss, tt = jnp.einsum("nkcvd,nvd->cnk", bas, psi)
    det = ss * tt - st * st
    is_s = jnp.array([True, True, False, False])[None, :]
    d_in = jnp.where(
        is_s,
        dt * jnp.where(v0 == 0.0, 1.0, -1.0)[:, None],
        ds * jnp.where(u0 == 0.0, 1.0, -1.0)[:, None],
    )
    d2_t = jnp.where(is_s, ss, tt)
    rs, zs = jnp.einsum("nkvd,nvdj->jnk", bas[:, :, 1], rz)
    rt, zt = jnp.einsum("nkvd,nvdj->jnk", bas[:, :, 2], rz)
    jac = rs * zt - rt * zs
    safe_jac = jnp.where(jac != 0.0, jac, 1.0)
    pr = (ds * zt - dt * zs) / safe_jac
    pz = (dt * rs - ds * rt) / safe_jac
    cand_ok = valid & (jac > 0.0) & (det < 0.0) & (d_in * d2_t <= 0.0)
    score = jnp.where(cand_ok, pr * pr + pz * pz, jnp.inf)
    best = jnp.argmin(score, axis=1)
    idx = jnp.arange(len(corner))
    return val[idx, best], pts_safe[idx, best], cand_ok[idx, best], score[idx, best]


def _diverted_locations(psi, rz, seeds, *, include_saddles=False):
    """Refine critical points in their incident patches on the evolving grid.

    The active separatrix is the lower of the two saddle fluxes if the
    double null becomes unbalanced. When a displaced saddle falls on a C0
    sector seam where 2D Newton clips against the edge, fall back to the
    incident-edge 1D saddle root before retaining the shared vertex value.
    """
    cell, corner, group = seeds.T
    saddle = group > 0
    uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])[corner]
    start = jnp.where(saddle[:, None], uv, jnp.array([0.1, 0.5]))
    flux, converged, point = jax.vmap(_stationary_point)(psi[cell], start)
    basis = jax.vmap(cubic_basis)(*point.T)
    _, ds, dt, st, ss, tt = jnp.einsum("ncvd,nvd->cn", basis, psi[cell])
    det = ss * tt - st * st
    ok = converged & jnp.where(saddle, det < 0, (det > 0) & (ss > 0))
    ok &= jnp.abs(ds) + jnp.abs(dt) < 1e-10
    # A polar axis has a singular chart, and hence a singular Hessian,
    # at s=0. Compare possible interior minima with the collapsed edge.
    vertex = psi[cell, corner, 0]
    located = jnp.zeros(3, dtype=bool).at[group].max(ok)
    seam_val, seam_pt, seam_ok, seam_score = _seam_candidates(psi[cell], rz[cell], corner)
    seam_ok = saddle & seam_ok & ~located[group]
    seam_located = jnp.zeros(3, dtype=bool).at[group].max(seam_ok)
    best_score = jnp.full(3, jnp.inf).at[group].min(jnp.where(seam_ok, seam_score, jnp.inf))
    seam_best = seam_ok & (seam_score <= best_score[group])
    use_root = ok & (saddle | (flux < vertex))
    use_seam = seam_best & ~ok
    position = jnp.where(use_root[:, None], point, jnp.where(use_seam[:, None], seam_pt, uv))
    value = jnp.where(use_root, flux, jnp.where(use_seam, seam_val, vertex))
    coords = jnp.einsum("nvd,nvdj->nj", jax.vmap(cubic_basis)(*position.T)[:, 0], rz[cell])
    axis = jnp.argmin(jnp.where(saddle, jnp.inf, value))
    # Exclude failed sector searches when another sector of the *same*
    # saddle found a root, even if that root is above the old vertex.
    candidate = saddle & (ok | seam_best | ~(located[group] | seam_located[group]))
    xpoint = jnp.argmin(jnp.where(candidate, value, jnp.inf))
    locations = jnp.array([value[axis], *coords[axis], value[xpoint], *coords[xpoint]])
    if not include_saddles:
        return locations

    # Group IDs depend on the global DOF numbering. Classify each saddle
    # by height relative to the axis, including the inactive second null.
    def side(lower):
        active = candidate & ((coords[:, 1] < coords[axis, 1]) == lower)
        i = jnp.argmin(jnp.where(active, value, jnp.inf))
        s = (value[i] - value[axis]) / (value[xpoint] - value[axis])
        return jnp.array([s, coords[i, 1], jnp.any(active)])

    return locations, jnp.stack((side(True), side(False)))


class ProfileFlux(NamedTuple):
    """Normalized flux coordinates for JOREK transport and sources."""

    diffusion: jax.Array
    source: jax.Array


def profile_flux(normalized, z, saddles):
    if saddles is None:
        return ProfileFlux(normalized, normalized)
    # equil_info.get_psi_n reflects each private region across its own
    # saddle. mod_sources instead reflects only below the lower null,
    # always around the active separatrix at normalized flux one.
    (sl, zl, lower), (su, zu, upper) = saddles
    below = (lower != 0) & (z < zl)
    above = (upper != 0) & (z > zu)
    s = jnp.where(below & (normalized < sl), 2 * sl - normalized, normalized)
    s = jnp.where(above & (s < su), 2 * su - s, s)
    source = jnp.where(below & (normalized < 1.0), 2.0 - normalized, normalized)
    return ProfileFlux(s, source)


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
    """Flux and coordinates at the axis and active X-point or limiter."""
    if edges.shape[1] == 3:
        return _diverted_locations(psi, rz, edges)
    values, positions, _ = _boundary_candidates(psi, edges)
    values = jnp.stack(values)
    axis, cell, uv = _axis_location(psi, rz, jnp.min(values))
    axis_rz = jnp.einsum("vd,vdj->j", cubic_basis(*uv)[0], rz[cell])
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
    if edges.shape[1] == 3:
        locations, saddles = _diverted_locations(psi, rz, edges, include_saddles=True)
        return locations[0], locations[3], jnp.array(True), saddles
    bound, has_outer = _boundary_flux_device(psi, edges)
    axis = _axis_flux(psi, rz, bound)
    return axis, bound, has_outer, None


_jit_boundary_flux = jax.jit(_boundary_flux_device)
_jit_circular_fluxes = jax.jit(_circular_fluxes_device)


def fixed_boundary_fluxes(state: Restart) -> tuple[float, float]:
    """Find (psi_axis, psi_bnd) from the present n=0 field.

    Use the active saddle for a diverted mesh and the limiter minimum
    otherwise. The stored diagnostic histories lag the restart by one step.
    """
    axis, boundary, _ = _profile_geometry(state)
    return axis, boundary


def _profile_geometry(state):
    axis, boundary, has_outer, saddles = jax.device_get(
        _jit_circular_fluxes(state.values, state.x, state.vertex, state.size, flux_search(state))
    )
    if not bool(has_outer):
        raise ValueError("Expected at least one marked exterior boundary edge")
    axis_val, bound_val = float(axis), float(boundary)
    if not np.isfinite(axis_val) or not axis_val < bound_val:
        raise StateGeometryError("Could not locate a magnetic axis below the boundary flux")
    return axis_val, bound_val, saddles
