"""Sauter bootstrap current on closed surfaces in limiter and diverted plasmas."""

from dataclasses import dataclass
from functools import lru_cache, partial
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import cubic_basis, gauss4
from ..core.flux import _diverted_locations, _flux_locations, flux_search, profile_flux
from ..core.layout import StateGeometryError
from .transport import corr_neg_temp, vertical_taper

_REFINE_SEEDS = np.array(
    [
        [0.05, 0.05],
        [0.05, 0.5],
        [0.05, 0.95],
        [0.5, 0.05],
        [0.5, 0.5],
        [0.5, 0.95],
        [0.95, 0.05],
        [0.95, 0.5],
        [0.95, 0.95],
        [0.005, 0.5],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class Bootstrap:
    """Collisional bootstrap drive for a singly charged plasma.

    central_density is in units of 1e20 m^-3 for values below 1e17,
    and m^-3 otherwise. The cutoff is in normalized poloidal flux.
    jorek=True uses the reference quadrature, taper and inner q convention;
    on diverted meshes it relies on cutoff and profile_flux reflection rather
    than upstream's 5% geometric X-point distance mask.
    """

    central_density: float = 1.0
    cutoff: float = 0.9995
    n_theta: int = 64
    jorek: bool = False
    minor_radius: float | None = None

    def __post_init__(self):
        for key in ("central_density", "cutoff"):
            x = getattr(self, key)
            if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x <= 0:
                raise ValueError(f"Expected positive finite bootstrap {key}")
        if self.minor_radius is not None and (
            isinstance(self.minor_radius, bool)
            or not isinstance(self.minor_radius, Real)
            or not np.isfinite(self.minor_radius)
            or self.minor_radius <= 0
        ):
            raise ValueError("Expected a positive bootstrap minor radius")
        if self.cutoff > 1 or self.central_density < 1.0e-6:
            raise ValueError("Expected cutoff <= 1 and central_density >= 1e-6")
        if not isinstance(self.n_theta, Integral) or self.n_theta < 16:
            raise ValueError("Expected at least 16 angular samples for bootstrap")
        if not isinstance(self.jorek, bool):
            raise TypeError("Expected a boolean bootstrap replay switch")

    @property
    def density_unit(self):
        return self.central_density * (1.0e20 if self.central_density < 1.0e17 else 1.0)


def _radial_points(patches, origin, axis, width, levels, angles, saddles=None, *, refine_k=48):
    """Intersect geometric rays with bicubic contours on device.

    Rank nearby cells by the distance in the sqrt(psi_N) polar chart. Try
    adjacent cells simultaneously to handle a contour crossing an edge.
    On diverted meshes, fall back per failing ray to damped multi-start Newton
    with a larger candidate pool so rays near a displaced axis or moving X-point
    cannot get trapped in clipped limit cycles or private-flux branches.
    Differentiate the selected intersection implicitly via one final Newton
    correction, without retaining the discrete search in the reverse pass.
    """
    unit = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    rays = jnp.tile(unit, (len(levels), 1))
    goals = jnp.repeat(levels, len(angles))
    direction = jnp.stack([-rays[:, 1], rays[:, 0]], axis=1)

    # Keep the entire discrete search detached from AD. Only the final
    # unconstrained Newton step below differentiates wrt patches/origin/axis/width.
    patches_c = jax.lax.stop_gradient(patches)
    origin_c = jax.lax.stop_gradient(origin)
    axis_c = jax.lax.stop_gradient(axis)
    width_c = jax.lax.stop_gradient(width)
    saddles_c = None if saddles is None else jax.lax.stop_gradient(saddles)

    if saddles_c is None:
        rep = jnp.einsum("vd,evdi->ei", cubic_basis(0.5, 0.5)[0], patches_c)
        normalized = (rep[:, 2] - axis_c) / width_c
    else:
        # A moving saddle can put both branches in one cell. Seed Newton
        # towards the core-side corners, even across the original mesh seam.
        (_, zl, lower), (_, zu, upper) = saddles_c
        cz = patches_c[:, :, 0, 1]
        c_ok = ((lower == 0) | (cz >= zl - 1.0e-6)) & ((upper == 0) | (cz <= zu + 1.0e-6))
        in_zband = jnp.any(c_ok, axis=1)
        corners_uv = jnp.array([[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]])
        centroid = (c_ok @ corners_uv) / jnp.maximum(c_ok.sum(axis=1, keepdims=True), 1)
        core_uv = jnp.where(in_zband[:, None], centroid, 0.5)
        basis = jax.vmap(cubic_basis)(*core_uv.T)[:, 0]
        rep = jnp.einsum("evd,evdi->ei", basis, patches_c)
        normalized = profile_flux((rep[:, 2] - axis_c) / width_c, rep[:, 1], saddles_c).diffusion
    dr = rep[:, :2] - origin_c
    rho = jnp.sqrt(jnp.maximum(0.0, normalized))
    chart = dr * (rho / jnp.maximum(jnp.linalg.norm(dr, axis=-1), 1.0e-20))[:, None]
    target_c = axis_c + width_c * goals
    target = axis + width * goals
    k = min(12, len(patches))

    def nearest(point, k_top):
        d2 = jnp.sum((chart - point) ** 2, axis=1)
        if saddles_c is not None:
            d2 = jnp.where(in_zband, d2, jnp.inf)
        return jax.lax.top_k(-d2, k_top)[1]

    # Limit the distance matrix on large meshes.
    keys = rays * jnp.sqrt(goals)[:, None]
    candidates = (
        jax.vmap(lambda pt: nearest(pt, k))(keys)
        if len(patches) <= 1024
        else jax.lax.map(lambda pt: nearest(pt, k), keys, batch_size=64)
    )

    def interpolate(uv, cells, geom):
        basis = jax.vmap(cubic_basis)(*uv.T)[:, :3]
        return jnp.einsum("ncij,nijf->cnf", basis, geom[cells])

    def correction(uv, cells, side, goal, geom, orig):
        p, ds, dt = interpolate(uv, cells, geom)
        delta = p[:, :2] - orig
        f = p[:, 2] - goal
        g = (delta * side).sum(axis=-1)
        gs = (ds[:, :2] * side).sum(axis=-1)
        gt = (dt[:, :2] * side).sum(axis=-1)
        det = ds[:, 2] * gt - dt[:, 2] * gs
        step = jnp.stack([dt[:, 2] * g - gt * f, gs * f - ds[:, 2] * g], axis=1)
        return step / jnp.where(det == 0.0, 1.0, det)[:, None], f, g, delta, p[:, 1]

    def check_geometry(uv_pts, cells_idx, r_vec):
        p, ds, dt = interpolate(uv_pts, cells_idx, patches_c)
        rs, zs, ps = ds[:, :3].T
        rt, zt, pt = dt[:, :3].T
        jac = rs * zt - rt * zs
        safe_jac = jnp.where(jac != 0.0, jac, 1.0)
        pr = (ps * zt - pt * zs) / safe_jac
        pz = (pt * rs - ps * rt) / safe_jac
        radial = pr * r_vec[:, 0] + pz * r_vec[:, 1]
        return (radial > 0) & (jac > 0) & (p[:, 0] > 0)

    flat = candidates.ravel()
    side = jnp.repeat(direction, k, axis=0)
    ray = jnp.repeat(rays, k, axis=0)
    goal = jnp.repeat(target_c, k)

    def update(_, uv):
        change = correction(uv, flat, side, goal, patches_c, origin_c)[0]
        return jnp.clip(uv + jnp.clip(change, -0.5, 0.5), 0.0, 1.0)

    start = jnp.full((len(flat), 2), 0.5, dtype=jnp.float64) if saddles_c is None else core_uv[flat]
    uv = jax.lax.fori_loop(0, 16, update, start)
    _, f, g, delta, z = correction(uv, flat, side, goal, patches_c, origin_c)
    forward = (delta * ray).sum(axis=1) > 0
    if saddles_c is not None:
        forward &= ((lower == 0) | (z >= zl)) & ((upper == 0) | (z <= zu))
    error = jnp.where(forward, jnp.hypot(f / width_c, g), jnp.inf).reshape(-1, k)
    chosen = jnp.argmin(error, axis=1) + k * jnp.arange(len(rays))
    cells = flat[chosen]
    seed = uv[chosen]
    err_min = error.min(axis=1)

    if saddles_c is not None:
        stage1_ok = (err_min < 1.0e-8) & check_geometry(seed, cells, rays)
        k2 = min(len(patches), max(refine_k, k))
        refine_seeds = jnp.asarray(_REFINE_SEEDS)
        n_seeds = len(_REFINE_SEEDS)

        def refine_one(idx):
            c_idx = nearest(keys[idx], k2)
            c_rep = jnp.repeat(c_idx, n_seeds)
            uv0 = jnp.tile(refine_seeds, (k2, 1))
            r_vec = jnp.broadcast_to(rays[idx], (k2 * n_seeds, 2))
            d_vec = jnp.broadcast_to(direction[idx], (k2 * n_seeds, 2))
            tgt = jnp.broadcast_to(target_c[idx], (k2 * n_seeds,))

            def eval_cand(uv_in):
                st, fc, gc, delc, zc = correction(uv_in, c_rep, d_vec, tgt, patches_c, origin_c)
                raw_err = jnp.hypot(fc / width_c, gc)
                # Penalize backward or private-flux steps so damped Newton
                # stays on the core branch near X-points and displaced axes.
                pen = (
                    jnp.maximum(0.0, -(delc * r_vec).sum(axis=1))
                    + jnp.where(lower != 0, jnp.maximum(0.0, zl - zc), 0.0)
                    + jnp.where(upper != 0, jnp.maximum(0.0, zc - zu), 0.0)
                )
                return st, raw_err + 10.0 * pen, raw_err, delc, zc

            st0, obj0, _, _, _ = eval_cand(uv0)
            sc0 = jnp.ones(k2 * n_seeds, dtype=jnp.float64)

            def damp_step(_, carry):
                u_c, st_c, o_c, sc_c = carry
                u_tr = jnp.clip(u_c + jnp.clip(sc_c[:, None] * st_c, -0.5, 0.5), 0.0, 1.0)
                st_n, o_n, _, _, _ = eval_cand(u_tr)
                imp = jnp.isfinite(o_n) & (o_n < o_c)
                u_c = jnp.where(imp[:, None], u_tr, u_c)
                st_c = jnp.where(imp[:, None], st_n, st_c)
                o_c = jnp.where(imp, o_n, o_c)
                sc_c = jnp.where(imp, jnp.minimum(1.0, 1.5 * sc_c), 0.5 * sc_c)
                return u_c, st_c, o_c, sc_c

            uv_f, _, _, _ = jax.lax.fori_loop(0, 32, damp_step, (uv0, st0, obj0, sc0))
            _, _, raw_e, del_f, z_f = eval_cand(uv_f)
            fwd = (del_f * r_vec).sum(axis=1) > 0
            fwd &= ((lower == 0) | (z_f >= zl)) & ((upper == 0) | (z_f <= zu))
            geom_ok = check_geometry(uv_f, c_rep, r_vec)
            e_valid = jnp.where(fwd & geom_ok, raw_e, jnp.inf)
            best = jnp.argmin(e_valid)
            return c_rep[best], uv_f[best], e_valid[best]

        def more(carry):
            return ~jnp.all(carry[3])

        def refine_body(carry):
            c_arr, s_arr, e_arr, done = carry
            i = jnp.argmin(done)
            needs = ~done[i]
            bc, bs, be = refine_one(i)
            return (
                c_arr.at[i].set(jnp.where(needs, bc, c_arr[i])),
                s_arr.at[i].set(jnp.where(needs, bs, s_arr[i])),
                e_arr.at[i].set(jnp.where(needs, be, e_arr[i])),
                done.at[i].set(True),
            )

        cells, seed, err_min, _ = jax.lax.while_loop(
            more, refine_body, (cells, seed, err_min, stage1_ok)
        )

    change = correction(seed, cells, direction, target, patches, origin)[0]
    p, ds, dt = interpolate(seed + change, cells, patches)
    rs, zs, ps = ds[:, :3].T
    rt, zt, pt = dt[:, :3].T
    jac = rs * zt - rt * zs
    pr = (ps * zt - pt * zs) / jac
    pz = (pt * rs - ps * rt) / jac
    radial = pr * rays[:, 0] + pz * rays[:, 1]
    distance = ((p[:, :2] - origin) * rays).sum(axis=1)
    valid = (err_min < 1.0e-8) & (radial > 0) & (jac > 0) & (p[:, 0] > 0)
    # dl / B_pol = R * distance / (dpsi/dr) dtheta on each contour.
    shape = (len(levels), len(angles))
    r = jnp.where(valid, p[:, 0], jnp.nan)
    f = p[:, 3].reshape(shape) if p.shape[-1] > 3 else None
    return (
        r.reshape(shape),
        jnp.hypot(pr, pz).reshape(shape),
        (r * distance / radial).reshape(shape),
        f,
    )


def _segments(patches, targets, *, axis=None, width=None, saddles=None):
    """Gauss quadrature of cubic isoflux segments through ordinary cells.

    JOREK samples the maximum of |B| at its four contour Gauss points in
    each cell. An angular grid, even a very fine one, approaches a different
    maximum. This quadrature estimates that same discrete maximum.
    """
    # Locate the two edge crossings. For complicated intersections the
    # caller switches to the direct radial solve.
    corners = patches[:, :, 0, 2]
    raw_inside = corners[None, :, :] < targets[:, None, None]
    if saddles is None:
        inside = raw_inside
    else:
        raw = (corners - axis) / width
        reflected = profile_flux(raw, patches[:, :, 0, 1], saddles).diffusion
        levels = (targets - axis) / width
        inside = reflected[None, :, :] < levels[:, None, None]
    crossings = inside != jnp.roll(inside, -1, axis=2)
    n = crossings.sum(axis=2)
    good = n == 2
    if saddles is not None:
        # Edge bisection uses the raw cubic. If reflection changed a
        # crossing cell's brackets, trace the core branch by angle instead.
        good &= jnp.all(raw_inside == inside, axis=2)
    capacity = min(len(patches), max(64, int(np.sqrt(len(patches)) * 8)))
    available = jnp.all((n == 0) | good) & jnp.all(
        (good.sum(axis=1) > 0) & (good.sum(axis=1) <= capacity)
    )
    mask, cells = jax.lax.top_k(good.astype(jnp.int32), capacity)
    active = mask.ravel() > 0
    cells = cells.ravel()
    geom = patches[cells]
    pair = crossings[jnp.repeat(jnp.arange(len(targets)), capacity), cells]
    sides = jax.lax.top_k(pair.astype(jnp.int32), 2)[1]
    ends = (sides + 1) % 4
    tangent = 1 + sides % 2
    rows = jnp.arange(len(cells))[:, None]
    left = geom[rows, sides, 0, 2]
    right = geom[rows, ends, 0, 2]
    a = geom[rows, sides, tangent, 2]
    b = geom[rows, ends, tangent, 2]
    # Bernstein ordinates are (left, left+a, right+b, right).
    c0 = left - jnp.repeat(targets, capacity)[:, None]
    c1 = 3 * a
    c2 = 3 * (right - left + b - 2 * a)
    c3 = 2 * (left - right) + 3 * (a - b)

    def value(u):
        return c0 + u * (c1 + u * (c2 + u * c3))

    def bisect(_, bracket):
        lo, hi = bracket
        mid = (lo + hi) * 0.5
        above = (value(mid) < 0) == (c0 < 0)
        return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 32, bisect, (jnp.zeros_like(c0), jnp.ones_like(c0)))
    u = jax.lax.stop_gradient(0.5 * (lo + hi))
    slope = c1 + u * (2 * c2 + 3 * c3 * u)
    u = u - value(u) / jnp.where(active[:, None] & (slope != 0), slope, 1.0)
    vertices = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    ends_uv = vertices[sides] + u[..., None] * (vertices[ends] - vertices[sides])
    ends_uv = jnp.where(active[:, None, None], ends_uv, 0.5)

    def basis(points):
        return jax.vmap(jax.vmap(cubic_basis))(points[..., 0], points[..., 1])[:, :, :3]

    b_ends = basis(ends_uv)
    # Every active segment endpoint on a closed interior contour must meet an
    # adjacent cell's endpoint. An open contour hitting the wall leaves unmatched
    # ends and must fail instead of returning a truncated surface average.
    ends_rz = jax.lax.stop_gradient(
        jnp.einsum("npij,nijf->npf", b_ends[:, :, 0], geom[..., :2]).reshape(len(targets), -1, 2)
    )
    active_end = jnp.repeat(active, 2).reshape(len(targets), -1)
    seg_id = jnp.broadcast_to(
        jnp.repeat(jnp.arange(capacity, dtype=jnp.int32), 2)[None, :], active_end.shape
    )
    order = jnp.argsort(
        jnp.where(active_end, ends_rz[..., 0] + 1.618033988749895 * ends_rz[..., 1], jnp.inf),
        axis=1,
    )
    pts_s = jnp.take_along_axis(ends_rz, order[..., None], axis=1)
    act_s = jnp.take_along_axis(active_end, order, axis=1)
    seg_s = jnp.take_along_axis(seg_id, order, axis=1)
    n_end = pts_s.shape[1]
    idx_end = jnp.arange(n_end)
    matched = jnp.zeros_like(act_s)
    for shift in (-2, -1, 1, 2):
        nb = jnp.clip(idx_end + shift, 0, n_end - 1)
        valid_nb = ((idx_end + shift >= 0) & (idx_end + shift < n_end))[None, :]
        dist2 = jnp.sum((pts_s - pts_s[:, nb]) ** 2, axis=-1)
        matched |= valid_nb & act_s[:, nb] & (seg_s[:, nb] != seg_s) & (dist2 < 1.0e-10)
    available = available & jnp.all(jnp.where(act_s, matched, True))

    gradients = jnp.einsum("npdij,nij->npd", b_ends[:, :, 1:], geom[..., 2])
    tangents = jnp.stack([gradients[:, :, 1], -gradients[:, :, 0]], axis=-1)
    chord = ends_uv[:, 1] - ends_uv[:, 0]
    along = jnp.sum(tangents * chord[:, None, :], axis=2)
    norm2 = jnp.sum(tangents**2, axis=2)
    length2 = jnp.sum(chord**2, axis=1)
    factor = jnp.sign(along) * jnp.sqrt(
        jnp.maximum(length2[:, None], 1.0e-30) / jnp.maximum(norm2, 1.0e-30)
    )
    tangents = tangents * factor[..., None]
    # Parametrize the tangent Hermite curve on [0,1].
    x, w = gauss4()
    y = 1.0 - x
    controls = jnp.stack((ends_uv[:, 0], tangents[:, 0], ends_uv[:, 1], tangents[:, 1]), axis=1)
    values = jnp.stack((y * y * (1 + 2 * x), x * y * y, x * x * (1 + 2 * y), -x * x * y), axis=1)
    derivatives = jnp.stack((-6 * x * y, y * (1 - 3 * x), 6 * x * y, x * (3 * x - 2)), axis=1)
    point = jnp.einsum("ij,njk->nik", values, controls)
    delta = jnp.einsum("ij,njk->nik", derivatives, controls)
    p, ds, dt = jnp.einsum("npdij,nijf->dnpf", basis(point), geom)
    rs, zs, ps = jnp.moveaxis(ds[..., :3], -1, 0)
    rt, zt, pt = jnp.moveaxis(dt[..., :3], -1, 0)
    jac = rs * zt - rt * zs
    pr = (ps * zt - pt * zs) / jac
    pz = (pt * rs - ps * rt) / jac
    gradient = jnp.sqrt(jnp.maximum(pr**2 + pz**2, 1.0e-30))
    dr = ds[:, :, :2] * delta[:, :, 0:1] + dt[:, :, :2] * delta[:, :, 1:]
    dl = jnp.sqrt(jnp.maximum((dr**2).sum(axis=-1), 1.0e-30))
    r = p[:, :, 0]
    measure = jnp.where(active[:, None], w * dl * r / gradient, 0.0)

    def reshape(a):
        return a.reshape(len(targets), -1)

    f = reshape(p[..., 3]) if p.shape[-1] > 3 else None
    return available, reshape(r), reshape(gradient), reshape(measure), f


def _pitch_integral(h, weights, jorek):
    """Return the passing fraction from B/Bmax and normalized dl/Bpol."""
    if jorek:
        pitch = jnp.arange(99, dtype=jnp.float64) / 99.0
        quadrature = pitch / 99.0
    else:
        # lambda=1-x^2 resolves the integrable endpoint at the bounce point.
        x, w = np.polynomial.legendre.leggauss(48)
        x = (1 + x) * 0.5
        pitch = jnp.asarray(1.0 - x * x)
        quadrature = jnp.asarray(w * x) * pitch
    root = jnp.sqrt(1.0 - pitch[:, None, None] * h)
    mean = jnp.sum(weights * root, axis=-1)
    return 0.75 * jnp.sum(weights * h**2, axis=-1) * jnp.sum(quadrature[:, None] / mean, axis=0)


class BootstrapSurfaces(NamedTuple):
    """Flux-dependent safety factor, trapped fraction and mean field."""

    psi_n: jax.Array
    q: jax.Array
    trapped_fraction: jax.Array
    mean_field: jax.Array
    axis_radius: jax.Array
    minor_radius: jax.Array
    curvature: jax.Array

    def sample(self, psi_n, *, jorek=False):
        """Natural cubic splines, including JOREK's last-segment extrapolation."""
        h = self.psi_n[1]
        u = psi_n / h
        last = len(self.psi_n) - (3 if jorek else 2)
        i = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, last)
        b = u - i
        a = 1.0 - b
        y = jnp.stack((self.q, self.trapped_fraction, self.mean_field), axis=-1)
        values = (
            a[..., None] * y[i]
            + b[..., None] * y[i + 1]
            + (h * h / 6.0)
            * (
                (a**3 - a)[..., None] * self.curvature[i]
                + (b**3 - b)[..., None] * self.curvature[i + 1]
            )
        )
        return tuple(jnp.moveaxis(values, -1, 0))


def _bootstrap_surfaces(psi, rz, edges, f0, options, fprof_eq=None):
    if edges.ndim == 2 and edges.shape[1] == 3:
        locations, saddles = _diverted_locations(psi, rz, edges, include_saddles=True)
        axis, r0, z0, bound = locations[:4]
        refine_k = max(48, int(edges.shape[0]))
    else:
        axis, r0, z0, bound, *_ = _flux_locations(psi, rz, edges)
        saddles = None
        refine_k = 48
    width = bound - axis
    origin = jnp.stack([r0, z0])
    count = 30 if options.jorek else 32
    spacing = options.cutoff / (count if options.jorek else count - 1)
    levels = jnp.arange(1, count) * spacing
    angles = 2 * jnp.pi / options.n_theta * jnp.arange(options.n_theta)
    patches = jnp.concatenate((rz, psi[..., None]), axis=-1)
    # The minor radius is the outboard intersection at the axis height.
    minor = options.minor_radius
    if minor is None:
        outboard, *_ = _radial_points(
            patches, origin, axis, width, jnp.ones(1), jnp.zeros(1), saddles, refine_k=refine_k
        )
        minor = outboard[0, 0] - r0
    if fprof_eq is not None:
        patches = jnp.concatenate((patches, fprof_eq[..., None]), axis=-1)

    def moments(r, grad, measure, f):
        # In Model 710 Fprof_eq varies between flux surfaces. The JOREK
        # trapped fraction uses the constant F0 even in this model.
        if f is None:
            f = f0
        q = -jnp.sum(f * measure / r**2, axis=1) / (2 * jnp.pi)
        weights = measure / jnp.sum(measure, axis=1, keepdims=True)
        field = jnp.where(measure > 0, jnp.hypot(f0 if options.jorek else f, grad) / r, 0.0)
        average = jnp.sum(weights * field, axis=1)
        h = field / field.max(axis=1, keepdims=True)
        ft = 1.0 - _pitch_integral(h, weights, options.jorek)
        return q, average, ft

    def by_angle():
        r, grad, weight, f = _radial_points(
            patches, origin, axis, width, levels, angles, saddles, refine_k=refine_k
        )
        return moments(r, grad, weight * (2 * jnp.pi / options.n_theta), f)

    if options.jorek:
        ok, r, grad, weight, f = _segments(
            patches, axis + levels * width, axis=axis, width=width, saddles=saddles
        )
        q, average, ft = jax.lax.cond(ok, lambda: moments(r, grad, weight, f), by_angle)
    else:
        q, average, ft = by_angle()
    if options.jorek:
        # determine_q_profile starts at surface 2. The first surface in
        # bootstrap_get_q_and_ft_splines is away from the axis.
        q = q.at[0].set(0.0)
        ft = ft * 0.5 * (1.0 + jnp.tanh((levels - 0.02) / 0.04))
    levels = jnp.concatenate([jnp.zeros(1), levels])
    q = jnp.concatenate([q[:1], q])
    average = jnp.concatenate([average[:1], average])
    ft = jnp.concatenate([jnp.zeros(1), ft])
    data = jnp.stack([q, ft, average], axis=-1)
    # The knots are uniform, so this matrix is independent of the state.
    curvature = jnp.asarray(_spline_inverse(count)) @ (
        6.0 / spacing**2 * jnp.diff(data, n=2, axis=0)
    )
    return BootstrapSurfaces(
        levels, q, ft, average, r0, jnp.asarray(minor), jnp.pad(curvature, ((1, 1), (0, 0)))
    )


_jit_bootstrap_surfaces = partial(jax.jit, static_argnames=("options",))(_bootstrap_surfaces)


@lru_cache(maxsize=8)
def _spline_inverse(count):
    matrix = 4.0 * np.eye(count - 2) + np.eye(count - 2, k=1) + np.eye(count - 2, k=-1)
    return np.linalg.inv(matrix)


def _bootstrap_valid(table):
    finite = jnp.bool_(True)
    for value in table:
        finite = finite & jnp.all(jnp.isfinite(value))
    return finite & (table.minor_radius > 0.0)


_jit_bootstrap_valid = jax.jit(_bootstrap_valid)


def bootstrap_surfaces(state, *, f0, options=Bootstrap()):
    """Calculate q, trapped-particle fraction and field strength from the n=0 field."""
    if not isinstance(options, Bootstrap):
        raise TypeError("Expected bootstrap parameters")
    if isinstance(f0, bool) or not isinstance(f0, Real) or not np.isfinite(f0) or f0 == 0.0:
        raise ValueError("Expected finite nonzero F0")
    table = _jit_bootstrap_surfaces(
        state.values[state.vertex, 0, :, 0] * state.size,
        state.x[state.vertex] * state.size[..., None],
        flux_search(state),
        f0,
        options,
        None if not state.full_mhd else state.fprof_eq[state.vertex] * state.size,
    )
    if not bool(_jit_bootstrap_valid(table)):
        raise StateGeometryError("Could not find nested bootstrap surfaces")
    return table


def _sauter(ni, ne, ft):
    """L31, L32 and alpha*L34 of the singly charged Sauter model."""
    root = jnp.sqrt(ne)

    def l3(denominator):
        x = ft / (1.0 + (1.0 - 0.1 * ft) * root + 0.5 * denominator * ne)
        return x * (1.7 + x * (-0.95 + x * (0.15 + 0.1 * x)))

    l31 = l3(1.0 - ft)
    l34 = l3(1.0 - 0.5 * ft)
    x = ft / (1.0 + 0.26 * (1.0 - ft) * root + 0.18 * (1.0 - 0.37 * ft) * ne)
    ee = 0.67 / 1.44 * (x - x**4) + (x**2 - x**4 - 1.2 * (x**3 - x**4)) / 1.22 + 0.8 * x**4
    x = ft / (1.0 + (1.0 + 0.6 * ft) * root + 1.7 * (1.0 - 0.37 * ft) * ne)
    ei = -2.49 / 1.44 * (x - x**4) + 4.95 / 3.48 * (x**2 - x**4 - 0.55 * (x**3 - x**4)) - 0.8 * x**4
    a0 = -1.17 * (1.0 - ft) / (1.0 - 0.22 * ft - 0.19 * ft**2)
    u = ni**2 * ft**6
    alpha = (
        (a0 + 0.25 * (1.0 - ft**2) * jnp.sqrt(ni)) / (1.0 + 0.5 * jnp.sqrt(ni)) + 0.315 * u
    ) / (1.0 + 0.15 * u)
    return l31, ee + ei, alpha * l34


def _source(
    radius,
    grad_psi,
    normalized,
    flux_width,
    profiles,
    surfaces,
    options,
    f0,
    density_scale,
    temp_scale,
    density_coefs=(0.5, 0.5),
    temp_coefs=(0.5, 0.5),
):
    """Bootstrap part of the toroidal current source, in normalized units."""
    (density, dn), (ti, dti), (te, dte) = profiles
    rho = corr_neg_temp(density, t_1=density_scale, corr_neg_temp_coef=density_coefs)
    ti = corr_neg_temp(ti, t_1=temp_scale, corr_neg_temp_coef=temp_coefs)
    te = corr_neg_temp(te, t_1=temp_scale, corr_neg_temp_coef=temp_coefs)
    s = jnp.clip(normalized, 1.0e-10, options.cutoff)
    q, ft, mean_field = surfaces.sample(s, jorek=options.jorek)
    r0 = surfaces.axis_radius
    aspect = surfaces.minor_radius / r0
    # SI conversions enter only the collisionalities. Keep the gradients
    # in normalized units to cancel mu0 in the current projection.
    n = rho * options.density_unit
    scale = 1.0 / (4.0e-7 * jnp.pi * options.density_unit * 1.6021765e-19)
    tev = te * scale
    tiv = ti * scale
    common = jnp.abs(q) * r0 * n / aspect**1.5
    ni = 4.900e-18 * common * jnp.abs(30.0 - jnp.log(jnp.sqrt(n) / tiv**1.5)) / tiv**2
    ne = 6.921e-18 * common * jnp.abs(31.3 - jnp.log(jnp.sqrt(n) / tev)) / tev**2
    l31, l32, thermal = _sauter(ni, ne, ft)
    dp = rho * (dti + dte) + dn * (ti + te)
    parallel = f0 * (l31 * dp + rho * (l32 * dte + thermal * dti))
    projection = jnp.abs(f0) / jnp.hypot(f0, grad_psi)
    current = jnp.sign(flux_width) * jnp.abs(radius * parallel * projection / mean_field)
    taper = 0.5 * (1.0 - jnp.tanh((normalized - 1.01) / 0.005))
    return jnp.where(normalized <= options.cutoff, current * taper, 0.0)


def _bootstrap_delta(state, rz, normalized, flux_width, surfaces, physics, *, saddles=None):
    """Local source minus the reference-profile source on the same field.

    The mean field sets the surface geometry. The evolving gradients are
    resolved separately on each toroidal plane. JOREK uses the equilibrium
    profiles at the first plane for the subtracted term, with local
    gradients along psi (applying the same vertical taper as the equilibrium
    current drive on diverted grids). Both contributions remain frozen in the
    element tangent, while AD can differentiate the complete step.
    """
    if surfaces is None:
        raise ValueError("Bootstrap current requires global surface data")
    radius = rz[:, 0, 0, None]
    z_coord = rz[:, 0, 1, None]
    rs, zs = rz[:, 1].T
    rt, zt = rz[:, 2].T
    jac = (rs * zt - zs * rt)[:, None]

    def gradient(field):
        ds, dt = state[:, :, 1, field], state[:, :, 2, field]
        return (
            (zt[:, None] * ds - zs[:, None] * dt) / jac,
            (rs[:, None] * dt - rt[:, None] * ds) / jac,
        )

    pr, pz = gradient(0)
    grad2 = jnp.maximum(pr**2 + pz**2, 1.0e-20)

    def local(field, scale=1.0):
        ar, az = gradient(field)
        return scale * state[:, :, 0, field], scale * (ar * pr + az * pz) / grad2

    equilibrium = physics.equilibrium
    broad = None if saddles is None else vertical_taper(z_coord, saddles, 0.1)
    narrow = None if saddles is None else vertical_taper(z_coord, saddles, 0.05)

    def initial(profile, scale=1.0, taper=None):
        val, deriv = profile.evaluate(normalized[:, :1], flux_width)
        if taper is not None:
            val = profile.edge + (val - profile.edge) * taper
            deriv = deriv * taper
        return scale * val, scale * deriv

    if physics.two_temperature is None:
        ti = te = local(5, 0.5)
        ti0 = te0 = initial(equilibrium.temperature, 0.5, narrow)
    else:
        ti, te = local(5), local(7)
        ti0 = initial(equilibrium.temperature, 1.0, narrow)
        te0 = initial(equilibrium.electron_temperature, 1.0, narrow)

    def current(profiles):
        flow = physics.parallel
        return _source(
            radius,
            jnp.sqrt(grad2),
            normalized,
            flux_width,
            profiles,
            surfaces,
            physics.bootstrap,
            physics.f0,
            jnp.where(flow.rho_min_neg >= 0, flow.rho_min_neg, flow.rho_1),
            jnp.where(physics.t_min_neg >= 0, physics.t_min_neg, physics.t_1),
            flow.corr_neg_dens_coef,
            physics.corr_neg_temp_coef,
        )

    return current((local(4), ti, te)) - current(
        (initial(equilibrium.density, 1.0, broad), ti0, te0)
    )


def _full_delta(data, psi_r, psi_z, axis, width, surfaces, profiles, options):
    """Model 710 uses the first-plane thermodynamic state and the n=0 flux."""
    if profiles.electron_temperature is not None:
        raise ValueError("Bootstrap is unsupported in two-temperature Model 750")
    q = data["q"][:, :, 0]
    normalized = data["profile_flux"].diffusion if "profile_flux" in data else data["psi_norm"]
    norm2 = jnp.maximum(psi_r**2 + psi_z**2, 1.0e-20)

    def local(field, scale):
        derivative = (q[..., 1, field] * psi_r + q[..., 2, field] * psi_z) / norm2
        return scale * q[..., 0, field], scale * derivative

    rho = local(6, 1.0)
    temp = local(7, 0.5)
    rho0 = profiles.density.evaluate(normalized, width)
    # The reference temperature is sampled at the first toroidal plane.
    plane = (q[..., 0, 0] - axis) / width
    temp0 = tuple(0.5 * x for x in profiles.temperature.evaluate(plane, width))

    def current(n, t):
        return _source(
            data["r"],
            jnp.sqrt(norm2),
            normalized,
            width,
            (n, t, t),
            surfaces,
            options,
            profiles.f0,
            profiles.density.edge,
            profiles.t1,
        )

    # The full model has the opposite current convention to reduced MHD.
    return current(rho0, temp0) - current(rho, temp)
