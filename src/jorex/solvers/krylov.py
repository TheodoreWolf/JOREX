"""Device Krylov iterations for the mode-family preconditioned equations."""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la

KRYLOV_METHODS = ("gmres", "fgmres", "bicgstab")
# Accept benign Givens/recurrence drift up to this factor over the stopping
# threshold (capped below the initial residual when rtol is large, e.g. Newton),
# or within preconditioner-amplified FP64 roundoff of ||b|| + ||T x||.
_RESIDUAL_SLACK = 1.0e2
_ROUNDOFF_FLOOR = 1.0e-9


@jax.custom_batching.custom_vmap
def _work_predicates(requested):
    """Return the batch gate and the per-solve mask for optional expensive work."""
    # Without vmap the gate is the original predicate. The mask is constant.
    return requested, jnp.bool_(True)


@_work_predicates.def_vmap
def _mapped_work_predicates(axis_size, in_batched, requested):
    # Reapply the rule for any enclosing vmaps. Only Boolean decisions pass
    # through custom_vmap, never the differentiable values or the solve itself.
    any_requested, _ = _work_predicates(jnp.any(requested))
    return (any_requested, requested), (False, True)


def _if_needed(requested, compute, skip):
    """Skip compute for the whole batch when no solve needs it.

    A vmap of cond with a mapped predicate evaluates both branches. Keep a
    single scalar gate around the expensive operation and preserve individual
    choices by selection in a mixed batch.
    """
    any_requested, mask = _work_predicates(requested)

    def run():
        return jax.lax.cond(mask, compute, skip)

    return jax.lax.cond(any_requested, run, skip)


def validate_krylov(method, mode_families=None):
    if method not in KRYLOV_METHODS:
        raise ValueError(f"Expected one of {KRYLOV_METHODS} for krylov")
    if method != "gmres" and mode_families is not None and mode_families.direct:
        raise ValueError("A coupled direct solve cannot use a Krylov method override")


def _finish(x, iters, initial, error, status, max_iter, operator, b, threshold, *, exact):
    # Preserve JOREK's strict iteration limit even on the last update.
    status = jnp.where((status == 0) & (iters >= max_iter), jnp.int32(3), status)
    status = jnp.where((status == 0) & (~jnp.all(jnp.isfinite(x))), jnp.int32(4), status)
    need_verify = (status == 0) & (~exact)

    def verify():
        ax = operator(x)
        true_res = jnp.linalg.norm(b - ax)
        b_norm = jnp.linalg.norm(b)
        ax_norm = jnp.linalg.norm(ax)
        slack_limit = jnp.minimum(
            _RESIDUAL_SLACK * threshold, jnp.maximum(threshold, 0.99 * initial)
        )
        verify_limit = jnp.maximum(slack_limit, _ROUNDOFF_FLOOR * (b_norm + ax_norm))
        st = jnp.where(
            ~jnp.isfinite(true_res),
            jnp.int32(1),
            jnp.where(true_res > verify_limit, jnp.int32(2), jnp.int32(0)),
        )
        return true_res, st

    def skip():
        return error, status

    verified, status = _if_needed(need_verify, verify, skip)
    return x, iters, initial, error, status, verified


def _flexible_direction(operator, q, image):
    """One inner minimum-residual correction, starting at q.

    The outer system is T x = b with T = M^{-1} A. The right
    preconditioner approximately solves T z = q. The coefficient depends
    on the current Arnoldi vector, so this map is generally nonlinear.
    Compute T z from the two available images without a third matvec.
    """
    defect = q - image
    update = operator(defect)
    denominator = jnp.vdot(update, update)
    weight = jnp.vdot(update, defect) / jnp.where(denominator > 0, denominator, 1.0)
    return q + weight * defect, image + weight * update


def _orthogonalize(basis, v):
    """Iterated classical Gram-Schmidt. Unused basis rows are zero."""
    start = jnp.linalg.norm(v)

    def project(state):
        i, h, w = state
        s = basis @ w
        return i + 1, h + s, w - s @ basis

    def again(state):
        i, _, w = state
        return (i < 3) & (2 * jnp.linalg.norm(w) <= start)

    first = project((0, jnp.zeros(len(basis)), v))
    _, h, w = jax.lax.while_loop(again, project, first)
    return h, w


def _cycle(operator, r, rho, threshold, limit, *, m, flexible):
    """Run one Krylov cycle on device, stopping at the first passing iteration."""
    basis = jnp.zeros((m + 1, r.size)).at[0].set(r / rho)
    # Flexible GMRES must combine the preconditioned directions Z, since
    # a varying right preconditioner cannot be applied to the final sum.
    z = jnp.zeros((m, r.size)) if flexible else None
    h = jnp.eye(m)
    g = jnp.zeros(m + 1).at[0].set(rho)
    rotations = jnp.zeros((m, 2))

    def active(state):
        j, _, _, g, _, _ = state
        return (j < limit) & (jnp.abs(g[j]) >= threshold)

    def step(state):
        j, basis, h, g, rot, z = state
        q = basis[j]
        v = operator(q)
        if flexible:
            direction, v = _flexible_direction(operator, q, v)
            z = z.at[j].set(direction)
        col, w = _orthogonalize(basis, v)
        beta = jnp.linalg.norm(w)
        basis = basis.at[j + 1].set(w / jnp.where(beta == 0, 1.0, beta))

        def rotate(k, y):
            c, s = rot[k]
            a, b = y[k], y[k + 1]
            return y.at[k].set(c * a + s * b).at[k + 1].set(c * b - s * a)

        col = jax.lax.fori_loop(0, j, rotate, col)
        hyp = jnp.hypot(col[j], beta)
        c, s = col[j] / hyp, beta / hyp
        rot = rot.at[j].set(jnp.array([c, s]))
        h = h.at[:, j].set(col[:-1].at[j].set(hyp))
        g = g.at[j + 1].set(-s * g[j]).at[j].set(c * g[j])
        return j + 1, basis, h, g, rot, z

    used, basis, h, g, _, z = jax.lax.while_loop(active, step, (0, basis, h, g, rotations, z))
    # Unused columns are the identity so this solve has a fixed JIT shape.
    y = la.solve_triangular(h, jnp.where(jnp.arange(m) < used, g[:-1], 0.0))
    return y @ (z if flexible else basis[:-1]), used, jnp.abs(g[used])


def gmres(operator, b, *, restart, max_iter, rtol, atol, flexible=False, return_verified=False):
    """Solve T x = b from x0 = b by restarted GMRES or flexible GMRES."""
    m = min(restart, max_iter)
    x0 = b
    r0 = b - operator(x0)
    rho0 = jnp.linalg.norm(r0)
    initial = rho0
    threshold = jnp.maximum(atol, rtol * initial)
    init_finite = jnp.isfinite(rho0)
    init_status = jnp.where(init_finite, jnp.int32(0), jnp.int32(1))
    init_done = (~init_finite) | (rho0 < threshold)

    def cond(carry):
        _x, _r, _rho, iters, _error, _status, done, _exact = carry
        return (~done) & (iters < max_iter)

    def body(carry):
        x, r, rho, iters, _error, _status, _done, _exact = carry
        limit = jnp.minimum(m, max_iter - iters)
        dx, used, estimate = _cycle(operator, r, rho, threshold, limit, m=m, flexible=flexible)
        x_new = x + dx
        iters_new = iters + used
        bad_cycle = (~jnp.isfinite(estimate)) | (used == 0)
        converged = estimate < threshold
        need_residual = (~bad_cycle) & (~converged) & (iters_new < max_iter)

        def next_residual():
            r_next = b - operator(x_new)
            rho_next = jnp.linalg.norm(r_next)
            res_finite = jnp.isfinite(rho_next)
            st = jnp.where(res_finite, jnp.int32(0), jnp.int32(1))
            dn = (~res_finite) | (rho_next < threshold)
            return r_next, rho_next, rho_next, st, dn, jnp.bool_(True)

        def finish_cycle():
            st = jnp.where(bad_cycle, jnp.int32(2), jnp.int32(0))
            return r, rho, estimate, st, jnp.bool_(True), jnp.bool_(False)

        r_out, rho_out, error_out, status_out, done_out, exact_out = _if_needed(
            need_residual, next_residual, finish_cycle
        )
        return x_new, r_out, rho_out, iters_new, error_out, status_out, done_out, exact_out

    x, _r, _rho, iters, error, status, _done, exact = jax.lax.while_loop(
        cond,
        body,
        (x0, r0, rho0, jnp.int32(0), rho0, init_status, init_done, jnp.bool_(True)),
    )
    x, iters, initial, error, status, verified = _finish(
        x, iters, initial, error, status, max_iter, operator, b, threshold, exact=exact
    )
    if return_verified:
        return x, iters, initial, error, status, verified
    return x, iters, initial, error, status


def bicgstab(operator, b, *, max_iter, rtol, atol, return_verified=False):
    """Solve T x = b from x0 = b with a fixed number of work vectors.

    Scale the correction equation by the residual at the initial guess.
    This keeps inner products well scaled even for tiny MHD perturbations.
    Stop before the stabilizing step if the BiCG update is already exact.
    """
    residual = b - operator(b)
    initial = jnp.linalg.norm(residual)
    scale = jnp.where(initial > 0, initial, 1.0)
    shadow = residual / scale
    abs_threshold = jnp.maximum(atol, rtol * initial)
    threshold = abs_threshold / scale
    zero = jnp.zeros_like(b)
    status = jnp.where(jnp.isfinite(initial), jnp.int32(0), jnp.int32(1))

    def active(state):
        i, _, _, _, _, _, _, _, error, status = state
        return (i < max_iter) & (status == 0) & (error >= threshold)

    def step(state):
        i, x, r, p, v, prev, alpha, omega, _, _ = state
        rho = jnp.vdot(shadow, r)
        beta = (rho / prev) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = operator(p)
        denom = jnp.vdot(shadow, v)
        alpha = rho / jnp.where(denom != 0, denom, 1.0)
        half = x + alpha * p
        s = r - alpha * v
        error = jnp.linalg.norm(s)
        singular = (rho == 0) | (denom == 0) | ~jnp.isfinite(error)

        def stabilize():
            t = operator(s)
            divisor = jnp.vdot(t, t)
            omega = jnp.vdot(t, s) / jnp.where(divisor > 0, divisor, 1.0)
            r = s - omega * t
            return half + omega * s, r, omega, jnp.linalg.norm(r)

        x, r, omega, error = jax.lax.cond(
            singular | (error < threshold),
            lambda: (half, s, jnp.float64(1.0), error),
            stabilize,
        )
        breakdown = singular | (omega == 0) | ~jnp.isfinite(error)
        status = jnp.where(breakdown, jnp.int32(2), jnp.int32(0))
        return i + 1, x, r, p, v, rho, alpha, omega, error, status

    one = jnp.float64(1.0)
    start = (jnp.int32(0), zero, shadow, zero, zero, one, one, one, initial / scale, status)
    iters, dx, _, _, _, _, _, _, error, status = jax.lax.while_loop(active, step, start)
    x, iters, initial, error, status, verified = _finish(
        b + scale * dx,
        iters,
        initial,
        scale * error,
        status,
        max_iter,
        operator,
        b,
        abs_threshold,
        exact=iters == 0,
    )
    if return_verified:
        return x, iters, initial, error, status, verified
    return x, iters, initial, error, status
