"""Iterative refinement with compensated block sparse residuals."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import norm

from .compensated import two_product, two_sum


@dataclass(frozen=True)
class Refinement:
    """Statistics for iterative refinement corrections after the primary GMRES solve.

    The residuals are ||b-Ax||2 / ||b||2 for the assembled FP64 system.
    """

    iterations: tuple[int, ...]
    unchanged: bool
    relative_before: float
    relative_after: float


def _accumulate(a, b):
    """Accumulate leading, first-order and second-order roundoff separately."""
    high, error = two_sum(a[0], b[0])
    low, tail = two_sum(a[1], b[1])
    middle, carry = two_sum(low, error)
    return high, middle, (a[2] + b[2]) + (tail + carry)


def compensated_residual(operator, rhs, x, low):
    """Compute b - A (x + low) before rounding the residual to FP64.

    Work in the same BSR layout as GMRES. Three terms per block output
    keep both the dot-product errors and the errors in the corrections
    through the final cancellation with the right-hand side.
    """
    data, cols, gather = operator
    size = data.shape[2]
    vectors = x.reshape(-1, size)[cols]
    tails = low.reshape(-1, size)[cols]

    def column(j, acc):
        a = data[:, :, j]
        p, e = two_product(a, vectors[:, j, None])
        q, f = two_product(a, tails[:, j, None])
        mid, err = two_sum(e, q)
        return _accumulate(acc, (p, mid, err + f))

    zero = jnp.zeros(data.shape[:2], dtype=x.dtype)
    products = jax.lax.fori_loop(0, size, column, (zero, zero, zero))
    blocks = tuple(jnp.pad(part, ((0, 1), (0, 0))) for part in products)

    def row(j, acc):
        ids = gather[:, j]
        return _accumulate(acc, tuple(-part[ids] for part in blocks))

    b = rhs.reshape(-1, size)
    initial = (b, jnp.zeros_like(b), jnp.zeros_like(b))
    high, mid, tail = jax.lax.fori_loop(0, gather.shape[1], row, initial)
    value, carry = two_sum(high, mid)
    return (value + (carry + tail)).ravel()


def _update(x, low, delta):
    high, error = two_sum(x, delta)
    value, tail = two_sum(high, error + low)
    return value, tail, jnp.all(x == value)


def refine_device(operator, rhs, increment, solve_correction, *, steps):
    """Run up to steps compensated refinement passes on device via lax.while_loop."""
    zero = jnp.zeros_like(increment)
    rhs_norm = jnp.linalg.norm(rhs)
    scale = jnp.where(rhs_norm == 0, 1.0, rhs_norm)
    r0 = compensated_residual(operator, rhs, increment, zero)
    r0_finite = jnp.all(jnp.isfinite(r0))
    before = jnp.linalg.norm(r0) / scale

    init_carry = (
        jnp.int32(0),
        increment,
        zero,
        r0,
        jnp.zeros(steps, dtype=jnp.int32),
        jnp.int32(0),
        jnp.bool_(False),
        jnp.int32(0),
        jnp.where(r0_finite, jnp.int32(0), jnp.int32(5)),
        jnp.int32(0),
        ~r0_finite,
    )

    def cond(carry):
        k, *_rest, done = carry
        return (~done) & (k < steps)

    def body(carry):
        k, x, low, r_prev, iters, count, _unchanged, _fstep, _fcode, _fiter, _done = carry
        r_cur = jax.lax.cond(
            k > 0,
            lambda _: compensated_residual(operator, rhs, x, low),
            lambda _: r_prev,
            None,
        )
        r_finite = jnp.all(jnp.isfinite(r_cur))
        peak = jnp.max(jnp.abs(r_cur))
        should_solve = r_finite & (peak > 0)

        def do_solve(operand):
            k_i, x_i, low_i, r_i, iters_i, count_i, peak_i = operand
            _, exp = jnp.frexp(peak_i)
            shift = -exp
            corr_x, corr_iter, _, _, corr_status = solve_correction(jnp.ldexp(r_i, shift))
            corr_ok = corr_status == 0
            delta = jnp.ldexp(corr_x, -shift)
            x_upd, low_upd, is_unchanged = _update(x_i, low_i, delta)
            return (
                jnp.where(corr_ok, x_upd, x_i),
                jnp.where(corr_ok, low_upd, low_i),
                jnp.where(corr_ok, iters_i.at[k_i].set(corr_iter), iters_i),
                jnp.where(corr_ok, k_i + 1, count_i),
                jnp.where(corr_ok, is_unchanged, jnp.bool_(False)),
                jnp.where(corr_ok, jnp.int32(0), k_i + 1),
                jnp.where(corr_ok, jnp.int32(0), corr_status),
                jnp.where(corr_ok, jnp.int32(0), corr_iter),
                (~corr_ok) | is_unchanged,
            )

        def do_stop(operand):
            _k_i, x_i, low_i, _r_i, iters_i, count_i, _peak_i = operand
            return (
                x_i,
                low_i,
                iters_i,
                count_i,
                r_finite,
                jnp.int32(0),
                jnp.where(r_finite, jnp.int32(0), jnp.int32(5)),
                jnp.int32(0),
                jnp.bool_(True),
            )

        res = jax.lax.cond(should_solve, do_solve, do_stop, (k, x, low, r_cur, iters, count, peak))
        return (k + 1, res[0], res[1], r_cur, *res[2:])

    _, x, _, r_last, iters, count, unchanged, fail_step, fail_code, fail_iter, _ = (
        jax.lax.while_loop(cond, body, init_carry)
    )
    r_after = jax.lax.cond(
        fail_code == 0,
        lambda _: compensated_residual(operator, rhs, x, zero),
        lambda _: r_last,
        None,
    )
    after_finite = jnp.all(jnp.isfinite(r_after))
    fail_code = jnp.where((fail_code == 0) & (~after_finite), jnp.int32(5), fail_code)
    after = jnp.linalg.norm(r_after) / scale
    return x, iters, count, unchanged, before, after, fail_step, fail_code, fail_iter


def refine(operator, rhs, increment, solve_correction, steps):
    """Use up to steps compensated iterative-refinement corrections."""
    x = increment
    low = zero = np.zeros_like(x)
    iterations = []
    unchanged = False

    def residual(vector, tail):
        r = np.asarray(compensated_residual(operator, rhs, vector, tail))
        if not np.isfinite(r).all():
            raise RuntimeError("Nonfinite refinement residual")
        return r

    # For a zero RHS the exact answer and all residuals are zero.
    scale = norm(rhs) or 1.0
    r = residual(x, low)
    before = norm(r) / scale
    for k in range(steps):
        if k:
            r = residual(x, low)
        peak = np.max(np.abs(r))
        if peak == 0:
            unchanged = True
            break
        # A power of two keeps tiny corrections above the absolute GMRES
        # stopping threshold without adding a rounding error to the data.
        shift = -int(np.frexp(peak)[1])
        try:
            correction = solve_correction(np.ldexp(r, shift))
        except RuntimeError as exc:
            raise RuntimeError(f"Refinement correction {k + 1} failed: {exc}") from exc
        iterations.append(correction.iterations)
        delta = np.ldexp(correction.increment, -shift)
        x, low, unchanged = _update(x, low, delta)
        if bool(unchanged):
            break

    # Report the residual of the returned FP64 vector, without its discarded tail.
    x = np.asarray(x)
    after = norm(residual(x, zero)) / scale
    return x, Refinement(tuple(iterations), bool(unchanged), before, after)
