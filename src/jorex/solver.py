"""Left-preconditioned restarted GMRES for three-harmonic circular meshes, in JAX FP64."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import numpy as np

from .radial import apply, build_preconditioner, partition
from .refinement import Refinement, compensated_residual, refine_device


@dataclass(frozen=True)
class LinearResidual:
    """Direct check of the assembled system, before freezing any modes."""

    rhs_norm: float
    residual_norm: float
    initial_preconditioned_norm: float
    preconditioned_norm: float | None

    @property
    def relative(self) -> float | None:
        return self.residual_norm / self.rhs_norm if self.rhs_norm else None

    @property
    def relative_preconditioned(self) -> float | None:
        if self.preconditioned_norm is None or self.initial_preconditioned_norm == 0:
            return None
        return self.preconditioned_norm / self.initial_preconditioned_norm


@dataclass(frozen=True)
class Solve:
    """GMRES statistics for the original RHS, plus optional correction statistics."""

    increment: np.ndarray
    iterations: int
    initial_residual: float
    residual: float
    refinement: Refinement | None = None
    linear_residual: LinearResidual | None = None


def _finite(x):
    if isinstance(x, jax.Array):
        return bool(jnp.isfinite(x).all())
    return np.isfinite(x).all()


def _validate_matrix(matrix):
    counts = np.diff(matrix.indptr)
    if (
        not matrix.has_canonical_format
        or matrix.blocksize not in ((18, 18), (24, 24))
        or matrix.shape[0] != matrix.shape[1]
        or not counts.size
        or counts.min() < 1
    ):
        raise ValueError("Expected a square canonical 18x18 or 24x24 BSR with no empty rows")
    if matrix.dtype != np.float64 or not _finite(matrix.data):
        raise ValueError("Expected finite double-precision entries")
    return counts


def _operator(matrix, *, cached_structure=None):
    """Give each row a fixed reduction order, including on the GPU."""
    if cached_structure is not None:
        if matrix.dtype != np.float64 or not _finite(matrix.data):
            raise ValueError("Expected finite double-precision entries")
        cols, gather = cached_structure
        return (jax.device_put(matrix.data), cols, gather)
    counts = _validate_matrix(matrix)
    # A final, zero block is the padding value. Only the indices and the
    # block products are padded. The matrix itself stays sparse.
    slots = np.arange(counts.max(), dtype=np.int32)
    gather = np.where(
        slots < counts[:, None], matrix.indptr[:-1, None] + slots, len(matrix.indices)
    )
    return jax.device_put((matrix.data, matrix.indices, gather))


def _matvec(operator, vector):
    data, cols, gather = operator
    terms = jnp.einsum("bij,bj->bi", data, vector.reshape(-1, data.shape[-1])[cols])
    terms = jnp.pad(terms, ((0, 1), (0, 0)))
    return jnp.sum(terms[gather], axis=1).ravel()


def _residual(operator, factors, b, x):
    # Match the subtraction order in JOREK's mod_gmres2.f90.
    r = b - apply(factors, _matvec(operator, x))
    return r, jnp.linalg.norm(r)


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


def _cycle(operator, factors, r, rho, threshold, limit, *, m):
    """Run one Krylov cycle on device, stopping at the first passing iteration."""
    basis = jnp.zeros((m + 1, r.size)).at[0].set(r / rho)
    h = jnp.eye(m)
    g = jnp.zeros(m + 1).at[0].set(rho)
    rotations = jnp.zeros((m, 2))

    def active(state):
        j, _, _, g, _ = state
        return (j < limit) & (jnp.abs(g[j]) >= threshold)

    def step(state):
        j, basis, h, g, rot = state
        v = apply(factors, _matvec(operator, basis[j]))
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
        return j + 1, basis, h, g, rot

    used, basis, h, g, _ = jax.lax.while_loop(active, step, (0, basis, h, g, rotations))
    # Unused columns are the identity so this solve has a fixed JIT shape.
    y = la.solve_triangular(h, jnp.where(jnp.arange(m) < used, g[:-1], 0.0))
    return y @ basis[:-1], used, jnp.abs(g[used])


def _gmres_device(operator, factors, rhs, *, restart, max_iter, rtol, atol):
    """Pure-JAX restarted GMRES using lax.while_loop without host syncs."""
    m = min(restart, max_iter)
    b = apply(factors, rhs)
    x0 = b
    r0, rho0 = _residual(operator, factors, b, x0)
    initial = rho0
    threshold = jnp.maximum(atol, rtol * initial)
    init_finite = jnp.isfinite(rho0)
    init_status = jnp.where(init_finite, jnp.int32(0), jnp.int32(1))
    init_done = (~init_finite) | (rho0 < threshold)

    def cond(carry):
        _x, _r, _rho, iters, _error, _status, done = carry
        return (~done) & (iters < max_iter)

    def body(carry):
        x, r, rho, iters, _error, _status, _done = carry
        limit = jnp.minimum(m, max_iter - iters)
        dx, used, estimate = _cycle(operator, factors, r, rho, threshold, limit, m=m)
        x_new = x + dx
        iters_new = iters + used
        bad_cycle = (~jnp.isfinite(estimate)) | (used == 0)
        converged = estimate < threshold
        need_residual = (~bad_cycle) & (~converged) & (iters_new < max_iter)

        def next_residual(_):
            r_next, rho_next = _residual(operator, factors, b, x_new)
            res_finite = jnp.isfinite(rho_next)
            st = jnp.where(res_finite, jnp.int32(0), jnp.int32(1))
            dn = (~res_finite) | (rho_next < threshold)
            return r_next, rho_next, rho_next, st, dn

        def finish_cycle(_):
            st = jnp.where(bad_cycle, jnp.int32(2), jnp.int32(0))
            return r, rho, estimate, st, jnp.bool_(True)

        r_out, rho_out, error_out, status_out, done_out = jax.lax.cond(
            need_residual, next_residual, finish_cycle, None
        )
        return x_new, r_out, rho_out, iters_new, error_out, status_out, done_out

    x, _r, _rho, iters, error, status, _done = jax.lax.while_loop(
        cond, body, (x0, r0, rho0, jnp.int32(0), rho0, init_status, init_done)
    )
    status = jnp.where((status == 0) & (iters >= max_iter), jnp.int32(3), status)
    status = jnp.where((status == 0) & (~jnp.all(jnp.isfinite(x))), jnp.int32(4), status)
    return x, iters, initial, error, status


def _solve_device(
    operator,
    factors,
    rhs,
    rtol,
    atol,
    *,
    restart,
    max_iter,
    refinement_steps,
    corr_restart,
    corr_max_iter,
):
    """Single pure-JAX solve entry point combining GMRES and optional refinement."""
    x, iters, initial, error, status = _gmres_device(
        operator, factors, rhs, restart=restart, max_iter=max_iter, rtol=rtol, atol=atol
    )
    if not refinement_steps:
        return x, iters, initial, error, status, None

    def correct(b):
        return _gmres_device(
            operator,
            factors,
            b,
            restart=corr_restart,
            max_iter=corr_max_iter,
            rtol=rtol,
            atol=atol,
        )

    def run_refine(_):
        return refine_device(operator, rhs, x, correct, steps=refinement_steps)

    def skip_refine(_):
        zero_f = jnp.float64(0.0)
        zero_i = jnp.int32(0)
        return (
            x,
            jnp.zeros(refinement_steps, dtype=jnp.int32),
            zero_i,
            jnp.bool_(False),
            zero_f,
            zero_f,
            zero_i,
            zero_i,
            zero_i,
        )

    ref_out = jax.lax.cond(status == 0, run_refine, skip_refine, None)
    return ref_out[0], iters, initial, error, status, ref_out[1:]


_jit_solve_device = partial(
    jax.jit,
    static_argnames=("restart", "max_iter", "refinement_steps", "corr_restart", "corr_max_iter"),
)(_solve_device)


def _linear_residual_device(operator, rhs, x, factors=None):
    residual = compensated_residual(operator, rhs, x, jnp.zeros_like(x))
    rhs_norm = jnp.linalg.norm(rhs)
    res_norm = jnp.linalg.norm(residual)
    if factors is None:
        return rhs_norm, res_norm, None
    return rhs_norm, res_norm, jnp.linalg.norm(apply(factors, residual))


_jit_linear_residual = jax.jit(_linear_residual_device)


def _validate_correction_limits(restart, max_iter, refinement_steps):
    for name, value in (("restart", restart), ("iteration limit", max_iter)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
            or not refinement_steps
        ):
            raise ValueError(
                f"A correction {name} requires a positive integer and enabled refinement"
            )


def _validate_rhs(
    matrix,
    rhs,
    restart,
    max_iter,
    rtol=1e-8,
    atol=1e-36,
    refinement_steps=0,
    correction_restart=None,
    correction_max_iter=None,
):
    if restart < 1 or max_iter < 1 or not (0 < rtol < 1) or not (0 < atol < np.inf):
        raise ValueError("Invalid GMRES limits")
    if not isinstance(refinement_steps, (int, np.integer)) or refinement_steps < 0:
        raise ValueError("Expected a nonnegative integer refinement limit")
    _validate_correction_limits(correction_restart, correction_max_iter, refinement_steps)
    if rhs.shape != (matrix.shape[0],) or rhs.dtype != np.float64 or not _finite(rhs):
        raise ValueError("Expected a finite FP64 RHS vector of the same length as the matrix")


def _check_iterations(iterations, max_iter):
    # JOREK's mod_sparse.f90 tests iter_gmres < iter_max after GMRES returns.
    # A residual first below tolerance on the last iteration still fails.
    if iterations >= max_iter:
        raise RuntimeError(f"GMRES did not converge before the JOREK iteration limit ({max_iter})")


class SolverSession:
    """Keep one trajectory's factors, following JOREK's mod_sparse.f90.

    Create a new session when starting a run or restarting a checkpoint.
    Only the preconditioner can be reused. GMRES sees the new operator
    and right-hand side on every call.
    """

    def __init__(self, iter_precon=10, max_steps_no_update=10_000_000):
        if iter_precon < 0 or max_steps_no_update < 0:
            raise ValueError("Preconditioner limits must be nonnegative")
        self.iter_precon = iter_precon
        self.max_steps_no_update = max_steps_no_update
        self.steps_since_update = 0
        self.factorizations = 0
        self._last = iter_precon
        self._previous = 0
        self._layout = None
        self._factors = None
        self._structure = None
        self._partitioned = None
        self._new_block = False

    def reuse_history(self):
        """Return the counters that determine the next preconditioner refresh."""
        return {
            "factorizations": self.factorizations,
            "steps_since_update": self.steps_since_update,
            "previous": self._previous,
            "last": self._last,
        }

    def _can_reuse(self):
        return (
            self.factorizations > 0
            and self._last + self._previous <= 2 * self.iter_precon
            and self.steps_since_update < self.max_steps_no_update
        )

    @contextmanager
    def _pending_step(self, *, new_block=False):
        """Count a solve only if the requested checks and field update succeed."""
        before = self.reuse_history()
        # The first step of a new tstep_n block always refreshes. On
        # rejection the caller may retry at the old dt, which still needs
        # its old factors. Ordinary refreshes can release them immediately.
        preserve = new_block and self._can_reuse()
        previous = self._factors if preserve else None
        self._new_block = new_block
        try:
            yield
        except BaseException:
            if preserve or self.factorizations != before["factorizations"]:
                self._factors = previous
            self.factorizations = before["factorizations"]
            self.steps_since_update = before["steps_since_update"]
            self._previous = before["previous"]
            self._last = before["last"]
            raise
        finally:
            self._new_block = False

    def restore_reuse_history(self, *, factorizations, steps_since_update, previous, last):
        """Restore the counters after replaying a checkpoint's last refresh."""
        if self.factorizations != 1 or self.steps_since_update != 0 or self._layout is None:
            raise ValueError("Expected exactly one replayed refresh")
        limit = self._layout[-1]
        if (
            any(type(i) is not int for i in (factorizations, steps_since_update, previous, last))
            or factorizations < 1
            or not 0 <= steps_since_update <= self.max_steps_no_update
            or not 0 <= last < limit
            or not 0 <= previous < max(limit, self.iter_precon + 1)
            or (not steps_since_update and last != self._last)
            or (steps_since_update == 1 and previous != self._last)
        ):
            raise ValueError("Invalid preconditioner history")
        self.factorizations = factorizations
        self.steps_since_update = steps_since_update
        self._previous, self._last = previous, last

    def _preconditioned_norm(self, residual):
        return float(jnp.linalg.norm(apply(self._factors, residual)))

    def solve(
        self,
        matrix,
        rhs,
        ring_blocks,
        *,
        restart=20,
        max_iter=200,
        rtol=1e-8,
        refinement_steps=0,
        correction_restart=None,
        correction_max_iter=None,
    ):
        _validate_rhs(
            matrix,
            rhs,
            restart,
            max_iter,
            rtol=rtol,
            refinement_steps=refinement_steps,
            correction_restart=correction_restart,
            correction_max_iter=correction_max_iter,
        )
        layout = (matrix.blocksize, ring_blocks, restart, max_iter)
        if self._layout is None:
            self._layout = layout
            self._ptr = matrix.indptr.copy()
            self._col = matrix.indices.copy()
        elif (
            self._layout != layout
            or not np.array_equal(self._ptr, matrix.indptr)
            or not np.array_equal(self._col, matrix.indices)
        ):
            raise ValueError("Solver sessions require a fixed matrix structure and GMRES limits")

        reuse = not self._new_block and self._can_reuse()
        if not reuse:
            # Drop the old device buffers before allocating the next ring
            # factors. The 4,050-element mesh needs tens of GiB per set.
            # A failed refresh leaves the counts unchanged, so a retry
            # will also enter the refresh branch.
            self._factors = None
        extra = {}
        if rtol != 1e-8:
            extra["rtol"] = rtol
        if correction_restart is not None:
            extra["correction_restart"] = int(correction_restart)
        if correction_max_iter is not None:
            extra["correction_max_iter"] = int(correction_max_iter)
        result = self._step(
            matrix, rhs, ring_blocks, restart, max_iter, reuse, refinement_steps, **extra
        )
        # Correction equations reuse these factors and do not count as timesteps.
        self._previous, self._last = self._last, result.iterations
        self.steps_since_update = self.steps_since_update + 1 if reuse else 0
        self.factorizations += int(not reuse)
        return result

    def _step(
        self,
        matrix,
        rhs,
        ring_blocks,
        restart,
        max_iter,
        reuse,
        refinement_steps,
        *,
        rtol=1e-8,
        correction_restart=None,
        correction_max_iter=None,
    ):
        operator = _operator(matrix, cached_structure=self._structure)
        if self._structure is None:
            self._structure = operator[1:]
        if reuse:
            factors = self._factors
        else:
            if self._partitioned is None:
                rings, pad, slots = partition(matrix, ring_blocks)
                self._partitioned = (rings, pad, jax.device_put(slots))
            factors = build_preconditioner(
                matrix, ring_blocks, operator[0], partitioned=self._partitioned
            )
        result = _solve(
            operator,
            factors,
            rhs,
            restart,
            max_iter,
            rtol,
            1e-36,
            refinement_steps,
            correction_restart,
            correction_max_iter,
        )
        self._factors = factors
        return result


def measure_linear_residual(matrix, rhs, result, session=None):
    """Recompute b-Ax with compensated products on the actual FP64 increment.

    Supply only the session that produced this result, before the next solve.
    """
    structure = (
        session._structure
        if isinstance(session, SolverSession)
        and session._structure is not None
        and np.array_equal(session._ptr, matrix.indptr)
        and np.array_equal(session._col, matrix.indices)
        else None
    )
    op = _operator(matrix, cached_structure=structure)
    factors = (
        session._factors
        if isinstance(session, SolverSession) and session._factors is not None
        else None
    )
    rhs_norm, res_norm, prec_norm = _jit_linear_residual(
        op, jax.device_put(rhs), jax.device_put(result.increment), factors
    )
    preconditioned = None if prec_norm is None else float(prec_norm)
    if preconditioned is not None and not np.isfinite(preconditioned):
        raise RuntimeError("Nonfinite rechecked preconditioned residual")
    return LinearResidual(float(rhs_norm), float(res_norm), result.initial_residual, preconditioned)


def solve(
    matrix,
    rhs,
    ring_blocks,
    *,
    restart=20,
    max_iter=200,
    rtol=1e-8,
    atol=1e-36,
    refinement_steps=0,
    correction_restart=None,
    correction_max_iter=None,
):
    """Solve A dx = rhs with JOREK's strict iterations < max_iter rule.

    Each refinement pass defaults to the primary GMRES basis size and
    strict limit. Override these with correction_restart and
    correction_max_iter without changing primary acceptance.
    """
    _validate_rhs(
        matrix,
        rhs,
        restart,
        max_iter,
        rtol,
        atol,
        refinement_steps,
        correction_restart,
        correction_max_iter,
    )
    operator = _operator(matrix)
    factors = build_preconditioner(matrix, ring_blocks, operator[0])
    return _solve(
        operator,
        factors,
        rhs,
        restart,
        max_iter,
        rtol,
        atol,
        refinement_steps,
        correction_restart,
        correction_max_iter,
    )


def _status_message(status, iterations, max_iter):
    if status == 1:
        return "Nonfinite preconditioned residual"
    if status == 2:
        return f"GMRES breakdown at iteration {iterations}"
    if status == 3:
        return f"GMRES did not converge before the JOREK iteration limit ({max_iter})"
    if status == 4:
        return "Nonfinite GMRES increment"
    return None


def _solve(
    operator,
    factors,
    rhs,
    restart,
    max_iter,
    rtol,
    atol,
    refinement_steps,
    correction_restart=None,
    correction_max_iter=None,
):
    corr_restart = correction_restart or restart
    corr_max_iter = correction_max_iter or max_iter
    x, iterations, initial, error, status, ref_out = _jit_solve_device(
        operator,
        factors,
        jax.device_put(rhs),
        jnp.float64(rtol),
        jnp.float64(atol),
        restart=int(restart),
        max_iter=int(max_iter),
        refinement_steps=int(refinement_steps),
        corr_restart=int(corr_restart),
        corr_max_iter=int(corr_max_iter),
    )
    status_int = int(status)
    iters_int = int(iterations)
    if status_int:
        raise RuntimeError(_status_message(status_int, iters_int, max_iter))
    refinement = None
    if ref_out is not None:
        ref_iters, ref_count, unchanged, before, after, fail_step, fail_code, fail_iter = ref_out
        fail_code_int = int(fail_code)
        if fail_code_int == 5:
            raise RuntimeError("Nonfinite refinement residual")
        if fail_code_int:
            msg = _status_message(fail_code_int, int(fail_iter), corr_max_iter)
            raise RuntimeError(f"Refinement correction {int(fail_step)} failed: {msg}")
        count = int(ref_count)
        refinement = Refinement(
            tuple(int(v) for v in np.asarray(ref_iters)[:count]),
            bool(unchanged),
            float(before),
            float(after),
        )
    increment = np.asarray(x)
    return Solve(increment, iters_int, float(initial), float(error), refinement=refinement)
