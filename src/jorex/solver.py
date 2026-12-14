"""Left-preconditioned restarted GMRES for three-harmonic circular meshes, in JAX FP64."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import numpy as np
from scipy.linalg import norm

from .radial import apply, build_preconditioner
from .refinement import Refinement, compensated_residual, refine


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


def _operator(matrix):
    """Give each row a fixed reduction order, including on the GPU."""
    counts = _validate_matrix(matrix)
    # A final, zero block is the padding value. Only the indices and the
    # block products are padded. The matrix itself stays sparse.
    slots = np.arange(counts.max(), dtype=np.int32)
    gather = np.where(
        slots < counts[:, None], matrix.indptr[:-1, None] + slots, len(matrix.indices)
    )
    return jax.device_put((matrix.data, matrix.indices, gather))


@jax.jit
def _matvec(operator, vector):
    data, cols, gather = operator
    terms = jnp.einsum("bij,bj->bi", data, vector.reshape(-1, data.shape[-1])[cols])
    terms = jnp.pad(terms, ((0, 1), (0, 0)))
    return jnp.sum(terms[gather], axis=1).ravel()


@jax.jit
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


@partial(jax.jit, static_argnames=("m",))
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
        operator = _operator(matrix)
        factors = self._factors if reuse else build_preconditioner(matrix, ring_blocks, operator[0])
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
    op = _operator(matrix)
    x = result.increment
    residual = compensated_residual(op, rhs, x, np.zeros_like(x))
    preconditioned = None
    if isinstance(session, SolverSession) and session._factors is not None:
        preconditioned = session._preconditioned_norm(residual)
        if preconditioned is not None and not np.isfinite(preconditioned):
            raise RuntimeError("Nonfinite rechecked preconditioned residual")
    return LinearResidual(
        float(norm(rhs)), float(norm(np.asarray(residual))), result.initial_residual, preconditioned
    )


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
    result = _gmres(operator, factors, rhs, restart, max_iter, rtol, atol)
    if not refinement_steps:
        return result

    def correct(b):
        return _gmres(
            operator,
            factors,
            b,
            correction_restart or restart,
            correction_max_iter or max_iter,
            rtol,
            atol,
        )

    x, stats = refine(operator, rhs, result.increment, correct, refinement_steps)
    return replace(result, increment=x, refinement=stats)


def _gmres(operator, factors, rhs, restart, max_iter, rtol, atol):
    b = apply(factors, jax.device_put(rhs))
    x = b
    iterations = 0
    while iterations < max_iter:
        r, rho = _residual(operator, factors, b, x)
        error = float(rho)
        if not np.isfinite(error):
            raise RuntimeError("Nonfinite preconditioned residual")
        if iterations == 0:
            initial = error
            threshold = max(atol, rtol * initial)
        if error < threshold:
            break
        dx, used, estimate = _cycle(
            operator,
            factors,
            r,
            rho,
            threshold,
            min(restart, max_iter - iterations),
            m=min(restart, max_iter),
        )
        x = x + dx
        iterations += int(used)
        error = float(estimate)
        if not np.isfinite(error) or int(used) == 0:
            raise RuntimeError(f"GMRES breakdown at iteration {iterations}")
        if error < threshold:
            break
    _check_iterations(iterations, max_iter)
    increment = np.asarray(x)
    if not np.isfinite(increment).all():
        raise RuntimeError("Nonfinite GMRES increment")
    return Solve(increment, iterations, initial, error)
