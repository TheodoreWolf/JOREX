"""Preconditioned Krylov solvers for toroidal mode families, in JAX FP64."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import hijax

from .krylov import bicgstab, gmres, validate_krylov
from .loops import _bdims_at_front, _HiPrim, _instantiate_zeros, _unmap_avals, _vmap_rule
from .radial import (
    ModeFamilies,
    _build_families,
    _build_transpose_families,
    apply,
    build_preconditioner,
    harmonic_counts,
    partition,
)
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


class LinearSolveError(RuntimeError):
    """The numerical solve failed and a smaller physical step may recover."""


@dataclass(frozen=True)
class NewtonHistory:
    """Accepted outer residuals, correction iteration counts and line search scales."""

    linear_iterations: tuple[int, ...]
    relative_residuals: tuple[float, ...]
    damping: tuple[float, ...]
    predictor_initial_residual: float = 0.0


@dataclass(frozen=True)
class Solve:
    """Step increment and total Krylov iterations.

    For Newton, the two Krylov residuals refer to the last correction. The
    outer convergence test is in ``newton.relative_residuals``. An optional
    ``linear_residual`` always evaluates the original linearized equations.
    """

    increment: np.ndarray
    iterations: int
    initial_residual: float
    residual: float
    refinement: Refinement | None = None
    linear_residual: LinearResidual | None = None
    newton: NewtonHistory | None = None


def _finite(x):
    if isinstance(x, jax.Array):
        return bool(jnp.isfinite(x).all())
    return np.isfinite(x).all()


def _validate_matrix(matrix):
    harmonic_counts(matrix.blocksize[0])
    counts = np.diff(matrix.indptr)
    if (
        not matrix.has_canonical_format
        or matrix.blocksize[0] != matrix.blocksize[1]
        or matrix.shape[0] != matrix.shape[1]
        or not counts.size
        or counts.min() < 1
    ):
        raise ValueError("Expected a square canonical field-block BSR with no empty rows")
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


def _krylov_mv(matvec, factors, rhs, *, restart, max_iter, rtol, atol, krylov="gmres"):
    """Use the same left scaling and initial guess across Krylov methods."""
    validate_krylov(krylov, factors.groups)
    if factors.groups.direct:
        # The coupled matrix has already been factored. apply includes a
        # residual correction in the original equations.
        x = apply(factors, rhs)
        initial = jnp.linalg.norm(rhs)
        error = jnp.linalg.norm(rhs - matvec(x))
        finite = jnp.isfinite(error) & jnp.all(jnp.isfinite(x))
        converged = error <= jnp.maximum(atol, rtol * initial)
        status = jnp.where(finite, jnp.where(converged, 0, 5), 4).astype(jnp.int32)
        return x, jnp.int32(0), initial, error, status
    b = apply(factors, rhs)

    def operator(x):
        return apply(factors, matvec(x))

    if krylov == "bicgstab":
        return bicgstab(operator, b, max_iter=max_iter, rtol=rtol, atol=atol)
    return gmres(
        operator,
        b,
        restart=restart,
        max_iter=max_iter,
        rtol=rtol,
        atol=atol,
        flexible=krylov == "fgmres",
    )


def _krylov_device(operator, factors, rhs, *, restart, max_iter, rtol, atol, krylov="gmres"):
    return _krylov_mv(
        lambda v: _matvec(operator, v),
        factors,
        rhs,
        restart=restart,
        max_iter=max_iter,
        rtol=rtol,
        atol=atol,
        krylov=krylov,
    )


def _scaled_krylov(mv, factors, b, *, restart, max_iter, rtol, atol, krylov="gmres"):
    """Solve mv(x) = b with peak rescaling, zero fast-path, and NaN on non-convergence."""
    peak = jnp.max(jnp.abs(b))
    is_zero = peak == 0.0
    safe_peak = jnp.where((peak > 0.0) & jnp.isfinite(peak), peak, 1.0)
    y, _iters, _init, _err, status = _krylov_mv(
        mv,
        factors,
        b / safe_peak,
        restart=restart,
        max_iter=max_iter,
        rtol=rtol,
        atol=atol,
        krylov=krylov,
    )
    y_scaled = jnp.where(status == 0, y * safe_peak, jnp.nan)
    return jnp.where(is_zero, jnp.zeros_like(b), y_scaled)


def solve_linear_device(
    data,
    cols,
    gather,
    rhs,
    slots,
    *,
    rings,
    pad,
    ring_blocks,
    block_width,
    restart=20,
    max_iter=200,
    rtol=1e-8,
    atol=1e-36,
    transpose_rtol=None,
    factors=None,
    mode_families=None,
    krylov="gmres",
):
    """Solve A x = rhs in pure JAX with reverse-mode AD via custom_linear_solve.

    Forward solves A x = rhs with a left-preconditioned Krylov solve (returning
    NaN entries if it does not converge before max_iter or encounters a
    breakdown/non-finite residual). Reverse-mode AD solves A^T lam = ct with the
    transposed radial block-tridiagonal preconditioner, avoiding backprop
    through Krylov iteration or preconditioner factorizations.
    """
    operator = (data, cols, gather)
    data_const = jax.lax.stop_gradient(data)
    fac_const = None if factors is None else jax.lax.stop_gradient(factors)
    validate_krylov(krylov, mode_families)
    t_rtol = rtol if transpose_rtol is None else transpose_rtol

    def matvec(x):
        return _matvec(operator, x)

    def forward_solve(mv, b):
        fac = (
            fac_const
            if fac_const is not None
            else _build_families(
                data_const,
                slots,
                rings=rings,
                pad=pad,
                ring_blocks=ring_blocks,
                block_width=block_width,
                mode_families=mode_families,
            )
        )
        x, _iters, _init, _err, status = _krylov_mv(
            mv, fac, b, restart=restart, max_iter=max_iter, rtol=rtol, atol=atol, krylov=krylov
        )
        return jnp.where(status == 0, x, jnp.nan)

    def transpose_solve(vm, b):
        # Scale cotangents so tiny/huge loss gradients stay in FP64's well-scaled range.
        factors_t = _build_transpose_families(
            data_const,
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=ring_blocks,
            block_width=block_width,
            mode_families=mode_families,
        )
        return _scaled_krylov(
            vm,
            factors_t,
            b,
            restart=restart,
            max_iter=max_iter,
            rtol=t_rtol,
            atol=atol,
            krylov=krylov,
        )

    return jax.lax.custom_linear_solve(
        matvec, rhs, solve=forward_solve, transpose_solve=transpose_solve
    )


class _LinearSolveInfoPrim(_HiPrim):
    """HiPrim for A x = rhs returning (x, iters, status) with implicit JVP/VJP/vmap."""

    def __init__(self, fwd, bwd, jvp_fn, in_avals, out_aval):
        self.in_avals, self.out_aval = in_avals, out_aval
        self.params = {"fwd": fwd, "bwd": bwd, "jvp_fn": jvp_fn}
        super().__init__()

    def expand(self, *args):
        return self.fwd(*args)[0]

    def vjp_fwd(self, _nzs_in, /, *args):
        return self.fwd(*args)

    def vjp_bwd_retval(self, res, g):
        g_x, _, _ = _instantiate_zeros(g)
        return self.bwd(res, g_x)

    def jvp(self, primals, tangents):
        data_in, rhs_in, fac_in = primals
        d_data, d_rhs, _ = _instantiate_zeros(tangents)
        out, dx = self.jvp_fn(data_in, rhs_in, fac_in, d_data, d_rhs)
        return out, (dx, hijax.Zero(self.out_aval[1]), hijax.Zero(self.out_aval[2]))

    def batch(self, axis_data, args, dims):
        if not jax.tree.leaves(dims):
            return self(*args), jax.tree.map(lambda _: None, self.out_aval)
        args = _bdims_at_front(axis_data, args, dims)
        in_avals = jax.tree.map(jax.typeof, args)
        out_dims = jax.tree.map(lambda _: 0, self.out_aval)
        out_aval = _unmap_avals(axis_data, self.out_aval, out_dims)
        fwd = _vmap_rule(axis_data, self.fwd, 0, 0)
        bwd = _vmap_rule(axis_data, self.bwd, 0, 0)
        jvp_fn = _vmap_rule(axis_data, self.jvp_fn, 0, 0)
        prim = _LinearSolveInfoPrim(fwd, bwd, jvp_fn, in_avals, out_aval)
        return prim(*args), out_dims


def solve_linear_device_with_info(
    data,
    cols,
    gather,
    rhs,
    slots,
    *,
    rings,
    pad,
    ring_blocks,
    block_width,
    restart=20,
    max_iter=200,
    rtol=1e-8,
    atol=1e-36,
    transpose_rtol=None,
    factors=None,
    mode_families=None,
    krylov="gmres",
):
    """Solve A x = rhs returning ``(x, iters, status)`` with implicit JVP/VJP/vmap.

    Reuses ``factors`` when supplied (detached via ``stop_gradient``). Sets ``x``
    to NaN if ``status != 0`` so non-convergence never silently propagates.
    """
    validate_krylov(krylov, mode_families)
    t_rtol = rtol if transpose_rtol is None else transpose_rtol
    if factors is None:
        fac = _build_families(
            jax.lax.stop_gradient(data),
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=ring_blocks,
            block_width=block_width,
            mode_families=mode_families,
        )
    else:
        fac = jax.lax.stop_gradient(factors)
    fac_flat, fac_tree = jax.tree.flatten(fac)
    fac_avals = tuple(jax.typeof(leaf) for leaf in fac_flat)

    def fwd(data_in, rhs_in, fac_in):
        fac_obj = jax.tree.unflatten(fac_tree, fac_in)
        op = (data_in, cols, gather)
        x, iters, _init, _err, status = _krylov_mv(
            lambda v: _matvec(op, v),
            fac_obj,
            rhs_in,
            restart=restart,
            max_iter=max_iter,
            rtol=rtol,
            atol=atol,
            krylov=krylov,
        )
        x_safe = jnp.where(status == 0, x, jnp.nan)
        return (x_safe, iters, status), (data_in, x_safe)

    def bwd(res, g_x):
        data_in, x_safe = res
        data_c = jax.lax.stop_gradient(data_in)
        factors_t = _build_transpose_families(
            data_c,
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=ring_blocks,
            block_width=block_width,
            mode_families=mode_families,
        )
        vm = lambda v: jax.linear_transpose(lambda x_: _matvec((data_c, cols, gather), x_), x_safe)(
            v
        )[0]
        lam = _scaled_krylov(
            vm,
            factors_t,
            g_x,
            restart=restart,
            max_iter=max_iter,
            rtol=t_rtol,
            atol=atol,
            krylov=krylov,
        )
        _, vjp_mv = jax.vjp(lambda d: _matvec((d, cols, gather), x_safe), data_in)
        (g_data,) = vjp_mv(-lam)
        g_fac = [jnp.zeros(aval.shape, aval.dtype) for aval in fac_avals]
        return g_data, lam, g_fac

    def jvp_fn(data_in, rhs_in, fac_in, d_data, d_rhs):
        out, _ = fwd(data_in, rhs_in, fac_in)
        x_safe = out[0]
        fac_obj = jax.tree.unflatten(fac_tree, fac_in)
        t_rhs = d_rhs - _matvec((d_data, cols, gather), x_safe)
        dx = _scaled_krylov(
            lambda v: _matvec((data_in, cols, gather), v),
            fac_obj,
            t_rhs,
            restart=restart,
            max_iter=max_iter,
            rtol=rtol,
            atol=atol,
            krylov=krylov,
        )
        return out, dx

    args = (data, rhs, fac_flat)
    in_avals = jax.tree.map(jax.typeof, args)
    out_aval = (
        in_avals[1],
        jax.core.ShapedArray(shape=(), dtype=jnp.int32),
        jax.core.ShapedArray(shape=(), dtype=jnp.int32),
    )
    return _LinearSolveInfoPrim(fwd, bwd, jvp_fn, in_avals, out_aval)(*args)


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
    krylov="gmres",
):
    """Single pure-JAX solve entry point combining Krylov iteration and optional refinement."""
    x, iters, initial, error, status = _krylov_device(
        operator,
        factors,
        rhs,
        restart=restart,
        max_iter=max_iter,
        rtol=rtol,
        atol=atol,
        krylov=krylov,
    )
    if not refinement_steps:
        return x, iters, initial, error, status, None

    def correct(b):
        return _krylov_device(
            operator,
            factors,
            b,
            restart=corr_restart,
            max_iter=corr_max_iter,
            rtol=rtol,
            atol=atol,
            krylov=krylov,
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
    static_argnames=(
        "krylov",
        "restart",
        "max_iter",
        "refinement_steps",
        "corr_restart",
        "corr_max_iter",
    ),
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


@dataclass(frozen=True)
class _SessionLayout:
    blocksize: tuple[int, int]
    ring_blocks: int | None
    families: ModeFamilies | None
    restart: int
    max_iter: int
    krylov: str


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
            and not (self._layout.families and self._layout.families.direct)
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
        limit = self._layout.max_iter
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
        ring_blocks=None,
        *,
        restart=20,
        max_iter=200,
        rtol=1e-8,
        refinement_steps=0,
        correction_restart=None,
        correction_max_iter=None,
        mode_families=None,
        krylov="gmres",
    ):
        validate_krylov(krylov, mode_families)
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
        layout = _SessionLayout(
            matrix.blocksize, ring_blocks, mode_families, restart, max_iter, krylov
        )
        if self._layout is None:
            self._layout = layout
            self._ptr = matrix.indptr.copy()
            self._col = matrix.indices.copy()
        elif (
            self._layout != layout
            or not np.array_equal(self._ptr, matrix.indptr)
            or not np.array_equal(self._col, matrix.indices)
        ):
            raise ValueError("Solver sessions require a fixed matrix structure and Krylov settings")

        reuse = not self._new_block and self._can_reuse()
        if not reuse:
            # Drop the old device buffers before allocating the next ring
            # factors. The 4,050-element mesh needs tens of GiB per set.
            # A failed refresh leaves the counts unchanged, so a retry
            # will also enter the refresh branch.
            self._factors = None
        extra = {}
        if krylov != "gmres":
            extra["krylov"] = krylov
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
        krylov="gmres",
    ):
        operator = _operator(matrix, cached_structure=self._structure)
        if self._structure is None:
            self._structure = operator[1:]
        if reuse:
            factors = self._factors
        else:
            if self._partitioned is None:
                rings, pad, slots = partition(
                    matrix, ring_blocks, mode_families=self._layout.families
                )
                self._partitioned = (rings, pad, jax.device_put(slots))
            factors = build_preconditioner(
                matrix,
                ring_blocks,
                operator[0],
                partitioned=self._partitioned,
                mode_families=self._layout.families,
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
            krylov=krylov,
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
        raise LinearSolveError("Nonfinite rechecked preconditioned residual")
    # Krylov iteration starts from M^{-1}b, so the denominator is the residual
    # at that guess for the predictor, even after Newton corrections.
    initial = (
        result.initial_residual
        if result.newton is None
        else result.newton.predictor_initial_residual
    )
    return LinearResidual(float(rhs_norm), float(res_norm), initial, preconditioned)


def solve(
    matrix,
    rhs,
    ring_blocks=None,
    *,
    restart=20,
    max_iter=200,
    rtol=1e-8,
    atol=1e-36,
    refinement_steps=0,
    correction_restart=None,
    correction_max_iter=None,
    mode_families=None,
    krylov="gmres",
):
    """Solve A dx = rhs with JOREK's strict iterations < max_iter rule.

    Omit ring_blocks to infer a band ordering from the sparse graph.
    ModeFamilies.coupled(n_tor) uses full block LU with a checked residual.
    Choose gmres, fgmres or bicgstab. BiCGSTAB uses a fixed workspace.
    Each refinement pass defaults to the primary Krylov basis size and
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
    validate_krylov(krylov, mode_families)
    operator = _operator(matrix)
    factors = build_preconditioner(matrix, ring_blocks, operator[0], mode_families=mode_families)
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
        krylov=krylov,
    )


def _status_message(status, iterations, max_iter, krylov="gmres"):
    if status == 1:
        return "Nonfinite preconditioned residual"
    if status == 2:
        return f"{krylov.upper()} breakdown at iteration {iterations}"
    if status == 3:
        return f"{krylov.upper()} did not converge before the JOREK iteration limit ({max_iter})"
    if status == 4:
        return "Nonfinite linear solve increment"
    if status == 5:
        return "Coupled direct solve did not meet the residual tolerance"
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
    *,
    krylov="gmres",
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
        krylov=krylov,
    )
    status_int = int(status)
    iters_int = int(iterations)
    if status_int:
        raise LinearSolveError(_status_message(status_int, iters_int, max_iter, krylov))
    refinement = None
    if ref_out is not None:
        ref_iters, ref_count, unchanged, before, after, fail_step, fail_code, fail_iter = ref_out
        fail_code_int = int(fail_code)
        if fail_code_int == 5:
            raise LinearSolveError("Nonfinite refinement residual")
        if fail_code_int:
            msg = _status_message(fail_code_int, int(fail_iter), corr_max_iter, krylov)
            raise LinearSolveError(f"Refinement correction {int(fail_step)} failed: {msg}")
        count = int(ref_count)
        refinement = Refinement(
            tuple(int(v) for v in np.asarray(ref_iters)[:count]),
            bool(unchanged),
            float(before),
            float(after),
        )
    increment = np.asarray(x)
    return Solve(increment, iters_int, float(initial), float(error), refinement=refinement)
