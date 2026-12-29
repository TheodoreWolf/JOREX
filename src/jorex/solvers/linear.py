"""Preconditioned Krylov solvers for toroidal mode families, in JAX FP64."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .krylov import _if_needed, bicgstab, gmres, validate_krylov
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

# Verification of a converged solve, see _krylov_mv.
_EQUATION_RTOL = 1.0e-8  # Do not ask more of the original equations than this.
_SLACK = 1.0e2  # Allowance for one harmonic, and for drift of the Krylov estimate.
_CORRECTION_PASSES = 2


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
    """Step increment and Krylov statistics.

    ``residual`` is the Krylov stopping estimate (or direct residual), while
    ``verified_residual`` is ||rhs - A x|| / ||rhs|| recomputed from the
    original equations, each divided by its largest matrix entry, before any
    optional ``refinement``. If the first solution missed the tolerance there,
    ``correction_iterations`` lists the Krylov iterations of each automatic
    correction pass. They are not part of ``iterations``, which JOREK's factor
    reuse rule compares between steps. For Newton both counts cover all the
    corrections and the Krylov residuals refer to the last one. The outer
    convergence test is in ``newton.relative_residuals``. An optional
    ``linear_residual`` always evaluates the original linearized equations.
    """

    increment: np.ndarray
    iterations: int
    initial_residual: float
    residual: float
    refinement: Refinement | None = None
    linear_residual: LinearResidual | None = None
    newton: NewtonHistory | None = None
    verified_residual: float | None = None
    correction_iterations: tuple[int, ...] = ()
    local_error_ratio: float | None = None


def _finite(x):
    if isinstance(x, jax.Array):
        return bool(jnp.isfinite(x).all())
    return np.isfinite(x).all()


def _safe_norm(x, axis=None):
    """Scale-safe Euclidean norm that avoids intermediate underflow and overflow."""
    peak = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    positive = jnp.isfinite(peak) & (peak > 0)
    norm = jnp.linalg.norm(x / jnp.where(positive, peak, 1.0), axis=axis)
    peak_s = jnp.reshape(peak, norm.shape)
    return jnp.where(jnp.isfinite(peak_s), jnp.where(peak_s > 0, peak_s * norm, 0.0), peak_s)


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
    if matrix.dtype != np.float64 or (
        not getattr(matrix, "verified_finite", False) and not _finite(matrix.data)
    ):
        raise ValueError("Expected finite double-precision entries")
    return counts


def _operator(matrix, *, cached_structure=None):
    """Give each row a fixed reduction order, including on the GPU."""
    if cached_structure is not None:
        if matrix.dtype != np.float64 or (
            not getattr(matrix, "verified_finite", False) and not _finite(matrix.data)
        ):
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


def _row_sizes(operator, x, *, transpose=False):
    """Largest entry of each row of A (or A^T), and its sum of absolute terms |A| |x|."""
    data, cols, gather = operator
    n = len(gather)
    index = jnp.arange(n, dtype=jnp.int32)[:, None]
    rows = jnp.zeros(len(cols) + 1, jnp.int32).at[gather].set(index)[:-1]
    source, target, axis = (rows, cols, 1) if transpose else (cols, rows, 2)
    weights = jnp.expand_dims(x.reshape(n, -1)[source], 3 - axis)
    # Reusing |A| for both would store a second copy of the matrix. Neither
    # needs the fixed order of _matvec, whose padding is large near the axis.
    peaks = jnp.max(jnp.abs(data), axis=axis)
    terms = jnp.sum(jnp.abs(data * weights), axis=axis)
    zero = jnp.zeros((n, data.shape[2]), data.dtype)
    return zero.at[target].max(peaks).ravel(), zero.at[target].add(terms).ravel()


class _KrylovResult(NamedTuple):
    x: jax.Array
    iterations: jax.Array  # of the first pass, as JOREK counts them
    initial: jax.Array
    residual: jax.Array  # stopping estimate of the first pass
    status: jax.Array
    verified: jax.Array  # relative residual of the original equations
    corrections: jax.Array  # iterations of each correction pass, or -1


def _krylov_mv(
    matvec,
    factors,
    rhs,
    sizes,
    *,
    restart,
    max_iter,
    rtol,
    atol,
    krylov="gmres",
    precondition=apply,
):
    """Solve A x = rhs with left preconditioning, then verify the original equations.

    The iteration stops on an estimate of ||M^-1 (rhs - A x)|| relative to its
    initial value. Roundoff in M^-1 exceeds that tolerance on fine meshes, where
    it can hide an inaccurate solution or spoil the recomputed norm of a good
    one. So compare rhs - A x with rhs after dividing each row by its largest
    entry, over all equations and for every toroidal harmonic, since a strong
    mean hides errors in a weak mode. A solution that misses the tolerance is
    corrected from its own residual with the same factors, at most
    _CORRECTION_PASSES times. ``sizes(x)`` returns the largest entry and the
    sum of absolute terms in each row.
    """
    validate_krylov(krylov, factors.groups)
    n_tor = factors.groups.n_tor
    limit = jnp.maximum(rtol, _EQUATION_RTOL)
    unused = jnp.full(_CORRECTION_PASSES, -1, jnp.int32)

    def inspect(x):
        residual = rhs - matvec(x)
        peaks, terms = sizes(x)
        peaks = jnp.where(peaks > 0, peaks, 1.0)
        # Terms that cancel leave roundoff of this size in the residual itself.
        noise = jnp.finfo(rhs.dtype).eps * terms
        parts, loads, noise = (
            _safe_norm((v / peaks).reshape(-1, n_tor), axis=0) for v in (residual, rhs, noise)
        )
        total = _safe_norm(loads)
        total = jnp.where(total > 0, total, 1.0)
        relative = _safe_norm(parts) / total
        total_noise = _safe_norm(noise) / total
        balanced = jnp.all(parts <= _SLACK * limit * loads + noise)
        confirmable = (relative <= limit + _SLACK * total_noise) & jnp.all(
            parts <= _SLACK * limit * loads + _SLACK * noise
        )
        return residual, relative, total_noise, balanced, confirmable

    if factors.groups.direct:
        # The coupled matrix has already been factored. apply includes a
        # residual correction in the original equations.
        x = precondition(factors, rhs)
        residual, verified, _, _, _ = inspect(x)
        initial, error = _safe_norm(rhs), _safe_norm(residual)
        finite = jnp.isfinite(error) & jnp.all(jnp.isfinite(x))
        converged = error <= jnp.maximum(atol, rtol * initial)
        status = jnp.where(finite, jnp.where(converged, 0, 5), 4).astype(jnp.int32)
        return _KrylovResult(x, jnp.int32(0), initial, error, status, verified, unused)

    def operator(x):
        return precondition(factors, matvec(x))

    def iterate(b):
        """Use the same left scaling and initial guess across Krylov methods."""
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

    def attempt(state):
        n, _, load, shift, best = state
        first = n == 0
        b = precondition(factors, load)
        b_peak = jnp.max(jnp.abs(b))
        valid_b = (~first) & (b_peak > 0) & jnp.isfinite(b_peak)
        _, raw_b_shift = jnp.frexp(jnp.where(valid_b, b_peak, 1.0))
        b_shift = jnp.where(valid_b, raw_b_shift, jnp.int32(0))
        b_scaled = jnp.where(valid_b, jnp.ldexp(b, -b_shift), b)
        change, iters, initial, error, status = iterate(b_scaled)
        x = best.x + jnp.ldexp(change, shift + b_shift)
        # A breakdown can still leave a usable solution. An iteration limit cannot.
        usable = jnp.all(jnp.isfinite(x)) & (~first | (status == 0) | (status == 2))
        residual, relative, noise, balanced, confirmable = _if_needed(
            usable,
            lambda: inspect(x),
            lambda: (
                load,
                jnp.float64(jnp.inf),
                jnp.float64(jnp.inf),
                jnp.bool_(False),
                jnp.bool_(False),
            ),
        )
        accepted = (relative + noise <= limit) & balanced

        def confirm():
            # Large terms can also cancel in the rows of a well converged solve.
            # Accept only when the original residual stays within the roundoff
            # allowance and the recomputed preconditioned norm confirms it.
            drift = jnp.minimum(_SLACK * rtol, 0.99) * jnp.minimum(initial, _safe_norm(b))
            return _safe_norm(precondition(factors, residual)) <= jnp.maximum(atol, drift)

        confirmed = _if_needed(
            first & usable & ~accepted & confirmable & (noise <= _SLACK * limit),
            confirm,
            lambda: jnp.bool_(False),
        )
        ok = accepted | confirmed
        start = _KrylovResult(
            x, iters, initial, error, jnp.where(usable, jnp.int32(2), status), relative, unused
        )
        best = jax.tree.map(lambda new, old: jnp.where(first, new, old), start, best)
        best_ok = best.status == 0
        better = first | (ok & ~best_ok) | ((ok == best_ok) & (relative < best.verified))
        best = best._replace(
            x=jnp.where(better, x, best.x),
            verified=jnp.where(better, relative, best.verified),
            status=jnp.where(better & ok, jnp.int32(0), best.status),
            corrections=jnp.where(first, unused, best.corrections.at[n - 1].set(iters)),
        )
        again = usable & better & ~ok & jnp.isfinite(relative) & (noise < 1.0)
        again &= n < _CORRECTION_PASSES
        # Keep tiny corrections clear of the absolute tolerance. The next pass
        # also normalizes M^-1 load so large matrices and tiny loads both work.
        res_peak = jnp.max(jnp.abs(residual))
        valid_res = (res_peak > 0) & jnp.isfinite(res_peak)
        _, raw_res_shift = jnp.frexp(jnp.where(valid_res, res_peak, 1.0))
        next_shift = jnp.where(valid_res, raw_res_shift, jnp.int32(0))
        return (
            n + 1,
            again,
            jnp.where(again, jnp.ldexp(residual, -next_shift), 0.0),
            next_shift,
            best,
        )

    zero = jnp.zeros((), rhs.dtype)
    none = jnp.int32(0)
    best = _KrylovResult(jnp.zeros_like(rhs), none, zero, zero, none, zero, unused)
    return jax.lax.while_loop(
        lambda state: state[1], attempt, (none, jnp.bool_(True), rhs, none, best)
    )[-1]


def _correction_count(result):
    return jnp.sum(jnp.maximum(result.corrections, 0), dtype=jnp.int32)


def _krylov_device(operator, factors, rhs, **options):
    return _krylov_mv(
        lambda v: _matvec(operator, v), factors, rhs, lambda x: _row_sizes(operator, x), **options
    )


def _scaled_krylov(mv, factors, b, sizes, **options):
    """Solve mv(x) = b with peak rescaling, zero fast-path, and NaN on non-convergence."""
    peak = jnp.max(jnp.abs(b))
    is_zero = peak == 0.0
    safe_peak = jnp.where((peak > 0.0) & jnp.isfinite(peak), peak, 1.0)
    result = _krylov_mv(mv, factors, b / safe_peak, sizes, **options)
    y_scaled = jnp.where(result.status == 0, result.x * safe_peak, jnp.nan)
    return jnp.where(is_zero, jnp.zeros_like(b), y_scaled)


def should_reuse_factors(
    has_factors, last_iters, prev_iters, iter_precon, steps_since, max_steps_no_update
):
    """JOREK's two-step Krylov iteration and age rule for preconditioner reuse."""
    return (
        has_factors
        & (last_iters + prev_iters <= 2 * iter_precon)
        & (steps_since < max_steps_no_update)
    )


def _transpose_krylov_solve(
    operator,
    slots,
    vm,
    b,
    *,
    rings,
    pad,
    ring_blocks,
    block_width,
    mode_families,
    **options,
):
    """Solve the adjoint system A^T lam = b with the transposed mode-family preconditioner."""
    factors_t = _build_transpose_families(
        operator[0],
        slots,
        rings=rings,
        pad=pad,
        ring_blocks=ring_blocks,
        block_width=block_width,
        mode_families=mode_families,
    )
    return _scaled_krylov(
        vm, factors_t, b, lambda y: _row_sizes(operator, y, transpose=True), **options
    )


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
    through Krylov iteration or preconditioner factorizations. Both check the
    original equations and correct a solution that misses the tolerance there.
    """
    operator = (data, cols, gather)
    data_const = jax.lax.stop_gradient(data)
    constant = (data_const, cols, gather)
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
        result = _krylov_mv(
            mv,
            fac,
            b,
            lambda x: _row_sizes(constant, x),
            restart=restart,
            max_iter=max_iter,
            rtol=rtol,
            atol=atol,
            krylov=krylov,
        )
        return jnp.where(result.status == 0, result.x, jnp.nan)

    def transpose_solve(vm, b):
        # Scale cotangents so tiny/huge loss gradients stay in FP64's well-scaled range.
        return _transpose_krylov_solve(
            constant,
            slots,
            vm,
            b,
            rings=rings,
            pad=pad,
            ring_blocks=ring_blocks,
            block_width=block_width,
            mode_families=mode_families,
            restart=restart,
            max_iter=max_iter,
            rtol=t_rtol,
            atol=atol,
            krylov=krylov,
        )

    return jax.lax.custom_linear_solve(
        matvec, rhs, solve=forward_solve, transpose_solve=transpose_solve
    )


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
    return_corrections=False,
):
    """Solve A x = rhs returning ``(x, iters, status)`` with implicit JVP/VJP/vmap.

    Reuses ``factors`` when supplied (detached via ``stop_gradient``). Sets ``x``
    to NaN if ``status != 0`` so non-convergence never silently propagates. Set
    ``return_corrections=True`` to append the Krylov iterations spent on
    correcting a solution that missed the tolerance in the original equations.
    ``iters`` excludes them.
    """
    validate_krylov(krylov, mode_families)
    t_rtol = rtol if transpose_rtol is None else transpose_rtol
    data_const = jax.lax.stop_gradient(data)
    fac = (
        jax.lax.stop_gradient(factors)
        if factors is not None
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
    operator = (data, cols, gather)
    constant = (data_const, cols, gather)

    def residual(x):
        return _matvec(operator, x) - rhs

    def solve_root(_f, _zero):
        result = _krylov_device(
            constant,
            fac,
            jax.lax.stop_gradient(rhs),
            restart=restart,
            max_iter=max_iter,
            rtol=rtol,
            atol=atol,
            krylov=krylov,
        )
        info = (result.iterations, result.status, _correction_count(result))
        return jnp.where(result.status == 0, result.x, jnp.nan), info

    def tangent_solve(matvec, b):
        return jax.lax.custom_linear_solve(
            matvec,
            b,
            solve=lambda mv, y: _scaled_krylov(
                mv,
                fac,
                y,
                lambda x: _row_sizes(constant, x),
                restart=restart,
                max_iter=max_iter,
                rtol=rtol,
                atol=atol,
                krylov=krylov,
            ),
            transpose_solve=lambda vm, y: _transpose_krylov_solve(
                constant,
                slots,
                vm,
                y,
                rings=rings,
                pad=pad,
                ring_blocks=ring_blocks,
                block_width=block_width,
                mode_families=mode_families,
                restart=restart,
                max_iter=max_iter,
                rtol=t_rtol,
                atol=atol,
                krylov=krylov,
            ),
        )

    x_safe, info = jax.lax.custom_root(
        residual, jnp.zeros_like(rhs), solve_root, tangent_solve, has_aux=True
    )
    return (x_safe, *(info if return_corrections else info[:2]))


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
    result = _krylov_device(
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
        return result, None
    x = result.x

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
        )[:5]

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

    ref_out = jax.lax.cond(result.status == 0, run_refine, skip_refine, None)
    return result._replace(x=ref_out[0]), ref_out[1:]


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
        return bool(
            self._layout is not None
            and not (self._layout.families and self._layout.families.direct)
            and should_reuse_factors(
                self.factorizations > 0,
                self._last,
                self._previous,
                self.iter_precon,
                self.steps_since_update,
                self.max_steps_no_update,
            )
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
    rhs_norm, res_norm, prec_norm = jax.device_get(
        _jit_linear_residual(op, jax.device_put(rhs), jax.device_put(result.increment), factors)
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
    result, ref_out = jax.device_get(
        _jit_solve_device(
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
    )
    status_int = int(result.status)
    iters_int = int(result.iterations)
    corrections = tuple(int(n) for n in result.corrections if n >= 0)
    if status_int:
        message = _status_message(status_int, iters_int, max_iter, krylov)
        if status_int == 2 and np.isfinite(result.verified):
            message += (
                f". The original equations hold only to {float(result.verified):.2g}"
                f" after {len(corrections)} correction pass{'es' * (len(corrections) != 1)}"
            )
        raise LinearSolveError(message)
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
    return Solve(
        np.asarray(result.x),
        iters_int,
        float(result.initial),
        float(result.residual),
        refinement=refinement,
        verified_residual=float(result.verified),
        correction_iterations=corrections,
    )
