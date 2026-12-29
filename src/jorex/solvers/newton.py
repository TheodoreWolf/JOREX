"""Inexact Newton corrections of an implicit MHD step."""

import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from ..core.layout import NumericalAssemblyError, is_jax_value
from .assembly import unpack_increment
from .linear import (
    LinearSolveError,
    NewtonHistory,
    Solve,
    _correction_count,
    _krylov_device,
    _matvec,
    _operator,
    _row_sizes,
    _scaled_krylov,
)
from .positivity import PositivityError, positive_bounds
from .radial import _build_families


@dataclass(frozen=True)
class NewtonOptions:
    """Iterate to a relative, unpreconditioned residual tolerance.

    By default the theta method evaluates the forces at both time levels.
    The JOREK replay option retains the original linear residual while
    updating the matrix used to compute subsequent corrections.
    """

    rtol: float = 1.0e-8
    max_iterations: int = 20
    gamma: float = 0.5
    alpha: float = 2.0
    max_backtracks: int = 8
    jorek_linear_residual: bool = False

    def __post_init__(self):
        for name in ("rtol", "gamma", "alpha"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                or value <= 0
                or (name != "alpha" and value >= 1)
            ):
                raise ValueError(f"Invalid Newton {name}")
        for name, minimum in (("max_iterations", 1), ("max_backtracks", 0)):
            n = getattr(self, name)
            if type(n) is not int or n < minimum:
                raise ValueError(f"Invalid Newton {name}")
        if type(self.jorek_linear_residual) is not bool:
            raise ValueError("Expected a boolean jorek_linear_residual")


def _defect(operator, increment, base, weight, initial, trial):
    return base - _matvec(operator, increment) + weight * (trial - initial)


_jit_defect = jax.jit(_defect)


def _time_weights(theta, full_mhd, n_fields, n_tor, n_rows):
    if full_mhd:
        return theta
    # Current and vorticity are algebraic constraints. Their variations
    # already occur in the zero-theta operator.
    factors = jnp.ones(n_fields, dtype=jnp.float64).at[2:4].set(0.0)
    return theta * jnp.tile(jnp.repeat(factors, n_tor), n_rows)


def solve_newton(
    state,
    physics,
    matrix,
    rhs,
    options,
    assemble,
    linear_solve,
    require_positive,
    *,
    unpack=unpack_increment,
):
    """Inexact solves with an updated tangent and residual-decreasing backtracking.

    The mass coefficients and Gear history are evaluated at the beginning of
    the step. At zero theta the discretization retains the time derivative,
    the two reduced-MHD constraints and boundary penalties. Removing the
    history from both endpoint forces avoids advancing it on a Newton trial.
    """
    rhs = jnp.asarray(rhs)
    initial = float(jnp.linalg.norm(rhs))
    if not np.isfinite(initial):
        raise LinearSolveError("Nonfinite initial Newton residual")
    increment = np.zeros(rhs.shape, np.float64)
    if not initial:
        return Solve(increment, 0, 0.0, 0.0, newton=NewtonHistory((), (0.0,), ()))
    linear = options.jorek_linear_residual or physics.linear_run or physics.theta == 0
    if linear:
        op = _operator(matrix)
        weight = first_force = jnp.float64(0.0)
    else:
        base = replace(state, deltas=np.zeros_like(state.deltas))
        _, mass, first_force = assemble(base, replace(physics, theta=0.0))
        op = _operator(mass)
        weight = _time_weights(
            physics.theta,
            state.full_mhd,
            len(state.fields),
            state.n_tor,
            len(matrix.indptr) - 1,
        )

    history = [1.0]
    counts = []
    fixes = []
    damping = []
    residual = rhs
    for iteration in range(options.max_iterations):
        ratio = history[-1] / history[-2] if iteration else 1.0
        eta = max(np.finfo(float).eps, options.gamma * ratio**options.alpha)
        correction = linear_solve(matrix, residual, eta, iteration)
        counts.append(correction.iterations)
        fixes.extend(correction.correction_iterations)
        if iteration == 0:
            predictor_initial = correction.initial_residual
        for backtrack in range(options.max_backtracks + 1):
            scale = 0.5**backtrack
            candidate = increment + scale * correction.increment
            values = state.values + unpack(state, candidate)
            if physics.linear_run:
                values[:, 0] = state.values[:, 0]
            if not np.isfinite(values).all():
                continue
            if require_positive:
                try:
                    positive_bounds(replace(state, values=values))
                except PositivityError:
                    continue
            if linear:
                trial = first_force
            else:
                try:
                    _, tangent, trial = assemble(replace(base, values=values), physics)
                except NumericalAssemblyError:
                    continue
            defect = _jit_defect(op, candidate, rhs, weight, first_force, trial)
            relative = float(jnp.linalg.norm(defect)) / initial
            if np.isfinite(relative) and (
                relative <= options.rtol or relative < (1.0 - 1.0e-4 * scale) * history[-1]
            ):
                break
        else:
            raise LinearSolveError(
                f"Newton line search failed at relative residual {history[-1]:.6g}"
            )
        residual = defect
        history.append(relative)
        damping.append(scale)
        increment = candidate
        if relative <= options.rtol:
            return Solve(
                increment,
                sum(counts),
                correction.initial_residual,
                correction.residual,
                refinement=correction.refinement,
                newton=NewtonHistory(
                    tuple(counts), tuple(history), tuple(damping), predictor_initial
                ),
                correction_iterations=tuple(fixes),
            )
        if linear:
            # mod_newton_solver.f90 updates the state of the matrix assembly
            # but forms b0-A0*delta using the original system.
            try:
                _, matrix, _ = assemble(
                    replace(
                        state,
                        values=values,
                        deltas=unpack(state, scale * correction.increment),
                    ),
                    physics,
                )
            except NumericalAssemblyError as exc:
                raise LinearSolveError(f"Newton trial assembly failed: {exc}") from exc
        else:
            matrix = tangent
    raise LinearSolveError(
        f"Newton failed after {options.max_iterations} corrections, relative residual {history[-1]:.6g}"
    )


def solve_newton_device(
    stepper, values, deltas, dt, previous_dt, width, physics, blocks, rhs, factors=None
):
    """Solve the discrete residual on device and implicitly differentiate its root.

    Each Newton trial starts from the accepted state. The forward solve
    uses an approximate, reassembled tangent. Sensitivities instead use the
    Jacobian of the residual at the converged solution, with the original
    tangent as a preconditioner. This avoids storing all the intermediate
    matrices or differentiating through convergence decisions.
    """
    options = stepper.newton
    zero_theta = not is_jax_value(physics.theta) and physics.theta == 0
    linear = options.jorek_linear_residual or stepper.linear_run or zero_theta
    zero_history = jnp.zeros_like(deltas)

    def assemble(v, d, phys=physics):
        return stepper._assemble_step(v, d, dt, previous_dt, width, phys)[:2]

    def operator(data):
        return data, stepper.cols, stepper.gather

    if linear:
        mass = blocks
        initial = weight = jnp.float64(0.0)
    else:
        mass, initial = assemble(values, zero_history, replace(physics, theta=0.0))
        weight = _time_weights(
            physics.theta,
            stepper.model in (710, 750),
            stepper.n_fields,
            stepper.n_tor,
            stepper.n_rows,
        )

    def evaluate(increment):
        if linear:
            tangent, force = blocks, initial
        else:
            trial_values = values + stepper._unpack_increment(increment)
            tangent, force = assemble(trial_values, zero_history)
        return tangent, _defect(operator(mass), increment, rhs, weight, initial, force)

    def residual(increment):
        return -evaluate(increment)[1]

    sizes = {
        "rings": stepper.rings,
        "pad": stepper.pad,
        "ring_blocks": stepper.ring_blocks,
        "block_width": stepper.block_width,
    }
    krylov = {
        "krylov": stepper.krylov,
        "restart": stepper.gmres_restart,
        "max_iter": stepper.max_iter,
        "atol": 1.0e-36,
    }
    groups = stepper.mode_families

    def solve_root(_f, zero):
        norm0 = jnp.linalg.norm(rhs)
        target = options.rtol * norm0

        def active(carry):
            i, _, _, _, norm, _, _, _, _, status = carry
            return (i < options.max_iterations) & (norm > target) & (status == 0)

        def correct(carry):
            i, increment, tangent, load, norm, eta, total, first, fixes, _ = carry

            def build():
                return _build_families(tangent, stepper.slots, mode_families=groups, **sizes)

            fac = build() if factors is None else jax.lax.cond(i == 0, lambda: factors, build)
            result = _krylov_device(operator(tangent), fac, load, rtol=eta, **krylov)
            change, iters, status = result.x, result.iterations, result.status

            def search(trial):
                backtracks = trial[0]
                scale = jnp.float64(0.5) ** backtracks
                candidate = increment + scale * change
                updated, defect = evaluate(candidate)
                error = jnp.linalg.norm(defect)
                ok = jnp.isfinite(error) & (
                    (error <= target) | (error < (1 - 1.0e-4 * scale) * norm)
                )
                return backtracks + 1, ok, candidate, updated, defect, error

            trial = (jnp.int32(0), jnp.bool_(False), increment, tangent, load, norm)
            _, accepted, candidate, updated, defect, error = jax.lax.while_loop(
                lambda t: (t[0] <= options.max_backtracks) & ~t[1] & (status == 0), search, trial
            )
            if linear:

                def update():
                    trial_values, _ = stepper._apply_increment(values, deltas, candidate)
                    latest = stepper._unpack_increment(candidate - increment)
                    return assemble(trial_values, latest)[0]

                updated = jax.lax.cond(
                    accepted & (error > target) & (i + 1 < options.max_iterations),
                    update,
                    lambda: tangent,
                )
            status = jnp.where((status == 0) & ~accepted, jnp.int32(6), status)
            next_eta = jnp.maximum(
                jnp.finfo(rhs.dtype).eps, options.gamma * (error / norm) ** options.alpha
            )
            return (
                i + 1,
                candidate,
                updated,
                defect,
                error,
                next_eta,
                total + iters,
                jnp.where(i == 0, iters, first),
                fixes + _correction_count(result),
                status,
            )

        empty = jnp.int32(0)
        start = (empty, zero, blocks, rhs, norm0, jnp.float64(options.gamma)) + (empty,) * 4
        count, value, _, _, norm, _, iters, first, fixes, status = jax.lax.while_loop(
            active, correct, start
        )
        ok = jnp.isfinite(norm) & (norm <= target)
        status = jnp.where((status == 0) & ~ok, jnp.int32(7), status)
        relative = norm / jnp.where(norm0 == 0, 1.0, norm0)
        # custom_root gives auxiliary outputs a zero tangent.
        stats = jnp.stack((iters, first, status, count, relative, fixes)).astype(rhs.dtype)
        return jnp.where(status == 0, value, jnp.nan), stats

    def tangent_solve(matvec, load):
        # Even a coupled LU pertains to the predictor, so use it as a
        # preconditioner for the exact Jacobian of the nonlinear residual.
        families = replace(groups, direct=False) if groups and groups.direct else groups
        data = jax.lax.stop_gradient(blocks)

        def krylov_solve(mv, b, *, transpose=False):
            fac = _build_families(
                data, stepper.slots, mode_families=families, transpose=transpose, **sizes
            )
            rtol = stepper.gmres_rtol
            if transpose and stepper.transpose_rtol is not None:
                rtol = stepper.transpose_rtol
            # The Jacobian is only a product here. Scale its rows by the predictor's.
            return _scaled_krylov(
                mv,
                fac,
                b,
                lambda x: _row_sizes(operator(data), x, transpose=transpose),
                rtol=rtol,
                **krylov,
            )

        return jax.lax.custom_linear_solve(
            matvec,
            load,
            solve=krylov_solve,
            transpose_solve=lambda mv, b: krylov_solve(mv, b, transpose=True),
        )

    return jax.lax.custom_root(
        residual, jnp.zeros_like(rhs), solve_root, tangent_solve, has_aux=True
    )
