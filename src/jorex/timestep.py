"""Advance circular JOREK Model 199 and Model 710 cases in JAX."""

import argparse
import tomllib
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from .assembly import assemble, unpack_increment
from .checkpoint import compare_step, write_checkpoint
from .kink import CircularProfile, kink_inputs, restart_flux_width
from .model710 import FullMHD, GearStep, batches
from .planes import ordered_batches
from .restart import Restart, load_restart
from .solver import (
    Solve,
    SolverSession,
    _validate_correction_limits,
    measure_linear_residual,
    solve,
)


def advance(
    state: Restart,
    *,
    batch_size=32,
    solver_session: SolverSession | None = None,
    physics: FullMHD | None = None,
    tstep: float | None = None,
    restart_history: bool = False,
    rank_one_flux_width: float | None = None,
    gmres_restart: int = 20,
    max_iter: int = 200,
    gmres_rtol: float = 1e-8,
    refinement_steps: int = 0,
    correction_restart: int | None = None,
    correction_max_iter: int | None = None,
    check_linear_residual: bool = False,
    require_positive: bool = False,
    device_assembly: bool = False,
) -> tuple[Restart, Solve]:
    """Advance a circular Model 199 or Model 710 restart by one implicit timestep.

    Model 199 uses the circular tearing parameters. Model 710 requires an
    explicit FullMHD instance (for example FullMHD() or FullMHD.tearing()).
    Set tstep to change the timestep length (rebuilds factors and rescales
    Gear history). Pass a SolverSession across calls to reuse the radial
    block-tridiagonal preconditioner using JOREK's iteration-count policy.
    """
    _validate_correction_limits(correction_restart, correction_max_iter, refinement_steps)
    previous_dt = state.tstep
    if tstep is not None:
        if isinstance(tstep, bool) or not np.isfinite(tstep) or tstep <= 0:
            raise ValueError("Expected a finite positive timestep")
        state = replace(state, tstep=float(tstep))
    next_time = state.t_now + state.tstep
    if not np.isfinite(next_time) or next_time <= state.t_now:
        raise ValueError("The timestep must advance time to a finite value")
    changed = restart_history or state.tstep != previous_dt
    if restart_history:
        if state.index_now <= 1:
            previous_dt = state.tstep
        elif state.restart_tstep is not None:
            previous_dt = state.restart_tstep
    elapsed = next_time - state.t_now
    if require_positive:
        from .positivity import positive_bounds

        positive_bounds(state)
    if rank_one_flux_width is not None and state.model != 710:
        raise ValueError("Restart flux normalization requires Model 710")

    wall = int(np.count_nonzero(state.boundary == 2))
    if (
        not wall
        or len(state.x) % wall
        or not np.isin(state.boundary, (0, 2)).all()
        or len(state.vertex) != len(state.x) - wall
    ):
        raise ValueError("Expected a circular mesh with a single outer ring marked 2")

    if state.model == 710:
        if not isinstance(physics, FullMHD):
            raise ValueError("Model 710 requires explicit FullMHD parameters")
        gear = None
        if previous_dt != state.tstep and state.index_now and physics.zeta:
            gear = GearStep.from_steps(physics.zeta, state.tstep, previous_dt)
        if state.fprof_eq is not None:
            edge = state.fprof_eq[state.boundary == 2, 0]
            for candidate in CircularProfile:
                if candidate != physics.profile and np.allclose(edge, candidate.f0, rtol=1e-4):
                    raise ValueError(
                        f"Restart wall F is near {candidate.f0}, inconsistent with "
                        f"the selected {physics.profile.name.lower()} profile"
                    )
        data, width = kink_inputs(
            state,
            profile=physics.profile,
            ff_coef6=physics.ff_coef6,
            two_rank=physics.two_rank,
            second=bool(physics.eta_ohmic or physics.hyperdiffusion),
            history=bool(physics.zeta),
            rank_one_flux_width=rank_one_flux_width,
        )
        state = replace(state, initial_flux_width=width)
        local = batches(data, state.tstep, physics, batch_size, gear=gear)
    elif state.model == 199 and physics is None:
        local = ordered_batches(state, batch_size)
    else:
        raise ValueError(f"Incompatible physics for model {state.model}")

    linear_run = physics is not None and physics.linear_run
    fix_axis = physics is not None and physics.fix_axis_nodes
    if device_assembly:
        from .device_assembly import assemble as device_assemble

        matrix, rhs = device_assemble(state, local, linear_run=linear_run, fix_axis_nodes=fix_axis)
    else:
        matrix, rhs = assemble(state, local, linear_run=linear_run, fix_axis_nodes=fix_axis)

    extra = {}
    if gmres_rtol != 1e-8:
        extra["rtol"] = gmres_rtol
    if correction_restart is not None:
        extra["correction_restart"] = correction_restart
    if correction_max_iter is not None:
        extra["correction_max_iter"] = correction_max_iter

    pending = (
        solver_session._pending_step(new_block=changed)
        if isinstance(solver_session, SolverSession)
        else nullcontext()
    )
    with pending:
        if check_linear_residual and solver_session is None:
            solver_session = SolverSession()
        linear_solve = solve if solver_session is None else solver_session.solve
        result = linear_solve(
            matrix,
            rhs,
            ring_blocks=4 * wall,
            restart=gmres_restart,
            max_iter=max_iter,
            refinement_steps=refinement_steps,
            **extra,
        )
        if check_linear_residual:
            check = measure_linear_residual(matrix, rhs, result, solver_session)
            result = replace(result, linear_residual=check)
        delta = unpack_increment(state, result.increment)
        values = state.values + delta
        if linear_run:
            # update_values skips n=0 entirely, including its stored history.
            values[:, 0] = state.values[:, 0]
            delta[:, 0] = state.deltas[:, 0]
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite state after solve")
        updated = replace(
            state,
            values=values,
            deltas=delta,
            t_now=next_time,
            index_now=state.index_now + 1,
            restart_tstep=(
                elapsed
                if state.model == 710 and state.index_now and elapsed != state.tstep
                else None
            ),
        )
        if require_positive:
            positive_bounds(updated)
    return updated, result


def _physics(case, path):
    """Select profiles explicitly. A checkpoint does not encode the namelist."""
    if case == "tear_circ_199":
        if path:
            raise ValueError("--physics requires a Model 710 case")
        return None
    parameters = {}
    if path:
        with path.open("rb") as file:
            parameters = tomllib.load(file)
        if "two_rank" in parameters or "profile" in parameters:
            raise ValueError(
                "Choose the current profile with --case instead of two_rank or profile"
            )
        for name in ("heat_gaussians", "particle_gaussians"):
            if name in parameters:
                parameters[name] = tuple(map(tuple, parameters[name]))
    factory = FullMHD.tearing if case == "tear_circ_710_mpi2" else FullMHD
    return factory(two_rank=case.endswith("_mpi2"), **parameters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restart", type=Path)
    parser.add_argument(
        "--case",
        choices=("tear_circ_199", "kink_circ_710", "kink_circ_710_mpi2", "tear_circ_710_mpi2"),
        default="tear_circ_199",
        help="Select profiles. mpi2 matches the pinned two-rank F-profile convention.",
    )
    parser.add_argument("--physics", type=Path, help="TOML file of FullMHD coefficients")
    parser.add_argument(
        "--jorek-restart",
        action="store_true",
        help="Match a fresh two-rank Model 710 restart (flux normalization and Gear history)",
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument(
        "--tstep",
        type=float,
        nargs="+",
        help="Step length in code units, either one for the run or one per step.",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="New Jorex HDF5 checkpoint for the final state")
    output.add_argument(
        "--save-steps", type=Path, help="New directory for checkpoints numbered by timestep"
    )
    parser.add_argument(
        "--reference", type=Path, nargs="+", help="One Fortran checkpoint per step, in order"
    )
    parser.add_argument(
        "--atol", type=float, default=1e-12, help="Max absolute error in values and deltas"
    )
    parser.add_argument(
        "--b1-rtol",
        type=float,
        help="Also require this relative error bound on the unaligned n=1 magnetic field",
    )
    parser.add_argument("--gmres-restart", type=int, default=20)
    parser.add_argument(
        "--max-iter", type=int, default=200, help="Require fewer GMRES iterations than this cap"
    )
    parser.add_argument(
        "--gmres-rtol", type=float, default=1e-8, help="Relative preconditioned GMRES tolerance"
    )
    parser.add_argument(
        "--iter-precon",
        type=int,
        help="Reuse factors with JOREK's two-step GMRES iteration rule. Omit to rebuild every step.",
    )
    parser.add_argument(
        "--refinement-steps",
        type=int,
        default=0,
        help="Optional compensated iterative refinement passes (default 0)",
    )
    parser.add_argument("--correction-restart", type=int, help="GMRES basis size for refinement")
    parser.add_argument("--correction-max-iter", type=int, help="GMRES limit for refinement")
    parser.add_argument(
        "--check-linear-residual",
        action="store_true",
        help="Recompute b-Ax on the assembled system after the solve",
    )
    parser.add_argument(
        "--require-positive",
        action="store_true",
        help="Require positive density and temperature over every element and toroidal angle",
    )
    parser.add_argument(
        "--device-assembly",
        action="store_true",
        help="Assemble the sparse BSR matrix on the JAX device instead of the host",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    if args.steps < 1 or (args.reference and len(args.reference) != args.steps):
        parser.error("Use a positive step count and one reference per step when comparing")
    if args.tstep and (
        len(args.tstep) not in (1, args.steps)
        or any(not np.isfinite(dt) or dt <= 0 for dt in args.tstep)
    ):
        parser.error("--tstep expects one finite positive length or one per step")
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("Expected a finite, nonnegative tolerance")
    if args.b1_rtol is not None and (
        not args.reference or not np.isfinite(args.b1_rtol) or args.b1_rtol < 0
    ):
        parser.error("--b1-rtol needs --reference and a finite, nonnegative tolerance")
    if args.output and args.output.exists():
        parser.error(f"Output exists: {args.output}")
    if min(args.batch_size, args.max_iter, args.gmres_restart) < 1:
        parser.error("Expected positive batch size, maximum iterations and GMRES restart")
    if not (0 < args.gmres_rtol < 1):
        parser.error("--gmres-rtol must lie in (0, 1)")
    if args.iter_precon is not None and args.iter_precon < 0:
        parser.error("--iter-precon must be nonnegative")
    if args.refinement_steps < 0:
        parser.error("--refinement-steps must be nonnegative")
    if args.correction_restart is not None and (
        args.correction_restart < 1 or not args.refinement_steps
    ):
        parser.error("--correction-restart must be positive and requires --refinement-steps > 0")
    if args.correction_max_iter is not None and (
        args.correction_max_iter < 1 or not args.refinement_steps
    ):
        parser.error("--correction-max-iter must be positive and requires --refinement-steps > 0")

    try:
        physics = _physics(args.case, args.physics)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    device = jax.devices()[0]
    if args.require_gpu and device.platform != "gpu":
        parser.error(f"Expected a GPU, got {device.device_kind}")
    print(f"JAX {jax.__version__} on {device.device_kind}", flush=True)

    state = load_restart(args.restart)
    if state.model != (199 if physics is None else 710):
        parser.error("Restart model does not match --case")
    if args.jorek_restart and (physics is None or not physics.two_rank):
        parser.error("--jorek-restart requires a two-rank Model 710 case")
    if args.save_steps:
        try:
            args.save_steps.mkdir()
        except OSError as exc:
            parser.error(str(exc))

    session = None if args.iter_precon is None else SolverSession(args.iter_precon)
    rank_width = restart_flux_width(state) if args.jorek_restart else None
    for i in range(args.steps):
        dt = None if not args.tstep else args.tstep[0 if len(args.tstep) == 1 else i]
        fresh = args.jorek_restart and i == 0
        state, info = advance(
            state,
            tstep=dt,
            restart_history=fresh,
            batch_size=args.batch_size,
            solver_session=session,
            physics=physics,
            rank_one_flux_width=rank_width,
            gmres_restart=args.gmres_restart,
            max_iter=args.max_iter,
            gmres_rtol=args.gmres_rtol,
            refinement_steps=args.refinement_steps,
            correction_restart=args.correction_restart,
            correction_max_iter=args.correction_max_iter,
            check_linear_residual=args.check_linear_residual,
            require_positive=args.require_positive,
            device_assembly=args.device_assembly,
        )
        relative = info.residual / info.initial_residual if info.initial_residual else 0.0
        details = ""
        if stats := info.refinement:
            details += (
                f" corrections={len(stats.iterations)} correction_iterations={sum(stats.iterations)}"
                f" relative_residual_after={stats.relative_after:.9e}"
            )
        if check := info.linear_residual:
            display = "undefined" if check.relative is None else f"{check.relative:.9e}"
            details += f" assembled_relative_residual={display}"
        print(
            f"step={state.index_now} t={state.t_now:.17g} iterations={info.iterations} "
            f"relative_preconditioned_residual={relative:.9e}{details}",
            flush=True,
        )
        if args.save_steps:
            write_checkpoint(args.save_steps / f"{state.index_now}.h5", state)
        if args.reference:
            errors = compare_step(
                state, load_restart(args.reference[i]), args.atol, b1_rtol=args.b1_rtol
            )
            print(
                f"  values max_abs={errors['values']:.9e}  deltas max_abs={errors['deltas']:.9e}",
                flush=True,
            )
            if args.b1_rtol is not None:
                print(
                    f"  B1 absolute={errors['b1_absolute']:.16e}  relative={errors['b1_relative']:.16e}",
                    flush=True,
                )
    if args.output:
        write_checkpoint(args.output, state)


if __name__ == "__main__":
    main()
