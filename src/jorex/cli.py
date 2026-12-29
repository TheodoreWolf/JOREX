"""Command-line interface for running fixed-boundary JOREX trajectories."""

import argparse
import math
import os
import tomllib
import uuid
from dataclasses import replace
from itertools import count
from pathlib import Path

import jax
import numpy as np

from .core.restart import load_restart
from .diagnostics.trajectory import TrajectoryComparison, compare_physics
from .io.checkpoint import compare_step, write_checkpoint
from .io.output import JorekHistory
from .io.vtk import write_vtk
from .models.model199 import ParallelFlow, ReducedMHD
from .models.model710 import FullMHD
from .physics.bootstrap import Bootstrap
from .setup.eqdsk import read_eqdsk
from .setup.initialization import initialize_from_namelist
from .setup.namelist import load_namelist
from .solvers import positivity
from .solvers.krylov import KRYLOV_METHODS, validate_krylov
from .solvers.linear import SolverSession
from .solvers.newton import NewtonOptions
from .solvers.radial import ModeFamilies
from .stepping.stepper import AdaptiveTime, StepRejected
from .stepping.timestep import advance, advance_adaptive


def _physics(case, path):
    """Select profiles explicitly. A checkpoint does not encode the namelist."""
    if case == "tear_circ_199":
        if path:
            raise ValueError("--physics requires a Model 710 or reduced_199 case")
        return None
    parameters = {}
    if path:
        with path.open("rb") as file:
            parameters = tomllib.load(file)
    for name in ("heat_gaussians", "particle_gaussians"):
        if name in parameters:
            parameters[name] = tuple(map(tuple, parameters[name]))
    if case in ("reduced_199", "reduced_303"):
        if case == "reduced_303":
            options = parameters.pop("parallel", {})
            if "corr_neg_dens_coef" in options:
                options["corr_neg_dens_coef"] = tuple(options["corr_neg_dens_coef"])
            parameters["parallel"] = ParallelFlow(**options)
        if "corr_neg_temp_coef" in parameters:
            parameters["corr_neg_temp_coef"] = tuple(parameters["corr_neg_temp_coef"])
        return ReducedMHD.tearing(**parameters)
    if "profile" in parameters:
        raise ValueError("Choose the current profile with --case instead of profile")
    factory = FullMHD.tearing if case == "tear_circ_710" else FullMHD
    return factory(**parameters)


def _seed_argument(value):
    field, sep, text = value.partition("=")
    if not field or not sep:
        raise argparse.ArgumentTypeError("Expected FIELD=AMPLITUDE[,AMPLITUDE,...]")
    try:
        return field, tuple(float(a) for a in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected numeric Fourier amplitudes") from exc


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Advance fixed-boundary reduced and full MHD cases in JAX."
    )
    parser.add_argument(
        "restart", type=Path, nargs="?", help="HDF5 input. Omit for startup from --namelist"
    )
    startup = parser.add_argument_group("Startup without a restart")
    startup.add_argument("--model", type=int, choices=[199, 303, 401, 600, 710, 750])
    startup.add_argument(
        "--two-temperature",
        action="store_true",
        default=None,
        help="Select a Model 600 or 750 build with separate Ti and Te for a fresh run",
    )
    startup.add_argument(
        "--neutrals",
        action="store_true",
        default=None,
        help="Select a Model 600 or 750 fluid neutral density, including raw T+rhon restarts",
    )
    startup.add_argument(
        "--impurities",
        action="store_true",
        default=None,
        help="Select the evolving impurity density, including raw rhoimp restarts",
    )
    startup.add_argument("--n-tor", type=int)
    startup.add_argument("--n-plane", type=int)
    startup.add_argument("--n-period", type=int)
    startup.add_argument(
        "--modes", type=int, nargs="+", help="Physical toroidal modes in order, including 0"
    )
    startup.add_argument(
        "--amplitudes",
        type=float,
        nargs="+",
        help="One seed value or one per nonconstant Fourier slot",
    )
    startup.add_argument(
        "--seed",
        action="append",
        type=_seed_argument,
        metavar="FIELD=VALUES",
        help="Seed one field with comma-separated Fourier amplitudes. Repeat for other fields.",
    )
    startup.add_argument(
        "--random-seed", type=int, help="Rotate each seeded mode by a reproducible random phase"
    )
    startup.add_argument("--equilibrium-backend", choices=["jax", "scipy"])
    startup.add_argument(
        "--equilibrium-only", action="store_true", help="Write the initial state and exit"
    )
    parser.add_argument(
        "--case",
        choices=(
            "tear_circ_199",
            "reduced_199",
            "reduced_303",
            "kink_circ_710",
            "tear_circ_710",
        ),
        help="Select built-in equilibrium profiles.",
    )
    parser.add_argument(
        "--physics", type=Path, help="TOML file of FullMHD or ReducedMHD coefficients"
    )
    parser.add_argument("--namelist", type=Path, help="Read JOREK &in1 physics and step blocks")
    parser.add_argument(
        "--eqdsk",
        type=Path,
        help="Use GEQDSK core flux contours and pressure/current profiles with --namelist",
    )
    parser.add_argument(
        "--eqdsk-derivatives",
        action="store_true",
        help="Integrate GEQDSK p' and FF' from the edge to recover pressure and F",
    )
    parser.add_argument(
        "--eqdsk-edge",
        type=float,
        default=0.98,
        help="Normalized GEQDSK flux at the fixed limiter (default 0.98)",
    )
    parser.add_argument(
        "--ion-fraction",
        type=float,
        help="Ion fraction of GEQDSK pressure for Model 401 (default 0.5)",
    )
    parser.add_argument(
        "--steps", type=int, help="Number of steps, or a prefix of the input schedule"
    )
    parser.add_argument(
        "--tstep",
        type=float,
        nargs="+",
        help="Step length in code units, either one for the run or one per step.",
    )
    parser.add_argument(
        "--adaptive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Retry failed solves and nonpositive steps, then regrow dt",
    )
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--backoff", type=float, default=0.5)
    parser.add_argument("--growth", type=float, default=1.25)
    parser.add_argument(
        "--error-rtol",
        type=float,
        help="Enable step doubling with this relative tolerance (zero for absolute only)",
    )
    parser.add_argument("--error-atol", type=float, help="Step-doubling absolute tolerance")
    parser.add_argument("--density-floor", type=float, default=0.0)
    parser.add_argument("--temperature-floor", type=float, default=0.0)
    parser.add_argument(
        "--t-end", type=float, help="Advance to this absolute time, shortening the last step"
    )
    parser.add_argument(
        "--output-format",
        choices=("compact", "jorek"),
        default="compact",
        help="Write compact checkpoints (default) or JOREK v2 restarts with diagnostic histories",
    )
    parser.add_argument(
        "--vtk", type=Path, help="Write the final field to a new ParaView .vtk grid"
    )
    parser.add_argument(
        "--vtk-planes",
        type=int,
        default=1,
        help="One section or at least three planes around a full torus",
    )
    parser.add_argument(
        "--vtk-subdivisions", type=int, default=2, help="Intervals along each cubic edge"
    )
    parser.add_argument(
        "--vtk-phi", type=float, default=0.0, help="Angle of the first VTK plane in radians"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="New HDF5 checkpoint for the final state")
    output.add_argument(
        "--save-steps", type=Path, help="New directory for checkpoints numbered by timestep"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="New HDF5 path atomically overwritten after each accepted step",
    )
    parser.add_argument(
        "--reference", type=Path, nargs="+", help="One Fortran checkpoint per step, in order"
    )
    parser.add_argument(
        "--atol", type=float, help="Additionally check absolute errors in values and deltas"
    )
    parser.add_argument(
        "--b1-rtol",
        type=float,
        help="Also bound the unaligned magnetic error of the first nonzero stored mode",
    )
    parser.add_argument(
        "--mesh-atol", type=float, help="Absolute coordinate tolerance for matching mesh nodes"
    )
    parser.add_argument(
        "--physics-rtol",
        type=float,
        default=0.01,
        help="Relative energy and field error and growth error in e-folds",
    )
    parser.add_argument(
        "--dissection-leaf-size",
        type=int,
        metavar="N",
        help="Use nested dissection with target leaves of N field-block rows",
    )
    parser.add_argument(
        "--subdomain-size",
        type=int,
        metavar="N",
        help="Use restricted additive Schwarz with at most N core field-block rows per patch",
    )
    parser.add_argument(
        "--subdomain-overlap",
        type=int,
        metavar="N",
        help="Maximum additional rows per patch (default matches --subdomain-size)",
    )
    parser.add_argument(
        "--krylov",
        choices=KRYLOV_METHODS,
        default="gmres",
        help="Iterative solver for the mode-family preconditioned system",
    )
    parser.add_argument("--gmres-restart", type=int, help="Arnoldi cycle size for GMRES and FGMRES")
    parser.add_argument("--max-iter", type=int, help="Require fewer GMRES iterations than this cap")
    parser.add_argument("--gmres-rtol", type=float, help="Relative preconditioned Krylov tolerance")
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
    assembly_mode = parser.add_mutually_exclusive_group()
    assembly_mode.add_argument(
        "--device-assembly",
        action="store_true",
        default=True,
        help="Assemble the sparse BSR matrix on the JAX device (default)",
    )
    assembly_mode.add_argument(
        "--host-assembly",
        action="store_false",
        dest="device_assembly",
        help="Assemble the sparse BSR matrix on the host with SciPy instead of the JAX device",
    )
    parser.add_argument(
        "--newton",
        choices=("nonlinear", "jorek", "off"),
        help="Iterate the nonlinear theta scheme or JOREK's linear residual (default from namelist)",
    )
    parser.add_argument(
        "--max-newton", type=int, help="Maximum accepted Newton corrections per step"
    )
    parser.add_argument(
        "--newton-rtol", type=float, help="Relative residual tolerance for the outer solve"
    )
    parser.add_argument(
        "--bootstrap",
        choices=("sauter", "jorek", "off"),
        help="Use resolved surface integrals, JOREK conventions, or disable bootstrap current",
    )
    parser.add_argument(
        "--bootstrap-radius",
        type=float,
        help="Fixed effective minor radius instead of the outboard wall intersection",
    )
    parser.add_argument(
        "--rmp-ramp",
        choices=("jorek", "sigmoid", "linear"),
        help="Use the JOREK rate or an exactly bounded RMP ramp",
    )
    parser.add_argument(
        "--linearization",
        choices=("residual", "jorek"),
        help="Use the full-MHD force derivative or the prescribed JOREK matrix",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--require-gpu", action="store_true")
    return parser


def _load_initial_state(parser, args):
    if args.namelist and (args.case or args.physics):
        parser.error("Use --namelist separately from --case and --physics")
    if args.eqdsk and not args.namelist:
        parser.error("--eqdsk requires --namelist")
    if not args.eqdsk and (
        args.ion_fraction is not None or args.eqdsk_edge != 0.98 or args.eqdsk_derivatives
    ):
        parser.error("--eqdsk-edge, --eqdsk-derivatives and --ion-fraction require --eqdsk")
    imported = (
        {"eqdsk": args.eqdsk, "eqdsk_edge": args.eqdsk_edge, "ion_fraction": args.ion_fraction}
        if args.eqdsk
        else {}
    )
    standalone = args.restart is None
    if standalone and not args.namelist:
        parser.error("Supply a restart or a fresh --namelist")
    if not standalone and any(
        v is not None
        for v in (
            args.model,
            args.two_temperature,
            args.n_tor,
            args.n_plane,
            args.n_period,
            args.modes,
            args.amplitudes,
            args.seed,
            args.random_seed,
            args.equilibrium_backend,
        )
    ):
        parser.error("Grid and seed options require a fresh run without a restart")
    if args.equilibrium_only and (
        not standalone
        or not (args.output or args.vtk)
        or args.reference
        or args.steps
        or args.save_steps
        or args.checkpoint
    ):
        parser.error(
            "--equilibrium-only requires a fresh run and --output or --vtk without a trajectory"
        )
    if args.seed and len(dict(args.seed)) != len(args.seed):
        parser.error("Provide each seed field only once")
    try:
        if args.eqdsk_derivatives:
            imported["eqdsk"] = read_eqdsk(args.eqdsk).integrated_profiles()
        if standalone:
            state, config = initialize_from_namelist(
                args.namelist,
                args.model or 199,
                two_temperature=args.two_temperature,
                neutrals=args.neutrals,
                impurities=args.impurities,
                n_tor=args.n_tor,
                n_plane=args.n_plane,
                n_period=args.n_period,
                modes=args.modes,
                amplitudes=args.amplitudes,
                seeds=dict(args.seed) if args.seed else None,
                random_seed=args.random_seed,
                equilibrium_backend=args.equilibrium_backend or "scipy",
                **imported,
            )
        else:
            state = load_restart(args.restart, neutrals=args.neutrals, impurities=args.impurities)
            config = load_namelist(args.namelist, state, **imported) if args.namelist else None
        physics = config.physics if config else _physics(args.case or "tear_circ_199", args.physics)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.linearization is not None:
        if not isinstance(physics, FullMHD):
            parser.error("--linearization applies to full MHD only")
        physics = replace(physics, jorek_linearization=args.linearization == "jorek")
        if config is not None:
            config = replace(config, physics=physics)
    return state, config, physics, standalone


def _resolve_run_options(parser, args, state, config, physics, standalone):
    if args.mesh_atol is None:
        args.mesh_atol = 1.0e-11 if standalone else 0.0
    if not math.isfinite(args.mesh_atol) or args.mesh_atol < 0:
        parser.error("--mesh-atol must be finite and nonnegative")
    if args.t_end is not None and (not math.isfinite(args.t_end) or args.t_end <= state.t_now):
        parser.error("--t-end must be finite and later than the restart time")
    until_end = args.t_end is not None and args.steps is None and not args.reference
    if args.steps is None:
        args.steps = config.steps if config else max(1, len(args.tstep or ()))
        if args.t_end is not None and args.reference:
            args.steps = len(args.reference)
    assess_error = args.error_rtol is not None or args.error_atol is not None
    explicit_control = assess_error or args.density_floor or args.temperature_floor
    if args.equilibrium_only and assess_error:
        parser.error("Step-doubling error tolerances conflict with --equilibrium-only")
    if args.adaptive is False and explicit_control:
        parser.error("Thermal floors and error tolerances conflict with --no-adaptive")
    if args.adaptive is None:
        args.adaptive = bool(explicit_control or (config and config.adaptive_time))
    try:
        control = (
            AdaptiveTime(
                args.max_retries,
                args.backoff,
                args.growth,
                error_rtol=args.error_rtol,
                error_atol=args.error_atol,
                density_floor=args.density_floor,
                temperature_floor=args.temperature_floor,
            )
            if args.adaptive
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    if config and not args.tstep:
        if args.steps > config.steps:
            parser.error("--steps exceeds the namelist schedule, supply --tstep to override it")
        args.tstep = config.timesteps[: args.steps]
    for key, default in (
        ("gmres_restart", 20),
        ("max_iter", 200),
        ("gmres_rtol", 1.0e-8),
        ("iter_precon", None),
    ):
        if getattr(args, key) is None:
            setattr(args, key, getattr(config, key, default))
    if (args.steps < 1 and not args.equilibrium_only) or (
        args.reference and len(args.reference) != args.steps
    ):
        parser.error("Use a positive step count and one reference per step when comparing")
    if args.tstep and (
        len(args.tstep) not in (1, args.steps)
        or any(not np.isfinite(dt) or dt <= 0 for dt in args.tstep)
    ):
        parser.error("--tstep expects one finite positive length or one per step")
    if not np.isfinite(args.physics_rtol) or args.physics_rtol < 0:
        parser.error("--physics-rtol must be finite and nonnegative")
    if args.atol is not None and (not np.isfinite(args.atol) or args.atol < 0):
        parser.error("Expected a finite, nonnegative tolerance")
    if args.b1_rtol is not None and (
        not args.reference or not np.isfinite(args.b1_rtol) or args.b1_rtol < 0
    ):
        parser.error("--b1-rtol needs --reference and a finite, nonnegative tolerance")
    if args.output_format == "jorek" and not (args.output or args.save_steps or args.checkpoint):
        parser.error("--output-format jorek requires --output, --save-steps or --checkpoint")
    if args.vtk:
        if args.vtk.exists() or (args.output and args.output.resolve() == args.vtk.resolve()):
            parser.error("Expected a new, distinct --vtk path")
        if (
            args.vtk_planes < 1
            or args.vtk_planes == 2
            or args.vtk_subdivisions < 1
            or not np.isfinite(args.vtk_phi)
        ):
            parser.error(
                "Invalid VTK sampling. Use one or at least three planes, a positive subdivision count and a finite angle"
            )
    elif (args.vtk_planes, args.vtk_subdivisions, args.vtk_phi) != (1, 2, 0.0):
        parser.error("VTK sampling options require --vtk")
    if args.output and args.output.exists():
        parser.error(f"Output exists: {args.output}")
    if args.checkpoint:
        if args.checkpoint.exists() or args.checkpoint.is_symlink():
            parser.error(f"Checkpoint exists: {args.checkpoint}")
        if not args.checkpoint.parent.is_dir():
            parser.error(f"Checkpoint parent directory does not exist: {args.checkpoint.parent}")
        checkpoint_path = args.checkpoint.resolve()
        if args.output and checkpoint_path == args.output.resolve():
            parser.error("Expected distinct --checkpoint and --output paths")
        if args.vtk and checkpoint_path == args.vtk.resolve():
            parser.error("Expected distinct --checkpoint and --vtk paths")
        if args.save_steps and checkpoint_path == args.save_steps.resolve():
            parser.error("Expected distinct --checkpoint and --save-steps paths")
    try:
        families = config.mode_families if config else None
        if args.dissection_leaf_size is not None:
            families = (families or ModeFamilies.default(state.n_tor)).with_dissection(
                args.dissection_leaf_size
            )
        if args.subdomain_overlap is not None and args.subdomain_size is None:
            parser.error("--subdomain-overlap requires --subdomain-size")
        if args.subdomain_size is not None:
            families = (families or ModeFamilies.default(state.n_tor)).with_subdomains(
                args.subdomain_size, args.subdomain_overlap
            )
        validate_krylov(args.krylov, families)
    except ValueError as exc:
        parser.error(str(exc))
    if min(args.batch_size, args.max_iter, args.gmres_restart) < 1:
        parser.error("Expected positive batch size, maximum iterations and GMRES restart")
    if not (0 < args.gmres_rtol < 1):
        parser.error("--gmres-rtol must lie in (0, 1)")
    if args.iter_precon is not None and args.iter_precon < 0:
        parser.error("--iter-precon must be nonnegative")
    if args.bootstrap is not None or args.bootstrap_radius is not None:
        if config is None or state.layout_model not in (303, 401, 710):
            parser.error(
                "--bootstrap requires a Model 303, 401, 600, 710 or single-temperature 750 namelist"
            )
        bootstrap = physics.bootstrap
        if args.bootstrap == "off":
            bootstrap = None
        elif args.bootstrap is not None:
            bootstrap = replace(
                bootstrap or Bootstrap(config.central_density), jorek=args.bootstrap == "jorek"
            )
        if args.bootstrap_radius is not None:
            if (
                bootstrap is None
                or not np.isfinite(args.bootstrap_radius)
                or args.bootstrap_radius <= 0
            ):
                parser.error("--bootstrap-radius requires bootstrap and a positive finite radius")
            bootstrap = replace(bootstrap, minor_radius=args.bootstrap_radius)
        physics = replace(physics, bootstrap=bootstrap)
    rmp = config.rmp if config else None
    if args.rmp_ramp:
        if rmp is None:
            parser.error("--rmp-ramp requires RMP_on and both input profiles")
        rmp = replace(rmp, ramp=args.rmp_ramp)
    newton = config.newton if config is not None else None
    if args.newton == "off":
        newton = None
    elif args.newton is not None:
        default = newton or NewtonOptions(rtol=args.gmres_rtol)
        newton = replace(default, jorek_linear_residual=args.newton == "jorek")
    if args.max_newton is not None or args.newton_rtol is not None:
        if newton is None:
            parser.error("--max-newton and --newton-rtol require an enabled Newton solve")
        try:
            newton = replace(
                newton,
                max_iterations=newton.max_iterations
                if args.max_newton is None
                else args.max_newton,
                rtol=newton.rtol if args.newton_rtol is None else args.newton_rtol,
            )
        except ValueError as exc:
            parser.error(str(exc))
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
    return physics, families, rmp, newton, control, until_end


def _run_trajectory(
    parser, args, state, config, physics, families, rmp, newton, control, until_end
):
    history = None
    if args.output_format == "jorek":
        try:
            history = JorekHistory(
                state, config, source=args.restart, physics=None if config else physics
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    def save(path, current):
        if history is None:
            write_checkpoint(path, current)
        else:
            history.write(path)

    def save_atomic(path, current):
        tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            save(tmp, current)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def save_final(current):
        if args.output:
            save(args.output, current)
        if args.vtk:
            f0 = None if current.full_mhd else (physics or ReducedMHD.tearing()).f0
            write_vtk(
                args.vtk,
                current,
                f0=f0,
                phi=args.vtk_phi,
                subdivisions=args.vtk_subdivisions,
                planes=args.vtk_planes,
            )

    if args.equilibrium_only:
        positivity.positive_bounds(
            state,
            density_floor=args.density_floor,
            temperature_floor=args.temperature_floor,
        )
        save_final(state)
        return
    if args.save_steps:
        try:
            args.save_steps.mkdir()
        except OSError as exc:
            parser.error(str(exc))

    session = (
        None
        if args.iter_precon is None
        else SolverSession(args.iter_precon, config.max_steps_no_update if config else 10_000_000)
    )
    samples = []
    lengths = args.tstep or (state.tstep,)
    proposal = math.inf
    for i in count() if until_end else range(args.steps):
        if args.t_end is not None and state.t_now >= args.t_end:
            break
        ceiling = lengths[min(i, len(lengths) - 1)]
        dt = min(ceiling, proposal)
        if args.t_end is not None:
            remaining = args.t_end - state.t_now
            if remaining <= dt * (1.0 + 1.0e-12):
                dt = remaining
        fresh = bool(config and config.restart) and i == 0
        options = {
            "tstep": dt,
            "restart_history": fresh,
            "batch_size": args.batch_size,
            "solver_session": session,
            "physics": physics,
            "mode_families": families,
            "gmres_restart": args.gmres_restart,
            "max_iter": args.max_iter,
            "gmres_rtol": args.gmres_rtol,
            "krylov": args.krylov,
            "newton": newton,
            "rmp": rmp,
            "refinement_steps": args.refinement_steps,
            "correction_restart": args.correction_restart,
            "correction_max_iter": args.correction_max_iter,
            "check_linear_residual": args.check_linear_residual,
            "require_positive": args.require_positive or bool(control),
            "device_assembly": args.device_assembly,
        }
        if control is None:
            state, info = advance(state, **options)
            attempts = 1
        else:
            state, info, attempts = advance_adaptive(state, control=control, **options)
            proposal = math.inf if state.tstep == ceiling else state.tstep * control.growth
        relative = info.residual / info.initial_residual if info.initial_residual else 0.0
        details = ""
        if info.verified_residual is not None:
            details += f" verified_relative_residual={info.verified_residual:.9e}"
        if passes := info.correction_iterations:
            details += (
                f" automatic_corrections={len(passes)}"
                f" automatic_correction_iterations={sum(passes)}"
            )
        if control:
            details += f" dt={state.tstep:.12g} attempts={attempts}"
            if info.local_error_ratio is not None:
                details += f" local_error_ratio={info.local_error_ratio:.9e}"
        if outer := info.newton:
            details += (
                f" newton_iterations={len(outer.damping)}"
                f" newton_relative_residual={outer.relative_residuals[-1]:.9e}"
            )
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
        if history is not None:
            history.append(state)
        if args.checkpoint:
            save_atomic(args.checkpoint, state)
        if args.save_steps:
            save(args.save_steps / f"{state.index_now}.h5", state)
        if args.reference:
            ref = load_restart(
                args.reference[i], neutrals=state.neutrals, impurities=state.impurities
            )
            samples.append(compare_physics(state, ref, mesh_atol=args.mesh_atol))
            if args.atol is not None or args.b1_rtol is not None:
                if args.atol is not None:
                    errors = compare_step(state, ref, args.atol, b1_rtol=args.b1_rtol)
                    print(
                        f"  values max_abs={errors['values']:.9e}  deltas max_abs={errors['deltas']:.9e}"
                    )
                elif (
                    samples[-1].magnetic_error.size < 2
                    or samples[-1].magnetic_error[1] > args.b1_rtol
                ):
                    raise AssertionError("First nonzero magnetic mode exceeds --b1-rtol")
    if args.t_end is not None and state.t_now < args.t_end:
        raise StepRejected(f"Step limit reached at t={state.t_now:.17g}, before --t-end")
    if args.reference:
        if len(samples) != len(args.reference):
            parser.error("Reached --t-end before consuming all reference states")
        report = TrajectoryComparison(tuple(samples))
        print(
            "Maximum trajectory errors "
            + " ".join(f"{k}={v:.5e}" for k, v in report.errors().items())
        )
        report.assert_matches(args.physics_rtol)
    save_final(state)


def main():
    parser = _build_parser()
    args = parser.parse_args()
    state, config, physics, standalone = _load_initial_state(parser, args)
    physics, families, rmp, newton, control, until_end = _resolve_run_options(
        parser, args, state, config, physics, standalone
    )
    device = jax.devices()[0]
    if args.require_gpu and device.platform != "gpu":
        parser.error(f"Expected a GPU, got {device.device_kind}")
    print(f"JAX {jax.__version__} on {device.device_kind}", flush=True)
    if config and config.ignored_keys:
        print("Unused input keys " + ", ".join(config.ignored_keys), flush=True)
    expected_model = physics.model if physics else 199
    if state.model != expected_model:
        parser.error("Restart model does not match --case")
    _run_trajectory(parser, args, state, config, physics, families, rmp, newton, control, until_end)
