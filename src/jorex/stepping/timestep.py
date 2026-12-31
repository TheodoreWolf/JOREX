"""Host-side fixed-boundary MHD timestepping in JAX."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..core.flux import _profile_geometry
from ..core.layout import NumericalAssemblyError, StateGeometryError
from ..core.refinement import bezier_space
from ..core.restart import Restart
from ..models.model199 import ReducedMHD, reduced_element_system
from ..models.model710 import FullMHD, GearStep, batches
from ..models.reference.kink import CircularProfile, _table_device, kink_inputs
from ..models.reference.planes import ordered_batches
from ..physics.bootstrap import bootstrap_surfaces
from ..physics.rmp import RMP, RMPBasis
from ..solvers import positivity
from ..solvers.assembly import _target_options, assemble, unpack_increment
from ..solvers.device_assembly import DeviceBSR, _get_chunk_schedules, _get_device_mesh, _get_plan
from ..solvers.galerkin import block_constraint
from ..solvers.krylov import validate_krylov
from ..solvers.linear import (
    LinearSolveError,
    Solve,
    SolverSession,
    _validate_correction_limits,
    measure_linear_residual,
    solve,
)
from ..solvers.newton import NewtonOptions, solve_newton
from ..solvers.positivity import PositivityError
from ..solvers.radial import ModeFamilies
from .stepper import (
    AdaptiveTime,
    DeviceStepper,
    StepperHistory,
    StepRejected,
    _jit_assemble_199,
    _jit_assemble_199_general,
    _jit_assemble_710,
    _resolve_step_setup,
    prepare_stepper,
)


def _reduced_batch(
    values,
    deltas,
    x,
    size,
    axis,
    bound,
    dt,
    dt_prev,
    physics,
    n_plane,
    n_period,
    bootstrap_table=None,
    modes=None,
    saddles=None,
    vertex=None,
):
    return jax.vmap(
        lambda v, d, coords, sz, nodes: reduced_element_system(
            v,
            d,
            coords,
            sz,
            axis,
            bound,
            dt,
            dt_prev,
            physics,
            bootstrap_table=bootstrap_table,
            saddles=saddles,
            vertex=nodes,
            n_plane=n_plane,
            n_period=n_period,
            modes=modes,
        )
    )(values, deltas, x, size, vertex)


_jit_reduced_batch = partial(jax.jit, static_argnames=("n_plane", "n_period", "modes"))(
    _reduced_batch
)


def _reduced_batches(state, physics, dt_prev, batch_size, *, geometry=None):
    bootstrap_table = (
        None
        if physics.bootstrap is None
        else bootstrap_surfaces(state, f0=physics.f0, options=physics.bootstrap)
    )
    axis, bound, saddles = _profile_geometry(state) if geometry is None else geometry
    ne = len(state.vertex)
    vals = jnp.asarray(state.values)
    dlts = jnp.asarray(state.deltas)
    coords = jnp.asarray(state.x)
    sizes = jnp.asarray(state.size)
    verts = state.vertex
    dt = jnp.float64(state.tstep)
    prev = jnp.float64(dt_prev)
    for start in range(0, ne, batch_size):
        idx = np.minimum(start + np.arange(batch_size), ne - 1)
        v_idx = verts[idx]
        a, b = _jit_reduced_batch(
            vals[v_idx],
            dlts[v_idx],
            coords[v_idx],
            sizes[idx],
            jnp.float64(axis),
            jnp.float64(bound),
            dt,
            prev,
            physics,
            state.n_plane,
            state.n_period,
            bootstrap_table,
            modes=state.modes,
            saddles=saddles,
            vertex=v_idx if physics.has_projected_fields else None,
        )
        count = min(batch_size, ne - start)
        yield start, a[:count], b[:count]


def _step_system(
    state,
    physics,
    edges,
    previous_dt,
    batch_size,
    device_assembly,
    driven_slots=(),
):
    """Assemble one tangent system without consuming a timestep or solver session."""
    linear_run = isinstance(physics, (FullMHD, ReducedMHD)) and physics.linear_run
    fix_axis = isinstance(physics, (FullMHD, ReducedMHD)) and physics.fix_axis_nodes

    if state.full_mhd:
        if not isinstance(physics, FullMHD):
            raise ValueError("Model 710 requires explicit FullMHD parameters")
        if batch_size < 1 or not np.isfinite(state.tstep) or state.tstep <= 0:
            raise ValueError("Expected positive batch size and timestep")
        gear = None
        if previous_dt != state.tstep and state.index_now and physics.zeta:
            gear = GearStep.from_steps(physics.zeta, state.tstep, previous_dt)
        if state.fprof_eq is not None and isinstance(physics.profile, CircularProfile):
            edge = state.fprof_eq[state.boundary != 0, 0]
            for candidate in CircularProfile:
                if candidate != physics.profile and np.allclose(edge, candidate.f0, rtol=1e-4):
                    raise ValueError(
                        f"Restart wall F is near {candidate.f0}, inconsistent with "
                        f"the selected {physics.profile.name.lower()} profile"
                    )
        second = bool(physics.eta_ohmic or physics.hyperdiffusion or physics.use_vms)
        history = bool(physics.zeta)
        if device_assembly:
            if state.fprof_eq is None:
                raise ValueError("Model 710 requires Fprof_eq")
            initial = state.initial_flux_width
            if initial is None and state.index_now != 0:
                raise ValueError("Missing initial flux width")
            plan = _get_plan(
                state, linear_run=linear_run, fix_axis_nodes=fix_axis, driven_slots=driven_slots
            )
            block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
            x_dev, vertex_dev, size_dev, edges_dev, fprof_dev = _get_device_mesh(state, edges)
            grid, y, dy = _table_device(
                physics.profile, physics.ff_coef6, diverted=state.regions is not None
            )
            blocks, rhs, valid_elem, has_outer, valid_flux, valid_geom, init_out = (
                _jit_assemble_710(
                    state.values,
                    state.deltas,
                    x_dev,
                    fprof_dev,
                    vertex_dev,
                    size_dev,
                    edges_dev,
                    jnp.float64(0.0 if initial is None else initial),
                    grid,
                    y,
                    dy,
                    jnp.float64(state.tstep),
                    gear,
                    block_sched,
                    row_sched,
                    plan.penalties,
                    physics=physics,
                    n_blocks=len(plan.layout.cols),
                    n_rows=len(plan.layout.indptr) - 1,
                    batch_size=int(batch_size),
                    linear_stride=state.n_tor if linear_run else 0,
                    n_plane=state.n_plane,
                    n_period=state.n_period,
                    modes=state.modes,
                )
            )
            has_outer_v, valid_flux_v, valid_geom_v, valid_elem_v, init_val = jax.device_get(
                (has_outer, valid_flux, valid_geom, valid_elem, init_out)
            )
            if not bool(has_outer_v):
                raise ValueError("Expected at least one marked exterior boundary edge")
            if not bool(valid_flux_v):
                raise StateGeometryError("Expected the magnetic axis below the boundary flux")
            if not bool(valid_geom_v):
                raise ValueError("Model 710 requires positive R and element Jacobians")
            if not bool(valid_elem_v):
                raise NumericalAssemblyError("Non-finite element contribution")
            state = replace(state, initial_flux_width=float(init_val))
            matrix = DeviceBSR(blocks, plan.layout.cols, plan.layout.indptr, verified_finite=True)
        else:
            data, width = kink_inputs(
                state,
                profile=physics.profile,
                ff_coef6=physics.ff_coef6,
                bootstrap=physics.bootstrap,
                keep_current=physics.keep_current,
                second=second,
                history=history,
            )
            state = replace(state, initial_flux_width=width)
            local = batches(data, state.tstep, physics, batch_size, gear=gear)
            matrix, rhs = assemble(
                state,
                local,
                linear_run=linear_run,
                fix_axis_nodes=fix_axis,
                driven_slots=driven_slots,
            )
    elif state.model in (199, 303, 401, 600) and isinstance(physics, ReducedMHD):
        if batch_size < 1 or not np.isfinite(state.tstep) or state.tstep <= 0:
            raise ValueError("Expected a positive timestep and batch size")
        dt_prev = previous_dt if state.index_now else state.tstep
        if device_assembly:
            plan = _get_plan(
                state,
                linear_run=linear_run,
                fix_axis_nodes=fix_axis,
                **_target_options(state, physics if physics.sheath is not None else None),
            )
            block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
            x_dev, vertex_dev, size_dev, edges_dev, _ = _get_device_mesh(state, edges)
            blocks, rhs, valid_elem, has_outer, valid_flux = _jit_assemble_199_general(
                state.values,
                state.deltas,
                x_dev,
                vertex_dev,
                size_dev,
                edges_dev,
                jnp.float64(state.tstep),
                jnp.float64(dt_prev),
                physics,
                block_sched,
                row_sched,
                plan.penalties,
                targets=plan.targets,
                n_blocks=len(plan.layout.cols),
                n_rows=len(plan.layout.indptr) - 1,
                n_tor=state.n_tor,
                n_plane=state.n_plane,
                n_period=state.n_period,
                modes=state.modes,
                batch_size=int(batch_size),
            )
            has_outer_v, valid_flux_v, valid_elem_v = jax.device_get(
                (has_outer, valid_flux, valid_elem)
            )
            if not bool(has_outer_v):
                raise ValueError("Expected at least one marked exterior boundary edge")
            if not bool(valid_flux_v):
                raise StateGeometryError("Expected the magnetic axis below the boundary flux")
            if not bool(valid_elem_v):
                raise NumericalAssemblyError("Non-finite element contribution")
            matrix = DeviceBSR(blocks, plan.layout.cols, plan.layout.indptr, verified_finite=True)
        else:
            local = _reduced_batches(state, physics, dt_prev, batch_size)
            matrix, rhs = assemble(
                state,
                local,
                linear_run=linear_run,
                fix_axis_nodes=fix_axis,
                sheath_physics=physics if physics.sheath is not None else None,
                scale_nodal=True,
            )
    elif state.model == 199 and physics is None:
        if batch_size < 1 or not np.isfinite(state.tstep) or state.tstep <= 0:
            raise ValueError("Expected a positive timestep and batch size")
        if device_assembly:
            plan = _get_plan(state, linear_run=linear_run, fix_axis_nodes=fix_axis)
            block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
            x_dev, vertex_dev, size_dev, edges_dev, _ = _get_device_mesh(state, edges)
            blocks, rhs, valid_elem, has_outer, valid_flux = _jit_assemble_199(
                state.values,
                x_dev,
                vertex_dev,
                size_dev,
                edges_dev,
                jnp.float64(state.tstep),
                block_sched,
                row_sched,
                plan.penalties,
                n_blocks=len(plan.layout.cols),
                n_rows=len(plan.layout.indptr) - 1,
                batch_size=int(batch_size),
            )
            has_outer_v, valid_flux_v, valid_elem_v = jax.device_get(
                (has_outer, valid_flux, valid_elem)
            )
            if not bool(has_outer_v):
                raise ValueError("Expected at least one marked exterior boundary edge")
            if not bool(valid_flux_v):
                raise StateGeometryError("Expected the magnetic axis below the boundary flux")
            if not bool(valid_elem_v):
                raise NumericalAssemblyError("Non-finite element contribution")
            matrix = DeviceBSR(blocks, plan.layout.cols, plan.layout.indptr, verified_finite=True)
        else:
            local = ordered_batches(state, batch_size)
            matrix, rhs = assemble(state, local, linear_run=linear_run, fix_axis_nodes=fix_axis)
    else:
        raise ValueError(f"Incompatible physics for model {state.model}")

    return state, matrix, rhs


def advance(
    state: Restart,
    *,
    batch_size=32,
    solver_session: SolverSession | None = None,
    physics: FullMHD | ReducedMHD | None = None,
    mode_families: ModeFamilies | None = None,
    tstep: float | None = None,
    restart_history: bool = False,
    gmres_restart: int = 20,
    max_iter: int = 200,
    gmres_rtol: float = 1e-8,
    krylov: str = "gmres",
    newton: NewtonOptions | None = None,
    rmp: RMP | RMPBasis | None = None,
    rmp_delta: float | np.ndarray | jax.Array | None = None,
    refinement_steps: int = 0,
    correction_restart: int | None = None,
    correction_max_iter: int | None = None,
    check_linear_residual: bool = False,
    require_positive: bool = False,
    device_assembly: bool = True,
) -> tuple[Restart, Solve]:
    """Advance a fixed-boundary MHD state by one implicit timestep.

    Model 199 uses the fixed circular tearing parameters when ``physics=None``,
    or configurable :class:`jorex.models.model199.ReducedMHD` parameters via the
    general Model 199 weak form. Model 710 requires an explicit FullMHD
    instance (for example FullMHD() or FullMHD.tearing()). Set tstep to change
    the timestep length (rebuilds factors and rescales Gear history). Pass a
    SolverSession across calls to reuse the radial block-tridiagonal
    preconditioner using JOREK's iteration-count policy. Pass NewtonOptions
    to control nonlinear corrections and residual-based step rejection.
    Pass rmp_delta to override the prepared RMP ramps with explicit
    per-channel increments for this step.
    Refined restarts condense each tangent on the host. The returned solve
    has a native increment and residuals in the independent equations.
    """
    if rmp_delta is not None and rmp is None:
        raise ValueError("rmp_delta requires rmp")
    validate_krylov(krylov, mode_families)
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
        positivity.positive_bounds(state)
    physics, mode_families, edges, ring_blocks, driven_slots = _resolve_step_setup(
        state, physics, mode_families, newton, rmp
    )
    linear_run = bool(physics and physics.linear_run)
    constraint = None
    if state.refinement is not None:
        space = bezier_space(state)
        constraint = block_constraint(space, state.n_tor * len(state.fields))
        ring_blocks = None  # The independent block numbers no longer follow native rings.

    def system(candidate, parameters, *, predictor=False):
        candidate, matrix, rhs = _step_system(
            candidate,
            parameters,
            edges,
            previous_dt,
            batch_size,
            device_assembly,
            driven_slots,
        )
        if predictor and rmp is not None:
            rhs = rmp.prepare(candidate).apply(
                rhs, candidate.values, candidate.t_now, candidate.tstep, rmp_delta=rmp_delta
            )
        if constraint is not None:
            if isinstance(matrix, DeviceBSR):
                matrix = matrix.host()
            matrix = constraint.T @ matrix @ constraint
            matrix.sort_indices()
            rhs = constraint.T @ np.asarray(rhs)
        return candidate, matrix, rhs

    def unpack(candidate, increment):
        if constraint is not None:
            increment = constraint @ increment
        return unpack_increment(candidate, increment)

    state, matrix, rhs = system(state, physics, predictor=True)
    extra = {"mode_families": mode_families}
    if krylov != "gmres":
        extra["krylov"] = krylov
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

        def solve_correction(tangent, load, tolerance, iteration):
            # Only the predictor participates in the cross-step reuse policy.
            # Trial tangents get fresh factors and never replace the accepted cache.
            method = solve if iteration else linear_solve
            settings = extra if tolerance is None else {**extra, "rtol": tolerance}
            return method(
                tangent,
                load,
                ring_blocks=ring_blocks,
                restart=gmres_restart,
                max_iter=max_iter,
                refinement_steps=refinement_steps,
                **settings,
            )

        if newton is None:
            result = solve_correction(matrix, rhs, None, 0)
        else:
            result = solve_newton(
                state,
                physics,
                matrix,
                rhs,
                newton,
                system,
                solve_correction,
                require_positive,
                unpack=unpack,
            )
        if check_linear_residual:
            check = measure_linear_residual(matrix, rhs, result, solver_session)
            result = replace(result, linear_residual=check)
        if constraint is not None:
            result = replace(result, increment=constraint @ result.increment)
        delta = unpack_increment(state, result.increment)
        values = state.values + delta
        if linear_run:
            # update_values skips n=0 entirely, including its stored history.
            values[:, 0] = state.values[:, 0]
            delta[:, 0] = state.deltas[:, 0]
        if not np.isfinite(values).all():
            raise LinearSolveError("Nonfinite state after solve")
        updated = replace(
            state,
            values=values,
            deltas=delta,
            t_now=next_time,
            index_now=state.index_now + 1,
            restart_tstep=(elapsed if state.index_now and elapsed != state.tstep else None),
        )
        if require_positive:
            positivity.positive_bounds(updated)
    return updated, result


_DEFAULT_ADAPTIVE = AdaptiveTime()


def advance_adaptive(
    state: Restart,
    *,
    tstep: float | None = None,
    control: AdaptiveTime = _DEFAULT_ADAPTIVE,
    **options,
) -> tuple[Restart, Solve, int]:
    """Try one host step, returning the accepted state, solve and attempt count.

    Only recoverable numerical failures are retried. The accepted state's
    tstep holds the actual length. Reuse the same SolverSession across calls.
    With error_rtol set, two independent half steps estimate local error.
    The full step is retained when Solve.local_error_ratio is at most one.
    Explicit RMP increments scale with each trial and probe length.
    """
    length = state.tstep if tstep is None else tstep
    drive = options.get("rmp_delta")
    if drive is not None:
        drive = np.asarray(drive, dtype=np.float64)
    if not isinstance(control, AdaptiveTime):
        raise TypeError("Expected an AdaptiveTime policy")
    options.setdefault("require_positive", control.require_positive)
    floors = {
        "density_floor": control.density_floor,
        "temperature_floor": control.temperature_floor,
    }
    raised_floors = any(floors.values())
    if raised_floors and not options["require_positive"]:
        raise ValueError("Thermal floors require positivity checks")
    if options["require_positive"]:
        positivity.positive_bounds(state, **floors)
    session = options.get("solver_session")
    check_error = control.error_rtol is not None
    for attempt in range(control.max_retries + 1):
        try:
            # Keep the accepted cache alive until *all* trial checks pass.
            # advance handles its own new-block and iteration-count policy.
            pending = (
                session._pending_step(new_block=True)
                if (check_error or raised_floors) and isinstance(session, SolverSession)
                else nullcontext()
            )
            with pending:
                if drive is not None:
                    options["rmp_delta"] = drive * control.backoff**attempt
                updated, result = advance(state, tstep=length, **options)
                if raised_floors:
                    positivity.positive_bounds(updated, **floors)
                if check_error:
                    half = length / 2
                    if not state.t_now < state.t_now + half < updated.t_now:
                        raise LinearSolveError("Half step does not advance the simulation clock")
                    # A probe must never mutate the caller's preconditioner.
                    probe = dict(options, solver_session=None, check_linear_residual=False)
                    if drive is not None:
                        probe["rmp_delta"] = 0.5 * options["rmp_delta"]
                    mid, _ = advance(state, tstep=half, **probe)
                    if raised_floors:
                        positivity.positive_bounds(mid, **floors)
                    probe["restart_history"] = False
                    try:
                        fine, _ = advance(mid, tstep=half, **probe)
                    except StateGeometryError as exc:
                        # A bad trial midpoint can recover at a smaller timestep.
                        raise NumericalAssemblyError(str(exc)) from exc
                    if raised_floors:
                        positivity.positive_bounds(fine, **floors)
                    ratio = control.error_ratio(state.values, updated.values, fine.values)
                    if not np.isfinite(ratio) or ratio > 1:
                        raise LinearSolveError(f"Step-doubling error ratio {ratio:g} exceeds one")
                    result = replace(result, local_error_ratio=float(ratio))
                return updated, result, attempt + 1
        except StateGeometryError:
            # Invalid flux/surface geometry on the initial state cannot be fixed by shrinking dt.
            raise
        except (LinearSolveError, PositivityError, NumericalAssemblyError) as exc:
            if (
                attempt == control.max_retries
                or state.t_now + length * control.backoff <= state.t_now
            ):
                raise StepRejected(
                    f"Step {state.index_now + 1} rejected after {attempt + 1} attempts, last dt={length:g}"
                ) from exc
            length *= control.backoff
    raise AssertionError("unreachable")


__all__ = [
    "AdaptiveTime",
    "DeviceStepper",
    "StepRejected",
    "StepperHistory",
    "advance",
    "advance_adaptive",
    "prepare_stepper",
]
