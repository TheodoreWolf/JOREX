"""Advance fixed-boundary reduced and full MHD cases in JAX."""

import argparse
import math
import tomllib
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import positivity
from .assembly import assemble, unpack_increment
from .bootstrap import Bootstrap, _bootstrap_surfaces, bootstrap_surfaces
from .checkpoint import compare_step, write_checkpoint
from .device_assembly import DeviceBSR, _get_chunk_schedules, _get_plan, assemble_chunked
from .eqdsk import read_eqdsk
from .equilibrium import _circular_fluxes_device, fixed_boundary_fluxes, limiter_edges
from .fourier import synthesize, validate_spectrum
from .initialization import initialize_from_namelist
from .kink import CircularProfile, _table, kink_inputs, kink_inputs_device
from .krylov import KRYLOV_METHODS, validate_krylov
from .legacy import ArchivedDrive, archived_drive, restart_flux_width
from .loops import while_loop_bounded, whilei_loop
from .model199 import ParallelFlow, ReducedMHD, reduced_element_system
from .model710 import FullMHD, GearStep, _element_system, _is_active, batches
from .namelist import load_namelist
from .newton import NewtonOptions, solve_newton, solve_newton_device
from .ordered_inputs import _quadrature, ordered_inputs_device
from .output import JorekHistory
from .planes import _ORDERED_KEYS, ordered_batches, ordered_element
from .positivity import PositivityError
from .profiles import EquilibriumProfiles
from .radial import ModeFamilies, _build_families, partition
from .restart import Restart, load_restart, thermal_indices
from .rmp import RMP, _BoundaryLoad
from .solver import (
    LinearSolveError,
    Solve,
    SolverSession,
    _validate_correction_limits,
    measure_linear_residual,
    solve,
    solve_linear_device,
    solve_linear_device_with_info,
)
from .trajectory import TrajectoryComparison, compare_physics
from .vtk import write_vtk


def _is_positive_device(values, vertex, size, n_plane, model, neutrals=False):
    """Check positive density and temperature at all Gauss points across all planes."""
    n = vertex.shape[0]
    size_flat = size.reshape(n, 16)
    _, basis_np = _quadrature()
    h = jnp.asarray(basis_np[0])
    cols = thermal_indices(model, values.shape[-1], neutrals=neutrals)
    selected = values[..., cols]
    rt = selected[vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, values.shape[1], len(cols))
    coeff = rt * size_flat[:, :, None, None]
    samples = synthesize(jnp.einsum("eihf,qi->eqfh", coeff, h), n_plane)
    return jnp.all(samples > 0.0)


def _assemble_199_general_device(
    values,
    deltas,
    x,
    vertex,
    size,
    boundary,
    dt,
    dt_prev,
    physics,
    block_schedule,
    row_schedule,
    penalties,
    *,
    n_blocks,
    n_rows,
    n_tor,
    n_plane,
    n_period,
    batch_size,
):
    axis, bound, has_outer = _circular_fluxes_device(values, x, vertex, size, boundary)
    valid_flux = jnp.isfinite(axis) & jnp.isfinite(bound) & (axis < bound)
    bootstrap_table = None
    if physics.bootstrap is not None:
        bootstrap_table = _bootstrap_surfaces(
            values[vertex, 0, :, 0] * size,
            x[vertex] * size[..., None],
            boundary,
            physics.f0,
            physics.bootstrap,
        )
    per_element = {
        "values": values[vertex],
        "deltas": deltas[vertex],
        "x": x[vertex],
        "size": size,
    }
    blocks, rhs, valid_elem, _ = assemble_chunked(
        lambda elem: reduced_element_system(
            elem["values"],
            elem["deltas"],
            elem["x"],
            elem["size"],
            axis,
            bound,
            dt,
            dt_prev,
            physics,
            bootstrap_table=bootstrap_table,
            n_plane=n_plane,
            n_period=n_period,
        ),
        per_element,
        block_schedule,
        row_schedule,
        penalties,
        ne=vertex.shape[0],
        n_blocks=n_blocks,
        n_rows=n_rows,
        width=values.shape[-1] * n_tor,
        batch_size=batch_size,
        linear_stride=n_tor if physics.linear_run else 0,
    )
    return blocks, rhs, valid_elem, has_outer, valid_flux


_jit_assemble_199_general = partial(
    jax.jit,
    static_argnames=("n_blocks", "n_rows", "n_tor", "n_plane", "n_period", "batch_size"),
)(_assemble_199_general_device)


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
):
    return jax.vmap(
        lambda v, d, coords, sz: reduced_element_system(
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
            n_plane=n_plane,
            n_period=n_period,
        )
    )(values, deltas, x, size)


_jit_reduced_batch = partial(jax.jit, static_argnames=("n_plane", "n_period"))(_reduced_batch)


def _reduced_batches(state, physics, dt_prev, batch_size):
    bootstrap_table = (
        None
        if physics.bootstrap is None
        else bootstrap_surfaces(state, f0=physics.f0, options=physics.bootstrap)
    )
    axis, bound = fixed_boundary_fluxes(state)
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
        )
        count = min(batch_size, ne - start)
        yield start, a[:count], b[:count]


def _assemble_199_device(
    values,
    x,
    vertex,
    size,
    boundary,
    tstep,
    block_schedule,
    row_schedule,
    penalties,
    *,
    n_blocks,
    n_rows,
    batch_size,
):
    data, has_outer, valid_flux = ordered_inputs_device(values, x, vertex, size, boundary)
    constants = {"H": data["H"], "H_s": data["H_s"], "H_t": data["H_t"], "tstep": tstep}
    per_element = {key: data[key] for key in _ORDERED_KEYS}
    blocks, rhs, valid_elem, _ = assemble_chunked(
        lambda elem: ordered_element({**constants, **elem}),
        per_element,
        block_schedule,
        row_schedule,
        penalties,
        ne=vertex.shape[0],
        n_blocks=n_blocks,
        n_rows=n_rows,
        width=18,
        batch_size=batch_size,
        linear_stride=0,
    )
    return blocks, rhs, valid_elem, has_outer, valid_flux


_jit_assemble_199 = partial(jax.jit, static_argnames=("n_blocks", "n_rows", "batch_size"))(
    _assemble_199_device
)


def _assemble_710_device(
    values,
    deltas,
    x,
    fprof_eq,
    vertex,
    size,
    boundary,
    initial_flux_width,
    archive,
    grid,
    y,
    dy,
    dt,
    gear,
    block_schedule,
    row_schedule,
    penalties,
    *,
    physics,
    second,
    history,
    n_blocks,
    n_rows,
    batch_size,
    linear_stride,
    n_plane,
    n_period,
):
    data, init_out, has_outer, valid_flux, valid_geom = kink_inputs_device(
        values,
        deltas,
        x,
        fprof_eq,
        vertex,
        size,
        boundary,
        initial_flux_width,
        archive,
        grid,
        y,
        dy,
        second=second,
        history=history,
        f0=physics.profile.f0,
        t0=physics.profile.t0,
        t1=physics.profile.t1,
        profiles=physics.profile if isinstance(physics.profile, EquilibriumProfiles) else None,
        bootstrap=physics.bootstrap,
        keep_current=physics.keep_current,
        n_plane=n_plane,
        n_period=n_period,
    )
    blocks, rhs, valid_elem, _ = assemble_chunked(
        lambda elem: _element_system(elem, dt, physics, False, gear),
        data,
        block_schedule,
        row_schedule,
        penalties,
        ne=vertex.shape[0],
        n_blocks=n_blocks,
        n_rows=n_rows,
        width=values.shape[-1] * values.shape[1],
        batch_size=batch_size,
        linear_stride=linear_stride,
    )
    return blocks, rhs, valid_elem, has_outer, valid_flux, valid_geom, init_out


_jit_assemble_710 = partial(
    jax.jit,
    static_argnames=(
        "physics",
        "second",
        "history",
        "n_blocks",
        "n_rows",
        "batch_size",
        "linear_stride",
        "n_plane",
        "n_period",
    ),
)(_assemble_710_device)


@dataclass(frozen=True)
class AdaptiveTime:
    """Back off after a failed step and grow back to the requested step length."""

    max_retries: int = 4
    backoff: float = 0.5
    growth: float = 1.25
    require_positive: bool = True

    def __post_init__(self):
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not 0 < self.backoff < 1:
            raise ValueError("backoff must lie strictly in (0, 1)")
        if not math.isfinite(self.growth) or self.growth < 1:
            raise ValueError("growth must be finite and at least one")
        if not isinstance(self.require_positive, bool):
            raise TypeError("require_positive must be a boolean")


class StepRejected(RuntimeError):
    """All candidate lengths were rejected. No solution update was committed."""


@dataclass(frozen=True)
class DeviceStepper:
    """Pure-JAX differentiable single-step and multi-step simulator for Models 199, 303, 401 and 710.

    Construct once with :func:`prepare_stepper` to precompute the static mesh,
    BSR assembly schedules, and radial ring partition on device. Every method
    below stays entirely in JAX arrays and supports ``jax.jit``, ``jax.grad``,
    ``jax.jvp``, and ``jax.vmap`` (using ``custom_linear_solve`` for the implicit
    GMRES step, :func:`jorex.loops.while_loop_bounded` for variable-length
    rollouts, and :func:`jorex.loops.whilei_loop` for adaptive dt backoff).
    """

    model: int
    n_fields: int
    n_tor: int
    n_blocks: int
    n_rows: int
    batch_size: int
    x: jax.Array
    vertex: jax.Array
    size: jax.Array
    boundary: jax.Array
    index: jax.Array
    block_sched: tuple
    row_sched: tuple
    penalties: tuple
    cols: jax.Array
    gather: jax.Array
    rings: int
    pad: int
    ring_blocks: int | None
    block_width: int
    slots: tuple
    default_dt: float
    default_prev_dt: float
    gmres_restart: int
    max_iter: int
    gmres_rtol: float
    krylov: str
    transpose_rtol: float | None
    physics: FullMHD | ReducedMHD | None = None
    fprof_eq: jax.Array | None = None
    grid: jax.Array | None = None
    y: jax.Array | None = None
    dy: jax.Array | None = None
    second: bool = False
    history: bool = False
    linear_stride: int = 0
    linear_run: bool = False
    initial_flux_width: float = 0.0
    archive: ArchivedDrive | None = None
    initial_index: int = 0
    n_plane: int = 4
    n_period: int = 1
    iter_precon: int | None = None
    max_steps_no_update: int = 10_000_000
    mode_families: ModeFamilies | None = None

    newton: NewtonOptions | None = None
    boundary_load: _BoundaryLoad | None = None
    initial_time: float = 0.0

    def _unpack_increment(self, increment: jax.Array) -> jax.Array:
        shape = (self.n_rows, self.n_fields, self.n_tor)
        return increment.reshape(shape)[self.index].transpose(0, 3, 1, 2)

    def _resolve_physics(self, physics):
        if physics is None:
            return self.physics
        if self.model in (710, 750):
            if (
                not isinstance(physics, FullMHD)
                or physics.model != self.model
                or physics.n_fields != self.n_fields
            ):
                raise TypeError(f"Model {self.model} requires matching FullMHD parameters")
            if (
                (physics.neutrals is None) != (self.physics.neutrals is None)
                or physics.profile != self.physics.profile
                or physics.ff_coef6 != self.physics.ff_coef6
                or physics.two_rank != self.physics.two_rank
                or physics.linear_run != self.linear_run
                or physics.fix_axis_nodes != self.physics.fix_axis_nodes
            ):
                raise ValueError(
                    "Dynamic physics overrides must match the prepared profile, ff_coef6, "
                    "linear_run, and fix_axis_nodes"
                )
            return physics
        if (
            not isinstance(physics, ReducedMHD)
            or physics.model != self.model
            or physics.n_fields != self.n_fields
        ):
            raise TypeError(
                f"Model {self.model} dynamic physics requires matching ReducedMHD parameters"
            )
        if physics.linear_run != self.linear_run or physics.fix_axis_nodes != bool(
            self.physics and self.physics.fix_axis_nodes
        ):
            raise ValueError(
                "Dynamic physics must match the prepared linear_run and fix_axis_nodes settings"
            )
        return physics

    def _assemble_step(self, values, deltas, dt, previous_dt, init_width, phys):
        # A differentiated physical parameter can be the only traced
        # input. Convert captured host restarts before the mesh gathers.
        values, deltas = jnp.asarray(values), jnp.asarray(deltas)
        dt = jnp.asarray(dt, dtype=jnp.float64)
        init_width = jnp.asarray(init_width, dtype=jnp.float64)
        if self.model in (710, 750):
            has_zeta = _is_active(phys.zeta)
            gear = None
            if has_zeta and previous_dt is not None:
                prev_dt = jnp.asarray(previous_dt, dtype=jnp.float64)
                zeta_eff = phys.zeta * 2.0 * dt / (dt + prev_dt)
                gear = GearStep(zeta_eff, prev_dt)
            second = bool(_is_active(phys.eta_ohmic) or phys.hyperdiffusion)
            history = bool(has_zeta)
            blocks, rhs, _ve, _ho, _vf, _vg, init_out = _assemble_710_device(
                values,
                deltas,
                self.x,
                self.fprof_eq,
                self.vertex,
                self.size,
                self.boundary,
                init_width,
                self.archive,
                self.grid,
                self.y,
                self.dy,
                dt,
                gear,
                self.block_sched,
                self.row_sched,
                self.penalties,
                physics=phys,
                second=second,
                history=history,
                n_blocks=self.n_blocks,
                n_rows=self.n_rows,
                batch_size=self.batch_size,
                linear_stride=self.linear_stride,
                n_plane=self.n_plane,
                n_period=self.n_period,
            )
            return blocks, jnp.where(_ve & _ho & _vf & _vg, rhs, jnp.nan), init_out
        if isinstance(phys, ReducedMHD):
            prev_dt = dt if previous_dt is None else jnp.asarray(previous_dt, dtype=jnp.float64)
            blocks, rhs, _ve, _ho, _vf = _assemble_199_general_device(
                values,
                deltas,
                self.x,
                self.vertex,
                self.size,
                self.boundary,
                dt,
                prev_dt,
                phys,
                self.block_sched,
                self.row_sched,
                self.penalties,
                n_blocks=self.n_blocks,
                n_rows=self.n_rows,
                n_tor=self.n_tor,
                n_plane=self.n_plane,
                n_period=self.n_period,
                batch_size=self.batch_size,
            )
            return blocks, jnp.where(_ve & _ho & _vf, rhs, jnp.nan), init_width
        blocks, rhs, _ve, _ho, _vf = _assemble_199_device(
            values,
            self.x,
            self.vertex,
            self.size,
            self.boundary,
            dt,
            self.block_sched,
            self.row_sched,
            self.penalties,
            n_blocks=self.n_blocks,
            n_rows=self.n_rows,
            batch_size=self.batch_size,
        )
        return blocks, jnp.where(_ve & _ho & _vf, rhs, jnp.nan), init_width

    def _apply_increment(self, values, deltas, increment):
        delta = self._unpack_increment(increment)
        next_values = values + delta
        if self.linear_run:
            next_values = next_values.at[:, 0].set(values[:, 0])
            delta = delta.at[:, 0].set(deltas[:, 0])
        return next_values, delta

    def _step_with_width(self, values, deltas, dt, previous_dt, init_width, phys=None, time=None):
        phys = self._resolve_physics(phys)
        blocks, rhs, init_out = self._assemble_step(
            values, deltas, dt, previous_dt, init_width, phys
        )
        if self.boundary_load is not None:
            rhs = self.boundary_load.apply(
                rhs, values, self.initial_time if time is None else time, dt
            )
        if self.newton is not None:
            increment, _ = solve_newton_device(
                self, values, deltas, dt, previous_dt, init_out, phys, blocks, rhs
            )
        else:
            increment = solve_linear_device(
                blocks,
                self.cols,
                self.gather,
                rhs,
                self.slots,
                rings=self.rings,
                pad=self.pad,
                ring_blocks=self.ring_blocks,
                block_width=self.block_width,
                mode_families=self.mode_families,
                restart=self.gmres_restart,
                max_iter=self.max_iter,
                rtol=self.gmres_rtol,
                krylov=self.krylov,
                transpose_rtol=self.transpose_rtol,
            )
        next_values, delta = self._apply_increment(values, deltas, increment)
        return next_values, delta, init_out

    def _empty_factors(self):
        dummy = jax.ShapeDtypeStruct(
            (self.n_blocks, self.block_width, self.block_width), jnp.float64
        )
        spec = jax.eval_shape(
            lambda d: _build_families(
                d,
                self.slots,
                rings=self.rings,
                pad=self.pad,
                ring_blocks=self.ring_blocks,
                block_width=self.block_width,
                mode_families=self.mode_families,
            ),
            dummy,
        )
        return jax.tree.map(lambda s: jnp.zeros(s.shape, dtype=s.dtype), spec)

    def _uses_gear(self, phys) -> bool:
        return phys is not None and _is_active(phys.zeta)

    def step(
        self,
        values: jax.Array,
        deltas: jax.Array,
        dt: float | jax.Array | None = None,
        *,
        previous_dt: float | jax.Array | None = None,
        time: float | jax.Array | None = None,
        initial_flux_width: float | jax.Array | None = None,
        physics: FullMHD | ReducedMHD | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Advance one implicit timestep. For successive driven steps pass
        the current absolute time, which defaults to the restart time.
        """
        dt_val = self.default_dt if dt is None else dt
        init_w = self.initial_flux_width if initial_flux_width is None else initial_flux_width
        next_values, next_deltas, _ = self._step_with_width(
            values, deltas, dt_val, previous_dt, init_w, physics, time
        )
        return next_values, next_deltas

    def adaptive_step(
        self,
        values: jax.Array,
        deltas: jax.Array,
        dt: float | jax.Array | None = None,
        *,
        max_retries: int = 4,
        backoff: float = 0.5,
        require_positive: bool = False,
        previous_dt: float | jax.Array | None = None,
        time: float | jax.Array | None = None,
        initial_flux_width: float | jax.Array | None = None,
        physics: FullMHD | ReducedMHD | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Advance by one step with differentiable dt backoff via ``whilei_loop``.

        Retries with ``dt * backoff**attempt`` up to ``max_retries`` times when
        GMRES fails to converge or (if ``require_positive=True``) density or
        temperature becomes non-positive at any Gauss-point plane sample. Only
        the winning attempt enters the derivative graph.

        Returns ``(next_values, next_deltas, dt_used, attempts, converged)``.
        """
        control = AdaptiveTime(max_retries, backoff, require_positive=require_positive)
        phys = self._resolve_physics(physics)
        length = jnp.asarray(self.default_dt if dt is None else dt, dtype=jnp.float64)
        width = jnp.asarray(
            self.initial_flux_width if initial_flux_width is None else initial_flux_width,
            dtype=jnp.float64,
        )
        previous = length if previous_dt is None else jnp.asarray(previous_dt, dtype=jnp.float64)
        v, d, _, used, ok, attempts = self._retry(
            values,
            deltas,
            length,
            previous,
            jnp.bool_(previous_dt is not None),
            width,
            phys,
            control,
            self.initial_time if time is None else time,
        )
        return v, d, used, attempts, ok

    def _retry(self, values, deltas, dt, previous, has_previous, width, phys, control, time):
        """Evaluate each trial from the same accepted state, including the Gear history."""

        def cond(state, *_):
            *_, ok, count = state
            return ~ok & (count <= control.max_retries)

        def trial(i, stats, vals, dlts, requested, prev, has_prev, init_width, parameters, start):
            length = requested * jnp.asarray(control.backoff, dtype=jnp.float64) ** i
            use_prev = jnp.where(has_prev, prev, length) if self._uses_gear(parameters) else None
            v, d, w = self._step_with_width(
                vals, dlts, length, use_prev, init_width, parameters, start
            )
            ok = (
                (length > 0)
                & jnp.isfinite(length)
                & jnp.all(jnp.isfinite(v))
                & jnp.all(jnp.isfinite(d))
            )
            if control.require_positive:
                ok = ok & _is_positive_device(
                    v,
                    self.vertex,
                    self.size,
                    self.n_plane,
                    self.model,
                    self.model == 750 and self.physics.neutrals is not None,
                )
            return (v, d, w, length, ok, i + jnp.int32(1)), stats

        initial = (values, deltas, width, dt, jnp.bool_(False), jnp.int32(0))
        out = whilei_loop(
            cond,
            trial,
            (initial, jnp.int32(0)),
            values,
            deltas,
            dt,
            previous,
            has_previous,
            width,
            phys,
            jnp.asarray(time, dtype=jnp.float64),
        )
        v, d, w, used, ok, attempts = out.state
        # Never pass a rejected state or a failed trial's width to the next step.
        return (
            jnp.where(ok, v, values),
            jnp.where(ok, d, deltas),
            jnp.where(ok, w, width),
            jnp.where(ok, used, 0.0),
            ok,
            attempts,
        )

    def rollout(
        self,
        values: jax.Array,
        deltas: jax.Array,
        *,
        steps: int,
        dt: float | jax.Array | None = None,
        t0: float | jax.Array | None = None,
        restart_history: bool = False,
        checkpoint: bool = False,
        physics: FullMHD | ReducedMHD | None = None,
        iter_precon: int | None = None,
        return_stats: bool = False,
    ):
        """Advance a fixed number of timesteps via ``jax.lax.scan``.

        Pass a scalar dt or a vector of one length per step, e.g.
        ``dt=config.timesteps`` for a namelist. Set ``restart_history=True``
        on a fresh JOREK restart to reconstruct the previous Gear step.
        Set ``iter_precon`` (here or in :func:`prepare_stepper`) to reuse radial
        preconditioner LU factors across steps using JOREK's two-step GMRES
        iteration rule while keeping reverse-mode AD exact.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        phys = self._resolve_physics(physics)
        reuse_limit = self.iter_precon if iter_precon is None else iter_precon
        if self.mode_families is not None and self.mode_families.direct:
            reuse_limit = None
        if reuse_limit is not None and reuse_limit < 0:
            raise ValueError("iter_precon must be nonnegative")
        dt_val = jnp.asarray(self.default_dt if dt is None else dt, dtype=jnp.float64)
        if dt_val.ndim == 0:
            schedule = jnp.broadcast_to(dt_val, (steps,))
        elif dt_val.shape == (steps,):
            schedule = dt_val
        else:
            raise ValueError("dt must be scalar or contain one length per step")
        times = None
        if self.boundary_load is not None:
            t = jnp.asarray(self.initial_time if t0 is None else t0, dtype=jnp.float64)
            times = t + jnp.concatenate((jnp.zeros(1, dtype=t.dtype), jnp.cumsum(schedule[:-1])))
        uses_gear = self._uses_gear(phys)
        has_prev_init = jnp.bool_(self.initial_index > (1 if restart_history else 0))
        previous = self.default_prev_dt if restart_history else self.default_dt
        prev_dt_init = jnp.asarray(previous, dtype=jnp.float64)
        init_w = jnp.asarray(self.initial_flux_width, dtype=jnp.float64)

        if reuse_limit is None and not return_stats:

            def body(carry, timing):
                dt_val, time = timing
                vals, dlts, prev_dt, has_prev, width = carry
                use_prev = jnp.where(has_prev, prev_dt, dt_val) if uses_gear else None
                nxt_v, nxt_d, nxt_w = self._step_with_width(
                    vals, dlts, dt_val, use_prev, width, phys, time
                )
                return (nxt_v, nxt_d, dt_val, jnp.bool_(True), nxt_w), nxt_v

            step_fn = jax.checkpoint(body) if checkpoint else body
            (final_v, final_d, _, _, _), history = jax.lax.scan(
                step_fn, (values, deltas, prev_dt_init, has_prev_init, init_w), (schedule, times)
            )
            return final_v, final_d, history

        init_factors = self._empty_factors()
        init_last = jnp.int32(0 if reuse_limit is None else reuse_limit)

        def body_reuse(carry, timing):
            dt_val, time = timing
            (
                vals,
                dlts,
                prev_dt,
                has_prev,
                width,
                has_factors,
                factors,
                last_iters,
                prev_iters,
                steps_since,
                last_dt,
            ) = carry
            use_prev = jnp.where(has_prev, prev_dt, dt_val) if uses_gear else None
            blocks, rhs, nxt_w = self._assemble_step(vals, dlts, dt_val, use_prev, width, phys)
            if self.boundary_load is not None:
                rhs = self.boundary_load.apply(rhs, vals, time, dt_val)
            if reuse_limit is None:
                can_reuse = jnp.bool_(False)
            else:
                can_reuse = (
                    has_factors
                    & (dt_val == last_dt)
                    & (last_iters + prev_iters <= 2 * reuse_limit)
                    & (steps_since < self.max_steps_no_update)
                )
            blocks_c = jax.lax.stop_gradient(blocks)
            cur_factors = jax.lax.cond(
                can_reuse,
                lambda _: factors,
                lambda _: _build_families(
                    blocks_c,
                    self.slots,
                    rings=self.rings,
                    pad=self.pad,
                    ring_blocks=self.ring_blocks,
                    block_width=self.block_width,
                    mode_families=self.mode_families,
                ),
                None,
            )
            if self.newton is not None:
                increment, outer = solve_newton_device(
                    self, vals, dlts, dt_val, use_prev, nxt_w, phys, blocks, rhs, cur_factors
                )
                iters, predictor_iters, status = outer[:3].astype(jnp.int32)
            else:
                increment, iters, status = solve_linear_device_with_info(
                    blocks,
                    self.cols,
                    self.gather,
                    rhs,
                    self.slots,
                    rings=self.rings,
                    pad=self.pad,
                    ring_blocks=self.ring_blocks,
                    block_width=self.block_width,
                    mode_families=self.mode_families,
                    restart=self.gmres_restart,
                    max_iter=self.max_iter,
                    rtol=self.gmres_rtol,
                    krylov=self.krylov,
                    transpose_rtol=self.transpose_rtol,
                    factors=cur_factors,
                )
                predictor_iters = iters
                outer = None
            nxt_v, nxt_d = self._apply_increment(vals, dlts, increment)
            nxt_steps_since = jnp.where(can_reuse, steps_since + jnp.int32(1), jnp.int32(0))
            next_carry = (
                nxt_v,
                nxt_d,
                dt_val,
                jnp.bool_(True),
                nxt_w,
                jnp.bool_(True),
                cur_factors,
                predictor_iters,
                last_iters,
                nxt_steps_since,
                dt_val,
            )
            return next_carry, (nxt_v, iters, ~can_reuse, status, outer)

        step_fn = jax.checkpoint(body_reuse) if checkpoint else body_reuse
        init_carry = (
            values,
            deltas,
            prev_dt_init,
            has_prev_init,
            init_w,
            jnp.bool_(False),
            init_factors,
            init_last,
            jnp.int32(0),
            jnp.int32(0),
            schedule[0],
        )
        final_carry, (history, iters_hist, refreshed_hist, status_hist, outer_hist) = jax.lax.scan(
            step_fn, init_carry, (schedule, times)
        )
        final_v, final_d = final_carry[0], final_carry[1]
        if return_stats:
            stats = {
                "iterations": iters_hist,
                "refreshed": refreshed_hist,
                "factorizations": jnp.sum(refreshed_hist.astype(jnp.int32)),
                "status": status_hist,
            }
            if outer_hist is not None:
                stats["newton_iterations"] = outer_hist[:, 3].astype(jnp.int32)
                stats["newton_relative_residual"] = outer_hist[:, 4]
            return final_v, final_d, history, stats
        return final_v, final_d, history

    def rollout_until(
        self,
        values: jax.Array,
        deltas: jax.Array,
        *,
        t_end: float | jax.Array,
        t0: float | jax.Array | None = None,
        dt: float | jax.Array | None = None,
        max_steps: int,
        cond_fn=None,
        implementation: str = "while_loop",
        physics: FullMHD | ReducedMHD | None = None,
        adaptive: AdaptiveTime | None = None,
        restart_history: bool = False,
        return_stats: bool = False,
    ):
        """Advance to t_end or an earlier stopping condition with bounded AD.

        The requested dt is an upper bound. With an AdaptiveTime policy each
        accepted step can grow back toward that bound. A failed attempt never
        advances time or Gear history. On exhausted retries the last accepted
        state and time are returned. Set return_stats for the attempts, accepted
        lengths and success flags. Only the first count entries in the state
        history correspond to accepted steps.
        """
        if adaptive is not None and not isinstance(adaptive, AdaptiveTime):
            raise TypeError("Expected an AdaptiveTime policy")
        phys = self._resolve_physics(physics)
        ceiling = jnp.asarray(self.default_dt if dt is None else dt, dtype=jnp.float64)
        if ceiling.ndim:
            raise ValueError("rollout_until requires a scalar dt")
        if t0 is None:
            t0 = self.initial_time if self.boundary_load is not None else 0.0
        start = jnp.asarray(t0, dtype=jnp.float64)
        end = jnp.asarray(t_end, dtype=jnp.float64)
        has_prev_init = jnp.bool_(self.initial_index > (1 if restart_history else 0))
        prev_dt = self.default_prev_dt if restart_history else self.default_dt
        init_w = jnp.asarray(self.initial_flux_width, dtype=jnp.float64)

        def cond(carry):
            vals, dlts, t, _, _, _, _, success, _ = carry
            active = (t < end) & success
            if cond_fn is not None:
                active = active & cond_fn(vals, dlts, t)
            return active

        def body(carry):
            vals, dlts, t, previous, has_prev, width, proposal, _, _ = carry
            remaining = end - t
            is_last = remaining <= proposal * (1.0 + 1e-12)
            length = jnp.where(is_last, remaining, proposal)
            if adaptive is None:
                use_prev = jnp.where(has_prev, previous, length) if self._uses_gear(phys) else None
                v, d, w = self._step_with_width(vals, dlts, length, use_prev, width, phys, t)
                used, attempts = length, jnp.int32(1)
                ok = jnp.all(jnp.isfinite(v)) & jnp.all(jnp.isfinite(d))
                next_length = ceiling
            else:
                v, d, w, used, ok, attempts = self._retry(
                    vals, dlts, length, previous, has_prev, width, phys, adaptive, t
                )
                next_length = jnp.minimum(ceiling, adaptive.growth * used)
            ok = ok & (t + used > t)
            # A failed final proposal can back off to a non-final step.
            t_next = jnp.where(is_last & (used == length), end, t + used)
            return (
                jnp.where(ok, v, vals),
                jnp.where(ok, d, dlts),
                jnp.where(ok, t_next, t),
                jnp.where(ok, used, previous),
                has_prev | ok,
                jnp.where(ok, w, width),
                next_length,
                ok,
                attempts,
            )

        initial = (
            values,
            deltas,
            start,
            jnp.float64(prev_dt),
            has_prev_init,
            init_w,
            ceiling,
            jnp.bool_(True),
            jnp.int32(0),
        )
        final, count, history = while_loop_bounded(
            cond, body, initial, max_steps=max_steps, implementation=implementation
        )
        v, d, t, _, _, _, _, success, _ = final
        accepted = count - (~success).astype(count.dtype)
        result = (v, d, t, accepted, history[0])
        if return_stats:
            stats = {
                "attempts": history[8],
                "accepted": history[7],
                "tsteps": jnp.where(history[7], history[3], 0.0),
                "converged": success,
                "reached_end": t == end,
            }
            return (*result, stats)
        return result


def _mesh_structure(state):
    """Keep the cheap radial ordering only when every element respects it."""
    edges = limiter_edges(state)
    if not edges.any():
        raise ValueError("A circular or shaped mesh needs marked exterior boundary edges")
    wall = int(np.count_nonzero(state.boundary == 2))
    n = int(state.index.max()) + 1
    width = 4 * wall
    if (
        0 < width <= n
        and len(state.x) % wall == 0
        and len(state.vertex) == len(state.x) - wall
        and np.isin(state.boundary, (0, 2)).all()
    ):
        rings = (state.index[state.vertex] + (-n) % width) // width
        if np.all(np.ptp(rings, axis=(1, 2)) <= 1):
            return edges, width
    return edges, None


def prepare_stepper(
    state: Restart,
    *,
    physics: FullMHD | ReducedMHD | None = None,
    mode_families: ModeFamilies | None = None,
    batch_size: int = 32,
    gmres_restart: int = 20,
    max_iter: int = 200,
    gmres_rtol: float = 1e-8,
    krylov: str = "gmres",
    transpose_rtol: float | None = None,
    newton: NewtonOptions | None = None,
    rmp: RMP | None = None,
    rank_one_flux_width: float | None = None,
    iter_precon: int | None = None,
    max_steps_no_update: int = 10_000_000,
) -> DeviceStepper:
    """Prepare a differentiable device stepper for a fixed-boundary restart."""
    validate_krylov(krylov, mode_families)
    if batch_size < 1 or gmres_restart < 1 or max_iter < 1 or not (0 < gmres_rtol < 1):
        raise ValueError("Invalid stepper batch size or GMRES limits")
    if iter_precon is not None and iter_precon < 0:
        raise ValueError("iter_precon must be nonnegative")
    if max_steps_no_update < 0:
        raise ValueError("max_steps_no_update must be nonnegative")
    validate_spectrum(state.n_tor, state.n_plane, state.n_period)
    if state.values.shape[1] != state.n_tor or state.deltas.shape != state.values.shape:
        raise ValueError("Restart fields do not match n_tor")
    # A block width can admit several field layouts. The restart knows
    # which real Fourier slots are present, including for default families.
    mode_families = mode_families or ModeFamilies.default(state.n_tor)
    mode_families.validate(state.n_tor)
    if state.model in (600, 750) and physics is None:
        raise ValueError(f"Model {state.model} requires modular transport parameters or a namelist")
    if state.model == 401 and physics is None:
        raise ValueError("Model 401 requires two-temperature parameters or a namelist")
    if state.model == 303 and physics is None:
        physics = ReducedMHD(parallel=ParallelFlow())
    if isinstance(physics, (ReducedMHD, FullMHD)) and (
        physics.model != state.model
        or physics.n_fields != len(state.fields)
        or (state.model == 750 and (physics.neutrals is not None) != state.neutrals)
    ):
        raise ValueError(f"Incompatible physics for model {state.model}")
    if (
        state.model == 199
        and physics is None
        and (state.n_tor, state.n_plane, state.n_period) != (3, 4, 1)
    ):
        physics = ReducedMHD()
    edges, ring_blocks = _mesh_structure(state)

    if newton is not None:
        if not isinstance(newton, NewtonOptions):
            raise ValueError("Expected NewtonOptions")
        if physics is None:
            physics = ReducedMHD.tearing()
    linear_run = isinstance(physics, (FullMHD, ReducedMHD)) and physics.linear_run
    fix_axis = isinstance(physics, (FullMHD, ReducedMHD)) and physics.fix_axis_nodes
    if state.full_mhd:
        if not isinstance(physics, FullMHD):
            raise ValueError("Model 710 requires explicit FullMHD parameters")
        if state.fprof_eq is None:
            raise ValueError("Model 710 requires Fprof_eq")
        if state.initial_flux_width is None and state.index_now != 0:
            raise ValueError("Missing initial flux width")
        archive = archived_drive(state, physics.two_rank, rank_one_flux_width)
        grid, y, dy = _table(physics.profile, physics.ff_coef6)
        grid_dev, y_dev, dy_dev = jax.device_put((grid, y, dy))
        fprof_dev = jax.device_put(state.fprof_eq)
        second = bool(_is_active(physics.eta_ohmic) or physics.hyperdiffusion)
        history = bool(_is_active(physics.zeta))
        linear_stride = state.n_tor if linear_run else 0
        init_width = 0.0 if state.initial_flux_width is None else float(state.initial_flux_width)
    elif state.model in (199, 303, 401, 600) and (
        physics is None or isinstance(physics, ReducedMHD)
    ):
        if rank_one_flux_width is not None:
            raise ValueError("Restart flux normalization requires Model 710")
        grid_dev = y_dev = dy_dev = fprof_dev = None
        second = False
        history = bool(isinstance(physics, ReducedMHD) and _is_active(physics.zeta))
        linear_stride = state.n_tor if linear_run else 0
        init_width = 0.0
        archive = None
    else:
        raise ValueError(f"Incompatible physics for model {state.model}")

    driven_slots = _driven_slots(state, rmp)
    plan = _get_plan(
        state, linear_run=linear_run, fix_axis_nodes=fix_axis, driven_slots=driven_slots
    )
    block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
    n_blocks = len(plan.layout.cols)
    n_rows = len(plan.layout.indptr) - 1
    block_width = len(state.fields) * state.n_tor
    counts = np.diff(plan.layout.indptr)
    slot_idx = np.arange(counts.max(), dtype=np.int32)
    gather = np.where(
        slot_idx < counts[:, None],
        plan.layout.indptr[:-1, None] + slot_idx,
        n_blocks,
    )
    cols_dev = jax.device_put(plan.layout.cols.astype(np.int32))
    gather_dev = jax.device_put(gather.astype(np.int32))

    dummy_bsr = DeviceBSR(
        jnp.empty((0, block_width, block_width), dtype=jnp.float64),
        plan.layout.cols,
        plan.layout.indptr,
    )
    rings, pad, slots = partition(dummy_bsr, ring_blocks, mode_families=mode_families)
    slots_dev = jax.device_put(slots)

    default_prev_dt = (
        state.tstep if state.index_now <= 1 or state.restart_tstep is None else state.restart_tstep
    )
    return DeviceStepper(
        model=state.model,
        n_fields=len(state.fields),
        n_tor=state.n_tor,
        n_blocks=n_blocks,
        n_rows=n_rows,
        batch_size=int(batch_size),
        x=jax.device_put(state.x),
        vertex=jax.device_put(state.vertex),
        size=jax.device_put(state.size),
        boundary=jax.device_put(edges),
        index=jax.device_put(state.index),
        block_sched=block_sched,
        row_sched=row_sched,
        penalties=plan.penalties,
        cols=cols_dev,
        gather=gather_dev,
        rings=rings,
        pad=pad,
        ring_blocks=ring_blocks,
        block_width=block_width,
        slots=slots_dev,
        default_dt=float(state.tstep),
        default_prev_dt=float(default_prev_dt),
        gmres_restart=int(gmres_restart),
        max_iter=int(max_iter),
        gmres_rtol=float(gmres_rtol),
        krylov=krylov,
        transpose_rtol=None if transpose_rtol is None else float(transpose_rtol),
        physics=physics,
        fprof_eq=fprof_dev,
        grid=grid_dev,
        y=y_dev,
        dy=dy_dev,
        second=second,
        history=history,
        linear_stride=linear_stride,
        linear_run=linear_run,
        initial_flux_width=init_width,
        archive=archive,
        initial_index=int(state.index_now),
        n_plane=int(state.n_plane),
        n_period=int(state.n_period),
        iter_precon=iter_precon,
        max_steps_no_update=int(max_steps_no_update),
        newton=newton,
        boundary_load=None if rmp is None else rmp.prepare(state),
        initial_time=float(state.t_now),
        mode_families=mode_families,
    )


def _driven_slots(state, rmp):
    if rmp is None:
        return ()
    if not isinstance(rmp, RMP):
        raise TypeError("Expected RMP boundary profiles")
    return tuple(rmp._slots(state.n_tor)) if state.full_mhd else ()


def _step_system(
    state,
    physics,
    edges,
    previous_dt,
    batch_size,
    device_assembly,
    rank_one_flux_width,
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
        second = bool(physics.eta_ohmic or physics.hyperdiffusion)
        history = bool(physics.zeta)
        if device_assembly:
            if state.fprof_eq is None:
                raise ValueError("Model 710 requires Fprof_eq")
            initial = state.initial_flux_width
            if initial is None and state.index_now != 0:
                raise ValueError("Missing initial flux width")
            archive = archived_drive(state, physics.two_rank, rank_one_flux_width)
            plan = _get_plan(
                state, linear_run=linear_run, fix_axis_nodes=fix_axis, driven_slots=driven_slots
            )
            block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
            grid, y, dy = _table(physics.profile, physics.ff_coef6)
            blocks, rhs, valid_elem, has_outer, valid_flux, valid_geom, init_out = (
                _jit_assemble_710(
                    state.values,
                    state.deltas,
                    state.x,
                    state.fprof_eq,
                    state.vertex,
                    state.size,
                    edges,
                    jnp.float64(0.0 if initial is None else initial),
                    archive,
                    grid,
                    y,
                    dy,
                    jnp.float64(state.tstep),
                    gear,
                    block_sched,
                    row_sched,
                    plan.penalties,
                    physics=physics,
                    second=second,
                    history=history,
                    n_blocks=len(plan.layout.cols),
                    n_rows=len(plan.layout.indptr) - 1,
                    batch_size=int(batch_size),
                    linear_stride=state.n_tor if linear_run else 0,
                    n_plane=state.n_plane,
                    n_period=state.n_period,
                )
            )
            if not bool(has_outer):
                raise ValueError("Expected at least one marked exterior boundary edge")
            if not bool(valid_flux):
                raise ValueError("Expected the magnetic axis below the boundary flux")
            if not bool(valid_geom):
                raise ValueError("Model 710 requires positive R and element Jacobians")
            if not bool(valid_elem):
                raise ValueError("Non-finite element contribution")
            state = replace(state, initial_flux_width=float(init_out))
            matrix = DeviceBSR(blocks, plan.layout.cols, plan.layout.indptr)
        else:
            data, width = kink_inputs(
                state,
                profile=physics.profile,
                ff_coef6=physics.ff_coef6,
                bootstrap=physics.bootstrap,
                keep_current=physics.keep_current,
                two_rank=physics.two_rank,
                second=second,
                history=history,
                rank_one_flux_width=rank_one_flux_width,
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
            plan = _get_plan(state, linear_run=linear_run, fix_axis_nodes=fix_axis)
            block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
            blocks, rhs, valid_elem, has_outer, valid_flux = _jit_assemble_199_general(
                state.values,
                state.deltas,
                state.x,
                state.vertex,
                state.size,
                edges,
                jnp.float64(state.tstep),
                jnp.float64(dt_prev),
                physics,
                block_sched,
                row_sched,
                plan.penalties,
                n_blocks=len(plan.layout.cols),
                n_rows=len(plan.layout.indptr) - 1,
                n_tor=state.n_tor,
                n_plane=state.n_plane,
                n_period=state.n_period,
                batch_size=int(batch_size),
            )
            if not bool(has_outer):
                raise ValueError("Expected at least one marked exterior boundary edge")
            if not bool(valid_flux):
                raise ValueError("Expected the magnetic axis below the boundary flux")
            if not bool(valid_elem):
                raise ValueError("Non-finite element contribution")
            matrix = DeviceBSR(blocks, plan.layout.cols, plan.layout.indptr)
        else:
            local = _reduced_batches(state, physics, dt_prev, batch_size)
            matrix, rhs = assemble(state, local, linear_run=linear_run, fix_axis_nodes=fix_axis)
    elif state.model == 199 and physics is None:
        if batch_size < 1 or not np.isfinite(state.tstep) or state.tstep <= 0:
            raise ValueError("Expected a positive timestep and batch size")
        if device_assembly:
            plan = _get_plan(state, linear_run=linear_run, fix_axis_nodes=fix_axis)
            block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
            blocks, rhs, valid_elem, has_outer, valid_flux = _jit_assemble_199(
                state.values,
                state.x,
                state.vertex,
                state.size,
                edges,
                jnp.float64(state.tstep),
                block_sched,
                row_sched,
                plan.penalties,
                n_blocks=len(plan.layout.cols),
                n_rows=len(plan.layout.indptr) - 1,
                batch_size=int(batch_size),
            )
            if not bool(has_outer):
                raise ValueError("Expected at least one marked exterior boundary edge")
            if not bool(valid_flux):
                raise ValueError("Expected the magnetic axis below the boundary flux")
            if not bool(valid_elem):
                raise ValueError("Non-finite element contribution")
            matrix = DeviceBSR(blocks, plan.layout.cols, plan.layout.indptr)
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
    rank_one_flux_width: float | None = None,
    gmres_restart: int = 20,
    max_iter: int = 200,
    gmres_rtol: float = 1e-8,
    krylov: str = "gmres",
    newton: NewtonOptions | None = None,
    rmp: RMP | None = None,
    refinement_steps: int = 0,
    correction_restart: int | None = None,
    correction_max_iter: int | None = None,
    check_linear_residual: bool = False,
    require_positive: bool = False,
    device_assembly: bool = True,
) -> tuple[Restart, Solve]:
    """Advance a fixed-boundary MHD state by one implicit timestep.

    Model 199 uses the fixed circular tearing parameters when ``physics=None``,
    or configurable :class:`jorex.model199.ReducedMHD` parameters via the
    general Model 199 weak form. Model 710 requires an explicit FullMHD
    instance (for example FullMHD() or FullMHD.tearing()). Set tstep to change
    the timestep length (rebuilds factors and rescales Gear history). Pass a
    SolverSession across calls to reuse the radial block-tridiagonal
    preconditioner using JOREK's iteration-count policy. Pass NewtonOptions
    to control nonlinear corrections and residual-based step rejection.
    """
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
    if rank_one_flux_width is not None and state.model != 710:
        raise ValueError("Restart flux normalization requires Model 710")

    validate_spectrum(state.n_tor, state.n_plane, state.n_period)
    if state.values.shape[1] != state.n_tor or state.deltas.shape != state.values.shape:
        raise ValueError("Restart fields do not match n_tor")
    # A block width can admit several field layouts. The restart knows
    # which real Fourier slots are present, including for default families.
    mode_families = mode_families or ModeFamilies.default(state.n_tor)
    mode_families.validate(state.n_tor)
    if state.model in (600, 750) and physics is None:
        raise ValueError(f"Model {state.model} requires modular transport parameters or a namelist")
    if state.model == 401 and physics is None:
        raise ValueError("Model 401 requires two-temperature parameters or a namelist")
    if state.model == 303 and physics is None:
        physics = ReducedMHD(parallel=ParallelFlow())
    if isinstance(physics, (ReducedMHD, FullMHD)) and (
        physics.model != state.model
        or physics.n_fields != len(state.fields)
        or (state.model == 750 and (physics.neutrals is not None) != state.neutrals)
    ):
        raise ValueError(f"Incompatible physics for model {state.model}")
    if (
        state.model == 199
        and physics is None
        and (state.n_tor, state.n_plane, state.n_period) != (3, 4, 1)
    ):
        physics = ReducedMHD()
    edges, ring_blocks = _mesh_structure(state)

    if newton is not None:
        if not isinstance(newton, NewtonOptions):
            raise ValueError("Expected NewtonOptions")
        if physics is None:
            physics = ReducedMHD.tearing()
    linear_run = bool(physics and physics.linear_run)

    driven_slots = _driven_slots(state, rmp)

    def system(candidate, parameters):
        return _step_system(
            candidate,
            parameters,
            edges,
            previous_dt,
            batch_size,
            device_assembly,
            rank_one_flux_width,
            driven_slots,
        )

    state, matrix, rhs = system(state, physics)
    if rmp is not None:
        rhs = rmp.prepare(state).apply(rhs, state.values, state.t_now, state.tstep)
    extra = {}
    extra["mode_families"] = mode_families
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
                state, physics, matrix, rhs, newton, system, solve_correction, require_positive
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


def advance_adaptive(
    state: Restart, *, tstep: float | None = None, control: AdaptiveTime = AdaptiveTime(), **options
) -> tuple[Restart, Solve, int]:
    """Try one host step, returning the accepted state, solve and attempt count.

    Only recoverable numerical failures are retried. The accepted state's
    tstep holds the actual length. Reuse the same SolverSession across calls.
    """
    length = state.tstep if tstep is None else tstep
    if not isinstance(control, AdaptiveTime):
        raise TypeError("Expected an AdaptiveTime policy")
    options.setdefault("require_positive", control.require_positive)
    if options["require_positive"]:
        positivity.positive_bounds(state)
    for attempt in range(control.max_retries + 1):
        try:
            updated, result = advance(state, tstep=length, **options)
            return updated, result, attempt + 1
        except (LinearSolveError, PositivityError) as exc:
            if (
                attempt == control.max_retries
                or state.t_now + length * control.backoff <= state.t_now
            ):
                raise StepRejected(
                    f"Step {state.index_now + 1} rejected after {attempt + 1} attempts, last dt={length:g}"
                ) from exc
            length *= control.backoff
    raise AssertionError("unreachable")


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
    if "two_rank" in parameters or "profile" in parameters:
        raise ValueError("Choose the current profile with --case instead of two_rank or profile")
    factory = FullMHD.tearing if case in ("tear_circ_710", "tear_circ_710_mpi2") else FullMHD
    return factory(two_rank=case.endswith("_mpi2"), **parameters)


def _seed_argument(value):
    field, sep, text = value.partition("=")
    if not field or not sep:
        raise argparse.ArgumentTypeError("Expected FIELD=AMPLITUDE[,AMPLITUDE,...]")
    try:
        return field, tuple(float(a) for a in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected numeric Fourier amplitudes") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Select Model 750 with a fluid neutral density, including raw T+rhon restarts",
    )
    startup.add_argument("--n-tor", type=int)
    startup.add_argument("--n-plane", type=int)
    startup.add_argument("--n-period", type=int)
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
            "kink_circ_710_mpi2",
            "tear_circ_710_mpi2",
        ),
        help="Select profiles. The mpi2 variants are only for replay of archived references.",
    )
    parser.add_argument(
        "--physics", type=Path, help="TOML file of FullMHD or ReducedMHD coefficients"
    )
    parser.add_argument(
        "--jorek-restart",
        action="store_true",
        help="Match a fresh two-rank Model 710 restart (flux normalization and Gear history)",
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
        "--reference", type=Path, nargs="+", help="One Fortran checkpoint per step, in order"
    )
    parser.add_argument(
        "--atol", type=float, help="Additionally check absolute errors in values and deltas"
    )
    parser.add_argument(
        "--b1-rtol",
        type=float,
        help="Also require this relative error bound on the unaligned n=1 magnetic field",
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
    args = parser.parse_args()

    if args.namelist and (args.case or args.physics or args.jorek_restart):
        parser.error("Use --namelist separately from --case, --physics and --jorek-restart")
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
                n_tor=args.n_tor,
                n_plane=args.n_plane,
                n_period=args.n_period,
                amplitudes=args.amplitudes,
                seeds=dict(args.seed) if args.seed else None,
                random_seed=args.random_seed,
                equilibrium_backend=args.equilibrium_backend or "scipy",
                **imported,
            )
        else:
            state = load_restart(args.restart, neutrals=args.neutrals)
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
    if args.adaptive is None:
        args.adaptive = bool(config and config.adaptive_time)
    try:
        control = (
            AdaptiveTime(args.max_retries, args.backoff, args.growth) if args.adaptive else None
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
    if args.steps < 1 or (args.reference and len(args.reference) != args.steps):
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
    if args.output_format == "jorek" and not (args.output or args.save_steps):
        parser.error("--output-format jorek requires --output or --save-steps")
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
    try:
        families = config.mode_families if config else None
        if args.dissection_leaf_size is not None:
            families = (families or ModeFamilies.default(state.n_tor)).with_dissection(
                args.dissection_leaf_size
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
        if config is None or state.model not in (303, 401, 600, 710):
            parser.error("--bootstrap requires a Model 303, 401 or 710 namelist")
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

    device = jax.devices()[0]
    if args.require_gpu and device.platform != "gpu":
        parser.error(f"Expected a GPU, got {device.device_kind}")
    print(f"JAX {jax.__version__} on {device.device_kind}", flush=True)

    if config and config.ignored_keys:
        print("Unused input keys " + ", ".join(config.ignored_keys), flush=True)
    expected_model = physics.model if physics else 199
    if state.model != expected_model:
        parser.error("Restart model does not match --case")
    if args.jorek_restart and (not isinstance(physics, FullMHD) or not physics.two_rank):
        parser.error("--jorek-restart requires a two-rank Model 710 case")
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
        positivity.positive_bounds(state)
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
    rank_width = restart_flux_width(state) if args.jorek_restart else None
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
        fresh = (args.jorek_restart or bool(config and config.restart)) and i == 0
        options = {
            "tstep": dt,
            "restart_history": fresh,
            "batch_size": args.batch_size,
            "solver_session": session,
            "physics": physics,
            "mode_families": families,
            "rank_one_flux_width": rank_width,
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
        details = f" dt={state.tstep:.12g} attempts={attempts}" if control else ""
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
        if args.save_steps:
            save(args.save_steps / f"{state.index_now}.h5", state)
        if args.reference:
            ref = load_restart(args.reference[i], neutrals=state.neutrals)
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


if __name__ == "__main__":
    main()
