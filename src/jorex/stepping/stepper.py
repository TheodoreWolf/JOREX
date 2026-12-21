"""Pure-JAX differentiable single-step and multi-step simulator for JOREX."""

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..core.flux import _circular_fluxes_device, flux_search
from ..core.fourier import synthesize, validate_spectrum
from ..core.layout import FieldLayout
from ..core.ordered_inputs import _quadrature, ordered_inputs_device
from ..core.restart import Restart
from ..models.model199 import ParallelFlow, ReducedMHD, reduced_element_system
from ..models.model710 import FullMHD, GearStep, _element_system, _is_active
from ..models.reference.kink import _table_device, kink_inputs_device
from ..models.reference.planes import _ORDERED_KEYS, ordered_element
from ..physics.bootstrap import _bootstrap_surfaces
from ..physics.profiles import EquilibriumProfiles
from ..physics.rmp import RMP, _BoundaryLoad
from ..physics.sheath import _target_system, _Targets
from ..solvers.assembly import _target_options
from ..solvers.device_assembly import (
    DeviceBSR,
    _get_chunk_schedules,
    _get_device_mesh,
    _get_plan,
    _impose_nodal,
    _scatter_targets,
    assemble_chunked,
)
from ..solvers.krylov import _work_predicates, validate_krylov
from ..solvers.linear import (
    should_reuse_factors,
    solve_linear_device,
    solve_linear_device_with_info,
)
from ..solvers.newton import NewtonOptions, solve_newton_device
from ..solvers.radial import ModeFamilies, _build_families, partition
from .loops import while_loop_bounded, whilei_loop


def _is_positive_device(
    values, vertex, size, n_plane, layout: FieldLayout | int, n_period=1, modes=None
):
    """Check positive density and temperature at all Gauss points across all planes."""
    if not isinstance(layout, FieldLayout):
        layout = FieldLayout.for_model(layout)
    n = vertex.shape[0]
    size_flat = size.reshape(n, 16)
    _, basis_np = _quadrature()
    h = jnp.asarray(basis_np[0])
    cols = layout.thermal_indices
    selected = values[..., cols]
    rt = selected[vertex].transpose(0, 1, 3, 2, 4).reshape(n, 16, values.shape[1], len(cols))
    coeff = rt * size_flat[:, :, None, None]
    samples = synthesize(jnp.einsum("eihf,qi->eqfh", coeff, h), n_plane, n_period, modes=modes)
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
    targets=None,
    n_blocks,
    n_rows,
    n_tor,
    n_plane,
    n_period,
    modes=None,
    batch_size,
):
    axis, bound, has_outer, saddles = _circular_fluxes_device(values, x, vertex, size, boundary)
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
        "vertex": vertex if physics.has_projected_fields else None,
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
            saddles=saddles,
            vertex=elem["vertex"],
            n_plane=n_plane,
            n_period=n_period,
            modes=modes,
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
    if targets is not None:
        edge, load, nodal = _target_system(
            targets, values, x, vertex, size, dt, physics, n_plane, n_period, modes
        )
        blocks, rhs = _scatter_targets(blocks, rhs.reshape(n_rows, -1), targets, edge, load)
        # Complete edge integrals may touch fixed corners. The scalar
        # Dirichlet overwrite precedes the special nodal Mach entries.
        diag, field, penalty = penalties
        blocks = blocks.at[diag, field, field].set(penalty, unique_indices=True)
        blocks, rhs = _impose_nodal(blocks, rhs, nodal, targets.row_slots)
        rhs = rhs.ravel()
        valid_elem = valid_elem & jnp.isfinite(blocks).all() & jnp.isfinite(rhs).all()
    return blocks, rhs, valid_elem, has_outer, valid_flux


_jit_assemble_199_general = partial(
    jax.jit,
    static_argnames=("n_blocks", "n_rows", "n_tor", "n_plane", "n_period", "modes", "batch_size"),
)(_assemble_199_general_device)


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
    n_blocks,
    n_rows,
    batch_size,
    linear_stride,
    n_plane,
    n_period,
    modes=None,
):
    second = bool(_is_active(physics.eta_ohmic) or physics.hyperdiffusion)
    history = bool(_is_active(physics.zeta))
    data, init_out, has_outer, valid_flux, valid_geom = kink_inputs_device(
        values,
        deltas,
        x,
        fprof_eq,
        vertex,
        size,
        boundary,
        initial_flux_width,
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
        modes=modes,
    )
    if physics.modular is not None:
        # Model 750 has one current drive per point. Remove the broadcast
        # test axis here so the element kernel can use a shared Jacobian.
        data["source"] = data["source"][:, :, 0]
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
        "n_blocks",
        "n_rows",
        "batch_size",
        "linear_stride",
        "n_plane",
        "n_period",
        "modes",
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


def _mesh_structure(state: Restart):
    """Keep the cheap radial ordering only when every element respects it."""
    edges = flux_search(state)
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


def _driven_slots(state: Restart, rmp: RMP | None) -> tuple[int, ...]:
    if rmp is None:
        return ()
    if not isinstance(rmp, RMP):
        raise TypeError("Expected RMP boundary profiles")
    return tuple(rmp._slots(state.n_tor)) if state.full_mhd else ()


def _resolve_step_setup(
    state: Restart,
    physics: FullMHD | ReducedMHD | None,
    mode_families: ModeFamilies | None,
    newton: NewtonOptions | None,
    rmp: RMP | None,
):
    """Validate restart, spectrum, physics, mesh structure, and boundary drive once."""
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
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
    if isinstance(physics, (ReducedMHD, FullMHD)) and physics.layout != state.layout:
        raise ValueError(f"Incompatible physics for model {state.model}")
    if isinstance(physics, ReducedMHD) and physics.has_projected_fields:
        physics.check_projected_fields(len(state.values), state.n_tor)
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
    if state.full_mhd:
        if not isinstance(physics, FullMHD):
            raise ValueError("Model 710 requires explicit FullMHD parameters")
    elif physics is not None and not isinstance(physics, ReducedMHD):
        raise ValueError(f"Incompatible physics for model {state.model}")
    if isinstance(physics, ReducedMHD) and physics.sheath is not None:
        if newton is not None:
            raise ValueError("Sheath constraints do not support Newton corrections")
        if rmp is not None:
            raise ValueError("Sheath constraints require fixed target flux without RMP drive")
    driven_slots = _driven_slots(state, rmp)
    return physics, mode_families, edges, ring_blocks, driven_slots


@dataclass(frozen=True)
class DeviceStepper:
    """Pure-JAX differentiable single-step and multi-step simulator for all supported models.

    Construct once with :func:`prepare_stepper` to precompute the static mesh,
    BSR assembly schedules, and radial ring partition on device. Every method
    below stays entirely in JAX arrays and supports ``jax.jit``, ``jax.grad``,
    ``jax.jvp``, and ``jax.vmap`` (using ``custom_linear_solve`` for the implicit
    Krylov step, :func:`jorex.stepping.loops.while_loop_bounded` for variable-length
    rollouts, and :func:`jorex.stepping.loops.whilei_loop` for adaptive dt backoff).
    """

    layout: FieldLayout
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
    initial_index: int = 0
    n_plane: int = 4
    n_period: int = 1
    modes: tuple[int, ...] | None = None
    iter_precon: int | None = None
    max_steps_no_update: int = 10_000_000
    mode_families: ModeFamilies | None = None
    newton: NewtonOptions | None = None
    boundary_load: _BoundaryLoad | None = None
    targets: _Targets | None = None
    initial_time: float = 0.0

    @property
    def model(self) -> int:
        return self.layout.model

    @property
    def n_fields(self) -> int:
        return self.layout.n_fields

    def _unpack_increment(self, increment: jax.Array) -> jax.Array:
        shape = (self.n_rows, self.n_fields, self.n_tor)
        return increment.reshape(shape)[self.index].transpose(0, 3, 1, 2)

    def _resolve_physics(self, physics):
        if physics is None:
            return self.physics
        if self.layout.full_mhd:
            if not isinstance(physics, FullMHD) or physics.layout != self.layout:
                raise TypeError(f"Model {self.model} requires matching FullMHD parameters")
            if (
                physics.profile != self.physics.profile
                or physics.ff_coef6 != self.physics.ff_coef6
                or physics.linear_run != self.linear_run
                or physics.fix_axis_nodes != self.physics.fix_axis_nodes
            ):
                raise ValueError(
                    "Dynamic physics overrides must match the prepared profile, ff_coef6, "
                    "linear_run, and fix_axis_nodes"
                )
            return physics
        if not isinstance(physics, ReducedMHD) or physics.layout != self.layout:
            raise TypeError(
                f"Model {self.model} dynamic physics requires matching ReducedMHD parameters"
            )
        if (physics.sheath is not None) != (self.targets is not None) or (
            self.targets is not None
            and (
                physics.sheath.open_neutrals != self.physics.sheath.open_neutrals
                or physics.sheath.mach_one_bnd_integral != self.physics.sheath.mach_one_bnd_integral
            )
        ):
            raise ValueError("Dynamic physics must match the prepared sheath boundary setting")
        if physics.has_projected_fields:
            physics.check_projected_fields(len(self.x), self.n_tor)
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
        if self.layout.full_mhd:
            has_zeta = _is_active(phys.zeta)
            gear = None
            if has_zeta and previous_dt is not None:
                prev_dt = jnp.asarray(previous_dt, dtype=jnp.float64)
                zeta_eff = phys.zeta * 2.0 * dt / (dt + prev_dt)
                gear = GearStep(zeta_eff, prev_dt)
            blocks, rhs, _ve, _ho, _vf, _vg, init_out = _assemble_710_device(
                values,
                deltas,
                self.x,
                self.fprof_eq,
                self.vertex,
                self.size,
                self.boundary,
                init_width,
                self.grid,
                self.y,
                self.dy,
                dt,
                gear,
                self.block_sched,
                self.row_sched,
                self.penalties,
                physics=phys,
                n_blocks=self.n_blocks,
                n_rows=self.n_rows,
                batch_size=self.batch_size,
                linear_stride=self.linear_stride,
                n_plane=self.n_plane,
                n_period=self.n_period,
                modes=self.modes,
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
                targets=self.targets,
                n_blocks=self.n_blocks,
                n_rows=self.n_rows,
                n_tor=self.n_tor,
                n_plane=self.n_plane,
                n_period=self.n_period,
                modes=self.modes,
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
                    v, self.vertex, self.size, self.n_plane, self.layout, self.n_period, self.modes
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
                can_reuse = (dt_val == last_dt) & should_reuse_factors(
                    has_factors,
                    last_iters,
                    prev_iters,
                    reuse_limit,
                    steps_since,
                    self.max_steps_no_update,
                )
            blocks_c = jax.lax.stop_gradient(blocks)
            # Skip the refresh unless some trajectory needs one. It then
            # overwrites the stored factors ring by ring, and members of a
            # vmapped batch that can reuse theirs keep them.
            any_refresh, refresh = _work_predicates(~can_reuse)
            cur_factors = jax.lax.cond(
                any_refresh,
                lambda: _build_families(
                    blocks_c,
                    self.slots,
                    rings=self.rings,
                    pad=self.pad,
                    ring_blocks=self.ring_blocks,
                    block_width=self.block_width,
                    mode_families=self.mode_families,
                    previous=factors,
                    refresh=refresh,
                ),
                lambda: factors,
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
    iter_precon: int | None = None,
    max_steps_no_update: int = 10_000_000,
) -> DeviceStepper:
    """Prepare a differentiable device stepper for a fixed-boundary restart."""
    if state.refinement is not None:
        raise ValueError("Cubic refinement requires host advance")
    validate_krylov(krylov, mode_families)
    if batch_size < 1 or gmres_restart < 1 or max_iter < 1 or not (0 < gmres_rtol < 1):
        raise ValueError("Invalid stepper batch size or GMRES limits")
    if iter_precon is not None and iter_precon < 0:
        raise ValueError("iter_precon must be nonnegative")
    if max_steps_no_update < 0:
        raise ValueError("max_steps_no_update must be nonnegative")
    physics, mode_families, edges, ring_blocks, driven_slots = _resolve_step_setup(
        state, physics, mode_families, newton, rmp
    )
    linear_run = isinstance(physics, (FullMHD, ReducedMHD)) and physics.linear_run
    fix_axis = isinstance(physics, (FullMHD, ReducedMHD)) and physics.fix_axis_nodes
    x_dev, vertex_dev, size_dev, edges_dev, fprof_dev = _get_device_mesh(state, edges)
    if state.full_mhd:
        if state.fprof_eq is None:
            raise ValueError("Model 710 requires Fprof_eq")
        if state.initial_flux_width is None and state.index_now != 0:
            raise ValueError("Missing initial flux width")
        grid_dev, y_dev, dy_dev = _table_device(
            physics.profile, physics.ff_coef6, diverted=state.regions is not None
        )
        second = bool(_is_active(physics.eta_ohmic) or physics.hyperdiffusion)
        history = bool(_is_active(physics.zeta))
        linear_stride = state.n_tor if linear_run else 0
        init_width = 0.0 if state.initial_flux_width is None else float(state.initial_flux_width)
    else:
        grid_dev = y_dev = dy_dev = fprof_dev = None
        second = False
        history = bool(isinstance(physics, ReducedMHD) and _is_active(physics.zeta))
        linear_stride = state.n_tor if linear_run else 0
        init_width = 0.0

    sheath = physics.sheath if isinstance(physics, ReducedMHD) else None
    plan = _get_plan(
        state,
        linear_run=linear_run,
        fix_axis_nodes=fix_axis,
        driven_slots=driven_slots,
        **_target_options(state, physics if sheath is not None else None),
    )
    block_sched, row_sched = _get_chunk_schedules(plan, batch_size)
    n_blocks = len(plan.layout.cols)
    n_rows = len(plan.layout.indptr) - 1
    block_width = state.layout.n_fields * state.n_tor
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
        layout=state.layout,
        n_tor=state.n_tor,
        n_blocks=n_blocks,
        n_rows=n_rows,
        batch_size=int(batch_size),
        x=x_dev,
        vertex=vertex_dev,
        size=size_dev,
        boundary=edges_dev,
        index=jax.device_put(state.index),
        block_sched=block_sched,
        row_sched=row_sched,
        penalties=plan.penalties,
        targets=plan.targets,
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
        initial_index=int(state.index_now),
        n_plane=int(state.n_plane),
        n_period=int(state.n_period),
        modes=state.modes,
        iter_precon=iter_precon,
        max_steps_no_update=int(max_steps_no_update),
        newton=newton,
        boundary_load=None if rmp is None else rmp.prepare(state),
        initial_time=float(state.t_now),
        mode_families=mode_families,
    )
