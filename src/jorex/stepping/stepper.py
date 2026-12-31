"""Pure-JAX differentiable single-step and multi-step simulator for JOREX."""

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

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
from ..physics.rmp import RMP, RMPBasis, _BoundaryLoad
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
from ..solvers.linear import should_reuse_factors, solve_linear_device_with_info
from ..solvers.newton import NewtonOptions, solve_newton_device
from ..solvers.radial import ModeFamilies, _build_families, partition
from .loops import while_loop_bounded, whilei_loop


def _is_positive_device(
    values,
    vertex,
    size,
    n_plane,
    layout: FieldLayout | int,
    n_period=1,
    modes=None,
    *,
    control=None,
):
    """Test thermal floors at samples, or over all Bernstein controls and angles."""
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
    floors = 0.0
    if control is not None:
        floors = jnp.asarray(
            [control.density_floor] + [control.temperature_floor] * (len(cols) - 1)
        )
        if control.bernstein:
            # Every point is a convex combination of these sixteen controls.
            # For each control bound the sum of trigonometric pairs from below,
            # leaving a conservative FP64 rounding margin so roundoff cannot
            # accept a field below the requested floor.
            p, u, v, w = jnp.moveaxis(coeff.reshape(n, 4, 4, *coeff.shape[2:]), 2, 0)
            net = jnp.stack((p, p + u, p + v, p + u + v + w), axis=2)
            radius = jnp.hypot(net[..., 1::2, :], net[..., 2::2, :]).sum(axis=-2)
            eps = jnp.finfo(coeff.dtype).eps
            n_harm = net.shape[-2] // 2
            abs_sum = jnp.abs(p) + jnp.abs(u) + jnp.abs(v) + jnp.abs(w)
            magnitude = abs_sum[..., 0, :] + abs_sum[..., 1:, :].sum(axis=-2)
            scale = magnitude[..., None, :] + radius + jnp.abs(floors)
            margin = (6.0 + 2.0 * n_harm) * eps * scale
            return jnp.all(net[..., 0, :] - radius - margin > floors)
    samples = synthesize(jnp.einsum("eihf,qi->eqfh", coeff, h), n_plane, n_period, modes=modes)
    return jnp.all(samples > jnp.asarray(floors)[..., None])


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
    element_ids=None,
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
    if element_ids is not None:
        vertex, size = vertex[element_ids], size[element_ids]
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
    element_ids=None,
):
    data, has_outer, valid_flux = ordered_inputs_device(
        values, x, vertex, size, boundary, element_ids=element_ids
    )
    constants = {"H": data["H"], "H_s": data["H_s"], "H_t": data["H_t"], "tstep": tstep}
    per_element = {key: data[key] for key in _ORDERED_KEYS}
    blocks, rhs, valid_elem, _ = assemble_chunked(
        lambda elem: ordered_element({**constants, **elem}),
        per_element,
        block_schedule,
        row_schedule,
        penalties,
        ne=len(data["size"]),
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
    element_ids=None,
):
    second = bool(_is_active(physics.eta_ohmic) or physics.hyperdiffusion or physics.use_vms)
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
        element_ids=element_ids,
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
        ne=len(data["r"]),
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
    """Retry numerical failures and optionally estimate local error by step doubling.

    Set error_rtol or error_atol to enable a componentwise full-step versus
    two-half-step check. Omitted tolerances default to zero relative and
    1e-10 absolute once enabled. The accepted solution is
    the full step, preserving the normal increment and Gear history. Device
    positivity checks can use conservative Bernstein envelopes instead of
    Gauss samples. The host always uses continuous interval bounds.
    """

    max_retries: int = 4
    backoff: float = 0.5
    growth: float = 1.25
    require_positive: bool = True
    error_rtol: float | None = None
    error_atol: float | None = None
    density_floor: float = 0.0
    temperature_floor: float = 0.0
    bernstein: bool = False

    def __post_init__(self):
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not 0 < self.backoff < 1:
            raise ValueError("backoff must lie strictly in (0, 1)")
        if not math.isfinite(self.growth) or self.growth < 1:
            raise ValueError("growth must be finite and at least one")
        if not isinstance(self.require_positive, bool):
            raise TypeError("require_positive must be a boolean")
        if not isinstance(self.bernstein, bool):
            raise TypeError("bernstein must be a boolean")
        if self.error_atol is not None and self.error_rtol is None:
            object.__setattr__(self, "error_rtol", 0.0)
        if self.error_rtol is not None and self.error_atol is None:
            object.__setattr__(self, "error_atol", 1e-10)
        for name in ("density_floor", "temperature_floor", "error_atol", "error_rtol"):
            value = getattr(self, name)
            if name in ("error_rtol", "error_atol") and value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.error_atol == 0:
            raise ValueError("error_atol must be positive")
        if not self.require_positive and (
            self.bernstein or self.density_floor or self.temperature_floor
        ):
            raise ValueError("Thermal floors and Bernstein bounds require positivity checks")

    def error_ratio(self, initial, coarse, fine, *, xp=np):
        """Maximum normalized difference across fields, modes, and spatial coefficients."""
        if self.error_rtol is None:
            raise ValueError("Step doubling needs error_rtol or error_atol")
        scale = self.error_atol + self.error_rtol * xp.maximum(xp.abs(initial), xp.abs(fine))
        return xp.max(xp.abs(coarse - fine) / scale)


class StepRejected(RuntimeError):
    """All candidate lengths were rejected. No solution update was committed."""


class StepperHistory(NamedTuple):
    """Immutable pytree carry for chaining ``DeviceStepper`` calls.

    Preserves the last accepted timestep length and Gear history flag, the
    frozen full-MHD initial poloidal flux width, and the current simulation
    time across successive calls to :meth:`DeviceStepper.step`,
    :meth:`DeviceStepper.adaptive_step`, :meth:`DeviceStepper.rollout`, and
    :meth:`DeviceStepper.rollout_until`.
    """

    previous_dt: float | jax.Array
    has_previous: bool | jax.Array
    initial_flux_width: float | jax.Array
    time: float | jax.Array


class FactorCache(NamedTuple):
    """Detached preconditioner and refresh history for one DeviceStepper trajectory.

    Start with ``stepper.initial_factor_cache()`` and carry the returned cache
    alongside the fields and StepperHistory. The factors belong to the
    prepared mesh, mode families and solver settings.
    """

    has_factors: jax.Array
    factors: Any
    last_iters: jax.Array
    prev_iters: jax.Array
    steps_since: jax.Array
    last_dt: jax.Array


def _validate_iter_precon(limit):
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 0
    ):
        raise ValueError("iter_precon must be a nonnegative integer or None")


def _commit_cache(ok, candidate, previous):
    """Roll back the factors and counters together, including across a change of dt."""
    return jax.lax.stop_gradient(jax.lax.cond(ok, lambda: candidate, lambda: previous))


def _resolve_factor_cache(stepper, factor_cache, iter_precon, return_factor_cache):
    _validate_iter_precon(iter_precon)
    if factor_cache is not None:
        if not isinstance(factor_cache, FactorCache):
            raise TypeError("Expected a FactorCache")
        spec = stepper._factor_spec()
        if jax.tree.structure(factor_cache.factors) != jax.tree.structure(spec):
            raise ValueError(
                "FactorCache does not match this DeviceStepper instance; "
                "create one with stepper.initial_factor_cache()"
            )
        actual_leaves = jax.tree.leaves(factor_cache.factors)
        expected_leaves = jax.tree.leaves(spec)
        if any(
            (a.shape, a.dtype) != (e.shape, e.dtype)
            for a, e in zip(actual_leaves, expected_leaves, strict=True)
        ):
            raise ValueError(
                "FactorCache shapes or dtypes do not match this DeviceStepper; "
                "create one with stepper.initial_factor_cache()"
            )
        return jax.lax.stop_gradient(factor_cache)
    if return_factor_cache:
        return stepper.initial_factor_cache(iter_precon=iter_precon)
    return None


def _validate_positive_scalar(value, name: str) -> None:
    if isinstance(value, jax.core.Tracer):
        return
    arr = np.asarray(value)
    if arr.ndim != 0 or arr.dtype == np.bool_ or not np.isfinite(arr) or not (arr > 0):
        raise ValueError(f"Expected a finite positive {name}")


def _validate_dt(value, *, allow_vector: bool = False) -> None:
    if isinstance(value, jax.core.Tracer):
        return
    arr = np.asarray(value)
    if arr.dtype == np.bool_:
        raise ValueError("Expected a finite positive timestep")
    if not allow_vector and arr.ndim != 0:
        raise ValueError("Expected a scalar timestep")
    if arr.size == 0 or not np.all(np.isfinite(arr)) or not np.all(arr > 0):
        raise ValueError("Expected a finite positive timestep")


def _resolve_rmp_delta(stepper, rmp_delta):
    if rmp_delta is None:
        return None
    if stepper.boundary_load is None:
        raise ValueError("rmp_delta requires a stepper prepared with rmp")
    return stepper.boundary_load.resolve_delta(rmp_delta)


def _prepare_rollout_rmp(stepper, rmp_delta, steps):
    if rmp_delta is None:
        return None
    shape = (steps, stepper.n_rmp_channels)
    if stepper.boundary_load is not None and jnp.ndim(rmp_delta) == 2:
        delta = jnp.asarray(rmp_delta, dtype=jnp.float64)
        if delta.shape != shape:
            raise ValueError(f"Expected rmp_delta sequence shape {shape}, got {delta.shape}")
        return delta
    return jnp.broadcast_to(_resolve_rmp_delta(stepper, rmp_delta), shape)


def _drive_kwargs(delta):
    # Keep the undriven step callback independent of boundary controls.
    return {} if delta is None else {"rmp_delta": delta}


def _resolve_history(
    stepper: "DeviceStepper",
    *,
    history: StepperHistory | None = None,
    previous_dt: float | jax.Array | None = None,
    initial_flux_width: float | jax.Array | None = None,
    time: float | jax.Array | None = None,
    restart_history: bool = False,
) -> StepperHistory:
    """Resolve Gear history, frozen flux width, and time for a stepper call."""
    if not isinstance(restart_history, bool):
        raise TypeError("restart_history must be a boolean")
    if history is not None:
        if not isinstance(history, StepperHistory):
            raise TypeError("Expected a StepperHistory")
        if restart_history:
            raise ValueError("Pass either history or restart_history=True, not both")
        if not isinstance(history.has_previous, jax.core.Tracer) and bool(history.has_previous):
            _validate_positive_scalar(history.previous_dt, "previous_dt")
        prev_dt = jnp.asarray(history.previous_dt, dtype=jnp.float64)
        has_prev = jnp.asarray(history.has_previous, dtype=jnp.bool_)
        width = jnp.asarray(history.initial_flux_width, dtype=jnp.float64)
        cur_time = jnp.asarray(history.time, dtype=jnp.float64)
    else:
        has_prev = jnp.asarray(
            stepper.initial_index > (1 if restart_history else 0), dtype=jnp.bool_
        )
        prev_val = stepper.default_prev_dt if restart_history else stepper.default_dt
        prev_dt = jnp.asarray(prev_val, dtype=jnp.float64)
        width = jnp.asarray(stepper.initial_flux_width, dtype=jnp.float64)
        cur_time = jnp.asarray(getattr(stepper, "initial_time", 0.0), dtype=jnp.float64)
    if previous_dt is not None:
        _validate_positive_scalar(previous_dt, "previous_dt")
        prev_dt = jnp.asarray(previous_dt, dtype=jnp.float64)
        has_prev = jnp.bool_(True)
    if initial_flux_width is not None:
        width = jnp.asarray(initial_flux_width, dtype=jnp.float64)
    if time is not None:
        cur_time = jnp.asarray(time, dtype=jnp.float64)
    return StepperHistory(prev_dt, has_prev, width, cur_time)


def _gear_previous_dt(stepper, dt, previous_dt, has_previous, phys):
    if not stepper._uses_gear(phys):
        return None
    return jnp.where(has_previous, previous_dt, dt)


def _valid_step_dt(dt, previous_dt):
    valid = jnp.isfinite(dt) & (dt > 0.0)
    if previous_dt is not None:
        valid &= jnp.isfinite(previous_dt) & (previous_dt > 0.0)
    return valid


def _next_history(hist, dt, previous_dt, width, valid=True):
    """A traced invalid or failed step cannot establish Gear history or advance time."""
    ok = _valid_step_dt(dt, previous_dt) & jnp.asarray(valid, dtype=bool)
    return StepperHistory(
        previous_dt=jnp.where(ok, dt, jnp.nan),
        has_previous=hist.has_previous | ok,
        initial_flux_width=jnp.where(ok, width, jnp.nan),
        time=jnp.where(ok, hist.time + dt, jnp.nan),
    )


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


def _driven_slots(state: Restart, rmp: RMP | RMPBasis | None) -> tuple[int, ...]:
    if rmp is None:
        return ()
    if not isinstance(rmp, (RMP, RMPBasis)):
        raise TypeError("Expected RMP or RMPBasis boundary profiles")
    return tuple(rmp._slots(state.n_tor)) if state.full_mhd else ()


def _resolve_step_setup(
    state: Restart,
    physics: FullMHD | ReducedMHD | None,
    mode_families: ModeFamilies | None,
    newton: NewtonOptions | None,
    rmp: RMP | RMPBasis | None,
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
    if isinstance(physics, ReducedMHD) and physics.sheath is not None and newton is not None:
        raise ValueError("Sheath constraints do not support Newton corrections")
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

    @property
    def n_rmp_channels(self) -> int:
        """Number of independent boundary increments accepted per step."""
        return 0 if self.boundary_load is None else self.boundary_load.n_channels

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

    def _assemble_step(
        self, values, deltas, dt, previous_dt, init_width, phys, *, element_ids=None
    ):
        # A differentiated physical parameter can be the only traced
        # input. Convert captured host restarts before the mesh gathers.
        values, deltas = jnp.asarray(values), jnp.asarray(deltas)
        dt = jnp.asarray(dt, dtype=jnp.float64)
        init_width = jnp.asarray(init_width, dtype=jnp.float64)
        valid_dt = jnp.isfinite(dt) & (dt > 0.0)
        safe_dt = jnp.where(valid_dt, dt, 1.0)
        if self.layout.full_mhd:
            has_zeta = _is_active(phys.zeta)
            gear = None
            if has_zeta and previous_dt is not None:
                prev_dt = jnp.asarray(previous_dt, dtype=jnp.float64)
                valid_prev = jnp.isfinite(prev_dt) & (prev_dt > 0.0)
                valid_dt = valid_dt & valid_prev
                safe_prev = jnp.where(valid_prev, prev_dt, safe_dt)
                zeta_eff = phys.zeta * 2.0 * safe_dt / (safe_dt + safe_prev)
                gear = GearStep(zeta_eff, safe_prev)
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
                safe_dt,
                gear,
                self.block_sched,
                self.row_sched,
                self.penalties,
                physics=phys,
                element_ids=element_ids,
                n_blocks=self.n_blocks,
                n_rows=self.n_rows,
                batch_size=self.batch_size,
                linear_stride=self.linear_stride,
                n_plane=self.n_plane,
                n_period=self.n_period,
                modes=self.modes,
            )
            return blocks, jnp.where(_ve & _ho & _vf & _vg & valid_dt, rhs, jnp.nan), init_out
        if isinstance(phys, ReducedMHD):
            if previous_dt is None:
                prev_dt = safe_dt
            else:
                prev_raw = jnp.asarray(previous_dt, dtype=jnp.float64)
                valid_prev = jnp.isfinite(prev_raw) & (prev_raw > 0.0)
                if _is_active(phys.zeta):
                    valid_dt = valid_dt & valid_prev
                prev_dt = jnp.where(valid_prev, prev_raw, safe_dt)
            blocks, rhs, _ve, _ho, _vf = _assemble_199_general_device(
                values,
                deltas,
                self.x,
                self.vertex,
                self.size,
                self.boundary,
                safe_dt,
                prev_dt,
                phys,
                self.block_sched,
                self.row_sched,
                self.penalties,
                targets=self.targets,
                element_ids=element_ids,
                n_blocks=self.n_blocks,
                n_rows=self.n_rows,
                n_tor=self.n_tor,
                n_plane=self.n_plane,
                n_period=self.n_period,
                modes=self.modes,
                batch_size=self.batch_size,
            )
            return blocks, jnp.where(_ve & _ho & _vf & valid_dt, rhs, jnp.nan), init_width
        blocks, rhs, _ve, _ho, _vf = _assemble_199_device(
            values,
            self.x,
            self.vertex,
            self.size,
            self.boundary,
            safe_dt,
            self.block_sched,
            self.row_sched,
            self.penalties,
            element_ids=element_ids,
            n_blocks=self.n_blocks,
            n_rows=self.n_rows,
            batch_size=self.batch_size,
        )
        return blocks, jnp.where(_ve & _ho & _vf & valid_dt, rhs, jnp.nan), init_width

    def _apply_increment(self, values, deltas, increment):
        delta = self._unpack_increment(increment)
        next_values = values + delta
        if self.linear_run:
            next_values = next_values.at[:, 0].set(values[:, 0])
            delta = delta.at[:, 0].set(deltas[:, 0])
        return next_values, delta

    def _reuse_limit(self, iter_precon):
        limit = self.iter_precon if iter_precon is None else iter_precon
        _validate_iter_precon(limit)
        if self.mode_families is not None and self.mode_families.direct:
            return None
        return limit

    def _step_factors(self, blocks, dt, valid_step, cache, reuse_limit):
        if cache is None:
            # Let the solver build fresh factors without allocating an empty cache.
            return None, jnp.bool_(False)
        can_reuse = jnp.bool_(False)
        if reuse_limit is not None:
            can_reuse = (
                valid_step
                & (dt == cache.last_dt)
                & should_reuse_factors(
                    cache.has_factors,
                    cache.last_iters,
                    cache.prev_iters,
                    reuse_limit,
                    cache.steps_since,
                    self.max_steps_no_update,
                )
            )
        blocks_c = jax.lax.stop_gradient(blocks)
        # Skip the entire factorization for a batch with no refreshes. In a
        # mixed batch, keep each reusing member's factors ring by ring.
        any_refresh, refresh = _work_predicates(~can_reuse)
        factors = jax.lax.cond(
            any_refresh,
            lambda: _build_families(
                blocks_c,
                self.slots,
                rings=self.rings,
                pad=self.pad,
                ring_blocks=self.ring_blocks,
                block_width=self.block_width,
                mode_families=self.mode_families,
                previous=cache.factors,
                refresh=refresh,
            ),
            lambda: cache.factors,
        )
        return factors, can_reuse

    def _solve_step(
        self,
        values,
        deltas,
        dt,
        previous_dt,
        init_width,
        phys,
        time,
        factor_cache=None,
        iter_precon=None,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Assemble and solve one step with an optional detached preconditioner carry."""
        reuse_limit = self._reuse_limit(iter_precon)
        valid_step = _valid_step_dt(dt, previous_dt)
        blocks, rhs, init_out = self._assemble_step(
            values, deltas, dt, previous_dt, init_width, phys
        )
        if self.boundary_load is not None:
            rhs = self.boundary_load.apply(rhs, values, time, dt, rmp_delta=rmp_delta)
            rhs = jnp.where(valid_step, rhs, jnp.nan)
        cur_factors, can_reuse = self._step_factors(
            blocks, dt, valid_step, factor_cache, reuse_limit
        )
        if self.newton is not None:
            increment, outer = solve_newton_device(
                self, values, deltas, dt, previous_dt, init_out, phys, blocks, rhs, cur_factors
            )
            iters, predictor_iters, status = outer[:3].astype(jnp.int32)
            corrections = outer[5].astype(jnp.int32)
        else:
            increment, iters, status, corrections = solve_linear_device_with_info(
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
                return_corrections=True,
            )
            predictor_iters = iters
        status = jnp.where(~valid_step & (status == 0), jnp.int32(1), status)
        ok = status == 0
        next_values, delta = self._apply_increment(values, deltas, increment)
        next_cache = None
        if factor_cache is not None:
            candidate = FactorCache(
                jnp.bool_(True),
                cur_factors,
                predictor_iters,
                factor_cache.last_iters,
                jnp.where(can_reuse, factor_cache.steps_since + jnp.int32(1), jnp.int32(0)),
                dt,
            )
            # Invalidate stale reused factors after a real solve failure so a retry
            # at the same dt refreshes instead of repeating the failed solve.
            fallback = factor_cache._replace(
                has_factors=jnp.where(
                    valid_step & can_reuse, jnp.bool_(False), factor_cache.has_factors
                )
            )
            next_cache = _commit_cache(ok, candidate, fallback)
        info = {
            "status": status,
            "iterations": iters,
            "correction_iterations": corrections,
            "refreshed": ~can_reuse,
        }
        if self.newton is not None:
            info["newton_iterations"] = outer[3].astype(jnp.int32)
            info["newton_relative_residual"] = outer[4]
        return (
            jnp.where(ok, next_values, jnp.nan),
            jnp.where(ok, delta, jnp.nan),
            jnp.where(ok, init_out, jnp.nan),
            next_cache,
            info,
        )

    def _step_with_width(
        self,
        values,
        deltas,
        dt,
        previous_dt,
        init_width,
        phys,
        time,
        *,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Fresh solve for bounded rollouts, retries and step-doubling probes."""
        return self._solve_step(
            values, deltas, dt, previous_dt, init_width, phys, time, rmp_delta=rmp_delta
        )[:3]

    def _factor_spec(self):
        dummy = jax.ShapeDtypeStruct(
            (self.n_blocks, self.block_width, self.block_width), jnp.float64
        )
        return jax.eval_shape(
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

    def _empty_factors(self):
        return jax.tree.map(lambda s: jnp.zeros(s.shape, dtype=s.dtype), self._factor_spec())

    def _uses_gear(self, phys) -> bool:
        return phys is not None and _is_active(phys.zeta)

    def initial_history(self, *, restart_history: bool = False) -> StepperHistory:
        """Initial Gear, flux-width, and time carry matching the prepared restart."""
        return _resolve_history(self, restart_history=restart_history)

    def initial_factor_cache(self, *, iter_precon: int | None = None) -> FactorCache:
        """Create an empty cache suitable for carrying through a JAX scan.

        Set ``iter_precon`` on the prepared stepper or pass the same limit
        here and on subsequent calls. Without a limit, or for a coupled
        direct solve, every step refreshes the factors.
        """
        limit = self._reuse_limit(iter_precon)
        return FactorCache(
            has_factors=jnp.bool_(False),
            factors=self._empty_factors(),
            last_iters=jnp.int32(0 if limit is None else limit),
            prev_iters=jnp.int32(0),
            steps_since=jnp.int32(0),
            last_dt=jnp.float64(self.default_dt),
        )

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
        restart_history: bool = False,
        history: StepperHistory | None = None,
        return_history: bool = False,
        factor_cache: FactorCache | None = None,
        iter_precon: int | None = None,
        return_factor_cache: bool = False,
        return_info: bool = False,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Advance one implicit timestep.

        Pass ``rmp_delta`` to override the prepared ramps with per-channel
        increments. A scalar drives every real slot of a single RMP, or
        the sole channel of a one-channel RMPBasis.

        When ``previous_dt`` and ``history`` are omitted, Gear history matches
        :func:`jorex.stepping.timestep.advance`: nonzero restarts use
        ``default_dt`` (or ``default_prev_dt`` when ``restart_history=True``
        with ``initial_index > 1``), while step 0 uses ``dt``. Pass
        ``return_history=True`` and feed the returned :class:`StepperHistory`
        into subsequent calls to chain steps without losing Gear history, the
        frozen full-MHD initial flux width, or simulation time.

        Returns ``(next_values, next_deltas)`` followed in order by the
        requested history, factor cache and solve diagnostics. Pass the
        returned cache as ``factor_cache`` and set ``iter_precon`` here or in
        :func:`prepare_stepper` to enable reuse. Otherwise factors refresh
        every step. A failed solve returns NaN fields and a nonzero
        ``info["status"]``. Invalid timesteps and failed fresh factorizations
        preserve the previous cache; a failed solve that reused cached factors
        clears ``has_factors`` so a retry at the same ``dt`` refreshes.

        With ``return_info=True``, diagnostics include ``status`` (zero on
        success), ``iterations``, ``correction_iterations`` and ``refreshed``.
        Newton solves add ``newton_iterations`` and ``newton_relative_residual``.
        Only the predictor iterations determine reuse for a Newton step.
        """
        phys = self._resolve_physics(physics)
        dt_raw = self.default_dt if dt is None else dt
        _validate_dt(dt_raw, allow_vector=False)
        dt_val = jnp.asarray(dt_raw, dtype=jnp.float64)
        hist = _resolve_history(
            self,
            history=history,
            previous_dt=previous_dt,
            initial_flux_width=initial_flux_width,
            time=time,
            restart_history=restart_history,
        )
        use_prev = _gear_previous_dt(self, dt_val, hist.previous_dt, hist.has_previous, phys)
        cache = _resolve_factor_cache(self, factor_cache, iter_precon, return_factor_cache)
        next_values, next_deltas, init_out, next_cache, info = self._solve_step(
            values,
            deltas,
            dt_val,
            use_prev,
            hist.initial_flux_width,
            phys,
            hist.time,
            cache,
            iter_precon,
            rmp_delta=_resolve_rmp_delta(self, rmp_delta),
        )
        result = (next_values, next_deltas)
        if return_history:
            result += (_next_history(hist, dt_val, use_prev, init_out, valid=info["status"] == 0),)
        if return_factor_cache:
            result += (next_cache,)
        if return_info:
            result += (info,)
        return result

    def adaptive_step(
        self,
        values: jax.Array,
        deltas: jax.Array,
        dt: float | jax.Array | None = None,
        *,
        max_retries: int = 4,
        backoff: float = 0.5,
        require_positive: bool = False,
        control: AdaptiveTime | None = None,
        previous_dt: float | jax.Array | None = None,
        time: float | jax.Array | None = None,
        initial_flux_width: float | jax.Array | None = None,
        physics: FullMHD | ReducedMHD | None = None,
        restart_history: bool = False,
        history: StepperHistory | None = None,
        return_history: bool = False,
        factor_cache: FactorCache | None = None,
        iter_precon: int | None = None,
        return_factor_cache: bool = False,
        return_info: bool = False,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Advance by one step with differentiable dt backoff via ``whilei_loop``.

        Retries with ``dt * backoff**attempt`` up to ``max_retries`` times when
        GMRES fails to converge or (if ``require_positive=True``) density or
        temperature becomes non-positive at any Gauss-point plane sample. Only
        the winning attempt enters the derivative graph. Every retry evaluates
        Gear rescaling from the same accepted ``previous_dt`` (resolved from
        ``history``, ``previous_dt``, or the prepared restart).

        An explicit ``rmp_delta`` is for the requested dt. Shorter trials
        and half-step probes scale it to maintain the same ramp rate.
        Pass ``control`` to select the entire policy in place of the separate
        retry and positivity keywords, including optional local error control.
        Returns ``(next_values, next_deltas, dt_used, attempts, converged)``,
        followed by the requested history, factor cache and solve diagnostics
        in the same order as :meth:`step`. Each attempt uses the original
        cache. Only the accepted full step updates it. Diagnostics describe
        the last attempted full solve, so check ``converged`` for acceptance
        after positivity and error checks.
        """
        if control is None:
            control = AdaptiveTime(max_retries, backoff, require_positive=require_positive)
        elif not isinstance(control, AdaptiveTime):
            raise TypeError("Expected an AdaptiveTime policy")
        phys = self._resolve_physics(physics)
        dt_raw = self.default_dt if dt is None else dt
        _validate_dt(dt_raw, allow_vector=False)
        length = jnp.asarray(dt_raw, dtype=jnp.float64)
        hist = _resolve_history(
            self,
            history=history,
            previous_dt=previous_dt,
            initial_flux_width=initial_flux_width,
            time=time,
            restart_history=restart_history,
        )
        cache = _resolve_factor_cache(self, factor_cache, iter_precon, return_factor_cache)
        v, d, w, used, ok, attempts, _, next_cache, info = self._retry(
            values,
            deltas,
            length,
            hist.previous_dt,
            hist.has_previous,
            hist.initial_flux_width,
            phys,
            control,
            hist.time,
            factor_cache=cache,
            iter_precon=iter_precon,
            return_info=return_info,
            rmp_delta=_resolve_rmp_delta(self, rmp_delta),
        )
        result = (v, d, used, attempts, ok)
        if return_history:
            next_history = StepperHistory(
                previous_dt=jnp.where(ok, used, hist.previous_dt),
                has_previous=hist.has_previous | ok,
                initial_flux_width=w,
                time=jnp.where(ok, hist.time + used, hist.time),
            )
            result += (next_history,)
        if return_factor_cache:
            result += (next_cache,)
        if return_info:
            result += (info,)
        return result

    def _retry(
        self,
        values,
        deltas,
        dt,
        previous,
        has_previous,
        width,
        phys,
        control,
        time,
        *,
        factor_cache=None,
        iter_precon=None,
        return_info=False,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Evaluate each trial from the same accepted state, including the Gear history."""

        def admissible(v, d):
            valid = jnp.all(jnp.isfinite(v)) & jnp.all(jnp.isfinite(d))
            if control.require_positive:
                valid &= _is_positive_device(
                    v,
                    self.vertex,
                    self.size,
                    self.n_plane,
                    self.layout,
                    self.n_period,
                    self.modes,
                    control=control,
                )
            return valid

        def cond(state, *_):
            _, _, _, _, ok, count, *_ = state
            return ~ok & (count <= control.max_retries)

        def trial(
            i,
            stats,
            vals,
            dlts,
            requested,
            prev,
            has_prev,
            init_width,
            parameters,
            start,
            cache,
            drive,
        ):
            length = requested * jnp.asarray(control.backoff, dtype=jnp.float64) ** i
            trial_delta = None if drive is None else drive * (length / requested)
            use_prev = _gear_previous_dt(self, length, prev, has_prev, parameters)
            args = (vals, dlts, length, use_prev, init_width, parameters, start)
            if cache is None and not return_info:
                v, d, w = self._step_with_width(*args, **_drive_kwargs(trial_delta))
                candidate = info = None
                stale = stats
            else:
                v, d, w, candidate, info = self._solve_step(
                    *args, cache, iter_precon, rmp_delta=trial_delta
                )
                stale = stats | (~info["refreshed"] & (info["status"] != 0))
            ok = (length > 0) & jnp.isfinite(length) & (start + length > start) & admissible(v, d)
            ratio = jnp.float64(0.0)
            if control.error_rtol is not None:
                half = length / 2

                def compare(_):
                    half_delta = None if trial_delta is None else 0.5 * trial_delta
                    prior = _gear_previous_dt(self, half, prev, has_prev, parameters)
                    mid, delta, mid_width = self._step_with_width(
                        vals,
                        dlts,
                        half,
                        prior,
                        init_width,
                        parameters,
                        start,
                        **_drive_kwargs(half_delta),
                    )
                    fine, end_delta, _ = self._step_with_width(
                        mid,
                        delta,
                        half,
                        half if self._uses_gear(parameters) else None,
                        mid_width,
                        parameters,
                        start + half,
                        **_drive_kwargs(half_delta),
                    )
                    ratio = control.error_ratio(vals, v, fine, xp=jnp)
                    return jnp.where(
                        admissible(mid, delta) & admissible(fine, end_delta), ratio, jnp.inf
                    )

                ratio = jax.lax.cond(
                    ok & (start + half > start) & (start + length > start + half),
                    compare,
                    lambda _: jnp.float64(jnp.inf),
                    None,
                )
                ok = ratio <= 1
            return (
                v,
                d,
                w,
                length,
                ok,
                i + jnp.int32(1),
                jax.lax.stop_gradient(ratio),
                candidate,
                info if return_info else None,
            ), stale

        # whilei_loop assigns float0 tangents to loop_statistics. Keep all
        # floating leaves in state and pass the accepted cache separately
        # so the winning trial and its JVP see exactly the same inputs.
        initial_info = None
        if return_info:
            initial_info = {
                "status": jnp.int32(0),
                "iterations": jnp.int32(0),
                "correction_iterations": jnp.int32(0),
                "refreshed": jnp.bool_(False),
            }
            if self.newton is not None:
                initial_info["newton_iterations"] = jnp.int32(0)
                initial_info["newton_relative_residual"] = jnp.float64(0.0)
        initial = (
            values,
            deltas,
            width,
            dt,
            jnp.bool_(False),
            jnp.int32(0),
            jnp.float64(0.0),
            factor_cache,
            initial_info,
        )
        out = whilei_loop(
            cond,
            trial,
            (initial, jnp.bool_(False)),
            values,
            deltas,
            dt,
            previous,
            has_previous,
            width,
            phys,
            jnp.asarray(time, dtype=jnp.float64),
            factor_cache,
            rmp_delta,
        )
        v, d, w, used, ok, attempts, ratio, candidate, info = out.state
        next_cache = None
        if factor_cache is not None:
            fallback = factor_cache._replace(
                has_factors=jnp.where(
                    out.loop_statistics, jnp.bool_(False), factor_cache.has_factors
                )
            )
            next_cache = _commit_cache(ok, candidate, fallback)
        # Never pass a rejected state or a failed trial's width to the next step.
        return (
            jnp.where(ok, v, values),
            jnp.where(ok, d, deltas),
            jnp.where(ok, w, width),
            jnp.where(ok, used, 0.0),
            ok,
            attempts,
            ratio,
            next_cache,
            info,
        )

    def _prepare_rollout_physics(self, physics, steps, scan_physics):
        """Separate constant parameters from the optional scan input."""
        if not isinstance(scan_physics, bool):
            raise TypeError("scan_physics must be a boolean")
        if not scan_physics:
            return self._resolve_physics(physics), None
        if physics is None:
            raise ValueError("scan_physics=True requires an explicit physics sequence")
        if any(np.shape(leaf)[:1] != (steps,) for leaf in jax.tree.leaves(physics)):
            raise ValueError("Every dynamic physics leaf must have a leading axis of length steps")
        # Static metadata is shared by the whole pytree. Validate projected
        # fields and other mesh-dependent shapes with the scan axis removed.
        self._resolve_physics(jax.tree.map(lambda leaf: leaf[0], physics))
        return None, physics

    def rollout(
        self,
        values: jax.Array,
        deltas: jax.Array,
        *,
        steps: int,
        dt: float | jax.Array | None = None,
        t0: float | jax.Array | None = None,
        previous_dt: float | jax.Array | None = None,
        initial_flux_width: float | jax.Array | None = None,
        restart_history: bool = False,
        history: StepperHistory | None = None,
        checkpoint: bool = False,
        physics: FullMHD | ReducedMHD | None = None,
        scan_physics: bool = False,
        iter_precon: int | None = None,
        return_stats: bool = False,
        return_history: bool = False,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Advance a fixed number of timesteps via ``jax.lax.scan``.

        Pass a scalar dt or a vector of one length per step, e.g.
        ``dt=config.timesteps`` for a namelist. Set ``restart_history=True``
        on a fresh JOREK restart to reconstruct the previous Gear step, or pass
        a :class:`StepperHistory` (or explicit ``previous_dt``,
        ``initial_flux_width``, and ``t0``) to chain rollouts on one stepper.
        Set ``iter_precon`` (here or in :func:`prepare_stepper`) to reuse radial
        preconditioner LU factors across steps using JOREK's two-step GMRES
        iteration rule while keeping reverse-mode AD exact. With
        ``return_stats=True``, a nonzero ``correction_iterations`` counts extra
        work on steps whose first solution missed the original equations.

        A vector of shape (n_rmp_channels,) repeats at every step. Supply
        (steps, n_rmp_channels) for a sequence of boundary increments.
        Scalar ``rmp_delta`` follows the same rules as :meth:`step`.

        By default one physics pytree applies to every step. With
        ``scan_physics=True``, supply a physics pytree whose every dynamic
        leaf has a leading axis of length ``steps``, including coefficients
        held constant. For example, stack compatible pytrees with
        ``jax.tree.map(lambda *xs: jnp.stack(xs), *parameters)`` or construct
        the sequence with ``jax.vmap``. Static settings must be shared.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        drives = _prepare_rollout_rmp(self, rmp_delta, steps)
        phys, sequence = self._prepare_rollout_physics(physics, steps, scan_physics)
        reuse_limit = self._reuse_limit(iter_precon)
        dt_raw = self.default_dt if dt is None else dt
        dt_val = jnp.asarray(dt_raw, dtype=jnp.float64)
        if dt_val.ndim == 0:
            schedule = jnp.broadcast_to(dt_val, (steps,))
        elif dt_val.shape == (steps,):
            schedule = dt_val
        else:
            raise ValueError("dt must be scalar or contain one length per step")
        _validate_dt(dt_raw, allow_vector=True)
        hist = _resolve_history(
            self,
            history=history,
            previous_dt=previous_dt,
            initial_flux_width=initial_flux_width,
            time=t0,
            restart_history=restart_history,
        )
        times = None
        if self.boundary_load is not None:
            t = hist.time
            times = t + jnp.concatenate((jnp.zeros(1, dtype=t.dtype), jnp.cumsum(schedule[:-1])))

        cache = None if reuse_limit is None else self.initial_factor_cache(iter_precon=iter_precon)

        def body(carry, inputs):
            vals, dlts, prev_dt, has_prev, width, factors = carry
            step_dt, time, parameters, drive = inputs
            if not scan_physics:
                parameters = phys
            use_prev = _gear_previous_dt(self, step_dt, prev_dt, has_prev, parameters)
            v, d, w, next_cache, info = self._solve_step(
                vals,
                dlts,
                step_dt,
                use_prev,
                width,
                parameters,
                time,
                factors,
                iter_precon,
                rmp_delta=drive,
            )
            ok = info["status"] == 0
            next_carry = (v, d, jnp.where(ok, step_dt, jnp.nan), has_prev | ok, w, next_cache)
            return next_carry, (v, info if return_stats else None)

        step_fn = jax.checkpoint(body) if checkpoint else body
        initial = (
            values,
            deltas,
            hist.previous_dt,
            hist.has_previous,
            hist.initial_flux_width,
            cache,
        )
        final, (traj, stats) = jax.lax.scan(step_fn, initial, (schedule, times, sequence, drives))
        final_v, final_d, final_prev, final_has_prev, final_w, _ = final
        result = (final_v, final_d, traj)
        if return_stats or return_history:
            all_valid = jnp.all(jnp.isfinite(schedule) & (schedule > 0.0)) & jnp.isfinite(
                final_prev
            )
            final_history = StepperHistory(
                previous_dt=final_prev,
                has_previous=final_has_prev,
                initial_flux_width=final_w,
                time=jnp.where(all_valid, hist.time + jnp.sum(schedule), jnp.nan),
            )
        if return_stats:
            stats["factorizations"] = jnp.sum(stats["refreshed"].astype(jnp.int32))
            stats["history"] = final_history
            result += (stats,)
        if return_history:
            result += (final_history,)
        return result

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
        previous_dt: float | jax.Array | None = None,
        initial_flux_width: float | jax.Array | None = None,
        restart_history: bool = False,
        history: StepperHistory | None = None,
        return_stats: bool = False,
        return_history: bool = False,
        rmp_delta: float | jax.Array | None = None,
    ):
        """Advance to t_end or an earlier stopping condition with bounded AD.

        ``t0`` defaults to ``history.time`` when ``history`` is given and
        otherwise to ``self.initial_time``. The requested ``dt`` is an upper
        bound. Explicit ``rmp_delta`` increments are defined for this bound
        and scale with the actual accepted length. With an :class:`AdaptiveTime`
        policy each accepted step can grow back toward that bound.
        A failed attempt never advances time or Gear
        history. On exhausted retries the last accepted state and time are
        returned. Set ``return_stats`` for the attempts, accepted lengths,
        success flags, and final :class:`StepperHistory`. Set
        ``return_history=True`` to also return the final :class:`StepperHistory`
        for chaining. Only the first count entries in the state history
        correspond to accepted steps.
        """
        if adaptive is not None and not isinstance(adaptive, AdaptiveTime):
            raise TypeError("Expected an AdaptiveTime policy")
        phys = self._resolve_physics(physics)
        dt_raw = self.default_dt if dt is None else dt
        rmp_delta = _resolve_rmp_delta(self, rmp_delta)
        ceiling = jnp.asarray(dt_raw, dtype=jnp.float64)
        if ceiling.ndim:
            raise ValueError("rollout_until requires a scalar dt")
        _validate_dt(dt_raw, allow_vector=False)
        hist = _resolve_history(
            self,
            history=history,
            previous_dt=previous_dt,
            initial_flux_width=initial_flux_width,
            time=t0,
            restart_history=restart_history,
        )
        start = hist.time
        end = jnp.asarray(t_end, dtype=jnp.float64)

        def cond(carry):
            vals, dlts, t, _, _, _, _, success, _, _ = carry
            active = (t < end) & success
            if cond_fn is not None:
                active = active & cond_fn(vals, dlts, t)
            return active

        def body(carry):
            vals, dlts, t, previous, has_prev, width, proposal, _, _, _ = carry
            valid_proposal = jnp.isfinite(proposal) & (proposal > 0.0)
            remaining = end - t
            is_last = valid_proposal & (remaining <= proposal * (1.0 + 1e-12))
            length = jnp.where(is_last, remaining, proposal)
            step_delta = None if rmp_delta is None else rmp_delta * (length / ceiling)
            if adaptive is None:
                use_prev = _gear_previous_dt(self, length, previous, has_prev, phys)
                v, d, w = self._step_with_width(
                    vals, dlts, length, use_prev, width, phys, t, **_drive_kwargs(step_delta)
                )
                used, attempts = length, jnp.int32(1)
                ok = (
                    valid_proposal
                    & jnp.isfinite(length)
                    & (length > 0.0)
                    & jnp.all(jnp.isfinite(v))
                    & jnp.all(jnp.isfinite(d))
                )
                next_length = ceiling
                ratio = jnp.float64(0)
            else:
                v, d, w, used, ok, attempts, ratio, _, _ = self._retry(
                    vals,
                    dlts,
                    length,
                    previous,
                    has_prev,
                    width,
                    phys,
                    adaptive,
                    t,
                    rmp_delta=step_delta,
                )
                ok = ok & valid_proposal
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
                ratio,
            )

        initial = (
            values,
            deltas,
            start,
            hist.previous_dt,
            hist.has_previous,
            hist.initial_flux_width,
            ceiling,
            jnp.bool_(True),
            jnp.int32(0),
            jnp.float64(0),
        )
        final, count, traj = while_loop_bounded(
            cond, body, initial, max_steps=max_steps, implementation=implementation
        )
        v, d, t, final_prev, final_has_prev, final_w, _, success, _, _ = final
        accepted = count - (~success).astype(count.dtype)
        final_history = StepperHistory(
            previous_dt=final_prev,
            has_previous=final_has_prev,
            initial_flux_width=final_w,
            time=t,
        )
        result = (v, d, t, accepted, traj[0])
        if return_stats:
            stats = {
                "attempts": traj[8],
                "accepted": traj[7],
                "tsteps": jnp.where(traj[7], traj[3], 0.0),
                "converged": success,
                "reached_end": t == end,
                "history": final_history,
            }
            if adaptive is not None and adaptive.error_rtol is not None:
                stats["local_error_ratio"] = traj[9]
            result = (*result, stats)
        if return_history:
            result = (*result, final_history)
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
    rmp: RMP | RMPBasis | None = None,
    iter_precon: int | None = None,
    max_steps_no_update: int = 10_000_000,
) -> DeviceStepper:
    """Prepare a differentiable device stepper for a fixed-boundary restart."""
    if state.refinement is not None:
        raise ValueError("Cubic refinement requires host advance")
    validate_krylov(krylov, mode_families)
    if batch_size < 1 or gmres_restart < 1 or max_iter < 1 or not (0 < gmres_rtol < 1):
        raise ValueError("Invalid stepper batch size or GMRES limits")
    _validate_iter_precon(iter_precon)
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
        second = bool(_is_active(physics.eta_ohmic) or physics.hyperdiffusion or physics.use_vms)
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
