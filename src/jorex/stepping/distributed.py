"""Single-process multi-device timesteps with spatial and Fourier decomposition."""

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from ..physics.rmp import RMP, RMPBasis
from ..solvers.device_assembly import _get_plan
from ..solvers.distributed import AXIS, Exchange, SpatialShard, gather_rows, partition, solve
from .stepper import (
    DeviceStepper,
    _driven_slots,
    _gear_previous_dt,
    _next_history,
    _resolve_history,
    _resolve_rmp_delta,
    _valid_step_dt,
    _validate_dt,
    prepare_stepper,
)


@dataclass(frozen=True)
class DistributedStepper:
    """Advance one global nonlinear MHD state on a local JAX device mesh.

    Use :func:`prepare_distributed_stepper` to construct this object. Each
    call refactors its mode families. The state and Gear history are
    replicated, so a caller can retain them directly for the next step.
    """

    base: DeviceStepper
    mesh: Mesh
    shard: SpatialShard
    exchange: Exchange
    rows: np.ndarray

    @property
    def n_rmp_channels(self) -> int:
        return self.base.n_rmp_channels

    def initial_history(self, *, restart_history=False):
        """Start the Gear, flux-width and time carry from the prepared restart."""
        return self.base.initial_history(restart_history=restart_history)

    def communication(self):
        """Logical peer payloads in bytes per device and per collective."""
        counts = self.exchange.communication(
            len(self.shard.cols) // self.mesh.size,
            len(self.shard.gather) // self.mesh.size,
            self.base.block_width,
        )
        _, send, _ = self.shard.transpose
        counts["interface_bytes_per_adjoint"] = (
            8 * (self.mesh.size - 1) * send.shape[1] * self.base.block_width**2
        )
        return counts

    def step(
        self,
        values,
        deltas,
        dt=None,
        *,
        history=None,
        restart_history=False,
        return_history=False,
        return_info=False,
        rmp_delta=None,
    ):
        """Return fields and increments, optionally followed by history and solve diagnostics.

        A failed solve returns NaN fields. Check info["status"] before
        continuing. Compiling this method with jax.jit is recommended.
        """
        stepper = self.base
        rmp_delta = _resolve_rmp_delta(stepper, rmp_delta)
        dt = stepper.default_dt if dt is None else dt
        _validate_dt(dt)
        dt = jnp.asarray(dt, jnp.float64)
        hist = _resolve_history(stepper, history=history, restart_history=restart_history)
        prev = _gear_previous_dt(stepper, dt, hist.previous_dt, hist.has_previous, stepper.physics)

        @partial(
            jax.shard_map,
            mesh=self.mesh,
            in_specs=(P(AXIS), P(), P(), P(), P(), P(), P(), P()),
            out_specs=P(),
            # The element kernels use scans with invariant zero initializers.
            # Every path to replicated outputs passes through an all-gather.
            check_vma=False,
        )
        def run(shard, values, deltas, dt, prev, init_width, time, drive):
            local = replace(
                stepper,
                n_blocks=len(shard.cols),
                n_rows=len(shard.gather),
                block_sched=shard.blocks,
                row_sched=shard.rows,
                penalties=shard.penalties,
            )
            data, rhs, width = local._assemble_step(
                values, deltas, dt, prev, init_width, stepper.physics, element_ids=shard.elements
            )
            rhs = gather_rows(rhs.reshape(local.n_rows, -1), self.rows).ravel()
            if stepper.boundary_load is not None:
                rhs = stepper.boundary_load.apply(rhs, values, time, dt, rmp_delta=drive)
                rhs = jnp.where(_valid_step_dt(dt, prev), rhs, jnp.nan)
            result = solve(
                data,
                rhs,
                shard,
                self.rows,
                self.exchange,
                stepper.slots,
                stepper.mode_families,
                restart=stepper.gmres_restart,
                max_iter=stepper.max_iter,
                rtol=stepper.gmres_rtol,
                atol=1e-36,
                krylov=stepper.krylov,
            )
            updated = stepper._apply_increment(values, deltas, result.x)
            updated = tuple(jnp.where(result.status == 0, a, jnp.nan) for a in updated)
            info = {
                "status": result.status,
                "iterations": result.iterations,
                "corrections": result.corrections,
                "verified_residual": result.verified,
            }
            return *updated, width, info

        v, d, width, info = run(
            self.shard, values, deltas, dt, prev, hist.initial_flux_width, hist.time, rmp_delta
        )
        result = (v, d)
        if return_history:
            result += (_next_history(hist, dt, prev, width, valid=info["status"] == 0),)
        if return_info:
            result += (info,)
        return result


def prepare_distributed_stepper(
    state,
    *,
    devices=None,
    physics=None,
    mode_families=None,
    batch_size=32,
    gmres_restart=20,
    max_iter=200,
    gmres_rtol=1e-8,
    krylov="gmres",
    rmp: RMP | RMPBasis | None = None,
):
    """Prepare row shards and a Fourier family exchange on local JAX devices.

    Supply at least one mode family per device. The default assigns the
    mean and each real cosine/sine pair separately. Local spatial factors
    may use rings, reordered bands, dissection or restricted Schwarz.
    """
    if devices is None:
        families = state.n_tor // 2 + 1 if mode_families is None else len(mode_families.slots)
        devices = jax.local_devices()[:families]
    devices = tuple(devices)
    if (
        not devices
        or len(set(devices)) != len(devices)
        or not set(devices) <= set(jax.local_devices())
    ):
        raise ValueError("Expected distinct local JAX devices")
    if getattr(physics, "sheath", None) is not None:
        raise ValueError("Distributed assembly requires fixed boundaries without sheath targets")
    mesh = Mesh(np.asarray(devices), (AXIS,))
    base = prepare_stepper(
        state,
        physics=physics,
        mode_families=mode_families,
        batch_size=batch_size,
        gmres_restart=gmres_restart,
        max_iter=max_iter,
        gmres_rtol=gmres_rtol,
        krylov=krylov,
        rmp=rmp,
    )
    layout = _get_plan(
        state,
        linear_run=base.linear_run,
        fix_axis_nodes=bool(base.physics and base.physics.fix_axis_nodes),
        driven_slots=_driven_slots(state, rmp),
    ).layout
    shard, exchange, rows = partition(layout, base.mode_families, mesh.size, base.batch_size)
    shard = jax.device_put(shard, NamedSharding(mesh, P(AXIS)))
    return DistributedStepper(base, mesh, shard, exchange, rows)
