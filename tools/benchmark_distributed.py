"""Measure a sharded Model 710 implicit timestep on a polar mesh."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from jorex import initial_state, load_namelist, polar_mesh, solve_equilibrium
from jorex.stepping.distributed import prepare_distributed_stepper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--cells", type=int, default=64, help="Elements per spatial dimension")
    parser.add_argument("--n-tor", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--trace-dir", type=Path, help="Profile a separate warmed step")
    args = parser.parse_args()
    if not 1 <= args.devices <= len(jax.local_devices()):
        parser.error("Requested device count exceeds available local JAX devices")
    if args.n_tor % 2 != 1 or args.n_tor < 2 * args.devices - 1:
        parser.error("Need an odd harmonic count with at least one family per device")
    if args.cells < 6 or args.steps < 1:
        parser.error("Need at least six cells per direction and one step")
    devices = jax.local_devices()[: args.devices]
    template = (
        Path(__file__).resolve().parents[1] / "tests/data/trajectories/polar_710/startup.input"
    )
    params = load_namelist(template, 710, n_tor=args.n_tor).physics
    physics = replace(params, linear_run=False, fix_axis_nodes=True, heat=1e-4, heat_center=0.5)
    mesh = polar_mesh(args.cells + 1, args.cells, 10.0, 0.0, 1.0, fix_axis_nodes=True)
    equilibrium = solve_equilibrium(mesh, physics.profile)
    state = initial_state(
        equilibrium,
        model=710,
        tstep=args.dt,
        n_tor=args.n_tor,
        n_plane=max(8, 2 * (args.n_tor - 1)),
        amplitudes=1e-6,
    )
    stepper = prepare_distributed_stepper(
        state, devices=devices, physics=physics, batch_size=args.batch_size
    )
    local_blocks = len(stepper.shard.cols) // args.devices
    print(f"{len(state.vertex)} elements, {state.n_tor} slots, {state.n_plane} planes, {devices}")
    print(f"Elements including interfaces by device {stepper.exchange.elements}")
    print(f"BSR bytes per device {8 * local_blocks * stepper.base.block_width**2}")
    print(f"Logical communication per device {stepper.communication()}")

    def step(v, d, hist):
        return stepper.step(v, d, history=hist, return_history=True, return_info=True)

    replicated = NamedSharding(stepper.mesh, P())
    inputs = jax.block_until_ready(
        jax.device_put((state.values, state.deltas, stepper.initial_history()), replicated)
    )
    start = perf_counter()
    compiled = jax.jit(step).lower(*inputs).compile()
    print(f"Compilation {perf_counter() - start:.3f} s")
    memory = compiled.memory_analysis()
    if memory is not None:
        print(f"Compiled temporary bytes {memory.temp_size_in_bytes}")
    jax.block_until_ready(compiled(*inputs))
    for i in range(args.steps):
        start = perf_counter()
        v, d, hist, info = jax.block_until_ready(compiled(*inputs))
        elapsed = perf_counter() - start
        if int(info["status"]) or not np.isfinite(np.asarray(v)).all():
            raise RuntimeError(f"Step {i + 1} failed: {info}")
        print(
            f"Step {i + 1} {elapsed:.4f} s, {int(info['iterations'])} iterations, "
            f"verified residual {float(info['verified_residual']):.3e}, "
            f"increment norm {np.linalg.norm(np.asarray(d)):.6e}"
        )
        inputs = v, d, hist
    for device in devices:
        stats = device.memory_stats()
        if stats is not None:
            print(f"{device} allocator peak bytes {stats.get('peak_bytes_in_use')}")
    if args.trace_dir:
        with jax.profiler.trace(str(args.trace_dir)):
            jax.block_until_ready(compiled(*inputs))
        print(f"Trace written under {args.trace_dir}")


if __name__ == "__main__":
    main()
