"""Time one compiled rollout per initial condition and one vmapped rollout.

    python tools/benchmark_rollout.py tests/data/trajectories/exchange_750

Use a directory containing initial.h5 and input, or supply --namelist to
override the input file. All runs share the mesh, physics and step schedule.
"""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import numpy as np

from jorex import load_namelist, load_restart, prepare_stepper


def measure(fn, inputs, repeats):
    """Compile once, warm up, then time only synchronized device execution."""
    start = perf_counter()
    run = jax.jit(fn).lower(*inputs[0]).compile()
    compilation = perf_counter() - start
    jax.block_until_ready(run(*inputs[0]))
    times = []
    for _ in range(repeats):
        outputs = []
        start = perf_counter()
        for pair in inputs:
            outputs.append(jax.block_until_ready(run(*pair)))
        times.append(perf_counter() - start)
        if any(np.any(np.asarray(result[-1]["status"])) for result in outputs):
            raise RuntimeError("At least one linear solve failed")
    print(f"  compile {compilation:.3f} s, trials {[round(t, 4) for t in times]} s")
    history = [np.asarray(result[2]) for result in outputs]
    if not all(np.isfinite(h).all() for h in history):
        raise RuntimeError("Non-finite trajectory")
    return median(times), history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--namelist", type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Elements per assembly chunk")
    parser.add_argument("--scales", type=float, nargs="+", default=(1.0, 1.1))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or not np.isfinite(args.scales).all():
        parser.error("Expected positive repeats and finite perturbation scales")

    state = load_restart(args.case / "initial.h5")
    cfg = load_namelist(args.namelist or args.case / "input", state)
    stepper = prepare_stepper(
        state,
        batch_size=args.batch_size,
        iter_precon=cfg.iter_precon,
        max_steps_no_update=cfg.max_steps_no_update,
        **cfg.solver_options,
    )
    steps = len(cfg.timesteps)

    def rollout(values, deltas):
        return stepper.rollout(
            values,
            deltas,
            steps=steps,
            dt=cfg.timesteps,
            restart_history=cfg.restart,
            return_stats=True,
        )

    # Scale only the non-axisymmetric harmonics, including Gear history.
    def ensemble(x):
        cases = np.repeat(x[None], len(args.scales), axis=0)
        cases[:, :, 1:] *= np.asarray(args.scales)[:, None, None, None, None]
        return jax.block_until_ready(jax.device_put(cases))

    v, d = ensemble(state.values), ensemble(state.deltas)
    pairs = jax.block_until_ready(list(zip(v, d, strict=True)))
    print(f"{v.device.device_kind}, {len(pairs)} trajectories, {steps} steps each")
    print("Sequential JIT")
    serial_s, histories = measure(rollout, pairs, args.repeats)
    print("JIT + vmap")
    batch_s, (batched,) = measure(jax.vmap(rollout), [(v, d)], args.repeats)
    error = max(np.max(np.abs(a - b)) for a, b in zip(histories, batched, strict=True))
    print(f"Median time {serial_s:.4f} s sequential, {batch_s:.4f} s batched")
    print(f"Throughput {serial_s / batch_s:.3f}x, max absolute coefficient difference {error:.3g}")


if __name__ == "__main__":
    main()
