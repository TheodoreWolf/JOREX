"""Measure single-step and accumulated errors against regenerated Fortran restarts."""

import argparse
import csv
import sys
from pathlib import Path

import jax
import numpy as np

from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD
from jorex.stepping.timestep import advance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output of regenerate.py")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    device = jax.devices()[0]
    if args.require_gpu and device.platform != "gpu":
        parser.error(f"Expected a GPU, got {device.device_kind}")
    print(f"JAX {jax.__version__} on {device.device_kind}", file=sys.stderr)
    files = [args.directory / "kink_begin" / f"jorek{i:06d}.h5" for i in range(22)]
    files.extend([args.directory / "kink_end.h5", args.directory / "kink_step23.h5"])
    previous = state = load_restart(files[0])
    physics = FullMHD(two_rank=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "step",
            "iterations",
            "values_max_abs",
            "deltas_max_abs",
            "local_values_max_abs",
            "local_deltas_max_abs",
            "worst_field",
            "harmonic",
        ]
    )
    for path in files[1:]:
        # Only the second solve may consume a later Fortran checkpoint as input.
        state, info = advance(state, physics=physics, batch_size=8)
        local = (
            state if state.index_now == 1 else advance(previous, physics=physics, batch_size=8)[0]
        )
        previous = load_restart(path)
        propagated, isolated = (
            compare_step(x, previous, atol=np.finfo(float).max) for x in (state, local)
        )
        diff = np.abs(state.values - previous.values)
        _, harmonic, _, field = np.unravel_index(np.argmax(diff), diff.shape)
        writer.writerow(
            [
                state.index_now,
                info.iterations,
                propagated["values"],
                propagated["deltas"],
                isolated["values"],
                isolated["deltas"],
                state.fields[field],
                harmonic,
            ]
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
