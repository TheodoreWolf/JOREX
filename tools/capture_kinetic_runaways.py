"""Pack the paired pinned kinetic_main and jorek_model600 runs in docs/kinetic_runaways.md."""

import argparse
from pathlib import Path

import h5py
import numpy as np


def capture(driven, control, output):
    positions, momenta, moments, response, energies = [], [], [], [], []
    for i in range(1, 4):
        path = f"jorek{i:06}.h5"
        with (
            h5py.File(driven / path) as on,
            h5py.File(control / path) as off,
            h5py.File(driven / f"part_restart_{i:06}.h5") as markers,
        ):
            # kinetic_main records the fluid clock one dt ahead of the particle
            # clock. These runs are autonomous. Compare equal numbers of pushes.
            if (
                on["index_now"][0] != i
                or off["index_now"][0] != i
                or on["tstep"][0] != off["tstep"][0]
                or not np.isclose(on["t_now"][0], off["t_now"][0] + off["tstep"][0])
            ):
                raise ValueError(f"Unexpected step at {path}")
            group = markers["groups/REs"]
            if not np.all(group["i_elm"][:] > 0):
                raise ValueError("Expected all markers to remain confined")
            positions.append(group["x"][:])
            momenta.append(group["v"][:])
            # Coupling log assigns 1,2,3. Include derivative DOFs on every fifth node.
            moments.append(on["aux_values"][:3, :, :, ::5].transpose(0, 3, 2, 1))
            delta = on["values"][[0, 1, 5], 0] - off["values"][[0, 1, 5], 0]
            response.append(delta.T)
            e = on["energies"][-1]
            energies.append(np.column_stack((e[:, 0], e[:, 1::2] + e[:, 2::2])))
    with output.open("xb") as file:
        np.savez_compressed(
            file, x=positions, p=momenta, moments=moments, response=response, energies=energies
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driven", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    capture(**vars(parser.parse_args()))
