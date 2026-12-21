"""Pack four numbered one-rank JOREK restarts for both runs in docs/vacuum.md."""

import sys
from pathlib import Path

import h5py
import numpy as np


def capture(folder):
    records = {key: [] for key in ("wall_curr", "dwall_curr", "I_coils", "old_dpsibnd_vec")}
    boundary = []
    for step in range(1, 5):
        with h5py.File(folder / f"jorek{step:06d}.h5") as file:
            if file["index_now"][0] != step or file["resistive_wall"][0] != b"T":
                raise ValueError(f"Expected resistive-wall step {step}")
            for key, history in records.items():
                history.append(file[key][:])
            values = file["values"][:].T
            boundary.append(values[file["boundary"][:] != 0, :3][:, :, [0, 2]][..., [0, 2]])
            if step == 4:
                for key in ("energies", "xtime", "Ip_tot_t", "Wmag_tot_t", "pf_coil_curr"):
                    records[key] = file[key][:]
    return dict(records, boundary=boundary, final_values=values)


if __name__ == "__main__":
    ramp, steady, destination = map(Path, sys.argv[1:])
    data = capture(ramp)
    data.update({f"steady_{key}": value for key, value in capture(steady).items()})
    np.savez_compressed(destination, **data)
