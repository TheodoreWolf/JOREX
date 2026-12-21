"""Pack the three fresh Model 199 runs documented in docs/free-equilibrium.md."""

import sys
from pathlib import Path

import h5py
import numpy as np


def capture(root):
    records = {}
    for name in ("on", "off", "feedback"):
        case = root / name
        if "Free boundary equilibrium converged:" not in (case / "log").read_text():
            raise ValueError(f"{name} did not converge")
        # equilibrium.f90 writes iteration, integral_current, Raxis, Zaxis,
        # flux span. The last line repeats the iteration with psi_bnd reset.
        log = np.loadtxt(case / "fort.10")
        records[name + "_current"] = log[-1, 1]
        records[name + "_axis"] = log[-1, 2:4]
        records[name + "_width"] = log[-2, 4]
        with h5py.File(case / "jorek000000.h5") as f:
            if f["index_now"][0] != 0 or f["freeboundary"][0] != b"T":
                raise ValueError("Expected a fresh free-boundary restart")
            values = f["values"][:].T
            records[name + "_mean"] = values[:, 0]
            if name == "on":
                records["seed"] = values[:, 1]
                records["last_u_delta"] = f["deltas"][:].T[:, -1, :, 1]
                records["x"] = f["x"][:].T[:, 0]
            for key in ("wall_curr", "I_coils", "current_FB_fact"):
                records[name + "_" + key] = f[key][:]
            for key in ("dwall_curr", "old_dpsibnd_vec"):
                if np.any(f[key][:]):
                    raise ValueError(f"Unexpected initial history {key}")

    for step in range(1, 4):
        with h5py.File(root / "on" / f"jorek{step:06d}.h5") as f:
            if f["index_now"][0] != step:
                raise ValueError(f"Expected step {step}")
            for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec", "I_coils"):
                records.setdefault(key, []).append(f[key][:])
            values = f["values"][:].T
            trace = values[f["boundary"][:] != 0, :3][:, :, [0, 2]][..., [0, 2]]
            records.setdefault("boundary", []).append(trace)
            if step == 3:
                for key in (
                    "xtime",
                    "psi_axis_t",
                    "psi_bnd_t",
                    "R_bnd_t",
                    "Z_bnd_t",
                    "Ip_tot_t",
                    "Wmag_tot_t",
                    "pf_coil_curr",
                    "energies",
                ):
                    records[key] = f[key][:]
    return records


if __name__ == "__main__":
    runs, output = map(Path, sys.argv[1:])
    np.savez_compressed(output, **capture(runs))
