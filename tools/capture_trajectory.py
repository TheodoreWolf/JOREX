"""Pack complete, consecutive numbered HDF5 outputs from a JOREK run.

Example
    python tools/capture_trajectory.py run/ tests/data/trajectories/tearing_199/
The directory must include the input restart among the numbered files.
Use --final-only on long runs to retain every time and energy table but
only the last field snapshot. Keep every parallel flow and both species
temperatures when present. Use --neutrals for a nine-field Model 750
build with T and rhon. Ten-field runs include rhon automatically.
--shared-initial
verifies another fixture's complete HDF5 data and avoids a duplicate.
"""

import argparse
import shutil
from pathlib import Path

import f90nml
import h5py
import numpy as np


def _initial(path, output, shared, neutrals):
    with h5py.File(path) as src:
        first = int(src["index_now"][0])
        if shared:
            with h5py.File(shared) as other:
                if bool(other.attrs.get("jorex_neutrals", False)) != neutrals:
                    raise ValueError("Neutral layout disagrees with shared initial file")
                if set(src.keys()) != set(other.keys()) or any(
                    not np.array_equal(data[()], other[key][()]) for key, data in src.items()
                ):
                    raise ValueError("Initial restart does not match the shared data")
        else:
            # Keep JOREK-only fields as well, for independent Fortran replay.
            with h5py.File(output / "initial.h5", "x") as dest:
                if neutrals:
                    dest.attrs["jorex_neutrals"] = 1
                for key, data in src.items():
                    opts = {"compression": "gzip", "shuffle": True} if data.nbytes > 1024 else {}
                    dest.create_dataset(key, data=data[()], **opts)
    return first


def capture(run, output, *, shared_initial=None, final_only=False, neutrals=False):
    files = sorted(run.glob("jorek[0-9][0-9][0-9][0-9][0-9][0-9].h5"))
    if len(files) < 2:
        raise ValueError("Expected the initial state and at least one saved JOREK step")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("initial.h5", "input", "reference.npz")):
        raise FileExistsError(f"Refusing to overwrite an existing capture in {output}")
    with h5py.File(files[0]) as start:
        model = int(start["jorek_model"][0])
        count = len(start["values"])
        neutrals = (
            neutrals
            or bool(start.attrs.get("jorex_neutrals", False))
            or (model == 750 and count == 10)
        )
        if neutrals and (model != 750 or count not in (9, 10)):
            raise ValueError("Expected Model 750 with T or Ti/Te and rhon")
    first = _initial(files[0], output, shared_initial, neutrals)
    shutil.copyfile(run / "input", output / "input")
    settings = f90nml.read(run / "input")["in1"]
    clock = run / "RMP_start_time.dat"
    if settings.get("rmp_on") and clock.is_file():
        shutil.copyfile(clock, output / clock.name)
    for name, value in settings.items():
        if name.endswith("_file") and isinstance(value, str) and value.lower() != "none":
            if Path(value).name != value:
                raise ValueError("Use local profile files to make the input portable")
            shutil.copyfile(run / value, output / value)
    values, energies, times, parallel, temperatures = [], [], [], [], []
    neutral_density = []
    for index, path in enumerate(files[1:], first + 1):
        with h5py.File(path) as f:
            if int(f["index_now"][0]) != index or f["xtime"][-1] != f["t_now"][0]:
                raise ValueError(f"Inconsistent trajectory at {path}")
            if not final_only or path == files[-1]:
                values.append(f["values"][()].T)
            if int(f["jorek_model"][0]) != model or len(f["values"]) != count:
                raise ValueError("Field layout changed within the trajectory")
            if neutrals:
                neutral_density.append(f["values"][-1].T)
            if model == 401 or (model == 600 and len(f["values"]) == 8):
                temperatures.append(f["values"][[5, 7]].T)
            elif model == 750 and count - int(neutrals) == 9:
                temperatures.append(f["values"][[7, 8]].T)
            if model in (303, 401, 600):
                parallel.append(f["values"][6].T)
            times.append(f["xtime"][-1])
            energies.append(f["energies"][-1])
    fields = {"final_values": values[-1]} if final_only else {"values": values}
    if neutral_density:
        fields["neutral_density"] = neutral_density
    if temperatures:
        fields["temperatures"] = temperatures
    if parallel:
        fields["parallel_velocity"] = parallel
    np.savez_compressed(output / "reference.npz", energies=energies, times=times, **fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared-initial", type=Path)
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--neutrals", action="store_true")
    capture(**vars(parser.parse_args()))
