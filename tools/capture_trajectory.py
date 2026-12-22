"""Pack complete, consecutive numbered HDF5 outputs from a JOREK run.

Example
    python tools/capture_trajectory.py run/ tests/data/trajectories/tearing_199/
The directory must include the input restart among the numbered files.
Use --final-only on long runs to retain every time and energy table but
only the last field snapshot. Keep every parallel flow, species
temperatures, neutral density and impurity density when present. Pass
--neutrals and/or --impurities when capturing unmarked modular restarts
whose variable count is otherwise ambiguous (for example Model 600 with
T and rhon, or any unmarked run with rhoimp). --shared-initial verifies
another fixture's complete HDF5 data and layout metadata and avoids a
duplicate.
"""

import argparse
import shutil
from pathlib import Path

import f90nml
import h5py
import numpy as np

from jorex.core.layout import FieldLayout


def _resolve_layout(file, *, neutrals=None, impurities=None) -> FieldLayout:
    model = int(file["jorek_model"][0])
    count = len(file["values"])
    marker = file.attrs.get("jorex_neutrals")
    if neutrals is None:
        neutrals = bool(marker) if marker is not None else None
    elif not isinstance(neutrals, bool):
        raise TypeError("neutrals must be boolean")
    elif marker is not None and bool(marker) != neutrals:
        raise ValueError("Neutral layout disagrees with initial restart")
    marker = file.attrs.get("jorex_impurities")
    if impurities is None:
        impurities = bool(marker) if marker is not None else False
    elif not isinstance(impurities, bool):
        raise TypeError("impurities must be boolean")
    elif marker is not None and bool(marker) != impurities:
        raise ValueError("Impurity layout disagrees with initial restart")
    return FieldLayout.from_width(model, count, neutrals=neutrals, impurities=impurities)


def _initial(path, output, shared, layout: FieldLayout):
    with h5py.File(path) as src:
        first = int(src["index_now"][0])
        if shared:
            with h5py.File(shared) as other:
                other_layout = _resolve_layout(other)
                if other_layout != layout:
                    raise ValueError("Field layout disagrees with shared initial file")
                if set(src.keys()) != set(other.keys()) or any(
                    not np.array_equal(data[()], other[key][()]) for key, data in src.items()
                ):
                    raise ValueError("Initial restart does not match the shared data")
        else:
            # Keep JOREK-only fields as well, for independent Fortran replay.
            with h5py.File(output / "initial.h5", "x") as dest:
                dest.attrs["jorex_neutrals"] = int(layout.neutrals)
                dest.attrs["jorex_impurities"] = int(layout.impurities)
                for key, data in src.items():
                    opts = {"compression": "gzip", "shuffle": True} if data.nbytes > 1024 else {}
                    dest.create_dataset(key, data=data[()], **opts)
    return first


def capture(
    run,
    output,
    *,
    shared_initial=None,
    final_only=False,
    neutrals=None,
    impurities=None,
):
    files = sorted(run.glob("jorek[0-9][0-9][0-9][0-9][0-9][0-9].h5"))
    if len(files) < 2:
        raise ValueError("Expected the initial state and at least one saved JOREK step")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("initial.h5", "input", "reference.npz")):
        raise FileExistsError(f"Refusing to overwrite an existing capture in {output}")
    with h5py.File(files[0]) as start:
        layout = _resolve_layout(start, neutrals=neutrals, impurities=impurities)
    first = _initial(files[0], output, shared_initial, layout)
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
    neutral_density, impurity_density = [], []
    for index, path in enumerate(files[1:], first + 1):
        with h5py.File(path) as f:
            if int(f["index_now"][0]) != index or f["xtime"][-1] != f["t_now"][0]:
                raise ValueError(f"Inconsistent trajectory at {path}")
            if int(f["jorek_model"][0]) != layout.model or len(f["values"]) != layout.n_fields:
                raise ValueError("Field layout changed within the trajectory")
            for attr, expected in (
                ("jorex_neutrals", layout.neutrals),
                ("jorex_impurities", layout.impurities),
            ):
                if attr in f.attrs and bool(f.attrs[attr]) != expected:
                    raise ValueError("Field layout changed within the trajectory")
            raw = f["values"]
            if not final_only or path == files[-1]:
                values.append(raw[()].T)
            if layout.two_temperature:
                temperatures.append(raw[[layout.ti, layout.te]].T)
            if layout.vpar is not None:
                parallel.append(raw[layout.vpar].T)
            if layout.rhon is not None:
                neutral_density.append(raw[layout.rhon].T)
            if layout.rhoimp is not None:
                impurity_density.append(raw[layout.rhoimp].T)
            times.append(f["xtime"][-1])
            energies.append(f["energies"][-1])
    fields = {"final_values": values[-1]} if final_only else {"values": values}
    if neutral_density:
        fields["neutral_density"] = neutral_density
    if impurity_density:
        fields["impurity_density"] = impurity_density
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
    parser.add_argument("--neutrals", action="store_true", default=None)
    parser.add_argument("--impurities", action="store_true", default=None)
    capture(**vars(parser.parse_args()))
