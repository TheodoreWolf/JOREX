"""Capture full Model 180 → 183 HDF5 runs. No JOREX solver code is used."""

import argparse
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "tests/data/stellarator"
REVISION = "638fdb26833e6369143ccdd49384cefa8d14027b"
CASES = {"initial": "model180.in", "transport": "model183.in", "ideal": "model183_ideal.in"}


def run(work, init, evolve):
    for case, namelist in CASES.items():
        directory = work / case
        directory.mkdir(parents=True)
        if case == "initial":
            binary = init
            shutil.copyfile(DATA / "helical.dat", directory / "gvec2jorek.dat")
        else:
            binary = evolve
            shutil.copyfile(work / "initial/jorek_restart.h5", directory / "jorek_restart.h5")
        with (DATA / namelist).open() as source, (directory / "run.log").open("w") as log:
            subprocess.run(
                ["mpirun", "-np", "1", binary.resolve()],
                cwd=directory,
                stdin=source,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def provenance(source, model180, model183):
    sha = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if sha != REVISION:
        raise ValueError(f"Expected JOREK {REVISION}")
    return {
        "sha": sha,
        "model180_sha256": hashlib.sha256(model180.read_bytes()).hexdigest(),
        "model183_sha256": hashlib.sha256(model183.read_bytes()).hexdigest(),
    }


def capture(work, metadata):
    digest = hashlib.sha256()
    for filename in ("helical.dat", *CASES.values()):
        digest.update((DATA / filename).read_bytes())
    arrays = {**metadata, "inputs_sha256": digest.hexdigest()}
    for case in CASES:
        directory = work / case
        log = (directory / "run.log").read_text()
        # The restart header retains model 180 even after evolution. Check the log.
        model = 180 if case == "initial" else 183
        if f"-DJOREK_MODEL={model} " not in log or re.search(r"ERROR RETURN|\bNaN\b", log):
            raise ValueError(f"Check the executable and solver output in {directory}")
        increments = []
        previous = arrays.get("initial")
        for i in [1] if model == 180 else [2, 3, 4]:
            with h5py.File(directory / f"jorek{i:06d}.h5") as h:
                for key, value in {
                    "n_tor": 3,
                    "n_coord_tor": 5,
                    "n_period": 5,
                    "n_plane": 12,
                    "F0": -2.4,
                }.items():
                    np.testing.assert_equal(h[key][()].item(), value)
                np.testing.assert_allclose(h["t_now"][()], 1 + (i - 1) * 0.001, rtol=1e-13)
                units = np.array([-2.4, 1, -2.4, 1, 1, 1, 1])
                values = h["values"][()].T / units
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid state in {directory}")
                if model == 180:
                    arrays["initial"] = values
                    arrays["chi"] = h["chi_correction"][()].T
                else:
                    increment = h["deltas"][()].T / units
                    np.testing.assert_allclose(previous + increment, values, rtol=1e-13, atol=1e-18)
                    increments.append(increment)
                    previous = values
        if increments:
            arrays[case] = np.stack(increments)
    np.savez_compressed(DATA / "model183_run.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="New directory for the three JOREK runs")
    parser.add_argument("source", type=Path, help="Pinned JOREK git checkout")
    parser.add_argument("model180", type=Path)
    parser.add_argument("model183", type=Path)
    args = parser.parse_args()
    metadata = provenance(args.source, args.model180, args.model183)
    run(args.work, args.model180, args.model183)
    capture(args.work, metadata)
