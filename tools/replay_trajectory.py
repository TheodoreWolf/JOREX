"""Re-run a captured trajectory with an independently built JOREK executable.

    python tools/replay_trajectory.py tests/data/trajectories/wave_303 /tmp/replay \
        -- mpirun -np 3 /absolute/path/to/jorek_model303

The output directory must be new. A restart capture can use --initial PATH
before the two positional arguments to select a shared initial HDF5 file.
Pass --resume PATH to start part way through a fixture with a JOREX-produced
JOREK restart. The step schedule is shortened and checked against the capture.
The command is run without a shell in the new directory. Keep the full output
there so the fields, logs and diagnostics are available for inspection.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import f90nml
import h5py
import numpy as np


def modal(energies):
    return np.concatenate((energies[..., :1], energies[..., 1::2] + energies[..., 2::2]), axis=-1)


def _continue_schedule(nml, count):
    """Consume the first count updates, preserving all remaining block sizes."""
    settings = nml["in1"]
    counts = np.atleast_1d(settings.get("nstep_n", 0)).astype(int).tolist()
    lengths = np.atleast_1d(settings.get("tstep_n", 1.0)).astype(float).tolist()
    if not sum(counts):
        counts = [int(settings.pop("nstep", 0))]
        lengths = [float(settings.pop("tstep", 1.0))]
    remaining = []
    for i, steps in enumerate(counts):
        used = min(steps, count)
        count -= used
        if steps > used:
            remaining.append((steps - used, lengths[i] if i < len(lengths) else 1.0))
    if not remaining or count:
        raise ValueError("No steps left after the supplied restart")
    settings["restart"] = True
    settings["nstep_n"], settings["tstep_n"] = map(list, zip(*remaining, strict=True))


def replay(fixture, output, command, *, initial=None, resume=None, rtol=1.0e-3):
    if not command:
        raise ValueError("Supply a JOREK launch command after --")
    if not 0 < rtol < 1:
        raise ValueError("rtol must be between zero and one")
    start = initial or fixture / "initial.h5"
    nml = f90nml.read(fixture / "input")
    with h5py.File(start) as h:
        first = int(h["index_now"][0])
        model = int(h["jorek_model"][0])
    offset = 0
    if resume is not None:
        with h5py.File(resume) as h, np.load(fixture / "reference.npz") as ref:
            offset = int(h["index_now"][0]) - first
            if int(h["jorek_model"][0]) != model or not 0 < offset < len(ref["times"]):
                raise ValueError("Expected an intermediate JOREK restart from this fixture")
            if "xtime" not in h or "energies" not in h:
                raise ValueError("Use --output-format jorek to create a resumable trajectory")
            np.testing.assert_allclose(
                h["xtime"][first:], ref["times"][:offset], rtol=1e-12, atol=0
            )
            np.testing.assert_allclose(
                modal(h["energies"][first:]),
                modal(ref["energies"][:offset]),
                rtol=rtol,
                atol=0,
                equal_nan=False,
            )
        _continue_schedule(nml, offset)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in nml["in1"].items():
        if name.endswith("_file") and isinstance(value, str) and value.lower() != "none":
            if Path(value).name != value:
                raise ValueError("Expected a local profile in the trajectory directory")
            shutil.copyfile(fixture / value, output / value)
    clock = fixture / "RMP_start_time.dat"
    if nml["in1"].get("rmp_on"):
        if clock.is_file():
            shutil.copyfile(clock, output / clock.name)
        elif resume is not None:
            with h5py.File(start) as h:
                (output / clock.name).write_text(f"{float(h['t_now'][0]):.17g}\n")
    if resume is not None:
        nml.write(output / "input")
    else:
        shutil.copyfile(fixture / "input", output / "input")
    if nml["in1"].get("restart", False):
        shutil.copyfile(resume or start, output / "jorek_restart.h5")
    with (output / "input").open("rb") as src, (output / "jorek.log").open("wb") as log:
        subprocess.run(
            command, check=True, cwd=output, stdin=src, stdout=log, stderr=subprocess.STDOUT
        )
    energies = []
    with np.load(fixture / "reference.npz") as ref:
        for i, time in enumerate(ref["times"][offset:], offset):
            index = first + 1 + i
            with h5py.File(output / f"jorek{index:06}.h5") as h:
                if int(h["index_now"][0]) != index or int(h["jorek_model"][0]) != model:
                    raise ValueError(f"Unexpected JOREK model or index at {index}")
                np.testing.assert_allclose(h["t_now"][0], time, rtol=1e-12, atol=0)
                energies.append(h["energies"][-1])
                if "temperatures" in ref:
                    columns = [7, 8] if model == 750 else [5, 7]
                    check_field(h["values"][columns].T, ref["temperatures"][i], rtol)
                if "neutral_density" in ref:
                    check_field(h["values"][-1].T, ref["neutral_density"][i], rtol)
                if "parallel_velocity" in ref:
                    check_field(h["values"][6].T, ref["parallel_velocity"][i], rtol)
                if "values" in ref:
                    check_field(h["values"][()].T, ref["values"][i], rtol)
                elif i == len(ref["times"]) - 1:
                    check_field(h["values"][()].T, ref["final_values"], rtol)
        actual, expected = modal(np.asarray(energies)), modal(ref["energies"][offset:])
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0, equal_nan=False)
        relative = np.zeros_like(expected)
        np.divide(abs(actual - expected), abs(expected), out=relative, where=expected != 0)
        print(
            f"{fixture.name}  {len(actual)} steps  max relative modal energy error {relative.max():.3g}"
        )


def check_field(actual, expected, rtol):
    # Keep the large mean field from obscuring a missing perturbation.
    for x, y in ((actual[:, :1], expected[:, :1]), (actual[:, 1:], expected[:, 1:])):
        if not np.linalg.norm(x - y) <= rtol * np.linalg.norm(y):
            raise AssertionError("Replay field differs from the captured coefficients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--resume", type=Path, help="Continue from an intermediate JOREK file")
    parser.add_argument("--rtol", type=float, default=1.0e-3)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    replay(**vars(parser.parse_args()))
