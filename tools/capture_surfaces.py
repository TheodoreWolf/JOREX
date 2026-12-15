"""Capture JOREK postprocessor diagnostics at the last step of a reference run."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import f90nml
import h5py
import numpy as np


def capture(run, output, postprocessor):
    """Run an unmodified, matching jorek2_postproc in an isolated directory."""
    if output.exists():
        raise FileExistsError(output)
    last = max(run.glob("jorek[0-9][0-9][0-9][0-9][0-9][0-9].h5"))
    with h5py.File(last) as f:
        step = int(f["index_now"][0])
        model = int(f["jorek_model"][0])
    split = model == 401
    commands = f"""namelist input
jorek-units
set surfaces 51
set deltaphi 0.035
set nmaxsteps 14000
set nsmallsteps 6
set rad_range_min 0.02
set rad_range_max 0.98
for step {step} do
 qprofile
 expressions Psi_N rho {"T_i T_e" if split else "T"}
 mark_coords 1
 average
done
quit
"""
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        files = [run / "input", last]
        for key, value in f90nml.read(run / "input")["in1"].items():
            if key.endswith("_file") and isinstance(value, str) and value.strip():
                path = Path(value.strip())
                if path.name != str(path):
                    raise ValueError("Capture uses profile files from the run directory")
                files.append(run / path)
        for path in files:
            shutil.copyfile(path, dest / path.name)
        proc = subprocess.run(
            [postprocessor.resolve()],
            cwd=dest,
            input=commands,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        base = dest / "postproc"
        qpath = base / f"qprofile_s{step:06d}.dat"
        avgpath = base / f"exprs_averaged_s{step:06d}.dat"
        if proc.returncode or not qpath.exists() or not avgpath.exists():
            raise RuntimeError(f"JOREK postprocessing failed\n{proc.stdout[-1600:]}")
        profile = np.loadtxt(qpath)
        avg = np.loadtxt(avgpath)
    if (
        profile.shape != (49, 2)
        or avg.shape != (51, 4 if split else 3)
        or not np.isfinite(profile).all()
        or not np.isfinite(avg).all()
    ):
        raise ValueError("Expected 49 interior q samples and 51 finite surface averages")
    # Psi_N is itself an averaged expression, not the radial coordinate
    # used by trace_fieldlines. The coordinate is uniform in its requested range.
    names = ["rho", "Ti", "Te"] if split else ["rho", "T"]
    fields = {name: avg[:, i] for i, name in enumerate(names, 1)}
    with output.open("xb") as dest:
        np.savez_compressed(
            dest,
            step=step,
            q_levels=profile[:, 0],
            q=profile[:, 1],
            levels=np.linspace(0.02, 0.98, len(avg)),
            **fields,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("postprocessor", type=Path)
    capture(**vars(parser.parse_args()))
