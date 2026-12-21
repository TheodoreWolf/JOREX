"""Run the Model 199 and CARIDDI_wall_curr executables and retain small observables."""

import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from generate import setup


def capture(folder, start=1):
    """Read signed histories, edge traces and final Cartesian VTK cell vectors."""
    histories = {key: [] for key in ("wall_curr", "dwall_curr", "I_coils", "old_dpsibnd_vec")}
    traces = []
    changes = []
    data = Path(__file__).resolve().parents[1]
    with h5py.File(data / "trajectories/direct_199/initial.h5") as file:
        initial = file["values"][:].T
    for step in range(start, 5):
        with h5py.File(folder / f"jorek{step:06d}.h5") as file:
            if file["index_now"][0] != step or file["resistive_wall"][0] != b"T":
                raise ValueError(f"Expected coupled step {step} in {folder}")
            for key, samples in histories.items():
                samples.append(
                    file[key][:] if key != "I_coils" or file["n_coils"][0] else np.empty(0)
                )
            values = file["values"][:].T
            traces.append(values[file["boundary"][:] != 0, :3][:, :, [0, 2]][..., [0, 2]])
            changes.append(np.linalg.norm((values - initial).reshape(-1, 6), axis=0))
            if step == 4:
                for key in ("xtime", "energies", "Ip_tot_t", "Wmag_tot_t"):
                    histories[key] = file[key][start - 1 :]
                for key in ("pf_coil_curr", "diag_coil_curr", "rmp_coil_curr"):
                    # This diagnostic stays zero in CARIDDI_mode even for driven coils.
                    if key in file:
                        np.testing.assert_array_equal(file[key][:], 0.0)
    vtk = (folder / "CARIDDI_all.vtk").read_bytes()
    vectors = np.frombuffer(vtk.split(b"VECTORS J float\n")[1], dtype=">f4").reshape(2, 3)
    return dict(histories, boundary=traces, changes=changes, vectors=vectors)


def run(folder, model, converter):
    with (folder / "input").open() as inputs, (folder / "jorek.log").open("w") as log:
        subprocess.run([model], cwd=folder, stdin=inputs, stdout=log, check=True)
    with (folder / "convert.log").open("w") as log:
        subprocess.run([converter], cwd=folder, stdout=log, check=True)


if __name__ == "__main__":
    root, model, converter = (Path(arg).resolve() for arg in sys.argv[1:])
    cases = {"drive": (6, 1, "true"), "reverse": (4, -1, "false"), "off": (6, 0, "true")}
    cases["n1"] = (6, 1, "false", "n1")
    results = {}
    for case, args in cases.items():
        folder = root / case
        setup(folder, *args)
        run(folder, model, converter)
        results[case] = capture(folder)
    folder = root / "passive"
    setup(folder, 6, 1, "false", "passive")
    run(folder, model, converter)
    for key, values in capture(folder).items():
        if key != "I_coils":
            np.testing.assert_allclose(values, results["off"][key], rtol=1e-10, atol=1e-15)
    # A new JOREK process anchors both ramps to the step-two source currents.
    folder = root / "resume"
    setup(folder, *cases["drive"])
    shutil.copyfile(root / "drive/jorek000002.h5", folder / "jorek_restart.h5")
    path = folder / "input"
    text = path.read_text().replace("tstep_n = 10., 15.", "tstep_n = 15.")
    path.write_text(text.replace("nstep_n = 2, 2", "nstep_n = 2"))
    run(folder, model, converter)
    results["resume"] = capture(folder, start=3)
    # Change only the header version and full vs partial inverse read.
    # In particular v4 with positive sources controls for the negative run.
    for version in (3, 4, 5):
        folder = root / f"v{version}"
        setup(folder, version, 1, "false")
        run(folder, model, converter)
        for key, values in capture(folder).items():
            np.testing.assert_allclose(values, results["drive"][key], rtol=1e-10, atol=1e-15)
    packed = {f"{case}_{key}": v for case, data in results.items() for key, v in data.items()}
    np.savez_compressed(root / "reference.npz", **packed)
