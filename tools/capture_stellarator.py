"""Generate Model 183 references with the pinned JOREK semianalytical expressions."""

import argparse
import ctypes
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from jorex.core.fourier import Spectrum
from jorex.io.gvec import read_gvec
from jorex.models.model183 import StellaratorPhysics
from jorex.stepping.stellarator import Stellarator

DATA = Path(__file__).resolve().parents[1] / "tests/data/stellarator"
REVISION = "638fdb26833e6369143ccdd49384cefa8d14027b"


def import_reference(jorek, tmp):
    driver = Path(__file__).resolve().with_name("gvec_driver.f90")
    binary = Path(tmp) / "import"
    subprocess.run(
        [
            "gfortran",
            "-cpp",
            "-ffree-line-length-none",
            "-fdefault-real-8",
            "-fdefault-double-8",
            "-DJOREK_MODEL=180",
            "-I",
            jorek / "communication",
            driver,
            "-o",
            binary,
        ],
        cwd=tmp,
        check=True,
    )
    subprocess.run([binary, DATA / "helical.dat"], cwd=tmp, check=True)
    with (Path(tmp) / "gvec.bin").open("rb") as stream:
        nodes = np.fromfile(
            stream,
            dtype=[
                ("x", "f8", (2, 4, 5)),
                ("pressure", "f8", 4),
                ("s", "f8", 4),
                ("magnetic", "f8", (3, 4, 5)),
                ("current", "f8", (3, 4, 5)),
                ("index", "i4", 4),
                ("boundary", "i4"),
            ],
            count=24,
        )
        elements = np.fromfile(stream, dtype=[("vertex", "i4", 4), ("size", "f8", (4, 4))])
    return {"nodes": nodes, "elements": elements}


def compile_driver(jorek, tmp):
    driver = Path(__file__).resolve().with_name("stellarator_driver.f90")
    flags = [
        "gfortran",
        "-O2",
        "-cpp",
        "-fPIC",
        "-ffree-line-length-none",
        "-fdefault-real-8",
        "-fdefault-double-8",
        "-DJOREK_MODEL=183",
        "-DWITH_Vpar=1",
    ]
    subprocess.run(
        [
            *flags,
            "-c",
            driver,
            jorek / "models/mod_semianalytical.f90",
            jorek / "models/model183/mod_equations.f90",
        ],
        cwd=tmp,
        check=True,
    )
    path = Path(tmp) / "driver.so"
    subprocess.run(
        [*flags, "-shared", "-DDRIVER", driver, *Path(tmp).glob("*.o"), "-o", path],
        cwd=tmp,
        check=True,
    )
    evaluate = ctypes.CDLL(str(path)).system183
    evaluate.restype = None
    evaluate.argtypes = [ctypes.c_int] + [
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ] * 8

    def system(q, prev, vac, grad, eq, physics, dt, theta, zeta):
        mat = np.empty((len(q), 5, 7, 5, 7))
        rhs = np.empty_like(q)
        args = [np.ascontiguousarray(a, dtype=float) for a in (q, prev, vac, grad, eq)]
        evaluate(len(q), *args, np.array([*physics, dt, theta, zeta]), mat, rhs)
        return mat, rhs

    return system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jorek", type=Path)
    path = parser.parse_args().jorek.resolve()
    sha = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if sha != REVISION:
        raise ValueError("Expected JOREK " + REVISION)
    gvec = read_gvec(DATA / "helical.dat")
    sim = Stellarator(gvec, spectrum=Spectrum(3, 5), n_plane=9, f0=-2.4)
    dt = (0.001, 0.0012, 0.0008)
    physics = StellaratorPhysics(
        5 / 3, 1e-5, 8e-6, 2e-6, 1e-6, 2e-5, 1e-5, 1e-3, 3e-6, 1e-5, 1e-11, 2e-12, 1e-12, 2e-12
    )
    result = {"sha": sha, "dt": dt, "physics": physics, "initial": sim.initial.values}
    with tempfile.TemporaryDirectory() as tmp:
        result.update(import_reference(path, tmp))
        system = compile_driver(path, tmp)
        # One general state activates even the terms initially zero in the run.
        rng = np.random.default_rng(183)
        args = [rng.normal(size=s) for s in ((2, 5, 7), (2, 5, 7), (2, 3), (2, 3), (2, 5, 2))]
        params = StellaratorPhysics(*np.linspace(1.9, 0.2, 14))
        a, b = system(*args, params, 0.07, 0.63, 0.41)
        result.update(matrix=a, rhs=b)
        with patch("jorex.stepping.stellarator.point_systems", system):
            for name, p in (("transport", physics), ("ideal", StellaratorPhysics())):
                state = sim.initial
                history = []
                for step in dt:
                    state = sim.step(state, step, p, gear=True)
                    history.append(state.deltas)
                result[name] = np.stack(history)
    np.savez_compressed(DATA / "model183.npz", **result)


if __name__ == "__main__":
    main()
