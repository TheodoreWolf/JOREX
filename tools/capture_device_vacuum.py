"""Rebuild the device vacuum comparison with pinned JOREK and gfortran."""

import argparse
import hashlib
import io
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import f90nml
import numpy as np

from jorex.physics.pf_coils import read_pf_coils

HERE = Path(__file__).resolve().parents[1] / "tests/data/device_vacuum"
CASES = {
    "nstx": ("freebound_equil_NSTX_db_Xp_grid", "coils_CF.txt"),
    "aug": ("freebound_equil_aug", "polcoils_cliste"),
    "iter": ("freebound_vde_iter_199", "polcoils_iter"),
}


def compile_probe(root, build):
    for record in (HERE / "pinned.sha256").read_text().splitlines():
        digest, name = record.split()
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from JOREK 638fdb26")
    source = (root / "models/mod_plasma_response.f90").read_text()
    # Keep upstream types and procedure bodies intact, including the Zhang/Jin
    # copyright notice. Only the surrounding modules and driver are local.
    harness = """
module mod_parameters
  integer :: n_order=3, n_degrees=4
end module
module vacuum
  type :: pf_coil
    real*8 :: current
  end type
  type(pf_coil), allocatable :: pf_coils(:)
end module
module response
  use constants
  implicit none
"""
    harness += source[source.index("  type :: t_pol_coil") : source.index("  contains")]
    harness += "\ncontains\n"
    for name in (
        "Greens_functions",
        "comelp",
        "read_coils",
        "destruct_coils",
        "psi_coils",
        "B_coil_unit",
    ):
        match = re.search(
            rf"^  (?:pure )?subroutine {name}\s*\(.*?^  end +subroutine {name}\b",
            source,
            re.MULTILINE | re.DOTALL,
        )
        if not match:
            raise ValueError(f"Missing JOREK routine {name}")
        harness += match[0] + "\n"
    (build / "response.f90").write_text(harness + "end module\n")
    (build / "version.h").touch()
    exe = build / "probe"
    subprocess.run(
        [
            "gfortran",
            "-O2",
            "-cpp",
            "-I.",
            "-ffree-line-length-none",
            "-fcheck=bounds",
            root / "models/constants.f90",
            "response.f90",
            root / "elements/gauss.f90",
            root / "elements/mod_basisfunctions.f90",
            HERE / "probe.f90",
            "-o",
            exe,
        ],
        cwd=build,
        check=True,
    )
    return exe


def capture(exe, case, coil_file):
    info = case / "EXTRA_INFO"
    boundary = info / "boundary.txt"
    ne, nn = map(int, boundary.read_text().splitlines()[0].split())
    edges = np.loadtxt(boundary, skiprows=1, max_rows=ne)
    xy = np.full((nn, 4), np.nan)
    for endpoint, col in ((1, 3), (2, 9)):
        xy[edges[:, endpoint].astype(int) - 1] = edges[:, col : col + 4]
    if not np.isfinite(xy).all():
        raise ValueError("Missing boundary point")

    coils = read_pf_coils(info / coil_file)
    config = f90nml.read(case / "input")["in1"]
    base = np.array([c["current"] for c in config["pf_coils"]])
    perturb = np.array([c.get("pert", 0.0) for c in config["pf_coils"]])
    currents = np.array([base, base + perturb, base - perturb] if perturb.any() else [base])
    if len(coils) != len(base):
        raise ValueError("Coil count mismatch")
    stdin = io.StringIO()
    print(len(currents), config["r_geo"], config["z_geo"], file=stdin)
    np.savetxt(stdin, currents)
    result = subprocess.run(
        [exe, info / coil_file, boundary],
        input=stdin.getvalue(),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    raw = np.fromstring(result.stdout, sep=" ")
    n = (len(coils) + len(currents)) * nn * 3
    fields = raw[:n].reshape(-1, nn, 3)
    extra = {}
    if perturb.any():
        if not (
            np.array_equal(edges[:, 1], np.arange(1, nn + 1))
            and np.array_equal(edges[:, 2], np.roll(edges[:, 1], -1))
            and (edges[:, [7, 8, 13, 14]] == [1, 1, 1, -1]).all()
        ):
            raise ValueError("Expected consecutively oriented ITER cubic boundary")
        extra["ring"] = raw[n : n + 3 * nn].reshape(nn, 3)
        extra["loads"] = raw[n + 3 * nn :].reshape(len(currents) + 1, nn * 2)
    return dict(
        xy=xy,
        names=list(coils),
        counts=list(map(len, coils.values())),
        filaments=np.concatenate(list(coils.values())),
        currents=currents,
        unit=fields[: len(coils)].transpose(1, 2, 0),
        combined=fields[len(coils) :],
        **extra,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jorek", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = args.jorek.resolve()
    with TemporaryDirectory() as folder:
        exe = compile_probe(root, Path(folder))
        for name, (case, coil_file) in CASES.items():
            data = capture(exe, root / "reg_tests/testcases" / case, coil_file)
            args.destination.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.destination / f"{name}.npz", **data)


if __name__ == "__main__":
    main()
