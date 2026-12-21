"""Construct a small algebraic CARIDDI-format test case for pinned JOREK."""

import shutil
import struct
import sys
from pathlib import Path

import numpy as np


def response(path, version=6, layout="mixed"):
    """Synthetic operators for eight nodes. No CARIDDI or STARWALL run is implied."""
    wall = 7
    slots = [3, 2] if layout == "n1" else [1, 3, 2]
    # ncoil, column of the first coil, PF/RMP/diagnostic counts and RMP offset.
    coils, first, pf, rmp, diag, rmp_start = {
        "mixed": (4, 3, 2, 1, 1, 2),
        "passive": (0, 1, 0, 0, 0, 2),
        "n1": (1, 4, 0, 1, 0, 1),
    }[layout]
    width = 2 * 8 * len(slots)
    # Distinct row and column dependence to catch axis and offset errors.
    i, j = np.indices((width, width))
    ee = -0.043 * np.eye(width) + 0.0006 * np.cos((i + 3) * (j + 1))
    i, k = np.indices((width, wall))
    ey = 0.058 * np.sin((i + 1) * (k + 1) / 3)
    ey[::6, 4] += 0.17
    ye = 0.012 * np.cos((i + 2) * (k + 3) / 5).T
    i, j = np.indices((wall, wall))
    inverse = np.eye(wall) + 0.16 * np.sin(3 * i - 2 * j + 1)

    with path.open("wb") as file:

        def integer(key, value):
            file.write(struct.pack("<12s24si", b"#@intparam  ", key.encode().ljust(24), value))

        def array(key, values, kind="float"):
            a = np.asarray(values, dtype="<i4" if kind == "int" else "<f8")
            file.write(
                struct.pack(
                    "<12s24si24sii",
                    b"#@array     ",
                    key.encode().ljust(24),
                    a.ndim,
                    kind.encode().ljust(24),
                    len(a),
                    a.shape[1] if a.ndim == 2 else 0,
                )
            )
            file.write(a.tobytes(order="F"))

        file.write(struct.pack("<id", 42, 42.0) + b"JOREX synthetic CARIDDI test".ljust(512))
        integer("file_version", version)
        integer("n_bnd", 8)
        integer("nd_bez", width)
        if version >= 5:
            integer("nv", 16)
            integer("n_points", 12)
        integer("ncoil", coils)
        integer("npot_w", 0)
        integer("n_w", wall)
        integer("ntri_w", 0)
        integer("n_tor", len(slots))
        array("i_tor", slots, "int")
        integer("n_pol_coils", pf)
        integer("n_rmp_coils", rmp)
        integer("n_voltage_coils", 0)
        integer("n_diag_coils", diag)
        integer("ind_start_coils", first)
        integer("ind_start_pol_coils", 3)
        integer("ind_start_rmp_coils", rmp_start)
        integer("ind_start_voltage_coils", 5)
        integer("ind_start_diag_coils", 1)
        array("eta_thin_w", [0.022])
        array("yy", [0.0, 1.1, 0.29, 1.89, 2.3, 0.76, 0.43])
        array("ye", ye)
        array("ey", ey)
        array("ee", ee)
        array("s_ww_inv", inverse)

    return np.linalg.inv(inverse)


def structure(folder, transform):
    """Two test hexahedra with different numbers of local current degrees."""
    (folder / "S_mat.bin").write_bytes(transform.astype("<f8").tobytes(order="F"))
    xyz = np.indices((3, 2, 2)).reshape(3, -1).T + [10, 0, 0]
    np.savetxt(folder / "x.dat", xyz, fmt="%d")
    np.savetxt(folder / "ix.dat", [list(range(i, i + 8)) + [1] for i in (1, 5)], fmt="%d")
    (folder / "ndofel.dat").write_text("           3\n           2\n")
    (folder / "iglobdof.dat").write_text("1 1 7\n1 2 1\n1 3 4\n2 1 6\n2 2 7\n")
    (folder / "gmat.dat").write_text(
        "1 1 0.2 0.3 -0.7\n1 2 -1 0 1\n1 3 0 -0.6 0.5\n2 1 1 -1 0.8\n2 2 -0.4 0 0\n"
    )


def setup(folder, version, sign, minimal, layout="mixed"):
    data = Path(__file__).resolve().parents[1]
    folder.mkdir()
    shutil.copyfile(data / "trajectories/direct_199/initial.h5", folder / "jorek_restart.h5")
    text = (data / "vacuum_199/input").read_text()
    text = (
        text[: text.index(" vacuum_min")]
        + f""" CARIDDI_mode = .true.
 vacuum_min = .{minimal}.
 wall_resistivity_fact = 1.3
 time_evol_scheme = "Gears"
 pf_coils(1)%current = {sign * 93000}.
 pf_coils(1)%pert = {sign * 42000}.
 pf_coils(1)%pert_start_time = 5.
 pf_coils(1)%pert_growth_time = 20.
 pf_coils(2)%current = {-sign * 64000}.
 rmp_coils(1)%current = {-sign * 14000}.
 rmp_coils(1)%pert = {sign * 46000}.
 rmp_coils(1)%pert_start_time = 0.
 rmp_coils(1)%pert_growth_time = 30.

"""
        + text[text.index(" xampl") :]
    )
    if layout != "mixed":
        start = text.index(" xampl" if layout == "passive" else " rmp_coils(1)")
        text = (
            text[: text.index(" pf_coils(1)")] + " starwall_equil_coils = .true.\n" + text[start:]
        )
    (folder / "input").write_text(text)
    structure(folder, response(folder / "starwall-response.dat", version, layout))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    setup(root / "drive", 6, 1, "true")
    setup(root / "reverse", 4, -1, "false")
    setup(root / "off", 6, 0, "true")
