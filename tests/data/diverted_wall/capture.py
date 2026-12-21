"""Reproduce the two pinned Model 199 runs in docs/diverted-wall.md."""

import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import f90nml
import h5py
import numpy as np

from jorex import ReducedMHD, diverted_equilibrium, initial_state
from jorex.io.output import JorekHistory

BASE = Path(__file__).resolve().parents[1] / "vacuum_199"


def initial():
    eq = diverted_equilibrium(4, 8, 1, 1, 3, xcase=3, n_wall=1)
    return initial_state(eq, tstep=0.005, n_tor=3, n_plane=4, seeds={})


def response_file():
    """Reuse the small synthetic v6 coil/wall records, resize the plasma operators."""
    data = bytearray((BASE / "starwall-response.dat").read_bytes())
    edges, entries = 36, 44
    width = 2 * entries * 3
    for name, value in (("n_bnd", edges), ("nd_bez", width)):
        struct.pack_into("<i", data, data.index(name.encode().ljust(24)) + 24, value)
    i, j = np.indices((width, width))
    ee = -0.07 * np.eye(width) + 0.00045 * np.sin(1.7 * i + 0.37 * j)
    i, j = np.indices((4, width))
    ye = 0.009 * np.sin(0.7 * i + 0.4 * j + 0.2)
    ey = 0.07 * np.cos(0.8 * i + 0.7 * j + 0.1).T
    for name, matrix in (("ye", ye), ("ey", ey), ("ee", ee)):
        offset = data.index(name.encode().ljust(24)) + 52
        rows, cols = struct.unpack_from("<ii", data, offset)
        struct.pack_into("<ii", data, offset, *matrix.shape)
        start = offset + 8
        data[start : start + 8 * rows * cols] = matrix.astype("<f8").tobytes("F")
    return data


def prepare(folder, plasma, *, steady):
    folder.mkdir()
    # Only the Fortran input copy drops the two JOREX labels. The connectivity,
    # signed sizes, shared X-point indices and field coefficients pass unchanged.
    plain = replace(plasma, regions=None, boundary_regions=None)
    JorekHistory(plain, physics=ReducedMHD()).write(folder / "jorek_restart.h5")
    (folder / "starwall-response.dat").write_bytes(response_file())
    nml = f90nml.read(BASE / "input")
    nml["in1"].update(
        tstep_n=[0.005, 0.0075],
        xpoint=True,
        xcase=3,
        axis_srch_radius=0.5,
        wall_resistivity_fact=10000.0,
        keep_current_prof=False,
        eta_t_dependent=False,
        visco_t_dependent=False,
        output_bnd_elements=True,
        heatsource=1e-4,
        heatsource_psin=0.95,
        heatsource_sig=0.1,
        n_flux=4,
        n_open=2,
        n_leg=3,
        n_private=1,
    )
    for i, coil in enumerate(nml["in1"]["pf_coils"]):
        coil["pert_growth_time"] = 0.015
        coil["pert_start_time"] = 0.0025 * i
        if steady:
            coil["pert"] = 0.0
    nml.write(folder / "input")


def capture(folder):
    surface = np.fromstring((folder / "boundary.txt").read_text(), sep=" ")
    # Recover node order and both corner directions from JOREK's own listing.
    edges = np.loadtxt(
        folder / "boundary_element_details.dat", dtype=int, usecols=(1, 2, 3, 4, 7, 8)
    )
    nodes = np.full(int(surface[1]), -1)
    tangent = nodes.copy()
    for edge in edges - 1:
        nodes[edge[2:4]] = edge[:2]
        tangent[edge[2:4]] = edge[4:]
    if min(nodes) < 0 or not np.isin(tangent, (1, 2)).all():
        raise ValueError("Incomplete JOREK boundary listing")
    dof = np.column_stack((np.zeros_like(nodes), tangent))
    history = {k: [] for k in ("wall_curr", "dwall_curr", "I_coils", "old_dpsibnd_vec")}
    trace = []
    for step in range(1, 5):
        with h5py.File(folder / f"jorek{step:06d}.h5") as file:
            if file["index_now"][0] != step or file["resistive_wall"][0] != b"T":
                raise ValueError(f"Expected resistive-wall step {step}")
            for key, rows in history.items():
                rows.append(file[key][:])
            values = file["values"][:].T
            trace.append(
                values[nodes[:, None, None], np.arange(3)[None, :, None], dof[:, None, :]][
                    ..., [0, 2]
                ]
            )
            if step == 4:
                for key in (
                    "xtime",
                    "Ip_tot_t",
                    "Wmag_tot_t",
                    "psi_axis_t",
                    "psi_bnd_t",
                    "psi_xpoint_t",
                    "Z_bnd_t",
                    "pf_coil_curr",
                    "energies",
                ):
                    history[key] = file[key][:]
    return dict(history, surface=surface, trace=trace, mean=values[:, 0])


if __name__ == "__main__":
    executable, root, destination = map(Path, sys.argv[1:])
    result = {}
    plasma = initial()
    for name in ("ramp", "steady"):
        folder = root / name
        prepare(folder, plasma, steady=name == "steady")
        with (folder / "input").open() as inp, (folder / "jorek.log").open("w") as log:
            subprocess.run([executable.resolve()], stdin=inp, stdout=log, cwd=folder, check=True)
        result.update({f"{name}_{k}": v for k, v in capture(folder).items()})
    np.savez_compressed(destination, **result)
