"""Capture independent Model 600 solves on a shared cubic double-null mesh.

See docs/diverted-validation.md for the pinned build and the scope of the driver.
"""

import argparse
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import f90nml
import numpy as np

from jorex import BoundaryRegion, CellRegion, advance, initialize_from_namelist, load_namelist
from jorex.core.ordered_inputs import _basis
from jorex.setup.initialization import _Elements

DATA = Path(__file__).resolve().parents[1] / "tests/data/diverted"
MAIN_SHA256 = "9e0c646bd0b6b8dc9a8da844214ad105b5de718c0ca3886e9485219a5040cf0b"

# Both codes read the same input. A value of None removes the namelist key.
CASES = {
    "full": {},
    "no_heat": {"gamma_sheath": 1.0},
    "no_reflection": {"density_reflection": 0.0},
    "zero_angle": {"min_sheath_angle": 0.0},
    "no_cold": {"d_prof_neg_thresh": 0.0, "zk_prof_neg_thresh": 0.0},
    "no_sources": {"particlesource": 0.0, "heatsource": 0.0},
    "vertical_only": {"keep_current_psin_cutoff": 3.0},
    "open_current": {
        "keep_current_prof_open": True,
        "keep_current_psin_cutoff": None,
        "keep_current_psin_sig": None,
        "keep_current_z_sig": None,
    },
    "flat": {"d_perp": 0.0015, "zk_perp": 0.002},
    "no_smoothing": {"vpar_smoothing": False, "vpar_smoothing_coef": None},
    "fixed": {
        "bc_natural_open": False,
        "mach_one_bnd_integral": False,
        "density_reflection": None,
        "gamma_sheath": None,
        "min_sheath_angle": None,
        "vpar_smoothing": None,
        "vpar_smoothing_coef": None,
    },
}


def instrument(checkout):
    main = checkout / "jorek2_main.f90"
    if sha256(main.read_bytes()).hexdigest() != MAIN_SHA256:
        raise ValueError("Expected unmodified jorek2_main.f90 from JOREK 638fdb26833e")
    hook = "  call initialise_basis()"
    driver = Path(__file__).with_name("diverted_driver.f90").read_text()
    body = main.read_text().replace(
        hook, hook + "\n  call diverted_driver()\n  call MPI_Finalize(ierr)\n  stop"
    )
    main.write_text(body + "\n" + driver)


def initial():
    return initialize_from_namelist(DATA / "input", model=600, n_tor=1, n_plane=1, seeds={})[0]


def configure(directory, state, name):
    nml = f90nml.read(DATA / "input")
    for key, value in CASES[name].items():
        if value is None:
            del nml["in1"][key]
        else:
            nml["in1"][key] = value
    path = directory / "input"
    nml.write(path, force=True)
    run = load_namelist(path, state)
    if set(run.ignored_keys) != {"n_flux", "n_tht", "n_leg", "n_open", "n_private"}:
        raise ValueError(run.ignored_keys)
    return run


def write_mesh(path, state):
    # Fortran arrays have the first index varying fastest. Node and
    # degree numbers are one based. Only sides 1 and 3 are target edges.
    with path.open("wb") as stream:

        def integers(x):
            np.asarray(x, dtype=np.int32).tofile(stream)

        integers([len(state.x), state.index.max() + 1, len(state.vertex)])
        for i in range(len(state.x)):
            integers(state.index[i] + 1)
            integers(state.boundary[i])
            state.x[i].T.tofile(stream)
            state.values[i, 0].T.tofile(stream)
        for i, labels in enumerate(state.boundary_regions):
            integers(state.vertex[i] + 1)
            state.size[i].T.tofile(stream)
            plate = np.flatnonzero(
                (labels >= BoundaryRegion.LOWER_INNER_TARGET)
                & (labels <= BoundaryRegion.UPPER_OUTER_TARGET)
            )
            integers(plate.item() + 1 if len(plate) else 0)


def fortran(executable, directory, state, steps):
    with (directory / "input").open() as stream:
        result = subprocess.run(
            [executable],
            cwd=directory,
            stdin=stream,
            stdout=subprocess.PIPE,
            text=True,
            check=False,
        )
    if result.returncode or "X-point not properly found" in result.stdout:
        raise RuntimeError(result.stdout)
    n = int(state.index.max()) + 1
    raw = np.fromfile(directory / "steps.bin", dtype=np.float64).reshape(steps, 5 + n * 7)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite JOREK output")
    return raw[:, :5], raw[:, 5:].reshape(steps, n, 7)


def replay(state, run):
    """Independent JOREX increments, indexed once per shared global degree."""
    delta = np.empty((run.steps, state.index.max() + 1, 7))
    for i in range(run.steps):
        state, _ = advance(state, physics=run.physics, batch_size=8, device_assembly=False)
        delta[i, state.index] = state.deltas[:, 0]
    return delta


def _outflow(state, change, elements, sides):
    # Integrate rho*vpar*dpsi and rho*T*vpar*dpsi in positive boundary
    # traversal. Six points are exact up to the degree-11 heat integrand.
    q, weights = np.polynomial.legendre.leggauss(6)
    flux = np.zeros((len(change), 2))
    for e, side in zip(elements, sides, strict=True):
        h, ds = _basis((1 + q) / 2, np.full_like(q, side // 2))[:2]
        nodes = state.vertex[e]
        values = state.values[nodes, 0] + change[:, state.index[nodes]]
        coeff = (values * state.size[e, ..., None]).reshape(len(change), 16, 7)
        rho, temp, vpar = np.moveaxis(h @ coeff[..., 4:], -1, 0)
        outward = (1 - side) * rho * vpar * (coeff[..., 0] @ ds.T)
        flux[:, 0] += outward @ (weights / 2)
        flux[:, 1] += (temp * outward) @ (weights / 2)
    return flux


def summarize(state, delta):
    """Signed changes from startup plus norms that include derivative degrees."""
    change = delta.cumsum(axis=0)
    fe = _Elements(state)
    regions = np.repeat(state.regions, 16)
    means = []
    for region in (
        CellRegion.CORE,
        CellRegion.SOL,
        CellRegion.LOWER_PRIVATE,
        CellRegion.UPPER_PRIVATE,
    ):
        weights = fe.r * fe.area * (regions == region)
        means.append((weights @ fe.value / weights.sum()) @ change)
    targets = []
    fluxes = []
    for region in (
        BoundaryRegion.LOWER_INNER_TARGET,
        BoundaryRegion.LOWER_OUTER_TARGET,
        BoundaryRegion.UPPER_INNER_TARGET,
        BoundaryRegion.UPPER_OUTER_TARGET,
    ):
        e, side = np.nonzero(state.boundary_regions == region)
        ends = state.vertex[e, side]
        node = ends[state.boundary[ends] == 1].item()
        targets.append(change[:, state.index[node, 0], 4:])
        fluxes.append(_outflow(state, change, e, side))
    return {
        "means": np.stack(means, axis=1),
        "targets": np.stack(targets, axis=1),
        "fluxes": np.stack(fluxes, axis=1),
        "norms": np.linalg.norm(change, axis=1),
    }


def check_fields(name, actual, reference):
    for label, trial, expected in (
        ("step", actual, reference),
        ("cumulative", actual.cumsum(axis=0), reference.cumsum(axis=0)),
    ):
        rel = np.linalg.norm(trial - expected, axis=1) / np.linalg.norm(expected, axis=1)
        print(name, label, "maximum relative error by field", rel.max(axis=0), flush=True)
        if not np.all(rel < 2e-6):
            raise ValueError(f"JOREX {label} field error too large for {name}")


def capture(executable, output):
    state = initial()
    records = {}
    for name in CASES:
        with TemporaryDirectory() as work:
            directory = Path(work)
            run = configure(directory, state, name)
            write_mesh(directory / "mesh.bin", state)
            geometry, delta = fortran(executable.resolve(), directory, state, run.steps)
        if name == "full":
            records["delta"] = delta
            records["geometry"] = geometry
        for key, value in summarize(state, delta).items():
            records[f"{name}_{key}"] = value
        check_fields(name, replay(state, run), delta)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    edit = commands.add_parser("instrument")
    edit.add_argument("checkout", type=Path, help="Disposable JOREK checkout")
    collect = commands.add_parser("capture")
    collect.add_argument("executable", type=Path)
    collect.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "instrument":
        instrument(args.checkout)
    else:
        capture(args.executable, args.output)
