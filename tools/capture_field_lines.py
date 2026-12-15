"""Capture independent field-line and VTK samples from JOREK postprocessors."""

import argparse
import io
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# R, Z and starting angle. A nonzero angle checks sine and cosine phases.
SEEDS = np.array(
    [
        [10.17, 0.05, 0.0],
        [10.31, -0.10, 0.32],
        [10.5, 0.02, -0.41],
        [10.68, -0.24, 0.78],
        [10.82, 0.08, 0.17],
    ]
)
PERIODS = 12


def _vtk(path):
    """Extract the sampled fields of jorek2vtk's big-endian legacy grid."""
    data = path.read_bytes()
    file = io.BytesIO(data)

    def block(count, dtype=">f4"):
        raw = file.read(4 * count)
        if len(raw) != 4 * count:
            raise ValueError("Truncated VTK field")
        return np.frombuffer(raw, dtype=dtype).astype(np.float32)

    file.seek(data.index(b"POINTS "))
    n = int(file.readline().split()[1])
    result = {"points": block(3 * n).reshape(n, 3)}
    file.seek(data.index(b"POINT_DATA "))
    if int(file.readline().split()[1]) != n:
        raise ValueError("Unexpected VTK point count")
    while line := file.readline():
        if not line.strip():
            continue
        kind, name, *_ = line.decode().strip().split()
        if kind == "SCALARS":
            if not file.readline().startswith(b"LOOKUP_TABLE"):
                raise ValueError("Expected a scalar lookup table")
            result[name] = block(n)
        elif kind == "VECTORS":
            result[name] = block(n * 3).reshape(n, 3)
        else:
            raise ValueError(f"Unknown field {kind}")
    return result


def pack(directory, output, refined=(), volume=None):
    xyz = np.loadtxt(directory / "poinc_R-Z.dat").reshape(len(SEEDS), PERIODS, 2)
    data = _vtk(directory / "jorek_tmp.vtk")
    for n, file in zip((6000, 24000), refined, strict=bool(refined)):
        data[f"crossings_{n}"] = np.loadtxt(file).reshape(xyz.shape)
    if volume is not None:
        # The 3D utility reserves more space than its cell connectivity
        # uses. Select the centre of each element on the 12 filled planes.
        grid = _vtk(volume)
        for name in ("points", "B_field", "v_field"):
            data["volume_" + name] = grid[name][4 : 12 * len(data["points"]) : 9]
    with output.open("xb") as f:
        np.savez_compressed(f, seeds=SEEDS, crossings=xyz, **data)


def capture(run, output, build, refined=(), volume=False):
    """Use the last numbered state with a matching JOREK build."""
    last = max(run.glob("jorek[0-9][0-9][0-9][0-9][0-9][0-9].h5"))
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for path in run.glob("*.dat"):
            shutil.copyfile(path, directory / path.name)
        shutil.copyfile(last, directory / "jorek_restart.h5")
        rows = [f"{i} {r} {z} {p} {PERIODS}" for i, (r, z, p) in enumerate(SEEDS, 1)]
        (directory / "stpts").write_text(
            f"# Start points\n{len(SEEDS)}\n# id R Z phi periods\n" + "\n".join(rows) + "\n"
        )

        def execute(program):
            with (run / "input").open("rb") as f:
                subprocess.run([program.resolve()], cwd=directory, stdin=f, check=True)

        grid = None
        if volume:
            (directory / "vtk.nml").write_text(
                "&vtk_params nsub=3, n_toroidal=12, periodic=.true., RphiZ_coords=.false. /\n"
            )
            execute(build / "jorek2vtk_3d")
            grid = (directory / "jorek_tmp.vtk").rename(directory / "volume.vtk")
        profiles = []
        for i, tool in enumerate(refined):
            execute(tool)
            profiles.append((directory / "poinc_R-Z.dat").rename(directory / f"fine-{i}.dat"))
        (directory / "vtk.nml").write_text(
            "&vtk_params nsub=3, i_plane=2, include_magnetic_field=.true., "
            "include_velocity_field=.true., include_psi_norm=.true. /\n"
        )
        for tool in ("jorek2_poincare", "jorek2vtk"):
            execute(build / tool)
        pack(directory, output, profiles, grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument(
        "--refined", type=Path, nargs=2, default=(), metavar=("POINCARE_6000", "POINCARE_24000")
    )
    parser.add_argument(
        "--volume", action="store_true", help="Also capture 3D centres for Model 303 or 401"
    )
    args = parser.parse_args()
    capture(args.run, args.output, args.build, args.refined, args.volume)
