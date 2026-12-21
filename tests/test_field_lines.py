"""Independent field-line and field samples from the Fortran postprocessors."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import (
    BoundaryRegion,
    CellRegion,
    diverted_equilibrium,
    initial_state,
    load_namelist,
    load_restart,
    sample_fields,
    trace_field_lines,
    write_field_lines,
    write_vtk,
)
from jorex.diagnostics.field_lines import _sample
from jorex.io.vtk import _poloidal_grid

DATA = Path(__file__).parent / "data/trajectories"
START = {"kink_long": "linear_710", "tear_long": "tearing_199", "rmp_303": "wave_303"}
CASES = sorted(p.parent.name for p in DATA.glob("*/postprocess.npz"))


def _case(folder):
    initial = load_restart(DATA / START.get(folder, folder) / "initial.h5")
    path = DATA / folder
    config = load_namelist(path / "input", initial)
    with np.load(path / "reference.npz") as ref:
        values = ref["final_values"] if "final_values" in ref else ref["values"][-1]
    return replace(initial, values=values), None if initial.model == 710 else config.physics.f0


def _compare(actual, expected):
    for a, b in zip(actual.T, expected.T, strict=True):
        assert np.linalg.norm(a - b) <= 1.0e-7 * np.linalg.norm(b)


@pytest.mark.parametrize("folder", CASES)
def test_jorek_postprocessors(folder):
    state, f0 = _case(folder)
    with np.load(DATA / folder / "postprocess.npz") as ref:
        # Five independent starting angles, including negative angles.
        lines = trace_field_lines(state, ref["seeds"], f0=f0, periods=12, samples_per_period=5)
        assert not lines.hit_wall.any()
        np.testing.assert_allclose(lines.end[:, :2], lines.poincare[:, -1], atol=1.0e-10)
        np.testing.assert_allclose(
            lines.end[:, 2], ref["seeds"][:, 2] + 24 * np.pi / state.n_period
        )
        distances = np.linalg.norm(lines.poincare - ref["crossings"], axis=-1)
        if "crossings_6000" in ref:
            # Fortran uses fixed midpoint steps. Compare two refinements
            # to distinguish integration error from a different field.
            medium = lines.poincare - ref["crossings_6000"]
            fine = lines.poincare - ref["crossings_24000"]
            assert np.linalg.norm(medium) < 0.3 * np.linalg.norm(distances)
            assert np.linalg.norm(fine) < np.linalg.norm(medium)
            assert np.linalg.norm(fine, axis=-1).max() < 1.0e-5
        else:
            assert distances.max() < 1.0e-6

        # jorek2vtk repeats edge points in every incident element. Compare
        # all 9 samples including polar nodes before compacting the grid.
        a = np.linspace(0, 1, 3)
        uv = np.tile(np.column_stack((np.repeat(a, 3), np.tile(a, 3))), (len(state.vertex), 1))
        phi = 2 * np.pi / (state.n_plane * state.n_period)
        field = _sample(state, np.repeat(np.arange(len(state.vertex)), 9), uv, phi, f0)
        _compare(field.rz, ref["points"][:, :2])
        _compare(field.magnetic, ref["B_field"])
        _compare(field.velocity, ref["v_field"])
        _compare(field.psi_n[:, None], ref["psi_norm"][:, None])
        keys = ref.files[3 : 3 + len(state.fields)]
        _compare(
            np.stack(list(field.fields.values()), axis=1), np.stack([ref[k] for k in keys], axis=1)
        )
        # Physical inversion at non-node samples must give the same B.
        sample = sample_fields(state, field.rz[4::9], phi=phi, f0=f0)
        np.testing.assert_allclose(sample.magnetic, field.magnetic[4::9], atol=1.0e-11)


def _read_array(data, marker, shape, dtype=">f8"):
    start = data.index(marker) + len(marker)
    return np.frombuffer(data, offset=start, count=np.prod(shape), dtype=dtype).reshape(shape)


@pytest.mark.parametrize("folder", ["wave_303", "exchange_401"])
def test_volume_against_jorek(tmp_path, folder):
    state, f0 = _case(folder)
    out = tmp_path / "torus.vtk"
    write_vtk(out, state, planes=12, f0=f0)
    data = out.read_bytes()
    elements, uv, triangles, quads, regions = _poloidal_grid(state, 2)
    assert regions is None
    centres = np.flatnonzero((uv == 0.5).all(axis=1))
    np.testing.assert_array_equal(elements[centres], np.arange(len(state.vertex)))
    total = 12 * len(elements)
    points = _read_array(data, f"POINTS {total} double\n".encode(), (12, len(elements), 3))
    assert len(np.unique(points.reshape(-1, 3).round(9), axis=0)) == total
    with np.load(DATA / folder / "postprocess.npz") as ref:
        _compare(points[:, centres].reshape(-1, 3), ref["volume_points"])
        for key in ("B_field", "v_field"):
            v = _read_array(data, f"VECTORS {key} double\n".encode(), points.shape)
            _compare(v[:, centres].reshape(-1, 3), ref["volume_" + key])
    n = 12 * (len(triangles) + len(quads))
    count = 12 * (7 * len(triangles) + 9 * len(quads))
    cells = _read_array(data, f"CELLS {n} {count}\n".encode(), (count,), ">i4")
    kinds = _read_array(data, f"CELL_TYPES {n}\n".encode(), (n,), ">i4")
    np.testing.assert_array_equal(
        kinds, np.repeat([13, 12], [12 * len(triangles), 12 * len(quads)])
    )
    # Both wedges at the polar axis and hexahedra wrap at the final plane.
    for start, grid in ((0, triangles), (12 * len(triangles) * 7, quads)):
        size = grid.shape[1]
        group = cells[start : start + 12 * len(grid) * (2 * size + 1)].reshape(
            12, len(grid), 2 * size + 1
        )
        assert np.all(group[:, :, 0] == 2 * size)
        np.testing.assert_array_equal(group[-1, :, 1 + size :], group[0, :, 1 : 1 + size])
        assert np.all(np.diff(np.sort(group[:, :, 1:], axis=-1), axis=-1) > 0)
    with pytest.raises(FileExistsError):
        write_vtk(out, state, planes=12, f0=f0)


def test_diverted_vtk_labels(tmp_path):
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = initial_state(eq, tstep=1e-4, seeds={}, n_tor=1)
    grid = tmp_path / "diverted.vtk"
    write_vtk(grid, state, planes=3, subdivisions=2, f0=eq.profiles.f0)
    n = 3 * 4 * len(state.vertex)
    data = grid.read_bytes()
    labels = _read_array(data, b"SCALARS cell_region int\nLOOKUP_TABLE default\n", (n,), ">i4")
    types = _read_array(data, f"CELL_TYPES {n}\n".encode(), (n,), ">i4")
    assert np.all(labels[types == 13] == CellRegion.CORE)
    np.testing.assert_array_equal(np.bincount(labels), 12 * np.bincount(state.regions))
    hex_labels = labels[types == 12].reshape(3, -1)
    np.testing.assert_array_equal(hex_labels, np.tile(hex_labels[0], (3, 1)))

    lines = trace_field_lines(state, [(10.5, 0), (11.0, 0)], f0=eq.profiles.f0, periods=8)
    path = tmp_path / "targets.vtk"
    write_field_lines(path, lines)
    labels = _read_array(
        path.read_bytes(), b"SCALARS hit_region int\nLOOKUP_TABLE default\n", (2,), ">i4"
    )
    np.testing.assert_array_equal(
        labels, [BoundaryRegion.INTERIOR, BoundaryRegion.LOWER_OUTER_TARGET]
    )


def test_slice_and_arguments(tmp_path):
    state, f0 = _case("square_polar_199")
    path = tmp_path / "slice.vtk"
    write_vtk(path, state, f0=f0, subdivisions=1, phi=-0.34)
    n = len(np.unique(state.index[:, 0]))
    data = path.read_bytes()
    xyz = _read_array(data, f"POINTS {n} double\n".encode(), (n, 3))
    assert np.all(xyz[:, 2] == 0)
    assert len(np.unique(xyz.round(10), axis=0)) == n
    u = _read_array(data, b"SCALARS u double\nLOOKUP_TABLE default\n", (n,))
    expected = sample_fields(state, xyz[:, :2], phi=-0.34, f0=f0)
    np.testing.assert_allclose(u, expected.fields["u"], atol=1.0e-11)
    with pytest.raises(ValueError, match="three"):
        write_vtk(path, state, f0=f0, planes=2)
    with pytest.raises(ValueError, match="subdivisions"):
        write_vtk(path, state, f0=f0, subdivisions=0)
    with pytest.raises(ValueError, match="phi"):
        sample_fields(state, [10.2, 0.2, 0.4], phi=0.3, f0=f0)
    with pytest.raises(ValueError, match="outside"):
        sample_fields(state, [0.0, -8.0], f0=f0)
    with pytest.raises(ValueError, match="f0"):
        trace_field_lines(state, [10.0, 0.0])
    with pytest.raises(ValueError, match="direction"):
        trace_field_lines(state, [10.0, 0.0], f0=f0, direction=0)
