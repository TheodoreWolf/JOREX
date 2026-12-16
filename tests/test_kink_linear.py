"""Fixed-axis and frozen-background controls from the public Model 710 kink."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.cli import _physics, main
from jorex.core.restart import load_restart
from jorex.diagnostics.magnetic import first_harmonic_norms
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD, batches
from jorex.models.reference.kink import kink_inputs
from jorex.solvers.assembly import assemble
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"


def test_save_linear_trajectory(tmp_path, monkeypatch):
    output = tmp_path / "trajectory"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710_mpi2",
            "--physics",
            str(DATA.parents[1] / "tools/kink710/linear.toml"),
            "--batch-size",
            "8",
            "--steps",
            "2",
            "--save-steps",
            str(output),
        ],
    )
    main()
    first = load_restart(output / "1.h5")
    compare_step(first, load_restart(DATA / "kink_linear1.h5"), atol=1e-15)
    expected, _ = advance(
        first, physics=FullMHD(two_rank=True, linear_run=True, fix_axis_nodes=True), batch_size=8
    )
    compare_step(load_restart(output / "2.h5"), expected, atol=0)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_linear_step_preserves_background_and_history():
    initial = load_restart(DATA / "kink_linear0.h5")
    reference = load_restart(DATA / "kink_linear1.h5")
    physics = _physics("kink_circ_710_mpi2", DATA.parents[1] / "tools/kink710/linear.toml")
    assert physics == FullMHD(two_rank=True, linear_run=True, fix_axis_nodes=True)
    state, _ = advance(initial, physics=physics, batch_size=8)
    compare_step(state, reference, atol=1e-15)
    assert first_harmonic_norms(state, reference).relative < 2e-10
    np.testing.assert_array_equal(state.values[:, 0], initial.values[:, 0])
    deltas = initial.deltas.copy()
    deltas[:, 0] = 0.123
    updated, _ = advance(replace(initial, deltas=deltas), physics=physics, batch_size=8)
    np.testing.assert_array_equal(updated.values, state.values)
    np.testing.assert_array_equal(updated.deltas[:, 0], deltas[:, 0])


def test_linear_element_systems_against_fortran():
    state = load_restart(DATA / "kink_linear0.h5")
    physics = FullMHD(two_rank=True, linear_run=True, fix_axis_nodes=True)
    data, _ = kink_inputs(state, two_rank=True)
    # Include an axis cell, an element straddling the MPI cut, and a wall
    # cell. Stride 17 spans all harmonics and all eight field components.
    samples = [2, 33, 69]
    with np.load(DATA / "kink_linear_system.npz") as ref:
        for start, matrix, rhs in batches(data, state.tstep, physics, batch_size=8):
            stop = start + len(rhs)
            np.testing.assert_allclose(rhs, ref["rhs"][start:stop], rtol=5e-14, atol=0)
            for index, element in enumerate(samples):
                if start <= element < stop:
                    np.testing.assert_allclose(
                        matrix[element - start, ::17], ref["matrix"][index], rtol=5e-14, atol=0
                    )


def test_linear_penalty_order():
    state = load_restart(DATA / "kink_linear0.h5")
    n = len(state.vertex)
    local = np.broadcast_to(0.0, (n, 384, 384))
    load = np.ones((n, 384))
    matrix, rhs = assemble(state, [(0, local, load)], linear_run=True, fix_axis_nodes=True)
    diag = matrix.diagonal().reshape(-1, 8, 3)
    count = np.bincount(state.index[state.vertex].ravel())
    np.testing.assert_array_equal(rhs.reshape(-1, 24)[:, 0], count)
    # At the shared value index, two corners per sector contribute.
    assert diag[state.index[0, 0], 0, 0] == count[0] * 1e15
    assert diag[state.index[0, 0], 0, 1] == 0
    axis = np.unique(state.vertex[state.size[:, :, 2] == 0])
    np.testing.assert_array_equal(diag[state.index[axis, 2:]], 1e12)
    wall = state.index[state.boundary == 2]
    np.testing.assert_array_equal(diag[wall, 0, 0], 1e15)
    np.testing.assert_array_equal(diag[wall, 0, 1:], 1e12)
    np.testing.assert_array_equal(diag[wall[:, 1], 1, 0], count[wall[:, 1]] * 1e15)


@pytest.mark.parametrize("name, flag", [("kink_begin", True), ("kink_linear0", False)])
def test_axis_setting_must_match_grid(name, flag):
    state = load_restart(DATA / f"{name}.h5")
    with pytest.raises(ValueError, match="fix_axis_nodes"):
        assemble(state, [], fix_axis_nodes=flag)
