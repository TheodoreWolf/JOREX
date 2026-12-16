"""Full MHD circular kink replay, checkpoint state and wall conditions."""

from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pytest

from jorex.core.ordered_inputs import ordered_inputs
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step, write_checkpoint
from jorex.models.model710 import FullMHD
from jorex.models.reference.kink import kink_inputs
from jorex.solvers.assembly import assemble
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"


@pytest.fixture
def kink():
    return load_restart(DATA / "kink_begin.h5")


def _advance(state, physics):
    updated, solve = advance(state, physics=physics, batch_size=8)
    assert solve.iterations == 2
    assert 0 <= solve.residual < 1e-8 * solve.initial_residual
    np.testing.assert_array_equal(state.values + updated.deltas, updated.values)
    return updated


def test_uniform_current_drive(kink):
    # JOREK with num_Fprofile broadcast so both ranks use the same derivative.
    updated = _advance(kink, FullMHD())
    errors = compare_step(updated, load_restart(DATA / "kink_uniform.h5"), atol=1e-12)
    print(f"Model 710 uniform max_abs={errors}")


def test_two_rank_kink_continuation(kink, tmp_path):
    physics = FullMHD(two_rank=True)
    step22 = _advance(kink, physics)
    fortran22 = load_restart(DATA / "kink_end.h5")
    errors = compare_step(step22, fortran22, atol=1e-12)
    print(f"Model 710 two-rank step 22 max_abs={errors}")

    path = tmp_path / "step22.h5"
    write_checkpoint(path, step22)
    saved = load_restart(path)
    compare_step(saved, step22, atol=0)
    step23 = _advance(saved, physics)
    fortran23 = load_restart(DATA / "kink_step23.h5")
    # Propagating the first solve's rounding errors gave 2.2e-11 on CPU and
    # 2.6e-11 on H200. Keep a separate strict check with identical inputs.
    errors = compare_step(step23, fortran23, atol=5e-11)
    print(f"Model 710 continued step 23 max_abs={errors}")
    errors = compare_step(_advance(fortran22, physics), fortran23, atol=1e-12)
    print(f"Model 710 restarted step 23 max_abs={errors}")


def test_kink_restart(kink):
    assert (kink.model, kink.index_now) == (710, 21)
    assert kink.fields == ("A3", "AR", "AZ", "uR", "uZ", "up", "rho", "T")
    assert kink.values.shape == kink.deltas.shape == (80, 3, 4, 8)
    with h5py.File(DATA / "kink_begin.h5") as f:
        np.testing.assert_array_equal(kink.fprof_eq, f["Fprof_eq"][()].T)
        width = f["psi_bnd_t"][()] - f["psi_axis_t"][()]
        assert kink.initial_flux_width == width[0] != width[-1]


def test_kink_equilibrium_is_part_of_the_state(kink):
    field = kink.fprof_eq.copy()
    field[0, 0] = np.nextafter(field[0, 0], np.inf)
    with pytest.raises(ValueError, match="fprof_eq"):
        compare_step(replace(kink, fprof_eq=field), kink)
    with pytest.raises(ValueError, match="initial_flux_width"):
        compare_step(replace(kink, initial_flux_width=1.0), kink)
    deltas = kink.deltas.copy()
    deltas[1, 2, 3, 6] += 1e-8
    with pytest.raises(AssertionError, match="field=rho"):
        compare_step(replace(kink, deltas=deltas), kink)


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("n_var", [6], "n_var"),
        ("index_now", [-1], "index_now"),
        ("Fprof_eq", None, "Fprof_eq"),
        ("Fprof_eq", np.ones((80, 4)), "Fprof_eq"),
        ("Fprof_eq", np.ones((4, 80), dtype=np.float32), "Fprof_eq"),
        ("psi_axis_t", None, "initial flux history"),
        ("psi_bnd_t", np.ones(20), "psi_bnd_t"),
        ("psi_bnd_t", -np.ones(21), "initial flux width"),
    ],
)
def test_invalid_kink_restart(tmp_path, key, value, message):
    path = copyfile(DATA / "kink_begin.h5", tmp_path / "invalid.h5")
    with h5py.File(path, "r+") as f:
        del f[key]
        if value is not None:
            f[key] = value
    with pytest.raises(ValueError, match=message):
        load_restart(path)


@pytest.mark.parametrize(
    "key, value",
    [("fprof_eq", None), ("initial_flux_width", None), ("initial_flux_width", 0.0)],
)
def test_invalid_kink_checkpoint(kink, tmp_path, key, value):
    path = tmp_path / "invalid.h5"
    with pytest.raises(ValueError, match=key):
        write_checkpoint(path, replace(kink, **{key: value}))
    assert not path.exists()


def test_model_isolation(kink):
    tear = load_restart(DATA / "tear_begin.h5")
    with pytest.raises(ValueError, match="model"):
        compare_step(kink, tear)
    with pytest.raises(ValueError, match="199"):
        ordered_inputs(kink)
    with pytest.raises(ValueError, match="710"):
        kink_inputs(tear)
    with pytest.raises(ValueError, match="710"):
        advance(kink)
    with pytest.raises(ValueError, match="199"):
        advance(tear, physics=FullMHD())
    with pytest.raises(ValueError, match="Model 710"):
        advance(tear, rank_one_flux_width=1.0)


def test_kink_wall(kink):
    # With zero local matrices the only surviving entries are the penalties.
    count = len(kink.vertex)
    zeros = np.broadcast_to(0.0, (count, 384, 384))
    matrix, _ = assemble(kink, [(0, zeros, zeros[:, 0])])
    assert matrix.blocksize == (24, 24)
    diagonal = matrix.diagonal().reshape(-1, 8, 3)[kink.index]
    expected = np.zeros_like(diagonal)
    wall = kink.boundary == 2
    expected[wall, 0] = expected[wall, 2] = 1e12  # value and tangential derivative
    expected[wall, :, 0] = 1e12  # A3 also fixes normal and mixed derivatives
    np.testing.assert_array_equal(diagonal, expected)
