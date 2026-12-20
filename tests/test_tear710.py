"""Nonlinear Model 710 tearing, including temperature-dependent heat transport."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.cli import _physics
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD, batches
from jorex.models.reference.kink import CircularProfile, kink_inputs
from jorex.solvers.linear import SolverSession
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"
TEAR = FullMHD.tearing()


@pytest.fixture
def initial():
    return load_restart(DATA / "tear710_initial.h5")


def test_tearing_equilibrium_selection(initial, tmp_path):
    assert _physics("tear_circ_710", None) == TEAR
    assert TEAR.profile is CircularProfile.TEAR
    assert TEAR.k_t_dependent and not TEAR.linear_run and not TEAR.fix_axis_nodes
    path = tmp_path / "parameters.toml"
    path.write_text("eta = 2e-6\n")
    assert _physics("tear_circ_710", path) == replace(TEAR, eta=2e-6)
    path.write_text('profile = "kink"\n')
    with pytest.raises(ValueError, match="--case"):
        _physics("tear_circ_710", path)
    with pytest.raises(TypeError, match="profile"):
        FullMHD(profile="tear")
    with pytest.raises(ValueError, match="wall F"):
        advance(initial, physics=FullMHD())
    with pytest.raises(ValueError, match="wall F"):
        advance(load_restart(DATA / "kink_begin.h5"), physics=TEAR)


def test_tearing_elements(initial):
    data, _ = kink_inputs(initial, profile=TEAR.profile)
    with np.load(DATA / "tear710_system.npz") as capture:
        sampled = capture["indices"]
        np.testing.assert_allclose(data["f"][sampled], capture["f"], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(
            data["source"][sampled], capture["drive"], rtol=1e-13, atol=1e-15
        )
        seen = []
        for i, mat, rhs in batches(data, initial.tstep, TEAR, batch_size=8):
            np.testing.assert_allclose(
                rhs, capture["rhs"][i : i + len(rhs)], atol=2e-12, rtol=5e-13
            )
            for pos, e in enumerate(sampled):
                if i <= e < i + len(mat):
                    np.testing.assert_allclose(
                        np.asarray(mat)[e - i, capture["rows"]],
                        capture["matrix"][pos],
                        atol=2e-12,
                        rtol=5e-13,
                    )
                    seen.append(e)
        np.testing.assert_array_equal(seen, sampled)


def test_tear710_first_step(initial):
    state, info = advance(initial, physics=TEAR, batch_size=8)
    assert info.iterations == 1
    # Single-rank stock JOREK uses one coupled mode family (GMRES residual ~3.8e-9 on |B1| ~ 7.6e-13).
    compare_step(state, load_restart(DATA / "tear710_step1.h5"), atol=2e-11, b1_rtol=5e-6)


def test_restart_step_against_fresh_fortran_process():
    start = load_restart(DATA / "tear710_step1.h5")
    expected = load_restart(DATA / "tear710_restart2.h5")
    assert start.initial_flux_width == expected.initial_flux_width
    session = SolverSession(iter_precon=10)
    actual, info = advance(
        start,
        physics=TEAR,
        batch_size=8,
        solver_session=session,
    )
    assert info.iterations == 1
    compare_step(actual, expected, atol=2e-11, b1_rtol=5e-6)
