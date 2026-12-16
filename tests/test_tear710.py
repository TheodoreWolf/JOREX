"""Nonlinear Model 710 tearing, including temperature-dependent heat transport."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.cli import _physics
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD, batches
from jorex.models.reference.kink import CircularProfile, kink_inputs, restart_flux_width
from jorex.solvers.linear import SolverSession
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"
TEAR = FullMHD.tearing(two_rank=True)


@pytest.fixture
def initial():
    return load_restart(DATA / "tear710_initial.h5")


def test_tearing_equilibrium_selection(initial, tmp_path):
    assert _physics("tear_circ_710_mpi2", None) == TEAR
    assert TEAR.profile is CircularProfile.TEAR
    assert TEAR.k_t_dependent and not TEAR.linear_run and not TEAR.fix_axis_nodes
    path = tmp_path / "parameters.toml"
    path.write_text("eta = 2e-6\n")
    assert _physics("tear_circ_710_mpi2", path) == replace(TEAR, eta=2e-6)
    path.write_text('profile = "kink"\n')
    with pytest.raises(ValueError, match="--case"):
        _physics("tear_circ_710_mpi2", path)
    with pytest.raises(TypeError, match="profile"):
        FullMHD(profile="tear")
    with pytest.raises(ValueError, match="wall F"):
        advance(initial, physics=FullMHD())
    with pytest.raises(ValueError, match="wall F"):
        advance(load_restart(DATA / "kink_begin.h5"), physics=TEAR)


def test_tearing_elements(initial):
    data, _ = kink_inputs(initial, two_rank=True, profile=TEAR.profile)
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
    # Correctly-rounded IEEE-754 sqrt/rsqrt differs by 1 ulp from glibc pow at
    # two Gauss points (~1.3e-19 absolute on |B1| ~ 7.6e-13, ~1.7e-7 relative).
    compare_step(state, load_restart(DATA / "tear710_step1.h5"), atol=2e-11, b1_rtol=2e-7)


def test_restart_flux_normalization(initial):
    start = load_restart(DATA / "tear710_step1.h5")
    later = load_restart(DATA / "tear710_restart2.h5")
    width = restart_flux_width(start)
    assert restart_flux_width(initial) is None
    assert np.isclose(width, 0.43213550650628552, rtol=1e-13)
    assert restart_flux_width(later) is None
    assert start.initial_flux_width == later.initial_flux_width
    options = {"two_rank": True, "second": True, "profile": TEAR.profile}
    for state in (start, later):
        original, _ = kink_inputs(state, **options)
        live, _ = kink_inputs(replace(state, initial_flux_width=width), **options)
        restarted, historical = kink_inputs(state, **options, rank_one_flux_width=width)
        assert historical == start.initial_flux_width
        cut = (int(state.index.max()) + 1) // 2
        owner = state.index[state.vertex].reshape(-1, 16) >= cut
        assert np.any(np.any(owner, axis=1) & ~np.all(owner, axis=1))
        for name in ("source", "grad_f"):
            expected = np.where(owner[:, None, :, None], live[name], original[name])
            assert np.any(expected != original[name])
            np.testing.assert_array_equal(restarted[name], expected)
        np.testing.assert_array_equal(restarted["source"][..., 2], original["source"][..., 2])
        for key in original.keys() - {"source", "grad_f"}:
            np.testing.assert_array_equal(restarted[key], original[key])


def test_restart_flux_rejects_invalid_combinations(initial):
    start = load_restart(DATA / "tear710_step1.h5")
    for width in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive rank-one"):
            kink_inputs(start, two_rank=True, rank_one_flux_width=width)
    with pytest.raises(ValueError, match="two-rank restart"):
        kink_inputs(start, rank_one_flux_width=1.0)
    with pytest.raises(ValueError, match="two-rank restart"):
        kink_inputs(initial, two_rank=True, rank_one_flux_width=1.0)
    reduced = replace(initial, model=199)
    with pytest.raises(ValueError, match="Model 710"):
        restart_flux_width(reduced)
    with pytest.raises(ValueError, match="Model 710"):
        advance(reduced, rank_one_flux_width=1.0)


def test_restart_step_against_fresh_fortran_process():
    start = load_restart(DATA / "tear710_step1.h5")
    expected = load_restart(DATA / "tear710_restart2.h5")
    session = SolverSession(iter_precon=10)
    actual, info = advance(
        start,
        physics=TEAR,
        batch_size=8,
        solver_session=session,
        rank_one_flux_width=restart_flux_width(start),
    )
    assert info.iterations == 1
    compare_step(actual, expected, atol=2e-11, b1_rtol=1e-8)
