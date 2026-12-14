"""End-to-end regression from one restart, with no reset between checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.checkpoint import compare_step, write_checkpoint
from jorex.model710 import FullMHD
from jorex.restart import load_restart
from jorex.solver import SolverSession
from jorex.timestep import advance

DATA = Path(__file__).parent / "data"


def test_rejected_check_keeps_reuse_schedule(monkeypatch):
    from jorex import positivity

    state = load_restart(DATA / "tear710_initial.h5")
    session = SolverSession(iter_precon=100, max_steps_no_update=1)
    options = {
        "physics": FullMHD.tearing(two_rank=True),
        "solver_session": session,
        "batch_size": 8,
    }
    real_check = positivity.positive_bounds

    def reject_output(candidate):
        if candidate.index_now > state.index_now:
            raise positivity.PositivityError("rejected output")
        return real_check(candidate)

    monkeypatch.setattr(positivity, "positive_bounds", reject_output)
    for step, expected in enumerate((1, 1, 2), 1):
        before = session.reuse_history()
        old = state.values.copy()
        with pytest.raises(positivity.PositivityError, match="rejected output"):
            advance(state, **options, require_positive=True)
        assert session.reuse_history() == before
        np.testing.assert_array_equal(state.values, old)
        state, _ = advance(state, **options)
        assert session.factorizations == expected
        assert state.index_now == step


def test_three_tearing_steps(tmp_path):
    state = load_restart(DATA / "tear_begin.h5")
    for step, name, iterations in ((31, "end", 65), (32, "step32", 66), (33, "step33", 65)):
        initial = state
        state, result = advance(state, check_linear_residual=step == 32)
        if step == 32:
            assert 0 < result.linear_residual.relative < 1
            assert 0 < result.linear_residual.relative_preconditioned < 1
        else:
            assert result.linear_residual is None
        assert result.iterations == iterations
        assert 0 <= result.residual < 1e-8 * result.initial_residual
        np.testing.assert_array_equal(initial.values + state.deltas, state.values)
        expected = load_restart(DATA / f"tear_{name}.h5")
        errors = compare_step(state, expected)
        print(f"Step {step} ({iterations} GMRES iterations) max_abs={errors}")
        if step == 31:
            path = tmp_path / "step31.h5"
            write_checkpoint(path, state)
            state = load_restart(path)


def test_wrong_boundary():
    state = load_restart(DATA / "tear_begin.h5")
    with pytest.raises(ValueError, match="circular"):
        advance(replace(state, boundary=np.zeros_like(state.boundary)))
