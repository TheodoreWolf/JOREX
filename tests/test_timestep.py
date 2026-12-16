"""End-to-end regression from one restart, with no reset between checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step, write_checkpoint
from jorex.models.model710 import FullMHD
from jorex.solvers.linear import SolverSession
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"


def test_rejected_check_keeps_reuse_schedule(monkeypatch):
    from jorex.solvers import positivity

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


def test_device_mesh_cache_and_dynamic_full_mhd_no_recompile():
    from jorex.core.flux import limiter_edges
    from jorex.solvers.device_assembly import _get_device_mesh
    from jorex.stepping.stepper import _jit_assemble_710

    state = load_restart(DATA / "tear710_initial.h5")
    edges = limiter_edges(state)
    first = _get_device_mesh(state, edges)
    second = _get_device_mesh(state, edges)
    assert all(a is b for a, b in zip(first, second, strict=True))
    shifted = replace(state, x=state.x + 1.0e-9)
    third = _get_device_mesh(shifted, edges)
    assert third[0] is not first[0]

    phys_a = FullMHD.tearing(two_rank=True, eta=1.0e-5, viscosity=1.0e-6)
    phys_b = replace(phys_a, eta=2.0e-5, viscosity=3.0e-6)
    step_a, _ = advance(state, physics=phys_a, batch_size=8)
    cache_after_first = _jit_assemble_710._cache_size()
    step_b, _ = advance(state, physics=phys_b, batch_size=8)
    assert _jit_assemble_710._cache_size() == cache_after_first
    assert not np.allclose(step_a.values, step_b.values)
