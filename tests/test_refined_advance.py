"""Constrained MHD evolution on cubic leaves, including history and continuation."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex import (
    FullMHD,
    JorekHistory,
    NewtonOptions,
    SolverSession,
    advance,
    advance_adaptive,
    compare_step,
    load_namelist,
    load_restart,
    modal_energies,
    prepare_stepper,
    write_checkpoint,
)
from jorex.core.flux import limiter_edges
from jorex.core.refinement import bezier_space
from jorex.solvers.assembly import assemble, unpack_increment
from jorex.stepping import timestep

DATA = Path(__file__).parent / "data"
POLAR = DATA / "trajectories/axisymmetric_199"


def _local(state):
    return bezier_space(state, polar_axis=True).refine([12, 13]).prolong_restart(state)


def _round_trip(tmp_path, state):
    path = tmp_path / f"step-{state.index_now}.h5"
    write_checkpoint(path, state)
    loaded = load_restart(path)
    compare_step(loaded, state, atol=0)
    return loaded


def _check_axis(state, delta):
    # Every radial/mixed offset on the collapsed side must be the projection
    # of the same two physical derivatives, for each harmonic and field.
    axis = state.index[:, 0] == state.index[0, 0]
    geometry = state.x[axis, 1:].reshape(-1, 2)
    offsets = delta[axis, :, 1:].transpose(0, 2, 1, 3).reshape(len(geometry), -1)
    gradient = np.linalg.lstsq(geometry, offsets, rcond=None)[0]
    np.testing.assert_allclose(geometry @ gradient, offsets, rtol=1e-10, atol=4e-16)


def test_polar_gear_newton_and_repeated_refinement(tmp_path, monkeypatch):
    initial = load_restart(POLAR / "initial.h5")
    physics = replace(load_namelist(POLAR / "input", initial).physics, theta=1.0, zeta=0.5)
    state = _local(initial)
    options = {
        "physics": physics,
        "batch_size": 8,
        "require_positive": True,
        "check_linear_residual": True,
    }
    first, info = advance(state, tstep=100.0, device_assembly=False, **options)
    assert info.linear_residual.relative < 1e-10
    np.testing.assert_array_equal(unpack_increment(first, info.increment), first.deltas)
    np.testing.assert_array_equal(state.values + first.deltas, first.values)
    _check_axis(state, first.deltas)
    # Independently reassemble in native coordinates. The constrained
    # equations vanish even though the hanging rows have nonzero reactions.
    space = bezier_space(first)
    base = replace(state, tstep=first.tstep)
    matrix, rhs = assemble(base, timestep._reduced_batches(base, physics, first.tstep, 8))
    residual = (matrix @ info.increment - rhs).reshape(-1, 6)
    assert np.linalg.norm(residual) > 1e-7 * np.linalg.norm(rhs)
    assert np.linalg.norm(space.constraint.T @ residual) < 1e-10 * np.linalg.norm(rhs)

    trials = []
    native = timestep._step_system

    def observe(candidate, *args, **kwargs):
        # Check every Newton assembly, including trial states before acceptance.
        bezier_space(candidate)
        _check_axis(first, candidate.values - first.values)
        trials.append(candidate)
        return native(candidate, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(timestep, "_step_system", observe)
        second, info = advance(first, tstep=150.1, newton=NewtonOptions(), **options)
    assert len(trials) >= 3 and info.newton.relative_residuals[-1] <= 1e-8
    np.testing.assert_array_equal(trials[-1].values, second.values)
    assert second.index_now == 2 and second.t_now == 250.1
    _check_axis(second, second.deltas)
    restored = _round_trip(tmp_path, second)
    assert bezier_space(restored).hanging == space.hanging
    direct, _ = advance(second, tstep=110.0, **options)
    continued, _, attempts = advance_adaptive(restored, tstep=110.0, **options)
    assert attempts == 1
    compare_step(continued, direct, atol=0)

    # A marked half-edge forces the adjacent coarse leaf to split. Its old
    # hanging midpoint becomes independent. Keep the nonzero Gear history.
    released = space.hanging[12, 20]
    finer = space.refine([13])
    assert released not in finer.hanging.values()
    transferred = finer.prolong_restart(direct)
    replay = bezier_space(continued).refine([13]).prolong_restart(continued)
    compare_step(replay, transferred, atol=0)
    np.testing.assert_array_equal(replay.deltas[: len(first.x)], direct.deltas)
    replay = _round_trip(tmp_path, replay)
    assert replay.restart_tstep == replay.t_now - second.t_now != replay.tstep
    step = dict(options, tstep=130.0, device_assembly=False)
    final, _ = advance(transferred, **step)
    repeated, _ = advance(replay, **step)
    compare_step(repeated, final, atol=0)
    assert final.index_now == 4 and final.t_now == 490.1
    no_history, _ = advance(replace(replay, deltas=np.zeros_like(replay.deltas)), **step)
    assert np.linalg.norm(no_history.deltas - final.deltas) > 1e-3 * np.linalg.norm(final.deltas)


def test_full_mhd_linear_run_retains_mean_and_equilibrium(tmp_path):
    state = _local(load_restart(DATA / "kink_step23.h5"))
    restored = _round_trip(tmp_path, state)
    options = {
        "physics": FullMHD(linear_run=True),
        "tstep": 100.0,
        "batch_size": 8,
        "device_assembly": False,
        "check_linear_residual": True,
        "require_positive": True,
    }
    updated, info = advance(restored, **options)
    assert info.linear_residual.relative < 1e-7
    assert np.linalg.norm(updated.deltas[:, 1:]) > 0
    np.testing.assert_array_equal(updated.values[:, 0], state.values[:, 0])
    np.testing.assert_array_equal(updated.deltas[:, 0], state.deltas[:, 0])
    np.testing.assert_array_equal(updated.fprof_eq, state.fprof_eq)
    assert updated.initial_flux_width == state.initial_flux_width
    _check_axis(updated, updated.values - state.values)
    _round_trip(tmp_path, updated)


def test_reject_incompatible_paths_and_damaged_constraints(tmp_path):
    state = _local(load_restart(POLAR / "initial.h5"))
    marked = replace(state, boundary=state.boundary.copy())
    marked.boundary[[12, 13]] = 2
    np.testing.assert_array_equal(limiter_edges(marked), limiter_edges(state))
    with pytest.raises(ValueError, match="host advance"):
        prepare_stepper(state)
    with pytest.raises(ValueError, match="compact"):
        JorekHistory(state)
    with pytest.raises(ValueError, match="polar_axis"):
        bezier_space(state, polar_axis=False)
    with pytest.raises(ValueError, match="order"):
        bezier_space(state, order=5)
    with pytest.raises(ValueError, match="refinement"):
        compare_step(state, replace(state, refinement=None))
    path = tmp_path / "bad.h5"
    midpoint = state.refinement.hanging[0][2]
    for field in ("values", "deltas", "x"):
        data = getattr(state, field).copy()
        data[midpoint].flat[-1] += 1e-4
        bad = replace(state, **{field: data})
        with pytest.raises(ValueError, match="hanging node " + field):
            write_checkpoint(path, bad)
        assert not path.exists()
        with pytest.raises(ValueError, match="hanging node " + field):
            advance(bad)
    write_checkpoint(path, state)
    with h5py.File(path, "r+") as f:
        triples = f["jorex_hanging"]
        triples[:, 1] = triples[:, 0]
    with pytest.raises(ValueError, match="duplicate hanging"):
        load_restart(path)
    with h5py.File(path, "r+") as f:
        del f["jorex_hanging"]
    with pytest.raises(ValueError, match="refinement metadata"):
        load_restart(path)


def test_axis_only_constraints_survive_and_native_trees_are_rejected(tmp_path):
    state = load_restart(POLAR / "initial.h5")
    # The original axis geometry accepts sub-tolerance coordinate roundoff.
    state.x[0, 0, 0] = np.nextafter(state.x[0, 0, 0], np.inf)
    axis = bezier_space(state, polar_axis=True)
    transformed = axis.prolong_restart(state)
    restored = _round_trip(tmp_path, transformed)
    assert restored.refinement.polar_axis and not restored.refinement.hanging
    assert (bezier_space(restored).constraint != axis.constraint).nnz == 0
    with pytest.raises(ValueError, match="refinement"):
        compare_step(restored, state)
    path = tmp_path / "native.h5"
    write_checkpoint(path, state)
    with h5py.File(path, "r+") as f:
        f["n_sons"] = np.full(len(state.vertex), 4)
    with pytest.raises(ValueError, match="Native JOREK refinement"):
        load_restart(path)


def test_local_patch_approaches_uniform_jorek_control():
    # JOREK 638fdb26833e6369143ccdd49384cefa8d14027b. See docs/refinement.md
    # for the two conforming Fortran runs. Each column samples three times.
    # Rows are changes of psi and zj at node 60, u at 49 and kinetic energy.
    coarse_ref = np.array(
        [
            [-2.693570574031e-6, -8.442481250703e-6, -1.172469726124e-5],
            [-0.02071115662184, -0.01752502659015, -0.01668530277217],
            [-1.482130182201e-8, -3.284321708846e-8, -1.893533540303e-8],
            [6.362952914518e-11, 1.796100453896e-10, 5.128436192253e-11],
        ]
    )
    fine_ref = np.array(
        [
            [-1.094400796875e-6, -4.457889561493e-6, -7.854365880966e-6],
            [-0.01691762607840, -0.01544575862840, -0.01384159663001],
            [-1.524892198171e-8, -3.274775490521e-8, -1.648913660248e-8],
            [1.540671943786e-10, 1.999196719820e-10, 9.123275963478e-11],
        ]
    )
    case = DATA / "trajectories/rectangle_199"
    state = load_restart(case / "initial.h5")
    initial = replace(
        state,
        values=state.values[:, :1].copy(),
        deltas=state.deltas[:, :1].copy(),
        n_tor=1,
        n_plane=1,
        tstep=20.0,
    )
    initial.values[60, 0, 0, 0] += 1e-4
    config = load_namelist(case / "input", initial)
    base = bezier_space(initial)

    def run(current):
        samples = []
        session = SolverSession(config.iter_precon, config.max_steps_no_update)
        for step in range(1, 4):
            current, info = advance(
                current,
                batch_size=8,
                device_assembly=False,
                solver_session=session,
                check_linear_residual=True,
                require_positive=True,
                **config.solver_options,
            )
            assert current.t_now == step * 20.0 and info.linear_residual.relative < 1e-8
            change = current.values[:121, 0, 0] - initial.values[:, 0, 0]
            samples.append(
                [change[60, 0], change[60, 2], change[49, 1], modal_energies(current)[1, 0]]
            )
        assert session.factorizations == 1
        return np.array(samples).T, change[:, :3]

    cells = np.arange(100).reshape(10, 10)
    local = base.refine(cells[2:8, 2:8].ravel())
    assert len(local.hanging) == 24 and len(local.mesh.vertex) == 208
    coarse, coarse_change = run(initial)
    patch, patch_change = run(local.prolong_restart(initial))
    fine, fine_change = run(base.refine(cells.ravel()).prolong_restart(initial))
    np.testing.assert_allclose(coarse, coarse_ref, rtol=1e-6, atol=0)
    np.testing.assert_allclose(fine, fine_ref, rtol=1e-6, atol=0)
    np.testing.assert_allclose(patch[:3], fine_ref[:3], rtol=0.01, atol=0)
    np.testing.assert_allclose(patch[3], fine_ref[3], rtol=0.13, atol=0)
    # Also compare signed changes of psi, u and zj at *all* 121 common
    # vertices with the independently checked uniform JOREX solution.
    coarse_error = np.linalg.norm(coarse_change - fine_change, axis=0)
    patch_error = np.linalg.norm(patch_change - fine_change, axis=0)
    assert np.all(patch_error < 0.5 * coarse_error)
