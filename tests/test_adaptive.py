"""Step rejection, recovery, Gear bookkeeping and differentiation."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    AdaptiveTime,
    DeviceStepper,
    FullMHD,
    SolverSession,
    StepRejected,
    advance,
    advance_adaptive,
    load_restart,
)
from jorex.timestep import main

DATA = Path(__file__).parent / "data"


class _RetryProblem:
    """A scalar solve which fails for dt > 1 and grows its acceptance region."""

    initial_index = 0
    boundary_load = None
    initial_flux_width = 0.0
    default_dt = 2.0
    default_prev_dt = 2.0
    rollout_until = DeviceStepper.rollout_until
    _retry = DeviceStepper._retry

    def _resolve_physics(self, physics):
        return None

    def _uses_gear(self, physics):
        return True

    def _step_with_width(self, values, deltas, dt, previous, width, physics, time):
        # A bad attempt also returns a corrupted width. It must not be reused.
        ok = dt <= 1.0 + values
        return (
            jnp.where(ok, values + dt, jnp.nan),
            previous + width,
            jnp.where(ok, width + 1.0, -10.0),
        )


@pytest.mark.parametrize("implementation", ["scan", "while_loop"])
def test_bounded_retry_recovers_grows_and_differentiates(implementation):
    stepper = _RetryProblem()

    def run(t_end):
        return stepper.rollout_until(
            jnp.float64(0.0),
            jnp.float64(0.0),
            t_end=t_end,
            dt=2.0,
            max_steps=8,
            implementation=implementation,
            return_stats=True,
            adaptive=AdaptiveTime(growth=1.5, require_positive=False),
        )

    v, d, t, n, history, stats = jax.jit(run)(4.0)
    assert t == 4 and n == 3 and v == 4 and d == 3.5
    assert bool(stats["converged"]) and bool(stats["reached_end"])
    np.testing.assert_array_equal(stats["attempts"][:3], [2, 1, 1])
    np.testing.assert_array_equal(stats["tsteps"][:3], [1.0, 1.5, 1.5])
    np.testing.assert_array_equal(history[:3], [1.0, 2.5, 4.0])
    assert jax.grad(lambda end: run(end)[0])(4.0) == pytest.approx(1.0)
    # A clipped last step may fail and require more than one accepted step.
    _, _, t, n, _, stats = run(1.8)
    assert n == 2 and t == 1.8 and stats["reached_end"]


def test_exhausted_retries_do_not_consume_time_or_state():
    result = _RetryProblem().rollout_until(
        jnp.float64(0.0),
        jnp.float64(7.0),
        t0=4.0,
        t_end=10.0,
        max_steps=4,
        adaptive=AdaptiveTime(max_retries=0, require_positive=False),
        return_stats=True,
    )
    v, d, t, n, _, stats = result
    assert v == 0 and d == 7 and n == 0 and t == 4 and not stats["reached_end"]
    assert not stats["converged"] and stats["attempts"][0] == 1
    assert not np.any(stats["accepted"])


@pytest.mark.parametrize(
    "bad", [{"max_retries": -1}, {"backoff": 1.0}, {"growth": 0.5}, {"growth": np.nan}]
)
def test_invalid_recovery_policy(bad):
    with pytest.raises(ValueError):
        AdaptiveTime(**bad)


def test_live_gmres_retry_and_session_rollback():
    state = load_restart(DATA / "kink_begin.h5")
    session = SolverSession(10)
    initial = session.reuse_history()
    settings = {
        "physics": FullMHD(),
        "batch_size": 8,
        "gmres_restart": 4,
        "max_iter": 3,
        "gmres_rtol": 1.0e-10,
    }
    with pytest.raises(StepRejected, match="after 1 attempts"):
        advance_adaptive(
            state,
            tstep=1200.0,
            solver_session=session,
            control=AdaptiveTime(max_retries=0),
            **settings,
        )
    assert session.reuse_history() == initial
    new, _, count = advance_adaptive(
        state, tstep=1200.0, solver_session=session, control=AdaptiveTime(max_retries=6), **settings
    )
    assert 1 < count <= 7 and session.factorizations == 1
    assert new.tstep == 1200.0 * 0.5 ** (count - 1) and new.t_now == state.t_now + new.tstep
    direct, _ = advance(state, tstep=new.tstep, **settings)
    np.testing.assert_allclose(new.values, direct.values, atol=1.0e-15)
    # A configuration error must surface without retrying it.
    with pytest.raises(ValueError, match="positive timestep"):
        advance_adaptive(state, tstep=-1.0, **settings)


def test_adaptive_cli_clips_last_step(monkeypatch, tmp_path):
    initial = load_restart(DATA / "kink_begin.h5")
    out = tmp_path / "final.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex.timestep",
            str(DATA / "kink_begin.h5"),
            "--case",
            "kink_circ_710",
            "--adaptive",
            "--tstep",
            "1200",
            "--t-end",
            str(initial.t_now + 1250),
            "--batch-size",
            "8",
            "--output",
            str(out),
            "--vtk",
            str(tmp_path / "final.vtk"),
        ],
    )
    main()
    final = load_restart(out)
    assert final.t_now == initial.t_now + 1250 and final.tstep == 50.0
    with (tmp_path / "final.vtk").open("rb") as stream:
        assert stream.readline().startswith(b"# vtk DataFile")
        assert f"step {final.index_now}  t={final.t_now:.16g}" in stream.readline().decode()


def test_driven_retries_use_the_last_accepted_time():
    class TimedProblem(_RetryProblem):
        boundary_load = object()
        initial_time = 14.0

        def _step_with_width(self, values, deltas, dt, previous, width, physics, time):
            # An exact scalar integral of a time-dependent boundary drive.
            change = dt * (time + dt / 2)
            return jnp.where(dt > 1.0, jnp.nan, values + change), change, width

    stepper = TimedProblem()

    def run(t):
        return stepper.rollout_until(
            jnp.float64(0),
            jnp.float64(0),
            t_end=t,
            dt=2.0,
            max_steps=5,
            return_stats=True,
            adaptive=AdaptiveTime(growth=2.0, require_positive=False),
        )

    v, _, t, n, history, stats = jax.jit(run)(16.5)
    assert t == 16.5 and n == 3
    assert v == (t**2 - 14**2) / 2.0
    np.testing.assert_allclose(history[:3], [14.5, 26.03125, 38.125])
    np.testing.assert_array_equal(stats["attempts"][:3], [2, 2, 1])
