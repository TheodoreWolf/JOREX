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
from jorex.cli import main

DATA = Path(__file__).parent / "data"


class _RetryProblem:
    """A scalar solve which fails for dt > 1 and grows its acceptance region."""

    initial_index = 0
    initial_time = 0.0
    boundary_load = None
    initial_flux_width = 0.0
    default_dt = 2.0
    default_prev_dt = 2.0
    step = DeviceStepper.step
    adaptive_step = DeviceStepper.adaptive_step
    rollout = DeviceStepper.rollout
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
            "jorex",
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


def test_rollout_until_defaults_t0_to_initial_time_and_chains_history():
    class RestartedProblem(_RetryProblem):
        initial_index = 5
        initial_time = 10.0
        default_dt = 3.0
        default_prev_dt = 2.5

        def _step_with_width(self, values, deltas, dt, previous, width, physics, time):
            ok = (dt > 0) & jnp.isfinite(dt) & (dt <= 1.0)
            return (
                jnp.where(ok, values + dt, jnp.nan),
                jnp.where(ok, previous, jnp.nan),
                jnp.where(ok, jnp.where(width > 0, width, 4.5), jnp.nan),
            )

    stepper = RestartedProblem()
    # Without boundary_load or explicit t0, rollout_until still starts at initial_time.
    v1, d1, t1, n1, _, stats1 = jax.jit(
        lambda: stepper.rollout_until(
            jnp.float64(0.0),
            jnp.float64(0.0),
            t_end=11.0,
            dt=2.0,
            max_steps=4,
            adaptive=AdaptiveTime(max_retries=2, require_positive=False),
            return_stats=True,
        )
    )()
    assert int(n1) == 1 and float(t1) == 11.0 and float(v1) == 1.0
    # Trial 0 (dt=2) failed, trial 1 (dt=1) succeeded using saved default_dt=3.0.
    assert float(d1) == 3.0
    h1 = stats1["history"]
    assert bool(h1.has_previous)
    assert float(h1.previous_dt) == 1.0
    assert float(h1.initial_flux_width) == 4.5
    assert float(h1.time) == 11.0

    # Chaining adaptive_step and rollout_until preserves previous_dt, width, and time.
    v2, d2, used2, att2, ok2, h2 = jax.jit(
        lambda v, d, h: stepper.adaptive_step(
            v,
            d,
            2.0,
            max_retries=2,
            require_positive=False,
            history=h,
            return_history=True,
        )
    )(v1, d1, h1)
    assert bool(ok2) and int(att2) == 2 and float(used2) == 1.0
    assert float(v2) == 2.0 and float(d2) == 1.0
    assert float(h2.previous_dt) == 1.0 and float(h2.time) == 12.0

    v3, d3, t3, n3, _, h3 = jax.jit(
        lambda v, d, h: stepper.rollout_until(
            v,
            d,
            t_end=12.5,
            dt=0.5,
            max_steps=4,
            history=h,
            return_history=True,
        )
    )(v2, d2, h2)
    assert int(n3) == 1 and float(t3) == 12.5 and float(v3) == 2.5 and float(d3) == 1.0
    assert float(h3.previous_dt) == 0.5 and float(h3.time) == 12.5

    # Failed adaptive_step keeps the previous StepperHistory intact.
    vf, df, usedf, _, okf, hf = jax.jit(
        lambda v, d, h: stepper.adaptive_step(
            v,
            d,
            2.0,
            max_retries=0,
            require_positive=False,
            history=h,
            return_history=True,
        )
    )(v3, d3, h3)
    assert not bool(okf) and float(usedf) == 0.0
    assert float(vf) == float(v3) and float(df) == float(d3)
    assert float(hf.previous_dt) == float(h3.previous_dt) and float(hf.time) == float(h3.time)


def test_stepper_rejects_nonpositive_and_nonfinite_dt():
    from jorex.models.model199 import ReducedMHD
    from jorex.stepping.timestep import prepare_stepper

    state = load_restart(DATA / "tear_begin.h5")
    stepper = prepare_stepper(state, physics=ReducedMHD.tearing(theta=1.0, zeta=0.5), batch_size=32)
    v0, d0 = jnp.asarray(state.values), jnp.asarray(state.deltas)

    bad_values = (0.0, -125.0, float("nan"), float("inf"))
    # Concrete invalid dt raises ValueError immediately across stepper entry points.
    for bad_dt in bad_values:
        with pytest.raises(ValueError, match="positive timestep"):
            stepper.step(v0, d0, bad_dt)
        with pytest.raises(ValueError, match="positive timestep"):
            stepper.adaptive_step(v0, d0, bad_dt)
        with pytest.raises(ValueError, match="positive timestep"):
            stepper.rollout(v0, d0, steps=1, dt=bad_dt)
        with pytest.raises(ValueError, match="positive timestep"):
            stepper.rollout_until(v0, d0, t_end=state.t_now + 100.0, dt=bad_dt, max_steps=2)
    with pytest.raises(ValueError, match="positive timestep"):
        stepper.rollout(v0, d0, steps=2, dt=np.array([100.0, -5.0]))
    with pytest.raises(ValueError, match="positive previous_dt"):
        stepper.step(v0, d0, 100.0, previous_dt=-10.0)

    # Compile each entry point once and verify traced invalid dt cannot silently succeed.
    jit_step = jax.jit(stepper.step)
    jit_rollout = jax.jit(lambda v, d, dt: stepper.rollout(v, d, steps=1, dt=dt, return_stats=True))
    jit_adaptive = jax.jit(lambda v, d, dt: stepper.adaptive_step(v, d, dt, max_retries=1))
    jit_until = jax.jit(
        lambda v, d, dt: stepper.rollout_until(
            v, d, t_end=state.t_now + 100.0, dt=dt, max_steps=2, return_stats=True
        )
    )

    for bad_dt in bad_values:
        dt_arg = jnp.float64(bad_dt)
        sv, sd = jit_step(v0, d0, dt_arg)
        assert bool(jnp.all(jnp.isnan(sv))) and bool(jnp.all(jnp.isnan(sd)))

        rv, rd, _, stats = jit_rollout(v0, d0, dt_arg)
        assert int(stats["status"][0]) != 0
        assert bool(jnp.all(jnp.isnan(rv))) and bool(jnp.all(jnp.isnan(rd)))

        av, ad, used, _, ok = jit_adaptive(v0, d0, dt_arg)
        assert not bool(ok) and float(used) == 0.0
        np.testing.assert_array_equal(np.asarray(av), state.values)
        np.testing.assert_array_equal(np.asarray(ad), state.deltas)

        uv, ud, ut, un, _, ustats = jit_until(v0, d0, dt_arg)
        assert not bool(ustats["converged"]) and int(un) == 0 and float(ut) == state.t_now
        np.testing.assert_array_equal(np.asarray(uv), state.values)
        np.testing.assert_array_equal(np.asarray(ud), state.deltas)
