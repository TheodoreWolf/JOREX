"""Step-doubling error estimates and positivity floors on host and device."""

from dataclasses import replace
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
    load_namelist,
    load_restart,
)
from jorex.solvers.positivity import PositivityError, positive_bounds
from jorex.stepping.stepper import _is_positive_device

DATA = Path(__file__).parent / "data"


class Euler:
    """Step y' = y with a finite solve at every step size."""

    initial_index = 0
    initial_time = 0.0
    initial_flux_width = 0.0
    default_dt = 1.0
    adaptive_step = DeviceStepper.adaptive_step
    rollout_until = DeviceStepper.rollout_until
    _retry = DeviceStepper._retry

    def _resolve_physics(self, physics):
        return None

    def _uses_gear(self, physics):
        return False

    def _step_with_width(self, values, deltas, dt, previous, width, physics, time):
        return values * (1 + dt), values * dt, width + 1


def test_error_rejection_and_discrete_derivative():
    control = AdaptiveTime(error_atol=0.02, require_positive=False)

    def step(y):
        return Euler().adaptive_step(y, jnp.float64(0.0), control=control, return_history=True)

    # The defect is y*dt**2/4. At y=1 it first fits at dt=1/4.
    v, d, dt, attempts, ok, hist = jax.jit(step)(1.0)
    assert ok and attempts == 3 and dt == 0.25 and d == 0.25 and v == 1.25
    assert hist.previous_dt == hist.time == 0.25 and hist.initial_flux_width == 1
    assert jax.grad(lambda y: step(y)[0])(1.0) == pytest.approx(1.25)


@pytest.mark.parametrize("implementation", ["scan", "while_loop"])
def test_tighter_tolerance_reduces_global_error(implementation):
    def solve(tol):
        v, _, t, n, _, stats = Euler().rollout_until(
            jnp.float64(1),
            jnp.float64(0),
            t_end=1.0,
            max_steps=32,
            return_stats=True,
            implementation=implementation,
            adaptive=AdaptiveTime(error_rtol=tol, error_atol=1e-15, require_positive=False),
        )
        assert t == 1.0 and stats["reached_end"]
        ratios = np.asarray(stats["local_error_ratio"][:n])
        assert np.all((ratios > 0) & (ratios <= 1))
        return abs(float(v) - np.e), int(n)

    loose, n = solve(0.2)
    tight, m = solve(0.002)
    assert tight < loose / 3 and m > n


@pytest.mark.parametrize(
    "kwargs",
    [
        {"error_rtol": -1},
        {"error_atol": 0},
        {"error_atol": np.nan},
        {"density_floor": -0.1},
        {"temperature_floor": 0.01, "require_positive": False},
        {"bernstein": True, "require_positive": False},
    ],
)
def test_invalid_error_policy(kwargs):
    with pytest.raises(ValueError):
        AdaptiveTime(**kwargs)


def test_probes_chain_gear_width_and_clock_without_committing_them():
    class Driven(Euler):
        initial_index = 2
        initial_time = 10.0

        def _uses_gear(self, physics):
            return True

        def _step_with_width(self, values, deltas, dt, previous, width, physics, time):
            change = dt * (time + previous + width + deltas)
            return values + change, change, width + 1

    _, _, _, n, _, stats = Driven().rollout_until(
        jnp.float64(1),
        jnp.float64(2),
        t_end=11.0,
        previous_dt=3.0,
        max_steps=1,
        return_stats=True,
        adaptive=AdaptiveTime(error_atol=5, require_positive=False),
    )
    # Full increment 15, half increments 7.5 and 9.75.
    assert n == 1 and stats["local_error_ratio"][0] == pytest.approx(2.25 / 5)
    assert stats["history"].previous_dt == 1
    assert stats["history"].initial_flux_width == 1


def test_thermal_floor_and_between_plane_device_guard():
    state = load_restart(DATA / "tear710_initial.h5")
    v = np.zeros_like(state.values[:4])
    v[:, 0, 0, -2:] = 1
    v[:, 1:, 0, -1] = 0.65
    state = replace(state, values=v, vertex=np.arange(4)[None], size=np.ones((1, 4, 4)))
    floor = AdaptiveTime(temperature_floor=0.1)
    with pytest.raises(PositivityError, match="temperature"):
        positive_bounds(state, temperature_floor=0.1)
    assert positive_bounds(state, temperature_floor=0.05).temperature > 0.05
    args = (jnp.asarray(v), state.vertex, state.size, 4, state.layout)
    assert _is_positive_device(*args, control=floor)
    assert not _is_positive_device(*args, control=replace(floor, bernstein=True))

    # Rounding counterexample: mean=1.25 with cosines -1 and -2^-53 has true
    # minimum 0.25 - 2^-53 < 0.25 - 3e-17, so the device Bernstein check must
    # not falsely accept a floor above the true minimum.
    v_round = np.zeros((4, 5, 4, state.values.shape[-1]))
    v_round[:, 0, 0, -2] = 1.0
    v_round[:, 0, 0, -1] = 1.25
    v_round[:, 1, 0, -1] = -1.0
    v_round[:, 3, 0, -1] = -(2.0**-53)
    tight = AdaptiveTime(temperature_floor=0.25 - 3e-17, bernstein=True)
    assert not _is_positive_device(
        jnp.asarray(v_round), state.vertex, state.size, 8, state.layout, control=tight
    )

    # Multi-element meshes (e.g. 2 and 16 elements) with distinct vertex
    # magnitudes must broadcast the Bernstein margin cleanly without shape errors.
    full = load_restart(DATA / "tear710_initial.h5")
    for n_elem in (2, 16):
        verts = full.vertex[:n_elem]
        sizes = full.size[:n_elem]
        scaled = full.values.copy()
        scaled[:, 0, 0, -2:] = np.linspace(1.0, 2.0, len(scaled))[:, None]
        scaled[:, 1:, 0, -1] = 0.05
        assert _is_positive_device(
            jnp.asarray(scaled),
            verts,
            sizes,
            full.n_plane,
            full.layout,
            control=AdaptiveTime(temperature_floor=0.5, bernstein=True),
        )
        assert not _is_positive_device(
            jnp.asarray(scaled),
            verts,
            sizes,
            full.n_plane,
            full.layout,
            control=AdaptiveTime(temperature_floor=1.5, bernstein=True),
        )


def test_adaptive_retries_midpoint_assembly_error(monkeypatch):
    import jorex.stepping.timestep as ts
    from jorex.core.layout import StateGeometryError

    state = load_restart(DATA / "kink_begin.h5")
    real_advance = ts.advance

    # Host assembly (device_assembly=False) recovers when a trial midpoint fails
    # magnetic-surface / flux geometry validation.
    def flaky_advance(cur, *args, tstep=None, **kwargs):
        if cur.index_now > state.index_now and tstep == 10.0:
            raise StateGeometryError("Could not find nested bootstrap surfaces")
        return real_advance(cur, *args, tstep=tstep, **kwargs)

    monkeypatch.setattr(ts, "advance", flaky_advance)
    updated, info, attempts = advance_adaptive(
        state,
        tstep=20.0,
        physics=FullMHD(),
        batch_size=8,
        device_assembly=False,
        control=AdaptiveTime(error_rtol=0, error_atol=1, max_retries=2),
    )
    assert attempts == 2 and updated.tstep == 10.0 and info.local_error_ratio is not None

    # Invalid geometry on the initial state itself must fail immediately without
    # wasting retries.
    initial_calls = 0

    def bad_initial(cur, *args, tstep=None, **kwargs):
        nonlocal initial_calls
        initial_calls += 1
        raise StateGeometryError("Expected the magnetic axis below the boundary flux")

    monkeypatch.setattr(ts, "advance", bad_initial)
    with pytest.raises(StateGeometryError, match="magnetic axis"):
        advance_adaptive(
            state,
            tstep=20.0,
            physics=FullMHD(),
            batch_size=8,
            control=AdaptiveTime(max_retries=3),
        )
    assert initial_calls == 1

    # Fixed Model 199 ordered_inputs raises StateGeometryError on inverted flux.
    from jorex.core.ordered_inputs import ordered_inputs

    tear = load_restart(DATA / "tear_begin.h5")
    flat = replace(tear, values=np.zeros_like(tear.values))
    with pytest.raises(StateGeometryError, match="magnetic axis"):
        ordered_inputs(flat)

    # Newton trial assembly hitting StateGeometryError backtracks rather than
    # leaking out as an unretriable initial-state geometry error.
    from jorex.solvers.newton import NewtonOptions

    monkeypatch.setattr(ts, "advance", real_advance)
    real_step_system = ts._step_system
    tripped = False

    def flaky_newton_system(cur, *args, **kwargs):
        nonlocal tripped
        if not tripped and not np.array_equal(cur.values, tear.values):
            tripped = True
            raise StateGeometryError("Expected the magnetic axis below the boundary flux")
        return real_step_system(cur, *args, **kwargs)

    monkeypatch.setattr(ts, "_step_system", flaky_newton_system)
    updated_newton, newton_info, newton_attempts = advance_adaptive(
        tear,
        tstep=10.0,
        physics=None,
        batch_size=8,
        newton=NewtonOptions(max_iterations=3, max_backtracks=3),
        control=AdaptiveTime(max_retries=2),
    )
    assert (
        tripped
        and newton_attempts == 1
        and newton_info.newton is not None
        and newton_info.newton.damping[0] < 1.0
    )
    assert updated_newton.index_now == tear.index_now + 1


def test_cli_equilibrium_only_floors_and_error_guards(tmp_path, monkeypatch, capsys):
    import sys

    from jorex.cli import main

    out = tmp_path / "eq.h5"
    namelist = DATA / "neutral600/1t.input"
    base = [
        "jorex",
        "--model",
        "600",
        "--neutrals",
        "--namelist",
        str(namelist),
        "--equilibrium-only",
        "--output",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", [*base, "--error-rtol", "1e-3"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0 and "equilibrium-only" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [*base, "--density-floor", "1e6"])
    with pytest.raises(PositivityError, match="density"):
        main()
    assert not out.exists()


def test_live_local_error_rejection_rolls_back_session():
    state = load_restart(DATA / "kink_begin.h5")
    args = {"physics": FullMHD(), "batch_size": 8}
    session = SolverSession()
    before = session.reuse_history()
    with pytest.raises(StepRejected):
        advance_adaptive(
            state,
            tstep=20.0,
            solver_session=session,
            **args,
            control=AdaptiveTime(error_rtol=0, error_atol=1e-28, max_retries=0),
        )
    assert session.reuse_history() == before
    new, info, count = advance_adaptive(
        state,
        tstep=20.0,
        solver_session=session,
        **args,
        control=AdaptiveTime(error_rtol=0, error_atol=1),
    )
    direct, _ = advance(state, tstep=20.0, **args)
    assert count == 1 and session.factorizations == 1
    assert 0 < info.local_error_ratio < 1
    np.testing.assert_allclose(new.values, direct.values, atol=1.0e-15)
    assert new.index_now == state.index_now + 1


def test_two_temperature_step_shortens_on_error():
    state = load_restart(DATA / "trajectories/exchange_750/initial.h5")
    physics = load_namelist(DATA / "stabilization_750/control.input", state).physics
    session = SolverSession()
    # The full step converges but exceeds the local tolerance. The two
    # estimates from the same initial state bracket the acceptance threshold.
    control = AdaptiveTime(error_rtol=1e-3, error_atol=1e-8, max_retries=1)
    retry, check, count = advance_adaptive(
        state,
        tstep=0.00625,
        solver_session=session,
        physics=physics,
        batch_size=2,
        control=control,
    )
    assert count == 2 and 0 < check.local_error_ratio <= 1
    assert retry.tstep == 0.003125
    assert retry.index_now == state.index_now + 1 and retry.t_now == state.t_now + retry.tstep
    assert session.factorizations == 1
