"""Compare changed timesteps to independent Fortran checkpoints, including Gear history."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model199 import ReducedMHD
from jorex.models.model710 import FullMHD, GearStep
from jorex.solvers.linear import SolverSession
from jorex.stepping.timestep import advance, prepare_stepper

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("case", ["gear", "reduced"])
def test_changed_step_against_fortran(case):
    gear = case == "gear"
    p = FullMHD(theta=1.0, zeta=0.5) if gear else None
    dt = (125.0, 250.0, 250.0) if gear else (1500.0,)
    setup = DATA / ("kink_begin.h5" if gear else "tear_begin.h5")
    state = expected = load_restart(setup)
    session = SolverSession(iter_precon=10 if gear else 22)
    with np.load(DATA / "variable_steps.npz") as oracle:
        for j, step in enumerate(dt):
            state, info = advance(
                state,
                physics=p,
                solver_session=session,
                tstep=step,
                batch_size=8,
                check_linear_residual=True,
                require_positive=True,
            )
            k = expected.index_now + 1
            delta = oracle[case + str(k)]
            expected = replace(
                expected,
                index_now=k,
                t_now=expected.t_now + step,
                tstep=step,
                values=expected.values + delta,
                deltas=delta,
            )
            assert session.factorizations == min(j + 1, 2)
            assert info.iterations == ((2, 2, 6)[j] if gear else 45)
            observed = compare_step(state, expected, atol=1e-10, b1_rtol=1e-6)
            print(case, k, info.iterations, observed)


def test_gear_normalization_uses_the_saved_step():
    terms = GearStep.from_steps(0.5, 125.0, 300.0)
    assert terms.zeta == 125.0 / 425.0
    assert terms.previous == 300.0
    assert terms.history(1.5, 125.0) == 1.5 * terms.zeta * 125.0 / 300.0
    assert GearStep.from_steps(0.5, 250.0, 125.0).zeta == 2 / 3


def test_decimal_gear_restart_against_fortran():
    start = load_restart(DATA / "kink_ramp17.h5")
    assert start.tstep == 0.01 and start.restart_tstep == 0.009999999999999995
    params = FullMHD(theta=1.0, zeta=0.5)
    session = SolverSession(iter_precon=10)
    state, result = advance(
        start, physics=params, batch_size=8, solver_session=session, restart_history=True
    )
    assert result.iterations == 1
    with np.load(DATA / "variable_steps.npz") as oracle:
        delta = oracle["ramp18"]
    expected = replace(
        start, index_now=18, t_now=start.t_now + 0.01, values=start.values + delta, deltas=delta
    )
    print("ramp", compare_step(state, expected, atol=1e-15))

    # DeviceStepper step/adaptive_step with restart_history=True match advance().
    stepper = prepare_stepper(start, physics=params, batch_size=8)
    v_step, d_step, h_step = jax.jit(
        lambda v, d: stepper.step(v, d, restart_history=True, return_history=True)
    )(jnp.asarray(start.values), jnp.asarray(start.deltas))
    np.testing.assert_allclose(np.asarray(d_step), delta, rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(v_step), expected.values, rtol=0, atol=1e-15)
    np.testing.assert_allclose(float(h_step.previous_dt), start.tstep, rtol=0, atol=0)
    np.testing.assert_allclose(float(h_step.time), expected.t_now, rtol=0, atol=1e-15)


def test_device_stepper_gear_defaults_and_chaining():
    start = load_restart(DATA / "kink_begin.h5")
    assert (start.index_now, start.tstep) == (21, 300.0)
    params = FullMHD(theta=1.0, zeta=0.5)
    stepper = prepare_stepper(start, physics=params, batch_size=8)
    with np.load(DATA / "variable_steps.npz") as oracle:
        gear22 = oracle["gear22"]
        gear23 = oracle["gear23"]

    v0, d0 = jnp.asarray(start.values), jnp.asarray(start.deltas)
    # Omitting previous_dt on a nonzero restart uses default_dt == 300.0.
    v1, d1, h1 = jax.jit(lambda v, d, dt: stepper.step(v, d, dt, return_history=True))(
        v0, d0, 125.0
    )
    np.testing.assert_allclose(np.asarray(d1), gear22, rtol=0, atol=1e-10)
    assert bool(h1.has_previous)
    np.testing.assert_allclose(float(h1.previous_dt), 125.0, rtol=0, atol=0)
    np.testing.assert_allclose(float(h1.time), start.t_now + 125.0, rtol=0, atol=1e-12)

    # adaptive_step uses the same restart previous_dt=300.0 across trials.
    av1, ad1, used, attempts, ok, ah1 = jax.jit(
        lambda v, d, dt: stepper.adaptive_step(v, d, dt, max_retries=2, return_history=True)
    )(v0, d0, 125.0)
    assert bool(ok) and int(attempts) == 1 and float(used) == 125.0
    np.testing.assert_allclose(np.asarray(ad1), gear22, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(av1), np.asarray(v1), rtol=0, atol=1e-14)
    np.testing.assert_allclose(float(ah1.previous_dt), 125.0, rtol=0, atol=0)

    # Chaining step -> rollout via StepperHistory preserves previous_dt=125.0 for step 23.
    v2, d2, _, h2 = jax.jit(
        lambda v, d, h: stepper.rollout(v, d, steps=1, dt=250.0, history=h, return_history=True)
    )(v1, d1, h1)
    np.testing.assert_allclose(np.asarray(d2), gear23, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(v2), np.asarray(v1) + gear23, rtol=0, atol=1e-10)
    np.testing.assert_allclose(float(h2.previous_dt), 250.0, rtol=0, atol=0)
    np.testing.assert_allclose(float(h2.time), start.t_now + 375.0, rtol=0, atol=1e-12)

    # Explicit previous_dt on rollout also matches step 23.
    _, d2_explicit, _ = jax.jit(
        lambda v, d: stepper.rollout(v, d, steps=1, dt=250.0, previous_dt=125.0)
    )(v1, d1)
    np.testing.assert_allclose(np.asarray(d2_explicit), np.asarray(d2), rtol=0, atol=1e-14)

    # Reduced MHD step() also defaults omitted previous_dt to default_dt on nonzero restarts.
    red = load_restart(DATA / "tear_begin.h5")
    assert red.index_now > 0
    red_phys = ReducedMHD.tearing(theta=1.0, zeta=0.5)
    red_ref, _ = advance(red, physics=red_phys, tstep=1500.0, batch_size=8, gmres_rtol=1e-11)
    red_stepper = prepare_stepper(red, physics=red_phys, batch_size=8, gmres_rtol=1e-11)
    rv, rd = jax.jit(red_stepper.step)(jnp.asarray(red.values), jnp.asarray(red.deltas), 1500.0)
    np.testing.assert_allclose(np.asarray(rv), red_ref.values, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(np.asarray(rd), red_ref.deltas, rtol=1e-12, atol=1e-13)
