"""Transported ECCD fields, signed toroidal phase, and JOREK 305/306 controls."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import initialize_from_namelist
from jorex.stepping.actuators import ECCD, Actuators, advance_actuators, prepare_actuators
from jorex.stepping.eccd import CurrentState, CurrentSystem

DATA = Path(__file__).parent / "data/eccd"
MODELS = [(305, (0.55,)), (306, (1.8, 0.25))]


@pytest.fixture(scope="module")
def initial():
    return initialize_from_namelist(
        DATA / "plasma.input",
        303,
        n_tor=3,
        n_plane=4,
        seeds={"psi": (1e-4, -2e-4), "vpar": (3e-4, 1e-4), "rho": (0.001, 0.002)},
    )


@pytest.mark.parametrize("model,decay", MODELS)
def test_current_rows_with_fortran_flux_increments(initial, model, decay):
    # Isolate the current equations, including every spatial derivative DOF.
    state, cfg = initial
    drive = ECCD(10.0, 0.45, 0.13, 0.3, decay=decay, parallel_velocity=25.0)
    with np.load(DATA / "history.npz") as archive:
        increments = archive[f"m{model}_increments"]
    for dt, delta in zip(cfg.timesteps, increments, strict=True):
        op = CurrentSystem(state, cfg.physics, drive, drive.amplitude, dt, state.tstep)
        flux = delta[..., 0]
        expected = np.moveaxis(delta[..., 1:], -1, 0)
        error = op.increment(flux) - expected
        assert np.linalg.norm(error) < 1e-10 * np.linalg.norm(expected)
        assert np.linalg.norm(error[:, :, 1:]) < 1e-7 * np.linalg.norm(expected[:, :, 1:])
        drive = replace(drive, fields=CurrentState(op.values + expected, expected))
        values = state.values.copy()
        values[..., 0] += flux
        state = replace(state, values=values, tstep=dt, index_now=state.index_now + 1)


@pytest.mark.parametrize("model,decay", MODELS)
def test_eccd_fortran_trajectories(initial, model, decay):
    start, cfg = initial
    actual = {}
    with np.load(DATA / "history.npz") as archive:
        ref = {k: archive[f"m{model}_{k}"] for k in ("on", "static", "off")}
    for label, amplitude, speed in (("on", 0.3, 25.0), ("static", 0.3, 0.0), ("off", 0.0, 25.0)):
        drive = ECCD(10.0, 0.45, 0.13, amplitude, decay=decay, parallel_velocity=speed)
        state, memory = start, Actuators(eccd=(drive,))
        history = []
        for dt in cfg.timesteps:
            previous = memory.eccd[0].fields
            step = advance_actuators(
                state, memory, tstep=dt, batch_size=8, device_assembly=False, **cfg.solver_options
            )
            state, memory = step.plasma, step.actuators
            fields = memory.eccd[0].fields
            old = 0 if previous is None else previous.values
            np.testing.assert_array_equal(fields.values, old + fields.deltas)
            np.testing.assert_array_equal(
                step.sources.parallel.increment, fields.deltas.sum(axis=0)
            )
            history.append(
                np.concatenate((state.values, np.moveaxis(fields.values, 0, -1)), axis=-1)[:, :, 0]
            )
        actual[label] = np.stack(history)
        for i, field in enumerate(start.fields):
            diff = actual[label][..., i] - ref[label][..., i]
            delta = ref[label][..., i] - start.values[:, :, 0, i]
            assert np.linalg.norm(diff) < 5e-7 * np.linalg.norm(delta), (label, field)
    assert not actual["off"][..., 7:].any()
    # A toroidally symmetric source acquires signed n=1 components through
    # the perturbed magnetic field. Check each branch before summing currents.
    for i in range(len(decay)):
        for modes in (slice(0, 1), slice(1, None)):
            expected = ref["on"][:, :, modes, 7 + i]
            assert np.linalg.norm(expected) > 1e-6
            error = actual["on"][:, :, modes, 7 + i] - expected
            assert np.linalg.norm(error) < 1e-7 * np.linalg.norm(expected)
    for label in ("off", "static"):
        effect = actual["on"] - actual[label]
        expected = ref["on"] - ref[label]
        assert np.linalg.norm(expected[..., 0]) > 1e-9
        # The secondary density and temperature responses are tiny, down
        # to 1e-16 in normalized T. Subtracting the controls loses digits.
        limits = [1e-6] * 4 + [1e-2, 1e-2, 1e-4] + [1e-6] * len(decay)
        for i, tolerance in enumerate(limits):
            assert np.linalg.norm(effect[..., i] - expected[..., i]) < tolerance * np.linalg.norm(
                expected[..., i]
            ), (model, label, i)


def test_toroidal_advection_and_variable_gear(initial):
    start, cfg = initial
    # j = R cos(3 phi) gives b.grad j = +3 sin(3 phi) for F0 < 0.
    # With theta=0 this exact derivative is in the cubic trial space.
    s = replace(start, values=np.zeros_like(start.values), index_now=2, n_period=3)
    p = replace(cfg.physics, theta=0.0, zeta=0.3, f0=-10.0)
    j = np.zeros((1, *s.values.shape[:-1]))
    j[0, :, 1] = s.x[:, :, 0]
    history = np.zeros_like(j)
    history[0, :, 0, 0] = 0.05
    ec = ECCD(
        10.0, 0.5, 0.1, 0.0, decay=(0.2,), parallel_velocity=1.7, fields=CurrentState(j, history)
    )
    dt = 0.2
    system = CurrentSystem(s, p, ec, 0.0, dt, s.tstep)
    delta = system.increment(s.values[..., 0])
    zeta = p.zeta * 2 * dt / (dt + s.tstep)
    expected = history * zeta * dt / s.tstep - dt * 0.2 * j
    expected[0, :, 2, 0] += dt * 3 * 1.7
    np.testing.assert_allclose(delta, expected / (1 + zeta), atol=2e-11)


def test_flux_column_and_validation(initial):
    s, cfg = initial
    p = cfg.physics
    # Differentiate the explicit force at fixed j and compare with the
    # implicit flux column. Exaggerate B_pol to resolve the |B| derivative.
    j = s.values[None, ..., 4].copy()
    ec = ECCD(
        10.0,
        0.4,
        0.1,
        0.2,
        decay=(0.5,),
        parallel_velocity=1.0,
        fields=CurrentState(j, np.zeros_like(j)),
    )
    p = replace(p, f0=0.7)

    def system(scale):
        values = s.values.copy()
        values[..., 0] *= scale
        return CurrentSystem(replace(s, values=values), p, ec, 0.2, s.tstep, s.tstep)

    eps = 1e-5
    rhs_diff = system(1 + eps).systems[0][2] - system(1 - eps).systems[0][2]
    op = system(1.0)
    packed = s.values[..., 0].transpose(0, 2, 1).reshape(-1, s.n_tor)[op.mapping].ravel()
    tangent = op.systems[0][1] @ packed
    assert np.linalg.norm(tangent) > 1e-6
    np.testing.assert_allclose(tangent, p.theta * rhs_diff / (2 * eps), atol=5e-10)
    with pytest.raises(ValueError, match="advance_actuators"):
        prepare_actuators(s, Actuators(eccd=(ec,)), physics=p)
    with pytest.raises(ValueError, match="decay rates"):
        advance_actuators(s, Actuators(eccd=(replace(ec, decay=()),)), physics=p)
    with pytest.raises(ValueError, match="shape"):
        advance_actuators(s, Actuators(eccd=(replace(ec, decay=(1.0, 0.5)),)), physics=p)
