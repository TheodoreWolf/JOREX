"""Fortran source probes, inventory closure, signed controls and timestep refinement."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import advance, initialize_from_namelist, load_namelist, load_restart
from jorex.diagnostics.integrals import _samples
from jorex.physics.actuators import parks_rate, spi_rate
from jorex.physics.two_temperature import _AMU, _MU_ZERO
from jorex.stepping.actuators import (
    ECCD,
    PID,
    Actuators,
    Gas,
    Pellet,
    Valve,
    Waveform,
    advance_actuators,
    prepare_actuators,
)

DATA = Path(__file__).parent / "data"
PORT = (10.5, 0.1, math.pi / 2)
SHARD = Pellet((10.5, 0.0, 0.0), (-500.0, 0.0, 100.0), 0.001, 0.21, 1.0)


@pytest.fixture(scope="module")
def neutral_case():
    s, cfg = initialize_from_namelist(
        DATA / "neutral600/1t.input", 600, neutrals=True, n_tor=3, n_plane=4
    )
    return s, cfg.physics


def test_feedback_drives_implicit_neutral_and_induction_equations(neutral_case):
    start, p = neutral_case
    dt = 0.01

    def signal(s):
        return np.max(s.values[:, 0, 0, -1])

    pid = PID(signal, Waveform((0.0,), (signal(start) + 0.001,)), kp=500.0, ki=20.0)
    gas = Gas(PORT, 0.2, 1.0, 1e24, command=pid)
    drive = ECCD(10.0, 0.4, 0.2, 0.1)
    control, _ = advance(start, physics=p, tstep=dt, batch_size=4)
    channels = Actuators(pellets=(SHARD,), gas=(gas,), eccd=(drive,))
    result = advance_actuators(start, channels, physics=p, tstep=dt, batch_size=4)

    # Repeat the step, disabling individual channels without changing the compiled layout.
    def toggle(rate, amplitude, radius):
        a = Actuators(
            pellets=(replace(SHARD, radius=radius),),
            gas=(replace(gas, rate=rate),),
            eccd=(replace(drive, amplitude=amplitude),),
        )
        return advance_actuators(start, a, physics=p, tstep=dt, batch_size=4).plasma

    off = toggle(0.0, 0.0, 0.0)
    np.testing.assert_allclose(off.deltas, control.deltas, atol=2e-14, rtol=1e-9)
    ec = toggle(0.0, 0.1, 0.0)
    assert (ec.deltas[:, 0, 0, 0] - off.deltas[:, 0, 0, 0]).min() < -1e-10
    pellet = toggle(0.0, 0.1, 0.001)
    assert (pellet.deltas[:, 1, 0, -1] - ec.deltas[:, 1, 0, -1]).max() > 1e-9
    gas_delta = result.plasma.deltas[..., -1] - pellet.deltas[..., -1]
    assert gas_delta[:, 2, 0].max() > 1e-6
    assert np.linalg.norm(gas_delta[:, 1]) < 1e-3 * np.linalg.norm(gas_delta[:, 2])
    assert result.actuators.t_now == result.plasma.t_now == dt
    following = advance_actuators(result.plasma, result.actuators, physics=p, batch_size=4)
    assert following.actuators.gas[0].command.previous == pytest.approx(
        (dt, pid.target(dt) - signal(result.plasma))
    )
    assert result.injected[0] != following.injected[0]
    assert following.actuators.pellets[0].atoms < result.actuators.pellets[0].atoms < SHARD.atoms
    assert pid.previous is None and channels.t_now is None
    with pytest.raises(ValueError, match="times differ"):
        prepare_actuators(start, result.actuators, physics=p)


def test_signed_density_and_pressure_loading():
    path = DATA / "trajectories/wave_303"
    s = load_restart(path / "initial.h5")
    p = load_namelist(path / "input", s).physics
    a = Actuators(gas=(Gas(PORT, 0.25, 0.9, 1e25),))
    drives = []
    for rate in (0.0, 1e25):
        channels = replace(a, gas=(replace(a.gas[0], rate=rate),))
        step = advance_actuators(s, channels, physics=p, tstep=0.02, batch_size=4)
        drives.append(step.plasma)
    difference = drives[1].deltas[:, 2, 0] - drives[0].deltas[:, 2, 0]
    peak = np.argmax(difference[:, 4])
    assert difference[peak, 4] > 1e-6
    assert difference[peak, 5] < 0
    np.testing.assert_allclose(
        difference[peak, 5] * s.values[peak, 0, 0, 4],
        -difference[peak, 4] * s.values[peak, 0, 0, 5],
        rtol=0.15,
    )


def test_fortran_probes(neutral_case):
    # Values compiled from JOREK 638fdb2. See docs/actuators.md for inputs.
    args = 0.0017, 8.3e19, 670.0
    rates = [spi_rate(*args, model=i) for i in (1, 2, 3)]
    np.testing.assert_allclose(
        rates, [1.572598360012419e24, 3.5442790968455134e24, 1.4258900382853039e24], rtol=5e-14
    )
    assert parks_rate(*args, 1.2) == pytest.approx(1.4666958894229613e24, rel=5e-14)
    for name, expected in (
        ("JET", [5.5692140021883454e24, 8.3480539284421427e24]),
        ("ASDEX", [1.7586095875944119e25, 1.2300629662572226e25]),
    ):
        valve = Valve(name, 1.1, 0.0177, 9.75e-4)
        np.testing.assert_allclose(
            [valve.rate(t, "D2") for t in (0.001, 0.002)], expected, rtol=5e-14
        )
    s, p = neutral_case
    _, sources, _, _ = prepare_actuators(
        s, Actuators(eccd=(ECCD(10.0, 0.3, 0.1, -0.8),)), physics=p
    )
    j, _ = sources.annuli.sample(np.array([10.3]), np.array([0.4]))
    assert float(j[0, 0]) == pytest.approx(-0.1082682265892892, rel=1e-13)


def test_shatter_motion_and_integrated_inventory(neutral_case):
    s, p = neutral_case
    shards = SHARD.shatter(
        [1.0, 1.0, 3.0], [(0.0, -20.0, 0.0), (0.0, 40.0, 20.0), (-10.0, 5.0, -10.0)]
    )
    assert sum(q.atoms for q in shards) == pytest.approx(SHARD.atoms)
    weights = np.array([q.atoms / SHARD.atoms for q in shards])
    np.testing.assert_allclose(
        weights @ np.array([q.velocity for q in shards]), SHARD.velocity, atol=1e-12
    )
    full = SHARD.fly(0.001)
    half = SHARD.fly(0.0005).fly(0.0005)
    np.testing.assert_allclose(full.position, half.position, atol=1e-14)
    # Tiny, exhausted, delayed and off-mesh fragments must not create extra fuel.
    shards += (
        replace(SHARD, density=1e19),
        replace(SHARD, radius=0.0),
        replace(SHARD, start=10.0),
        replace(SHARD, position=(12.0, 0.0, 0.0)),
    )
    gas = Gas(PORT, 0.2, 0.7, 1e24, remaining=1e12)
    a = Actuators(pellets=shards, gas=(gas,))
    updated, src, lost, supplied = prepare_actuators(s, a, physics=p)
    assert supplied == (1e12,)
    assert updated.gas[0].remaining == updated.pellets[3].radius == 0.0
    assert lost[3] == shards[3].atoms and lost[4:] == (0.0, 0.0, 0.0)
    for before, after, count in zip(shards, updated.pellets, lost, strict=True):
        assert before.atoms == pytest.approx(after.atoms + count, rel=1e-14)
    deposited = 0.0
    for _, r, z, area, *_ in _samples(s):
        main, impurity = src.clouds.sample(r[:, 0], z[:, 0])
        assert np.all(np.asarray(impurity) == 0.0)
        deposited += math.tau * np.sum(r * area * np.asarray(main)) / s.n_plane
    assert deposited * s.tstep * p.modular.central_density * 1e20 == pytest.approx(
        sum(lost) + sum(supplied), rel=1e-13
    )


def test_waveform_and_eccd_refinement(neutral_case):
    state, physics = neutral_case
    ramp = Waveform((0.05, 0.13, 0.21, 0.38), (0.0, 1.0, 1.0, 0.0))
    assert ramp.average(0.0, 0.5) == pytest.approx(0.41)
    assert ramp(-1.0) == ramp(2.0) == 0.0
    drive = ECCD(10.0, 0.3, 0.1, 1.0, command=ramp, decay=(7.0, 1.2), heat=0.01)
    gas = Gas(PORT, 0.25, 0.7, 1e24, command=ramp)

    def run(n):
        channels = Actuators(gas=(gas,), eccd=(drive,))
        dt = 0.5 / n
        s = state
        integrated = np.zeros(3)
        for _ in range(n):
            channels, sources, _, atoms = prepare_actuators(s, channels, physics=physics, tstep=dt)
            integrated += [dt * sources.annuli.current[0], dt * sources.annuli.heat[0], atoms[0]]
            s = replace(s, t_now=channels.t_now)
        return (*channels.eccd[0].currents, *integrated)

    coarse = run(1)
    assert coarse[0] < 0 < coarse[1] and coarse[2] > 0
    time = math.sqrt(
        _MU_ZERO * _AMU * physics.modular.central_mass * physics.modular.central_density * 1e20
    )
    assert coarse[3:] == pytest.approx((0.00205, 0.205 * time * 1e24))
    np.testing.assert_allclose(run(37), coarse, rtol=1e-13)
    updated, mean, _ = replace(drive, decay=(0.0,)).evolve(state, 0.5)
    assert updated.currents == (pytest.approx(0.205),)
    assert 0 < mean < 0.205


def test_pid_limits_and_validation(neutral_case):
    s, p = neutral_case
    pid = PID(lambda s: s.t_now, Waveform((0.0,), (1.0,)), kp=1.0, ki=1.0, kd=0.1)
    level, new = pid.sample(s, 0.5)
    assert level == 1.0 and new.integral == 0.0
    level, updated = new.sample(replace(s, t_now=0.5), 0.25)
    assert level == pytest.approx(0.525) and updated.integral == 0.125
    with pytest.raises(ValueError, match="increasing"):
        Waveform((0.0, 0.0), (0.0, 1.0))
    with pytest.raises(ValueError, match="inconsistent|Inconsistent"):
        prepare_actuators(s, Actuators(central_density=1.5), physics=p)
    with pytest.raises(ValueError, match="transported"):
        prepare_actuators(s, Actuators(pellets=(replace(SHARD, fraction=0.1),)), physics=p)
    with pytest.raises(ValueError, match="positive"):
        prepare_actuators(s, Actuators(gas=(Gas(PORT, 0.0, 1.0, 1.0),)), physics=p)


def test_neon_mgi_fortran_history_and_signed_control(tmp_path):
    # Share exactly the synthetic ADF11 tables, initial seeds and impurity mass
    # of the other Model 600 tests. Both reference runs start at the same restart.
    from test_impurity600 import _case, _polynomial_tables

    _polynomial_tables(tmp_path / "adas")
    initial, cfg = _case(tmp_path, 1)
    actual = {}
    with np.load(DATA / "impurity600/injection.npz") as ref:
        for label, rate in (("on", 1e23), ("off", 0.0)):
            channel = Gas(PORT, 0.2, 7.0, rate, species="Ne", analytic_volume=True)
            state, memory = initial, Actuators(gas=(channel,))
            history = []
            for dt in cfg.timesteps:
                result = advance_actuators(
                    state, memory, physics=cfg.physics, tstep=dt, batch_size=4
                )
                state, memory = result.plasma, result.actuators
                history.append(state.values[:, :, 0])
            actual[label] = np.stack(history)
            for i, field in enumerate(state.fields):
                error = np.linalg.norm((actual[label] - ref[label])[..., i])
                signal = np.linalg.norm((ref[label] - initial.values[:, :, 0])[..., i])
                assert error < 1e-8 * signal, field
        response = actual["on"] - actual["off"]
        expected = ref["on"] - ref["off"]
        for i in (4, 5, 7):
            for modes in (slice(0, 1), slice(1, None)):
                signed = expected[:, :, modes, i]
                diff = response[:, :, modes, i] - signed
                assert np.linalg.norm(diff) < 1e-7 * np.linalg.norm(signed)


def test_erosion_refinement_and_delayed_valve(neutral_case):
    s, p = neutral_case
    # Keep the plasma fixed to isolate the explicit inventory update. With
    # model 1 and a stationary pellet, dN/dt = -k N^(4/9) has a closed solution.
    pellet = replace(SHARD, velocity=(0.0, 0.0, 0.0), density=1e23)
    initial = Actuators(pellets=(pellet,))
    _, _, (loss,), _ = prepare_actuators(s, initial, physics=p, tstep=0.1)
    exponent = 5 / 9
    exact = pellet.atoms * (1 - exponent * loss / pellet.atoms) ** (1 / exponent)
    errors = []
    for n in (1, 2, 4, 8):
        a = initial
        state = s
        for _ in range(n):
            a, *_ = prepare_actuators(state, a, physics=p, tstep=0.1 / n)
            state = replace(state, t_now=a.t_now)
        errors.append(abs(a.pellets[0].atoms - exact))
    assert errors[-1] < errors[0] / 7 and errors[-1] > 0

    gas = Gas(PORT, 0.25, 0.7, Valve("JET", 1.1, 0.0177, 9.75e-4), start=0.04)
    initial = Actuators(gas=(gas,))
    _, _, _, (coarse,) = prepare_actuators(s, initial, physics=p)
    a, _, _, (early,) = prepare_actuators(s, initial, physics=p, tstep=0.04)
    _, _, _, (late,) = prepare_actuators(replace(s, t_now=a.t_now), a, physics=p, tstep=0.06)
    assert early == 0.0 and coarse > 0
    assert coarse == pytest.approx(late, rel=1e-13)

    # ASDEX D2 default inventory matches asdex_rate's 1x P*V/(k*T) scale and drains to zero.
    asdex_valve = Valve("ASDEX", 1.1, 0.0177, 9.75e-4)
    asdex_gas = Gas(PORT, 0.25, 0.7, asdex_valve, species="D2")
    drained, _, _, (delivered,) = prepare_actuators(
        s, Actuators(gas=(asdex_gas,)), physics=p, tstep=1e4
    )
    expected_inv = asdex_valve.pressure * 1e5 * asdex_valve.volume / (1.3806488e-23 * 293)
    assert drained.gas[0].remaining == 0.0
    assert delivered == pytest.approx(expected_inv, rel=1e-14)


def test_mixed_shard_and_electron_heating(tmp_path):
    from test_impurity600 import _case, _polynomial_tables

    from jorex.models.model199 import Profiles
    from jorex.physics.impurity600 import mass_factors
    from jorex.physics.two_temperature import species_coefficients

    _polynomial_tables(tmp_path / "adas")
    s, cfg = _case(tmp_path, 2, combined=True)
    p = cfg.physics
    shard = replace(SHARD, model=3, field=5.0, fraction=0.3)
    ec = ECCD(10.0, 0.4, 0.1, 0.2, heat=1e-5)
    a = Actuators(pellets=(shard,), eccd=(ec,))
    _, sources, (atoms,), _ = prepare_actuators(s, a, physics=p)
    assert atoms > 0
    _, ratio = mass_factors("Ne", p.two_temperature.central_mass)
    clouds = sources.clouds
    np.testing.assert_allclose(clouds.impurity * ratio, clouds.background * (0.3 / 0.7), rtol=1e-14)
    species = species_coefficients(s.values[:1, :1, 0], np.ones((1, 1)), p)
    profiles = Profiles(species=species)
    result = sources._replace(clouds=None).apply(
        profiles, np.array([10.4]), np.array([0.0]), s.n_plane
    )
    assert result.species.ion is profiles.species.ion
    np.testing.assert_allclose(result.species.electron.source - species.electron.source, ec.heat)
    np.testing.assert_allclose(result.current, ec.amplitude)
