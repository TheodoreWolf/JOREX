"""Guiding-center orbits, Coulomb collisions and mixed Model 600 coupling."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from test_kinetic_neutrals import reference_case

from jorex import RunawayParticles, load_restart
from jorex.physics.guiding_centers import GuidingCenters, _collision_step
from jorex.stepping.particles import ParticleTracker

REFERENCE = Path(__file__).parent / "data/guiding_centers.npz"
ME = 9.10938291e-31 / 1.660539040e-27
DT = 4e-9 / np.sqrt(4e-7 * np.pi * 1.25e20 * 2.014 * 1.660539040e-27)


def _case():
    state, physics, neutral = reference_case()
    r, z = state.x[:, 0].T
    r = r - 10
    state.deltas[:, 1, :, 0] = 1e-6 * np.column_stack((r * z, z, r, np.ones_like(r)))
    electron = GuidingCenters.from_energy(
        state,
        [[9.995, 0.32, -0.74]],
        f0=physics.f0,
        kinetic_ev=2.1e6,
        pitch=0.76,
        weight=2e16,
        radiation=True,
        seed=7,
    )
    return state, physics, electron, neutral


def _phase_space(group):
    return np.column_stack((group.x, group.p))[0]


def test_fortran_orbits_with_and_without_synchrotron():
    state, physics, hot, _ = _case()
    tracker = ParticleTracker(state, physics=physics, tstep_particles=4.1e-9)
    groups = {"cold": replace(hot, radiation=False), "hot": hot}
    with np.load(REFERENCE) as data:
        ref = data["orbit"]
    for i in range(17):
        for key, orbit in zip(groups, ref, strict=True):
            assert groups[key].active.all()
            np.testing.assert_allclose(_phase_space(groups[key]), orbit[i], rtol=2e-12, atol=1e-14)
        if i < 16:
            step = tracker.track(state, groups, tstep=DT)
            assert step.moments is None and step.substeps == {"cold": 1, "hot": 1}
            groups = step.groups
    assert groups["hot"].x[0, 0] > 10 > hot.x[0, 0]
    assert groups["hot"].p[0, 1] < hot.p[0, 1] == groups["cold"].p[0, 1]
    assert groups["hot"].p[0, 0] < groups["cold"].p[0, 0]


@pytest.mark.parametrize("index, ratio", [(1, 2), (2, 4)])
def test_variable_step_inductive_fields(index, ratio):
    state, physics, electron, _ = _case()
    # The previous step was longer. Scaling its nonuniform flux increment
    # proportionally preserves both E_phi and db/dt of the 4 ns reference.
    state = replace(
        state,
        index_now=index,
        t_now=(2 if index == 1 else 6) * DT,
        tstep=2 * DT,
        restart_tstep=4 * DT if index == 2 else None,
        deltas=ratio * state.deltas,
    )
    tracker = ParticleTracker(state, physics=physics, tstep_particles=4.1e-9)
    step = tracker.track(state, {"beam": electron}, tstep=DT)
    assert step.substeps == {"beam": 1}
    with np.load(REFERENCE) as data:
        np.testing.assert_allclose(
            _phase_space(step.groups["beam"]), data["orbit"][1, 1], rtol=2e-14, atol=1e-14
        )


def test_fortran_coulomb_kick():
    out = _collision_step(
        np.array([4.0]),
        np.array([0.76]),
        ME,
        -1,
        np.array([1.25e20]),
        np.array([1000.0]),
        np.array([500.0]),
        2.014,
        1e-4,
        np.array([[1.0, -1.0]]),
    )
    with np.load(REFERENCE) as data:
        np.testing.assert_allclose(np.ravel(out), data["collision"], rtol=2e-13)


def _compare_fields(actual, expected, tol):
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=tol * np.max(np.abs(b)))


def test_coupled_fortran_response():
    state, physics, electron, _ = _case()
    tracker = ParticleTracker(state, physics=physics, tstep_particles=4.1e-9)
    opts = {
        "tstep": DT,
        "batch_size": 4,
        "device_assembly": False,
        "gmres_rtol": 1e-12,
        "refinement_steps": 1,
    }
    on = off = state
    driven = passive = {"beam": replace(electron, rep=True)}
    with np.load(REFERENCE) as data:
        for i in range(3):
            on, _, a = tracker.advance(on, driven, **opts)
            off, _, b = tracker.advance(off, passive, feedback=False, **opts)
            driven, passive = a.groups, b.groups
            assert on.index_now == off.index_now == i + 1
            assert on.t_now == pytest.approx((i + 1) * DT)
            for name, groups in (("on", driven), ("off", passive)):
                np.testing.assert_allclose(
                    _phase_space(groups["beam"]),
                    data[f"{name}_orbit"][i],
                    rtol=3e-11,
                    atol=2e-13,
                )
            _compare_fields(a.moments, data["moments"][i], 1e-9)
            response = (on.deltas - off.deltas)[..., :2].transpose(3, 0, 1, 2)
            _compare_fields(response, data["on_fluid"][i] - data["off_fluid"][i], 2e-7)
    assert np.linalg.norm(driven["beam"].p - passive["beam"].p) > 1e-5
    assert state.index_now == 0 and physics.runaways is None


def test_multi_species_stochastic_continuation(tmp_path):
    state, physics, electron, neutral = _case()
    electron = replace(electron, collisions=True, rep=True)
    ion = GuidingCenters.from_energy(
        state,
        [[10.13, 0.41, -0.34]],
        f0=physics.f0,
        mass=4.0,
        charge=2,
        kinetic_ev=20000.0,
        pitch=-0.5,
        weight=2e14,
        collisions=True,
        seed=17,
    )
    full = RunawayParticles(electron.x, [[0.0, 0.0, 5.0e5]], [1e14])
    groups = {"beam": electron, "alpha": ion, "full": full, "deuterium": neutral}
    tracker = ParticleTracker(state, physics=physics, tstep_particles=1.01e-12)
    dt = {"beam": 2.1e-11, "alpha": 4.1e-11, "deuterium": 4.1e-11}
    opts = {"tstep": DT / 100.0, "particle_dt": dt, "ccd": {"deuterium": 1e-8}}
    step = tracker.track(state, groups, **opts)
    assert step.substeps == {"beam": 2, "alpha": 1, "full": 40, "deuterium": 1}
    assert step.groups["beam"].rng_state != electron.rng_state
    assert step.groups["alpha"].rng_state != ion.rng_state
    assert step.neutrals["deuterium"].exchanges[0] == 1
    assert np.max(np.abs(step.charge_exchange.energy)) > 0
    assert np.max(np.abs(step.moments.j_phi)) > 0
    solo = tracker.track(
        state, {"beam": electron}, tstep=DT / 100.0, particle_dt={"beam": dt["beam"]}
    )
    other = tracker.track(state, {"full": full}, tstep=DT / 100.0)
    _compare_fields(step.moments, np.asarray(solo.moments) + np.asarray(other.moments), 1e-10)
    collisionless = tracker.track(
        state,
        {"alpha": replace(ion, collisions=False)},
        tstep=DT / 100.0,
        particle_dt={"alpha": dt["alpha"]},
    )
    assert collisionless.groups["alpha"].p[0, 1] == ion.p[0, 1] != step.groups["alpha"].p[0, 1]
    path = tmp_path / "groups.h5"
    tracker.write_checkpoint(path, state, step.groups)
    with pytest.raises(ValueError, match="ParticleTracker.from_checkpoint"):
        load_restart(path)
    restored, plasma, markers = ParticleTracker.from_checkpoint(path, physics=physics)
    assert list(markers) == list(groups)
    after = tracker.track(state, step.groups, **opts)
    replay = restored.track(plasma, markers, **opts)
    np.testing.assert_array_equal(after.moments, replay.moments)
    np.testing.assert_array_equal(after.charge_exchange, replay.charge_exchange)
    for name, expected in after.groups.items():
        for key, value in vars(expected).items():
            np.testing.assert_array_equal(getattr(replay.groups[name], key), value)


def test_restart_validation_and_loss(tmp_path):
    state, physics, electron, _ = _case()
    path = tmp_path / "gc.h5"
    with h5py.File(path, "w") as file:
        g = file.create_group("groups/fast")
        g["type"] = [b"particle_gc_relativistic"]
        g["v"] = np.repeat(electron.p, 2, axis=0)
        g["x"] = [[10.95, 0.32, 0.0], [0, 0, 0]]
        g["mass"] = [ME]
        g["q"] = [-1, -1]
        g["i_elm"] = [1, -1]
        g["weight"] = [2e12, 3e12]
    live = GuidingCenters.from_jorek(path, group="fast")
    tracker = ParticleTracker(state, physics=physics, tstep_particles=4.1e-9)
    step = tracker.track(state, {"live": live}, tstep=DT * 12)
    np.testing.assert_array_equal(step.groups["live"].active, [False, False])
    np.testing.assert_array_equal(live.active, [True, False])
    np.testing.assert_array_equal(step.groups["live"].p[1], live.p[1])
    with pytest.raises(ValueError, match="pitch"):
        GuidingCenters.from_energy(state, live.x[:1], f0=15.0, kinetic_ev=1, pitch=1.1, weight=1.0)
    with pytest.raises(ValueError, match="electrons"):
        replace(live, charge=1, rep=True)
    with pytest.raises(ValueError, match="particle_dt"):
        tracker.track(state, {"live": live}, tstep=DT, particle_dt={"typo": 1e-10})
    with pytest.raises(ValueError, match="linear_run"):
        ParticleTracker(state, physics=replace(physics, linear_run=True))


def test_excessive_pitch_scattering_deactivates_only_offending_marker():
    state, physics, electron, _ = _case()
    # Combine a low-energy thermal electron (high collision frequency -> |xi| > 2
    # at a 50 ns substep) with a relativistic electron that survives intact.
    thermal = GuidingCenters.from_energy(
        state,
        [[9.995, 0.32, -0.74]],
        f0=physics.f0,
        kinetic_ev=5.0,
        pitch=0.5,
        weight=1e12,
        collisions=True,
        seed=5,
    )
    pair = GuidingCenters(
        x=np.vstack((thermal.x, electron.x)),
        p=np.vstack((thermal.p, electron.p)),
        weight=np.concatenate((thermal.weight, electron.weight)),
        collisions=True,
        seed=5,
    )
    tracker = ParticleTracker(state, physics=physics, tstep_particles=6e-8)
    with pytest.warns(RuntimeWarning, match=r"\|xi\| > 2"):
        step = tracker.track(state, {"mixed": pair}, tstep=5e-8 / tracker._t_norm)
    out = step.groups["mixed"]
    np.testing.assert_array_equal(out.active, [False, True])
    assert np.isfinite(out.p).all()


def test_initialized_gyrophase_pair_and_seeded_energy_spread():
    state, physics, electron, _ = _case()
    tracker = ParticleTracker(state, physics=physics, tstep_particles=1e-12)
    options = {
        "f0": physics.f0,
        "kinetic_ev": 2.1e6,
        "pitch": 0.76,
        "weight": 1e16,
    }
    positions = np.repeat(electron.x, 2, axis=0)
    pair = RunawayParticles.from_energy(state, positions, gyrophase=[0.4, np.pi + 0.4], **options)
    full = tracker.track(state, {"pair": pair}, tstep=DT / 8000)
    center = tracker.track(state, {"gc": replace(electron, rep=True)}, tstep=DT / 8000)
    _compare_fields(full.moments, center.moments, 1e-10)
    draws = [
        RunawayParticles.from_energy(state, positions, std_ev=1e5, seed=seed, **options)
        for seed in (31, 31, 32)
    ]
    np.testing.assert_array_equal(draws[0].p, draws[1].p)
    assert not np.allclose(draws[0].p, draws[2].p)
    assert np.ptp(np.linalg.norm(draws[0].p, axis=1)) > 1e3


def test_fifth_order_refinement_both_parallel_directions():
    state, physics, electron, _ = _case()
    state.deltas.fill(0)
    pair = replace(
        electron,
        x=np.repeat(electron.x, 2, axis=0),
        p=electron.p * [[1, 1], [-1, 1]],
        weight=np.repeat(electron.weight, 2),
        active=None,
    )
    tracker = ParticleTracker(state, physics=physics)
    trajectories = []
    for n in (1, 2, 4, 8, 16):
        step = tracker.track(
            state,
            {"pair": pair},
            tstep=10 * DT,
            particle_dt={"pair": 4e-8 / (n - 0.1)},
        )
        out = step.groups["pair"]
        assert out.active.all() and step.substeps["pair"] == n
        trajectories.append(np.column_stack((out.x, out.p)))
    exact = trajectories[-1]
    error = np.max(np.abs(np.array(trajectories[:-1]) - exact) / (1 + np.abs(exact)), axis=2)
    np.testing.assert_allclose(error[:-1] / error[1:], 32.0, rtol=0.15)
