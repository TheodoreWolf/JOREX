"""Free rollouts from the same inputs as unmodified JOREK, without teacher forcing."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    SolverSession,
    TrajectoryComparison,
    advance,
    compare_physics,
    compare_trajectory,
    harmonic_energies,
    load_namelist,
    load_restart,
    prepare_stepper,
)
from jorex.cli import main

DATA = Path(__file__).parent / "data/trajectories"


def case(name):
    folder = DATA / name
    initial = load_restart(folder / "initial.h5")
    config = load_namelist(folder / "input", initial)
    with np.load(folder / "reference.npz") as data:
        states = [
            replace(initial, t_now=t, values=v, index_now=initial.index_now + i, tstep=dt)
            for i, (t, v, dt) in enumerate(
                zip(data["times"], data["values"], config.timesteps, strict=True), start=1
            )
        ]
        return initial, config, states, data["energies"]


@pytest.mark.parametrize("name", ["tearing_199", "nonlinear_710", "linear_710"])
def test_jorek_trajectory(name):
    state, config, reference, energies = case(name)
    session = SolverSession(config.iter_precon, config.max_steps_no_update)
    samples = []
    for step, (dt, expected, energy) in enumerate(
        zip(config.timesteps, reference, energies, strict=True)
    ):
        state, info = advance(
            state,
            tstep=dt,
            batch_size=8,
            solver_session=session,
            restart_history=step == 0 and config.restart,
            check_linear_residual=True,
            require_positive=True,
            **config.solver_options,
        )
        # Check normalization, field order, and physical n explicitly against
        # diagnostics written by Fortran before using JOREX's field norms.
        np.testing.assert_allclose(harmonic_energies(expected), energy, rtol=1.0e-8, atol=1.0e-40)
        assert info.linear_residual.relative < 1.0e-7
        samples.append(compare_physics(state, expected))
    comparison = TrajectoryComparison(tuple(samples))
    assert comparison.modes == (0, state.n_period, 2 * state.n_period)
    assert np.all(np.isfinite(comparison.growth[:, 1:]))
    # Physical tolerances leave room for different solves and floating-point
    # orderings. The field check detects a wrong phase even at identical energy.
    errors = comparison.assert_matches(rtol=1.0e-3)
    print(name, errors)
    print("Reference and computed growth", comparison.reference_growth, comparison.growth)
    assert session.factorizations >= len(config.blocks)


def test_gear_device_schedule_with_reuse():
    state, config, expected, _ = case("tearing_199")
    stepper = prepare_stepper(
        state, batch_size=8, iter_precon=config.iter_precon, **config.solver_options
    )

    def run(v, d, dt):
        return stepper.rollout(
            v, d, dt=dt, steps=config.steps, restart_history=True, return_stats=True
        )

    _, _, history, stats = jax.jit(run)(state.values, state.deltas, jnp.array(config.timesteps))
    np.testing.assert_array_equal(stats["refreshed"], [True, False, True, False])
    np.testing.assert_array_equal(stats["status"], 0)
    np.testing.assert_array_equal(stats["correction_iterations"], 0)
    result = [replace(s, values=np.asarray(x)) for s, x in zip(expected, history, strict=True)]
    compare_trajectory(result, expected).assert_matches(rtol=1.0e-3)
    with pytest.raises(ValueError, match="one length"):
        run(state.values, state.deltas, jnp.ones(2))


def test_profile_cli_uses_full_schedule(tmp_path, monkeypatch):
    directory = DATA / "tearing_199"
    output = tmp_path / "final.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(directory / "initial.h5"),
            "--namelist",
            str(directory / "input"),
            "--batch-size",
            "8",
            "--output",
            str(output),
        ],
    )
    main()
    actual = load_restart(output)
    _, _, expected, _ = case("tearing_199")
    assert actual.index_now == 5 and actual.t_now == 1450.0 and actual.tstep == 125.0
    compare_trajectory([actual], [expected[-1]]).assert_matches(rtol=1.0e-3)


def test_physics_tolerance_detects_phase_and_thermodynamics():
    _, _, expected, _ = case("linear_710")
    x = expected[-1]
    y = replace(x, values=x.values.copy())
    y.values[:, -2:] *= -1
    report = compare_trajectory([y], [x])
    np.testing.assert_allclose(report.trial, report.reference, rtol=1.0e-12)
    assert abs(report.samples[0].phase_degrees[-1]) == pytest.approx(180)
    assert report.samples[0].magnetic_error[-1] == pytest.approx(2)
    with pytest.raises(AssertionError, match="magnetic_field"):
        report.assert_matches()
    y.values[:] = x.values
    y.values[..., -1] *= 1.03
    with pytest.raises(AssertionError, match="temperature"):
        compare_trajectory([y], [x]).assert_matches()
    with pytest.raises(ValueError, match="physical times"):
        compare_trajectory([y], [expected[0]])
    with pytest.raises(ValueError, match="strictly increasing"):
        compare_trajectory([x, x], [x, x])
    with pytest.raises(ValueError, match="at least one"):
        compare_trajectory([], [])


def test_amplitude_growth_uses_physical_time():
    from jorex.diagnostics.trajectory import _growth

    time = np.array([100.0, 120.0, 140.0, 200.0, 260.0])
    rates = np.array([[-0.04, 0.002], [0.01, 0.008]])
    energies = 1.0e-12 * np.exp(2.0 * rates * time[:, None, None])
    np.testing.assert_allclose(_growth(time, energies), rates, atol=1.0e-15)
    assert np.isnan(_growth(time, np.zeros_like(energies))).all()


def test_signed_velocity_and_flow_reversal_detected():
    # Full MHD (Model 710): negating (uR, uZ, up) preserves quadratic kinetic energy.
    _, _, expected_710, _ = case("linear_710")
    ref_full = expected_710[-1]
    rev_full = replace(ref_full, values=ref_full.values.copy())
    rev_full.values[..., 3:6] *= -1
    report_full = compare_trajectory([rev_full], [ref_full])
    np.testing.assert_allclose(report_full.trial, report_full.reference, rtol=1.0e-12)
    assert report_full.errors()["velocity"] == pytest.approx(2.0)
    with pytest.raises(AssertionError, match="velocity"):
        report_full.assert_matches(rtol=0.0)

    # Zero full-MHD velocity matches identically (0.0), while spurious flow is inf.
    zero_full = replace(ref_full, values=ref_full.values.copy())
    zero_full.values[..., 3:6] = 0.0
    assert compare_trajectory([zero_full], [zero_full]).errors()["velocity"] == 0.0
    spurious_full = replace(zero_full, values=zero_full.values.copy())
    spurious_full.values[0, 0, 0, 3] = 1.0e-6
    assert np.isinf(compare_trajectory([spurious_full], [zero_full]).errors()["velocity"])
    with pytest.raises(AssertionError, match="velocity"):
        compare_trajectory([spurious_full], [zero_full]).assert_matches()

    # Partial zero components (uR = uZ = 0, up != 0) remain well-defined under vector L2 norm.
    tor_only = replace(ref_full, values=ref_full.values.copy())
    tor_only.values[..., 3:5] = 0.0
    tor_rev = replace(tor_only, values=tor_only.values.copy())
    tor_rev.values[..., 5] *= -1
    assert compare_trajectory([tor_rev], [tor_only]).errors()["velocity"] == pytest.approx(2.0)
    tor_noise = replace(tor_only, values=tor_only.values.copy())
    tor_noise.values[..., 3] = 1.0e-16
    assert compare_trajectory([tor_noise], [tor_only]).errors()["velocity"] < 1.0e-6

    # Reduced MHD (Model 199): flipping (u, w) and zeroing zj preserves energies and B.
    _, _, expected_199, _ = case("tearing_199")
    ref_red = expected_199[-1]
    corrupted = replace(ref_red, values=ref_red.values.copy())
    corrupted.values[..., 1] *= -1
    corrupted.values[..., 2] = 0.0
    corrupted.values[..., 3] *= -1
    report_red = compare_trajectory([corrupted], [ref_red])
    np.testing.assert_allclose(report_red.trial, report_red.reference, rtol=1.0e-12)
    assert report_red.errors()["magnetic_field"] == 0.0
    assert report_red.errors()["stream_function"] == pytest.approx(2.0)
    assert report_red.errors()["current"] == pytest.approx(1.0)
    assert report_red.errors()["vorticity"] == pytest.approx(2.0)
    with pytest.raises(AssertionError, match="stream_function"):
        report_red.assert_matches(rtol=0.0)

    # Individual corruptions of u, zj, and w are each detected independently.
    for col, key, expected_err in (
        (1, "stream_function", 2.0),
        (2, "current", 1.0),
        (3, "vorticity", 2.0),
    ):
        trial = replace(ref_red, values=ref_red.values.copy())
        trial.values[..., col] *= -1 if expected_err == 2.0 else 0.0
        comp = compare_trajectory([trial], [ref_red])
        assert comp.errors()[key] == pytest.approx(expected_err)
        with pytest.raises(AssertionError, match=key):
            comp.assert_matches()
