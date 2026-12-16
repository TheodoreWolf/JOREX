"""Parallel pressure waves, full-field comparisons and parameter derivatives."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    ParallelFlow,
    ReducedMHD,
    advance,
    compare_trajectory,
    harmonic_energies,
    initial_state,
    load_namelist,
    load_restart,
    polar_mesh,
    positive_bounds,
    prepare_stepper,
    solve_equilibrium,
)
from jorex.cli import main
from jorex.models.model199 import Parameters, Profiles, _ParallelPoint, _point_system
from jorex.solvers.positivity import PositivityError

WAVE = Path(__file__).parent / "data/trajectories/wave_303"
SEEDS = {
    "vpar": [2.0e-5, 0.0, 0.0, 1.0e-5],
    "rho": [0.0, 0.005, -0.01, 0.0],
    "psi": [3.0e-7, 0.0, 0.0, 1.0e-7],
}


def test_sound_wave_pressure_and_inertia():
    # Uniform toroidal field. With no perpendicular motion, the parallel
    # pressure force is -F/R d_phi(rho*T), and compression is adiabatic.
    rho, temp, radius, f0 = 1.2, 0.4, 2.0, 3.0
    state = np.zeros((4, 7))
    state[0, 4:6] = rho, temp
    state[3, 4:] = 0.01, -0.005, 0.02
    rz = np.array([[radius, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = Parameters(0.1, 0.1, 0.5, 0.0, f0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    profiles = Profiles(parallel=_ParallelPoint(rho, 0.0, 0.0, 0.0))

    def weak(x):
        return _point_system(x, jnp.asarray(state), jnp.zeros_like(x), rz, p, profiles)

    tangent, rhs = jax.jacfwd(weak, has_aux=True)(jnp.zeros_like(state))
    factor = -p.dt * f0 / radius
    expected = np.array([rho * 0.02, (5 / 3) * rho * temp * 0.02, temp * 0.01 - rho * 0.005])
    np.testing.assert_allclose(rhs[0, 4:], factor * expected, rtol=1.0e-13)
    np.testing.assert_allclose(tangent[0, 6, 0, 6], rho * f0**2 / radius)
    # The pressure mass term and the implicit compression term both
    # vary when rho or T changes at fixed d_phi(Vpar).
    compression = p.theta * p.dt * (5 / 3) * (f0 / radius) * state[3, 6]
    np.testing.assert_allclose(
        tangent[0, 5, 0, 4:6], (radius + compression) * np.array([temp, rho])
    )


def test_signed_parallel_velocity_is_checked_separately():
    state = load_restart(WAVE / "initial.h5")
    assert state.fields[4:] == ("rho", "T", "vpar")
    assert positive_bounds(state).density > 0.99
    values = state.values.copy()
    values[..., 6] *= -1
    reversed_flow = replace(state, values=values)
    np.testing.assert_array_equal(harmonic_energies(state), harmonic_energies(reversed_flow))
    comparison = compare_trajectory([reversed_flow], [state])
    assert comparison.errors()["parallel_velocity"] == pytest.approx(2.0)
    with pytest.raises(AssertionError, match="parallel_velocity"):
        comparison.assert_matches()
    values[:, 0, 0, 5] = -1.0
    with pytest.raises(PositivityError):
        positive_bounds(reversed_flow)
    with pytest.raises(ValueError, match="Incompatible"):
        advance(state, physics=ReducedMHD())
    with pytest.raises(ValueError, match="visco_par"):
        ReducedMHD(parallel=ParallelFlow(visco_par=-0.1))


def test_targeted_seeds_and_random_phases(tmp_path, monkeypatch):
    path = tmp_path / "wave.h5"
    args = [
        "jorex",
        "--namelist",
        str(WAVE / "startup.input"),
        "--model",
        "303",
        "--n-tor",
        "5",
        "--equilibrium-only",
        "--output",
        str(path),
    ]
    for field, amps in SEEDS.items():
        args += ["--seed", field + "=" + ",".join(map(str, amps))]
    monkeypatch.setattr("sys.argv", args)
    main()
    state = load_restart(path)
    ref = load_restart(WAVE / "initial.h5")
    assert state.model == 303 and state.n_period == 1 and state.n_plane == 8
    for i in [0, 4, 6]:
        error = np.linalg.norm(state.values[:, 1:, :, i] - ref.values[:, 1:, :, i])
        assert error < 5.0e-5 * np.linalg.norm(ref.values[:, 1:, :, i])
    p = load_namelist(WAVE / "input", ref).physics
    eq = solve_equilibrium(polar_mesh(5, 8, 10.0, 0.0, 1.0), p.equilibrium)

    def start(seed):
        return initial_state(
            eq, model=303, n_tor=5, n_plane=8, tstep=1.0, seeds=SEEDS, random_seed=seed
        )

    a, b = start(8), start(19)
    np.testing.assert_array_equal(a.values, start(8).values)
    assert not np.array_equal(a.values[:, 1:], b.values[:, 1:])

    def power(x):
        return x.values[:, 1::2] ** 2 + x.values[:, 2::2] ** 2

    np.testing.assert_allclose(power(a), power(b), rtol=2.0e-14)
    with pytest.raises(ValueError, match="seed field"):
        initial_state(eq, model=199, tstep=1.0, seeds={"vpar": 1.0e-8})


def test_parallel_viscosity_derivative():
    flow = ParallelFlow(visco_par=1.0e-4)
    base = load_namelist(WAVE / "input", 303, n_tor=5).physics
    physics = replace(base, parallel=flow)
    eq = solve_equilibrium(polar_mesh(5, 8, 10.0, 0.0, 1.0), physics.equilibrium)
    state = initial_state(
        eq, model=303, tstep=90.0, seeds={"vpar": [2.0e-5, 0.0], "rho": [0.0, 0.01]}
    )
    stepper = prepare_stepper(state, physics=physics, batch_size=8, gmres_rtol=1.0e-11)
    values, deltas = jnp.asarray(state.values), jnp.asarray(state.deltas)

    def objective(nu):
        p = replace(physics, parallel=replace(flow, visco_par=nu))
        out, _ = stepper.step(values, deltas, state.tstep, physics=p)
        return jnp.sum(out[:, 1:, 0, 6] ** 2)

    f = jax.jit(objective)
    nu, h = flow.visco_par, 1.0e-8
    exact = jax.jit(jax.grad(objective))(nu)
    numeric = (f(nu + h) - f(nu - h)) / (2 * h)
    assert exact < 0
    np.testing.assert_allclose(exact, numeric, rtol=2.0e-5)
