"""Pressure balance, collisional exchange and transport in reduced two-temperature MHD."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    ParallelFlow,
    ReducedMHD,
    SpeciesHeat,
    TwoTemperature,
    compare_trajectory,
    electron_ion_exchange,
    initial_state,
    load_namelist,
    load_restart,
    polar_mesh,
    positive_bounds,
    prepare_stepper,
    solve_equilibrium,
    write_checkpoint,
)
from jorex.models.model199 import Parameters, Profiles, _ParallelPoint, _point_system
from jorex.physics.two_temperature import species_coefficients
from jorex.solvers.positivity import PositivityError
from jorex.stepping.stepper import _is_positive_device

CASE = Path(__file__).parent / "data/trajectories/exchange_401"


def test_thermalization_direction_and_density_scaling():
    cfg = TwoTemperature(central_density=0.009)
    # The density dependence of the Coulomb logarithm is omitted in JOREK's
    # implicit slopes. AD of the physical exchange rate includes that term.
    ti, te = 4.5e-7, 3.0e-7
    ex = electron_ion_exchange(1.1, ti, te, cfg)
    assert ex.heating > 0
    np.testing.assert_allclose(ex.density, 2.0 * ex.heating / 1.1, rtol=1.0e-14)
    assert electron_ion_exchange(1.0, te, ti, cfg).heating < 0
    assert electron_ion_exchange(1.0, ti, ti, cfg).heating == 0
    assert not any(electron_ion_exchange(1.0, ti, te, replace(cfg, thermalization=False)))

    def physical(n):
        return electron_ion_exchange(n, ti, te, cfg).heating

    dx = 1.0e-5
    derivative = jax.grad(physical)(1.1)
    assert derivative < ex.density
    np.testing.assert_allclose(
        derivative, (physical(1.1 + dx) - physical(1.1 - dx)) / (2 * dx), rtol=1.0e-9
    )


def test_exchange_cancels_in_both_pressure_equations():
    physics = load_namelist(CASE / "input", 401, n_tor=5).physics
    state = jnp.zeros((4, 8)).at[0, 4:].set(jnp.array([1.0, 4.5e-7, 0.0, 3.0e-7]))
    rz = jnp.array([[2.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = Parameters(80.0, 80.0, 0.5, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def weak(enabled):
        split = replace(physics.two_temperature, thermalization=enabled)
        params = replace(physics, two_temperature=split)
        points = species_coefficients(state[None, None, 0, :], jnp.ones((1, 1)), params)
        local = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, 1))[0, 0], points)
        profiles = Profiles(parallel=_ParallelPoint(1.0, 0.0, 0.0, 0.0), species=local)

        def point(dx):
            return _point_system(dx, state, jnp.zeros_like(state), rz, p, profiles)

        return jax.jacfwd(point, has_aux=True)(jnp.zeros_like(state))

    a, b = weak(True)
    baseline, control = weak(False)
    delta_a, delta_b = a - baseline, b - control
    assert delta_b[0, 7] > 0
    assert delta_a[0, 5, 0, 5] > 0
    np.testing.assert_allclose(delta_b.sum(axis=1), 0.0, atol=1.0e-23)
    np.testing.assert_allclose(delta_a.sum(axis=1), 0.0, atol=3.0e-16)
    # With the electron current switched on only the electron pressure is heated.
    hot = state.at[0, 2].set(2.0)
    no_exchange = replace(
        physics, two_temperature=replace(physics.two_temperature, thermalization=False)
    )
    points = species_coefficients(hot[None, None, 0, :], jnp.ones((1, 1)), no_exchange)
    profiles = Profiles(
        parallel=_ParallelPoint(1.0, 0.0, 0.0, 0.0),
        species=jax.tree.map(lambda x: jnp.broadcast_to(x, (1, 1))[0, 0], points),
    )
    _, load = _point_system(
        jnp.zeros_like(hot), hot, jnp.zeros_like(hot), rz, p._replace(eta_ohmic=0.25), profiles
    )
    assert load[0, 5] == 0.0
    np.testing.assert_allclose(load[0, 7], 80.0 * 2.0 * (2.0 / 3.0) * 0.25)


def test_eight_field_reduced_checkpoint_and_temperature_bounds(tmp_path):
    state = load_restart(CASE / "initial.h5")
    assert state.fields[4:] == ("rho", "Ti", "vpar", "Te")
    assert state.fprof_eq is None
    path = tmp_path / "model401.h5"
    write_checkpoint(path, state)
    loaded = load_restart(path)
    assert loaded.model == 401
    np.testing.assert_array_equal(loaded.values, state.values)
    assert positive_bounds(state).temperature > 0.0

    def device(s):
        return _is_positive_device(jnp.asarray(s.values), s.vertex, s.size, s.n_plane, s.model)

    assert device(state)
    for index, label in ((5, "ion"), (7, "electron")):
        x = replace(state, values=state.values.copy())
        x.values[..., index] *= -1
        assert not device(x)
        with pytest.raises(PositivityError, match=label + " temperature"):
            positive_bounds(x)
        with pytest.raises(AssertionError, match=label + "_temperature"):
            compare_trajectory([x], [state]).assert_matches()
    with pytest.raises(ValueError, match="ParallelFlow"):
        ReducedMHD(two_temperature=TwoTemperature())
    with pytest.raises(ValueError, match="central_density"):
        ReducedMHD(parallel=ParallelFlow(), two_temperature=TwoTemperature(central_density=0))
    with pytest.raises(ValueError, match="zk_par"):
        ReducedMHD(
            parallel=ParallelFlow(), two_temperature=TwoTemperature(ion=SpeciesHeat(zk_par=-1))
        )


def test_model401_table_pressure_uses_both_temperatures(tmp_path):
    for species, scale in (("ti", 4.0e-7), ("te", 6.0e-7)):
        s = np.linspace(0.0, 1.0, 9)
        np.savetxt(tmp_path / (species + ".dat"), np.column_stack((s, scale * (1.0 - 0.7 * s))))
    p = tmp_path / "input"
    p.write_text(
        "&in1\n Ti_file='ti.dat', Te_file='te.dat', nstep_n=1, tstep_n=2.,\n"
        " heatsource_gauss_i=2.e-9,heatsource_gauss_e=4.e-9,\n"
        " heatsource_gauss_psin=.2,heatsource_gauss_sig=.1,\n"
        " ZK_i_perp=2.e-6,.3,0.,.05,.75,ZK_e_perp=3.e-6\n/\n"
    )
    physics = load_namelist(p, 401, n_tor=3).physics
    eq = physics.equilibrium
    assert eq.t0 == pytest.approx(1.0e-6)
    assert eq.t1 == pytest.approx(3.0e-7)
    np.testing.assert_allclose(
        eq.pressure_gradient(jnp.array([0.25, 0.5]), 0.2), -3.5e-6, rtol=1.0e-12
    )
    assert physics.two_temperature.ion.gaussians == ((2.0e-9, 0.2, 0.1),)
    assert physics.two_temperature.electron.gaussians == ((4.0e-9, 0.2, 0.1),)
    assert physics.two_temperature.ion.diffusivity.fraction == 0.3
    assert physics.two_temperature.electron.diffusivity is None


def test_exchange_sensitivity_through_device_step():
    config = load_namelist(CASE / "input", 401, n_tor=3)
    phys = config.physics
    eq = solve_equilibrium(polar_mesh(5, 8, 10.0, 0.0, 1.0), phys.equilibrium)
    state = initial_state(
        eq, model=401, tstep=40.0, seeds={"Ti": [8.0e-8, 0.0], "Te": [-6.0e-8, 0.0]}
    )
    stepper = prepare_stepper(state, physics=phys, batch_size=8, gmres_rtol=1.0e-11)
    v, d = jnp.asarray(state.values), jnp.asarray(state.deltas)

    def gap(n):
        config = replace(phys.two_temperature, central_density=n)
        y, _ = stepper.step(v, d, state.tstep, physics=replace(phys, two_temperature=config))
        return jnp.sum((y[:, 1, 0, 5] - y[:, 1, 0, 7]) ** 2)

    evaluate = jax.jit(gap)
    n, h = phys.two_temperature.central_density, 1.0e-6
    slope = jax.jit(jax.grad(gap))(n)
    assert slope < 0
    np.testing.assert_allclose(slope, (evaluate(n + h) - evaluate(n - h)) / (2 * h), rtol=3.0e-5)
