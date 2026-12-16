"""Particle, momentum and pressure balances of the modular neutral fluid."""

from dataclasses import replace
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    FluidNeutrals,
    FullMHD,
    JorekHistory,
    TwoTemperature,
    compare_physics,
    load_namelist,
    load_restart,
    neutral_rates,
    prepare_stepper,
    write_checkpoint,
)
from jorex.core.restart import thermal_indices
from jorex.models.model710 import mass_matrix, weak_form
from jorex.physics.neutrals import neutral_sources
from jorex.physics.two_temperature import _CHARGE, _MU_ZERO
from jorex.solvers.device_assembly import _get_plan

DATA = Path(__file__).parent / "data/trajectories"


@pytest.mark.parametrize("split", [False, True])
def test_neutral_conservation(split):
    physics = FullMHD(
        eta=0.0,
        viscosity=0.0,
        two_temperature=TwoTemperature() if split else None,
        neutrals=FluidNeutrals(),
    )
    base = replace(physics, neutrals=None)
    t = [1.0e-3, 1.0e-3] if split else [2.0e-3]
    q = jnp.zeros((4, physics.n_fields)).at[0, 3:].set(jnp.array([0.3, -0.4, 0.5, 2.0, *t, 0.04]))
    m = mass_matrix(q, 2.0, 4.0, neutrals=True)
    np.testing.assert_array_equal(m[-1], jnp.eye(physics.n_fields)[-1])
    np.testing.assert_array_equal(m[:-1, -1], 0.0)
    np.testing.assert_array_equal(m[7:-1, 6], t)
    args = (2.0, 4.0, jnp.zeros(3), jnp.array([[1.0, 0.0, 0.0]]))

    def rhs(q):
        change = weak_form(q, *args, physics)[0, 0]
        return change.at[:-1].add(-weak_form(q[:, :-1], *args, base)[0, 0])

    for seed in (0.0, 0.04):
        values = q.at[0, -1].set(seed)
        source, loss = neutral_sources(values[0], physics)
        assert (source > 0) == bool(seed)
        assert loss > 0
        out = rhs(values)
        np.testing.assert_allclose(out[6], source)
        np.testing.assert_allclose(out[-1], -source)
        np.testing.assert_allclose(out[3:6], -source * jnp.array([0.3, -0.4, 1.0]), atol=2.0e-15)
        np.testing.assert_allclose(out[-2], -loss, atol=2.0e-15)
        if split:
            assert out[7] == 0.0


def test_neutral_ionization_energy_and_diffusion():
    gas = FluidNeutrals(d_neutral_x=0.3, d_neutral_y=0.2, d_neutral_p=0.1)
    p = FullMHD(neutrals=gas)
    q = jnp.zeros((4, p.n_fields)).at[0, 6:].set(jnp.array([2.0, 0.002, 0.04]))
    delta = jnp.array([0.0, 0.5, -0.2, 0.1])
    rates = neutral_rates(0.001, p.modular.central_density, p.modular.central_mass)
    particle, loss = neutral_sources(q[0], p)
    off = replace(p, neutrals=replace(gas, ksi_ion=0.0))
    same, cooling = neutral_sources(q[0], off)
    assert particle == same
    np.testing.assert_allclose(
        loss - cooling,
        gas.ksi_ion * 1.0e20 * p.modular.central_density * rates.ionization * 2.0 * 0.04,
    )
    # Align test gradients and trial gradients. Diffusion must remove energy.
    out = weak_form(
        q.at[:, -1].add(delta), 2.0, 4.0, jnp.zeros(3), jnp.array([[1.0, 0.5, -0.2]]), p
    )
    np.testing.assert_allclose(out[0, 0, -1] + particle, -0.3 * 0.5**2 - 0.2 * 0.2**2)
    np.testing.assert_allclose(out[1, 0, -1], -0.1 * 0.1 / 4.0)


def test_neutral_temperature_response():
    unit = 1.0e20 * _CHARGE * _MU_ZERO

    def f(t):
        return jnp.stack(neutral_rates(t, 1.0, 2.0, 1.0e16))

    for t in (-unit, 0.0, 0.05 * unit):
        np.testing.assert_array_equal(f(t)[:-1], 0.0)
        assert np.isfinite(jax.jacrev(f)(t)).all()
    t = 19.0 * unit
    eps = t * 1.0e-5
    expected = (f(t + eps) - f(t - eps)) / (2.0 * eps)
    np.testing.assert_allclose(jax.jacrev(f)(t), expected, rtol=1.0e-7)
    # JOREK uses prescribed temperature slopes for these implicit columns.
    for split, factors in ((True, [1.0, 0.0, 0.0, 0.0, 0.5]), (False, [1.0, 0.5, 1.0, 0.25, 0.5])):

        def trial(delta, split=split):
            return jnp.stack(neutral_rates(t, 1.0, 2.0, 1.0e16, trial=delta, separate=split))

        np.testing.assert_allclose(trial(0.0), f(t))
        np.testing.assert_allclose(
            jax.jacfwd(trial)(0.0), expected * jnp.array(factors), rtol=1.0e-7
        )


@pytest.mark.parametrize("name", ["neutral_750", "neutral_single_750"])
def test_neutral_layout(name, tmp_path):
    folder = DATA / name
    state = load_restart(folder / "initial.h5")
    split = name == "neutral_750"
    expected = (6, 7, 8) if split else (6, 7)
    assert state.neutrals and state.fields[-1] == "rhon"
    assert thermal_indices(750, len(state.fields), neutrals=True) == expected
    cfg = load_namelist(folder / "input", state)
    assert cfg.physics.model == 750 and cfg.physics.n_fields == len(state.fields)
    for compact in (False, True):
        path = tmp_path / f"restart-{compact}.h5"
        if compact:
            write_checkpoint(path, state)
        else:
            JorekHistory(state, cfg).write(path)
        check = load_restart(path)
        assert check.fields == state.fields
        assert compare_physics(check, state).neutral_error == 0.0
        with pytest.raises(ValueError, match="layout"):
            load_restart(path, neutrals=False)
        with h5py.File(path, "r+") as f:
            del f.attrs["jorex_neutrals"]
        assert load_restart(path, neutrals=True).fields == state.fields
        if split:
            assert load_restart(path).fields == state.fields
            assert thermal_indices(750, 10) == expected
        else:
            ambiguous = load_restart(path)
            assert ambiguous.fields[-2:] == ("Ti", "Te")
            with pytest.raises(ValueError, match="layout"):
                compare_physics(ambiguous, state)
    with pytest.raises(ValueError, match="layout"):
        load_namelist(folder / "input", state, neutrals=False)


def test_neutral_settings():
    with pytest.raises(ValueError, match="d_neutral_y"):
        FullMHD(neutrals=FluidNeutrals(d_neutral_y=-1.0))
    with pytest.raises(ValueError, match="with_neutrals"):
        load_namelist(DATA / "neutral_750/input", 710, neutrals=True)


def test_neutral_device_plan_cache_distinguishes_fields():
    two_t = load_restart(DATA / "neutral_750/initial.h5")
    without_neutrals = replace(
        two_t,
        values=two_t.values[..., :-1],
        deltas=two_t.deltas[..., :-1],
        neutrals=False,
    )
    single_t = load_restart(DATA / "neutral_single_750/initial.h5")
    pure_single = replace(
        single_t,
        values=single_t.values[..., :-1],
        deltas=single_t.deltas[..., :-1],
        neutrals=False,
    )
    assert _get_plan(without_neutrals, fix_axis_nodes=True).layout.width == 9 * two_t.n_tor
    assert _get_plan(two_t, fix_axis_nodes=True).layout.width == 10 * two_t.n_tor
    assert _get_plan(pure_single, fix_axis_nodes=True).layout.width == 8 * single_t.n_tor
    assert _get_plan(single_t, fix_axis_nodes=True).layout.width == 9 * single_t.n_tor


def test_neutral_diffusion_gradient_through_step():
    start = load_restart(DATA / "neutral_750/initial.h5")
    cfg = load_namelist(DATA / "neutral_diffusion_750/input", start)
    stepper = prepare_stepper(start, batch_size=8, **cfg.solver_options)
    physics = cfg.physics
    gas = physics.neutrals

    def response(scale):
        updated = replace(
            physics,
            neutrals=replace(
                gas,
                d_neutral_x=gas.d_neutral_x * scale,
                d_neutral_y=gas.d_neutral_y * scale,
            ),
        )
        _, delta = stepper.step(start.values, start.deltas, dt=cfg.timesteps[0], physics=updated)
        return jnp.sum((delta[:, :, 0, -1] * 1.0e3) ** 2)

    grad = jax.jit(jax.grad(response))(1.0)
    f = jax.jit(response)
    h = 1.0e-4
    diff = (f(1.0 + h) - f(1.0 - h)) / (2.0 * h)
    assert abs(grad) > 1.0e-5
    np.testing.assert_allclose(grad, diff, rtol=5.0e-5)
