"""Transport and restart invariants for the pure-plasma modular models."""

from dataclasses import replace
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    JorekHistory,
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    TwoTemperature,
    electron_ion_exchange,
    load_namelist,
    load_restart,
    prepare_stepper,
    write_checkpoint,
)
from jorex.core.restart import thermal_indices
from jorex.physics.modular import coulomb_log, modular_coefficients
from jorex.physics.transport import transport

DATA = Path(__file__).parent / "data/trajectories"


def test_pinch_direction_table_and_gradient():
    m = ModularTransport(v_pinch_gauss=3.0e-6, v_pinch_psin=0.7, v_pinch_sig=0.2)
    x = jnp.array([0.5, 0.7, 0.9])
    np.testing.assert_allclose(
        m.pinch(x, 0.5), np.array([np.exp(-1.0), 1.0, np.exp(-1.0)]) * 3.0e-6
    )
    np.testing.assert_allclose(m.pinch(x, -0.5), -m.pinch(x, 0.5))
    slope = jax.grad(
        lambda peak: m.__class__(v_pinch_gauss=peak, v_pinch_psin=0.7).pinch(0.7, -0.5)
    )(2.0e-6)
    assert slope == -1.0
    profile = load_namelist(DATA / "pinch_table_600/input", 600).physics.modular
    np.testing.assert_allclose(
        profile.pinch(jnp.array([0.36, 0.565, 0.63]), 1.0), [-1.0e-6, 2.5e-6, 5.0e-6]
    )


@pytest.mark.parametrize("temperature", [3.0e-7, 7.0e-7])
def test_resistivity_slopes_are_derivatives_of_the_normalized_log(temperature):
    m = ModularTransport(central_density=0.001, visco_heating=3.0e-6)
    p = ReducedMHD(parallel=ParallelFlow(), modular=m, eta_ohmic=2.0e-6)

    def coefficients(t, rho):
        fields = jnp.zeros((1, 1, 7)).at[..., 4].set(rho).at[..., 5].set(t)
        c = transport(t, eta_ohmic=p.eta_ohmic)
        a, b = modular_coefficients(fields, rho, 0.5, 0.7, c, p, None)
        return jnp.stack([jnp.squeeze(x) for x in (a.eta_T, a.eta_T_ohm, b.heating)]), (a, b)

    t, n = jnp.float64(temperature), jnp.float64(1.2)
    (dt, dn), (a, b) = jax.jacfwd(coefficients, (0, 1), has_aux=True)(t, n)
    np.testing.assert_allclose(
        dt, [a.deta_dT.item(), a.deta_dT_ohm.item(), b.d_heating.item()], rtol=2.0e-14
    )
    np.testing.assert_allclose(dn, [b.d_eta_drho.item(), b.d_ohm_drho.item(), 0.0], rtol=2.0e-14)
    if temperature == 3.0e-7:
        # Independently differenced JOREK mod_plasma_functions.f90 probe.
        np.testing.assert_allclose([dt[0], dn[0]], [-25.37320519, -1.725083576e-7], rtol=2.0e-9)
    np.testing.assert_allclose(
        coulomb_log(n, t, 0.001, separate=False)[0],
        coulomb_log(n, 0.5 * t, 0.001, separate=True)[0],
    )


def test_cold_edge_cannot_reverse_resistivity():
    p = ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport())
    t = 2.08e-7
    fields = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, t, 0.0])

    def eta(p):
        a, _ = modular_coefficients(fields, 1.0, 0.9, 0.7, transport(t), p, None)
        return a.eta_T

    assert not np.isfinite(eta(p))
    assert eta(replace(p, modular=replace(p.modular, eta_coul_log_dep=False))) > 0.0


def test_exchange_rate_uses_the_selected_density_convention():
    cfg = TwoTemperature(central_density=0.009)
    a = electron_ion_exchange(2.0, 6.0e-7, 4.0e-7, cfg)
    b = electron_ion_exchange(2.0, 6.0e-7, 4.0e-7, cfg, per_particle=True)
    assert b.heating > 0.0
    np.testing.assert_allclose(a, np.array(b) * [2, 4, 2, 2], rtol=1.0e-14)


@pytest.mark.parametrize(
    ("name", "model", "split"),
    [
        ("transport_600", 600, False),
        ("species_600", 600, True),
        ("single_750", 750, False),
        ("exchange_750", 750, True),
    ],
)
def test_modular_restart_layout(tmp_path, name, model, split):
    folder = DATA / name
    state = load_restart(folder / "initial.h5")
    config = load_namelist(folder / "input", state)
    assert config.physics.model == state.model == model
    assert config.physics.n_fields == len(state.fields) == (7 if model == 600 else 8) + split
    assert (config.physics.two_temperature is not None) == split
    temperatures = (4, 5, 7) if model == 600 else (6, 7, 8)
    assert thermal_indices(model, len(state.fields)) == (
        temperatures if split else temperatures[:2]
    )
    for compact in (True, False):
        path = tmp_path / f"checkpoint-{compact}.h5"
        if compact:
            write_checkpoint(path, state)
        else:
            JorekHistory(state, config).write(path)
        restored = load_restart(path)
        assert restored.model == model and restored.fields == state.fields
        np.testing.assert_array_equal(restored.values, state.values)
    with pytest.raises(ValueError, match="layout"):
        load_namelist(folder / "input", state, two_temperature=not split)
    with h5py.File(path, "r+") as f:
        f["n_var"][0] = 10
    with pytest.raises(ValueError, match=f"Model {model}"):
        load_restart(path)


def test_modular_settings_validate():
    with pytest.raises(ValueError, match="ParallelFlow"):
        ReducedMHD(modular=ModularTransport())
    for k, v in [
        ("v_pinch_sig", 0.0),
        ("t_max_visco", -1.0),
        ("visco_heating", -1.0),
        ("central_density", 0.0),
    ]:
        with pytest.raises(ValueError, match=k):
            ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(**{k: v}))
    with pytest.raises(ValueError, match="v_pinch_gauss"):
        load_namelist(DATA / "pinch_600/input", 303)
    with pytest.raises(ValueError, match="temperature profiles"):
        load_namelist(DATA / "species_600/input", 600, two_temperature=False)
    with pytest.raises(ValueError, match="Model 600"):
        load_namelist(DATA / "wave_303/input", 303, two_temperature=True)


def test_pinch_sensitivity_through_the_implicit_solve():
    state = load_restart(DATA / "transport_600/initial.h5")
    cfg = load_namelist(DATA / "pinch_600/input", state)
    stepper = prepare_stepper(state, batch_size=8, **cfg.solver_options)
    physics = cfg.physics

    def response(scale):
        settings = replace(physics.modular, v_pinch_gauss=physics.modular.v_pinch_gauss * scale)
        _, delta = stepper.step(
            state.values,
            state.deltas,
            dt=cfg.timesteps[0],
            physics=replace(physics, modular=settings),
        )
        return jnp.sum(delta[:, 0, 0, 4] ** 2)

    gradient = jax.jit(jax.grad(response))(1.0)
    h = 1.0e-4
    f = jax.jit(response)
    difference = (f(1.0 + h) - f(1.0 - h)) / (2 * h)
    assert gradient > 1.0e-6
    np.testing.assert_allclose(gradient, difference, rtol=2.0e-5)
