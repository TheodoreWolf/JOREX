"""Local pressure, energy transfer and transport tests for full two-fluid heat."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    FullMHD,
    FullTransport,
    TwoTemperature,
    load_namelist,
    load_restart,
    prepare_stepper,
)
from jorex.models.model710 import _point, mass_matrix, plane_integrals, weak_form
from jorex.models.reference.kink import kink_inputs
from jorex.physics.modular import full_resistivity

DATA = Path(__file__).parent / "data/trajectories"


@pytest.mark.parametrize("case", ["transport_750", "drift_750", "hyper_750"])
def test_shared_drive_projection_matches_ordered_trials(case):
    """Compare every spatial block before combining the toroidal modes."""
    state = load_restart(DATA / "exchange_750/initial.h5")
    cfg = load_namelist(DATA / case / "input", state)
    p = cfg.physics
    data, _ = kink_inputs(state, profile=p.profile, second=p.hyperdiffusion)
    element = jax.tree.map(lambda x: x[len(state.vertex) // 2], data)
    # One plane is sufficient for the spatial projection. Preserve the
    # trial and test Laplacians separately in the hyperdiffusive case.
    for key in ("q", "q2"):
        if key in element:
            element[key] = element[key][:, :1]

    @jax.jit
    def integrate(elem):
        return plane_integrals(elem, cfg.timesteps[0], p)

    ordered = integrate(element)
    shared = integrate({**element, "source": element["source"][:, 0]})
    for actual, expected in zip(shared, ordered, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)


def test_mass_and_equal_opposite_exchange():
    q = jnp.zeros((4, 9)).at[0, 6:].set(jnp.array([2.0, 6.0e-7, 4.0e-7]))
    mass = mass_matrix(q, 2.0, 4.0)
    np.testing.assert_array_equal(mass[7:, 6:], [[6.0e-7, 2, 0], [4.0e-7, 0, 2]])
    p = FullMHD(two_temperature=TwoTemperature(), eta=0.0, viscosity=0.0)
    args = (2.0, 4.0, jnp.zeros(3), jnp.array([[1.0, 0.0, 0.0]]))
    assert p.model == 750 and p.n_fields == 9
    rhs = weak_form(q, *args, p)
    assert rhs[0, 0, 7] < 0
    np.testing.assert_allclose(rhs[0, 0, 7], -rhs[0, 0, 8], rtol=1.0e-14)
    equal = q.at[0, 7:].set(5.0e-7)
    np.testing.assert_array_equal(weak_form(equal, *args, p)[0, 0, 7:], 0.0)


@pytest.mark.parametrize("prescribed", [True, False])
def test_conductivity_trial_and_background(prescribed):
    # A purely toroidal field projects only the phi derivative. Change
    # the value of Te at fixed gradient to isolate the derivative of kappa.
    cfg = load_namelist(DATA / "conductivity_750/input", 750)
    p = replace(cfg.physics, jorek_linearization=prescribed)
    q = jnp.zeros((4, 9)).at[0, 6:].set(jnp.array([1.0, 0.001, 0.001])).at[3, 8].set(0.002)
    args = (2.0, 4.0, jnp.zeros(3), jnp.array([[1.0, 0.0, 0.0]]), p, 0.25)
    jac, rhs, _ = _point(q, *args)
    expected = -p.two_temperature.electron.zk_par * 0.002 / 4.0
    np.testing.assert_allclose(rhs[1, 0, 8], expected, rtol=1.0e-13)
    derivative = 2.5 * expected / q[0, 8]
    np.testing.assert_allclose(jac[1, 0, 8, 0, 8], 0.0 if prescribed else derivative, atol=1.0e-14)

    def flux(te):
        return weak_form(q.at[0, 8].set(te), *args)[1, 0, 8]

    np.testing.assert_allclose(jax.grad(flux)(q[0, 8]), derivative, rtol=1.0e-12)


def test_full_resistivity_residual_slope():
    p = replace(load_namelist(DATA / "transport_750/input", 750).physics, jorek_linearization=False)

    def transport(t):
        return full_resistivity(t, 1.6, p, p.eta)

    for t in (8.0e-5, 8.0e-4):
        eta, slope = transport(t)
        assert eta > 0 and slope < 0
        np.testing.assert_allclose(jax.grad(lambda x: transport(x)[0])(t), slope, rtol=1.0e-13)


def test_signed_model750_hyper_resistivity():
    with pytest.warns(RuntimeWarning, match="amplifies"):
        positive = load_namelist(DATA / "positive_750/input", 750).physics
    negative = load_namelist(DATA / "negative_750/input", 750).physics
    assert positive.eta_num == negative.eta_num > 0.0
    assert positive.modular.jorek_hyper_resistivity
    assert not negative.modular.jorek_hyper_resistivity
    q = (
        jnp.zeros((5, 9))
        .at[0, 6:]
        .set(jnp.array([1.0, 0.001, 0.001]))
        .at[4, :3]
        .set(jnp.array([2.0, 3.0, -4.0]))
    )

    def power(p):
        rhs = weak_form(q, 2.0, 4.0, jnp.zeros(3), jnp.array([[0.0, 0.0, 0.0, 1.0]]), p, 0.4)
        return jnp.dot(rhs[0, 0, :3], q[4, :3])

    assert power(positive) > 0
    np.testing.assert_allclose(power(negative), -29 * negative.eta_num, rtol=1.0e-14)
    assert not FullTransport().jorek_hyper_resistivity


def test_model750_settings():
    with pytest.raises(ValueError, match="zk_i_perp_num"):
        FullMHD(modular=FullTransport(zk_i_perp_num=-1.0))
    with pytest.raises(TypeError, match="eta_coul_log_dep"):
        FullMHD(modular=FullTransport(eta_coul_log_dep=42))
    with pytest.raises(ValueError, match="two-rank"):
        FullMHD(two_rank=True, modular=FullTransport())
    with pytest.raises(ValueError, match="temperature profiles"):
        load_namelist(DATA / "exchange_750/input", 750, two_temperature=False)


def test_species_conduction_gradient_through_step():
    start = load_restart(DATA / "exchange_750/initial.h5")
    cfg = load_namelist(DATA / "conductivity_750/input", start)
    stepper = prepare_stepper(start, batch_size=8, **cfg.solver_options)
    p = cfg.physics
    split = p.two_temperature

    def response(scale):
        electron = replace(split.electron, zk_par=split.electron.zk_par * scale)
        physics = replace(p, two_temperature=replace(split, electron=electron))
        _, delta = stepper.step(start.values, start.deltas, dt=cfg.timesteps[0], physics=physics)
        return jnp.sum((delta[:, 1:, 0, 8] * 1.0e5) ** 2)

    grad = jax.jit(jax.grad(response))(1.0)
    f = jax.jit(response)
    h = 1.0e-4
    diff = (f(1 + h) - f(1 - h)) / (2 * h)
    assert abs(grad) > 1.0e-5
    np.testing.assert_allclose(grad, diff, rtol=2.0e-5)


def test_optional_zero_fields_fold_statically_in_pytrees():
    from jorex import FluidNeutrals, SpeciesHeat

    # Exact Python 0.0 optional hyperdiffusion fields must stay static under jit
    # so FullMHD.hyperdiffusion does not unexpectedly demand second derivatives.
    seen = []

    @jax.jit
    def check_hyper(phys):
        seen.append(phys.hyperdiffusion)
        return jnp.float64(0.0)

    base = FullMHD(two_temperature=TwoTemperature(), neutrals=FluidNeutrals())
    check_hyper(base)
    assert seen == [False]

    # Passing jnp.float64(0.0) keeps a zero parameter dynamic for AD at zero.
    dyn_transport = replace(base, modular=replace(base.modular, zk_i_perp_num=jnp.float64(0.0)))
    dyn_neutral = replace(base, neutrals=replace(base.neutrals, dn_perp_num=jnp.float64(0.0)))
    check_hyper(dyn_transport)
    check_hyper(dyn_neutral)
    assert seen == [False, True, True]

    # SpeciesHeat also folds exact zero heat and empty gaussians statically.
    leaves_static, treedef = jax.tree_util.tree_flatten(SpeciesHeat())
    assert len(leaves_static) == 3  # t_0, zk_par, zk_perp
    neg = jax.tree_util.tree_unflatten(treedef, [-1.0 for _ in leaves_static])
    assert neg.t_0 == -1.0 and neg.heat == 0.0 and neg.gaussians == ()
