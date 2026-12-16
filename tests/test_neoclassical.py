"""Poloidal friction, signed tabulated flow and regularization near the axis."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import FullMHD, Neoclassical, load_namelist
from jorex.models.model199 import Parameters, Profiles, _ParallelPoint, _point_system
from jorex.models.model710 import _weak_form, magnetic_field, weak_form
from jorex.physics.two_temperature import species_coefficients

DATA = Path(__file__).parent / "data/trajectories"


def test_profile_domain_and_sign():
    friction = load_namelist(DATA / "neo_710/input", 710, n_tor=5).physics.neoclassical
    flux = jnp.array([0.0, 0.099, 0.1, 0.22, 0.81, 0.995, 0.996, 1.01])
    mu, ki = friction.evaluate(flux, full=True)
    assert mu[2] > 0 and mu[5] > 0
    np.testing.assert_array_equal(mu[jnp.array([0, 1, 6, 7])], 0.0)
    np.testing.assert_allclose(mu[3:5], [5.0e-5, 5.0e-6])
    np.testing.assert_allclose(ki[3:5], [-0.6, 1.8])
    assert friction.evaluate(0.05)[0] > 0 and friction.evaluate(1.01)[0] == 0
    assert Neoclassical(0.1, -2.0).evaluate(0.8) == (0.1, -2.0)
    with pytest.raises(ValueError, match="amu"):
        Neoclassical(-0.001)
    with pytest.raises(ValueError, match="paired"):
        Neoclassical(table=friction.table[::-1])
    # Pytree round-trip must accept negative cotangents without failing __post_init__.
    leaves, treedef = jax.tree_util.tree_flatten(Neoclassical(0.1, -2.0))
    neg = jax.tree_util.tree_unflatten(treedef, [-1.5 for _ in leaves])
    assert neg.amu == -1.5 and neg.aki == -1.5 and neg.table is None


def test_full_friction_removes_poloidal_energy():
    state = jnp.zeros((4, 8)).at[0, 3:].set(jnp.array([0.1, -0.2, 0.3, 1.4, 0.2]))
    state = state.at[2, 0].set(0.7).at[1, 0].set(0.5)
    test = jnp.array([[1.0, 0.2, 0.3]])
    r, f = 2.0, 3.0
    src = jnp.zeros((1, 3))
    p = FullMHD(neoclassical=Neoclassical(0.08, 0.0))
    plain = replace(p, neoclassical=None)

    def contribution(state, params):
        return weak_form(state, r, f, src, test, params, 0.5)[0][0, 3:6]

    force = contribution(state, p) - contribution(state, plain)
    b = magnetic_field(state, r, f)
    v = state[0, 3:5]
    power = -0.08 * state[0, 6] * jnp.dot(b, b) * (jnp.dot(b[:2], v) / jnp.dot(b[:2], b[:2])) ** 2
    assert power < 0
    np.testing.assert_allclose(jnp.dot(force[:2], v), power)
    np.testing.assert_allclose(force[2], jnp.dot(b[:2], force[:2]))

    # This matrix freezes the force vector, while an outer derivative
    # of the physical residual must still respond to changing velocity.
    def matrix(trial, params):
        return _weak_form(trial, r, f, src, test, params, 0.5, implicit=True, background=state)[0][
            0, 3:6
        ]

    def slope(fn, params):
        return jax.jvp(
            lambda x: fn(x, params), (state,), (jnp.zeros_like(state).at[0, 3].set(1.0),)
        )[1]

    np.testing.assert_array_equal(slope(matrix, p), slope(matrix, plain))
    exact = replace(p, jorek_linearization=False)
    gradient = slope(contribution, p) - slope(contribution, plain)
    assert gradient[0] < 0
    np.testing.assert_allclose(slope(matrix, exact) - slope(matrix, plain), gradient)


@pytest.mark.parametrize("model", [303, 401])
@pytest.mark.parametrize("slope", [0.0, 0.02, 0.7])
def test_reduced_friction_derivative(model, slope):
    # Identity mapping in R,Z. Vary B_theta through the regularization
    # scale and differentiate both projections w.r.t. the parallel flow.
    r, f, n, mu, velocity = 2.0, 3.0, 1.25, 0.08, 0.25
    state = jnp.zeros((4, 7 if model == 303 else 8)).at[0, 4:7].set(jnp.array([n, 0.15, velocity]))
    state = state.at[1, 0].set(slope)
    split = None
    if model == 401:
        state = state.at[0, 7].set(0.2)
        params = load_namelist(DATA / "exchange_401/input", 401, n_tor=5).physics
        points = species_coefficients(state[None, None, 0, :], jnp.ones((1, 1)), params)
        split = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, 1))[0, 0], points)
    rz = jnp.array([[r, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = Parameters(0.1, 0.1, 0.5, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def system(dx, friction):
        point = _ParallelPoint(n, 0.0, 0.0, 0.0, friction)
        return _point_system(
            dx, state, jnp.zeros_like(dx), rz, p, Profiles(parallel=point, species=split)
        )

    direction = jnp.zeros_like(state).at[0, 6].set(1.0)

    def friction_terms(dx):
        lhs, load = system(dx, (mu, 0.0))
        base, control = system(dx, None)
        return lhs - base, load - control

    (_, load), (delta, _) = jax.jvp(friction_terms, (jnp.zeros_like(state),), (direction,))
    btheta2 = (slope / r) ** 2
    b2 = btheta2 + (f / r) ** 2
    damping = p.dt * r * n * mu * b2 * btheta2 / (btheta2 + 1.0e-3)
    expected = (
        jnp.zeros_like(load)
        .at[0, 6]
        .set(damping)
        .at[1, 1]
        .set(damping * slope / (btheta2 + 1.0e-3))
    )
    np.testing.assert_allclose(load, -velocity * expected, atol=2.0e-15)
    np.testing.assert_allclose(delta, p.theta * expected, atol=2.0e-15)


def test_neoclassical_pytree_grad_matches_finite_difference():
    state = jnp.zeros((4, 8)).at[0, 3:].set(jnp.array([0.1, -0.2, 0.3, 1.4, 0.2]))
    state = state.at[2, 0].set(0.7).at[1, 0].set(0.5)
    test = jnp.array([[1.0, 0.2, 0.3]])
    r, f = 2.0, 3.0
    src = jnp.zeros((1, 3))
    weights = jnp.array([1.3, -0.7, 0.9])
    base = FullMHD(neoclassical=Neoclassical(0.08, 0.25))

    def loss(phys):
        # Negative weight ensures negative cotangents round-trip through Neoclassical.
        return -jnp.dot(weights, weak_form(state, r, f, src, test, phys, 0.5)[0][0, 3:6])

    grad = jax.jit(jax.grad(loss))(base)
    assert isinstance(grad.neoclassical, Neoclassical)
    eps = 1.0e-7
    for field_name in ("amu", "aki"):
        plus = replace(
            base,
            neoclassical=replace(
                base.neoclassical, **{field_name: getattr(base.neoclassical, field_name) + eps}
            ),
        )
        minus = replace(
            base,
            neoclassical=replace(
                base.neoclassical, **{field_name: getattr(base.neoclassical, field_name) - eps}
            ),
        )
        fd = float((loss(plus) - loss(minus)) / (2.0 * eps))
        ad = float(getattr(grad.neoclassical, field_name))
        assert np.isfinite(ad)
        np.testing.assert_allclose(ad, fd, rtol=1.0e-7, atol=1.0e-12)
