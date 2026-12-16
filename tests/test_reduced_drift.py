"""Independent checks of the Hessian and reduced diamagnetic forces."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import ParallelFlow, ReducedMHD, load_namelist
from jorex.models.model199 import (
    Parameters,
    Profiles,
    _laplacian,
    _ParallelPoint,
    _point_system,
    _poloidal_hessian,
)
from jorex.physics.two_temperature import species_coefficients

DATA = Path(__file__).parent / "data/trajectories"


def test_curved_element_chain_rule():
    # Compare transformed derivatives of a family of manufactured
    # functions to differentiating them directly in physical space.
    def mapping(st):
        s, t = st
        return jnp.array([2.0 + s + 0.2 * t**2 - 0.3 * s * t, -0.5 + t + 0.1 * s**2 + 0.15 * s * t])

    def fields(x):
        r, z = x
        return jnp.array([1.0, r, z, r * z, r**2, z**2, jnp.cos(r * z)])

    def jet(f):
        def at(st):
            ds, dt = jax.jacfwd(f)(st).T
            second = jax.jacfwd(jax.jacfwd(f))(st)
            return jnp.stack((f(st), ds, dt, second[:, 0, 1], second[:, 0, 0], second[:, 1, 1]))

        return jax.vmap(at)(jnp.array([[0.3, 0.1], [0.2, 0.8], [0.8, 0.5]]))

    rz = jet(mapping)
    h = jet(lambda x: fields(mapping(x)))
    exact = jax.vmap(jax.jacfwd(jax.jacfwd(fields)))(rz[:, 0])
    expected = exact[:, :, jnp.array([0, 0, 1]), jnp.array([0, 1, 1])].swapaxes(1, 2)
    np.testing.assert_allclose(_poloidal_hessian(h, rz), expected, atol=2.0e-14)
    dr = jax.vmap(jax.jacfwd(fields))(rz[:, 0])[:, :, 0]
    lap, jac = _laplacian(h, rz)
    assert np.min(jac) > 0
    np.testing.assert_allclose(
        lap, expected[:, 0] + expected[:, 2] + dr / rz[:, 0, :1], atol=2.0e-14
    )


def test_ion_and_electron_pressure_gradients():
    # With no poloidal flow or vorticity, the ion pressure gradient
    # enters the density equation while Pe drives the flux equation.
    r, f, n, tau = 2.0, 3.0, 1.1, 0.03
    state = jnp.zeros((7, 8)).at[0, 4:].set(jnp.array([n, 0.25, 0.0, 0.75]))
    state = state.at[1, 0].set(0.4).at[2, 5].set(-0.2).at[2, 7].set(0.5).at[-1, 7].set(-0.1)
    rz = jnp.array([[r, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = Parameters(0.2, 0.2, 0.5, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    physics = load_namelist(DATA / "exchange_401/input", 401, n_tor=5).physics
    physics = replace(
        physics, two_temperature=replace(physics.two_temperature, thermalization=False)
    )
    points = species_coefficients(state[None, None, 0, :], jnp.ones((1, 1)), physics)
    split = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, 1))[0, 0], points)

    def terms(tau_ic):
        flow = _ParallelPoint(n, 0.0, 0.0, 0.0, tau_ic=tau_ic)
        profiles = Profiles(parallel=flow, species=split)
        return _point_system(jnp.zeros_like(state), state, jnp.zeros_like(state), rz, p, profiles)[
            1
        ]

    b2 = (f**2 + 0.4**2) / r**2
    rhs = terms(tau) - terms(0.0)
    target = jnp.zeros_like(rhs)
    target = target.at[0, 4].set(4 * tau * r * n * (-0.2) * p.dt)
    target = target.at[0, 0].set(2 * tau * (f / r) ** 2 / b2 * (-0.4 * 0.5 + f / r * (-0.1)) * p.dt)
    np.testing.assert_allclose(rhs, target, atol=1.0e-14)
    np.testing.assert_allclose(jax.jacfwd(terms)(tau), target / tau, atol=1.0e-13)
    with pytest.raises(ValueError, match="tau_ic"):
        ReducedMHD(parallel=ParallelFlow(tau_ic=np.nan))
