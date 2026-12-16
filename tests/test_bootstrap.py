"""Surface-dependent current drive, replay conventions and derivatives."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    Bootstrap,
    FullMHD,
    ReducedMHD,
    bootstrap_surfaces,
    flux_surfaces,
    load_namelist,
    load_restart,
)
from jorex.core.flux import limiter_edges
from jorex.physics.bootstrap import _bootstrap_surfaces, _sauter, _source

DATA = Path(__file__).parent / "data/trajectories"


def _case():
    path = DATA / "bootstrap_303"
    initial = load_restart(path / "initial.h5")
    settings = load_namelist(path / "input", initial)
    return initial, settings.physics


def test_intermediate_profiles_against_instrumented_jorek():
    initial, phys = _case()
    assert phys.bootstrap == Bootstrap(0.0002, 0.96, jorek=True)
    surfaces = bootstrap_surfaces(initial, f0=phys.f0, options=phys.bootstrap)
    with np.load(DATA / "bootstrap_303/bootstrap.npz") as ref:
        np.testing.assert_allclose(surfaces.psi_n, ref["psi_n"], rtol=1.0e-12)
        np.testing.assert_allclose(surfaces.q, ref["q"][0], rtol=2.0e-6)
        np.testing.assert_allclose(surfaces.mean_field, ref["mean_field"][0], rtol=1.0e-6)
        np.testing.assert_allclose(
            surfaces.trapped_fraction, ref["trapped_fraction"][0], rtol=1.0e-4
        )
        assert float(surfaces.minor_radius) == pytest.approx(ref["minor_radius"][0], rel=2.0e-6)
    assert surfaces.q[0] == surfaces.q[1] == 0.0
    # Upstream skips the first nonzero surface. Check the finite result
    # independently by integrating dl/(R |grad psi|) on polar rays.
    reference = flux_surfaces(initial, [0.032], f0=phys.f0, n_theta=128)
    physical = bootstrap_surfaces(initial, f0=phys.f0)
    assert float(physical.sample(0.032)[0]) == pytest.approx(reference.q[0], rel=5.0e-4)
    assert np.all(physical.q < 0.0)
    assert np.all(np.diff(physical.trapped_fraction) > 0.0)


@pytest.mark.parametrize("replay", [True, False])
def test_moving_surfaces_and_reverse_derivative(replay):
    state, phys = _case()
    psi = jnp.asarray(state.values[state.vertex, 0, :, 0] * state.size)
    rz = jnp.asarray(state.x[state.vertex] * state.size[..., None])
    edges = limiter_edges(state)

    def quantity(scale):
        table = _bootstrap_surfaces(
            psi * scale, rz, edges, phys.f0, Bootstrap(jorek=replay, cutoff=0.96, n_theta=32)
        )
        q, ft, b = table.sample(jnp.float64(0.5), jorek=replay)
        return q + ft + b

    value, derivative = jax.jit(jax.value_and_grad(quantity))(1.0)
    assert np.isfinite(value)
    f = jax.jit(quantity)
    eps = 2.0e-5
    fd = (f(1.0 + eps) - f(1.0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(derivative, fd, rtol=1.0e-5, atol=1.0e-8)


def test_source_units_direction_cutoff_and_coefficients():
    state, phys = _case()
    opts = replace(phys.bootstrap, jorek=False, minor_radius=0.875)
    assert opts.density_unit == pytest.approx(2.0e16)
    opts = replace(opts, central_density=0.002)
    si = replace(opts, central_density=2.0e17)
    table = bootstrap_surfaces(state, f0=phys.f0, options=opts)
    assert table.minor_radius == 0.875
    s = jnp.array([0.2, 0.5, 0.73, 0.98])

    def current(options, amplitude, width):
        return _source(
            10.0,
            0.2,
            s,
            width,
            ((1.0, -0.1), (1.0e-6, amplitude), (2.0e-6, amplitude)),
            table,
            options,
            phys.f0,
            0.01,
            1.0e-8,
        )

    base = current(si, -1.0e-6, 0.2)
    assert np.all(base[:-1] > 0.0)
    assert base[-1] == 0.0
    np.testing.assert_allclose(base, -current(opts, -1.0e-6, -0.2))
    no_trapped = _sauter(jnp.float64(0.1), jnp.float64(1.0), jnp.float64(0.0))
    np.testing.assert_array_equal(no_trapped, np.zeros(3))
    grad = jax.grad(lambda slope: jnp.sum(current(opts, slope, 0.2)))(-1.0e-6)
    assert np.isfinite(grad) and grad < 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"central_density": np.nan},
        {"central_density": 1.0e-9},
        {"cutoff": 1.001},
        {"n_theta": 12},
        {"minor_radius": 0.0},
        {"minor_radius": -1.0},
        {"jorek": 1},
    ],
)
def test_invalid_bootstrap_options(bad):
    with pytest.raises((TypeError, ValueError)):
        Bootstrap(**bad)


def test_bootstrap_requires_a_profile_and_supported_physics():
    with pytest.raises(ValueError, match="equilibrium"):
        FullMHD(bootstrap=Bootstrap())
    with pytest.raises(ValueError, match="equilibrium"):
        ReducedMHD(bootstrap=Bootstrap())
