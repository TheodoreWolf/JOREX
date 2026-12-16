"""Rotation initialization, tabulated targets, and torque balance."""

from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jorex import FullMHD, initialize_from_namelist, load_namelist
from jorex.core.mesh import rectangular_mesh
from jorex.models.model710 import weak_form
from jorex.physics.profiles import FluxProfile
from jorex.setup.initialization import Equilibrium, _rotation_field

DATA = Path(__file__).parent / "data/trajectories"


def test_velocity_reversal_from_tabulated_profile():
    run = DATA / "rotation_401"
    state, config = initialize_from_namelist(run / "startup.input", 401, n_tor=5, n_plane=8)
    assert not config.restart and "rot_file" not in config.ignored_keys
    actual = state.values[:, 0, :, 6]
    with np.load(run / "initial_flow.npz") as data:
        reference = data["vpar"]
    assert actual[:, 0].min() < 0 < actual[:, 0].max()
    # Compare the signed profile including derivatives on a mesh
    # generated independently from the analytic boundary.
    assert np.linalg.norm(actual - reference) < 1.0e-6 * np.linalg.norm(reference)


def test_angular_profile_mixed_derivative():
    config = load_namelist(DATA / "angular_303/input", 303, n_tor=5)
    assert not config.physics.parallel.normalized_velocity_profile
    profiles = config.physics.equilibrium
    target = FluxProfile(0.02, 0.02, (0.0, 0.0, 0.0, 1.0, 5.0))
    profiles = replace(profiles, rotation=target)
    mesh = rectangular_mesh(3, 3, r_begin=1.0, r_end=3.0, z_begin=-1.0, z_end=1.0)
    x = mesh.x.copy()
    x[:, 1:, 0] = [0.2, -0.1, 0.03]
    mesh = replace(mesh, x=x)
    psi = np.zeros_like(x[:, :, 0])
    eq = Equilibrium(mesh, profiles, psi, psi, -1.0, 0, 0.0)
    v = _rotation_field(eq, False)
    radius = x[:, 0, 0]
    expected = (
        2
        * np.pi
        * 0.02
        / profiles.f0
        * np.column_stack(
            (
                radius**2,
                0.4 * radius,
                -0.2 * radius,
                2 * (0.03 * radius - 0.02),
            )
        )
    )
    np.testing.assert_allclose(v, expected, rtol=1.0e-14)
    samples = _rotation_field(eq, True)
    np.testing.assert_array_equal(samples[:, 0], 0.02)
    np.testing.assert_array_equal(samples[:, 1:], 0.0)


def test_viscous_torque_vanishes_at_target():
    p = FullMHD(viscosity=0.1)
    rotation = jnp.array([0.01, 0.004, -0.002])
    q = jnp.zeros((4, 8)).at[:3, 5].set(rotation).at[0, 6:].set(jnp.array([1.0, 0.2]))
    # Both poloidal and field-parallel projections include the target.
    q = q.at[1, 0].set(0.2).at[2, 0].set(-0.7)
    basis = jnp.array([[1.0, 0.2, -0.3], [0.4, 0.1, 0.5]])
    source = jnp.zeros((2, 3))

    def applied(physics, rotation):
        return weak_form(q, 2.0, 1.0, source, basis, physics, rotation=rotation)

    frozen = applied(replace(p, viscosity=0.0), None)
    assert np.max(abs(applied(p, None) - frozen)) > 1.0e-5
    np.testing.assert_allclose(applied(p, rotation), frozen, atol=2.0e-16)
    with pytest.raises(ValueError, match="velocity"):
        load_namelist(DATA / "angular_303/input", 199, n_tor=5)
