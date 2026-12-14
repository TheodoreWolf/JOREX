"""Independent pointwise checks for the compressible full MHD equations."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.model710 import FullMHD, _point, magnetic_field, mass_matrix, weak_form


def test_curl_is_solenoidal():
    # Manufacture a vector potential with all three derivatives nonzero.
    # Coordinates are R, Z, phi and the potentials are A3, AR, AZ.
    def potential(x):
        r, z, phi = x
        c, s = jnp.cos(phi), jnp.sin(phi)
        return jnp.array([r * z * s, r * z * c, r**2 * s + z**2 * c])

    def field(x):
        q = jnp.zeros((4, 8)).at[1:, :3].set(jax.jacfwd(potential)(x).T)
        return magnetic_field(q, x[0], 5.0)

    point = jnp.array([2.0, 0.7, 0.35])
    r, z, phi = np.asarray(point)
    c, s = np.cos(phi), np.sin(phi)
    expected = [
        (r * s - r * r * c + z * z * s) / r,
        -(r + 1) * z * s / r,
        2 * r * s - r * c + 5 / r,
    ]
    np.testing.assert_allclose(field(point), expected, rtol=2e-15, atol=2e-15)
    jac = jax.jacfwd(field)(point)
    div = jac[0, 0] + field(point)[0] / r + jac[1, 1] + jac[2, 2] / r
    np.testing.assert_allclose(div, 0, atol=2e-15)


def test_mass_projects_momentum_and_differentiates_pressure():
    q = np.zeros((4, 8))
    q[0, 6:] = [2.0, 0.25]
    q[2, 0], q[1, 0] = 1.0, 3.0
    # R=2 and F=4 give B=(1/2, -3/2, 2). The third velocity row
    # is rho B dot du, and the thermal row is T d(rho) + rho dT.
    expected = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0])
    expected[5, 3:6] = [1.0, -3.0, 4.0]
    expected[7, 6] = 0.25
    np.testing.assert_array_equal(mass_matrix(q, 2.0, 4.0), expected)


def test_ideal_toroidal_field():
    # A constant test function in R,Z, a toroidal B=3 and uniform velocity.
    # div(u)=1 from the cylindrical metric, u.grad(rho)=3.5, u.grad(T)=0.625.
    q = np.zeros((4, 8))
    q[0, 3:] = [2.0, -1.0, 4.0, 3.0, 0.25]
    q[1:, 6] = [0.5, -1.0, 0.75]
    q[1:, 7] = [0.125, 0.125, 0.25]
    basis = np.array([[1.0, 0.0, 0.0]])
    plain, phi = weak_form(q, 2.0, 6.0, np.zeros_like(basis), basis, FullMHD(eta=0.0))
    # Radial momentum includes centrifugal, pressure and Maxwell terms.
    # The parallel projection leaves the pressure term in the phi-test row.
    np.testing.assert_allclose(
        plain[0], [0, -3, -6, 24 + 0.375 - 2.25, 0, -36, -6.5, -4], rtol=2e-15
    )
    np.testing.assert_allclose(phi[0], [0, 0, 0, 0, 0, 1.125, 0, 0], rtol=2e-15)


def test_local_linearization():
    rng = np.random.default_rng(710)
    q = jnp.asarray(rng.normal(size=(4, 8))).at[0, 6:].set(jnp.array([1.3, 0.5]))
    direction = rng.normal(size=q.shape)
    basis, source = rng.normal(size=(2, 3, 3))
    args = (2.5, 3.0, source, basis)
    physics = FullMHD(
        eta=0.05,
        viscosity=0.1,
        d_perp=0.04,
        d_parallel=0.2,
        k_perp=0.05,
        k_parallel=0.5,
        jorek_linearization=False,
    )
    jac, rhs, _ = _point(q, *args, physics)
    tangent = np.einsum("...ij,ij->...", jac, direction)

    def centered(h):
        plus = weak_form(q + h * direction, *args, physics)
        minus = weak_form(q - h * direction, *args, physics)
        return (plus - minus) / (2 * h)

    h = 2.0**-10
    numerical = (4 * centered(h / 2) - centered(h)) / 3
    np.testing.assert_allclose(tangent, numerical, rtol=1e-9, atol=2e-10)

    # The pinned implicit matrix has a nonstandard centrifugal derivative.
    # Switching it on must leave the residual unchanged.
    legacy, legacy_rhs, _ = _point(q, *args, replace(physics, jorek_linearization=True))
    np.testing.assert_array_equal(legacy_rhs, rhs)
    expected = np.zeros_like(jac)
    up, rho = q[0, 5:7]
    expected[0, :, 3, 0, 5] = 2 * basis[:, 0] * rho * (up**2 - up) / args[0]
    expected[0, :, 5, 0, 5] = expected[0, :, 3, 0, 5] * magnetic_field(q, *args[:2])[0]
    np.testing.assert_allclose(legacy - jac, expected, atol=1e-14, rtol=1e-14)


def test_transport_tangent_against_finite_differences():
    """Exercise mixed perturbations, including density and magnetic denominators."""
    rng = np.random.default_rng(711)
    q, direction = rng.normal(size=(2, 5, 8))
    q[:, 7] *= 1e-3
    direction[:, 7] *= 1e-3
    q[0, 6:] = [1.25, 1.8e-3]
    basis = rng.normal(size=(3, 4))
    source = rng.normal(size=(3, 3))
    p = FullMHD(
        tau_ic=0.01,
        viscosity=0.1,
        eta=0.02,
        visco_num=0.05,
        d_perp=0.04,
        d_parallel=0.2,
        k_parallel=0.5,
        eta_t_dependent=True,
        viscosity_t_dependent=True,
        k_t_dependent=True,
        jorek_linearization=False,
    )

    def force(fields):
        return weak_form(fields, 2.5, 3.0, source, basis, p)

    _, tangent = jax.jvp(force, (jnp.asarray(q),), (jnp.asarray(direction),))

    def centered(h):
        return (force(q + h * direction) - force(q - h * direction)) / (2 * h)

    h = 2.0**-10
    numerical = (4 * centered(h / 2) - centered(h)) / 3
    np.testing.assert_allclose(tangent, numerical, rtol=1e-9, atol=2e-10)


@pytest.mark.parametrize("bad", [{"eta": -1.0}, {"gamma": 1.0}, {"theta": 1.1}, {"k_perp": np.nan}])
def test_invalid_physics(bad):
    with pytest.raises(ValueError):
        FullMHD(**bad)
