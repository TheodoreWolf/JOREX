import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.core.elements import cubic_basis, fourier_basis, gauss4

EPS = np.finfo(np.float64).eps


def test_gauss4_integrates_monomials_through_degree_seven():
    nodes, weights = gauss4()
    assert nodes.shape == weights.shape == (4,)
    assert nodes.dtype == weights.dtype == jnp.float64
    powers = jnp.arange(8)
    moments = weights @ (nodes[:, None] ** powers)
    np.testing.assert_allclose(moments, 1 / (1 + np.arange(8)), atol=2 * EPS, rtol=0)


def test_corner_order_and_inward_control_offsets():
    s = jnp.array([0, 1, 1, 0])
    t = jnp.array([0, 0, 1, 1])
    table = jax.vmap(cubic_basis)(s, t)
    assert table.shape == (4, 6, 4, 4)
    assert table.dtype == jnp.float64

    # At each corner only that vertex contributes to these four rows.
    # Control offsets point inward, so the slopes change sign at the far end.
    expected = np.zeros((4, 4, 4, 4))
    for i, (ds, dt) in enumerate([(3, 3), (-3, 3), (-3, -3), (3, -3)]):
        expected[i, :, i, :] = np.diag([1, ds, dt, ds * dt])
    np.testing.assert_array_equal(table[:, :4], expected)


def test_bicubic_reproduction_on_gauss_grid():
    nodes, _ = gauss4()
    s, t = jnp.meshgrid(nodes, nodes, indexing="ij")
    s, t = s.ravel(), t.ravel()
    table = jax.jit(jax.vmap(cubic_basis))(s, t)

    # s**3 * t**2 has nonzero nodal data only at (1,1). The local offsets
    # there are -f_s/3, -f_t/3 and f_st/9.
    actual = table[:, :, 2] @ jnp.array([1, -1, -2 / 3, 2 / 3])
    expected = jnp.stack(
        [s**3 * t**2, 3 * s**2 * t**2, 2 * s**3 * t, 6 * s**2 * t, 6 * s * t**2, 2 * s**3],
        axis=1,
    )
    np.testing.assert_allclose(actual, expected, rtol=8 * EPS, atol=8 * EPS)
    constant = table[:, :, :, 0].sum(axis=2)
    np.testing.assert_allclose(constant, np.tile([1, 0, 0, 0, 0, 0], (16, 1)), atol=8 * EPS, rtol=0)


def test_axisymmetric_fourier_table():
    np.testing.assert_array_equal(fourier_basis(0.7, 1), [[1], [0], [0]])


@pytest.mark.parametrize("coordinates", [False, True])
def test_fourier_modes_and_derivatives(coordinates):
    # At phi=pi/8, period 2 gives phases pi/4 and pi/2.
    table = jax.jit(fourier_basis, static_argnames="n_tor")(
        np.pi / 8, 5, n_period=2, coordinates=coordinates
    )
    assert table.shape == (3, 5)
    assert table.dtype == jnp.float64
    a = np.sqrt(0.5)
    expected = np.array([[1, a, a, 0, 1], [0, -2 * a, 2 * a, -4, 0], [0, -4 * a, -4 * a, 0, -16]])
    if coordinates:
        expected[:, 2::2] *= -1
    np.testing.assert_allclose(table, expected, rtol=8 * EPS, atol=8 * EPS)


@pytest.mark.parametrize("n_tor", [-1, 0, 2])
def test_fourier_rejects_invalid_mode_count(n_tor):
    with pytest.raises(ValueError, match="positive odd"):
        fourier_basis(0.0, n_tor)


def test_rejects_implicit_batching():
    # A two-entry angle vector could silently broadcast against two frequencies.
    points = jnp.array([0.0, 0.5])
    with pytest.raises(ValueError, match="vmap"):
        fourier_basis(points, 5)
    with pytest.raises(ValueError, match="vmap"):
        cubic_basis(points, 0.5)
