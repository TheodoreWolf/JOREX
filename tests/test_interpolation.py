import jax
import numpy as np
import pytest

from jorex.core.elements import cubic_basis
from jorex.core.interpolation import interpolate


def test_affine_geometry():
    # R=2+3s, Z=-1+6t. Each endpoint's offset points into the element.
    x = np.zeros((4, 1, 4, 2))
    x[:, 0, 0] = [[2, -1], [5, -1], [5, 5], [2, 5]]
    x[:, 0, 1, 0] = [1, -1, -1, 1]
    x[:, 0, 2, 1] = [2, 2, -2, -2]
    got = interpolate(x, np.ones((4, 4)), cubic_basis(0.25, 0.75))
    assert got.shape == (6, 1, 2)
    np.testing.assert_array_equal(got[:, 0], [[2.75, 3.5], [3, 0], [0, 6], [0, 0], [0, 0], [0, 0]])


def test_batched_fields_and_derivatives():
    rng = np.random.default_rng(199)
    coeff = rng.normal(size=(2, 4, 3, 4, 6))
    size = rng.normal(size=(2, 4, 4))
    basis = cubic_basis(0.125, 0.375)
    got = jax.jit(jax.vmap(interpolate, in_axes=(0, 0, None)))(coeff, size, basis)
    expected = np.zeros((2, 6, 3, 6))
    for i in range(4):
        for j in range(4):
            scaled = coeff[:, i, :, j, :] * size[:, i, j, None, None]
            expected += scaled[:, None] * np.asarray(basis)[:, i, j, None, None]
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)


def test_rejects_wrong_precision_or_layout():
    size, basis = np.ones((4, 4)), cubic_basis(0.25, 0.25)
    with pytest.raises(TypeError, match="float64"):
        interpolate(np.ones((4, 3, 4, 6), dtype=np.float32), size, basis)
    with pytest.raises(ValueError, match="coefficients"):
        interpolate(np.ones((4, 4, 3, 6)), size, basis)
