"""Fourier quadrature, arbitrary mode families and continuous positivity."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import bsr_matrix

from jorex import ModeFamilies, PositivityError, load_restart, positive_bounds
from jorex.core.elements import fourier_basis
from jorex.core.fourier import combine, differentiate, synthesize, validate_spectrum
from jorex.solvers import radial


@pytest.mark.parametrize("slots, planes, periods", [(1, 1, 1), (3, 5, 1), (5, 8, 2), (7, 14, 3)])
def test_general_projection_and_synthesis(slots, planes, periods):
    rng = np.random.default_rng(278)
    p, n, k, kn, nn = rng.normal(size=(5, 2, planes, 3, 3))
    r, t = rng.normal(size=(2, 2, planes, 3))
    angles = np.arange(planes) * 2 * np.pi / planes / periods
    h, g, m = np.swapaxes(jax.vmap(lambda x: fourier_basis(x, slots, periods))(angles), 0, 1)
    expected = sum(
        np.einsum("bpij,pk,pl->bikjl", v, i, j)
        for v, i, j in ((p, h, h), (n, h, g), (k, g, h), (kn, g, g), (nn, h, m))
    )
    rhs = np.einsum("bpi,pk->bik", r, h) + np.einsum("bpi,pk->bik", t, g)
    transform = partial(combine, n_tor=slots, n_period=periods)
    inputs = p, n, k, kn, r, t, nn
    for a, b in (transform(*inputs, xp=np), jax.jit(transform)(*inputs)):
        np.testing.assert_allclose(a, expected.reshape(a.shape), atol=3e-12, rtol=2e-13)
        np.testing.assert_allclose(b, rhs.reshape(b.shape), atol=2e-13, rtol=2e-13)
    z = rng.normal(size=(2, 4, slots))
    dz = z
    for i, basis in enumerate((h, g, m)):
        data = synthesize(z, planes, periods, derivative=i)
        np.testing.assert_allclose(data, z @ basis.T, atol=2e-12, rtol=2e-13)
        np.testing.assert_allclose(data, synthesize(dz, planes, periods), atol=1e-12)
        dz = differentiate(dz, periods)
    # Pullback of evaluation at each plane is projection onto the real basis.
    f = lambda a: synthesize(a, planes, periods)
    np.testing.assert_allclose(jax.jacrev(f)(z[0, 0]), h, atol=5e-15)


@pytest.mark.parametrize("slots, planes, periods", [(3, 5, 1), (5, 8, 2), (7, 14, 3), (9, 18, 2)])
def test_packed_mode_pairs_match_sparse_projection(slots, planes, periods):
    rng = np.random.default_rng(750)
    terms = rng.normal(size=(4, 2, planes, 3, 3))
    loads = rng.normal(size=(2, 2, planes, 3))
    project = partial(combine, n_tor=slots, n_period=periods)
    matrix, rhs = project(*terms, *loads, xp=np)
    packed = jax.jit(jax.vmap(partial(project, packed=True)))
    actual, load = packed(*terms, *loads)
    np.testing.assert_allclose(actual, matrix, rtol=2e-13, atol=3e-12)
    np.testing.assert_allclose(load, rhs, rtol=2e-13, atol=2e-13)


def test_unresolved_sum_frequency_is_dropped():
    # cos(2 phi)^2 has a constant and a cos(4 phi) term. The latter would
    # alias to cos(phi) on five planes in a collocation product.
    p = np.cos(2 * np.pi * np.arange(5) / 5)[:, None, None]
    zero = np.zeros_like(p)
    a, _ = combine(p, zero, zero, zero, zero[:, 0], zero[:, 0], n_tor=5)
    assert abs(a[3, 3]) < 1e-14
    assert a[1, 3] == pytest.approx(1.25)


@pytest.mark.parametrize("shape", [(0, 1, 1), (2, 4, 1), (5, 4, 1), (3, 4, 0), (3, 4.1, 1)])
def test_invalid_spectrum(shape):
    with pytest.raises(ValueError):
        validate_spectrum(*shape)


@pytest.mark.parametrize(
    "fields, family",
    [
        (6, ModeFamilies.default(1)),
        (8, ModeFamilies.default(5)),
        (6, ModeFamilies(((0, 1, 2), (3, 4, 0)), (0.4, 0.6))),
        (8, ModeFamilies(((4, 3, 1, 2, 0),))),
    ],
)
def test_weighted_mode_subsolves_and_transposes(fields, family):
    rng = np.random.default_rng(200)
    n = max(max(g) for g in family.slots) + 1
    width = fields * n
    a = rng.normal(size=(3 * width, 3 * width))
    a += len(a) * np.eye(len(a))
    b = rng.normal(size=len(a))
    mat = bsr_matrix(a, blocksize=(width, width))
    rings, pad, slots = radial.partition(mat, 2)
    for transpose in (False, True):
        factors = radial._build_families(
            jnp.asarray(mat.data),
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=2,
            block_width=width,
            mode_families=family,
            transpose=transpose,
        )
        expected = np.zeros_like(b)
        for group, w in zip(family.slots, family.weights, strict=True):
            rows = np.arange(len(a)).reshape(-1, n)[:, group].ravel()
            matrix = (a.T if transpose else a)[np.ix_(rows, rows)]
            expected[rows] += w * np.linalg.solve(matrix, b[rows])
        result = jax.jit(radial.apply)(factors, jnp.asarray(b))
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_family_validation():
    with pytest.raises(ValueError, match="cover"):
        ModeFamilies(((0, 1),)).validate(3)
    with pytest.raises(ValueError, match="distinct"):
        ModeFamilies(((0, 1, 1),))
    with pytest.raises(ValueError, match="weight"):
        ModeFamilies(((0,), (1, 2)), (1.0, np.nan))


def test_positive_bounds_multiple_harmonics():
    base = load_restart(Path(__file__).parent / "data/tear_begin.h5")
    values = np.zeros((4, 5, 4, 6))
    values[:, 0, 0, -2:] = 1.0
    x = replace(
        base,
        n_tor=5,
        n_period=2,
        n_plane=8,
        values=values,
        vertex=np.arange(4)[None],
        size=np.ones((1, 4, 4)),
    )
    # The minimizers of the two cosines differ. Their amplitude sum is 1.6,
    # but 1 + .8 (cos(x) + cos(2x)) >= 0.1.
    x.values[:, [1, 3], 0, -2] = 0.8
    assert 0 < positive_bounds(x).density <= 0.1
    # 1 + .8 (cos(2x) + sin(2x)) is positive at all eight planes.
    x.values[:, 3:, 0, -1] = 0.8
    with pytest.raises(PositivityError, match="Negative temperature"):
        positive_bounds(x)
    axisymmetric = replace(x, values=values[:, :1], n_tor=1, n_plane=1)
    assert 0.99999999999 < positive_bounds(axisymmetric).density <= 1.0
