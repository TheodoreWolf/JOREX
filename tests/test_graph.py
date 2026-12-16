"""Sparse-graph banding and direct solves, independent of radial storage."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import bsr_matrix

from jorex.solvers.linear import (
    SolverSession,
    _operator,
    solve,
    solve_linear_device,
    solve_linear_device_with_info,
)
from jorex.solvers.radial import ModeFamilies, partition


def shuffled_grid():
    """An asymmetric field operator on a rectangular 4 x 3 mesh."""
    rng = np.random.default_rng(724)
    nodes = rng.permutation(12)
    x, y = np.divmod(nodes, 4)
    neighbors = abs(x[:, None] - x) + abs(y[:, None] - y) <= 1
    a = rng.normal(size=(216, 216)) * np.kron(neighbors, np.ones((18, 18)))
    a += 60 * np.eye(len(a))
    return bsr_matrix(a, blocksize=(18, 18)), rng.normal(size=len(a))


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("dissection", [False, True])
def test_shuffled_grid_and_implicit_derivatives(direct, dissection):
    matrix, b = shuffled_grid()
    a = matrix.toarray()
    families = ModeFamilies.coupled(3) if direct else ModeFamilies.default(3)
    if dissection:
        families = families.with_dissection(3)
    rings, pad, slots = partition(matrix, mode_families=families)
    if dissection:
        assert len(slots.levels) >= 2
    else:
        assert rings > 1 and not np.array_equal(slots.order, np.arange(12))
    expected = np.linalg.solve(a, b)
    host = solve(matrix, b, mode_families=families, rtol=1e-11)
    np.testing.assert_allclose(host.increment, expected, atol=2e-13)
    assert (host.iterations == 0) == direct
    data, cols, gather = _operator(matrix)
    options = {
        "rings": rings,
        "pad": pad,
        "ring_blocks": None,
        "block_width": 18,
        "mode_families": families,
        "rtol": 1e-11,
    }

    def loss(rhs):
        x = solve_linear_device(data, cols, gather, rhs, slots, **options)
        return 0.5 * jnp.vdot(x, x)

    g = jax.jit(jax.grad(loss))(b)
    np.testing.assert_allclose(g, np.linalg.solve(a.T, expected), rtol=1e-9, atol=2e-14)

    def with_info(rhs):
        return solve_linear_device_with_info(data, cols, gather, rhs, slots, **options)

    def sum_with_info(rhs):
        x, iters, status = with_info(rhs)
        return jnp.sum(x), (x, iters, status)

    (_, (x, iters, status)), grad = jax.jit(jax.value_and_grad(sum_with_info, has_aux=True))(b)
    assert status == 0 and (iters == 0) == direct
    np.testing.assert_allclose(x, expected, atol=2e-13)
    np.testing.assert_allclose(grad, np.linalg.solve(a.T, np.ones(len(b))), atol=2e-13)


def test_direct_solve_always_refreshes():
    a, b = shuffled_grid()
    session = SolverSession(iter_precon=100)
    for scale in (1.0, 1.5):
        result = session.solve(a * scale, b, mode_families=ModeFamilies.coupled(3))
        np.testing.assert_allclose(a @ result.increment * scale, b, rtol=1e-12, atol=1e-14)
    assert session.factorizations == 2
    with pytest.raises(ValueError, match="unit-weight family"):
        ModeFamilies(((0,), (1, 2)), direct=True)


def test_multifrontal_asymmetric_disconnected_graph():
    from jorex.solvers import dissection

    rng = np.random.default_rng(13)
    n = 39
    # Two disconnected components with one-way second-neighbour blocks
    # and a much denser final node. Neither dimension is a power of two.
    i, j = np.indices((n, n))
    links = ((j <= i + 1) & (i <= j + 2)) | (i == n - 1)
    links[(i < 14) != (j < 14)] = False
    order = rng.permutation(n)
    a = np.kron(links[order, :][:, order], np.ones((6, 6))) * rng.normal(size=(6 * n, 6 * n))
    a += 40 * np.eye(n * 6)
    a *= np.geomspace(1.0e-5, 1.0e5, len(a))[:, None]
    matrix = bsr_matrix(a, blocksize=(6, 6))
    plan = dissection.dissect(matrix, 4)
    indices = np.concatenate([l.entries.ravel() for l in plan.levels])
    pivots = np.concatenate([l.pivots.ravel() for l in plan.levels])
    np.testing.assert_array_equal(np.sort(pivots[pivots < n]), np.arange(n))
    nnz = len(matrix.indices)
    np.testing.assert_array_equal(np.sort(indices[indices < nnz]), np.arange(nnz))
    assert len(plan.levels) >= 3
    assert plan.factor_blocks < 3 * n * n
    for graph, blocks, op in [
        (plan, matrix.data, a),
        (dissection.transpose(plan), matrix.data.swapaxes(-1, -2), a.T),
    ]:
        x = rng.normal(size=n * 6)
        rhs = op @ x
        factors = jax.jit(dissection.factor)(graph, blocks)
        y = jax.jit(dissection.apply)(graph, blocks, factors, rhs)
        assert np.linalg.norm(rhs - op @ y) < 1.0e-13 * np.linalg.norm(rhs)
        assert np.linalg.norm(y - x) < 1.0e-5 * np.linalg.norm(x)
    for bad in (-2, True, 2.5, 0):
        with pytest.raises(ValueError, match="leaf size"):
            ModeFamilies.default(3).with_dissection(bad)


def test_nested_weighted_overlap_and_session_reuse():
    from jorex.solvers.radial import apply, build_preconditioner

    matrix, b = shuffled_grid()
    groups = ModeFamilies(((0, 1), (0, 2)), (0.8, 0.6)).with_dissection(4)
    factors = build_preconditioner(matrix, None, _operator(matrix)[0], mode_families=groups)
    target = np.zeros_like(b)
    for slots, weight in zip(groups.slots, groups.weights, strict=True):
        idx = np.isin(np.arange(len(b)) % 3, slots)
        target[idx] += weight * np.linalg.solve(matrix.toarray()[idx][:, idx], b[idx])
    np.testing.assert_allclose(apply(factors, b), target, atol=2.0e-14)
    session = SolverSession(iter_precon=100)
    for scale in (1.0, 1.05):
        r = session.solve(matrix * scale, b, mode_families=groups, rtol=1.0e-10)
        np.testing.assert_allclose(scale * (matrix @ r.increment), b, rtol=1.0e-9, atol=1.0e-10)
    assert session.factorizations == 1


@pytest.mark.parametrize("n_tor", [7, 9])
def test_ambiguous_field_width_requires_fourier_layout(n_tor):
    # Both two-temperature models yield 63 x 63 blocks at these resolutions.
    from jorex.solvers.radial import apply, build_preconditioner

    matrix = bsr_matrix(np.diag(np.arange(1.0, 64.0)), blocksize=(63, 63))
    data = _operator(matrix)[0]
    with pytest.raises(ValueError, match="Ambiguous"):
        build_preconditioner(matrix, 1, data)
    with pytest.raises(ValueError, match="field block width"):
        build_preconditioner(matrix, 1, data, mode_families=ModeFamilies.default(3))
    groups = ModeFamilies.default(n_tor)
    factors = build_preconditioner(matrix, 1, data, mode_families=groups)
    assert factors.groups == groups
    np.testing.assert_allclose(apply(factors, jnp.ones(63)), 1.0 / matrix.diagonal())
