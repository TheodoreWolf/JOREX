"""Subdivision, conformity and Galerkin solves on curved quadrilaterals."""

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from jorex.core.elements import cubic_basis, quintic_basis
from jorex.core.mesh import GridSpacing, polar_mesh, rectangular_mesh
from jorex.core.refinement import bezier_space
from jorex.core.restart import Restart, load_restart
from jorex.models.reference.planes import ordered_batches
from jorex.solvers.assembly import assemble
from jorex.solvers.galerkin import assemble_scalar, solve_increment, solve_scalar


def _curved():
    spacing = GridSpacing((0.3, 0.7), (0.15, 0.2), 0.2)
    mesh = rectangular_mesh(4, 3, 1, 2, 0, 1, radial_spacing=spacing)
    # A curved tensor-product grid with unequal normal widths at a shared edge.
    r, z = mesh.x[:, 0].T.copy()
    mesh.x[:, 0, 0] += 0.06 * r * z
    mesh.x[:, 0, 1] += 0.05 * r**2
    mesh.x[:, 1, 0] += 0.06 * z
    mesh.x[:, 1, 1] = 0.1 * r
    mesh.x[:, 2, 0] = 0.06 * r
    mesh.x[:, 3, 0] = 0.06
    return mesh


def _evaluate(mesh, size, coeff, cells, points):
    basis = cubic_basis if size.shape[-1] == 4 else quintic_basis
    h = np.asarray(jax.vmap(basis)(*points.T))
    return np.einsum("eqvd,evd,evd...->eq...", h, size[cells], coeff[mesh.vertex[cells]])


@pytest.mark.parametrize("order", [3, 5])
def test_restriction_of_geometry_and_general_fields(order):
    coarse = bezier_space(_curved(), order=order)
    # Split neighboring cells together. Split a fine cell next to a coarse
    # neighbor in the second round to exercise automatic balance and reuse.
    rng = np.random.default_rng(74)
    for marked in ([1, 0], [2]):
        fine = coarse.refine(marked)
        fields = coarse.expand(rng.normal(size=(coarse.constraint.shape[1], 3)))
        uv = rng.uniform(size=(len(fine.parent), 2))
        parent_uv = fine.origin + fine.scale[:, None] * uv
        scales = fine.scale[:, None, None] ** np.array([0, 1, 1, 2, 2, 2])[None, :, None]
        for old, new, size, new_size in (
            (coarse.mesh.x, fine.mesh.x, coarse.mesh.size, fine.mesh.size),
            (fields, fine.prolong(fields), coarse.size, fine.size),
        ):
            expected = _evaluate(coarse.mesh, size, old, fine.parent, parent_uv)
            actual = _evaluate(fine.mesh, new_size, new, np.arange(len(uv)), uv)
            np.testing.assert_allclose(actual, scales * expected, rtol=2e-13, atol=3e-14)
        coarse = fine


@pytest.mark.parametrize("order", [3, 5])
def test_hanging_edge_traces_for_independent_fine_solution(order):
    mesh = _curved()
    fine = bezier_space(mesh, order=order).refine([0])
    assert len(fine.hanging) == 2
    assert fine.constraint.shape[1] == (len(mesh.x) + 3) * fine.index.shape[1]
    rng = np.random.default_rng(99)
    coeff = fine.expand(rng.normal(size=fine.constraint.shape[1]))
    # Compare both child edges with their unsplit neighbor (leaf 4).
    t = np.linspace(0, 1, 9)
    t2 = np.tile(t, 2)
    cells = np.repeat([1, 2], len(t))
    child = np.column_stack((np.ones_like(t2), t2))
    parent = np.column_stack((np.zeros_like(t2), (t2 + cells - 1) / 2))
    left = _evaluate(fine.mesh, fine.size, coeff, cells, child)
    right = _evaluate(fine.mesh, fine.size, coeff, cells * 0 + 4, parent)
    ratio = 0.5 * mesh.size[0, 0, 1] / mesh.size[1, 0, 1]
    factors = [1, ratio, 0.5, ratio / 2, ratio**2, 0.25]
    rows = [0, 1, 2, 3, 5] if order == 3 else range(6)
    np.testing.assert_allclose(left[:, rows], (right * factors)[:, rows], atol=1e-13)


def test_balance_releases_midpoint_and_preserves_regions():
    mesh = rectangular_mesh(3, 3, 1, 2, 0, 1)
    tags = np.zeros((4, 4), dtype=np.int32)
    tags[0] = [3, 0, 0, 1]
    mesh = replace(mesh, regions=np.arange(1, 5), boundary_regions=tags)
    first = bezier_space(mesh).refine([0])
    np.testing.assert_array_equal(first.mesh.regions, [1, 1, 1, 1, 2, 3, 4])
    np.testing.assert_array_equal(
        first.mesh.boundary_regions[:4],
        [
            [3, 0, 0, 1],
            [3, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 1],
        ],
    )
    np.testing.assert_array_equal(first.mesh.boundary[9:], [1, 0, 0, 2, 0])
    midpoint = first.hanging[1, 4]
    second = first.refine([1])
    # The right neighbor also splits and reuses the old hanging node.
    np.testing.assert_array_equal(np.bincount(second.parent), [1, 4, 1, 1, 4, 1, 1])
    assert midpoint not in second.hanging.values()
    assert (1, midpoint) in second.hanging
    assert np.count_nonzero(second.mesh.vertex == midpoint) == 4
    np.testing.assert_array_equal(second.constraint[second.index[midpoint]].getnnz(axis=1), 1)
    uniform = first.refine([4, 5, 6])
    assert not uniform.hanging and len(uniform.mesh.x) == 25
    assert uniform.constraint.shape == (100, 100)


def test_curved_polar_axis_transform_and_projection():
    mesh = polar_mesh(4, 8, 3, 0.2, 1, ellip=1.2, tria_u=0.17, tria_l=0.1)
    space = bezier_space(mesh, polar_axis=True).refine([0, 7])
    axis = np.flatnonzero(space.index[:, 0] == space.index[0, 0])
    assert len(axis) == 10
    # One shared value and two physical gradient components on the axis.
    assert space.constraint.shape[1] == 3 + 4 * (len(space.mesh.x) - len(axis) - len(space.hanging))
    free = np.zeros(space.constraint.shape[1])
    free[-2:] = [2, -1]
    expected = 2 * space.mesh.x[..., 0] - space.mesh.x[..., 1]
    np.testing.assert_allclose(space.expand(free)[axis, 1:], expected[axis, 1:])
    projected = solve_scalar(
        space, lambda r, z: 2 * r - z, diffusion=0, reaction=1, dirichlet=False
    )
    np.testing.assert_allclose(projected, expected, atol=2e-12, rtol=1e-12)


@pytest.mark.parametrize("order", [3, 5])
def test_poisson_polynomial_and_convergence(order):
    coarse = bezier_space(rectangular_mesh(4, 4, 1, 2, 0, 1), order=order)
    local = coarse.refine([4])
    r, z = local.mesh.x[:, 0].T
    exact = (r - 1) * (2 - r) * z * (1 - z)
    result = solve_scalar(local, lambda r, z: 2 * ((r - 1) * (2 - r) + z * (1 - z)))
    np.testing.assert_allclose(result[:, 0], exact, atol=1e-14, rtol=1e-13)
    assert np.all(result[local.mesh.boundary != 0, 0] == 0)

    def sine(r, z):
        return np.sin(np.pi * (r - 1)) * np.sin(np.pi * z)

    def error(space):
        solution = solve_scalar(space, lambda r, z: 2 * np.pi**2 * sine(r, z))
        return np.max(abs(solution[:, 0] - sine(*space.mesh.x[:, 0].T)))

    assert error(coarse.refine(range(9))) < error(coarse) / (8 if order == 3 else 32)


def test_variable_diffusion_on_warped_cells():
    # The physical domain remains a rectangle. After this change of
    # coordinates the pullback of the solution is biquartic.
    mesh = rectangular_mesh(4, 4, 1, 2, 0, 1)
    r, z = mesh.x[:, 0].T.copy()
    mesh.x[:, 0, 0] += 0.4 * (r - 1) * (2 - r) * z
    mesh.x[:, 1, 0] += 0.4 * (3 - 2 * r) * z
    mesh.x[:, 2, 0] = 0.4 * (r - 1) * (2 - r)
    mesh.x[:, 3, 0] = 0.4 * (3 - 2 * r)
    space = bezier_space(mesh, order=5).refine([4, 5])

    def source(r, z):
        a, b = (r - 1) * (2 - r), z * (1 - z)
        return 2 * r * (a + b) - (3 - 2 * r) * b + z * a * b

    result = solve_scalar(space, source, diffusion=lambda r, z: r, reaction=lambda r, z: z)
    r, z = space.mesh.x[:, 0].T
    np.testing.assert_allclose(result[:, 0], (r - 1) * (2 - r) * z * (1 - z), atol=1e-14, rtol=0)


def test_restart_transfer_all_harmonics_and_history():
    state = load_restart(Path(__file__).parent / "data/kink_step23.h5")
    original = bezier_space(state, polar_axis=True)
    # The original angular offsets are nonzero along the collapsed edge.
    with pytest.raises(ValueError, match="inconsistent values on the polar axis"):
        original.refine([0]).prolong_restart(state)
    space = original.refine([8, 9])
    child = space.prolong_restart(state)
    assert child.index_now == state.index_now and child.tstep == state.tstep
    assert child.fprof_eq is not None and np.any(state.deltas)
    uv = np.tile([0.32, 0.74], (len(space.parent), 1))
    parent_uv = space.origin + space.scale[:, None] * uv
    for field in ("values", "deltas", "fprof_eq"):
        old, new = getattr(state, field), getattr(child, field)
        if old.ndim == 4:
            old, new = old.swapaxes(1, 2), new.swapaxes(1, 2)
        expected = _evaluate(state, state.size, old, space.parent, parent_uv)
        actual = _evaluate(child, child.size, new, np.arange(len(uv)), uv)
        np.testing.assert_allclose(actual[:, 0], expected[:, 0], atol=1e-13, rtol=1e-13)
    with pytest.raises(ValueError, match="parent mesh"):
        space.prolong_restart(child)


def test_block_galerkin_increment():
    mesh = rectangular_mesh(3, 3, 1, 2, 0, 1)
    values = np.zeros((len(mesh.x), 3, 4, 6))
    state = Restart(
        **vars(mesh),
        values=values,
        deltas=values,
        index_now=0,
        n_tor=3,
        n_period=1,
        n_plane=4,
        t_now=0,
        tstep=1,
    )
    space = bezier_space(state).refine([0])
    child = space.prolong_restart(state)
    n = len(child.vertex)
    rng = np.random.default_rng(421)
    local = rng.normal(scale=0.01, size=(n, 288, 288)) + np.eye(288)
    loads = rng.normal(size=(n, 288))
    batches = [(0, local[:4], loads[:4]), (4, local[4:], loads[4:])]
    increment = solve_increment(space, child, batches)
    assert increment.shape == child.values.shape
    native = increment.transpose(0, 2, 3, 1).reshape(-1, 18)
    matrix, rhs = assemble(child, batches)
    residual = (matrix @ native.ravel() - rhs).reshape(-1, 18)
    assert np.linalg.norm(residual) > 1
    np.testing.assert_allclose(space.constraint.T @ residual, 0, atol=3e-14)
    with pytest.raises(ValueError, match="matching"):
        solve_increment(space, state, batches)


def test_constrained_model199_increment():
    path = Path(__file__).parent / "data/trajectories/axisymmetric_199/initial.h5"
    state = load_restart(path)
    space = bezier_space(state, polar_axis=True).refine([12, 13])
    child = space.prolong_restart(state)
    batches = list(ordered_batches(child, batch_size=8))
    delta = solve_increment(space, child, batches)
    assert np.linalg.norm(delta) > 0
    native = np.empty((space.constraint.shape[0], 6))
    native[space.index] = delta[:, 0]
    matrix, rhs = assemble(child, batches)
    residual = (matrix @ native.ravel() - rhs).reshape(-1, 6)
    projected = space.constraint.T @ residual
    assert np.linalg.norm(projected) < 1e-12 * np.linalg.norm(
        space.constraint.T @ rhs.reshape(-1, 6)
    )


def test_invalid_inputs():
    mesh = polar_mesh(3, 6, 3, 0, 1)
    with pytest.raises(ValueError, match="polar_axis"):
        bezier_space(mesh)
    with pytest.raises(ValueError, match="cubic fields"):
        bezier_space(mesh, polar_axis=True, order=5)
    with pytest.raises(ValueError, match="nonzero"):
        bezier_space(polar_mesh(3, 6, 3, 0, 1, fix_axis_nodes=True), polar_axis=True)
    grid = _curved()
    space = bezier_space(grid)
    for ids in ([], [True], [-1], [len(grid.vertex)], [0.5]):
        with pytest.raises(ValueError, match="leaf"):
            space.refine(ids)
    with pytest.raises(ValueError, match="conforming"):
        bezier_space(space.refine([0]).mesh)
    with pytest.raises(ValueError, match="Jacobian"):
        assemble_scalar(bezier_space(replace(grid, x=grid.x * [1, -1])), 1.0)
    with pytest.raises(ValueError, match="Neumann"):
        solve_scalar(space, 1.0, dirichlet=False, reaction=lambda r, z: r * 0)
    bad = grid.size.copy()
    bad[0, 1, [1, 3]] *= 2
    with pytest.raises(ValueError, match="normal scales"):
        bezier_space(replace(grid, size=bad))
