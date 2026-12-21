"""Bounded overlapping Schwarz on the global graph and inside mode families."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import bsr_matrix

from jorex.solvers.linear import SolverSession, _operator, solve_linear_device_with_info
from jorex.solvers.radial import ModeFamilies, _build_families, apply, partition

DATA = Path(__file__).parent / "data"


def _system():
    rng = np.random.default_rng(49)
    n = 17
    i, j = np.indices((n, n))
    # Two components, directed entries, a high-valence row and shuffled numbering.
    links = ((i == j) | (i == j + 1) | (j == i + 2) | (i == 0)) & ((i < 12) == (j < 12))
    order = rng.permutation(n)
    mask = np.kron(links[order][:, order], np.ones((18, 18)))
    a = mask * rng.normal(size=mask.shape) + 75 * np.eye(18 * n)
    return bsr_matrix(a, blocksize=(18, 18)), rng.normal(size=18 * n)


@pytest.mark.parametrize("overlap", [0, 2, None])
def test_restricted_local_solves_and_transposed_operator(overlap):
    matrix, b = _system()
    groups = ModeFamilies(((0, 1), (0, 2)), (0.7, 0.9)).with_subdomains(5, overlap)
    rings, pad, plan = partition(matrix, mode_families=groups)
    nodes, owner = plan.restriction
    assert nodes.shape[0] == 4
    assert nodes.shape[1] <= 5 + groups.subdomain_overlap
    assert plan.factor_blocks == 4 * 5 * nodes.shape[1]
    np.testing.assert_array_equal(nodes[:, :5].ravel()[owner], np.arange(len(owner)))

    @jax.jit
    def apply_to_b(data, rhs):
        def precondition(transpose):
            factors = _build_families(
                data,
                plan,
                rings=rings,
                pad=pad,
                ring_blocks=None,
                block_width=18,
                mode_families=groups,
                transpose=transpose,
            )
            return apply(factors, rhs)

        return precondition(False), precondition(True)

    a = matrix.toarray()
    for result, op in zip(apply_to_b(matrix.data, b), (a, a.T), strict=True):
        target = np.zeros_like(b)
        for i, patch in enumerate(nodes):
            local = patch[patch < len(owner)]
            for slots, weight in zip(groups.slots, groups.weights, strict=True):
                ids = np.flatnonzero(np.isin(np.arange(18) % 3, slots))
                idx = (18 * local[:, None] + ids).ravel()
                x = np.linalg.solve(op[np.ix_(idx, idx)], b[idx])
                own = owner[idx // 18] // 5 == i
                target[idx[own]] += weight * x[own]
        np.testing.assert_allclose(result, target, atol=1e-15, rtol=1e-13)


def test_subdomain_reuse_and_implicit_gradients():
    matrix, b = _system()
    groups = ModeFamilies.default(3).with_subdomains(4)
    a = matrix.toarray()
    session = SolverSession(iter_precon=100)
    for scale in (1.0, 1.03):
        result = session.solve(matrix * scale, b, mode_families=groups, rtol=1e-12)
        np.testing.assert_allclose(scale * (a @ result.increment), b, atol=2e-12)
    assert session.factorizations == 1
    data, cols, gather = _operator(matrix)
    rings, pad, plan = partition(matrix, mode_families=groups)

    def loss(rhs):
        x, _, status = solve_linear_device_with_info(
            data,
            cols,
            gather,
            rhs,
            plan,
            rings=rings,
            pad=pad,
            ring_blocks=None,
            block_width=18,
            mode_families=groups,
            rtol=1e-12,
        )
        return 0.5 * jnp.vdot(x, x), status

    (_, status), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(b)
    assert status == 0
    expected = np.linalg.solve(a.T, np.linalg.solve(a, b))
    np.testing.assert_allclose(grad, expected, atol=1e-15)


def test_batched_refresh_keeps_the_previous_local_solve_when_requested():
    matrix, b = _system()
    groups = ModeFamilies.default(3).with_subdomains(4)
    rings, pad, plan = partition(matrix, mode_families=groups)

    def build(data, **kwargs):
        return _build_families(
            data,
            plan,
            rings=rings,
            pad=pad,
            ring_blocks=None,
            block_width=18,
            mode_families=groups,
            **kwargs,
        )

    @jax.jit
    def run(data, rhs):
        previous = build(data)

        def update(scale, refresh):
            factors = build(scale * data, previous=previous, refresh=refresh)
            return apply(factors, rhs)

        fresh, kept = jax.vmap(update)(jnp.array([2.0, 3.0]), jnp.array([True, False]))
        return apply(previous, rhs), fresh, kept

    original, fresh, kept = run(matrix.data, b)
    np.testing.assert_allclose(2.0 * fresh, original, atol=1e-15)
    np.testing.assert_allclose(kept, original, atol=1e-15)


def test_subdomains_configuration():
    families = ModeFamilies.default(3)
    assert families.with_subdomains(4).subdomain_overlap == 4
    for value in (None, 0, -1, True, 2.5):
        with pytest.raises(ValueError, match="size"):
            families.with_subdomains(value)
    for value in (-1, True, 2.5):
        with pytest.raises(ValueError, match="overlap"):
            families.with_subdomains(4, value)
    with pytest.raises(ValueError, match="direct"):
        ModeFamilies.coupled(3).with_subdomains(4)
    with pytest.raises(ValueError, match="dissection"):
        families.with_subdomains(4).with_dissection()
    with pytest.raises(ValueError, match="size"):
        ModeFamilies(((0,),), subdomain_overlap=2)
    matrix, _ = _system()
    rings, pad, slots = partition(matrix, mode_families=families.with_subdomains(4))
    with pytest.raises(ValueError, match="Partition the matrix"):
        _build_families(
            matrix.data,
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=None,
            block_width=18,
            mode_families=families,
        )


def test_merged_axis_cannot_exceed_the_patch_budget():
    from scipy.sparse import eye, kron

    # A star has a separator vertex adjacent to every other row.
    n = 513
    pattern = eye(n, format="lil")
    pattern[0, :] = pattern[:, 0] = 1.0
    matrix = kron(pattern.tocsr(), np.eye(6)).tobsr(blocksize=(6, 6))
    groups = ModeFamilies.default(1).with_subdomains(16, 12)
    count, _, plan = partition(matrix, mode_families=groups)
    assert count == 33
    assert 16 < plan.entries.shape[-1] <= 28
    assert plan.factor_blocks <= count * 16 * 28


def test_cli_selects_patch_sizes(capsys):
    from jorex.cli import _build_parser, _load_initial_state, _resolve_run_options

    parser = _build_parser()

    def options(*args):
        parsed = parser.parse_args([str(DATA / "tear_begin.h5"), *args])
        return _resolve_run_options(parser, parsed, *_load_initial_state(parser, parsed))[1]

    selected = options("--subdomain-size", "16", "--subdomain-overlap", "48")
    assert selected == ModeFamilies.default(3).with_subdomains(16, 48)
    with pytest.raises(SystemExit):
        options("--subdomain-overlap", "1")
    assert "--subdomain-overlap requires --subdomain-size" in capsys.readouterr().err


def test_subdomains_against_gear_restart():
    from jorex import FullMHD, advance, load_restart

    start = load_restart(DATA / "kink_ramp17.h5")
    end, result = advance(
        start,
        physics=FullMHD(theta=1.0, zeta=0.5),
        mode_families=ModeFamilies.default(3).with_subdomains(16, 64),
        restart_history=True,
        gmres_restart=60,
        gmres_rtol=1e-12,
        batch_size=8,
        check_linear_residual=True,
    )
    with np.load(DATA / "variable_steps.npz") as oracle:
        expected = oracle["ramp18"]
    assert 0 < result.iterations < 200
    assert result.linear_residual.relative < 1e-10
    assert np.linalg.norm(end.deltas - expected) < 1e-9 * np.linalg.norm(expected)
    np.testing.assert_allclose(end.deltas, expected, atol=1e-15)


def test_restricted_inverse_guards_tiny_rows():
    from jorex.solvers.schwarz import _restricted_inverse

    matrix = jnp.array([[1.0, 0.0], [0.0, 1e-30]])
    inv = _restricted_inverse(matrix, 2)
    assert np.all(np.isfinite(inv))
    np.testing.assert_allclose(inv @ matrix, np.eye(2), atol=1e-14)
