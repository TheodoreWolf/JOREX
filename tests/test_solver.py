"""Check the radial factorization, solver stopping rule and failure paths."""

from fractions import Fraction

import jax
import numpy as np
import pytest
from scipy.sparse import bsr_matrix

from jorex.solvers.linear import (
    LinearSolveError,
    Solve,
    SolverSession,
    _matvec,
    _operator,
    _row_sizes,
    measure_linear_residual,
    solve,
)
from jorex.solvers.radial import apply, build_preconditioner


@pytest.fixture(scope="module")
def system():
    # Five blocks in three rings, with one axis block shared. Use asymmetric
    # off-diagonals and cross-mode couplings so GMRES has to iterate.
    rng = np.random.default_rng(199)
    a = rng.normal(size=(90, 90))
    ring = (np.arange(90) // 18 + 1) // 2
    a[np.abs(ring[:, None] - ring[None, :]) > 1] = 0
    a += 40 * np.eye(90)
    return bsr_matrix(a, blocksize=(18, 18)), rng.normal(size=90)


def test_bands_and_product(system):
    matrix, b = system
    dense = matrix.toarray()
    op = _operator(matrix)
    np.testing.assert_allclose(_matvec(op, b), dense @ b, atol=1e-13, rtol=1e-13)
    for a, transpose in ((dense, False), (dense.T, True)):
        largest, terms = _row_sizes(op, b, transpose=transpose)
        np.testing.assert_array_equal(largest, abs(a).max(axis=1))
        np.testing.assert_allclose(terms, abs(a) @ abs(b), rtol=1e-13)
    factors = build_preconditioner(matrix, 2, op[0])
    projected = dense.copy()
    harmonic = np.arange(90) % 3 == 0
    projected[harmonic[:, None] != harmonic[None, :]] = 0
    np.testing.assert_allclose(
        apply(factors, jax.device_put(b)), np.linalg.solve(projected, b), rtol=1e-13, atol=1e-15
    )


def test_ring_cache_selection(system):
    from jorex.solvers.radial import ModeFamilies, partition

    matrix, b = system
    data = jax.device_put(matrix.data)
    cached = ModeFamilies.default(3, cache_inverse=True)
    ordinary = ModeFamilies.default(3, cache_inverse=False)
    with pytest.raises(TypeError, match="cache_inverse"):
        ModeFamilies.default(3, cache_inverse=1)

    plan = partition(matrix, 2)

    def build(groups):
        return build_preconditioner(matrix, 2, data, partitioned=plan, mode_families=groups)

    # A cache replaces each per-ring LU pair, without retaining an extra
    # matrix. Coupled direct solves must always keep the pivoted LU pair.
    # Only the diagonal factors are dense. The family blocks stay sparse.
    accelerated, baseline = build(cached), build(ordinary)
    rings = plan[2]
    for factors in accelerated.batches:
        count, m = factors.blocks.shape[0], factors.blocks.shape[-1]
        n = rings.width * m
        assert factors.schur.shape == (rings.rings, count * n * n)
        assert factors.blocks.shape == (count, rings.zero + 1, m, m)
    for lu in (baseline, build(ModeFamilies.coupled(3))):
        assert all(isinstance(factors.schur, tuple) for factors in lu.batches)
    selected = build(ModeFamilies.default(3))
    expected = accelerated if data.device.platform == "gpu" else baseline
    assert jax.tree.structure(selected.batches) == jax.tree.structure(expected.batches)
    rhs = jax.device_put(np.stack((b, b[::-1])))
    run = jax.jit(jax.vmap(apply, in_axes=(None, 0)))
    np.testing.assert_allclose(run(accelerated, rhs), run(baseline, rhs), rtol=1e-13, atol=1e-15)


def test_cached_ring_solve_and_adjoint_under_vmap(system):
    import jax.numpy as jnp

    from jorex.solvers.linear import solve_linear_device
    from jorex.solvers.radial import ModeFamilies, partition

    matrix, b = system
    data, cols, gather = _operator(matrix)
    groups = ModeFamilies.default(3, cache_inverse=True)
    rings, pad, slots = partition(matrix, 2, mode_families=groups)

    def loss(a, rhs):
        x = solve_linear_device(
            a,
            cols,
            gather,
            rhs,
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=2,
            block_width=18,
            mode_families=groups,
            rtol=1e-12,
        )
        return 0.5 * jnp.vdot(x, x)

    inputs = jnp.stack((data, 1.25 * data))
    rhs = jnp.asarray(np.stack((b, b[::-1])))
    values, grads = jax.jit(jax.vmap(jax.value_and_grad(loss, argnums=1)))(inputs, rhs)
    for i, scale in enumerate((1, 1.25)):
        a = scale * matrix.toarray()
        x = np.linalg.solve(a, rhs[i])
        np.testing.assert_allclose(values[i], 0.5 * x @ x, rtol=1e-11)
        np.testing.assert_allclose(grads[i], np.linalg.solve(a.T, x), rtol=1e-10, atol=1e-14)


def test_restarted_solve(system):
    matrix, b = system
    result = solve(matrix, b, 2, restart=4, max_iter=32, rtol=1e-11)
    assert 4 < result.iterations < 32
    assert result.residual < 1e-11 * result.initial_residual
    np.testing.assert_allclose(
        result.increment, np.linalg.solve(matrix.toarray(), b), atol=1e-12, rtol=0
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        solve(matrix, b, 2, restart=4, max_iter=4, rtol=1e-13)
    zero = solve(matrix, np.zeros_like(b), 2)
    assert zero.iterations == 0
    np.testing.assert_array_equal(zero.increment, np.zeros_like(b))


@pytest.mark.parametrize(
    "args,extra",
    [
        ({"restart": 1, "max_iter": 12}, {"correction_restart": 4}),
        ({"restart": 4, "max_iter": 2}, {"correction_max_iter": 12}),
    ],
)
def test_stronger_corrections_converge_without_changing_primary(args, extra):
    # The large load is along an eigenvector of the first block. Its
    # primary solve terminates in one iteration, leaving a small residual
    # in a nearly skew-symmetric block where GMRES(1) stagnates.
    a = np.eye(18)
    a[0, 1] = a[1, 0] = 0.5
    a[3, 4], a[4, 3] = -16, 16
    matrix = bsr_matrix(a, blocksize=(18, 18))
    b = np.zeros(18)
    b[:2] = 1
    b[3] = 2.0**-44
    expected = np.zeros_like(b)
    expected[:2] = 2 / 3
    expected[3:5] = (b[3] / 257, -16 * b[3] / 257)
    raw = solve(matrix, b, 1, **args)
    assert raw.iterations == 1
    assert not np.array_equal(raw.increment, expected)
    session = SolverSession()
    history = session.reuse_history()
    for run in (solve, session.solve):
        with pytest.raises(RuntimeError, match="correction 1 failed.*iteration limit"):
            run(matrix, b, 1, **args, refinement_steps=6)
        assert session.reuse_history() == history
        corrected = run(matrix, b, 1, **args, refinement_steps=6, **extra)
        assert (corrected.iterations, corrected.initial_residual, corrected.residual) == (
            raw.iterations,
            raw.initial_residual,
            raw.residual,
        )
        assert corrected.refinement.unchanged
        assert all(1 <= k < 12 for k in corrected.refinement.iterations)
        if "correction_max_iter" in extra:
            assert max(corrected.refinement.iterations) >= args["max_iter"]
        np.testing.assert_array_equal(corrected.increment, expected)
    assert session.reuse_history()["last"] == raw.iterations
    assert session.factorizations == 1


@pytest.mark.parametrize("width", [18, 24])
def test_assembled_residual_recovers_small_term(width):
    a = np.eye(width)
    a[0, 1] = 2.0**-54
    matrix = bsr_matrix(a, blocksize=(width, width))
    b = np.ones(width)
    solution = Solve(b, 1, 1.0, 0.0)
    # Ordinary FP64 multiplication rounds away the second term in row 0.
    np.testing.assert_array_equal(matrix @ b, b)
    record = measure_linear_residual(matrix, b, solution)
    assert record.residual_norm == 2.0**-54
    assert record.relative == 2.0**-54 / np.sqrt(width)
    assert record.relative_preconditioned is None
    zero = np.zeros_like(b)
    empty = measure_linear_residual(matrix, zero, Solve(zero, 0, 0.0, 0.0))
    assert empty.relative is empty.relative_preconditioned is None
    assert empty.residual_norm == empty.rhs_norm == 0


def test_assembled_residual_reapplies_factors_after_corrections(system):
    matrix, b = system
    dense = matrix.toarray()
    projected = dense.copy()
    mean = np.arange(len(b)) % 3 == 0
    projected[mean[:, None] != mean[None, :]] = 0
    session = SolverSession(iter_precon=50)
    for rhs in (b, b[::-1].copy()):
        result = session.solve(matrix, rhs, 2, refinement_steps=5)
        before = result.increment.copy()
        check = measure_linear_residual(matrix, rhs, result, session)
        assert check.relative == result.refinement.relative_after
        # Form b-Ax with exact rational arithmetic, then solve the small
        # preconditioner independently of the ring factorization.
        exact = np.array(
            [
                float(
                    Fraction(t)
                    - sum(Fraction(a) * Fraction(x) for a, x in zip(row, before, strict=True))
                )
                for row, t in zip(dense, rhs, strict=True)
            ]
        )
        reference = np.linalg.norm(np.linalg.solve(projected, exact)) / result.initial_residual
        np.testing.assert_allclose(check.relative_preconditioned, reference, atol=0, rtol=1e-13)
        np.testing.assert_array_equal(result.increment.view("u8"), before.view("u8"))
        assert session.factorizations == 1
    assert session.steps_since_update == 1
    zero = np.zeros_like(b)
    check = measure_linear_residual(matrix, zero, session.solve(matrix, zero, 2), session)
    assert check.preconditioned_norm == check.initial_preconditioned_norm == 0
    assert check.relative_preconditioned is check.relative is None


def test_gmres_rejects_first_convergence_at_iteration_limit(system):
    matrix, b = system
    result = solve(matrix, b, 2, restart=4)
    assert result.iterations > 4
    session = SolverSession()
    with pytest.raises(RuntimeError, match="JOREK iteration limit"):
        session.solve(matrix, b, 2, restart=4, max_iter=result.iterations)
    with pytest.raises(RuntimeError, match="^GMRES did not converge"):
        session.solve(
            matrix,
            b,
            2,
            restart=4,
            max_iter=result.iterations,
            refinement_steps=2,
            correction_max_iter=200,
        )
    assert session.factorizations == session.steps_since_update == 0
    accepted = solve(matrix, b, 2, restart=4, max_iter=result.iterations + 1)
    np.testing.assert_array_equal(accepted.increment, result.increment)
    assert accepted.iterations == result.iterations


def test_rejected_timestep_change_restores_old_factors(system):
    a, b = system
    different = a.copy()
    different.data[:, 0] *= 2.0
    fresh = SolverSession(iter_precon=50)
    fresh.solve(a, b, 2)
    expected = fresh.solve(a, 2 * b, 2)

    solver = SolverSession(iter_precon=50)
    solver.solve(a, b, 2)
    original = solver.reuse_history()
    with pytest.raises(ArithmeticError), solver._pending_step(new_block=True):
        solver.solve(different, b, 2)
        assert solver.factorizations == 2
        raise ArithmeticError
    assert solver.reuse_history() == original
    recovered = solver.solve(a, 2 * b, 2)
    assert solver.factorizations == 1
    assert recovered.iterations == expected.iterations
    np.testing.assert_array_equal(recovered.increment, expected.increment)


def test_reuse_keeps_new_operator_and_rhs(system):
    matrix, b = system
    session = SolverSession(iter_precon=50, max_steps_no_update=1)
    first = session.solve(matrix, b, 2)
    np.testing.assert_array_equal(first.increment, solve(matrix, b, 2).increment)
    for k, expected in [(1, 1), (2, 2)]:
        current = matrix.copy()
        current.data *= 1 + k / 100
        load = np.roll(b, k)
        step = session.solve(current, load, 2)
        assert session.factorizations == expected
        np.testing.assert_allclose(current @ step.increment, load, atol=1e-8, rtol=1e-8)
    with pytest.raises(ValueError, match="fixed matrix"):
        session.solve(matrix, b, 3)
    with pytest.raises(ValueError, match="fixed matrix"):
        session.solve(matrix, b, 2, restart=5)
    with pytest.raises(ValueError, match="fixed matrix"):
        session.solve(bsr_matrix(np.eye(90), blocksize=(18, 18)), b, 2)


def test_refresh_depends_on_both_previous_iterations(system, monkeypatch):
    matrix, b = system
    session = SolverSession(iter_precon=10)
    calls = []
    iterations = iter((10, 11, 9, 12))

    def step(matrix, rhs, ring_blocks, restart, max_iter, reuse, refinement_steps):
        assert refinement_steps == 0
        calls.append(reuse)
        return Solve(np.zeros_like(rhs), next(iterations), 1.0, 0.0)

    monkeypatch.setattr(session, "_step", step)
    for _ in range(4):
        session.solve(matrix, b, 2)
    assert calls == [False, True, False, True]


@pytest.mark.parametrize(
    "previous,expected,age",
    [
        (8, [False, True, False, True], 1),  # Age limit alone triggers the refresh.
        (11, [False, False, True, True], 2),  # Iteration limit alone triggers it.
    ],
)
def test_resume_restores_both_counts_and_refresh_age(system, monkeypatch, previous, expected, age):
    matrix, b = system
    session = SolverSession(iter_precon=10, max_steps_no_update=3)
    calls = []
    iterations = iter([3, 10, 9, 5])

    def step(matrix, rhs, ring_blocks, restart, max_iter, reuse, refinement_steps):
        calls.append(reuse)
        return Solve(np.zeros_like(rhs), next(iterations), 1.0, 0.0)

    counters = {"factorizations": 4, "steps_since_update": 2, "previous": previous, "last": 10}
    monkeypatch.setattr(session, "_step", step)
    with pytest.raises(ValueError, match="one replayed"):
        session.restore_reuse_history(**counters)
    session.solve(matrix, b, 2)
    for bad in ({"last": 200}, {"factorizations": 0}, {"steps_since_update": 4}):
        with pytest.raises(ValueError, match="history"):
            session.restore_reuse_history(**(counters | bad))
    session.restore_reuse_history(**counters)
    assert session.reuse_history() == counters
    for _ in range(3):
        session.solve(matrix, b, 2)
    assert calls == expected
    assert session.factorizations == 5
    assert session.steps_since_update == age


def test_refresh_releases_old_factors_before_allocation_and_retry(system, monkeypatch):
    matrix, rhs = system
    session = SolverSession(iter_precon=10, max_steps_no_update=1)
    calls = []

    def step(matrix, rhs, ring_blocks, restart, max_iter, reuse, refinement_steps):
        assert reuse == (session._factors is not None)
        calls.append(reuse)
        if len(calls) == 3:
            raise RuntimeError("Simulated failure while refreshing")
        session._factors = object()
        return Solve(np.zeros_like(rhs), 4, 1.0, 0.0)

    monkeypatch.setattr(session, "_step", step)
    session.solve(matrix, rhs, 2)
    session.solve(matrix, rhs, 2)
    with pytest.raises(RuntimeError, match="while refreshing"):
        session.solve(matrix, rhs, 2)
    assert session.factorizations == session.steps_since_update == 1
    session.solve(matrix, rhs, 2)
    assert calls == [False, True, False, False]
    assert session.factorizations == 2 and session.steps_since_update == 0


@pytest.mark.parametrize("limits", [{"iter_precon": -1}, {"max_steps_no_update": -1}])
def test_invalid_session_limits(limits):
    with pytest.raises(ValueError, match="nonnegative"):
        SolverSession(**limits)


def test_rejected_system(system):
    matrix, b = system
    with pytest.raises(ValueError, match="nonadjacent"):
        solve(matrix, b, 1)
    with pytest.raises(ValueError, match="FP64"):
        solve(matrix, b.astype(np.float32), 2)
    with pytest.raises(ValueError, match="limits"):
        solve(matrix, b, 2, max_iter=0)


@pytest.mark.parametrize("method", ["fgmres", "bicgstab"])
def test_alternative_krylov_solve(system, method):
    matrix, b = system
    session = SolverSession(iter_precon=50)
    for rhs in (b, b[::-1].copy(), 0 * b):
        result = session.solve(matrix, rhs, 2, krylov=method, restart=3, rtol=1.0e-11)
        expected = np.linalg.solve(matrix.toarray(), rhs)
        np.testing.assert_allclose(result.increment, expected, rtol=1.0e-10, atol=2.0e-13)
        if np.any(rhs):
            assert result.iterations > 1
            check = measure_linear_residual(matrix, rhs, result, session)
            assert check.relative_preconditioned < 1.0e-11
            assert check.relative < 1.0e-11
        else:
            assert result.iterations == 0 and result.residual == 0
    assert session.factorizations == 1
    with pytest.raises(ValueError, match="Krylov settings"):
        session.solve(matrix, b, 2, restart=3, krylov="gmres")
    with pytest.raises(RuntimeError, match=f"{method.upper()} did not converge"):
        solve(matrix, b, 2, krylov=method, max_iter=1)
    corrected = solve(matrix, b, 2, krylov=method, rtol=1.0e-5, refinement_steps=3)
    assert corrected.refinement is not None
    assert measure_linear_residual(matrix, b, corrected).relative < 1.0e-14


def test_alternative_selection_and_breakdown(system):
    import jax.numpy as jnp

    from jorex import ModeFamilies
    from jorex.solvers.krylov import bicgstab, gmres

    matrix, b = system
    with pytest.raises(ValueError, match="krylov"):
        solve(matrix, b, 2, krylov="unknown")
    with pytest.raises(ValueError, match="direct"):
        solve(matrix, b, 2, krylov="bicgstab", mode_families=ModeFamilies.coupled(3))
    args = {"max_iter": 8, "rtol": 1.0e-10, "atol": 1.0e-36}
    # Handle s = 0 at the BiCG half step without computing 0/0.
    b = jnp.array([1.0, -1.0])
    x, k, _, error, status = bicgstab(lambda v: 2.0 * v, b, **args)
    np.testing.assert_allclose(x, b / 2, atol=1.0e-15)
    assert k == 1 and status == 0 and error < 1.0e-14
    assert bicgstab(lambda v: 2.0 * v, b, **{**args, "max_iter": 1})[-1] == 3
    for solver, extra in [(bicgstab, {}), (gmres, {"restart": 4, "flexible": True})]:
        assert solver(lambda v: 0.0 * v, b, **args, **extra)[-1] == 2
        assert solver(lambda v: v, b, **args, **extra)[1] == 0


@pytest.mark.parametrize("method", ["fgmres", "bicgstab"])
def test_krylov_implicit_derivatives_and_status(method, system):
    import jax.numpy as jnp

    from jorex.solvers.linear import solve_linear_device, solve_linear_device_with_info
    from jorex.solvers.radial import partition

    matrix, b = system
    dense = matrix.toarray()
    data, cols, gather = _operator(matrix)
    rings, pad, slots = partition(matrix, 2)
    kw = {
        "rings": rings,
        "pad": pad,
        "ring_blocks": 2,
        "block_width": 18,
        "restart": 4,
        "rtol": 1.0e-12,
        "krylov": method,
    }

    def linear(d, b):
        return solve_linear_device(d, cols, gather, b, slots, **kw)

    def info(d, b):
        return solve_linear_device_with_info(d, cols, gather, b, slots, **kw)

    rhs = jnp.asarray(b)
    w = jnp.cos(jnp.arange(len(b)))
    rng = np.random.default_rng(47)
    delta = matrix.copy()
    delta.data[:] = rng.normal(size=data.shape)
    reference = np.linalg.solve(dense, b)
    expected = np.linalg.solve(dense, w - delta @ reference)
    x, dx = jax.jit(
        lambda d, y: jax.jvp(lambda a, c: info(a, c)[0], (d, y), (jnp.asarray(delta.data), w))
    )(data, rhs)
    np.testing.assert_allclose(x, reference, atol=1.0e-13)
    np.testing.assert_allclose(dx, expected, rtol=1.0e-11, atol=1.0e-13)
    # The transpose solve scales even extremely small cotangents before
    # iteration. Compare derivatives with respect to A as well as b.
    lam = np.linalg.solve(dense.T, w)
    rows = np.repeat(np.arange(len(matrix.indptr) - 1), np.diff(matrix.indptr))
    grad = -lam.reshape(-1, 18)[rows, :, None] * reference.reshape(-1, 18)[matrix.indices, None, :]
    for fun in (linear, lambda d, y: info(d, y)[0]):
        da, db = jax.jit(jax.grad(lambda d, y, fun=fun: 1.0e-40 * jnp.dot(w, fun(d, y)), (0, 1)))(
            data, rhs
        )
        np.testing.assert_allclose(da / 1.0e-40, grad, rtol=2.0e-11, atol=2.0e-14)
        np.testing.assert_allclose(db / 1.0e-40, lam, rtol=2.0e-11, atol=2.0e-14)
    x, it, status = jax.jit(jax.vmap(info, in_axes=(None, 0)))(data, jnp.stack([rhs, 0 * rhs]))
    np.testing.assert_allclose(x[0], reference, atol=1.0e-13)
    np.testing.assert_array_equal(x[1], 0.0)
    assert it[0] > 0 and it[1] == 0
    np.testing.assert_array_equal(status, 0)
    x, it, status = solve_linear_device_with_info(data, cols, gather, rhs, slots, **kw, max_iter=1)
    assert status == 3 and it == 1 and np.isnan(x).all()


def test_device_bsr_verified_finite_flag(system, monkeypatch):
    import jax.numpy as jnp

    from jorex.solvers import linear as solver_mod
    from jorex.solvers.device_assembly import DeviceBSR

    matrix, b = system
    bad = DeviceBSR(
        jnp.asarray(matrix.data).at[0, 0, 0].set(jnp.nan), matrix.indices, matrix.indptr
    )
    assert not bad.verified_finite
    with pytest.raises(ValueError, match="finite"):
        solve(bad, b, 2)

    verified = DeviceBSR(
        jnp.asarray(matrix.data), matrix.indices, matrix.indptr, verified_finite=True
    )
    calls = []
    real_finite = solver_mod._finite

    def spy_finite(x):
        calls.append(x.shape)
        return real_finite(x)

    monkeypatch.setattr(solver_mod, "_finite", spy_finite)
    result = solve(verified, b, 2)
    assert result.iterations > 0
    # _finite should inspect only rhs, not the already-verified matrix data blocks.
    assert calls == [b.shape]


def _equation_error(matrix, b, x):
    """Relative residual with each equation divided by its largest matrix entry."""
    dense = matrix.toarray().astype(np.longdouble)
    largest = abs(dense).max(axis=1)
    return float(np.linalg.norm((b - dense @ x) / largest) / np.linalg.norm(b / largest))


def _weakly_coupled(kappa, coupling, seed):
    """Three blocks. Each mode family has singular values from 1 to 1 / kappa."""
    rng = np.random.default_rng(seed)
    mean = np.arange(18) % 3 == 0
    blocks = np.where(mean[:, None] == mean, 0.0, coupling * rng.normal(size=(3, 18, 18)))
    for block in blocks:
        for family in (mean, ~mean):
            n = np.count_nonzero(family)
            u, v = (np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(2))
            block[np.ix_(family, family)] = u * np.geomspace(1, 1 / kappa, n) @ v.T
    x = rng.normal(size=54)
    matrix = bsr_matrix((blocks, np.arange(3), np.arange(4)), blocksize=(18, 18))
    return matrix, matrix @ x, x


@pytest.mark.parametrize("cache_inverse", [False, True])
def test_original_equations_decide_ill_conditioned_solves(cache_inverse):
    from jorex.solvers.radial import ModeFamilies

    families = ModeFamilies.default(3, cache_inverse=cache_inverse)
    session = SolverSession(iter_precon=0)  # Factor every matrix.

    def run(kappa, coupling, seed):
        matrix, b, _ = _weakly_coupled(kappa, coupling, seed)
        result = session.solve(matrix, b, 1, mode_families=families)
        error = _equation_error(matrix, b, result.increment)
        assert error < 1e-8
        np.testing.assert_allclose(result.verified_residual, error, rtol=1e-3, atol=1e-14)
        return result

    # Large meshes behave like this. The preconditioned residual cannot be
    # recomputed to the tolerance, although the first solution is accurate.
    for kappa in (1e9, 1e10, 1e12):
        for seed in range(3):
            assert run(kappa, 1e-12, seed).correction_iterations == ()
    # Explicit inverses lose more digits, which correction passes recover.
    for seed in range(3):
        corrections = run(1e14, 1e-12, seed).correction_iterations
        assert not cache_inverse or 1 <= len(corrections) <= 2
    # GMRES finds no solution here, although the preconditioned residual looks
    # converged in some cases once its roundoff is allowed for.
    for seed in range(8):
        with pytest.raises(LinearSolveError, match="breakdown|did not converge"):
            run(1e13, 1e-6, seed)


def test_ill_conditioned_implicit_derivatives():
    import jax.numpy as jnp

    from jorex.solvers.linear import solve_linear_device_with_info
    from jorex.solvers.radial import ModeFamilies, partition

    matrix, b, x = _weakly_coupled(1e10, 1e-12, 0)
    families = ModeFamilies.default(3, cache_inverse=True)
    data, cols, gather = _operator(matrix)
    rings, pad, slots = partition(matrix, 1, mode_families=families)

    @jax.jit
    def run(rhs, tangent, cotangent):
        def solution(y):
            return solve_linear_device_with_info(
                data,
                cols,
                gather,
                y,
                slots,
                rings=rings,
                pad=pad,
                ring_blocks=1,
                block_width=18,
                mode_families=families,
            )[0]

        value, pullback = jax.vjp(solution, rhs)
        return value, jax.jvp(solution, (rhs,), (tangent,))[1], pullback(cotangent)[0]

    # Choose the loads, so the derivatives of A^-1 b are known exactly.
    dx, adjoint = np.random.default_rng(1).normal(size=(2, 54))
    got = run(*(jnp.asarray(v) for v in (b, matrix @ dx, matrix.T @ adjoint)))
    for value, expected in zip(got, (x, dx, adjoint), strict=True):
        np.testing.assert_allclose(value, expected, atol=1e-4)


@pytest.mark.parametrize("method", ["gmres", "fgmres", "bicgstab"])
def test_singular_cross_harmonic_systems_fail(method):
    import jax.numpy as jnp

    from jorex.solvers.linear import solve_linear_device, solve_linear_device_with_info
    from jorex.solvers.radial import partition

    # The coupling between harmonics is absent from the preconditioner, which
    # is the identity. The last system is singular and inconsistent. In the one
    # before, terms cancel to 1e-12, so roundoff alone exceeds the tolerance.
    couplings = (0.5, 1.0 - 1.0e-8, 1.0 - 1.0e-12, 1.0)
    solvable = np.array([True, True, False, False])
    b = np.zeros(18)
    b[:2] = (1.0, 3.0)
    session = SolverSession(iter_precon=0)
    options = {"krylov": method, "restart": 6, "max_iter": 20}
    matrices = []
    for c, ok in zip(couplings, solvable, strict=True):
        dense = np.eye(18)
        dense[0, 1] = dense[1, 0] = c
        matrix = bsr_matrix(dense, blocksize=(18, 18))
        matrices.append(matrix)
        if ok:
            result = session.solve(matrix, b, 1, **options)
            assert _equation_error(matrix, b, result.increment) < 1.0e-7
            assert result.correction_iterations == ()
        else:
            with pytest.raises(LinearSolveError, match="breakdown"):
                session.solve(matrix, b, 1, **options)

    _, cols, gather = _operator(matrices[0])
    rings, pad, slots = partition(matrices[0], 1)
    options.update(rings=rings, pad=pad, ring_blocks=1, block_width=18)

    @jax.jit
    @jax.vmap
    def run(data):
        args = (data, cols, gather, jnp.asarray(b), slots)
        with_info = solve_linear_device_with_info(*args, **options)
        return solve_linear_device(*args, **options), *with_info

    x, x_info, _, status = run(jnp.stack([m.data for m in matrices]))
    np.testing.assert_array_equal(status, np.where(solvable, 0, 2))
    for solution in (x, x_info):
        np.testing.assert_array_equal(np.isnan(solution).all(axis=1), ~solvable)
        np.testing.assert_array_equal(np.isfinite(solution).all(axis=1), solvable)


@pytest.mark.parametrize("method", ["gmres", "fgmres", "bicgstab"])
def test_solve_reports_residual_of_original_equations(system, method):
    from jorex.solvers.radial import ModeFamilies

    matrix, b = system
    result = solve(matrix, b, 2, krylov=method, restart=4, rtol=1.0e-6)
    assert result.correction_iterations == ()
    np.testing.assert_allclose(
        result.verified_residual, _equation_error(matrix, b, result.increment), rtol=1.0e-6
    )
    if method == "gmres":
        direct = solve(matrix, b, 2, mode_families=ModeFamilies.coupled(3))
        assert direct.verified_residual < 1.0e-14


def test_weighted_identity_rejects_false_confirmation():
    from jorex.solvers.radial import ModeFamilies

    # Legal imbalanced family weights make ||M^-1 r|| tiny after one GMRES step
    # while leaving an O(1) residual in the original equations.
    groups = ModeFamilies(((0,), (1, 2)), weights=(2.0, 1.0e-10))
    for scale, rhs_scale in ((1.0, 1.0), (1.0e180, 1.0e180)):
        matrix = bsr_matrix(scale * np.eye(18), blocksize=(18, 18))
        b = np.full(18, rhs_scale)
        result = solve(matrix, b, 1, mode_families=groups, rtol=1.0e-8)
        assert len(result.correction_iterations) >= 1
        np.testing.assert_allclose(result.increment, b / scale, rtol=1.0e-12)

    # At extreme scaling where b = M^-1 rhs underflows or falls below atol,
    # scale-safe norms must still see the O(1) original-equation error and reject
    # the unconverged iterate instead of reporting verified_residual == 0.
    for scale, rhs_scale in ((1.0e180, 1.0), (1.0, 1.0e-180)):
        matrix = bsr_matrix(scale * np.eye(18), blocksize=(18, 18))
        b = np.full(18, rhs_scale)
        with pytest.raises(LinearSolveError, match="original equations hold only to 1"):
            solve(matrix, b, 1, mode_families=groups, rtol=1.0e-8)

    # Four strongly separated families on a seven-harmonic identity exhaust the
    # two correction passes and must fail with breakdown (status 2).
    four = ModeFamilies(
        ((0,), (1, 2), (3, 4), (5, 6)),
        weights=(2.0, 1.0e-10, 1.0e-20, 1.0e-30),
    )
    matrix7 = bsr_matrix(np.eye(42), blocksize=(42, 42))
    b7 = np.ones(42)
    with pytest.raises(LinearSolveError, match="after 2 correction passes"):
        solve(matrix7, b7, 1, mode_families=four, restart=4, max_iter=20, rtol=1.0e-8)
