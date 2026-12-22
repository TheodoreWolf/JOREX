"""Check the radial factorization, solver stopping rule and failure paths."""

from fractions import Fraction

import jax
import numpy as np
import pytest
from scipy.sparse import bsr_matrix

from jorex.solvers.linear import (
    Solve,
    SolverSession,
    _matvec,
    _operator,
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


@pytest.mark.parametrize("method", ["gmres", "fgmres", "bicgstab"])
def test_krylov_rejects_singular_and_near_singular_false_convergence(method):
    import jax.numpy as jnp

    from jorex.solvers.krylov import bicgstab, gmres

    def run(op, b, *, rtol=1.0e-8):
        if method == "bicgstab":
            return bicgstab(op, b, max_iter=20, rtol=rtol, atol=1.0e-36, return_verified=True)
        return gmres(
            op,
            b,
            restart=6,
            max_iter=20,
            rtol=rtol,
            atol=1.0e-36,
            flexible=method == "fgmres",
            return_verified=True,
        )

    # Inconsistent singular diagonal system: GMRES/FGMRES estimate drops to ~1e-31
    # while true residual stays >= 1.0.
    b_diag = jnp.array([1.0, 1.0])
    _, _, _, _, st_diag, ver_diag = run(lambda v: jnp.array([2.0, 0.0]) * v, b_diag)
    assert int(st_diag) == 2
    assert float(ver_diag) >= 1.0

    # Consistent singular system still converges cleanly.
    b_cons = jnp.array([2.0, 0.0])
    x_cons, _, _, _, st_cons, ver_cons = run(lambda v: jnp.array([2.0, 0.0]) * v, b_cons)
    assert int(st_cons) == 0
    assert float(ver_cons) < 1.0e-14
    np.testing.assert_allclose(x_cons, [1.0, 0.0], atol=1.0e-14)

    # Cross-harmonic singular (c=1) and near-singular (c=1-1e-12) systems must fail,
    # whereas solvable c=1-1e-8 converges.
    b_cross = jnp.array([1.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    for c in (1.0, 1.0 - 1.0e-12):
        a = jnp.eye(6).at[0, 1].set(c).at[1, 0].set(c)
        _, _, _, _, st, ver = run(lambda v, a=a: a @ v, b_cross)
        assert int(st) == 2
        assert float(ver) > 1.0e-5

    a_ok = jnp.eye(6).at[0, 1].set(1.0 - 1.0e-8).at[1, 0].set(1.0 - 1.0e-8)
    x_ok, _, _, _, st_ok, ver_ok = run(lambda v: a_ok @ v, b_cross)
    assert int(st_ok) == 0
    assert float(ver_ok) < 1.0e-6
    np.testing.assert_allclose(a_ok @ x_ok, b_cross, rtol=1.0e-7, atol=1.0e-7)

    # Nonfinite true residual is rejected with nonzero status.
    b_nan = jnp.array([3.0, 0.0])

    def bad_on_verify(v):
        # Force NaN only when the verified residual is evaluated on x = [1, 0].
        # For T = 3 I, Arnoldi/FGMRES vectors have norms 1 or 2, never [1, 0].
        return jnp.where(jnp.linalg.norm(v - jnp.array([1.0, 0.0])) < 1.0e-12, jnp.nan, 3.0 * v)

    _, _, _, _, st_nan, _ = run(bad_on_verify, b_nan)
    assert int(st_nan) == 1

    # Benign FP64 roundoff floor when initial residual is tiny relative to ||b|| must pass.
    eps_mat = jnp.eye(4).at[0, 1].set(1.0e-13).at[1, 0].set(1.0e-13)
    b_tiny = jnp.array([1.0, 1.0, 1.0, 1.0])
    x_tiny, _, _, _, st_tiny, ver_tiny = run(lambda v: eps_mat @ v, b_tiny, rtol=1.0e-10)
    assert int(st_tiny) == 0
    assert float(ver_tiny) < 1.0e-14
    np.testing.assert_allclose(eps_mat @ x_tiny, b_tiny, rtol=1.0e-14, atol=1.0e-14)


@pytest.mark.parametrize("method", ["gmres", "fgmres", "bicgstab"])
def test_singular_cross_harmonic_bsr_fails_host_and_device(method):
    import jax.numpy as jnp

    from jorex.solvers.linear import (
        LinearSolveError,
        solve_linear_device,
        solve_linear_device_with_info,
    )
    from jorex.solvers.radial import partition

    # Block diagonal (mode-family preconditioner) is identity, while cross-harmonic
    # coupling A[0, 1] = A[1, 0] = 1 makes A singular and inconsistent for b = [1, 3, ...].
    dense = np.eye(18)
    dense[0, 1] = dense[1, 0] = 1.0
    matrix = bsr_matrix(dense, blocksize=(18, 18))
    b = np.zeros(18)
    b[:2] = (1.0, 3.0)

    with pytest.raises(LinearSolveError, match="breakdown"):
        solve(matrix, b, 1, krylov=method, restart=6, max_iter=20)

    data, cols, gather = _operator(matrix)
    rings, pad, slots = partition(matrix, 1)
    kw = {
        "rings": rings,
        "pad": pad,
        "ring_blocks": 1,
        "block_width": 18,
        "restart": 6,
        "max_iter": 20,
        "krylov": method,
    }
    x_dev = solve_linear_device(data, cols, gather, jnp.asarray(b), slots, **kw)
    assert np.isnan(x_dev).all()
    x_info, _, status = solve_linear_device_with_info(
        data, cols, gather, jnp.asarray(b), slots, **kw
    )
    assert int(status) == 2
    assert np.isnan(x_info).all()


@pytest.mark.parametrize("method", ["gmres", "fgmres", "bicgstab"])
def test_solve_exposes_verified_preconditioned_residual(system, method):
    from jorex.solvers.radial import ModeFamilies

    matrix, b = system
    session = SolverSession(iter_precon=50)
    result = session.solve(matrix, b, 2, krylov=method, restart=4, rtol=1.0e-10)
    assert result.verified_residual is not None
    assert np.isfinite(result.verified_residual)
    check = measure_linear_residual(matrix, b, result, session)
    np.testing.assert_allclose(
        result.verified_residual, check.preconditioned_norm, rtol=1.0e-6, atol=1.0e-13
    )
    if method == "gmres":
        direct = solve(matrix, b, 2, mode_families=ModeFamilies.coupled(3))
        assert direct.verified_residual == direct.residual
