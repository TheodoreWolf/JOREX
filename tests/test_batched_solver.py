"""Work sharing and per-trajectory decisions in vectorized device solves."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import bsr_matrix

from jorex.solvers import linear
from jorex.solvers.krylov import _if_needed, _work_predicates, gmres
from jorex.solvers.radial import build_preconditioner


def test_vmap_skips_unrequested_work_and_preserves_mixed_results():
    def choose(x):
        return _if_needed(x > 0, lambda: (x**2, jnp.int32(1)), lambda: (x, jnp.int32(0)))

    # Requiring an unmapped gate at both levels catches accidental conversion
    # to a per-member select. This also works with a CUDA-only JAX backend.
    gates = jax.vmap(_work_predicates, out_axes=(None, 0))
    gates = jax.jit(jax.vmap(gates, out_axes=(None, 0)))
    mapped = jax.vmap(jax.vmap(choose))
    run = jax.jit(mapped)
    x = jnp.array([[-1.0, -2.0], [-3.0, -4.0]])
    assert any(eqn.primitive.name == "cond" for eqn in jax.make_jaxpr(mapped)(x).jaxpr.eqns)
    gate, mask = gates(x > 0)
    assert not gate
    np.testing.assert_array_equal(mask, False)
    y, refreshed = run(x)
    np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(refreshed, 0)

    x = x.at[0, 1].set(2.0)
    gate, mask = gates(x > 0)
    assert gate
    np.testing.assert_array_equal(mask, x > 0)
    y, refreshed = run(x)
    np.testing.assert_array_equal(y, [[-1.0, 4.0], [-3.0, -4.0]])
    np.testing.assert_array_equal(refreshed, [[0, 1], [0, 0]])


def test_vmap_guard_keeps_differentiable_values_outside_custom_batching():
    def choose(x):
        return _if_needed(x > 0, lambda: x**2, lambda: x)

    x = jnp.array([-3.0, 2.0])
    expected = [1.0, 4.0]
    mapped = jax.vmap(choose)
    np.testing.assert_array_equal(jax.jit(jax.grad(lambda v: mapped(v).sum()))(x), expected)
    np.testing.assert_array_equal(jax.jit(jax.vmap(jax.grad(choose)))(x), expected)
    _, tangent = jax.jvp(mapped, (x,), (jnp.ones_like(x),))
    np.testing.assert_array_equal(tangent, expected)


def test_vmapped_gmres_handles_different_restart_counts():
    b = jnp.array([1.0, 2.0, 3.0])

    def solve(diagonal):
        return gmres(lambda x: diagonal * x, b, restart=1, max_iter=40, rtol=1e-10, atol=1e-14)

    # Initial convergence, convergence after one cycle and multiple restarts.
    matrices = jnp.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.2, 1.4, 1.7]])
    x, iters, initial, _, status = jax.jit(jax.vmap(solve))(matrices)
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_array_equal(iters[:2], [0, 1])
    assert iters[2] > 1
    residual = jnp.linalg.norm(b - matrices * x, axis=1)
    np.testing.assert_array_less(residual, jnp.maximum(1e-14, 1e-10 * initial))


def _false_convergence(monkeypatch, coupling, rhs, errors):
    """Solve a batch with a GMRES whose converged solution has a known relative error."""
    a = np.eye(18)
    a[0, 1] = a[1, 0] = coupling
    matrix = bsr_matrix(a, blocksize=(18, 18))
    operator = linear._operator(matrix)
    factors = build_preconditioner(matrix, 1, operator[0])

    @jax.jit
    @jax.vmap
    def run(error):
        def inexact(*args, **options):
            x, *rest = gmres(*args, **options)
            return x * (1 + error), *rest

        monkeypatch.setattr(linear, "gmres", inexact)
        return linear._krylov_device(
            operator, factors, jnp.asarray(rhs), restart=9, max_iter=20, rtol=1e-8, atol=1e-36
        )

    return run(errors), np.linalg.solve(a, rhs)


def test_vmapped_solves_correct_or_reject_false_convergence(monkeypatch):
    # Each pass multiplies the error by itself. Two passes are allowed.
    errors = jnp.array([0.0, 1e-5, 1e-3, 1e-2, 1e300])
    rhs = np.arange(2.0, 20.0)
    result, expected = _false_convergence(monkeypatch, 0.5, rhs, errors)
    np.testing.assert_array_equal(result.status, [0, 0, 0, 2, 2])
    used = result.corrections >= 0
    np.testing.assert_array_equal(used, [[0, 0], [1, 0], [1, 1], [1, 1], [0, 0]])
    np.testing.assert_allclose(result.verified[:4], [0, 1e-10, 1e-9, 1e-6], rtol=1e-4, atol=1e-15)
    np.testing.assert_allclose(result.x[:3], np.tile(expected, (3, 1)), rtol=2e-9)
    # Only the first pass counts as JOREK iterations, whatever the outcome.
    assert np.all(result.iterations == result.iterations[0]) and result.iterations[0] > 0


def test_strong_mean_does_not_hide_error_in_weak_harmonic(monkeypatch):
    # The n=1 load and its coupling to the mean are 1e-6 of the n=0 terms. An
    # error of 1e-4 in n=1 is only 1e-10 of the whole load.
    harmonic = np.arange(18) % 3
    rhs = np.where(harmonic == 0, 1.0, 1e-6)
    errors = jnp.asarray(np.where(harmonic == 0, 0.0, 1e-4))[None]
    result, expected = _false_convergence(monkeypatch, -1e-6, rhs, errors)
    np.testing.assert_array_equal(result.status, 0)
    np.testing.assert_array_equal(result.corrections >= 0, [[True, False]])
    np.testing.assert_allclose(result.x[0], expected, rtol=2e-8)
