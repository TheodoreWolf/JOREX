"""Work sharing and per-trajectory decisions in vectorized device solves."""

import jax
import jax.numpy as jnp
import numpy as np

from jorex.solvers.krylov import _if_needed, _work_predicates, gmres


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


def test_vmapped_gmres_verifies_true_residual_and_rejects_singular_member():
    b = jnp.array([1.0, 1.0])

    def solve(diagonal):
        return gmres(
            lambda x: diagonal * x,
            b,
            restart=4,
            max_iter=20,
            rtol=1e-8,
            atol=1e-36,
            return_verified=True,
        )

    diags = jnp.array([[1.0, 1.0], [2.0, 3.0], [2.0, 0.0]])
    x, iters, _, _, status, verified = jax.jit(jax.vmap(solve))(diags)
    np.testing.assert_array_equal(status, [0, 0, 2])
    assert iters[0] == 0 and iters[1] > 0
    np.testing.assert_allclose(x[:2], [[1.0, 1.0], [0.5, 1.0 / 3.0]], atol=1e-12)
    assert float(verified[0]) == 0.0
    assert float(verified[1]) < 1e-12
    assert float(verified[2]) >= 1.0
