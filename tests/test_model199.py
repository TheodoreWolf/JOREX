"""Independent checks for the model 199 weak form and its local linearization."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from parity import compare_blocks

from jorex.models.model199 import element_rhs, element_system
from jorex.models.reference.tearing import tearing_coefficients, tearing_element, tearing_fields

EPS = np.finfo(np.float64).eps


def test_constant_equilibrium(synthetic_element):
    values, _, x, size, p = synthetic_element
    constant = np.zeros_like(values)
    constant[:, 0, 0, :] = [0.5, 0, 0, 0, 1.0, 0.75]
    rhs = jax.jit(element_rhs)(constant, np.zeros_like(values), x, size, p)
    np.testing.assert_allclose(rhs, 0, rtol=0, atol=64 * EPS)


def test_local_tangent(synthetic_element):
    # The implicit Euler tangent is M - dt * dB, with no history term.
    # Subtract the theta=0 matrix to isolate dB, except for the two algebraic
    # rows, which are -dRHS even at theta=0.
    values, deltas, x, size, p = synthetic_element
    p = p._replace(theta=1.0, zeta=0.0)
    solve = jax.jit(element_system)
    matrix, rhs = solve(values, deltas, x, size, p)
    explicit, rhs0 = solve(values, deltas, x, size, p._replace(theta=0.0))
    np.testing.assert_array_equal(rhs, rhs0)
    direction = np.random.default_rng(42).normal(size=values.shape)
    flat = direction.transpose(0, 2, 3, 1).ravel()
    mass = np.asarray(explicit).reshape(16, 6, 3, 288).copy()
    mass[:, 2:4] = 0
    action = (mass.reshape(288, 288) - np.asarray(matrix)) @ flat
    # Richardson extrapolation removes the O(h**2) truncation error in
    # the centered difference, which is visible in the momentum equation.
    evaluate = jax.jit(element_rhs)

    def centered(h):
        plus = evaluate(values + h * direction, deltas, x, size, p)
        minus = evaluate(values - h * direction, deltas, x, size, p)
        return (plus - minus) / (2 * h)

    h = 2.0**-12
    derivative = (4 * centered(h / 2) - centered(h)) / 3
    np.testing.assert_allclose(action, derivative, rtol=1e-9, atol=2e-11)


def test_batched_rhs_and_validation(synthetic_element):
    values, deltas, x, size, p = synthetic_element
    single = jax.jit(element_rhs)(*synthetic_element)
    batch = jax.jit(jax.vmap(element_rhs, in_axes=(0, None, None, None, None)))(
        jnp.stack([values, values]), deltas, x, size, p
    )
    np.testing.assert_allclose(batch, np.stack([single, single]), atol=64 * EPS, rtol=64 * EPS)
    with pytest.raises(TypeError, match="float64"):
        element_rhs(values.astype(np.float32), deltas, x, size, p)
    with pytest.raises(ValueError, match="deltas"):
        element_rhs(values, deltas[1:], x, size, p)


def test_tear_circ_199_fft_reference():
    # Only the input coefficients and the assembly-time flux limits are inputs.
    # Neither transport, current source nor any expected output is fed into JAX.
    path = Path(__file__).parent / "data" / "tear_circ_199.npz"
    with np.load(path, allow_pickle=False) as ref:
        args = tuple(ref[k] for k in ("values", "deltas", "x", "size", "psi_axis", "psi_bnd"))
        matrix, rhs = jax.jit(tearing_element)(*args)
        _, fields = jax.jit(tearing_fields)(args[0], args[2], args[3])
        np.testing.assert_allclose(fields, ref["eq_g"], rtol=8 * EPS, atol=8 * EPS)
        _, profiles = jax.jit(tearing_coefficients)(args[0], *args[2:])
        np.testing.assert_allclose(
            profiles.current[..., 0], ref["current_source"], rtol=8 * EPS, atol=8 * EPS
        )
        compare_blocks("FFT ELM", matrix, ref["ELM"], 512)
        compare_blocks("FFT RHS", rhs, ref["RHS"], 8192)
