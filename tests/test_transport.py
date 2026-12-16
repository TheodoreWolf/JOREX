import jax
import jax.numpy as jnp
import numpy as np

from jorex.physics.transport import corr_neg_temp, transport


def test_tear_circ_199_transport():
    temperature = np.array([[1e-6, 4e-6], [1e-8, -1e-8]])
    result = jax.jit(transport)(temperature)
    assert all(x.dtype == np.float64 and x.shape == temperature.shape for x in result)
    np.testing.assert_allclose(result.eta_T, [[1e-6, 1.25e-7], [1e-3, 1e-3]], rtol=2e-15)
    np.testing.assert_allclose(result.deta_dT, [[-1.5, -0.046875], [-1.5e5, -1.5e5]], rtol=2e-15)
    np.testing.assert_allclose(result.visco_T, 0.1 * result.eta_T, rtol=2e-15)
    np.testing.assert_allclose(result.dvisco_dT, 0.1 * result.deta_dT, rtol=2e-15)
    np.testing.assert_array_equal(result.eta_T_ohm, 0.0)
    np.testing.assert_array_equal(result.deta_dT_ohm, 0.0)


def test_linearization_uses_corrected_temperature_without_chain_rule():
    result = transport(jnp.array([-5e-9, 0.0, 5e-9]), eta_ohmic=2e-6)
    corrected = 5e-9 * (1 + np.exp([-1.0, -2.0, -1.0]))
    expected = 2e-6 * (1e-6 / corrected) ** 1.5
    np.testing.assert_allclose(result.eta_T_ohm, expected, rtol=3e-15)
    np.testing.assert_allclose(result.deta_dT_ohm, -1.5 * expected / corrected, rtol=3e-15)


def test_temperature_correction_override_and_hot_branch_gradient():
    value = corr_neg_temp(
        jnp.array([-1.0, 0.0, 4.0, 5.0]), t_min_neg=4.0, corr_neg_temp_coef=(0.75, 0.25)
    )
    np.testing.assert_allclose(value, [3 + np.exp(-5), 3 + np.exp(-4), 4, 5], rtol=2e-15)
    assert jax.grad(corr_neg_temp)(1.0) == 1.0


def test_caps_are_independent_and_equality_keeps_the_slope():
    result = jax.jit(transport)(
        jnp.array([1e-6, 4e-6, 9e-6]), eta_ohmic=2e-6, t_max_eta=1e-6, t_max_eta_ohm=4e-6
    )
    np.testing.assert_allclose(result.eta_T, [1e-6] * 3, rtol=2e-15)
    np.testing.assert_allclose(result.deta_dT, [-1.5, 0.0, 0.0], rtol=2e-15)
    np.testing.assert_allclose(result.eta_T_ohm, [2e-6, 2.5e-7, 2.5e-7], rtol=2e-15)
    np.testing.assert_allclose(result.deta_dT_ohm, [-3.0, -0.09375, 0.0], rtol=2e-15)
    np.testing.assert_allclose(result.visco_T, [1e-7, 1e-7 / 8, 1e-7 / 27], rtol=2e-15)


def test_independent_temperature_switches():
    resistive_off = jax.jit(transport)(4e-6, eta_t_dependent=False, eta_ohmic=3e-6)
    np.testing.assert_allclose(resistive_off, [1e-6, 1e-7 / 8, 3e-6, 0, -0.0046875, 0], rtol=2e-15)
    viscous_off = transport(4e-6, visco_t_dependent=False)
    np.testing.assert_allclose(viscous_off, [1e-6 / 8, 1e-7, 0, -0.046875, 0, 0], rtol=2e-15)
