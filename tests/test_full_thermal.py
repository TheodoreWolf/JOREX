"""Temperature-dependent transport in the circular full MHD kink."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.models.model710 import FullMHD, weak_form


def test_induction_temperature_gradient_and_jacobian():
    # Constant test function, zero flow and a prescribed nonuniform temperature.
    # Each induction component then isolates a different part of grad(eta) x B.
    p = FullMHD(eta=1e-3, eta_t_dependent=True)
    r = 2.0
    br, bz, bp = 0.2, -0.3, 1.2
    tr, tz, tp = 0.02, 0.03, -0.04
    q = jnp.zeros((4, 8)).at[0, 6].set(1.0)
    q = q.at[1:3, 0].set(jnp.array([-r * bz, r * br]))
    q = q.at[1:, 7].set(jnp.array([tr, tz, tp]))
    basis, source = jnp.array([[1.0, 0.0, 0.0]]), jnp.zeros((1, 3))

    def induction(t):
        return weak_form(q.at[0, 7].set(t), r, r * bp, source, basis, p)[0, 0, :3]

    t = 5e-4
    eta = p.eta * (t / 2e-3) ** -1.5
    slope, curvature = -1.5 * eta / t, 3.75 * eta / t**2
    curl = np.array([r * (tr * bz - tz * br), tz * bp - tp * bz / r, tp * br / r - tr * bp])
    radial = np.array([2 * bz, 0.0, 0.0])
    np.testing.assert_allclose(induction(t), slope * curl + eta * radial, rtol=1e-14)
    np.testing.assert_allclose(
        jax.jacfwd(induction)(t), curvature * curl + slope * radial, rtol=1e-14
    )


def test_capped_transport_coefficients_have_zero_slope():
    p = FullMHD(
        eta=1e-3,
        eta_t_dependent=True,
        t_max_eta=2e-3,
        k_parallel=1e-2,
        k_t_dependent=True,
        k_parallel_max=3e-2,
    )
    # Pure toroidal B, unit phi derivative of T, v=1, v_Z=1, R=1.
    q = jnp.zeros((4, 8)).at[0, 6].set(1.0).at[3, 7].set(1.0)
    basis, source = jnp.array([[1.0, 0.0, 1.0]]), jnp.zeros((1, 3))

    def coefficients(t):
        plain, phi = weak_form(q.at[0, 7].set(t), 1.0, 1.0, source, basis, p)
        return jnp.array([plain[0, 1], -phi[0, 7]])

    np.testing.assert_allclose(coefficients(4e-3), [p.eta, p.k_parallel_max], rtol=1e-14)
    np.testing.assert_array_equal(jax.jacfwd(coefficients)(4e-3), [0.0, 0.0])


@pytest.mark.parametrize("limits", [{"t_max_eta": 0.0}, {"k_parallel_max": -1.0}])
def test_invalid_transport_limits(limits):
    with pytest.raises(ValueError, match="transport limits"):
        FullMHD(**limits)
