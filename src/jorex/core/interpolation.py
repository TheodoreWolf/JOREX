"""Cubic poloidal interpolation for a single element and evaluation point."""

import jax
import jax.numpy as jnp


def interpolate(coefficients: jax.Array, size: jax.Array, basis: jax.Array) -> jax.Array:
    """Evaluate each harmonic in local (s, t) coordinates.

    coefficients has axes (vertex, harmonic, degree, field). Use a singleton
    harmonic axis for geometry. size scales each (vertex, degree) pair.
    The result has shape (6, harmonics, fields), in the order of cubic_basis
    (value, s, t, st, ss, tt). Use vmap to batch elements or points.
    """
    if coefficients.ndim != 4 or coefficients.shape[::2] != (4, 4):
        raise ValueError("Expected coefficients shaped (4, harmonics, 4, fields)")
    if size.shape != (4, 4) or basis.shape != (6, 4, 4):
        raise ValueError("Expected size (4, 4) and basis (6, 4, 4)")
    if any(a.dtype != jnp.float64 for a in (coefficients, size, basis)):
        raise TypeError("Interpolation requires float64 inputs")
    scaled = jnp.multiply(coefficients, size[:, None, :, None])
    return jnp.einsum("kvd,vhdf->khf", basis, scaled)
