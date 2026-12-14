"""JOREK element calculations in JAX. Import before creating JAX arrays."""

from jax import config as _config

# The reference stores both coefficients and intermediate results in binary64.
_config.update("jax_enable_x64", True)
