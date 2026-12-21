"""Model 199 transport coefficients and their prescribed matrix linearization."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Transport(NamedTuple):
    """Pointwise quantities named as in models/model199/mod_elt_matrix_fft.f90."""

    eta_T: jax.Array
    visco_T: jax.Array
    eta_T_ohm: jax.Array
    deta_dT: jax.Array
    dvisco_dT: jax.Array
    deta_dT_ohm: jax.Array


def corr_neg_temp(value, *, t_1=1e-8, t_min_neg=-1e12, corr_neg_temp_coef=(0.5, 0.5)):
    """JOREK's exponential continuation below the temperature threshold."""
    value = jnp.asarray(value, dtype=jnp.float64)
    scale = jnp.where(t_min_neg >= 0, t_min_neg, t_1)
    floor, width = scale * jnp.asarray(corr_neg_temp_coef, dtype=jnp.float64)
    threshold = floor + width
    # Mask the exponent before exp so the unused branch cannot overflow or
    # produce nonfinite gradients in the hot core.
    offset = jnp.minimum(value - threshold, 0.0) / jnp.where(width == 0, 1.0, width)
    return jnp.where(value < threshold, floor + width * jnp.exp(offset), value)


def transport(
    temperature,
    *,
    eta=1e-6,
    visco=1e-7,
    eta_ohmic=0.0,
    t_0=1e-6,
    t_1=1e-8,
    t_min_neg=-1e12,
    corr_neg_temp_coef=(0.5, 0.5),
    t_max_eta=1e99,
    t_max_eta_ohm=1e99,
    eta_t_dependent=True,
    visco_t_dependent=True,
    signed=False,
    t_min=None,
) -> Transport:
    """Evaluate model 199 at signed quadrature temperatures in JOREK units.

    Defaults follow tear_circ_199 and models/preset_parameters.f90. Each output
    has the input temperature shape. The assembled slopes use the corrected
    temperature and omit derivatives of abs and corr_neg_temp, as in JOREK.
    """
    t_0 = jnp.asarray(t_0, dtype=jnp.float64)
    temperature = jnp.asarray(temperature, dtype=jnp.float64)
    corrected = corr_neg_temp(
        jnp.where(signed, temperature, jnp.abs(temperature)),
        t_1=t_1,
        t_min_neg=t_min_neg,
        corr_neg_temp_coef=corr_neg_temp_coef,
    )

    def coefficient(base, enabled, cap=jnp.inf):
        base = jnp.asarray(base, dtype=jnp.float64)
        capped = corrected > cap
        t = jnp.where(enabled, jnp.where(capped, cap, corrected), t_0)
        value = base * (t / t_0) ** -1.5
        slope = -base * 1.5 * t**-2.5 * t_0**1.5
        return value, jnp.where(enabled & ~capped, slope, 0.0)

    resistivity, d_eta = coefficient(eta, eta_t_dependent, t_max_eta)
    viscosity, d_visco = coefficient(visco, visco_t_dependent)
    # The 303/401 X-point branch limits induction and viscosity only.
    # Ohmic heating retains its own continuation and high-temperature cap.
    if t_min is not None:
        low = temperature < t_min
        factor = (t_min / t_0) ** -1.5
        resistivity = jnp.where(low & eta_t_dependent, eta * factor, resistivity)
        viscosity = jnp.where(low & visco_t_dependent, visco * factor, viscosity)
        d_eta = jnp.where(low, 0.0, d_eta)
        d_visco = jnp.where(low, 0.0, d_visco)
    ohmic, d_ohm = coefficient(eta_ohmic, eta_t_dependent, t_max_eta_ohm)
    return Transport(resistivity, viscosity, ohmic, d_eta, d_visco, d_ohm)
