"""Reduced MHD transport coefficients and their prescribed matrix linearization."""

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


def reduced_temperature(raw, physics):
    """Temperature used for viscosity and hyperdiffusion in the flow models."""
    # Model 600 continues each species on the combined temperature scale.
    scale = 2.0 if physics.modular is not None and physics.two_temperature is not None else 1.0
    return (
        corr_neg_temp(
            scale * raw,
            t_1=physics.t_1,
            t_min_neg=physics.t_min_neg,
            corr_neg_temp_coef=physics.corr_neg_temp_coef,
        )
        / scale
    )


def core_tanh(flux, center, width):
    return 0.5 * (1.0 - jnp.tanh((flux - center) / width))


def vertical_taper(z, saddles, width):
    """Fade a maintained profile on the private side of each present null."""
    (_, zl, lower), (_, zu, upper) = saddles
    return jnp.where(lower != 0, core_tanh(zl, z, width), 1.0) * jnp.where(
        upper != 0, core_tanh(z, zu, width), 1.0
    )


def hyper_coefficients(raw, flux, physics):
    """Return eta_num, its implicit temperature slope and visco_num per plane.

    JOREK freezes hyperviscosity in all three flow models and both coefficients
    in 303. The outer derivative of a step still sees the background profiles.
    """
    flow, m, split = physics.parallel, physics.modular, physics.two_temperature
    eta, visco = physics.eta_num, physics.visco_num
    slope = None
    if flow is None:
        return eta, slope, visco
    eta_temp = flow.eta_num_t_dependent
    if m is not None and m.eta_num_prof is not None:
        eta = eta * core_tanh(flux, *m.eta_num_prof)
        eta_temp = False
    if eta_temp or flow.visco_num_t_dependent:
        t = reduced_temperature(raw, physics)
        axis = physics.t_0 if split is None else split.electron.t_0
        if m is None and split is None:
            # Model 303 uses T_max_eta for both numerical coefficients.
            factor = (jnp.minimum(t, physics.t_max_eta) / axis) ** -1.5
        else:
            limits = m if m is not None else physics.cutoffs
            if limits is not None:
                t = jnp.where(raw < limits.t_min, limits.t_min, t)
            factor = (t / axis) ** -3
            if eta_temp:
                slope = -3.0 * eta * factor / t
                if limits is not None:
                    slope = jnp.where(raw < limits.t_min, 0.0, slope)
        if eta_temp:
            eta = eta * factor
        if flow.visco_num_t_dependent:
            visco = visco * factor
    return eta, slope, visco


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
