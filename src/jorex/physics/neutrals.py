"""Common fluid neutral settings and Model 750 hydrogenic rates.

The fits and normalizations follow neutrals_modeling in JOREK Model 750.
This closure evolves neutral particle density without a separate momentum
or temperature equation. It assumes singly charged background ions.
"""

from dataclasses import dataclass, fields
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.layout import check_real, flatten_active_fields, unflatten_fields
from .two_temperature import _AMU, _CHARGE, _MU_ZERO

_NEUTRAL_FIELDS = (
    "d_neutral_x",
    "d_neutral_y",
    "d_neutral_p",
    "dn_perp_num",
    "ksi_ion",
    "nimp_bg",
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FluidNeutrals:
    """Neutral transport coefficients in the units of a Model 600 or 750 namelist.

    x, y and p refer to R, Z and the toroidal direction. ksi_ion is
    the normalized ionization energy per particle. nimp_bg sets the
    optional fixed background radiator density in m⁻³.
    """

    d_neutral_x: float = 1.0e-5
    d_neutral_y: float = 1.0e-5
    d_neutral_p: float = 1.0e-5
    dn_perp_num: float = 0.0
    ksi_ion: float = 1.84e-24
    nimp_bg: float = 0.0

    def tree_flatten(self):
        return flatten_active_fields(self, _NEUTRAL_FIELDS)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return unflatten_fields(cls, aux_data, children)

    def validate(self):
        for item in fields(self):
            check_real(getattr(self, item.name), item.name, nonnegative=True)


class NeutralRates(NamedTuple):
    """Normalized coefficients before multiplication by local densities."""

    ionization: jax.Array
    recombination: jax.Array
    line: jax.Array
    continuum: jax.Array
    background: jax.Array


def neutral_rates(
    electron_temperature, central_density, central_mass, nimp_bg=0.0, *, trial=None, separate=True
):
    """Return ionization, recombination and radiative cooling coefficients.

    Electron temperature is in normalized units even for a shared T.
    By default derivatives follow the physical fits. A trial increment
    in T or Te selects the prescribed Model 750 implicit matrix.
    """
    n0 = central_density * 1.0e20
    mass = central_mass * _AMU
    time = jnp.sqrt(_MU_ZERO * mass * n0)
    unit = _CHARGE * _MU_ZERO * n0
    active = electron_temperature > 0.1 * unit
    # Keep both sides of the cutoff finite for forward and reverse AD.
    te = jnp.maximum(electron_temperature, 1.0e-12) / unit
    ion_temp = rec_temp = line_temp = cont_temp = bg_temp = te
    if trial is not None:
        delta = trial / unit
        ion_temp = te + delta
        bg_temp = te + 0.5 * delta
        if not separate:
            rec_temp = te + 0.5 * delta
            line_temp = te + delta
            cont_temp = te + 0.25 * delta

    ratio = 27.2 / ion_temp
    ion = time * n0 * 2.917e-14 * ratio**0.39 * jnp.exp(-ratio) / (0.232 + ratio)
    rec = time * n0 * 0.7e-19 * jnp.sqrt(27.2 / rec_temp)
    # The line coefficient is fitted to log10 of electron temperature
    # in eV. The continuum term is hydrogenic bremsstrahlung.
    scale = (2.0 / 3.0) * _MU_ZERO * time * n0**2
    x = jnp.log10(line_temp)
    exponent = sum(
        -a * jnp.exp(-0.5 * ((x - b) / sigma) ** 2)
        for a, b, sigma in (
            (29.44, 4.4283, 2.8428),
            (60.947, -2.0835, 0.9048),
            (24.067, -0.7363, 2.17),
        )
    )
    line = scale * 10.0**exponent
    continuum = scale * 5.37e-37 * 10.0 ** (-1.5) * jnp.sqrt(cont_temp)
    background = scale / n0 * nimp_bg * 2.4e-31 * jnp.exp(-((jnp.log(bg_temp / 20.0) / 0.8) ** 2))
    return NeutralRates(
        *(jnp.where(active, x, 0.0) for x in (ion, rec, line, continuum)), background
    )


def neutral_sources(values, physics, background=None):
    """Net plasma production and the electron pressure sink at a point."""
    cfg = physics.neutrals
    split = physics.two_temperature
    normalization = physics.modular if split is None else split
    te = 7 if split is None else 8
    temperature = values[te] if background is None else background[te]
    rate = neutral_rates(
        temperature * (0.5 if split is None else 1.0),
        normalization.central_density,
        normalization.central_mass,
        cfg.nimp_bg,
        trial=None if background is None else values[te] - background[te],
        separate=split is not None,
    )
    # The plasma and neutral equations get equal and opposite particle
    # sources. A zero neutral population still permits recombination.
    rho = jnp.maximum(values[6], 1.0e-12)
    neutral = values[physics.layout.rhon]
    rn = jnp.where(neutral >= 0.0, neutral, 0.0)
    ion = rho * rn * rate.ionization
    rec = rho * rho * rate.recombination
    loss = cfg.ksi_ion * normalization.central_density * 1.0e20 * ion
    loss += rho * (rn * rate.line + rho * rate.continuum + rate.background)
    return ion - rec, loss
