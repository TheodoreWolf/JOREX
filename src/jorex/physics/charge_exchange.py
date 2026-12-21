"""Kinetic neutral charge exchange in JOREK's Model 600 particle coupling.

These local operations take an interpolated ADAS CCD coefficient and explicit
random draws. The diffusive neutral fluid has no charge-exchange coefficient.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.fourier import synthesize
from . import projected
from .two_temperature import _AMU, _CHARGE, _MU_ZERO


class ChargeExchangeFeedback(NamedTuple):
    """Model 600 auxiliary momentum and energy sources in JOREK units."""

    momentum: jax.Array
    energy: jax.Array

    def validate(self):
        """Validate mesh coefficients when used as prescribed feedback."""
        projected.validate(self, "charge exchange")

    def check_shape(self, nodes, harmonics):
        projected.check_shape(self, "charge exchange", nodes, harmonics)

    def _sample(self, vertex, h, n_tor, n_plane, n_period, modes):
        if vertex is None:
            self.check_shape(4, n_tor)
        slots = jnp.stack([h[:, 0] @ projected.coefficients(f, vertex, n_tor) for f in self])
        return ChargeExchangeFeedback(*synthesize(slots, n_plane, n_period, modes=modes))

    def pressure(self, vpar, gamma):
        """Ion or shared pressure source after projection onto the fluid mesh."""
        return self.energy - (gamma - 1.0) * vpar * self.momentum


class ChargeExchangeEvent(NamedTuple):
    """Post-collision velocity and transfers to the plasma before projection."""

    velocity: jax.Array
    probability: jax.Array
    exchanged: jax.Array
    momentum: jax.Array
    energy: jax.Array

    def projection_weights(self, *, central_density, central_mass, fluid_dt):
        """Normalize the particle's two loads for the feedback projection.

        central_density and central_mass are the namelist values. fluid_dt
        is the full fluid step in seconds, even when particles are subcycled.
        Multiply by the spatial and Fourier basis before accumulating.
        """
        rho = central_density * 1.0e20 * central_mass * _AMU
        time = jnp.sqrt(_MU_ZERO * rho)
        # evolve_ncs_ics uses M_norm = rho / time and E_norm = 1.5 / mu0.
        scale = time / fluid_dt
        return ChargeExchangeFeedback(
            self.momentum * scale / (rho / time), self.energy * scale / (1.5 / _MU_ZERO)
        )


def kinetic_charge_exchange(
    velocity,
    flow,
    magnetic_field,
    uniforms,
    *,
    weight,
    mass,
    ccd,
    dt,
    raw_density,
    raw_te_ev,
    raw_ti_ev=None,
    electron_density=None,
    thermal_ev=None,
):
    """Sample one NCS particle substep and return its signed plasma feedback.

    Velocities are in m/s, B in tesla, mass in atomic mass units and weight
    is the number of neutrals left after ionization. Pass CCD(q+1) in m³/s,
    dt in seconds and the first five uniform draws from JOREK's cx_ran.
    Use jax.vmap over particles. Each velocity and field is a three-vector.

    Raw density (m⁻³) and species temperatures (eV) set the ADAS cutoffs.
    Omit raw_ti_ev for shared temperature, passing the electron half as
    raw_te_ev. Supply corrected electron density and thermal energy (Ti or
    shared Te in eV) when they differ from the raw values.
    """
    old = jnp.asarray(velocity, dtype=jnp.float64)
    flow = jnp.asarray(flow, dtype=jnp.float64)
    field = jnp.asarray(magnetic_field, dtype=jnp.float64)
    draws = jnp.asarray(uniforms, dtype=jnp.float64)
    if old.shape != (3,) or flow.shape != (3,) or field.shape != (3,):
        raise ValueError("velocity, flow and magnetic_field must be three-vectors")
    if draws.ndim != 1 or draws.size < 5:
        raise ValueError("Charge exchange requires at least five uniform draws")
    ti = raw_te_ev if raw_ti_ev is None else raw_ti_ev
    ne = raw_density if electron_density is None else electron_density
    thermal = ti if thermal_ev is None else thermal_ev
    active = (weight > 0) & (raw_density > 1.0e14) & (raw_te_ev > 1.0) & (ti > 1.0)
    probability = -jnp.expm1(-jnp.where(active, ccd * ne * dt, 0.0))
    exchanged = active & (draws[0] <= probability)

    # boxmueller_transform(cx_ran(2:5)) returns four normals. JOREK
    # discards the first and uses ran_norm(2:4) in (R, Z, phi) order.
    radii = jnp.sqrt(-2.0 * jnp.log(jnp.maximum(draws[1:5:2], 1.0e-200)))
    angles = 2.0 * jnp.pi * draws[2:5:2]
    normal = jnp.array(
        [
            radii[0] * jnp.sin(angles[0]),
            radii[1] * jnp.cos(angles[1]),
            radii[1] * jnp.sin(angles[1]),
        ]
    )
    m = mass * _AMU
    sigma = jnp.sqrt(jnp.where(active, thermal, 1.0) * _CHARGE / m)
    new = jnp.where(exchanged, flow + sigma * normal, old)
    # The parallel test uses B itself. Charge exchange transfers no mass
    # and supplies no direct electron heating in a two-temperature build.
    momentum = weight * m * jnp.dot(field, old - new)
    energy = 0.5 * weight * m * (jnp.dot(old, old) - jnp.dot(new, new))
    return ChargeExchangeEvent(new, probability, exchanged, momentum, energy)
