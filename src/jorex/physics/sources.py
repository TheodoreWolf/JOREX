"""Shared normalized-flux heat and particle sources for reduced and full MHD."""

import math

import jax
import jax.numpy as jnp


def validate_gaussians(*groups):
    for peaks in groups:
        if not isinstance(peaks, tuple) or len(peaks) > 5:
            raise ValueError("Specify up to five Gaussian sources as a tuple")
        for peak in peaks:
            if not isinstance(peak, tuple) or len(peak) != 3:
                raise ValueError("Expected (amplitude, normalized flux, positive width)")
            if any(
                not isinstance(v, (jax.Array, jax.core.Tracer))
                and (not math.isfinite(v) or (i == 2 and v <= 0))
                for i, v in enumerate(peak)
            ):
                raise ValueError("Expected (amplitude, normalized flux, positive width)")


def _gaussians(psi_norm, peaks):
    if not peaks:
        return 0.0
    amp, center, width = jnp.asarray(peaks, dtype=jnp.float64).T
    x = jnp.asarray(psi_norm, dtype=jnp.float64)[..., None]
    return jnp.sum(amp * jnp.exp(-((x - center) ** 2) / width**2), axis=-1)


def heat_source(psi_norm, amplitude, center, width, peaks):
    hot = 0.5 - 0.5 * jnp.tanh((psi_norm - center) / width)
    return amplitude * hot + _gaussians(psi_norm, peaks)


def sources(psi_norm, physics):
    """Evaluate the core, edge and Gaussian terms of mod_sources.f90."""
    core = 0.5 - 0.5 * jnp.tanh((psi_norm - physics.particle_center) / physics.particle_width)
    edge = 0.5 + 0.5 * jnp.tanh((psi_norm - physics.edge_center) / physics.edge_width)
    particles = (
        physics.particles * core
        + physics.edge_particles * edge
        + _gaussians(psi_norm, physics.particle_gaussians)
    )
    heat = heat_source(
        psi_norm, physics.heat, physics.heat_center, physics.heat_width, physics.heat_gaussians
    )
    return particles, heat
