"""Host split step and checkpoint I/O for Model 600 kinetic neutrals."""

from dataclasses import replace

import h5py
import numpy as np

from ..core.restart import load_restart
from ..io.checkpoint import write_checkpoint
from ..physics.kinetic_neutrals import NeutralParticles, NeutralStep, evolve_neutrals
from .timestep import advance

__all__ = [
    "NeutralParticles",
    "NeutralStep",
    "advance_kinetic_neutrals",
    "evolve_neutrals",
    "load_kinetic_checkpoint",
    "write_kinetic_checkpoint",
]


def advance_kinetic_neutrals(
    state,
    particles,
    *,
    physics,
    ccd,
    particle_dt=None,
    tstep=None,
    uniforms=None,
    filter_hyper=1e-10,
    **solve_options,
):
    """Return (updated plasma, Solve, NeutralStep) without mutating the inputs."""
    step = evolve_neutrals(
        state,
        particles,
        physics=physics,
        ccd=ccd,
        particle_dt=particle_dt,
        tstep=tstep,
        uniforms=uniforms,
        filter_hyper=filter_hyper,
    )
    coupled = replace(physics, charge_exchange=step.feedback)
    updated, solve = advance(state, physics=coupled, tstep=tstep, **solve_options)
    return updated, solve, step


def write_kinetic_checkpoint(path, state, particles):
    """Exclusively create a JOREX plasma checkpoint with synchronized markers."""
    if state.model != 600 or state.neutrals or state.impurities:
        raise ValueError(
            "Kinetic checkpoints require Model 600 without fluid neutrals or impurities"
        )
    write_checkpoint(path, state)
    with h5py.File(path, "r+") as file:
        group = file.create_group("kinetic_neutrals")
        group.attrs["mass"] = particles.mass
        group.attrs["rng_state"] = np.uint64(particles.rng_state)
        for name in ("position", "velocity", "weight", "active"):
            group[name] = getattr(particles, name)


def load_kinetic_checkpoint(path):
    """Return the plasma and neutral markers at a fluid step boundary."""
    state = load_restart(path, allow_particles=True)
    with h5py.File(path, "r") as file:
        if (
            state.model != 600
            or state.neutrals
            or state.impurities
            or "kinetic_neutrals" not in file
        ):
            raise ValueError("Expected a Model 600 kinetic checkpoint")
        group = file["kinetic_neutrals"]
        particles = NeutralParticles(
            group["position"][:],
            group["velocity"][:],
            group["weight"][:],
            mass=group.attrs["mass"],
            active=group["active"][:],
            rng_state=group.attrs["rng_state"],
        )
    return state, particles
