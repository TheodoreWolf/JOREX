"""Model 600 split step for independent particle groups on one frozen plasma."""

from collections.abc import Mapping
from dataclasses import replace
from typing import NamedTuple

import h5py
import numpy as np

from ..core.layout import check_bool, check_real
from ..core.restart import load_restart
from ..io.checkpoint import _write_state
from ..physics.charge_exchange import ChargeExchangeFeedback
from ..physics.guiding_centers import GuidingCenters
from ..physics.guiding_centers import evolve as evolve_centers
from ..physics.kinetic_neutrals import NeutralParticles, NeutralStep, evolve_neutrals
from ..physics.kinetic_runaways import RunawayParticles
from ..physics.kinetic_runaways import evolve as evolve_runaways
from ..physics.runaways import RunawayMoments
from .runaways import _ParticleMesh
from .timestep import advance

_Group = GuidingCenters | RunawayParticles | NeutralParticles


class ParticleStep(NamedTuple):
    """Synchronized marker states, substep counts and time-averaged feedback."""

    groups: dict[str, _Group]
    substeps: dict[str, int]
    moments: RunawayMoments | None
    charge_exchange: ChargeExchangeFeedback | None
    neutrals: dict[str, NeutralStep]


def _check_groups(groups):
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("Supply a nonempty mapping of names to particle groups")
    for name, group in groups.items():
        if (
            not isinstance(name, str)
            or not name
            or name in (".", "..")
            or "/" in name
            or "\0" in name
        ):
            raise ValueError("Expected a nonempty particle group name without path separators")
        if not isinstance(group, _Group):
            raise TypeError(f"Unsupported particle group {name}")


class ParticleTracker(_ParticleMesh):
    """Track named full-orbit electrons, guiding centers and neutral groups.

    Each group advances over the same fluid interval with an independent
    substep limit. The initial magnetic field determines the REP smoother.
    """

    def track(self, state, groups, *, tstep=None, particle_dt=None, ccd=None):
        """Advance all markers in the supplied state without a fluid solve.

        particle_dt maps group names to maximum substeps in seconds. Omitted
        limits use the tracker's tstep_particles. ccd maps neutral group
        names to a CCD coefficient or callable. Omitted groups free stream.
        """
        self._check_state(state)
        _check_groups(groups)
        duration = self._interval(state, tstep)
        limits = {} if particle_dt is None else particle_dt
        rates = {} if ccd is None else ccd
        if not isinstance(limits, Mapping) or not limits.keys() <= groups.keys():
            raise ValueError("Expected particle_dt limits keyed by group name")
        if not isinstance(rates, Mapping) or any(
            not isinstance(groups.get(name), NeutralParticles) for name in rates
        ):
            raise ValueError("Expected CCD rates keyed by neutral group name")
        updated, counts, neutrals = {}, {}, {}
        total = cx = None
        for name, group in groups.items():
            limit = limits.get(name, self._controls["tstep_particles"])
            check_real(limit, "particle_dt", positive=True)
            counts[name] = self._count(duration, limit)
            if isinstance(group, NeutralParticles):
                step = evolve_neutrals(
                    state,
                    group,
                    physics=self.physics,
                    tstep=tstep,
                    particle_dt=limit,
                    ccd=rates.get(name),
                    filter_hyper=self._controls["filter_hyper"],
                )
                updated[name] = step.particles
                counts[name] = step.substeps
                neutrals[name] = step
                if rates.get(name) is not None:
                    if cx is None:
                        cx = step.feedback
                    else:
                        cx = ChargeExchangeFeedback(
                            cx.momentum + step.feedback.momentum, cx.energy + step.feedback.energy
                        )
                continue
            evolve = evolve_runaways if isinstance(group, RunawayParticles) else evolve_centers
            updated[name], rhs = evolve(
                state, group, self.physics, self._t_norm, duration, counts[name]
            )
            if rhs is not None:
                total = rhs if total is None else total + rhs
        moments = None if total is None else self._project(total)
        return ParticleStep(updated, counts, moments, cx, neutrals)

    def advance(
        self, state, groups, *, tstep=None, particle_dt=None, ccd=None, feedback=True, **options
    ):
        """Return (plasma, solve, ParticleStep) after exactly one fluid advance.

        feedback=False leaves the marker pushes and their projections enabled.
        """
        check_bool(feedback, "feedback")
        step = self.track(state, groups, tstep=tstep, particle_dt=particle_dt, ccd=ccd)
        physics = self.physics
        if feedback:
            if step.moments is not None:
                physics = replace(physics, runaways=step.moments)
            if step.charge_exchange is not None:
                physics = replace(physics, charge_exchange=step.charge_exchange)
        plasma, solve = advance(state, physics=physics, tstep=tstep, **options)
        return plasma, solve, step

    def write_checkpoint(self, path, state, groups):
        """Create a compact checkpoint at a fluid step boundary, including RNG states."""
        self._check_state(state)
        _check_groups(groups)
        with h5py.File(path, "x") as file:
            _write_state(file, state, compact=True)
            root = file.create_group("particle_groups", track_order=True)
            root.attrs.update(self._controls, f0=self.physics.f0, t_norm=self._t_norm)
            root["projection_psi"] = self._initial.values[:, 0, :, 0]
            markers = root.create_group("markers", track_order=True)
            for name, group in groups.items():
                out = markers.create_group(name)
                out.attrs.update(kind=type(group).__name__, mass=group.mass)
                if isinstance(group, GuidingCenters):
                    out.attrs.update(
                        charge=group.charge,
                        radiation=group.radiation,
                        collisions=group.collisions,
                        rep=group.rep,
                    )
                if not isinstance(group, RunawayParticles):
                    out.attrs["rng_state"] = np.uint64(group.rng_state)
                coords = (
                    ("position", "velocity") if isinstance(group, NeutralParticles) else ("x", "p")
                )
                for key in (*coords, "weight", "active"):
                    out[key] = getattr(group, key)

    @classmethod
    def from_checkpoint(cls, path, *, physics):
        """Return the tracker, synchronized plasma and groups. Resupply per-call controls."""
        state = load_restart(path, allow_particles=True)
        with h5py.File(path, "r") as file:
            if "particle_groups" not in file:
                raise ValueError("Expected a particle group checkpoint")
            root = file["particle_groups"]
            groups = {}
            for name, saved in root["markers"].items():
                attrs = saved.attrs
                args = {
                    "mass": float(attrs["mass"]),
                    "weight": saved["weight"][:],
                    "active": saved["active"][:],
                }
                if attrs["kind"] == "NeutralParticles":
                    group = NeutralParticles(
                        saved["position"][:],
                        saved["velocity"][:],
                        rng_state=attrs["rng_state"],
                        **args,
                    )
                elif attrs["kind"] == "RunawayParticles":
                    group = RunawayParticles(saved["x"][:], saved["p"][:], **args)
                elif attrs["kind"] == "GuidingCenters":
                    group = GuidingCenters(
                        saved["x"][:],
                        saved["p"][:],
                        charge=int(attrs["charge"]),
                        rng_state=attrs["rng_state"],
                        radiation=bool(attrs["radiation"]),
                        collisions=bool(attrs["collisions"]),
                        rep=bool(attrs["rep"]),
                        **args,
                    )
                else:
                    raise ValueError(f"Unknown particle group type for {name}")
                groups[name] = group
            _check_groups(groups)
            values = state.values.copy()
            values[:, 0, :, 0] = root["projection_psi"][:]
            tracker = cls(
                replace(state, values=values),
                physics=physics,
                **{
                    k: float(root.attrs[k])
                    for k in ("tstep_particles", "filter_perp", "filter_hyper", "filter_par")
                },
            )
            if tracker._t_norm != root.attrs["t_norm"] or physics.f0 != root.attrs["f0"]:
                raise ValueError("Particle checkpoint uses a different normalization or f0")
        return tracker, state, groups
