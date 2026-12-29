"""Host split step for Model 600 with full-orbit runaway pressure coupling."""

import math
from dataclasses import replace
from functools import cached_property
from typing import NamedTuple

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..core.elements import gauss4
from ..core.layout import check_bool, check_real
from ..core.ordered_inputs import _quadrature
from ..core.restart import Restart, load_restart
from ..io.checkpoint import _validate, _write_state
from ..models.model199 import ReducedMHD
from ..physics.kinetic_runaways import RunawayParticles, evolve
from ..physics.runaways import RunawayMoments
from ..physics.two_temperature import _AMU, _MU_ZERO
from ..solvers.linear import Solve
from .timestep import advance


class RunawayStep(NamedTuple):
    """Advanced plasma, particles, projected moments, substep count and solve."""

    plasma: Restart
    particles: RunawayParticles
    moments: RunawayMoments
    substeps: int
    solve: Solve


def _projection(state, f0, perp, hyper, parallel):
    """Factor the REP mass and smoothing operators on the initial mesh."""
    size = state.size.reshape(-1, 1, 16)
    h, hs, ht, hst, hss, htt = _quadrature()[1][:, None] * size
    xy = state.x[state.vertex].reshape(-1, 16, 2)
    r = (h @ xy)[..., 0]
    rs, zs = np.moveaxis(hs @ xy, -1, 0)
    rt, zt = np.moveaxis(ht @ xy, -1, 0)
    jac = rs * zt - rt * zs
    if not np.all((jac > 0) & (r > 0)):
        raise ValueError("Expected positive Jacobian and radius at projection points")
    w = np.asarray(gauss4()[1])
    volume = (r * jac * np.outer(w, w).ravel())[..., None]
    dr = (zt[..., None] * hs - zs[..., None] * ht) / jac[..., None]
    dz = (rs[..., None] * ht - rt[..., None] * hs) / jac[..., None]

    def gram(a):
        return a.conj().swapaxes(-1, -2) @ (volume * a)

    base = gram(h)
    if perp:
        base += perp * (gram(dr) + gram(dz))
    if hyper:
        # Invert the Hessian chain rule before taking its cylindrical trace.
        def second(d):
            xy2 = d @ xy
            return d - xy2[..., :1] * dr - xy2[..., 1:] * dz

        laplacian = (
            (rt**2 + zt**2)[..., None] * second(hss)
            - 2 * (rs * rt + zs * zt)[..., None] * second(hst)
            + (rs**2 + zs**2)[..., None] * second(htt)
        ) / jac[..., None] ** 2 + dr / r[..., None]
        base += hyper * gram(laplacian)

    ids = state.index[state.vertex].reshape(-1, 16)
    rows, cols = np.broadcast_arrays(ids[..., None], ids[:, None, :])

    def factor(local):
        matrix = coo_matrix((local.ravel(), (rows.ravel(), cols.ravel()))).tocsc()
        # Inactive axis derivatives have identically zero test functions.
        diagonal = matrix.diagonal()
        matrix.setdiag(np.where(diagonal == 0, 1.0, diagonal))
        return splu(matrix).solve

    if not parallel:
        solve = factor(base)
    else:
        # JOREK builds this once, using the mean flux before the first push.
        psi = state.values[state.vertex, 0, :, 0].reshape(-1, 16, 1)
        psi_r, psi_z = dr @ psi, dz @ psi
        b_norm_r = np.sqrt(f0**2 + psi_r**2 + psi_z**2)
        along = (psi_z * dr - psi_r * dz) / b_norm_r
        toroidal = f0 * h / (b_norm_r * r[..., None])
        solve = factor(base + parallel * gram(along))
        # Store each pair as cosine + i sine. Its derivative is -i n times the pair.
        pairs = [
            factor(base + parallel * gram(along - 1j * k * toroidal))
            for k in state.mode_numbers[1:]
        ]

    def project(rhs):
        # Each marker weight counts the entire torus. Fourier norms are 2π and π.
        if not parallel:
            coeff = solve(rhs.reshape(len(rhs), -1)).reshape(rhs.shape) / np.pi
            coeff[:, 0] *= 0.5
        else:
            coeff = np.empty_like(rhs)
            coeff[:, 0] = solve(rhs[:, 0]) / (2 * np.pi)
            for i, solve_pair in enumerate(pairs):
                j = 2 * i + 1
                z = solve_pair(rhs[:, j] + 1j * rhs[:, j + 1]) / np.pi
                coeff[:, j], coeff[:, j + 1] = z.real, z.imag
        moments = RunawayMoments(*coeff[state.index].transpose(3, 0, 2, 1))
        moments.validate()
        return moments

    return project


class _ParticleMesh:
    """Fixed mesh, time normalization and shared electron projection."""

    def __init__(
        self,
        state: Restart,
        *,
        physics: ReducedMHD,
        tstep_particles=1e-12,
        filter_perp=0.0,
        filter_hyper=1e-10,
        filter_par=0.0,
    ):
        if state.model != 600 or not isinstance(physics, ReducedMHD) or physics.model != 600:
            raise ValueError("Particle tracking requires Model 600")
        if state.layout != physics.layout or state.neutrals:
            raise ValueError("Expected matching Model 600 layouts without fluid neutrals")
        if physics.linear_run:
            raise ValueError("Kinetic particle tracking is incompatible with linear_run")
        if state.refinement is not None and state.refinement.hanging:
            raise ValueError("Runaway projection requires a mesh without hanging nodes")
        if physics.runaways is not None:
            raise ValueError("Remove prescribed RunawayMoments before kinetic tracking")
        if not np.isfinite(physics.f0) or physics.f0 == 0:
            raise ValueError("Expected a finite nonzero f0")
        _validate(state)
        self._controls = {
            "tstep_particles": tstep_particles,
            "filter_perp": filter_perp,
            "filter_hyper": filter_hyper,
            "filter_par": filter_par,
        }
        for name, value in self._controls.items():
            check_real(value, name, nonnegative=True, positive=name == "tstep_particles")
        self._initial = state
        self.physics = physics
        norm = physics.two_temperature or physics.modular
        self._t_norm = math.sqrt(
            _MU_ZERO * (norm.central_mass * _AMU * (norm.central_density * 1e20))
        )

    @cached_property
    def _project(self):
        # Passive guiding centers and neutral-only runs never factor the REP operator.
        return _projection(
            self._initial,
            self.physics.f0,
            self._controls["filter_perp"],
            self._controls["filter_hyper"],
            self._controls["filter_par"],
        )

    def _check_state(self, state):
        _validate(state)
        initial = self._initial
        if (
            state.layout != initial.layout
            or state.mode_numbers != initial.mode_numbers
            or state.n_period != initial.n_period
            or any(
                not np.array_equal(getattr(state, name), getattr(initial, name))
                for name in ("x", "size", "vertex", "index")
            )
        ):
            raise ValueError("Tracker requires the original mesh, spectrum and layout")

    def _interval(self, state, tstep):
        dt = state.tstep if tstep is None else tstep
        check_real(dt, "timestep", positive=True)
        return dt * self._t_norm

    def _count(self, duration, particle_dt):
        ratio = duration / particle_dt
        if not 0 < ratio < 2**63:
            raise ValueError("Expected a finite positive particle substep count in int64 range")
        return math.ceil(ratio)


class RunawayTracker(_ParticleMesh):
    """One relativistic REP group on a fixed Model 600 mesh.

    Supply the fluid physics without prescribed runaway moments. tstep_particles
    is an upper bound in seconds. Each smoothing coefficient applies to the mean
    and all Fourier pairs. Reuse the tracker to keep the initial projection.
    """

    def _check(self, state, particles):
        if not isinstance(particles, RunawayParticles):
            raise TypeError("Expected RunawayParticles")
        self._check_state(state)

    def track(self, state, particles, *, tstep=None):
        """Return the new particles, interval-averaged RunawayMoments and substep count."""
        self._check(state, particles)
        duration = self._interval(state, tstep)
        count = self._count(duration, self._controls["tstep_particles"])
        updated, rhs = evolve(state, particles, self.physics, self._t_norm, duration, count)
        return updated, self._project(rhs), count

    def advance(self, state, particles, *, tstep=None, feedback=True, **options) -> RunawayStep:
        """Track then advance the plasma. Forward other options to jorex.advance.

        With feedback=False markers still evolve and moments are returned, but
        the plasma solves the uncoupled equations. Neither input is mutated.
        """
        check_bool(feedback, "feedback")
        updated, moments, count = self.track(state, particles, tstep=tstep)
        physics = replace(self.physics, runaways=moments) if feedback else self.physics
        plasma, solve = advance(state, physics=physics, tstep=tstep, **options)
        return RunawayStep(plasma, updated, moments, count, solve)

    def write_checkpoint(self, path, state, particles):
        """Exclusively create a combined compact JOREX checkpoint."""
        self._check(state, particles)
        with h5py.File(path, "x") as file:
            _write_state(file, state, compact=True)
            group = file.create_group("runaways")
            group.attrs.update(
                self._controls, mass=particles.mass, f0=self.physics.f0, t_norm=self._t_norm
            )
            for name in ("x", "p", "weight", "active"):
                group[name] = getattr(particles, name)
            group["projection_psi"] = self._initial.values[:, 0, :, 0]

    @classmethod
    def from_checkpoint(cls, path, *, physics):
        """Return tracker, plasma and particles. Supply the same base fluid physics."""
        state = load_restart(path, allow_particles=True)
        with h5py.File(path, "r") as file:
            if "runaways" not in file:
                raise ValueError("Expected a runaway checkpoint")
            group = file["runaways"]
            attrs = group.attrs
            particles = RunawayParticles(
                *(group[name][:] for name in ("x", "p", "weight", "active")),
                mass=float(attrs["mass"]),
            )
            values = state.values.copy()
            values[:, 0, :, 0] = group["projection_psi"][:]
            tracker = cls(
                replace(state, values=values),
                physics=physics,
                **{
                    k: float(attrs[k])
                    for k in ("tstep_particles", "filter_perp", "filter_hyper", "filter_par")
                },
            )
            if tracker._t_norm != attrs["t_norm"] or physics.f0 != attrs["f0"]:
                raise ValueError("Runaway checkpoint uses a different time normalization or f0")
        return tracker, state, particles
