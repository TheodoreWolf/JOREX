"""Host Grad–Shafranov initialization for Model 199 with a STARWALL limiter."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from scipy.sparse import coo_matrix

from ..core.flux import _flux_locations, limiter_edges
from ..core.mesh import CubicMesh, _count
from ..io.starwall import StarwallResponse
from ..models.model199 import ReducedMHD
from ..physics.two_temperature import _MU_ZERO
from ..stepping.vacuum import FreeBoundary, VacuumState, _interface
from .initialization import (
    Equilibrium,
    _check_iteration,
    _Elements,
    _factor,
    _nodal_current,
    initial_state,
    solve_equilibrium,
)


@dataclass(frozen=True)
class CurrentFeedback:
    """JOREK Picard current control in integral_current's positive ampere convention."""

    reference: float
    proportional: float = 0.2
    integral: float = 0.01
    interval: int = 2

    def __post_init__(self):
        _count(self.interval, "feedback interval", 1)
        for value in (self.reference, self.proportional, self.integral):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError("Expected finite current feedback parameters")
        if self.reference <= 0 or self.proportional <= 0 or self.integral < 0:
            raise ValueError(
                "Expected positive target and proportional gain, nonnegative integral gain"
            )


@dataclass(frozen=True, eq=False)
class FreeBoundaryStart:
    """Converged equilibrium, initialized wall and consistent Model 199 coefficients."""

    equilibrium: Equilibrium
    state: VacuumState
    physics: ReducedMHD
    integrated_current: float
    current_factor: float


def _coupling(plasma, drive):
    """Mean-only static response in global scalar degree order."""
    response = drive.response
    (nodes, slots, degrees), mass = _interface(plasma, response)
    mean = np.flatnonzero(slots == 0)
    trace = plasma.index[nodes[mean], degrees[mean]]
    # vacuum_equil integrates once around the contour. The evolution mass
    # includes the toroidal plane sum, which does not enter the GS solve.
    mass = mass[mean][:, mean] / plasma.n_plane
    ee = response.ee[np.ix_(mean, mean)]
    if not np.any(ee[:, ::2].sum(axis=1)):
        raise ValueError("The mean STARWALL response leaves a constant flux undetermined")
    wall = response.pf_to_wall @ (_MU_ZERO * drive.currents_at(0.0))
    rhs = mass @ (response.ey[mean] @ wall)
    block = mass @ ee
    rows, cols = np.broadcast_arrays(trace[:, None], trace[None, :])
    n = int(plasma.index.max()) + 1
    vacuum = coo_matrix((block.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))
    return vacuum.tocsc(), trace, rhs, wall


def _scale_profiles(profiles, factor):
    # equilibrium.f90 scales the four endpoint values. In particular, the
    # additive FF_coef(6) perturbation is independent of this factor.
    def scale(p):
        return replace(p, core=p.core * factor, edge=p.edge * factor)

    return replace(
        profiles, ffprime=scale(profiles.ffprime), temperature=scale(profiles.temperature)
    )


def _solve(fixed, plasma, drive, feedback, tolerance, max_iterations, relaxation, psi_offset):
    mesh = fixed.mesh
    fe = _Elements(mesh)
    weight = fe.area / fe.r
    vacuum, trace, coil_load, wall = _coupling(plasma, drive)
    # JOREK forms -K + M EE for the perturbation. Change the sign of the
    # whole system to use the same positive stiffness as solve_equilibrium.
    operator = fe.stiffness(weight) - vacuum
    solve, free = _factor(operator)
    if not free[trace].all():
        raise ValueError("Inactive degree on the free-boundary trace")
    psi = np.empty(fe.n)
    psi[mesh.index] = fixed.psi
    # Work throughout in the physical gauge. JOREK subtracts psi_offset_freeb
    # only at the EE input and on output, so the zero cap moves with the seed.
    psi[np.unique(mesh.index[:, 0])] -= psi_offset
    rz = mesh.x[mesh.vertex] * mesh.size[..., None]
    edges = limiter_edges(mesh)
    profiles = fixed.profiles
    factor, accumulated = 1.0, 0.0
    for iteration in range(1, max_iterations + 1):
        local = psi[fe.nodes].reshape(mesh.size.shape) * mesh.size
        axis, _, _, contact, _, _ = np.asarray(_flux_locations(local, rz, edges))
        boundary = min(contact, -psi_offset)
        width = boundary - axis
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Expected a magnetic axis below the free-boundary limiter flux")
        normalized = (fe.value @ psi - axis) / width
        current = profiles.current(fe.r, normalized, width, xp=np)
        total = float(weight @ current / _MU_ZERO)
        control_error = 0.0
        if feedback is not None:
            error = (total - feedback.reference) / feedback.reference
            accumulated += error
            change = feedback.proportional * error + feedback.integral * accumulated
            control_error = max(abs(error), abs(change))
            if iteration % feedback.interval == 0:
                factor *= 1.0 - change
                if not np.isfinite(factor) or factor <= 0:
                    raise RuntimeError("Current feedback produced an invalid profile factor")
                profiles = _scale_profiles(fixed.profiles, factor)
                current = profiles.current(fe.r, normalized, width, xp=np)
                total = float(weight @ current / _MU_ZERO)
                control_error = max(control_error, abs(total / feedback.reference - 1.0))

        load = fe.value.T @ (weight * current)
        scale = np.linalg.norm(load[free])
        residual = operator @ psi + load
        residual[trace] -= coil_load
        if not (np.isfinite(scale) and scale > 0 and np.isfinite(residual).all()):
            raise ValueError(
                "Expected finite free-boundary loads and a nonzero plasma current drive"
            )
        relative = np.linalg.norm(residual[free]) / scale
        if max(relative, control_error) < tolerance:
            if contact > boundary:
                raise ValueError("The flux cap is active. Decrease psi_offset for limiter contact")
            nodal = psi[mesh.index]
            eq = Equilibrium(
                mesh,
                profiles,
                nodal,
                _nodal_current(mesh, profiles, nodal, axis, boundary),
                float(axis),
                iteration,
                float(relative),
                float(boundary),
            )
            return eq, wall, total, factor
        psi -= relaxation * solve(residual)
    raise RuntimeError(
        f"Free-boundary Grad-Shafranov failed after {max_iterations} iterations, "
        f"residual {relative:.3e}, feedback error {control_error:.3e}"
    )


def initialize_free_boundary(
    mesh: CubicMesh,
    physics: ReducedMHD,
    drive: FreeBoundary,
    *,
    tstep,
    n_tor=None,
    n_plane=None,
    n_period=1,
    modes=None,
    amplitudes=None,
    seeds=None,
    random_seed=None,
    tolerance=1.0e-10,
    max_iterations=900,
    relaxation=0.5,
    psi_offset=0.0,
    feedback: CurrentFeedback | None = None,
) -> FreeBoundaryStart:
    """Solve a static limiter equilibrium and initialize resistive STARWALL evolution.

    Supply explicit equilibrium profiles on the Model 199 physics. They set
    F0 and the temperature scales in the returned physics. Start with fixed
    boundary force balance, then release both trace degrees and iterate with
    the PF source at time zero. relaxation = 1 - amix_freeb. Pass the returned
    state and physics to drive.advance, including after feedback.
    """
    if not isinstance(physics, ReducedMHD) or physics.model != 199 or physics.linear_run:
        raise ValueError("Expected Model 199 physics with an evolving mean")
    if not isinstance(drive, FreeBoundary) or not isinstance(drive.response, StarwallResponse):
        raise TypeError("Expected a STARWALL FreeBoundary drive")
    if (
        isinstance(tstep, bool)
        or not isinstance(tstep, Real)
        or not np.isfinite(tstep)
        or tstep <= 0
    ):
        raise ValueError("Expected a positive finite timestep")
    if (
        isinstance(psi_offset, bool)
        or not isinstance(psi_offset, Real)
        or not np.isfinite(psi_offset)
    ):
        raise ValueError("Expected finite psi_offset")
    if mesh.regions is not None or np.any(mesh.boundary == 3):
        raise ValueError("Expected a smooth limiter without corners or diverted regions")
    profiles = physics.equilibrium
    if profiles is None or profiles.electron_temperature is not None:
        raise ValueError("Expected single-temperature equilibrium profiles")
    if feedback is not None:
        if not isinstance(feedback, CurrentFeedback):
            raise TypeError("Expected CurrentFeedback parameters")
        if profiles.fprofile or profiles.ffprime.table or profiles.temperature.table:
            raise ValueError("Current feedback requires analytical FF' and temperature profiles")
    _check_iteration(mesh, "picard", tolerance, max_iterations, relaxation)
    fixed = solve_equilibrium(mesh, profiles)
    spectrum = {
        "tstep": tstep,
        "n_tor": n_tor,
        "n_plane": n_plane,
        "n_period": n_period,
        "modes": modes,
    }
    plasma = initial_state(fixed, **spectrum, seeds={})
    eq, wall, total, factor = _solve(
        fixed, plasma, drive, feedback, tolerance, max_iterations, relaxation, psi_offset
    )
    plasma = initial_state(
        eq, **spectrum, amplitudes=amplitudes, seeds=seeds, random_seed=random_seed
    )
    # initial_conditions.f90 clears the history before each w -> u Poisson
    # solve. Only the last slot retains old u minus the projected value.
    if plasma.n_tor > 1 and (seeds is None or "u" not in seeds):
        plasma.deltas[:, -1, :, 1] = -plasma.values[:, -1, :, 1]
    # Keep the same profile-derived scales as setup.namelist._physics.
    physics = replace(
        physics,
        equilibrium=eq.profiles,
        f0=eq.profiles.f0,
        t_0=eq.profiles.t0,
        t_1=eq.profiles.t1,
        ff_coef=eq.profiles.ffprime.core,
        t_slope=eq.profiles.temperature.coefficients[0],
    )
    return FreeBoundaryStart(eq, drive.initialize(plasma, wall_curr=wall), physics, total, factor)
