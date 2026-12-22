"""Host-side Model 600 kinetic neutrals with charge exchange only.

Particles carry SI velocities, weights in atoms and angles in radians. The
fluid state and projected auxiliary fields use normalized JOREK units.
"""

import math
from dataclasses import InitVar, dataclass, replace
from numbers import Integral

import h5py
import jax
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..core.elements import gauss4
from ..core.layout import check_real
from ..core.ordered_inputs import _basis, _quadrature
from ..core.restart import load_restart
from ..diagnostics.field_lines import (
    _angles,
    _cross,
    _geometry,
    _locate,
    _neighbours,
    _sample,
    _validate,
)
from ..io.checkpoint import write_checkpoint
from ..stepping.timestep import advance
from .charge_exchange import ChargeExchangeFeedback, kinetic_charge_exchange
from .transport import corr_neg_temp
from .two_temperature import _AMU, _CHARGE, _MU_ZERO


def _next_state(state):
    # PCG XSH RR 64/32, JOREK stream 1 (increment 2*1+1).
    return (6364136223846793005 * state + 3) % (1 << 64)


def _draw(state, count):
    """Consume eight PCG32 draws per eligible marker, as in evolve_ncs_ics."""
    out = np.empty(8 * count)
    for i in range(len(out)):
        bits = ((state ^ (state >> 18)) >> 27) & 0xFFFFFFFF
        rotation = state >> 59
        out[i] = ((bits >> rotation | bits << (32 - rotation)) & 0xFFFFFFFF) * 2.0**-32
        state = _next_state(state)
    return state, out.reshape(count, 8)


@dataclass(frozen=True)
class NeutralParticles:
    """One neutral isotope. Rows are (R, Z, phi), with speed components in m/s.

    A lost marker keeps its weight and final pushed coordinates for accounting.
    Seed the stream once. Subsequent steps use the returned rng_state.
    """

    position: np.ndarray
    velocity: np.ndarray
    weight: np.ndarray
    mass: float
    active: np.ndarray | None = None
    seed: InitVar[int] = 1
    rng_state: int | None = None

    def __post_init__(self, seed):
        check_real(self.mass, "neutral mass (amu)", positive=True)
        object.__setattr__(self, "mass", float(self.mass))
        w = np.asarray(self.weight, dtype=float)
        if w.ndim != 1 or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Expected a vector of finite nonnegative weights")
        object.__setattr__(self, "weight", w)
        for name in ("position", "velocity"):
            data = np.asarray(getattr(self, name), dtype=float)
            if data.shape != (len(w), 3) or not np.isfinite(data).all():
                raise ValueError(f"Expected finite {name} with shape ({len(w)}, 3)")
            object.__setattr__(self, name, data)
        if (self.position[:, 0] <= 0).any():
            raise ValueError("Expected positive major radii")
        active = np.ones(len(w), bool) if self.active is None else np.asarray(self.active)
        if active.dtype != bool or active.shape != w.shape:
            raise ValueError("Expected one boolean active flag per particle")
        object.__setattr__(self, "active", active)
        state = self.rng_state
        if state is None:
            if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 < seed < 2**31:
                raise ValueError("Expected a positive 32-bit seed")
            state = _next_state(3 + int(seed))
        if not isinstance(state, Integral) or isinstance(state, bool) or not 0 <= state < 2**64:
            raise ValueError("Invalid PCG32 state")
        object.__setattr__(self, "rng_state", int(state))


@dataclass(frozen=True)
class NeutralStep:
    """End state, projected rates, and per-marker transfers to the plasma.

    momentum is B dotted into the momentum transfer (T kg m/s). Energy is in J.
    """

    particles: NeutralParticles
    feedback: ChargeExchangeFeedback
    substeps: int
    fluid_dt: float
    exchanges: np.ndarray
    momentum: np.ndarray
    energy: np.ndarray


def _push(x, v, dt):
    """Neutral (q=0) cylindrical Boris drift and rotation into the new frame."""
    radial = x[:, 0] + dt * v[:, 0]
    toroidal = dt * v[:, 2]
    if np.any(radial <= 0):
        raise ValueError("Particle drift crosses the cylindrical axis, reduce particle_dt")
    radius = np.hypot(radial, toroidal)
    x[:, 0] = radius
    x[:, 1] += dt * v[:, 1]
    x[:, 2] += np.arcsin(toroidal / radius)
    v[:, 0], v[:, 2] = (
        (radial * v[:, 0] + toroidal * v[:, 2]) / radius,
        (radial * v[:, 2] - toroidal * v[:, 0]) / radius,
    )


def _relocate(geometry, neighbours, cells, local, target):
    """Walk the current cubic patch and its neighbours, stopping at open edges."""
    moving = np.arange(len(cells))
    for _ in range(16):
        if not len(moving):
            break
        point, ds, dt = np.einsum(
            "dqi,qif->dqf", _basis(*local[moving].T)[:3], geometry[cells[moving]]
        )
        dr, dz = (target[moving] - point).T
        unresolved = np.hypot(dr, dz) > 2e-13
        if not np.any(unresolved):
            return
        rs, zs = ds.T
        rt, zt = dt.T
        jac = rs * zt - rt * zs
        step = np.column_stack((zt * dr - rt * dz, rs * dz - zs * dr))
        step = np.divide(step, jac[:, None], out=np.zeros_like(step), where=jac[:, None] != 0)
        # Clip a Newton step to its first edge crossing. The new reference
        # coordinates there depend on the orientation of both patches.
        uv = local[moving]
        distance = np.where(step > 0, 1 - uv, uv)
        overshoot = np.abs(step) / np.maximum(distance, 1e-30)
        factor = overshoot.max(axis=1)
        local[moving] = np.clip(uv + step / np.maximum(1, factor[:, None]), 0, 1)
        for row in np.flatnonzero(unresolved & (factor > 1)):
            i = moving[row]
            dim = np.argmax(overshoot[row])
            # S crosses the left/right sides (3/1), T the bottom/top (0/2).
            face = ((3, 1), (0, 2))[dim][int(step[row, dim] > 0)]
            other, side = neighbours[cells[i], face]
            if other >= 0:
                local[i] = _cross(local[i], face, side)
            elif other == -2:
                # A collapsed polar edge has no unique neighbour.
                cell, uv = _locate(geometry, target[i : i + 1])
                other, local[i] = cell[0], uv[0]
            cells[i] = other
        moving = moving[(cells[moving] >= 0) & unresolved]
    if len(moving):
        # Large jumps or poor conditioning. Do not silently discard a
        # particle on an unresolved inverse map.
        cells[moving], local[moving] = _locate(geometry, target[moving])


def _element_matrices(x, size, filter_hyper):
    """Cylindrical mass and optional poloidal Laplacian regularization."""
    h, hs, ht, hst, hss, htt = _quadrature()[1][:, None] * size[:, None, :]
    r = (h @ x)[..., 0]
    rs, zs = np.moveaxis(hs @ x, -1, 0)
    rt, zt = np.moveaxis(ht @ x, -1, 0)
    jac = rs * zt - rt * zs
    if not (np.all(r > 0) and np.all(jac > 0)):
        raise ValueError("Expected positive radius and Jacobian in the feedback projection")
    w = np.asarray(gauss4()[1])
    measure = (r * jac * np.outer(w, w).ravel())[..., None]
    mass = h.swapaxes(1, 2) @ (measure * h)
    if filter_hyper:
        # Subtract the derivatives of the map before transforming the
        # Hessian. This includes the metric terms on curved elements.
        sr, tr = (zt / jac)[..., None], (-zs / jac)[..., None]
        sz, tz = (-rt / jac)[..., None], (rs / jac)[..., None]
        hr, hz = sr * hs + tr * ht, sz * hs + tz * ht

        def adjusted(second):
            rz = second @ x
            return second - rz[..., :1] * hr - rz[..., 1:] * hz

        lap = (
            (sr**2 + sz**2) * adjusted(hss)
            + 2 * (sr * tr + sz * tz) * adjusted(hst)
            + (tr**2 + tz**2) * adjusted(htt)
            + hr / r[..., None]
        )
        mass += filter_hyper * (lap.swapaxes(1, 2) @ (measure * lap))
    return mass


def _project(state, rhs, filter_hyper):
    """One sparse factorization for all real harmonics and both transfers."""
    if np.any(rhs):
        ids = state.index[state.vertex].reshape(-1, 16)
        local = np.empty((len(ids), 16, 16))
        for start in range(0, len(ids), 1024):
            batch = slice(start, start + 1024)
            local[batch] = _element_matrices(
                state.x[state.vertex[batch]].reshape(-1, 16, 2),
                state.size[batch].reshape(-1, 16),
                filter_hyper,
            )
        row, col = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
        mass = coo_matrix((local.ravel(), (row.ravel(), col.ravel()))).tocsc()
        # Zero-size derivatives on a fixed polar axis never receive load.
        free = mass.diagonal() > 0
        factor = splu(mass[free][:, free].tocsc())
        # Integral over a full torus is 2*pi for 1, pi for cos^2 and sin^2.
        rhs[:, 0] *= 0.5
        rhs[free] = (
            factor.solve(rhs[free].reshape(free.sum(), -1)).reshape(-1, state.n_tor, 2) / np.pi
        )
    return ChargeExchangeFeedback(*rhs[state.index].transpose(3, 0, 2, 1))


def _deposit(state, rhs, cells, uv, phi, weights):
    weights = np.column_stack(weights)
    # Most substeps have no exchange. Bound the temporary tensor of
    # (event, local basis, Fourier harmonic, transfer) for large groups.
    events = np.flatnonzero(np.any(weights, axis=1))
    for start in range(0, len(events), 1024):
        batch = events[start : start + 1024]
        cell = cells[batch]
        h = _basis(*uv[batch].T)[0] * state.size[cell].reshape(-1, 16)
        modes = _angles(phi[batch], state)[0]
        ids = state.index[state.vertex[cell]].reshape(-1, 16)
        loads = np.einsum("ni,nj,nk->nijk", h, modes, weights[batch])
        np.add.at(rhs, ids, loads)


@jax.jit
def _exchange(velocity, flow, field, draws, weight, mass, rate, dt, raw, ne, ti):
    def event(v, u, b, uniforms, w, ccd, density, te, ions, electrons, thermal):
        return kinetic_charge_exchange(
            v,
            u,
            b,
            uniforms,
            weight=w,
            mass=mass,
            ccd=ccd,
            dt=dt,
            raw_density=density,
            raw_te_ev=te,
            raw_ti_ev=ions,
            electron_density=electrons,
            thermal_ev=thermal,
        )

    return jax.vmap(event)(velocity, flow, field, draws, weight, rate, *raw, ne, ti)


def _conditions(sample, physics, weight):
    n0 = (physics.two_temperature or physics.modular).central_density * 1e20
    unit = 1 / (_MU_ZERO * _CHARGE * n0)
    fields = sample.fields
    if physics.two_temperature is None:
        te = ti = fields["T"]
        unit *= 0.5
    else:
        te, ti = fields["Te"], fields["Ti"]
    rho = fields["rho"]
    raw = np.array([rho * n0, te * unit, ti * unit])
    eligible = np.flatnonzero((weight > 0) & np.all(raw > [[1e14], [1], [1]], axis=0))
    flow = physics.parallel
    ne = corr_neg_temp(
        rho[eligible],
        t_1=flow.rho_1,
        t_min_neg=flow.rho_min_neg,
        corr_neg_temp_coef=flow.corr_neg_dens_coef,
    )
    # calc_NeTeTi continues each stored temperature directly, even for
    # separate species. The fluid's transport correction uses another scale.
    te, ti = (
        np.asarray(
            corr_neg_temp(
                np.array([te[eligible], ti[eligible]]),
                t_1=physics.t_1,
                t_min_neg=physics.t_min_neg,
                corr_neg_temp_coef=physics.corr_neg_temp_coef,
            )
        )
        * unit
    )
    return eligible, raw[:, eligible], np.asarray(ne) * n0, te, ti


def _rates(ccd, ne, te):
    rate = np.asarray(ccd(ne, te) if callable(ccd) else ccd, dtype=float)
    if rate.shape not in ((), ne.shape) or not np.isfinite(rate).all() or (rate < 0).any():
        raise ValueError("CCD must return finite nonnegative rates, one per eligible marker")
    return np.broadcast_to(rate, ne.shape)


def evolve_neutrals(
    state,
    particles,
    *,
    physics,
    ccd,
    particle_dt=None,
    tstep=None,
    uniforms=None,
    filter_hyper=1e-10,
):
    """Transport markers for one fluid step and project their CX sources.

    Supply a scalar coefficient or ccd(ne_m3, te_ev) on arrays, returning
    m³/s. None turns off exchange. particle_dt is a maximum in seconds,
    tstep overrides the normalized fluid step. Fixed uniforms have shape
    (substeps, markers, 5 or 8) and bypass the generator. Zero filter_hyper
    selects an unregularized mass projection.
    """
    if state.model != 600 or state.neutrals or state.impurities or state.layout != physics.layout:
        raise ValueError("Expected matching Model 600 plasma without fluid neutrals or impurities")
    if state.refinement is not None and state.refinement.hanging:
        raise ValueError("Kinetic neutral projection requires a mesh without hanging nodes")
    if physics.charge_exchange is not None:
        raise ValueError("Cannot combine kinetic and prescribed charge exchange")
    if physics.linear_run:
        raise ValueError("Kinetic feedback requires an evolving mean plasma")
    _validate(state, physics.f0)
    tstep = state.tstep if tstep is None else tstep
    check_real(tstep, "fluid timestep", positive=True)
    check_real(filter_hyper, "filter_hyper", nonnegative=True)
    if ccd is not None and not callable(ccd):
        check_real(ccd, "CCD", nonnegative=True)
    norm = physics.two_temperature or physics.modular
    time_unit = math.sqrt(_MU_ZERO * _AMU * norm.central_mass * norm.central_density * 1e20)
    fluid_dt = tstep * time_unit
    if particle_dt is None:
        particle_dt = fluid_dt
    check_real(particle_dt, "particle_dt", positive=True)
    substeps = math.ceil(fluid_dt / particle_dt)
    dt = fluid_dt / substeps

    count = len(particles.weight)
    if uniforms is not None:
        uniforms = np.asarray(uniforms, dtype=float)
        if uniforms.shape not in ((substeps, count, 5), (substeps, count, 8)) or not np.all(
            (uniforms >= 0) & (uniforms <= 1)
        ):
            raise ValueError(
                f"Expected uniform draws in [0,1] of shape ({substeps}, {count}, 5 or 8)"
            )

    x, v = particles.position.copy(), particles.velocity.copy()
    active = particles.active.copy()
    rng = particles.rng_state
    exchanges = np.zeros(count, dtype=np.int64)
    momentum, energy = np.zeros((2, count))
    rhs = np.zeros((int(state.index.max()) + 1, state.n_tor, 2))
    geometry = _geometry(state)
    corners = state.index[state.vertex, 0]
    neighbours = _neighbours(corners)
    neighbours[corners == np.roll(corners, -1, axis=1)] = -2
    cells = np.full(count, -1, dtype=np.int64)
    local = np.zeros((count, 2))
    live = np.flatnonzero(active)
    for start in range(0, len(live), 1024):
        batch = live[start : start + 1024]
        cells[batch], local[batch] = _locate(geometry, x[batch, :2])

    for k in range(substeps):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        cell, uv = cells[ids], local[ids]
        if ccd is not None:
            sample = _sample(state, cell, uv, x[ids, 2], physics.f0, flux_range=(0, 1))
            rows, raw, ne, te, ti = _conditions(sample, physics, particles.weight[ids])
            if len(rows):
                selected = ids[rows]
                rate = _rates(ccd, ne, te)
                if uniforms is None:
                    rng, draws = _draw(rng, len(rows))
                else:
                    draws = uniforms[k, selected]
                event = _exchange(
                    v[selected],
                    sample.velocity[rows] / time_unit,
                    sample.magnetic[rows],
                    draws,
                    particles.weight[selected],
                    particles.mass,
                    rate,
                    dt,
                    raw,
                    ne,
                    ti,
                )
                v[selected] = event.velocity
                exchanges[selected] += np.asarray(event.exchanged)
                momentum[selected] += np.asarray(event.momentum)
                energy[selected] += np.asarray(event.energy)
                weights = event.projection_weights(
                    central_density=norm.central_density,
                    central_mass=norm.central_mass,
                    fluid_dt=fluid_dt,
                )
                _deposit(state, rhs, cell[rows], uv[rows], x[selected, 2], weights)
        position, velocity = x[ids], v[ids]
        _push(position, velocity, dt)
        _relocate(geometry, neighbours, cell, uv, position[:, :2])
        x[ids], v[ids] = position, velocity
        cells[ids], local[ids] = cell, uv
        active[ids] = cell >= 0

    updated = replace(particles, position=x, velocity=v, active=active, rng_state=rng)
    feedback = _project(state, rhs, filter_hyper)
    return NeutralStep(updated, feedback, substeps, fluid_dt, exchanges, momentum, energy)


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
