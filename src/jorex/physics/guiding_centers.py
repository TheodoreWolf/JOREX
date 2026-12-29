"""Relativistic guiding centers in fixed, cubic Model 600 plasma fields.

Coordinates and momenta use particles/mod_particle_types.f90 conventions.
The orbit is the fixed-step Cash–Karp branch of mod_gc_relativistic.f90.
"""

import warnings
from dataclasses import InitVar, dataclass, replace
from numbers import Integral
from typing import NamedTuple

import h5py
import numpy as np

from ..core.layout import check_bool, check_real
from ..core.ordered_inputs import _basis
from ..core.sampling import _angles, _geometry, _locate, _neighbours, _sample
from .kinetic_neutrals import _deposit, _draw, _next_state, _relocate
from .kinetic_runaways import _C, _array, _delta_duration, _initial_momenta
from .transport import corr_neg_temp
from .two_temperature import _AMU, _CHARGE, _ELECTRON_MASS, _MU_ZERO

_EPSILON = 8.854187817e-12
_HBAR = 1.05457180e-34
_ME = _ELECTRON_MASS / _AMU


@dataclass(frozen=True)
class GuidingCenters:
    """One charged species. Position is (R, Z, phi), p is (p_parallel, mu).

    Mass is in u, charge in elementary charges, p_parallel in u m/s, magnetic
    moment in u m²/(s² T). Each weight counts physical particles. Electron REP
    feedback, Coulomb scattering and synchrotron radiation are independent.
    """

    x: np.ndarray
    p: np.ndarray
    weight: np.ndarray
    mass: float = _ME
    charge: int = -1
    active: np.ndarray | None = None
    collisions: bool = False
    radiation: bool = False
    rep: bool = False
    seed: InitVar[int] = 1
    rng_state: int | None = None

    def __post_init__(self, seed):
        check_real(self.mass, "mass", positive=True)
        if type(self.charge) is not int or self.charge == 0:
            raise ValueError("Expected a nonzero integer charge")
        for name in ("collisions", "radiation", "rep"):
            check_bool(getattr(self, name), name)
        if self.rep and (self.charge != -1 or not np.isclose(self.mass, _ME, rtol=1e-5)):
            raise ValueError("REP feedback is only defined for electrons")
        n = np.size(self.weight)
        for name, shape in (("weight", (n,)), ("x", (n, 3)), ("p", (n, 2))):
            object.__setattr__(self, name, _array(getattr(self, name), shape, name))
        live = np.ones(n, bool) if self.active is None else np.asarray(self.active)
        if live.shape != (n,) or live.dtype != bool:
            raise ValueError("Expected a boolean active mask with one flag per particle")
        object.__setattr__(self, "active", live)
        if np.any(self.weight < 0) or np.any(self.x[live, 0] <= 0) or np.any(self.p[:, 1] < 0):
            raise ValueError("Expected nonnegative weight and magnetic moment, positive live radii")
        rng = self.rng_state
        if rng is None:
            if type(seed) is not int or not 0 < seed < 2**31:
                raise ValueError("Expected a positive 32-bit seed")
            rng = _next_state(3 + seed)
        if not isinstance(rng, Integral) or isinstance(rng, bool) or not 0 <= rng < 2**64:
            raise ValueError("Invalid PCG32 state")
        object.__setattr__(self, "rng_state", int(rng))

    @classmethod
    def from_energy(cls, state, x, *, f0, kinetic_ev, pitch, weight, mass=_ME, **options):
        """Initialize from kinetic energy in eV and p_parallel/|p| at supplied points.

        Energy, signed pitch and physical weight can each be a scalar or one
        value per position. The norm of B is sampled on the actual Fourier mesh.
        """
        x, magnetic, p2, pitch, weight = _initial_momenta(
            state, x, f0, kinetic_ev, pitch, weight, mass
        )
        field = np.linalg.norm(magnetic, axis=1)
        p = np.column_stack((np.sqrt(p2) * pitch, p2 * (1 - pitch**2) / (2 * mass * field)))
        return cls(x, p, weight, mass=mass, **options)

    @classmethod
    def from_jorek(cls, path, *, group, **options):
        """Import a single charge state from a JOREK particle restart."""
        with h5py.File(path, "r") as file:
            g = file["groups"][group]
            q = g["q"][:]
            if (
                g["type"][()].item().strip() != b"particle_gc_relativistic"
                or q.shape != g["weight"].shape
                or not len(q)
                or np.any(q != int(q[0]))
            ):
                raise ValueError("Expected a single-charge relativistic guiding-center group")
            return cls(
                g["x"][:],
                g["v"][:],
                g["weight"][:],
                mass=float(g["mass"][()].item()),
                charge=int(q[0]),
                active=g["i_elm"][:] > 0,
                **options,
            )


class _Fields(NamedTuple):
    electric: np.ndarray
    b: np.ndarray
    norm: np.ndarray
    grad: np.ndarray
    curl: np.ndarray
    dbdt: np.ndarray


def _gather(state, cell, uv, phi, f0, time_unit, delta_dt):
    """calc_EBNormBGradBCurlbDbdt including curved-map and Fourier derivatives."""
    n = len(cell)
    vertex = state.vertex[cell]
    basis = _basis(*uv.T) * state.size[cell].reshape(1, n, 16)
    xy = state.x[vertex].reshape(n, 16, 2)
    rz, ds, dt, dst, dss, dtt = np.einsum("dni,nij->dnj", basis, xy)
    rs, zs = ds.T
    rt, zt = dt.T
    jac = rs * zt - rt * zs
    r = rz[:, 0]
    if np.any(jac <= 1e-14) or np.any(r <= 0):
        raise ValueError("Singular or inverted guiding-center coordinates")
    sr, tr, sz, tz = zt / jac, -zs / jac, -rt / jac, rs / jac
    modes, derivative = _angles(phi, state)

    def evaluate(data, angular, order):
        coeff = data[vertex].transpose(0, 1, 3, 2).reshape(n, 16, state.n_tor)
        return np.einsum("dni,nih,nh->dn", basis[:order], coeff, angular)

    def gradient(s, t):
        return sr * s + tr * t, sz * s + tz * t

    psi = state.values[..., 0]
    u = state.values[..., 1]
    _, ps, pt, pst, pss, ptt = evaluate(psi, modes, 6)
    pr, pz = gradient(ps, pt)
    # Subtract the second derivatives of the element map before applying J^-1.
    pst -= pr * dst[:, 0] + pz * dst[:, 1]
    pss -= pr * dss[:, 0] + pz * dss[:, 1]
    ptt -= pr * dtt[:, 0] + pz * dtt[:, 1]
    prr = pss * sr**2 + 2 * pst * sr * tr + ptt * tr**2
    prz = pss * sr * sz + pst * (sr * tz + tr * sz) + ptt * tr * tz
    pzz = pss * sz**2 + 2 * pst * sz * tz + ptt * tz**2
    prp, pzp = gradient(*evaluate(psi, derivative, 3)[1:])
    dp, dps, dpt = evaluate(state.deltas[..., 0], modes, 3) / delta_dt
    dpr, dpz = gradient(dps, dpt)
    ur, uz = gradient(*evaluate(u, modes, 3)[1:])
    up = evaluate(u, derivative, 1)[0]
    electric = -f0 / time_unit * np.column_stack((ur, uz, up / r))
    electric[:, 2] -= dp / r
    field = np.column_stack((pz, -pr, np.full(n, f0))) / r[:, None]
    norm = np.linalg.norm(field, axis=1)
    b = field / norm[:, None]
    grad = np.column_stack((pr * prr + pz * prz, pr * prz + pz * pzz, (pr * prp + pz * pzp) / r))
    grad /= (r**2 * norm)[:, None]
    grad[:, 0] -= norm / r
    curl = np.column_stack((prp / r, pzp / r, pr / r - prr - pzz)) / r[:, None]
    curl = (curl + np.cross(b, grad)) / norm[:, None]
    dbdt = np.column_stack((dpz, -dpr, np.zeros(n)))
    dbdt -= b * np.sum(b * dbdt, axis=1, keepdims=True)
    dbdt /= (r * norm)[:, None]
    return _Fields(electric, b, norm, grad, curl, dbdt)


def _rhs(group, y, fields):
    """Cary–Brizard equations in (R, Z, phi, p_parallel, mu)."""
    e, b, field, grad, curl, dbdt = fields
    p, mu = y[:, 3:].T
    m = group.mass
    q = group.charge * _CHARGE
    perp2 = 2 * field * mu / (m * _C**2)
    gamma = np.sqrt(1 + (p / (m * _C)) ** 2 + perp2)
    bstar = p[:, None] * curl + (q * field / _AMU)[:, None] * b
    estar = (q / _AMU) * e - p[:, None] * dbdt - (mu / gamma)[:, None] * grad
    denom = np.sum(bstar * b, axis=1)
    if np.any(np.abs(denom) < 1e-12 * np.abs(q * field / _AMU)):
        raise ValueError("Singular guiding-center B*_parallel")
    velocity = (np.cross(estar, b) + (p / (m * gamma))[:, None] * bstar) / denom[:, None]
    velocity[:, 2] /= y[:, 0]
    dp = np.sum(bstar * estar, axis=1) / denom
    dmu = np.zeros_like(dp)
    if group.radiation:
        tau = 6 * np.pi * _EPSILON * gamma * (m * _AMU * _C) ** 3 / (q**4 * field**2)
        dp -= p * perp2 / tau
        dmu = -2 * mu * (1 + perp2) / tau
    return np.column_stack((velocity, dp, dmu))


# Integrate L0, L1 and exp(1/theta) K2(1/theta) on a common thermal scale.
# w²=(sqrt(1+u²)-1)/theta resolves narrow low-temperature kernels. The tail
# beyond w=8 is negligible in binary64. No external lookup table is needed.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)


def _collision_functions(u, theta):
    gamma = np.hypot(1, u)
    limit = u / np.sqrt((1 + gamma) * theta)

    def quadrature(stop):
        w = stop[:, None] * (0.5 * (_NODES + 1))
        g = 1 + theta[:, None] * w**2
        measure = (
            np.sqrt(theta)[:, None] * stop[:, None] * np.exp(-(w**2)) * _WEIGHTS / np.sqrt(1 + g)
        )
        return g, measure

    g, measure = quadrature(np.full_like(theta, 8.0))
    k2 = np.sum((2 * g**2 - 1) * measure, axis=1)
    g, measure = quadrature(np.minimum(limit, 8.0))
    l0 = measure.sum(axis=1)
    l1 = (g * measure).sum(axis=1)
    tail = u * np.exp(-(limit**2))
    mu0 = (gamma**2 * l0 - theta * l1 + (theta - gamma) * tail) / k2
    mu1 = (gamma**2 * l1 - theta * l0 + (theta * gamma - 1) * tail) / k2
    mu2 = (2 * theta * gamma * l1 + (1 + 2 * theta**2) * tail) / (theta * k2)
    return mu0, mu1, mu2


def _collision_step(
    u,
    pitch,
    mass,
    charge,
    density,
    te,
    ti,
    ion_mass,
    dt,
    noise,
    *,
    return_lost: bool = False,
):
    """JOREK's relativistic guiding-center Euler–Maruyama step for hydrogenic ions.

    Temperatures are in eV, density in m^-3, momenta normalized to mc.
    """
    if np.any((u <= 0) | (density <= 0) | (te <= 0) | (ti <= 0)):
        raise ValueError("Coulomb scattering requires positive momentum, density and temperature")
    gamma = np.hypot(1, u)
    ma = mass * _AMU
    debye = np.sqrt(_EPSILON * te / (density * _CHARGE))
    diffusion = np.zeros_like(u)
    friction = np.zeros_like(u)
    frequency = np.zeros_like(u)
    for mb, temp in ((_ELECTRON_MASS, te), (ion_mass * _AMU, ti)):
        theta = temp * _CHARGE / (mb * _C**2)
        speed = _C * np.sqrt((u / gamma) ** 2 + 3 * theta)
        reduced = ma * mb / (ma + mb)
        # mod_ccoll_relativistic uses the signed test charge for both partners.
        classical = charge * _CHARGE**2 / (4 * np.pi * _EPSILON * reduced * speed**2)
        quantum = _HBAR / (2 * reduced * speed)
        log = np.log(debye / np.maximum(classical, quantum))
        if np.any(log <= 0):
            raise ValueError("Nonpositive Coulomb logarithm")
        g = density * (charge * _CHARGE**2) ** 2 * log / (4 * np.pi * _EPSILON**2 * ma**2 * _C**3)
        mu0, mu1, mu2 = _collision_functions(u, theta)
        parallel = g * gamma * theta * mu1 / u**3
        d_parallel = g * theta * (gamma * u**2 * mu2 - (1 + 2 * gamma**2) * mu1) / (gamma * u**4)
        perpendicular = g * (u**2 * (mu0 + gamma * theta * mu2) - theta * mu1) / (2 * gamma * u**3)
        diffusion += parallel
        friction += -g * (ma / mb) * mu1 / u**2 + d_parallel + 2 * parallel / u
        frequency += 2 * perpendicular / u**2
    if np.any((diffusion < 0) | (frequency < 0)):
        raise ValueError("Invalid Coulomb diffusion coefficient")
    speed = u + dt * friction + np.sqrt(2 * dt * diffusion) * noise[:, 0]
    xi = (
        pitch * (1 - dt * frequency)
        + np.sqrt(np.maximum(0, 1 - pitch**2) * dt * frequency) * noise[:, 1]
    )
    excessive = np.abs(xi) > 2
    folded = np.fmod(xi, 2.0)
    folded = np.where(np.abs(folded) > 1.0, np.sign(folded) * (2.0 - np.abs(folded)), folded)
    u_out = 1e-4 + np.abs(speed - 1e-4)
    if return_lost:
        return u_out, folded, excessive
    if np.any(excessive):
        raise ValueError("Excessive pitch scattering, reduce the particle timestep")
    return u_out, folded


def _scatter(group, p, sample, physics, dt, noise):
    norm = physics.two_temperature or physics.modular
    n0 = norm.central_density * 1e20
    flow = physics.parallel
    density = n0 * np.asarray(
        corr_neg_temp(
            sample.fields["rho"],
            t_1=flow.rho_1,
            t_min_neg=flow.rho_min_neg,
            corr_neg_temp_coef=flow.corr_neg_dens_coef,
        )
    )
    species = ("Te", "Ti") if physics.two_temperature else ("T", "T")
    te, ti = np.asarray(
        corr_neg_temp(
            np.stack([sample.fields[k] for k in species]),
            t_1=physics.t_1,
            t_min_neg=physics.t_min_neg,
            corr_neg_temp_coef=physics.corr_neg_temp_coef,
        )
    ) / (_MU_ZERO * n0 * _CHARGE * (1 if physics.two_temperature else 2))
    field = np.linalg.norm(sample.magnetic, axis=1)
    magnitude = np.sqrt(p[:, 0] ** 2 + 2 * group.mass * field * p[:, 1])
    if np.any(magnitude == 0):
        raise ValueError("Cannot scatter a stationary guiding center")
    u, pitch, lost = _collision_step(
        magnitude / (group.mass * _C),
        p[:, 0] / magnitude,
        group.mass,
        group.charge,
        density,
        te,
        ti,
        norm.central_mass,
        dt,
        noise,
        return_lost=True,
    )
    magnitude = u * group.mass * _C
    updated = np.column_stack(
        (magnitude * pitch, magnitude**2 * (1 - pitch**2) / (2 * group.mass * field))
    )
    return updated, lost


_STAGES = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (3 / 10, -9 / 10, 6 / 5),
    (-11 / 54, 5 / 2, -70 / 27, 35 / 27),
    (1631 / 55296, 175 / 512, 575 / 13824, 44275 / 110592, 253 / 4096),
)
_WEIGHTS_RK = (37 / 378, 0, 250 / 621, 125 / 594, 0, 512 / 1771)


def _orbit(state, geometry, neighbours, cell, uv, group, y, dt, f0, time_unit, delta_dt, rhs):
    """Advance one substep. Stop a lost particle at its last accepted position."""
    slopes = []
    live = np.ones(len(y), bool)
    for coefficients in (*_STAGES, _WEIGHTS_RK):
        stage = y.copy()
        for weight, slope in zip(coefficients, slopes, strict=True):
            stage += dt * weight * slope
        idx = np.flatnonzero(live)
        if len(slopes) and len(idx):
            cells, local = cell[idx], uv[idx]
            _relocate(geometry, neighbours, cells, local, stage[idx, :2])
            cell[idx], uv[idx] = cells, local
            live[idx] = cells >= 0
            idx = np.flatnonzero(live)
        if len(slopes) == 6 or not len(idx):
            return np.where(live[:, None], stage, y), live
        if np.any(stage[idx, 4] < 0):
            raise ValueError("Negative magnetic moment, reduce the particle timestep")
        fields = _gather(state, cell[idx], uv[idx], stage[idx, 2], f0, time_unit, delta_dt)
        slope = np.zeros_like(y)
        slope[idx] = _rhs(group, stage[idx], fields)
        if not np.isfinite(slope).all():
            raise ValueError("Nonfinite guiding-center derivative")
        if not slopes and group.rep:
            p, mu = y[:, 3:].T
            gm = np.sqrt(group.mass**2 + (p**2 + 2 * group.mass * mu * fields.norm) / _C**2)
            factor = _MU_ZERO * group.weight
            # Gyroaveraged, lowest-order parallel current and gyrotropic pressures.
            _deposit(
                state,
                rhs,
                cell,
                uv,
                y[:, 2],
                (
                    factor * _AMU * p**2 / gm,
                    factor * _AMU * group.mass * mu * fields.norm / gm,
                    factor * _CHARGE * y[:, 0] * fields.b[:, 2] * p / gm,
                ),
            )
        slopes.append(slope)


def evolve(state, group, physics, time_unit, duration, count):
    """Advance one group and return its interval-averaged REP load, if enabled."""
    if group.collisions and (state.impurities or physics.parallel is None):
        raise ValueError("Coulomb scattering requires parallel flow and no fluid impurities")
    geometry = _geometry(state)
    corners = state.index[state.vertex, 0]
    neighbours = _neighbours(corners)
    neighbours[corners == np.roll(corners, -1, axis=1)] = -2
    dt = duration / count
    delta_dt = _delta_duration(state, time_unit, duration)
    active = group.active.copy()
    rng = group.rng_state
    y = np.column_stack((group.x, group.p))
    rhs = np.zeros((int(state.index.max()) + 1, state.n_tor, 3)) if group.rep else None
    cells = np.full(len(y), -1, dtype=np.int64)
    local = np.zeros((len(y), 2))
    live = np.flatnonzero(active)
    for start in range(0, len(live), 1024):
        idx = live[start : start + 1024]
        cells[idx], local[idx] = _locate(geometry, y[idx, :2])
    for _ in range(count):
        live = np.flatnonzero(active)
        if not len(live):
            break
        for start in range(0, len(live), 1024):
            idx = live[start : start + 1024]
            cell, uv = cells[idx], local[idx]
            batch = replace(
                group, x=y[idx, :3], p=y[idx, 3:], weight=group.weight[idx], active=None
            )
            y[idx], active[idx] = _orbit(
                state,
                geometry,
                neighbours,
                cell,
                uv,
                batch,
                y[idx],
                dt,
                physics.f0,
                time_unit,
                delta_dt,
                rhs,
            )
            cells[idx], local[idx] = cell, uv
            surviving = idx[active[idx]]
            if group.collisions and len(surviving):
                sample = _sample(
                    state,
                    cells[surviving],
                    local[surviving],
                    y[surviving, 2],
                    physics.f0,
                    flux_range=(0, 1),
                )
                rng, draws = _draw(rng, len(surviving))
                noise = np.where(draws[:, :2] < 0.5, -1.0, 1.0)
                y[surviving, 3:], lost = _scatter(
                    group, y[surviving, 3:], sample, physics, dt, noise
                )
                if np.any(lost):
                    dropped = int(np.count_nonzero(lost))
                    warnings.warn(
                        f"Deactivated {dropped} guiding-center marker(s) with |xi| > 2 after "
                        "Coulomb pitch scattering",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    active[surviving[lost]] = False
    updated = replace(group, x=y[:, :3], p=y[:, 3:], active=active, rng_state=rng)
    return updated, None if rhs is None else rhs / count
