"""Collisionless Model 600 full-orbit electrons in the JOREK REP convention."""

from dataclasses import dataclass, replace

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import cubic_basis
from ..core.layout import check_real
from ..core.sampling import _geometry, _locate, _sample, _validate
from .two_temperature import _AMU, _CHARGE, _ELECTRON_MASS, _MU_ZERO

_C = 2.997924580105029e8  # models/constants.f90


def _delta_duration(state, time_unit, duration):
    """SI interval of the stored flux increment, shared by both pushers."""
    if state.index_now == 0:
        # No accepted step yet. Retain JOREK's static-field convention.
        return duration
    previous = state.tstep if state.restart_tstep is None else state.restart_tstep
    check_real(previous, "previous timestep", positive=True)
    return previous * time_unit


def _array(value, shape, name):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite real {name} of shape {shape}")
    return a.astype(float, copy=False)


def _initial_momenta(state, x, f0, kinetic_ev, pitch, weight, mass, *, std_ev=0.0, rng=None):
    """Validate marker inputs and gather B at the requested initial positions."""
    _validate(state, f0)
    if state.model != 600:
        raise ValueError("Expected Model 600")
    check_real(mass, "mass", positive=True)
    n = len(x)
    x = _array(x, (n, 3), "positions")
    energy, pitch, weight = (
        _array(np.broadcast_to(value, (n,)), (n,), name)
        for value, name in ((kinetic_ev, "energy"), (pitch, "pitch"), (weight, "weight"))
    )
    if np.any(energy < 0) or np.any(np.abs(pitch) > 1):
        raise ValueError("Expected nonnegative kinetic energy and pitch in [-1, 1]")
    if std_ev:
        energy = rng.normal(energy, std_ev)
        if (energy < 0).any():
            raise ValueError("Gaussian draw produced negative kinetic energy")
    geometry = _geometry(state)
    field = np.empty((n, 3))
    for start in range(0, n, 1024):
        batch = slice(start, start + 1024)
        cells, uv = _locate(geometry, x[batch, :2])
        sample = _sample(state, cells, uv, x[batch, 2], f0, flux_range=(0, 1))
        field[batch] = sample.magnetic
    # Avoid cancellation in (K + mc²)² - (mc²)² for cold ions.
    k = energy * _CHARGE / _AMU
    p2 = k * (2 * mass + k / _C**2)
    return x, field, p2, pitch, weight


@dataclass(frozen=True)
class RunawayParticles:
    """One electron group. x is (R, Z, phi) in m and rad, p is Cartesian in u m/s.

    Each weight is a physical electron count. Inactive markers remain in the
    arrays for diagnostics but make no further deposits.
    """

    x: np.ndarray
    p: np.ndarray
    weight: np.ndarray
    active: np.ndarray | None = None
    mass: float = 0.000548579870184805  # atomic mass units

    def __post_init__(self):
        check_real(self.mass, "electron mass", positive=True)
        for name in ("x", "p", "weight"):
            data = np.asarray(getattr(self, name))
            if data.dtype.kind not in "fiu" or not np.isfinite(data).all():
                raise ValueError(f"Expected finite real particle {name}")
            object.__setattr__(self, name, data.astype(np.float64, copy=False))
        n = self.weight.size
        if self.weight.shape != (n,) or self.x.shape != (n, 3) or self.p.shape != (n, 3):
            raise ValueError("Expected x and p of shape (n, 3) and weight of shape (n,)")
        mask = np.ones(n, dtype=bool) if self.active is None else np.asarray(self.active)
        if mask.shape != (n,) or mask.dtype != bool:
            raise ValueError("Expected a boolean active mask of shape (n,)")
        if (self.weight < 0).any() or (self.x[mask, 0] <= 0).any():
            raise ValueError("Expected nonnegative weights and positive active radii")
        object.__setattr__(self, "active", mask)

    @classmethod
    def from_energy(
        cls, state, x, *, f0, kinetic_ev, pitch, weight, std_ev=0.0, seed=1, gyrophase=None
    ):
        """Initialize full orbits from kinetic energy in eV and signed p_parallel/|p|.

        The seed controls optional Gaussian energy spread and, when gyrophase
        in radians is omitted, independent uniform gyrophases. The supplied
        points are particle positions, with no guiding-center offset.
        """
        check_real(std_ev, "energy spread", nonnegative=True)
        rng = np.random.default_rng(seed)
        mass = _ELECTRON_MASS / _AMU
        x, field, p2, pitch, weight = _initial_momenta(
            state, x, f0, kinetic_ev, pitch, weight, mass, std_ev=std_ev, rng=rng
        )
        if gyrophase is None:
            gyrophase = rng.uniform(0, 2 * np.pi, len(x))
        angle = _array(np.broadcast_to(gyrophase, (len(x),)), (len(x),), "gyrophase")
        # JOREK get_orthonormals uses the Cartesian x axis as a reference.
        b = np.asarray(_cartesian(x[:, 2], field)) / np.linalg.norm(field, axis=1, keepdims=True)
        e1 = np.cross(b, [1, 0, 0])
        e1[np.all(e1 == 0, axis=1)] = [0, 1, 0]
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(b, e1)
        perp = e1 * np.cos(angle)[:, None] + e2 * np.sin(angle)[:, None]
        p = np.sqrt(p2)[:, None] * (pitch[:, None] * b + np.sqrt(1 - pitch**2)[:, None] * perp)
        return cls(x, p, weight, mass=mass)

    @classmethod
    def from_jorek(cls, path, *, group="REs"):
        """Read a relativistic REP group from JOREK's part_restart.h5."""
        with h5py.File(path, "r") as file:
            g = file["groups"][group]
            if (
                g["type"][()].item().strip() != b"particle_kinetic_relativistic"
                or g["coupling_scheme"][()].item().strip() != b"rep"
                or g["Z"][()].item() != -1
                or g["q"].shape != g["weight"].shape
                or np.any(g["q"][:] != -1)
            ):
                raise ValueError("Expected a relativistic electron REP group")
            # mod_particle_types stores Cartesian momentum in the 'v' dataset.
            return cls(
                g["x"][:], g["v"][:], g["weight"][:], g["i_elm"][:] > 0, g["mass"][()].item()
            )


def _cartesian(phi, vector):
    """JOREK phi increases clockwise when viewed from +Z."""
    r, z, tor = vector.T
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack((r * c - tor * s, -r * s - tor * c, z), axis=1)


def _position(xyz):
    x, y, z = xyz.T
    return jnp.stack((jnp.hypot(x, y), z, jnp.arctan2(-y, x)), axis=1)


def _basis(uv):
    return jax.vmap(cubic_basis)(*uv.T)[:, :3].reshape(-1, 3, 16)


def _relocate(geometry, target, cells, uv, missed):
    """Host fallback at element crossings and unresolved local inversions."""
    cells, uv, missed = np.array(cells), np.array(uv), np.asarray(missed)
    cells[missed], uv[missed] = _locate(
        np.asarray(geometry), np.asarray(target)[missed], allow_loss=True
    )
    return cells, uv


def _drift(geometry, xyz, cell, uv):
    x = _position(xyz)
    target = x[:, :2]
    patch = geometry[cell]

    def correct(_, local):
        position, ds, dt = jnp.moveaxis(_basis(local) @ patch, 1, 0)
        dr, dz = (position - target).T
        rs, zs = ds.T
        rt, zt = dt.T
        jac = rs * zt - rt * zs
        step = jnp.stack((zt * dr - rt * dz, rs * dz - zs * dr), axis=1)
        return jnp.clip(local - step / jac[:, None], 0.0, 1.0)

    uv = jax.lax.fori_loop(0, 4, correct, uv)
    residual = (_basis(uv) @ patch)[:, 0] - target
    missed = (cell >= 0) & ~(jnp.max(jnp.abs(residual), axis=1) < 1.0e-11)

    def relocate():
        return jax.pure_callback(
            _relocate,
            (jax.ShapeDtypeStruct.like(cell), jax.ShapeDtypeStruct.like(uv)),
            geometry,
            target,
            cell,
            uv,
            missed,
        )

    cell, uv = jax.lax.cond(jnp.any(missed), relocate, lambda: (cell, uv))
    return x, cell, jnp.where((cell >= 0)[:, None], uv, 0.5)


def _gather(geometry, coeff, modes, f0, t_norm, cell, uv, phi):
    """Static fields with the inductive electric field from the previous delta."""
    phase = phi[:, None] * modes
    cs, sn = jnp.cos(phase), jnp.sin(phase)
    pairs = jnp.stack((cs, sn), axis=2).reshape(len(phi), -1)
    hz = jnp.column_stack((jnp.ones_like(phi), pairs))
    basis = _basis(uv)
    rz, ds, dt = jnp.moveaxis(basis @ geometry[cell], 1, 0)
    rs, zs = ds.T
    rt, zt = dt.T
    radius = rz[:, 0]
    jac = rs * zt - rt * zs
    local = coeff[cell]
    planes = jnp.einsum("nihf,nh->nif", local, hz)
    values, fs, ft = jnp.moveaxis(basis @ planes, 1, 0)
    psi_r, u_r, _ = ((zt[:, None] * fs - zs[:, None] * ft) / jac[:, None]).T
    psi_z, u_z, _ = ((rs[:, None] * ft - rt[:, None] * fs) / jac[:, None]).T
    u = jnp.einsum("ni,nih->nh", basis[:, 0], local[..., 1])
    u_phi = jnp.sum(modes * (cs * u[:, 2::2] - sn * u[:, 1::2]), axis=1)
    b = jnp.column_stack((psi_z, -psi_r, jnp.full_like(phi, f0))) / radius[:, None]
    e = -f0 / t_norm * jnp.column_stack((u_r, u_z, u_phi / radius))
    e = e.at[:, 2].add(-values[:, 2] / radius)
    return e, b, basis[:, 0], hz


def _norm2(a):
    return jnp.sum(a * a, axis=1, keepdims=True)


def _velocity(u):
    return _C * u / jnp.sqrt(1.0 + _norm2(u))


def _rotate(u, e, b, scale):
    # Full Cayley transform in two cross products, between electric half kicks.
    minus = u + scale * e
    t = _C * scale * b / jnp.sqrt(1.0 + _norm2(minus))
    prime = minus + jnp.cross(minus, t)
    return minus + 2.0 * jnp.cross(prime, t) / (1.0 + _norm2(t)) + scale * e


def _strength(x, p, v, b, weight):
    phi = x[:, 2]
    v_phi = -(v[:, 0] * jnp.sin(phi) + v[:, 1] * jnp.cos(phi))
    bhat = _cartesian(phi, b) / jnp.sqrt(_norm2(b))
    v_par = jnp.sum(v * bhat, axis=1, keepdims=True)
    v_perp_sq = _norm2(v - v_par * bhat)
    # evolve_REs uses the constants module mass here, and the group mass for v.
    gm = jnp.sqrt(_ELECTRON_MASS**2 + _norm2(p) * (_AMU / _C) ** 2)
    current = _CHARGE * v_phi * x[:, 0]  # -q e R v_phi for electrons
    return (
        _MU_ZERO
        * weight[:, None]
        * jnp.column_stack((gm * v_par**2, 0.5 * gm * v_perp_sq, current))
    )


@jax.jit
def _subcycle(
    geometry, size, index, coeff, modes, f0, t_norm, x, p, weight, mass, cell, uv, dt, count, rhs
):
    scale = -0.5 * dt * _CHARGE / (_AMU * mass * _C)

    def step(_, carry):
        x, p, cell, uv, rhs = carry
        phi = x[:, 2]
        _, b, h, hz = _gather(geometry, coeff, modes, f0, t_norm, cell, uv, phi)
        u = p / (mass * _C)
        v = _velocity(u)
        source = _strength(x, p, v, b, weight)
        load = jnp.einsum("ni,nh,nf->nihf", h * size[cell], hz, source)
        rhs = rhs.at[index[cell]].add(jnp.where((cell >= 0)[:, None, None, None], load, 0.0))

        xyz = jnp.column_stack((x[:, 0] * jnp.cos(phi), -x[:, 0] * jnp.sin(phi), x[:, 1]))
        half = xyz + 0.5 * dt * v
        mid, cell, uv = _drift(geometry, half, cell, uv)
        phi = mid[:, 2]
        e, b, _, _ = _gather(geometry, coeff, modes, f0, t_norm, cell, uv, phi)
        u = _rotate(u, _cartesian(phi, e), _cartesian(phi, b), scale)
        valid = (cell >= 0)[:, None]
        end, cell, uv = _drift(geometry, half + 0.5 * dt * _velocity(u), cell, uv)
        # A midpoint loss leaves the last physical position and momentum intact.
        return jnp.where(valid, end, x), jnp.where(valid, u * (mass * _C), p), cell, uv, rhs

    x, p, cell, _, rhs = jax.lax.fori_loop(0, count, step, (x, p, cell, uv, rhs))
    return x, p, cell >= 0, rhs / count


def evolve(state, particles, physics, t_norm, duration, count):
    """Integrate all live markers and sum the substep-averaged weak loads."""
    geometry = _geometry(state)
    size = state.size.reshape(-1, 16)
    index = state.index[state.vertex].reshape(-1, 16)
    rhs = np.zeros((int(index.max()) + 1, state.n_tor, 3))
    live = np.flatnonzero(particles.active)
    if not len(live):
        return particles, rhs
    delta_dt = _delta_duration(state, t_norm, duration)
    fields = np.concatenate((state.values[..., :2], state.deltas[..., :1] / delta_dt), axis=-1)
    coeff = fields[state.vertex].transpose(0, 1, 3, 2, 4).reshape(len(size), 16, state.n_tor, 3)
    grid = jax.device_put((geometry, size, index, coeff * size[..., None, None]))
    modes = np.asarray(state.mode_numbers[1:])
    x, p, active = particles.x.copy(), particles.p.copy(), particles.active.copy()
    # Bound both the host search (36 candidate patches per marker) and the
    # device's temporary gather/deposition arrays independently of group size.
    batch = 1024
    for start in range(0, len(live), batch):
        ids = live[start : start + batch]
        cell, uv = _locate(geometry, x[ids, :2])
        x[ids], p[ids], active[ids], load = jax.device_get(
            _subcycle(
                *grid,
                modes,
                physics.f0,
                t_norm,
                x[ids],
                p[ids],
                particles.weight[ids],
                particles.mass,
                cell,
                uv,
                duration / count,
                count,
                np.zeros_like(rhs),
            )
        )
        rhs += load
    return replace(particles, x=x, p=p, active=active), rhs
