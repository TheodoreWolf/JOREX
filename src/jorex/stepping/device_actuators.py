"""Differentiable reduced-MHD actuator loads for a fixed DeviceStepper mesh.

Prepare the context once on the host. Inside a JAX step, combine the returned
clouds and annuli in ActuatorSources and pass the updated physics to the stepper.
Keep the new pellet buffer only when accepting the corresponding plasma step.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import cubic_basis, gauss4
from ..core.fourier import validate_spectrum
from ..core.layout import FieldLayout, check_real
from ..core.ordered_inputs import _basis, _quadrature
from ..core.restart import Restart
from ..core.sampling import _geometry
from ..models.model199 import ReducedMHD
from ..physics.actuators import Annuli, Clouds, _safe_pow, parks_rate, spi_rate
from ..physics.adas import _LOG_T
from ..physics.impurity600 import mass_factors
from ..physics.two_temperature import _AMU, _CHARGE, _MU_ZERO


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DeviceActuatorContext:
    """Fixed mesh geometry, physical plane angles and SI conversion factors."""

    r_q: jax.Array
    z_q: jax.Array
    vol_q: jax.Array
    phi: jax.Array
    period: float
    elem_probes: jax.Array
    elem_geom: jax.Array
    elem_bounds: jax.Array
    vertex: jax.Array
    size: jax.Array
    mode_numbers: jax.Array
    layout: FieldLayout = field(metadata={"static": True})
    n_plane: int = field(metadata={"static": True})
    n_period: int = field(metadata={"static": True})
    n0: float
    central_density: float
    central_mass: float
    time_unit: float
    species: str = field(default="D2", metadata={"static": True})
    mass_ratio: float = 1.0
    # Optional log10(Te) grid and electrons per unit impurity mass density.
    impurity_charge: tuple[jax.Array, jax.Array] | None = None
    search_k: int = field(default=12, metadata={"static": True})

    @property
    def elem_centers(self) -> jax.Array:
        """Physical (R, Z) coordinates of element midpoints (s=0.5, t=0.5)."""
        return self.elem_probes[:, 4]


def _max_box_overlap(bounds: np.ndarray, tol: float = 2e-6) -> int:
    """Exact maximum number of padded element bounding boxes containing any point."""
    lo = bounds[0] - tol
    hi = bounds[1] + tol
    n = len(lo)
    if n == 0:
        return 0
    events = [(float(lo[i, 0]), 0, i) for i in range(n)] + [
        (float(hi[i, 0]), 1, i) for i in range(n)
    ]
    events.sort()
    active: set[int] = set()
    best = 0
    grew = False
    for _, kind, idx in events:
        if kind == 0:
            active.add(idx)
            grew = True
        else:
            if grew and len(active) > best:
                ids = np.fromiter(active, dtype=np.intp, count=len(active))
                y0 = np.sort(lo[ids, 1])
                y1 = np.sort(hi[ids, 1])
                depth = int(
                    np.max(np.arange(1, len(ids) + 1) - np.searchsorted(y1, y0, side="left"))
                )
                best = max(best, depth)
            grew = False
            active.remove(idx)
    return best


def prepare_device_actuators(
    state: Restart,
    *,
    central_density: float | None = None,
    central_mass: float | None = None,
    physics: ReducedMHD | None = None,
) -> DeviceActuatorContext:
    """Tabulate the host cloud quadrature and transfer fixed sampling data once."""
    if physics is not None and (
        not isinstance(physics, ReducedMHD) or physics.layout != state.layout
    ):
        raise ValueError("Expected a matching reduced-MHD layout")
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    norm = None if physics is None else physics.two_temperature or physics.modular

    def scale(name, value, default):
        base = getattr(norm, name, default)
        if value is None:
            value = base
        check_real(value, name, positive=True)
        if norm is not None and value != base:
            raise ValueError(f"Inconsistent plasma {name}")
        return float(value)

    density = scale("central_density", central_density, 1.0)
    mass = scale("central_mass", central_mass, 2.01410177811)
    n0 = density * 1e20
    mesh = _geometry(state)
    h, hs, ht = _quadrature()[1][:3]
    r, z = (h @ mesh).reshape(-1, 2).T
    rs, zs = (hs @ mesh).reshape(-1, 2).T
    rt, zt = (ht @ mesh).reshape(-1, 2).T
    w = np.asarray(gauss4()[1])
    volume = math.tau * r * (rs * zt - rt * zs) * np.tile(np.outer(w, w).ravel(), len(mesh))
    if not len(mesh) or not np.all(np.isfinite(volume) & (volume > 0)):
        raise ValueError("Expected a positive quadrature volume")
    period = math.tau / state.n_period
    phi = period * np.arange(state.n_plane) / state.n_plane
    # Convert the corner values, inward offsets and mixed offsets into the
    # 16 absolute Bézier control points. Their box encloses the entire patch.
    controls = mesh.reshape(-1, 4, 2, 2, 2).cumsum(axis=2).cumsum(axis=3).reshape(-1, 16, 2)
    bounds = np.stack((controls.min(axis=1), controls.max(axis=1)))
    species = "D2"
    mass_ratio = 1.0
    charge = None
    if physics is not None and physics.impurity is not None:
        table = physics.impurity.table
        species = table.species
        if species not in ("D2", "Ne", "Ar"):
            raise ValueError("Injection requires D2, Ne or Ar")
        atom_mass, mass_ratio = mass_factors(species, mass)
        mean = table.charge_moments(10.0**_LOG_T)[0]
        charge = (jax.device_put(_LOG_T), mass / atom_mass * mean)
    probe_1d = np.array([0.1, 0.5, 0.9])
    probe_basis = _basis(np.repeat(probe_1d, 3), np.tile(probe_1d, 3))[0]
    elem_probes = np.einsum("pi,eij->epj", probe_basis, mesh)
    return DeviceActuatorContext(
        r_q=jax.device_put(r),
        z_q=jax.device_put(z),
        vol_q=jax.device_put(volume),
        phi=jax.device_put(phi),
        period=period,
        elem_probes=jax.device_put(elem_probes),
        elem_geom=jax.device_put(mesh),
        elem_bounds=jax.device_put(bounds),
        vertex=jax.device_put(state.vertex),
        size=jax.device_put(state.size),
        mode_numbers=jax.device_put(np.asarray(state.mode_numbers[1:], dtype=float)),
        layout=state.layout,
        n_plane=state.n_plane,
        n_period=state.n_period,
        n0=n0,
        central_density=density,
        central_mass=mass,
        time_unit=math.sqrt(_MU_ZERO * n0 * mass * _AMU),
        species=species,
        mass_ratio=float(mass_ratio),
        impurity_charge=charge,
        search_k=max(1, _max_box_overlap(bounds)),
    )


def _locate(ctx, point):
    """Invert the cubic geometry at one point, trying nearby cells in parallel."""
    k = min(ctx.search_k, len(ctx.elem_probes))
    # Rank bounding-box hits by closest 3x3 interior probe so elongated wedges
    # meeting at a collapsed polar axis always place the containing sector first.
    probe_dist2 = jnp.sum((ctx.elem_probes - point[None, None, :]) ** 2, axis=-1)
    best_probe = jnp.argmin(probe_dist2, axis=1)
    distance2 = jnp.min(probe_dist2, axis=1)
    lo, hi = ctx.elem_bounds
    possible = jnp.all((lo - 1e-6 <= point) & (point <= hi + 1e-6), axis=1)
    cells = jax.lax.top_k(jnp.where(possible, -distance2, -jnp.inf), k)[1]
    patches = ctx.elem_geom[cells]
    grid = jnp.array([0.1, 0.5, 0.9], dtype=jnp.float64)
    probe_uv = jnp.stack((jnp.repeat(grid, 3), jnp.tile(grid, 3)), axis=-1)
    primary = probe_uv[best_probe[cells]]
    # Pair the best interior probe with a near-axis seed (s=0.02) and midpoint
    # so collapsed polar edges converge reliably within sub-millimetre radii.
    near_axis = jnp.stack((jnp.full(k, 0.02, dtype=jnp.float64), primary[:, 1]), axis=-1)
    center = jnp.full((k, 2), 0.5, dtype=jnp.float64)
    init_uv = jnp.concatenate((primary, near_axis, center), axis=0)
    cand_cells = jnp.tile(cells, 3)
    cand_patches = jnp.tile(patches, (3, 1, 1))

    def correction(uv, patch):
        value, (rs, zs), (rt, zt) = cubic_basis(*uv)[:3].reshape(3, 16) @ patch
        dr, dz = point - value
        det = rs * zt - rt * zs
        # On the collapsed edge of a polar cell there is no angular inverse.
        regular = jnp.abs(det) > 1e-14
        step = jnp.stack((zt * dr - rt * dz, rs * dz - zs * dr))
        change = jnp.where(regular, step / jnp.where(regular, det, 1.0), 0.0)
        return change, jnp.hypot(dr, dz)

    def update(_, uv):
        change, _ = jax.vmap(correction)(uv, cand_patches)
        return jnp.clip(uv + jnp.clip(change, -0.5, 0.5), 0.0, 1.0)

    uv = jax.lax.fori_loop(0, 18, update, init_uv)
    _, error = jax.vmap(correction)(uv, cand_patches)
    best = jnp.argmin(error)
    inside = (error[best] <= 1e-6) & (point[0] > 0)
    # One unconstrained Newton correction at the root gives the derivative
    # of the inverse map, independent of the discrete search and clipping.
    seed = jax.lax.stop_gradient(uv[best])
    change, _ = correction(seed, cand_patches[best])
    return cand_cells[best], seed + jnp.where(inside, change, 0.0), inside


def sample_plasma_device(
    ctx: DeviceActuatorContext, values: jax.Array, positions: jax.Array, *, electron_density=False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample normalized rho, electron temperature in eV and a mesh hit mask.

    Positions are rows of (R, Z, phi). Misses return zero density and temperature.
    With electron_density=True, use the transported impurity charge for SPI 2–3
    when the context was prepared with impurity physics.
    """
    values = jnp.asarray(values)
    layout = ctx.layout

    def sample(position):
        cell, uv, inside = _locate(ctx, position[:2])
        basis = cubic_basis(*uv)[0] * ctx.size[cell]
        angle = ctx.mode_numbers * position[2]
        pairs = jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
        modes = jnp.concatenate((jnp.ones(1), pairs.ravel()))
        local = values[ctx.vertex[cell]]

        def interpolate(index):
            return jnp.einsum("vd,vhd,h->", basis, local[..., index], modes)

        rho = jnp.maximum(interpolate(layout.rho), 0.0)
        te = interpolate(layout.te) if layout.two_temperature else 0.5 * interpolate(layout.ti)
        ev = jnp.maximum(te, 0.0) / (_CHARGE * _MU_ZERO * ctx.n0)
        if ctx.impurity_charge is not None:
            charge = jnp.interp(jnp.log10(jnp.maximum(ev, 1.0)), *ctx.impurity_charge)
            alpha = jnp.where(ev >= 1, charge, 0.0) - 1
            ne = rho + alpha * jnp.maximum(interpolate(layout.rhoimp), 0.0)
            rho = jnp.where(electron_density, jnp.maximum(ne, 0.0), rho)
        return jnp.where(inside, rho, 0.0), jnp.where(inside, ev, 0.0), inside

    return jax.vmap(sample)(jnp.asarray(positions))


class PelletBuffer(NamedTuple):
    """Fixed-capacity pellet state. The leading dimension indexes launch slots.

    Positions are (R, Z, phi) in m, m, rad and velocities (v_R, v_Z, v_phi)
    in m/s. Radius and width are in m, delta_phi in rad, density in atoms/m³.
    Fraction is the impurity atomic fraction and width_ratio sets a lower
    bound on cloud width in multiples of the pre-ablation pellet radius.
    """

    position: jax.Array
    velocity: jax.Array
    radius: jax.Array
    width: jax.Array
    delta_phi: jax.Array
    active: jax.Array
    density: jax.Array
    fraction: jax.Array
    width_ratio: jax.Array

    @classmethod
    def empty(cls, capacity: int, *, width=0.1, delta_phi=1.0, density=5.958e28):
        """Allocate inactive slots, retaining the given defaults for launches."""
        if capacity < 0:
            raise ValueError("Expected nonnegative pellet capacity")
        vectors = jnp.zeros((capacity, 3), dtype=jnp.float64)
        zeros = jnp.zeros(capacity, dtype=jnp.float64)
        return cls(
            vectors,
            vectors,
            zeros,
            jnp.full_like(zeros, width),
            jnp.full_like(zeros, delta_phi),
            jnp.zeros(capacity, dtype=bool),
            jnp.full_like(zeros, density),
            zeros,
            zeros,
        )

    @classmethod
    def from_pellets(cls, pellets, capacity=None):
        """Pack launched host Pellets or a mapping of field arrays, padding with empty slots.

        Supply position, velocity and radius in an array mapping. Active defaults
        to positive radius. Schedule launches separately and select one ablation
        law and field at step time, independent of the host pellets' settings.
        """
        if isinstance(pellets, cls):
            data = pellets._asdict()
        elif isinstance(pellets, Mapping):
            data = dict(pellets)
        else:
            pellets = tuple(pellets)
            if not pellets:
                return cls.empty(0 if capacity is None else capacity)
            data = {
                name: [getattr(p, name) for p in pellets]
                for name in cls._fields
                if name != "active"
            }
        if not {"position", "velocity", "radius"} <= data.keys() <= set(cls._fields):
            raise ValueError("Expected pellet arrays including position, velocity and radius")
        radius = jnp.atleast_1d(jnp.asarray(data["radius"]))
        count = len(radius)
        data.setdefault("active", radius > 0)
        if capacity is not None and capacity < count:
            raise ValueError("Pellet count exceeds capacity")
        result = cls.empty(count if capacity is None else capacity)
        return result._replace(
            **{
                name: getattr(result, name).at[:count].set(jnp.asarray(column))
                for name, column in data.items()
            }
        )


def launch_pellet(
    pellets: PelletBuffer,
    slot: jax.Array,
    position,
    velocity,
    radius,
    *,
    width=None,
    delta_phi=None,
    fraction=0.0,
) -> PelletBuffer:
    """Launch into a chosen slot, keeping its density, width ratio and omitted widths."""

    def set_slot(array, value):
        return array if value is None else array.at[slot].set(jnp.asarray(value))

    return pellets._replace(
        position=set_slot(pellets.position, position),
        velocity=set_slot(pellets.velocity, velocity),
        radius=set_slot(pellets.radius, radius),
        width=set_slot(pellets.width, width),
        delta_phi=set_slot(pellets.delta_phi, delta_phi),
        fraction=set_slot(pellets.fraction, fraction),
        active=set_slot(pellets.active, radius > 0.0),
    )


def fly_pellets(position, velocity, seconds) -> tuple[jax.Array, jax.Array]:
    """Ballistic flight at constant Cartesian velocity in a moving cylindrical basis."""
    r, z, phi = jnp.moveaxis(jnp.asarray(position), -1, 0)
    vr, vz, vp = jnp.moveaxis(jnp.asarray(velocity), -1, 0)
    x, y = r + vr * seconds, vp * seconds
    # Empty slots at the origin have no angle. Avoid atan2(0, 0) even in
    # masked branches, since its reverse derivative would contaminate dt.
    origin = (x == 0) & (y == 0)
    x = jnp.where(origin, 1.0, x)
    angle = jnp.arctan2(y, x)
    radius = jnp.where(origin, 0.0, jnp.hypot(x, y))
    c, s = jnp.cos(angle), jnp.sin(angle)
    return (
        jnp.stack((radius, z + vz * seconds, (phi + angle) % math.tau), axis=-1),
        jnp.stack((vr * c + vp * s, vz, vp * c - vr * s), axis=-1),
    )


def _angular(ctx, phi0, delta_phi):
    """Periodic toroidal Gaussian with unit discrete plane mean."""
    distance = (ctx.phi - phi0[:, None] + ctx.period / 2) % ctx.period - ctx.period / 2
    log_shape = -((distance / delta_phi[:, None]) ** 2)
    angular = jnp.exp(log_shape - jnp.max(log_shape, axis=1, keepdims=True))
    return angular / jnp.mean(angular, axis=1, keepdims=True)


def _resolve_species_and_ratio(ctx, species, mass_ratio):
    resolved_species = ctx.species if species is None else species
    if resolved_species not in ("D2", "Ne", "Ar"):
        raise ValueError("Injection requires D2, Ne or Ar")
    if mass_ratio is not None:
        resolved_ratio = mass_ratio
    elif resolved_species == ctx.species:
        resolved_ratio = ctx.mass_ratio
    else:
        resolved_ratio = (
            1.0 if resolved_species == "D2" else mass_factors(resolved_species, ctx.central_mass)[1]
        )
    return resolved_species, resolved_ratio


def _clouds(ctx, positions, widths, delta_phis, atoms, dt, fractions, mass_ratio):
    r, z, phi0 = positions.T
    # Use finite denominators even for zero-filled padding or off-mesh slots.
    # Keep zero-atom resolved slots active so closed gas valves retain their
    # exact linear rate derivative.
    enabled = (widths > 0) & (delta_phis > 0)
    widths = jnp.where(widths > 0, widths, 1.0)
    delta_phis = jnp.where(delta_phis > 0, delta_phis, 1.0)
    distance2 = (ctx.r_q[:, None] - r) ** 2 + (ctx.z_q[:, None] - z) ** 2
    integral = ctx.vol_q @ jnp.exp(-distance2 / widths**2)
    # The host rejects clouds below this quadrature overlap. Device loads
    # instead mask unresolved rows without changing the buffer shape.
    resolved = enabled & (integral >= 1e-100)
    scale = jnp.where(resolved, ctx.n0 * dt * integral, 1.0)
    deposited = jnp.where(resolved, atoms, 0.0)
    peaks = (deposited / scale)[:, None] * _angular(ctx, phi0, delta_phis)
    clouds = Clouds(
        r, z, widths, peaks * (1 - fractions)[:, None], peaks * (fractions / mass_ratio)[:, None]
    )
    return clouds, deposited


def step_pellets(
    ctx: DeviceActuatorContext,
    values: jax.Array,
    pellets: PelletBuffer,
    dt: float | jax.Array,
    *,
    model: int | str = "parks",
    species: str | None = None,
    field: float | jax.Array = 0.0,
    mass_ratio: float | None = None,
) -> tuple[PelletBuffer, Clouds, jax.Array]:
    """Fly, sample and ablate over normalized dt, returning state, loads and atoms lost.

    Use static model and species, with one field value or a value per pellet.
    When omitted, species and mass_ratio default to the context prepared from
    physics (or pure D2 with ratio 1.0). A cloud that misses mesh quadrature
    deposits nothing and retains its inventory.
    """
    resolved_species, resolved_ratio = _resolve_species_and_ratio(ctx, species, mass_ratio)
    active = pellets.active & (pellets.radius > 0)
    h = ctx.time_unit * dt
    midpoint, _ = fly_pellets(pellets.position, pellets.velocity, h / 2)
    rho, te_ev, inside = sample_plasma_device(
        ctx, values, midpoint, electron_density=model in (2, 3)
    )
    if model == "parks":
        rate = parks_rate(
            pellets.radius, rho * ctx.n0, te_ev, ctx.central_density, ctx.central_mass
        )
    else:
        rate = spi_rate(
            pellets.radius,
            rho * ctx.n0,
            te_ev,
            model=model,
            species=resolved_species,
            field=field,
            fraction=pellets.fraction,
        )
    inventory = 4 * math.pi / 3 * pellets.radius**3 * pellets.density
    atoms = jnp.where(active & inside, jnp.minimum(inventory, rate * h), 0.0)
    width = jnp.maximum(pellets.width, pellets.width_ratio * pellets.radius)
    clouds, atoms = _clouds(
        ctx, midpoint, width, pellets.delta_phi, atoms, dt, pellets.fraction, resolved_ratio
    )
    remaining = jnp.maximum(inventory - atoms, 0.0)
    radius = pellets.radius * _safe_pow(remaining / jnp.where(inventory > 0, inventory, 1.0), 1 / 3)
    position, velocity = fly_pellets(pellets.position, pellets.velocity, h)
    updated = pellets._replace(
        position=jnp.where(active[:, None], position, pellets.position),
        velocity=jnp.where(active[:, None], velocity, pellets.velocity),
        radius=radius,
        active=active & (radius > 0),
    )
    return updated, clouds, atoms


def gas_clouds(
    ctx: DeviceActuatorContext,
    positions: jax.Array,
    widths: jax.Array,
    delta_phis: jax.Array,
    rates: jax.Array,
    dt: float | jax.Array,
    *,
    fractions: jax.Array | None = None,
    species: str | None = None,
    mass_ratio: float | None = None,
) -> Clouds:
    """Normalize gas ports at (R, Z, phi) with rates in atoms/s over JOREK dt.

    Negative rates and clouds missing the mesh quadrature give zero loads.
    Zero rates give zero load while preserving the exact right-hand rate
    derivative for gradient-based valve control. When omitted, species and
    mass_ratio default to the context prepared from physics.
    """
    _, resolved_ratio = _resolve_species_and_ratio(ctx, species, mass_ratio)
    positions = jnp.asarray(positions)
    if fractions is None:
        fractions = 0.0
    widths, delta_phis, rates, fractions, _ = jnp.broadcast_arrays(
        widths, delta_phis, rates, fractions, positions[:, 0]
    )
    atoms = jnp.where(rates >= 0.0, rates, 0.0) * (ctx.time_unit * dt)
    return _clouds(ctx, positions, widths, delta_phis, atoms, dt, fractions, resolved_ratio)[0]


def eccd_annuli(
    ctx: DeviceActuatorContext,
    r_geo: jax.Array,
    radius: jax.Array,
    width: jax.Array,
    current: jax.Array,
    heat: jax.Array | None = None,
    *,
    phi0: jax.Array | None = None,
    delta_phi: jax.Array | None = None,
    harmonic: int | None = None,
    phase: jax.Array | None = None,
) -> Annuli:
    """Annular ECCD and co-located heating in normalized JOREK units.

    By default the drive is axisymmetric. Supply phi0 and delta_phi for a
    periodic Gaussian of unit plane mean, or a physical harmonic and optional
    phase in radians for O-point modulation 1 + cos(harmonic * phi - phase).
    The harmonic must be a positive multiple of n_period resolved below
    Nyquist by n_plane so the discrete plane mean stays exactly unity.
    """
    r_geo, radius, width, current, heat = jnp.broadcast_arrays(
        r_geo, radius, width, jnp.atleast_1d(current), 0.0 if heat is None else heat
    )
    toroidal = None
    if phi0 is not None or delta_phi is not None:
        if phi0 is None or delta_phi is None or harmonic is not None or phase is not None:
            raise ValueError("Gaussian ECCD requires phi0 and delta_phi alone")
        toroidal = _angular(
            ctx, jnp.broadcast_to(phi0, current.shape), jnp.broadcast_to(delta_phi, current.shape)
        )
    elif harmonic is not None:
        if isinstance(harmonic, bool) or not isinstance(harmonic, Integral) or harmonic <= 0:
            raise ValueError("ECCD harmonic must be a positive integer")
        if harmonic % ctx.n_period != 0:
            raise ValueError("ECCD harmonic must be a multiple of n_period")
        if 2 * (harmonic // ctx.n_period) >= ctx.n_plane:
            raise ValueError("n_plane must resolve both components of the ECCD harmonic")
        phase = jnp.broadcast_to(0.0 if phase is None else phase, current.shape)
        toroidal = 1.0 + jnp.cos(harmonic * ctx.phi - phase[:, None])
    elif phase is not None:
        raise ValueError("ECCD phase requires a harmonic")
    return Annuli(r_geo, radius, width, current, heat, toroidal)


def merge_clouds(*clouds_list: Clouds | None) -> Clouds | None:
    """Concatenate pellet and gas rows, ignoring absent sources."""
    clouds = [c for c in clouds_list if c is not None]
    if not clouds:
        return None
    return jax.tree.map(lambda *columns: jnp.concatenate(columns, axis=0), *clouds)
