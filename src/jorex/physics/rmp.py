"""Time-dependent resonant magnetic perturbations on a fixed boundary."""

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..core.mesh import BoundaryRegion

_TARGETS = (
    BoundaryRegion.LOWER_INNER_TARGET,
    BoundaryRegion.LOWER_OUTER_TARGET,
    BoundaryRegion.UPPER_INNER_TARGET,
    BoundaryRegion.UPPER_OUTER_TARGET,
)


def boundary_nodes(state):
    """JOREK profile order, before sorting edges for a boundary traversal.

    grids/mod_boundary.f90 assigns a boundary index on first encounter,
    scanning the four directed sides of each element. Node storage order
    need not follow the limiter, particularly on a rectangular grid.
    For a tagged mesh, traverse physical edges across all regions together.
    """
    nodes = {}
    wall = state.boundary != 0
    for cell, vertices in enumerate(state.vertex):
        for i, a in enumerate(vertices):
            b = vertices[(i + 1) % 4]
            if state.boundary_regions is not None and not state.boundary_regions[cell, i]:
                continue
            if wall[a] and wall[b]:
                nodes[a] = nodes[b] = None
    if not nodes or len(nodes) != np.count_nonzero(wall):
        raise ValueError("Expected a closed limiter of boundary nodes")
    return np.fromiter(nodes, dtype=np.int32)


def _read_table(path):
    with Path(path).open() as file:
        data = np.loadtxt(
            (line.replace("d", "e").replace("D", "E") for line in file),
            ndmin=2,
            comments=("!", "#"),
        )
    if data.shape[1] != 3 or not len(data) or not np.isfinite(data).all():
        raise ValueError(f"Expected three finite RMP columns in {path}")
    return data


@dataclass(frozen=True, eq=False)
class RMP:
    """Boundary flux values and physical derivatives for consecutive stored pairs.

    Each cosine and sine array has shape (modes, boundary nodes, 3) with
    columns (psi, dpsi/dR, dpsi/dZ) in boundary_nodes order. One mode can
    omit the first dimension. first_mode=1 drives the first Fourier pair,
    whose physical toroidal mode number is state.mode_numbers[1].

    The default sigmoid runs from zero to exactly one over ramp_up_time.
    The 'linear' ramp has constant slope. The 'jorek' option reproduces
    the reference's explicit time integration and first-node cutoff.
    With exclude_targets=True, supply the same full tables. The drive
    skips all target traces and monitors the first remaining wall value.
    In full MHD (Models 710 and 750), driven harmonics follow upstream's
    wall rule and still release the remaining magnetic boundary degrees
    (including normal derivatives of A3) while keeping target A3 value
    and tangential derivative increments zero.
    """

    cosine: np.ndarray
    sine: np.ndarray
    first_mode: int = 1
    growth_rate: float = 0.011
    ramp_up_time: float = 1000.0
    start_time: float = 0.0
    ramp: str = "sigmoid"
    exclude_targets: bool = False

    def __post_init__(self):
        if not isinstance(self.exclude_targets, bool):
            raise TypeError("exclude_targets must be a boolean")
        for key in ("cosine", "sine"):
            table = np.array(getattr(self, key), dtype=np.float64, copy=True)
            if table.ndim == 2:
                table = table[None]
            if (
                table.ndim != 3
                or not table.size
                or table.shape[2] != 3
                or not np.isfinite(table).all()
            ):
                raise ValueError("Expected finite RMP tables of flux and its R,Z derivatives")
            table.setflags(write=False)
            object.__setattr__(self, key, table)
        if self.cosine.shape != self.sine.shape:
            raise ValueError("RMP cosine and sine profiles must have the same shape")
        if (
            isinstance(self.first_mode, bool)
            or not isinstance(self.first_mode, Integral)
            or self.first_mode <= 0
        ):
            raise ValueError("Expected a positive first RMP mode")
        if self.ramp not in ("jorek", "sigmoid", "linear"):
            raise ValueError("Expected a jorek, sigmoid or linear RMP ramp")
        for name in ("growth_rate", "ramp_up_time", "start_time"):
            x = getattr(self, name)
            if (
                isinstance(x, bool)
                or not isinstance(x, Real)
                or not np.isfinite(x)
                or (name != "start_time" and x <= 0)
            ):
                raise ValueError(f"Invalid RMP {name}")

    @classmethod
    def from_files(cls, cosine, sine, *, modes=1, **options):
        """Read the two three-column files used by read_RMP_profiles.f90."""
        if type(modes) is not int or modes < 1:
            raise ValueError("Expected a positive RMP harmonic count")

        def read(path):
            data = _read_table(path)
            if len(data) % modes:
                raise ValueError(f"Unequal RMP harmonic blocks in {path}")
            return data.reshape(modes, -1, 3)

        return cls(read(cosine), read(sine), **options)

    @property
    def first_slot(self):
        return 2 * int(self.first_mode) - 1

    @property
    def n_channels(self) -> int:
        """One increment per real Fourier slot, in cosine/sine pair order."""
        return 2 * len(self.cosine)

    def _slots(self, n_tor):
        end = self.first_slot + self.n_channels
        if n_tor is not None and end > n_tor:
            raise ValueError("RMP spectrum exceeds the available Fourier pairs")
        return np.arange(self.first_slot, end, dtype=np.int32)

    def increment(self, time, dt, *, wall_flux=0.0, node_index=0):
        """Fraction of the specified perturbation to add on this step."""
        t = jnp.asarray(time, dtype=jnp.float64) - self.start_time
        dt = jnp.asarray(dt, dtype=jnp.float64)
        length = self.ramp_up_time
        rate = self.growth_rate
        if self.ramp == "jorek":
            signal = jax.nn.sigmoid(rate * (t - 0.5 * length)) - jax.nn.sigmoid(
                -0.5 * rate * length
            )
            change = dt * (rate * signal * (1.0 - signal) + 1.0e-6)
            return jnp.where(jnp.abs(wall_flux) <= abs(self.cosine[0, node_index, 0]), change, 0.0)

        def target(elapsed):
            fraction = jnp.clip(elapsed / length, 0.0, 1.0)
            if self.ramp == "linear":
                return fraction
            # Use the odd part of the sigmoid to avoid subtracting
            # nearly equal probabilities for shallow ramps.
            half = 0.25 * rate * length
            if half < 1.0e-8:
                return fraction
            return 0.5 * (1 + jnp.tanh(half * (2 * fraction - 1)) / np.tanh(half))

        return target(t + dt) - target(t)

    def _project(self, state, nodes):
        """Project physical profile slopes onto the boundary's cubic tangents."""
        if self.cosine.shape[1] != len(nodes):
            raise ValueError(f"Expected {len(nodes)} boundary nodes per RMP harmonic")
        slots = self._slots(state.n_tor)
        # Interleave cosine and sine and retain only value and tangential
        # derivative constraints. A corner uses both derivatives.
        tables = np.stack((self.cosine, self.sine), axis=1).reshape(len(slots), len(nodes), 3)
        which, dof = np.nonzero(state.boundary[nodes, None] & np.array([3, 1, 2]))
        directions = state.x[nodes[which], dof]
        derivatives = np.einsum("mni,ni->mn", tables[:, which, 1:], directions)
        flux = np.where(dof[None] == 0, tables[:, which, 0], derivatives)
        rows = state.index[nodes[which], dof]
        monitor_pos = 0
        if self.exclude_targets:
            if state.boundary_regions is None:
                raise ValueError("exclude_targets requires labeled diverted boundary regions")
            cells, sides = np.nonzero(np.isin(state.boundary_regions, _TARGETS))
            ends = state.vertex[cells[:, None], np.stack((sides, (sides + 1) % 4), axis=1)]
            tangents = 1 + sides[:, None] % 2
            # A junction shares its value with the target, but its other
            # tangent still controls the adjacent wall segment.
            target_dofs = np.stack((state.index[ends, 0], state.index[ends, tangents]))
            keep = ~np.isin(rows, target_dofs)
            if not np.any(keep):
                raise ValueError("exclude_targets leaves no driven boundary degrees of freedom")
            rows, flux = rows[keep], flux[:, keep]
            wall = which[keep & (dof == 0)]
            if len(wall):
                monitor_pos = int(wall[0])
            elif self.ramp == "jorek":
                raise ValueError("The jorek ramp needs a non-target boundary value")
        width = state.n_tor * len(state.fields)
        indices = width * rows + slots[:, None]
        return indices, flux, (int(nodes[monitor_pos]), monitor_pos)

    def prepare(self, state) -> "_BoundaryLoad":
        """Prepare independent cosine and sine increments for each mode."""
        indices, flux, monitor = self._project(state, boundary_nodes(state))
        # Each control acts on one contiguous block in the flattened load.
        basis = np.zeros((self.n_channels, *flux.shape), dtype=np.float64)
        channels = np.arange(self.n_channels)
        basis[channels, channels] = flux
        return _BoundaryLoad(
            self,
            jax.device_put(indices.ravel()),
            jax.device_put(basis.reshape(self.n_channels, -1)),
            (monitor,),
            jax.device_put(flux.ravel()),
        )


@dataclass(frozen=True, eq=False)
class RMPBasis:
    """Independently weighted coil profiles, possibly driving overlapping modes.

    Each channel drives its complete RMP table with a single increment.
    Without explicit increments each profile follows its own ramp; open-loop
    'jorek' ramps cannot share a driven Fourier slot with another channel
    because the JOREK cutoff monitors total wall flux in that slot.
    """

    channels: tuple[RMP, ...]

    def __post_init__(self):
        channels = tuple(self.channels)
        if not channels:
            raise ValueError("RMPBasis requires at least one channel")
        if not all(isinstance(ch, RMP) for ch in channels):
            raise TypeError("RMPBasis channels must be RMP profiles")
        object.__setattr__(self, "channels", channels)

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def _slots(self, n_tor) -> np.ndarray:
        return np.unique(np.concatenate([ch._slots(n_tor) for ch in self.channels]))

    def prepare(self, state) -> "_BoundaryLoad":
        """Combine projected coil profiles in a shared boundary index space."""
        nodes = boundary_nodes(state)
        profiles = [ch._project(state, nodes) for ch in self.channels]
        indices = np.unique(np.concatenate([idx.ravel() for idx, _, _ in profiles]))
        basis = np.zeros((self.n_channels, len(indices)), dtype=np.float64)
        for row, (idx, flux, _) in zip(basis, profiles, strict=True):
            np.add.at(row, np.searchsorted(indices, idx), flux)
        monitors = tuple(monitor for _, _, monitor in profiles)
        channel_slots = [set(ch._slots(state.n_tor).tolist()) for ch in self.channels]
        jorek_overlap = any(
            ch.ramp == "jorek"
            and any(ch.first_slot in other for j, other in enumerate(channel_slots) if j != i)
            for i, ch in enumerate(self.channels)
        )
        return _BoundaryLoad(
            self,
            jax.device_put(indices),
            jax.device_put(basis),
            monitors,
            jorek_overlap=jorek_overlap,
        )


@dataclass(frozen=True)
class _BoundaryLoad:
    rmp: RMP | RMPBasis
    indices: jax.Array
    flux_basis: jax.Array
    monitors: tuple[tuple[int, int], ...]
    flux: jax.Array | None = None
    jorek_overlap: bool = False

    @property
    def node(self):
        return self.monitors[0][0]

    @property
    def n_channels(self) -> int:
        return self.rmp.n_channels

    @property
    def allow_scalar(self) -> bool:
        return isinstance(self.rmp, RMP) or self.n_channels == 1

    def resolve_delta(self, rmp_delta):
        delta = jnp.asarray(rmp_delta, dtype=jnp.float64)
        if delta.ndim == 0 and self.allow_scalar:
            return jnp.broadcast_to(delta, (self.n_channels,))
        if delta.shape != (self.n_channels,):
            raise ValueError(f"Expected rmp_delta shape ({self.n_channels},), got {delta.shape}")
        return delta

    def apply(self, rhs, values, time, dt, *, rmp_delta=None):
        def amplitude(ch, monitor):
            node, pos = monitor
            return ch.increment(
                time, dt, wall_flux=values[node, ch.first_slot, 0, 0], node_index=pos
            )

        # The matrix already has the 1e12 diagonal boundary penalty on
        # nonzero harmonics. Preserve the scalar ramp's multiplication order.
        if rmp_delta is not None:
            delta = self.resolve_delta(rmp_delta)
        elif isinstance(self.rmp, RMP):
            load = 1.0e12 * amplitude(self.rmp, self.monitors[0]) * self.flux
            return jnp.asarray(rhs).at[self.indices].add(load)
        else:
            if self.jorek_overlap:
                raise ValueError(
                    "RMPBasis open-loop 'jorek' ramp cannot separate overlapping channels in the "
                    "same slot; pass rmp_delta or use 'sigmoid' or 'linear' ramps"
                )
            delta = jnp.stack(
                [
                    amplitude(ch, monitor)
                    for ch, monitor in zip(self.rmp.channels, self.monitors, strict=True)
                ]
            )
        return jnp.asarray(rhs).at[self.indices].add(1.0e12 * (delta @ self.flux_basis))
