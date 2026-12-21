"""Time-dependent resonant magnetic perturbations on a fixed limiter."""

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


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
    """

    cosine: np.ndarray
    sine: np.ndarray
    first_mode: int = 1
    growth_rate: float = 0.011
    ramp_up_time: float = 1000.0
    start_time: float = 0.0
    ramp: str = "sigmoid"

    def __post_init__(self):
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

    def _slots(self, n_tor):
        end = self.first_slot + 2 * len(self.cosine)
        if n_tor is not None and end > n_tor:
            raise ValueError("RMP spectrum exceeds the available Fourier pairs")
        return np.arange(self.first_slot, end, dtype=np.int32)

    def increment(self, time, dt, *, wall_flux=0.0):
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
            return jnp.where(jnp.abs(wall_flux) <= abs(self.cosine[0, 0, 0]), change, 0.0)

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

    def prepare(self, state):
        """Project physical profile slopes onto the limiter's cubic tangents."""
        nodes = boundary_nodes(state)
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
        width = state.n_tor * len(state.fields)
        indices = width * state.index[nodes[which], dof] + slots[:, None]
        return _BoundaryLoad(
            self, int(nodes[0]), jax.device_put(indices.ravel()), jax.device_put(flux.ravel())
        )


@dataclass(frozen=True)
class _BoundaryLoad:
    rmp: RMP
    node: int
    indices: jax.Array
    flux: jax.Array

    def apply(self, rhs, values, time, dt):
        amplitude = self.rmp.increment(
            time, dt, wall_flux=values[self.node, self.rmp.first_slot, 0, 0]
        )
        # The matrix already has the 1e12 diagonal boundary penalty on
        # nonzero harmonics. This is a prescribed increment, not a source
        # integrated over the element volume.
        return jnp.asarray(rhs).at[self.indices].add(1.0e12 * amplitude * self.flux)
