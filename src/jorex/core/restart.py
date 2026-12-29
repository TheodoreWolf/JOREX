"""Read the cubic elements and plasma state of JOREK HDF5 restarts."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .fourier import physical_modes, validate_spectrum
from .layout import (
    FIELDS,
    FULL_FIELDS,
    MODEL_FIELDS,
    FieldLayout,
    field_layout,
    thermal_indices,
)
from .mesh import _validate_regions

__all__ = [
    "FIELDS",
    "FULL_FIELDS",
    "MODEL_FIELDS",
    "CubicRefinement",
    "FieldLayout",
    "Restart",
    "field_layout",
    "load_restart",
    "thermal_indices",
]


@dataclass(frozen=True)
class CubicRefinement:
    """Constraints on the current leaves. Triples are zero-based (low, high, midpoint)."""

    polar_axis: bool
    hanging: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Restart:
    """Host arrays in Fortran logical axis order with zero-based vertex IDs."""

    values: np.ndarray  # node, harmonic, degree, field
    deltas: np.ndarray  # same layout, prior solution increments
    x: np.ndarray  # node, degree, (R, Z)
    vertex: np.ndarray  # element, vertex
    size: np.ndarray  # element, vertex, degree
    boundary: np.ndarray  # node
    index: np.ndarray  # node, degree -> global block, shared at the axis
    index_now: int
    n_tor: int
    n_period: int
    n_plane: int
    t_now: float
    tstep: float
    model: int = 199
    fprof_eq: np.ndarray | None = None  # R B_phi in the initial equilibrium
    initial_flux_width: float | None = None  # initial boundary minus axis flux
    # A new JOREK process reconstructs the previous Gear step from the
    # timestamps. Save this difference only if it differs from tstep.
    restart_tstep: float | None = None
    neutrals: bool = False
    modes: tuple[int, ...] | None = None  # physical numbers including zero, or consecutive
    regions: np.ndarray | None = None  # element
    boundary_regions: np.ndarray | None = None  # element, directed edge
    impurities: bool = False
    refinement: CubicRefinement | None = None

    def __post_init__(self):
        # JAX requires hashable static metadata even for manually built states.
        if self.modes is not None and not isinstance(self.modes, tuple):
            object.__setattr__(self, "modes", tuple(self.modes))

    @property
    def mode_numbers(self) -> tuple[int, ...]:
        return physical_modes(self.n_tor, self.n_period, self.modes)

    @property
    def layout(self) -> FieldLayout:
        return FieldLayout.from_width(
            self.model, self.values.shape[-1], neutrals=self.neutrals, impurities=self.impurities
        )

    @property
    def full_mhd(self) -> bool:
        return self.model in (710, 750)

    @property
    def layout_model(self) -> int:
        return self.layout.layout_model

    @property
    def fields(self) -> tuple[str, ...]:
        return self.layout.fields


def _read(file, name, shape=(), *, integer=False):
    # The Fortran HDF5 interface reverses the axes seen by h5py. JOREK
    # also writes a scalar as a rank-one dataset of length one.
    if name not in file:
        raise ValueError(f"Missing restart dataset {name}")
    dataset = file[name]
    if dataset.shape != shape[::-1] and not (shape == () and dataset.shape == (1,)):
        raise ValueError(f"{name}: expected HDF5 shape {shape[::-1]}, got {dataset.shape}")
    if integer:
        if dataset.dtype.kind not in "iu":
            raise ValueError(f"{name}: expected integers, got {dataset.dtype}")
    elif dataset.dtype.kind != "f" or dataset.dtype.itemsize != 8:
        raise ValueError(f"{name}: expected float64, got {dataset.dtype}")
    array = np.asarray(dataset[()]).T
    if not integer and not np.isfinite(array).all():
        raise ValueError(f"{name}: non-finite data")
    if not shape:
        return array.item()
    return np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("="))


def _initial_width(file, index_now):
    """Recover the original flux normalization, even after the axis has moved."""
    if "initial_flux_width" in file:
        width = _read(file, "initial_flux_width")
    elif index_now == 0:
        # At initialization the first history sample does not yet exist.
        # The first advance derives it from the equilibrium itself.
        return None
    else:
        if "psi_bnd_t" not in file or "psi_axis_t" not in file:
            raise ValueError("Missing model 710 initial flux history")
        boundary = _read(file, "psi_bnd_t", (index_now,))[0]
        axis = _read(file, "psi_axis_t", (index_now,))[0]
        width = float(boundary) - float(axis)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Expected a finite positive initial flux width")
    return width


def _restart_tstep(file, index_now, t_now, tstep):
    if "restart_tstep" in file:
        if index_now < 2 or "xtime" in file:
            raise ValueError("Inconsistent restart_tstep history")
        previous = _read(file, "restart_tstep")
    elif index_now >= 2 and "xtime" in file:
        times = _read(file, "xtime", (index_now,))
        if times[-1] != t_now:
            raise ValueError("Last xtime does not match t_now")
        previous = t_now - float(times[-2])
    else:
        # Old compact checkpoints and the first two states use tstep.
        return None
    if not np.isfinite(previous) or previous <= 0:
        raise ValueError("Expected a finite positive restart_tstep")
    return previous if previous != tstep else None


def _read_refinement(file, nodes):
    # Native JOREK refinement includes inactive parents and a different
    # numbering of constrained nodes. Never evolve those as independent leaves.
    if ("n_sons" in file and np.any(file["n_sons"][()])) or (
        "constrained" in file and np.any(file["constrained"][()] == b"T")
    ):
        raise ValueError("Native JOREK refinement trees are unsupported")
    if "jorex_hanging" not in file and "jorex_polar_axis" not in file:
        return None
    axis = _read(file, "jorex_polar_axis", integer=True)
    data = file.get("jorex_hanging")
    if (
        axis not in (0, 1)
        or not isinstance(data, h5py.Dataset)
        or data.ndim != 2
        or data.shape[1] > nodes
    ):
        raise ValueError("Invalid cubic refinement metadata")
    triples = _read(file, "jorex_hanging", (data.shape[1], 3), integer=True)
    if np.any((triples < 1) | (triples > nodes)):
        raise ValueError("Out-of-range hanging node IDs")
    return CubicRefinement(bool(axis), tuple(map(tuple, (triples - 1).tolist())))


def _flag_enabled(file, name):
    if name not in file or not isinstance(file[name], h5py.Dataset):
        return False
    for item in np.atleast_1d(np.asarray(file[name][()])).ravel():
        if isinstance(item, (bool, np.bool_)) and bool(item):
            return True
        if isinstance(item, (bytes, np.bytes_)) and item.strip().upper() == b"T":
            return True
        if isinstance(item, str) and item.strip().upper() == "T":
            return True
    return False


def load_restart(
    path: str | Path,
    *,
    neutrals: bool | None = None,
    impurities: bool | None = None,
    allow_particles: bool = False,
    allow_freeboundary: bool = False,
) -> Restart:
    """Read a cubic, axisymmetric-geometry restart on the host.

    For unmarked eight-field Model 600 or nine-field Model 750 files,
    pass neutrals=True for a shared T and rhon. The default is Ti and Te.
    Pass impurities=True for any unmarked file containing rhoimp. For
    shared T with both extra fields, pass both switches explicitly.

    Checkpoints with particle groups require load_kinetic_checkpoint,
    RunawayTracker.from_checkpoint, ParticleTracker.from_checkpoint, or
    allow_particles=True. Free-boundary JOREK restarts require
    FreeBoundary.restart or allow_freeboundary=True.
    """
    if not isinstance(allow_particles, bool):
        raise TypeError("allow_particles must be boolean")
    if not isinstance(allow_freeboundary, bool):
        raise TypeError("allow_freeboundary must be boolean")
    with h5py.File(path, "r") as file:
        if not allow_particles:
            if "particle_groups" in file:
                raise ValueError(
                    "Checkpoint contains particle groups; use "
                    "ParticleTracker.from_checkpoint or pass allow_particles=True"
                )
            if "kinetic_neutrals" in file:
                raise ValueError(
                    "Checkpoint contains kinetic neutral markers; use "
                    "load_kinetic_checkpoint or pass allow_particles=True"
                )
            if "runaways" in file:
                raise ValueError(
                    "Checkpoint contains runaway markers; use "
                    "RunawayTracker.from_checkpoint or pass allow_particles=True"
                )
        if not allow_freeboundary and (_flag_enabled(file, "freeboundary") or "wall_curr" in file):
            raise ValueError(
                "Restart uses free-boundary vacuum coupling; use FreeBoundary.restart "
                "or pass allow_freeboundary=True"
            )

        def metadata(name):
            return _read(file, name, integer=True)

        version = metadata("rst_hdf5_version") if "rst_hdf5_version" in file else 0
        if version not in (0, 1, 2):
            raise ValueError(f"Unsupported rst_hdf5_version={version}")
        model = metadata("jorek_model")
        width = metadata("n_var")
        marker = file.attrs.get("jorex_neutrals")
        if neutrals is None:
            neutrals = bool(marker) if marker is not None else None
        elif not isinstance(neutrals, bool):
            raise TypeError("neutrals must be boolean")
        elif marker is not None and bool(marker) != neutrals:
            raise ValueError("Neutral layout disagrees with checkpoint")
        marker = file.attrs.get("jorex_impurities")
        if impurities is None:
            impurities = bool(marker) if marker is not None else False
        elif not isinstance(impurities, bool):
            raise TypeError("impurities must be boolean")
        elif marker is not None and bool(marker) != impurities:
            raise ValueError("Impurity layout disagrees with checkpoint")
        layout = FieldLayout.from_width(model, width, neutrals=neutrals, impurities=impurities)
        neutrals = layout.neutrals
        fields = layout.fields
        required = {
            "n_order": 3,
            "n_dim": 2,
            "n_var": len(fields),
            "n_vertex_max": 4,
            "n_degrees": 4,
        }
        if version == 2 or "n_coord_tor" in file:
            required["n_coord_tor"] = 1
        for name, expected in required.items():
            value = metadata(name)
            if value != expected:
                raise ValueError(f"Expected {name}={expected}, got {value}")

        index_now = metadata("index_now")
        if index_now < 0:
            raise ValueError("index_now must be nonnegative")
        nodes, elements = metadata("n_nodes"), metadata("n_elements")
        n_tor, n_period, n_plane = metadata("n_tor"), metadata("n_period"), metadata("n_plane")
        if n_tor < 1 or n_tor % 2 == 0:
            raise ValueError("n_tor must be positive and odd")
        if min(nodes, elements, n_period, n_plane) < 1:
            raise ValueError("Mesh counts, n_period and n_plane must be positive")
        modes = None
        if "jorex_modes" in file:
            modes = tuple(map(int, _read(file, "jorex_modes", (n_tor // 2 + 1,), integer=True)))
            validate_spectrum(n_tor, n_plane, n_period, modes)
        regions = boundary_regions = None
        if "jorex_regions" in file or "jorex_boundary_regions" in file:
            regions = _read(file, "jorex_regions", (elements,), integer=True)
            boundary_regions = _read(file, "jorex_boundary_regions", (elements, 4), integer=True)
            _validate_regions(elements, regions, boundary_regions)

        vertex = _read(file, "vertex", (elements, 4), integer=True)
        if vertex.min() < 1 or vertex.max() > nodes:
            raise ValueError(f"vertex IDs must be in [1, {nodes}]")
        index = _read(file, "index", (nodes, 4), integer=True)
        # Several vertices can share an axis DOF, but every block must exist.
        if index.min() != 1 or index.max() != np.unique(index).size:
            raise ValueError("index must number the global blocks consecutively from 1")
        if version == 2:
            x = _read(file, "x", (nodes, 1, 4, 2))[:, 0]
        else:
            x = _read(file, "x", (nodes, 4, 2))
        shape = (nodes, n_tor, 4, len(fields))
        t_now, tstep = _read(file, "t_now"), _read(file, "tstep")
        restart_tstep = _restart_tstep(file, index_now, t_now, tstep)
        fprof = width = None
        if model in (710, 750):
            fprof = _read(file, "Fprof_eq", (nodes, 4))
            width = _initial_width(file, index_now)
        state = Restart(
            model=model,
            fprof_eq=fprof,
            initial_flux_width=width,
            values=_read(file, "values", shape),
            deltas=_read(file, "deltas", shape),
            x=x,
            vertex=vertex - 1,
            size=_read(file, "size", (elements, 4, 4)),
            boundary=_read(file, "boundary", (nodes,), integer=True),
            index=index - 1,
            index_now=index_now,
            n_tor=n_tor,
            n_period=n_period,
            n_plane=n_plane,
            t_now=t_now,
            tstep=tstep,
            restart_tstep=restart_tstep,
            neutrals=neutrals,
            impurities=impurities,
            modes=modes,
            regions=regions,
            boundary_regions=boundary_regions,
            refinement=_read_refinement(file, nodes),
        )
        if state.refinement is not None:
            from .refinement import bezier_space

            bezier_space(state)  # Validate connectivity, geometry and solution history.
        return state
