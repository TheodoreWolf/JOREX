"""Read the cubic elements and plasma state of JOREK HDF5 restarts."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

FIELDS = ("psi", "u", "zj", "w", "rho", "T")
FULL_FIELDS = ("A3", "AR", "AZ", "uR", "uZ", "up", "rho", "T")
MODEL_FIELDS = {
    199: FIELDS,
    303: (*FIELDS, "vpar"),
    401: (*FIELDS[:5], "Ti", "vpar", "Te"),
    710: FULL_FIELDS,
    750: (*FULL_FIELDS[:7], "Ti", "Te"),
}


def field_layout(model, n_var, *, neutrals=None):
    """Identify the field ordering separately from the JOREK model number.

    The modular file records n_var but omits the build switches.
    Subtract any extra species densities before inferring Ti/Te.
    """
    if neutrals is None:
        neutrals = model == 750 and n_var == 10
    if neutrals:
        if model != 750:
            raise ValueError("Fluid neutrals require Model 750")
        n_var -= 1
    if model == 600:
        if n_var not in (7, 8):
            raise ValueError("Model 600 requires 7 fields or 8 with separate Ti and Te")
        return 401 if n_var == 8 else 303
    if model == 750:
        if n_var not in (8, 9):
            raise ValueError("Model 750 requires 8 plasma fields or 9 with separate Ti and Te")
        return 750 if n_var == 9 else 710
    if model not in MODEL_FIELDS:
        raise ValueError(f"Unsupported jorek_model={model}")
    return model


def thermal_indices(model, n_var=None, *, neutrals=None):
    """Positions of rho and all temperatures. Models 401 and 710 both have eight fields."""
    return tuple(
        i
        for i, name in enumerate(MODEL_FIELDS[field_layout(model, n_var, neutrals=neutrals)])
        if name in ("rho", "T", "Ti", "Te")
    )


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

    @property
    def full_mhd(self) -> bool:
        return self.model in (710, 750)

    @property
    def layout_model(self) -> int:
        return field_layout(self.model, self.values.shape[-1], neutrals=self.neutrals)

    @property
    def fields(self) -> tuple[str, ...]:
        return MODEL_FIELDS[self.layout_model] + (("rhon",) if self.neutrals else ())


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


def load_restart(path: str | Path, *, neutrals: bool | None = None) -> Restart:
    """Read a cubic, axisymmetric-geometry restart on the host.

    For an unmarked nine-field Model 750 file, pass neutrals=True if
    the last two fields are T and rhon. The default is Ti and Te.
    """
    with h5py.File(path, "r") as file:

        def metadata(name):
            return _read(file, name, integer=True)

        version = metadata("rst_hdf5_version") if "rst_hdf5_version" in file else 0
        if version not in (0, 1, 2):
            raise ValueError(f"Unsupported rst_hdf5_version={version}")
        model = metadata("jorek_model")
        width = metadata("n_var")
        marker = file.attrs.get("jorex_neutrals")
        if neutrals is None:
            neutrals = bool(marker) if marker is not None else model == 750 and width == 10
        elif not isinstance(neutrals, bool):
            raise TypeError("neutrals must be boolean")
        elif marker is not None and bool(marker) != neutrals:
            raise ValueError("Neutral layout disagrees with checkpoint")
        layout = field_layout(model, width, neutrals=neutrals)
        fields = MODEL_FIELDS[layout] + (("rhon",) if neutrals else ())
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
        return Restart(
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
        )
