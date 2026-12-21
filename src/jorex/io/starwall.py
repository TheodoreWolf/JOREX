"""Read the binary STARWALL v6 stream consumed by JOREK's vacuum_response.f90."""

import math
import struct
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from ..core.flux import limiter_edges
from ..core.restart import Restart
from ..physics.rmp import boundary_nodes


@dataclass(frozen=True, eq=False)
class StarwallResponse:
    """JOREK-normalized operators for a smooth boundary and PF-only coils.

    The boundary order is (node, physical harmonic slot, value or tangent).
    Only the PF columns/rows of the wall basis transforms are needed.
    """

    n_bnd: int
    i_tor: tuple[int, ...]
    coil_names: tuple[str, ...]
    eta_thin_w: float
    yy: np.ndarray
    ye: np.ndarray
    ey: np.ndarray
    ee: np.ndarray
    pf_to_wall: np.ndarray
    wall_to_pf: np.ndarray

    def __post_init__(self):
        slots, names = tuple(self.i_tor), tuple(self.coil_names)
        if (
            not slots
            or slots[0] != 1
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in slots)
            or len(set(slots)) != len(slots)
        ):
            raise ValueError("Expected unique positive STARWALL i_tor slots with n=0 first")
        object.__setattr__(self, "i_tor", slots)
        object.__setattr__(self, "coil_names", names)
        if not isinstance(self.n_bnd, Integral) or self.n_bnd < 3 or np.ndim(self.yy) != 1:
            raise ValueError("Expected a closed STARWALL boundary and a wall decay vector")
        wall, coils = len(self.yy), len(names)
        if not 1 <= coils < wall:
            raise ValueError("Expected PF coils and resistive wall modes")
        width = 2 * self.n_bnd * len(slots)
        for name, shape in (
            ("yy", (wall,)),
            ("ye", (wall, width)),
            ("ey", (width, wall)),
            ("ee", (width, width)),
            ("pf_to_wall", (wall, coils)),
            ("wall_to_pf", (coils, wall)),
        ):
            data = np.asarray(getattr(self, name))
            if data.shape != shape or data.dtype.kind not in "iuf":
                raise ValueError(f"Expected real STARWALL {name} of shape {shape}")
            data = data.astype(np.float64, copy=True)
            if not np.isfinite(data).all():
                raise ValueError(f"Non-finite STARWALL {name}")
            data.flags.writeable = False
            object.__setattr__(self, name, data)
        eta = self.eta_thin_w
        if (
            isinstance(eta, bool)
            or not isinstance(eta, Real)
            or not np.isfinite(eta)
            or eta < 0
            or np.any(self.yy < 0)
        ):
            raise ValueError("Expected nonnegative finite STARWALL resistivity and decay rates")


class _Reader:
    """Fortran stream I/O without record markers, int32 and binary64."""

    def __init__(self, path):
        if Path(path).stat().st_size < 524:
            raise ValueError("Truncated STARWALL header")
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.offset = 0
        if self.unpack("<id") != (42, 42.0):
            raise ValueError("Expected a little-endian binary STARWALL response")
        self.offset += 512  # comment

    def unpack(self, fmt):
        try:
            result = struct.unpack_from(fmt, self.data, self.offset)
        except struct.error as exc:
            raise ValueError("Truncated STARWALL record") from exc
        self.offset += struct.calcsize(fmt)
        return result

    def integer(self, name):
        marker, key, value = self.unpack("<12s24si")
        if marker.strip() != b"#@intparam" or key.strip() != name.encode():
            raise ValueError(f"Expected STARWALL parameter {name}")
        return value

    def array(self, name, shape, kind="float"):
        marker, key, rank, datatype, rows, cols = self.unpack("<12s24si24sii")
        if (
            marker.strip() != b"#@array"
            or key.strip() != name.encode()
            or datatype.strip() != kind.encode()
            or rank != len(shape)
            or (rows, cols) != (shape if rank == 2 else (*shape, 0))
            or min(shape) < 0
        ):
            raise ValueError(f"Expected STARWALL {kind} array {name} of shape {shape}")
        dtype = np.dtype({"float": "<f8", "int": "<i4", "char": "S64"}[kind])
        start = self.offset
        self.offset += math.prod(shape) * dtype.itemsize
        if self.offset > self.data.size:
            raise ValueError(f"Truncated STARWALL array {name}")
        # Skip geometry and unused portions of the two large wall transforms
        # without reading them into RAM. Only the operators below are copied.
        return np.ndarray(shape, dtype, buffer=self.data, offset=start, order="F")


def read_starwall(path: str | Path) -> StarwallResponse:
    """Import a version 6 response with n=0 first and only PF coils.

    As in read_starwall_response, multiply ee and ye by 2π on import.
    The raw yy rates are scaled by the normalized thin-wall resistance at use.
    """
    reader = _Reader(path)
    integer, array = reader.integer, reader.array
    if integer("file_version") != 6:
        raise ValueError("Only STARWALL file_version 6 is supported")
    edges, width = integer("n_bnd"), integer("nd_bez")
    integer("nv")
    integer("n_points")
    coils, points, wall, triangles = (integer(k) for k in ("ncoil", "npot_w", "n_w", "ntri_w"))
    if edges < 3 or not 1 <= coils < wall:
        raise ValueError("Expected a closed boundary, PF coils and resistive wall modes")
    for name in ("iwall", "nwu", "nwv", "mn_w"):
        integer(name)
    modes = integer("MAX_MN_W")
    for name in ("m_w", "n_w_fourier"):
        array(name, (modes,), "int")
    for name in ("rc_w", "rs_w", "zc_w", "zs_w"):
        array(name, (modes,))

    count = integer("n_tor")
    if count < 1 or width != 2 * edges * count:
        raise ValueError("Expected two STARWALL degrees per boundary node and harmonic")
    slots = tuple(map(int, array("i_tor", (count,), "int")))

    coil_triangles = integer("ntri_c")
    types = ("pol", "rmp", "voltage", "diag")
    counts = [integer(f"n_{key}_coils") for key in types]
    offsets = [integer(f"ind_start_{key}_coils") for key in types]
    if counts != [coils, 0, 0, 0] or offsets[0] != 1:
        raise ValueError("Expected only PF coils in STARWALL order")
    array("jtri_c", (coils,), "int")
    for name in ("x_coil", "y_coil", "z_coil", "phi_coil"):
        array(name, (coil_triangles, 3))
    array("eta_thin_coil", (coil_triangles,))
    array("coil_resist", (coils,))
    names = tuple(name.decode("ascii").strip() for name in array("coil_name", (coils,), "char"))

    eta = float(array("eta_thin_w", (1,))[0])
    yy = array("yy", (wall,))
    ye = array("ye", (wall, width)) * (2 * np.pi)
    ey = array("ey", (width, wall))
    ee = array("ee", (width, width)) * (2 * np.pi)
    wall_to_pf = array("s_ww", (wall, wall))[:coils]
    pf_to_wall = array("s_ww_inv", (wall, wall))[:, :coils]
    array("xyzpot_w", (points, 3))
    array("jpot_w", (triangles, 3), "int")
    array("phi0_w", (triangles, 3))
    return StarwallResponse(edges, slots, names, eta, yy, ye, ey, ee, pf_to_wall, wall_to_pf)


def _boundary(state):
    # mod_boundary assigns indices before sorting edges. Corner frames and
    # multiple contours require a different mapping to the response.
    if state.regions is not None or not np.isin(state.boundary, (0, 1, 2)).all():
        raise ValueError("Expected a smooth limiter without corners or diverted regions")
    nodes = boundary_nodes(state)
    marked = state.boundary[state.vertex] != 0
    edges = limiter_edges(state)
    if not np.array_equal(edges, marked & np.roll(marked, -1, axis=1)):
        raise ValueError("Inconsistent boundary markers on the vacuum interface")
    cell, side = np.where(edges)
    corners = (side[:, None] + np.arange(2)) % 4
    vertices = state.vertex[cell[:, None], corners]
    lookup = np.full(len(state.x), -1)
    lookup[nodes] = np.arange(len(nodes))
    ends = lookup[vertices]
    if not np.all(np.bincount(ends.ravel(), minlength=len(nodes)) == 2):
        raise ValueError("Expected a closed vacuum interface")
    directions = np.column_stack((np.zeros_like(nodes), state.boundary[nodes]))
    blocks = state.index[nodes[:, None], directions]
    if np.unique(blocks).size != blocks.size:
        raise ValueError("Shared boundary degrees are unsupported")
    size = state.size[cell[:, None, None], corners[:, :, None], directions[ends]]
    # Match sort_bnd_elements, starting at the first encountered vertex.
    # This path requires consistently oriented elements on one simple loop.
    outgoing = np.full(len(nodes), -1)
    outgoing[ends[:, 0]] = np.arange(len(ends))
    if np.any(outgoing < 0):
        raise ValueError("Expected a consistently oriented limiter")
    order = [0]
    for _ in range(1, len(ends)):
        order.append(outgoing[ends[order[-1], 1]])
    if len(set(order)) != len(ends):
        raise ValueError("Expected one closed vacuum interface")
    return nodes, directions, ends[order], size[order]


def write_starwall_boundary(path: str | Path, state: Restart) -> None:
    """Write JOREK boundary.txt v2 for an axisymmetric cubic coupling surface."""
    nodes, directions, ends, size = _boundary(state)
    xy = state.x[nodes[:, None], directions].reshape(len(nodes), 4)
    data = np.concatenate((xy[ends], size), axis=-1)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite STARWALL boundary geometry")
    with Path(path).open("w", encoding="ascii") as file:
        file.write(f"{len(ends):7}{len(nodes):7}{1:7}{1:7}{2:7}\n")
        for i, ((a, b), row) in enumerate(zip(ends, data, strict=True), start=1):
            file.write(f"{i:7}{a + 1:7}{b + 1:7}")
            # Fortran E16.8 carries eight significant digits.
            file.write("".join(f"{v:16.7E}" for v in row.ravel()) + "\n")
        for i in range(1, len(nodes) + 1):
            file.write(f"{i:7}{2 * i - 1:7}{2 * i:7}{2:7}\n")
