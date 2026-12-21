"""Read the binary STARWALL v6 stream consumed by JOREK's vacuum_response.f90."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.flux import limiter_edges
from ..core.restart import Restart
from ._vacuum import ResponseReader, VacuumOperators


def _node_count(edges, harmonics, width):
    # Each corner has a separate STARWALL node for each incident tangent.
    nodes, remainder = divmod(width, 2 * harmonics)
    if remainder or not edges <= nodes <= 2 * edges:
        raise ValueError("Expected two STARWALL degrees per boundary node and harmonic")
    return nodes


@dataclass(frozen=True, eq=False)
class StarwallResponse(VacuumOperators):
    """JOREK-normalized operators for a cubic boundary and PF-only coils.

    The boundary order is (node, physical harmonic slot, value or tangent).
    n_bnd counts edges. The operators include two nodes per corner.
    Only the PF columns/rows of the wall basis transforms are needed.
    """

    pf_to_wall: np.ndarray
    wall_to_pf: np.ndarray

    @property
    def n_bnd_nodes(self):
        """Number of boundary entries, including the second copy of each corner."""
        return _node_count(self.n_bnd, len(self.i_tor), len(self.ee))

    def __post_init__(self):
        wall, coils = np.size(self.yy), len(self.coil_names)
        if not 1 <= coils < wall:
            raise ValueError("Expected PF coils and resistive wall modes")
        if np.ndim(self.ee) != 2:
            raise ValueError("Expected a STARWALL ee matrix")
        self._validate(
            "STARWALL",
            ("pf_to_wall", (wall, coils)),
            ("wall_to_pf", (coils, wall)),
        )

    @property
    def coil_to_wall(self):
        return self.pf_to_wall


def read_starwall(path: str | Path) -> StarwallResponse:
    """Import a version 6 response with n=0 first and only PF coils.

    As in read_starwall_response, multiply ee and ye by 2π on import.
    The raw yy rates are scaled by the normalized thin-wall resistance at use.
    """
    reader = ResponseReader(path, "STARWALL")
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
    if count < 1:
        raise ValueError("Expected at least one STARWALL harmonic")
    _node_count(edges, count, width)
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

    eta, yy, ye, ey, ee = reader.operators(wall, width)
    wall_to_pf = array("s_ww", (wall, wall))[:coils]
    pf_to_wall = array("s_ww_inv", (wall, wall))[:, :coils]
    array("xyzpot_w", (points, 3))
    array("jpot_w", (triangles, 3), "int")
    array("phi0_w", (triangles, 3))
    return StarwallResponse(edges, slots, names, eta, yy, ye, ey, ee, pf_to_wall, wall_to_pf)


def _boundary(state):
    """Build mod_boundary's node list and its separately sorted edge list."""
    edges = limiter_edges(state)
    labels = state.boundary_regions
    if (state.regions is None) != (labels is None) or (
        labels is not None and not np.array_equal(edges, labels != 0)
    ):
        raise ValueError("Inconsistent physical boundary regions on the vacuum interface")
    cell, side = np.where(edges)
    corners = (side[:, None] + np.arange(2)) % 4
    vertices = state.vertex[cell[:, None], corners]
    incidence = np.bincount(vertices.ravel(), minlength=len(state.x))
    if not len(cell) or not np.array_equal(incidence, 2 * (state.boundary != 0)):
        raise ValueError("Expected a closed vacuum interface")

    # Number entries on first encounter in element/side order. At marker 3
    # the plate and the adjoining flux surface each own a different tangent.
    entries = {}
    incident = {}
    ends = np.empty_like(vertices)
    for edge, pair in enumerate(vertices):
        for end, node in enumerate(pair):
            key = (node, 1 + side[edge] % 2)
            ends[edge, end] = entries.setdefault(key, len(entries))
            incident.setdefault(node, []).append(edge)
    nodes, tangent = np.asarray(list(entries)).T
    if len(nodes) != len(cell) + np.count_nonzero(state.boundary == 3):
        raise ValueError("Expected distinct s and t tangents at vacuum corners")
    directions = np.column_stack((np.zeros_like(nodes), tangent))
    blocks = state.index[nodes[:, None], directions]
    if np.unique(blocks).size != len(cell) + len(nodes):
        raise ValueError("Shared boundary degrees are unsupported")
    size = state.size[cell[:, None, None], corners[:, :, None], directions[ends]]

    # sort_bnd_elements joins physical vertices, including across corners.
    # Start each contour at the first unused edge. Bézier offsets point
    # into their edge, so reversing it swaps endpoints without a sign flip.
    order = []
    used = np.zeros(len(cell), dtype=bool)
    for first, (node, _) in enumerate(vertices):
        edge = first
        while not used[edge]:
            order.append(edge)
            used[edge] = True
            if vertices[edge, 0] != node:
                ends[edge] = ends[edge, ::-1]
                size[edge] = size[edge, ::-1]
            node = nodes[ends[edge, 1]]
            a, b = incident[node]
            edge = b if a == edge else a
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
