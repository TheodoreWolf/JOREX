"""CARIDDI streams read by JOREK with CARIDDI_mode and resistive_wall enabled."""

import warnings
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

import numpy as np

from ..physics.two_temperature import _MU_ZERO
from ._vacuum import ResponseReader, VacuumOperators


@dataclass(frozen=True, eq=False)
class CariddiResponse(VacuumOperators):
    """Modal response with the coil columns of s_ww_inv in file order.

    ind_start_coils is the one-based offset in the full real wall basis.
    CARIDDI writes the forward transform separately in S_mat.bin.
    """

    coil_names: tuple[str, ...] = field(init=False)
    file_version: int
    ind_start_coils: int
    coil_to_wall: np.ndarray
    pf_indices: range
    rmp_indices: range
    diag_indices: range

    def __post_init__(self):
        if not isinstance(self.file_version, Integral) or not 3 <= self.file_version <= 6:
            raise ValueError("Expected CARIDDI file_version 3 through 6")
        groups = (self.pf_indices, self.rmp_indices, self.diag_indices)
        if any(not isinstance(group, range) or group.step != 1 for group in groups):
            raise ValueError("Expected contiguous CARIDDI coil groups")
        wall, coils = np.size(self.yy), sum(map(len, groups))
        first = self.ind_start_coils
        if (
            not isinstance(first, Integral)
            or isinstance(first, bool)
            or wall < 1
            or (coils and not 1 <= first <= wall - coils + 1)
        ):
            raise ValueError("CARIDDI ind_start_coils places coils outside the wall basis")
        names = [""] * coils
        for indices, prefix in zip(groups, ("PF", "RMP", "Dia"), strict=True):
            for i, index in enumerate(indices, 1):
                if not 0 <= index < coils or names[index]:
                    raise ValueError("Invalid or overlapping CARIDDI coil group offsets")
                names[index] = f"{prefix}_{i:03d}"
        object.__setattr__(self, "coil_names", tuple(names))
        self._validate("CARIDDI", ("coil_to_wall", (wall, coils)), require_mean=False)

    @property
    def phi_sign(self):
        """Direction of positive file currents relative to JOREK phi."""
        return 1 if self.file_version == 6 else -1

    @property
    def coil_slice(self):
        """Location of the coils in the real wall degrees of freedom."""
        start = self.ind_start_coils - 1 if self.coil_names else 0
        return slice(start, start + len(self.coil_names))


def _coil_groups(reader, coils):
    # The group offsets address I_coils itself. ind_start_coils instead
    # addresses a block of columns in the *full* inverse wall transform.
    groups = ("pol", "rmp", "voltage", "diag")
    counts = [reader.integer(f"n_{key}_coils") for key in groups]
    if min(counts) < 0 or sum(counts) != coils or max(counts) > 299:
        raise ValueError("Inconsistent CARIDDI coil counts or exceeded JOREK MAX_COILS")
    if counts[2]:
        raise ValueError("CARIDDI voltage coils are unsupported by JOREK")
    first = reader.integer("ind_start_coils")
    starts = [reader.integer(f"ind_start_{key}_coils") - 1 for key in groups]
    indices = [range(start, start + n) for start, n in zip(starts, counts, strict=True)]
    return first, indices[0], indices[1], indices[3]


def read_cariddi(path: str | Path) -> CariddiResponse:
    """Read JOREK's little-endian CARIDDI layout with optional embedded current sources.

    Source numbers follow the file convention, as in JOREK's namelist. No
    sign change is applied to either the inputs or the response matrices.
    """
    reader = ResponseReader(path, "CARIDDI")
    integer = reader.integer
    version = integer("file_version")
    if not 3 <= version <= 6:
        raise ValueError("Expected CARIDDI file_version 3 through 6")
    edges, width = integer("n_bnd"), integer("nd_bez")
    if version >= 5:
        integer("nv")
        integer("n_points")
    coils = integer("ncoil")
    integer("npot_w")
    wall = integer("n_w")
    integer("ntri_w")
    if wall < 1 or not 0 <= coils <= wall:
        raise ValueError("Expected valid CARIDDI coil and wall mode counts")
    count = integer("n_tor")
    if edges < 3 or count < 1 or width != 2 * edges * count:
        raise ValueError("Expected two CARIDDI degrees per boundary node and harmonic")
    slots = tuple(map(int, reader.array("i_tor", (count,), "int")))
    first, pf, rmp, diag = _coil_groups(reader, coils)
    eta, yy, ye, ey, ee = reader.operators(wall, width)
    # No s_ww, triangular mesh or coil geometry in CARIDDI_mode.
    inverse = reader.array("s_ww_inv", (wall, wall))
    block = inverse[:, first - 1 : first - 1 + coils] if coils else inverse[:, :0]
    response = CariddiResponse(
        edges, slots, eta, yy, ye, ey, ee, version, first, block, pf, rmp, diag
    )
    if version < 6:
        warnings.warn(
            "CARIDDI file_version < 6: positive currents follow negative JOREK phi",
            UserWarning,
            stacklevel=2,
        )
    return response


def wall_dofs(folder: str | Path, wall_curr: np.ndarray) -> np.ndarray:
    """Recover S @ wall_curr / μ₀ using the separate CARIDDI structure file."""
    modes = np.asarray(wall_curr)
    if (
        modes.ndim != 1
        or modes.dtype.kind not in "iuf"
        or not modes.size
        or not np.isfinite(modes).all()
    ):
        raise ValueError("Expected a finite real vector of CARIDDI wall modes")
    path = Path(folder) / "S_mat.bin"
    n = len(modes)
    if path.stat().st_size != 8 * n * n:
        raise ValueError("CARIDDI S_mat.bin size does not match the wall modes")
    forward = np.memmap(path, dtype="<f8", mode="r", shape=(n, n), order="F")
    result = (forward @ modes) / _MU_ZERO
    if not np.isfinite(result).all():
        raise ValueError("Non-finite CARIDDI wall currents")
    return result


def wall_current_density(folder: str | Path, wall_curr: np.ndarray) -> np.ndarray:
    """Compute Cartesian current density at element centres as in CARIDDI_wall_curr."""
    folder = Path(folder)
    real = wall_dofs(folder, wall_curr)
    counts = np.loadtxt(folder / "ndofel.dat", dtype=np.int64, ndmin=1)
    glob = np.loadtxt(folder / "iglobdof.dat", dtype=np.int64, ndmin=2)

    def fortran_real(value):
        return float(value.replace("D", "E").replace("d", "e"))

    gmat = np.loadtxt(
        folder / "gmat.dat",
        ndmin=2,
        encoding="ascii",
        converters={i: fortran_real for i in (2, 3, 4)},
    )
    if counts.ndim != 1 or np.any(counts <= 0) or counts.sum() != len(glob):
        raise ValueError("Inconsistent CARIDDI ndofel.dat and iglobdof.dat")
    if glob.shape[1] != 3 or np.any((glob[:, 2] < 1) | (glob[:, 2] > len(real))):
        raise ValueError("Invalid CARIDDI iglobdof.dat")
    if gmat.shape[1] != 5 or not np.isfinite(gmat).all():
        raise ValueError("Invalid CARIDDI gmat.dat")

    # Flatten valid (element, local degree) pairs without allocating a dense
    # n_elements by max(ndofel) map. The gmat coefficients can be sparse.
    offsets = np.cumsum(counts) - counts

    def keys(table):
        ij = table[:, :2]
        if (
            np.any(ij != np.floor(ij))
            or np.any(ij < 1)
            or np.any(ij[:, 0] > len(counts))
            or np.any(ij[:, 1] > len(glob))
        ):
            raise ValueError("Invalid CARIDDI element or local degree")
        element, local = ij.astype(np.int64).T - 1
        index = offsets[element] + local
        if np.any(local >= counts[element]) or len(np.unique(index)) != len(index):
            raise ValueError("Invalid or duplicate CARIDDI local degree")
        return element, index

    dofs = np.empty(len(glob))
    dofs[keys(glob)[1]] = real[glob[:, 2] - 1]
    element, index = keys(gmat)
    current = np.zeros((len(counts), 3))
    np.add.at(current, element, dofs[index, None] * gmat[:, 2:])
    return current
