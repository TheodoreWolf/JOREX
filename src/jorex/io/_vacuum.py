"""Shared binary records and normalized operators from JOREK vacuum_response.f90."""

import math
import struct
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class VacuumOperators:
    """Boundary response and modal wall dynamics in JOREK units."""

    n_bnd: int
    i_tor: tuple[int, ...]
    coil_names: tuple[str, ...]
    eta_thin_w: float
    yy: np.ndarray
    ye: np.ndarray
    ey: np.ndarray
    ee: np.ndarray

    @property
    def n_bnd_nodes(self):
        """A smooth coupling contour contributes one trace node per edge."""
        return self.n_bnd

    def _validate(self, source, *transforms, require_mean=True):
        slots, names = tuple(self.i_tor), tuple(self.coil_names)
        if (
            not slots
            or ((require_mean or 1 in slots) and slots[0] != 1)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in slots)
            or len(set(slots)) != len(slots)
        ):
            suffix = "with n=0 first" if require_mean else "with n=0 first when present"
            raise ValueError(f"Expected unique positive {source} i_tor slots {suffix}")
        object.__setattr__(self, "i_tor", slots)
        object.__setattr__(self, "coil_names", names)
        if not isinstance(self.n_bnd, Integral) or self.n_bnd < 3 or np.ndim(self.yy) != 1:
            raise ValueError(f"Expected a closed {source} boundary and a wall decay vector")
        wall = len(self.yy)
        width = 2 * self.n_bnd_nodes * len(slots)
        for name, shape in (
            ("yy", (wall,)),
            ("ye", (wall, width)),
            ("ey", (width, wall)),
            ("ee", (width, width)),
            *transforms,
        ):
            data = np.asarray(getattr(self, name))
            if data.shape != shape or data.dtype.kind not in "iuf":
                raise ValueError(f"Expected real {source} {name} of shape {shape}")
            data = data.astype(np.float64, copy=True)
            if not np.isfinite(data).all():
                raise ValueError(f"Non-finite {source} {name}")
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
            raise ValueError(f"Expected nonnegative finite {source} resistivity and decay rates")


class ResponseReader:
    """Fortran stream I/O without record markers, int32 and binary64."""

    def __init__(self, path, source):
        self.source = source
        if Path(path).stat().st_size < 524:
            raise ValueError(f"Truncated {self.source} header")
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.offset = 0
        if self.unpack("<id") != (42, 42.0):
            raise ValueError(f"Expected a little-endian binary {self.source} response")
        self.offset += 512  # comment

    def unpack(self, fmt):
        try:
            result = struct.unpack_from(fmt, self.data, self.offset)
        except struct.error as exc:
            raise ValueError(f"Truncated {self.source} record") from exc
        self.offset += struct.calcsize(fmt)
        return result

    def integer(self, name):
        marker, key, value = self.unpack("<12s24si")
        if marker.strip() != b"#@intparam" or key.strip() != name.encode():
            raise ValueError(f"Expected {self.source} parameter {name}")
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
            raise ValueError(f"Expected {self.source} {kind} array {name} of shape {shape}")
        dtype = np.dtype({"float": "<f8", "int": "<i4", "char": "S64"}[kind])
        start = self.offset
        self.offset += math.prod(shape) * dtype.itemsize
        if self.offset > self.data.size:
            raise ValueError(f"Truncated {self.source} array {name}")
        # Map the full record. Only the operators needed by the solver are copied.
        return np.ndarray(shape, dtype, buffer=self.data, offset=start, order="F")

    def operators(self, wall, width):
        """read_starwall_response applies 2π to the two flux operators."""
        array = self.array
        eta = float(array("eta_thin_w", (1,))[0])
        yy = array("yy", (wall,))
        ye = array("ye", (wall, width)) * (2 * np.pi)
        ey = array("ey", (width, wall))
        ee = array("ee", (width, width)) * (2 * np.pi)
        return eta, yy, ye, ey, ee
