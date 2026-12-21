"""Axisymmetric vacuum fields from JOREK poloidal field coil filaments."""

from numbers import Integral
from pathlib import Path
from shlex import split

import numpy as np
from scipy.special import roots_legendre

from .two_temperature import _MU_ZERO


def _filaments(data):
    rows = np.asarray(data)
    if (
        rows.dtype.kind not in "iuf"
        or rows.ndim != 2
        or rows.shape[1] != 3
        or not len(rows)
        or not np.isfinite(rows).all()
        or np.any(rows[:, 0] <= 0)
    ):
        raise ValueError("Expected finite PF filament rows with positive radius")
    return rows.astype(float, copy=False)


def read_pf_coils(path: str | Path) -> dict[str, np.ndarray]:
    """Read JOREK read_coils geometry in file order, including quoted names.

    Each coil contains rows (R [m], Z [m], fraction of total ampere-turns).
    Use the declared winding count as divisor, as in mod_plasma_response.
    This is the filament file format, distinct from STARWALL coil namelists.
    """
    with Path(path).open(encoding="ascii") as file:
        file.readline()
        count = int(file.readline())
        file.readline()
        if count < 1:
            raise ValueError("Expected at least one PF coil")
        headers = [split(file.readline()) for _ in range(count)]
        coils = {}
        for items in headers:
            number, name, turns = items
            name = name.strip()
            n = int(number)
            total = float(turns.lower().replace("d", "e"))
            if n < 1 or not name or name in coils or not np.isfinite(total) or total <= 0:
                raise ValueError("Invalid PF coil header")
            for _ in range(3):
                file.readline()
            values = [file.readline().lower().replace("d", "e").split() for _ in range(n)]
            rows = _filaments(np.array(values, dtype=float))
            rows[:, 2] /= total
            coils[name] = rows
    return coils


def pf_response(points, coils, *, order=64) -> np.ndarray:
    """Free-space (psi, B_R, B_Z) per ampere-turn, shape (points, 3, coils).

    Supply off-wire (R,Z) points in metres and the name-to-filaments mapping
    from read_pf_coils. Multiply on the right by total currents in file order.
    Flux is Wb/rad and fields are T, with JOREK's B_Z = -psi_R / R. Increase
    the quadrature order and check convergence when evaluating near a wire.
    """
    x = np.asarray(points)
    if (
        x.dtype.kind not in "iuf"
        or x.ndim != 2
        or x.shape[1] != 2
        or not np.isfinite(x).all()
        or np.any(x[:, 0] <= 0)
    ):
        raise ValueError("Expected finite (R,Z) points with positive radius")
    if not isinstance(order, Integral) or order < 2:
        raise ValueError("Expected an integer quadrature order of at least two")
    if not coils:
        raise ValueError("Expected at least one PF coil")

    # Integrate vector potential and Biot-Savart over half a ring by symmetry.
    # The half-angle form avoids cancellation close to a source filament.
    nodes, weights = roots_legendre(order)
    one_minus_cos = 2 * np.sin((np.pi / 4) * (1 + nodes)) ** 2
    cos = 1 - one_minus_cos
    weights *= _MU_ZERO / 4
    response = np.zeros((len(x), 3, len(coils)))
    r, z = x.astype(float, copy=False).T[:, :, None, None]
    for column, data in enumerate(coils.values()):
        rows = _filaments(data)
        # Bound the temporary (points, filaments, angle) arrays.
        chunk = max(1, 500_000 // max(1, len(x) * order))
        for start in range(0, len(rows), chunk):
            a, b, fraction = rows[start : start + chunk].T[:, None, :, None]
            dz = z - b
            d2 = (r - a) ** 2 + dz**2
            if np.any(d2 == 0):
                raise ValueError("Vacuum field is singular on a PF filament")
            d2 = d2 + 2 * r * a * one_minus_cos
            kernel = weights * a * fraction / np.sqrt(d2)
            response[:, 0, column] += (kernel * r * cos).sum(axis=(1, 2))
            kernel /= d2
            response[:, 1, column] -= (kernel * dz * cos).sum(axis=(1, 2))
            response[:, 2, column] += (kernel * ((r - a) - r * one_minus_cos)).sum(axis=(1, 2))
    return response
