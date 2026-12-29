"""Import the formatted convert_gvec_to_jorek output used by JOREK Model 180."""

import re
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np

from ..core.fourier import physical_modes
from ..core.geometry3d import HarmonicMesh
from ..core.mesh import _polar_mesh


@dataclass(frozen=True)
class GvecEquilibrium:
    """Nodal coefficients in [node, coordinate harmonic, degree, component] order.

    Cylindrical components are R, Z, phi. Pressure is the n=0 profile
    [node, degree] in Pa. s is GVEC's uniformly sampled radial coordinate.
    """

    mesh: HarmonicMesh
    s: np.ndarray
    pressure: np.ndarray
    vector_potential: np.ndarray
    magnetic: np.ndarray
    current: np.ndarray
    vacuum: np.ndarray | None
    n_theta: int
    n_phi: int
    coord_type: int
    asym: int
    m_max: int
    n_max: int


def _blocks(stream):
    name = None
    lines = []
    for line in stream:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if name is not None:
                yield name, lines
                name, lines = None, []
            match = re.search(r'Variable name:\s*"([^"]+)"', line, re.IGNORECASE)
            if match:
                name = match[1].strip().lower()
        elif name is None:
            raise ValueError("Expected a named GVEC block")
        else:
            lines.append(line)
    if name is not None:
        yield name, lines


def _read_header(stream, count):
    for line in stream:
        if line.strip() and not line.lstrip().startswith("#"):
            values = tuple(map(int, line.split()))
            if len(values) != count:
                break
            return values
    raise ValueError("Missing or invalid GVEC header")


def read_gvec(path, *, n_coord_tor=None, bloating_factor=1.0, fix_axis_nodes=False):
    """Read gvec2jorek.dat including optional B_vac blocks and truncate complete pairs.

    The input is not a GVEC spline state file. The caller supplies the same
    bloating_factor used by the converter for an extended radial domain.
    """
    if not np.isfinite(bloating_factor) or bloating_factor <= 0:
        raise ValueError("Expected positive bloating_factor")
    with Path(path).open(encoding="utf8") as stream:
        nr, nt, n_phi = _read_header(stream, 3)
        coord, nfp, asym, m, n, nh, *_ranges = _read_header(stream, 10)
        if (
            nr < 2
            or nt < 3
            or n_phi < 1
            or m < 0
            or n < 0
            or nh != 2 * n + 1
            or nfp < 1
            or asym not in (0, 1)
            or coord not in (0, 1, 2)
        ):
            raise ValueError("Invalid GVEC grid or harmonic counts")
        # The converter always stores sine(1..n), cosine(0..n).
        # JOREK's get_gvec_mode_idx also uses n, not the range metadata.
        keep = nh if n_coord_tor is None else n_coord_tor
        physical_modes(keep, nfp)
        if keep > nh:
            raise ValueError("Requested more coordinate harmonics than the GVEC file contains")
        order = np.empty(keep, dtype=int)
        order[::2] = np.r_[n, np.arange(keep // 2)]
        order[1::2] = n + 1 + np.arange(keep // 2)
        ds, dt = bloating_factor / (nr - 1) / 3, 2 * np.pi / nt / 3
        blocks = iter(_blocks(stream))

        def field(names):
            result = np.empty((nr * nt, keep, 4, len(names)))
            for i, name in enumerate(names):
                for j, (suffix, scale) in enumerate(
                    zip(("", "_s", "_t", "_st"), (1, ds, dt, ds * dt), strict=True)
                ):
                    key = name + suffix
                    label, lines = next(blocks, (None, None))
                    if label != key:
                        raise ValueError(f"Expected GVEC block {key}, got {label}")
                    # E23.15 sometimes omits E for a three-digit exponent.
                    raw = " ".join(lines).replace("D", "E").replace("d", "e")
                    raw = re.sub(r"(?<=\d)([+-]\d{3})(?=\s|$)", r"E\1", raw)
                    values = np.fromstring(raw, sep=" ")
                    if len(values) != nt * nr * nh or not np.isfinite(values).all():
                        raise ValueError(f"Invalid GVEC block {key}")
                    result[:, :, j, i] = values.reshape(nh, -1)[order].T * scale
            return result

        x = field(("r", "z"))
        pressure = field(("p",))[:, 0, :, 0].copy()
        potential = field(("a_r", "a_z", "a_phi"))
        magnetic = field(("b_r", "b_z", "b_phi"))
        current = field(("j_r", "j_z", "j_phi"))
        vacuum = None
        # Detect the optional group without allowing a partial last block.
        extra = next(blocks, None)
        if extra is not None:
            blocks = chain((extra,), blocks)
            vacuum = field(("b_vac_r", "b_vac_z", "b_vac_phi"))
            if next(blocks, None) is not None:
                raise ValueError("Unexpected data after B_vac_phi_st")

    # GVEC evaluates the axis at small positive s. Match read_gvec_import's
    # smoothing of X and of the transverse B components only.
    x[:nt, :, 0] = x[:nt, :, 0].mean(axis=0)
    x[:nt, :, 2] = 0
    for b in (magnetic, vacuum):
        if b is not None:
            b[:nt, :, 2:, :2] = 0
    mesh = HarmonicMesh(_polar_mesh(x[:, 0], nt, fix_axis_nodes), x, nfp)
    s = np.zeros((nr * nt, 4))
    s[:, 0] = np.repeat(np.linspace(0, bloating_factor, nr), nt)
    s[:, 1] = ds
    return GvecEquilibrium(
        mesh, s, pressure, potential, magnetic, current, vacuum, nt, n_phi, coord, asym, m, n
    )
