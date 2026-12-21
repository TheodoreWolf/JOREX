"""Stream binary VTK grids and field lines for ParaView, in JOREK coordinates."""

from numbers import Integral, Real
from pathlib import Path

import numpy as np

from ..core.restart import Restart
from ..diagnostics.field_lines import FieldLines, _flux_range, _sample, _validate


def _poloidal_grid(state, n):
    """Tessellate into conforming quads and triangles with a shared polar axis."""
    # Value DOFs identify coincident vertices at patch seams. Give every
    # undirected edge one list of samples in canonical endpoint order.
    vertices, corners = np.unique(state.index[state.vertex, 0], return_inverse=True)
    corners = corners.reshape(-1, 4)
    ends = np.roll(corners, -1, axis=1)
    pairs = np.stack([np.minimum(corners, ends), np.maximum(corners, ends)], axis=-1)
    unique, edges = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    interior = np.arange(n - 1)
    mid = len(vertices) + edges.reshape(-1, 4, 1) * (n - 1) + interior
    mid = np.where((corners < ends)[..., None], mid, mid[..., ::-1])
    mid = np.where((corners == ends)[..., None], corners[..., None], mid)
    ids = np.empty((len(corners), n + 1, n + 1), dtype=np.int64)
    ids[:, (0, n, n, 0), (0, 0, n, n)] = corners
    ids[:, 1:n, 0], ids[:, n, 1:n] = mid[:, 0], mid[:, 1]
    ids[:, 1:n, n], ids[:, 0, 1:n] = mid[:, 2, ::-1], mid[:, 3, ::-1]
    base = len(vertices) + len(unique) * (n - 1)
    ids[:, 1:n, 1:n] = base + np.arange(len(ids) * (n - 1) ** 2).reshape(len(ids), n - 1, n - 1)
    _, first, indices = np.unique(ids, return_index=True, return_inverse=True)
    grid = indices.reshape(ids.shape)
    elements, s, t = np.unravel_index(first, ids.shape)
    uv = np.stack([s, t], axis=1) / n
    cells = np.stack(
        [grid[:, :-1, :-1], grid[:, 1:, :-1], grid[:, 1:, 1:], grid[:, :-1, 1:]], axis=-1
    ).reshape(-1, 4)
    keep = cells != np.roll(cells, 1, axis=1)
    counts = keep.sum(axis=1)
    if np.any(counts < 3):
        raise ValueError("Element has fewer than three distinct corners")
    triangles = cells[keep & (counts == 3)[:, None]].reshape(-1, 3)
    regions = None
    if state.regions is not None:
        # Subcells are emitted in two groups, each swept around the torus.
        labels = np.repeat(state.regions, n * n)
        regions = labels[counts == 3], labels[counts == 4]
    return elements, uv, triangles, cells[counts == 4], regions


def _cartesian(cylindrical, phi):
    """Map cylindrical vectors or points to the default jorek2vtk_3d frame."""
    r, z, toroidal = cylindrical.T
    c, s = np.cos(phi), np.sin(phi)
    return np.stack((r * c - toroidal * s, z, r * s + toroidal * c), axis=1)


def _header(stream, title):
    stream.write(
        ("# vtk DataFile Version 3.0\n" + title + "\nBINARY\nDATASET UNSTRUCTURED_GRID\n").encode(
            "ascii"
        )
    )


def _binary(data, dtype=">f8"):
    return np.asarray(data, dtype=dtype).tobytes()


def _cells(stream, size, planes, triangles, quads):
    """Write VTK 3.0 connectivity and cell types in slabs of one plane."""
    n = (len(quads) + len(triangles)) * planes
    multiplier = 1 if planes == 1 else 2
    count = n + multiplier * planes * (triangles.size + quads.size)
    if max(count, planes * size) > np.iinfo(np.int32).max:
        raise ValueError("Grid exceeds VTK legacy 32-bit index limits")
    stream.write(f"\nCELLS {n} {count}\n".encode())
    if planes == 1:
        groups = ((triangles, 5), (quads, 9))
    else:
        # The first triangle of a VTK wedge points out of the volume.
        groups = ((triangles[:, [0, 2, 1]], 13), (quads, 12))
    for cells, _ in groups:
        if not len(cells):
            continue
        width = cells.shape[1]
        block = np.full((len(cells), 1 + width * multiplier), width * multiplier, dtype=">i4")
        for plane in range(planes):
            block[:, 1 : 1 + width] = cells + plane * size
            if planes > 1:
                block[:, 1 + width :] = cells + ((plane + 1) % planes) * size
            stream.write(block.tobytes())
    stream.write(f"\nCELL_TYPES {n}\n".encode())
    for cells, kind in groups:
        block = np.full(len(cells), kind, dtype=">i4").tobytes()
        for _ in range(planes):
            stream.write(block)


def write_vtk(path, state: Restart, *, f0=None, subdivisions=2, planes=1, phi=0.0):
    """Create a binary .vtk file with all model fields, B, velocity and psi_norm.

    One plane is a poloidal section with (R,Z,phi) vector components.
    Three or more planes form a closed torus. As in jorek2vtk_3d, the
    vertical coordinate is y and positive phi points from x towards z.
    Values are in simulation units. Each element side has subdivisions
    linear intervals. Memory use is proportional to one sampled plane.
    """
    _validate(state, f0)
    for name, n in (("subdivisions", subdivisions), ("planes", planes)):
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
            raise ValueError(f"Expected positive integer {name}")
    if planes == 2:
        raise ValueError("Use one poloidal section or at least three planes")
    if isinstance(phi, bool) or not isinstance(phi, Real) or not np.isfinite(phi):
        raise ValueError("Expected a finite toroidal angle in radians")
    elements, uv, triangles, quads, regions = _poloidal_grid(state, subdivisions)
    size = len(elements)
    total = planes * size
    flux_range = _flux_range(state)
    fields = (*state.fields, "psi_norm")
    path = Path(path)
    with path.open("xb") as stream:
        try:
            _header(
                stream, f"JOREX model {state.model}  step {state.index_now}  t={state.t_now:.16g}"
            )
            stream.write(f"POINTS {total} double\n".encode())
            points = stream.tell()
            stream.seek(24 * total, 1)
            _cells(stream, size, planes, triangles, quads)
            if regions is not None:
                count = planes * (len(triangles) + len(quads))
                stream.write(
                    f"\nCELL_DATA {count}\nSCALARS cell_region int\nLOOKUP_TABLE default\n".encode()
                )
                for group in regions:
                    block = _binary(group, ">i4")
                    for _ in range(planes):
                        stream.write(block)
            stream.write(f"\nPOINT_DATA {total}".encode())
            # VTK stores each array contiguously. Reserve these blocks once
            # and fill each with one plane at a time.
            offsets = {}
            for name in (*fields, "B_field", "v_field"):
                if name in fields:
                    stream.write(f"\nSCALARS {name} double\nLOOKUP_TABLE default\n".encode())
                    width = 1
                else:
                    stream.write(f"\nVECTORS {name} double\n".encode())
                    width = 3
                offsets[name] = stream.tell()
                stream.seek(8 * width * total, 1)
            stream.write(b"\n")
            for i in range(planes):
                angle = phi + 2.0 * np.pi * i / planes
                sample = _sample(state, elements, uv, angle, f0, flux_range)
                xyz = np.column_stack((sample.rz, np.zeros(size)))
                stream.seek(points + 24 * size * i)
                stream.write(_binary(xyz if planes == 1 else _cartesian(xyz, angle)))
                arrays = dict(
                    sample.fields,
                    psi_norm=sample.psi_n,
                    B_field=sample.magnetic,
                    v_field=sample.velocity,
                )
                for name, data in arrays.items():
                    if data.ndim == 2 and planes > 1:
                        data = _cartesian(data, angle)
                    stream.seek(offsets[name] + 8 * data.size * i)
                    stream.write(_binary(data))
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def write_field_lines(path, lines: FieldLines):
    """Write traced lines and limiter endpoints in the 3D VTK grid frame."""
    xyz, links, angles = [], [], []
    offset = 0
    for i in range(len(lines.r)):
        points = np.stack((lines.r[i], lines.z[i], lines.phi[i]), axis=1)
        points = points[np.isfinite(points[:, 2])]
        if lines.hit_wall[i] and abs(points[-1, 2] - lines.end[i, 2]) > 1.0e-12:
            points = np.vstack((points, lines.end[i]))
        angle = points[:, 2].copy()
        points[:, 2] = 0.0
        xyz.append(_cartesian(points, angle))
        angles.append(angle)
        links.append(np.r_[len(points), offset : offset + len(points)])
        offset += len(points)
    with Path(path).open("xb") as stream:
        _header(stream, "JOREX magnetic field lines")
        stream.write(f"POINTS {offset} double\n".encode())
        stream.write(_binary(np.concatenate(xyz)))
        stream.write(f"\nCELLS {len(links)} {offset + len(links)}\n".encode())
        stream.write(_binary(np.concatenate(links), ">i4"))
        stream.write(f"\nCELL_TYPES {len(links)}\n".encode())
        stream.write(_binary([4 if len(link) > 2 else 1 for link in links], ">i4"))
        stream.write(f"\nPOINT_DATA {offset}\nSCALARS phi double\nLOOKUP_TABLE default\n".encode())
        stream.write(_binary(np.concatenate(angles)))
        stream.write(
            f"\nCELL_DATA {len(links)}\nSCALARS length double\nLOOKUP_TABLE default\n".encode()
        )
        stream.write(_binary(lines.length))
        stream.write(b"\nSCALARS hit_wall int\nLOOKUP_TABLE default\n")
        stream.write(_binary(lines.hit_wall, ">i4"))
        if lines.hit_region is not None:
            stream.write(b"\nSCALARS hit_region int\nLOOKUP_TABLE default\n")
            stream.write(_binary(lines.hit_region, ">i4"))
        stream.write(b"\n")
