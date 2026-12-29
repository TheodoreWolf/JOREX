"""Biot–Savart and Maxwell stress on a prescribed JOREK wall surface."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..core.elements import gauss4
from ..core.ordered_inputs import _quadrature
from ..core.sampling import _angles
from ..physics.two_temperature import _MU_ZERO


@dataclass(frozen=True)
class WallForces:
    """Cartesian fields (T) and integrated triangle forces (N)."""

    centers: np.ndarray
    plasma_field: np.ndarray
    total_field: np.ndarray
    forces: np.ndarray

    @property
    def total(self):
        return self.forces.sum(axis=0)


def _plasma_field(state, centers, planes):
    # mod_plasma_response uses x=R cos(phi), y=-R sin(phi), J_phi=-zj/(mu0 R).
    # Cancel R in the Jacobian and mu0 in Biot–Savart before summing.
    angle = np.arange(planes) * (2 * np.pi / planes)
    c, s = np.cos(angle), np.sin(angle)
    hz = _angles(angle, state)[0].T
    h, hs, ht = _quadrature()[1][:3]
    weights = np.asarray(gauss4()[1])
    result = np.zeros_like(centers)
    chunk = max(1, 8192 // (16 * planes))
    for start in range(0, len(state.vertex), chunk):
        nodes = state.vertex[start : start + chunk]
        size = state.size[start : start + chunk].reshape(len(nodes), 16)
        mesh = state.x[nodes].reshape(len(nodes), 16, 2) * size[..., None]
        (r, z), (rs, zs), (rt, zt) = ((b @ mesh).reshape(-1, 2).T for b in (h, hs, ht))
        jac = rs * zt - rt * zs
        if np.any(jac <= 0) or np.any(r <= 0):
            raise ValueError("Expected positive R and element Jacobians")
        area = jac * np.tile(np.outer(weights, weights).ravel(), len(nodes))
        coeff = state.values[nodes, ..., 2].transpose(0, 1, 3, 2).reshape(len(nodes), 16, -1)
        current = (h @ (coeff * size[..., None])).reshape(-1, state.n_tor) @ hz
        weight = current * area[:, None] / (2 * planes)
        for i, (xw, yw, zw) in enumerate(centers):
            x = r[:, None] * c - xw
            y = -r[:, None] * s - yw
            dz = z[:, None] - zw
            kernel = weight / np.maximum(x * x + y * y + dz * dz, 1.0e-18) ** 1.5
            result[i] += [
                np.sum(-dz * c * kernel),
                np.sum(dz * s * kernel),
                np.sum((x * c - y * s) * kernel),
            ]
    return result


def wall_forces(state, triangles, *, f0, coil_field, wall_field, planes=128):
    """Integrate Maxwell stress over an oriented surface just outside the wall.

    Pass (n,3,3) Cartesian vertices in metres in outward right-hand order.
    Supply coil and induced-wall fields in T at triangle centers as (n,3)
    arrays or constant 3-vectors. Use explicit zeros for absent sources.
    The vacuum F0/R field is added separately. planes spans the whole torus.
    """
    if state.full_mhd:
        raise ValueError("Wall forces require reduced MHD toroidal current")
    if (
        isinstance(planes, bool)
        or not isinstance(planes, Integral)
        or planes <= 2 * state.mode_numbers[-1]
    ):
        raise ValueError("Use more than twice the highest toroidal mode in planes")
    tri = np.asarray(triangles, float)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri) or not np.isfinite(tri).all():
        raise ValueError("Expected finite (n,3,3) wall triangles")
    centers = tri.mean(axis=1)
    area = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    x, y, _ = centers.T
    r2 = x * x + y * y
    if np.any(np.linalg.norm(area, axis=1) == 0) or np.any(r2 == 0):
        raise ValueError("Degenerate triangle or center on the toroidal axis")
    field = np.column_stack((y, -x, np.zeros_like(x))) * (f0 / r2)[:, None]
    for source in (coil_field, wall_field):
        source = np.asarray(source, float)
        if (
            source.shape not in ((3,), centers.shape)
            or not np.isfinite(source).all()
            or not np.isfinite(f0)
        ):
            raise ValueError("Expected finite F0 and Cartesian fields at triangle centers")
        field += source
    plasma = _plasma_field(state, centers, planes)
    field += plasma
    bn = np.sum(field * area, axis=1, keepdims=True)
    b2 = np.sum(field * field, axis=1, keepdims=True)
    return WallForces(centers, plasma, field, (bn * field - 0.5 * b2 * area) / _MU_ZERO)
