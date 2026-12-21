"""Signed safety factor and flux-surface averages of axisymmetric fields."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ..core.flux import _flux_locations, flux_search
from ..core.ordered_inputs import _basis, _intersections, _surface_tree
from ..core.restart import Restart


@dataclass(frozen=True)
class FluxSurfaces:
    """Closed contours of n=0 flux sampled at equal geometric angles.

    R, Z and field samples have shape (surfaces, angles). The field values
    are toroidal means. dvolume_dpsi is with respect to unnormalized flux.
    """

    psi_n: np.ndarray
    r: np.ndarray
    z: np.ndarray
    q: np.ndarray
    dvolume_dpsi: np.ndarray
    fields: dict[str, np.ndarray]
    _weights: np.ndarray
    _angle_weights: np.ndarray

    def average(self, field, *, straight_field_line=False):
        """Average a field name or samples on this grid.

        The volume measure is R dl/|grad psi|. For comparison with a mean
        in straight-field-line angle, use F dl/(R |grad psi|) with F = R B_phi.
        """
        values = self.fields[field] if isinstance(field, str) else np.asarray(field)
        if values.shape != self.r.shape:
            raise ValueError("Expected one sample per traced point")
        weight = self._angle_weights if straight_field_line else self._weights
        if straight_field_line and np.any((weight.min(axis=1) <= 0) & (weight.max(axis=1) >= 0)):
            raise ValueError("Straight-field-line angle requires a nonvanishing toroidal field")
        return (values * weight).sum(axis=1) / weight.sum(axis=1)


def flux_surfaces(state: Restart, psi_n, *, f0=None, n_theta=128) -> FluxSurfaces:
    """Trace nested star-shaped surfaces inside the fixed limiter.

    Supply the signed F0 from the reduced-MHD namelist. Model 710 uses
    Fprof_eq and the axisymmetric curl of the evolving poloidal potentials.
    A positive F and flux increasing away from the axis give a negative q
    in JOREK's (R,Z,phi) convention. Exclude the singular axis and limiter.
    """
    if isinstance(n_theta, bool) or not isinstance(n_theta, Integral) or n_theta < 8:
        raise ValueError("n_theta must be an integer of at least eight")
    levels = np.atleast_1d(np.asarray(psi_n, dtype=np.float64))
    if levels.ndim != 1 or not len(levels) or not np.all((levels > 0) & (levels < 1)):
        raise ValueError("Expected normalized flux levels strictly between zero and one")
    full = state.full_mhd
    if full:
        if f0 is not None or state.fprof_eq is None:
            raise ValueError("Model 710 uses Fprof_eq in place of a supplied f0")
    elif isinstance(f0, bool) or not isinstance(f0, Real) or not np.isfinite(f0):
        raise ValueError("Supply a finite f0 for reduced MHD")

    vertex = state.vertex
    psi = state.values[vertex, 0, :, 0] * state.size
    rz = state.x[vertex] * state.size[..., None]
    axis, ra, za, wall, _, _ = np.asarray(_flux_locations(psi, rz, flux_search(state)))
    if not np.isfinite([axis, ra, za, wall]).all() or axis >= wall:
        raise ValueError("Expected a magnetic axis below the limiter flux")
    width = wall - axis
    center = np.array([ra, za])
    # Shift only the value coefficients. _intersections uses zero wall flux.
    psi[..., 0] -= wall
    coeff = np.concatenate((rz, psi[..., None]), axis=-1).reshape(-1, 16, 3)
    tree = _surface_tree(coeff, center, -width, width)
    shape = (len(levels), n_theta)
    angles = 2 * np.pi / n_theta * np.arange(n_theta)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    fraction = np.sqrt(levels)
    size = len(levels) * n_theta
    points = np.empty((size, 2))
    weights = np.empty(size)
    samples = np.empty((size, len(state.fields)))
    f = np.empty(size)

    for start in range(0, size, 256):
        idx = np.arange(start, min(start + 256, size))
        i, j = np.divmod(idx, n_theta)
        direction = rays[j]
        data, cell, uv = _intersections(
            coeff, tree, center, direction, fraction[i], width, outward=state.regions is not None
        )
        value, ds, dt = data[:3]
        pos = value[:, :2]
        points[idx] = pos
        rs, zs, ps = ds.T
        rt, zt, pt = dt.T
        jac = rs * zt - rt * zs
        if np.any(jac <= 0) or np.any(pos[:, 0] <= 0):
            raise ValueError("Nonpositive geometry on traced surface")
        pr = (ps * zt - pt * zs) / jac
        pz = (pt * rs - ps * rt) / jac
        radial = pr * direction[:, 0] + pz * direction[:, 1]
        if not np.all(radial > 0):
            raise ValueError("Expected flux to increase on every outward ray")
        # Implicit differentiation on a level set gives
        # dl / |grad psi| = radius dtheta / (e_r . grad psi).
        radius = np.sum((pos - center) * direction, axis=1)
        weights[idx] = pos[:, 0] * radius / radial
        nodes = vertex[cell]
        basis = _basis(*uv.T)[:3] * state.size[cell].reshape(1, len(idx), 16)
        fields = state.values[nodes, 0].reshape(len(idx), 16, -1)
        samples[idx] = np.einsum("ni,nij->nj", basis[0], fields)
        if full:
            f_eq = np.einsum("ni,ni->n", basis[0], state.fprof_eq[nodes].reshape(len(idx), 16))
            ar_s, az_s = np.einsum("ni,nij->jn", basis[1], fields[..., 1:3])
            ar_t, az_t = np.einsum("ni,nij->jn", basis[2], fields[..., 1:3])
            curl = (zt * az_s - zs * az_t + rt * ar_s - rs * ar_t) / jac
            f[idx] = f_eq + pos[:, 0] * curl
        else:
            f[idx] = f0

    r, z = points.T.reshape(2, *shape)
    weights = weights.reshape(shape)
    angle_weights = f.reshape(shape) * weights / r**2
    if not np.all(np.isfinite(angle_weights)):
        raise ValueError("Nonfinite toroidal field on traced surface")
    q = -angle_weights.mean(axis=1)
    fields = {name: samples[:, i].reshape(shape) for i, name in enumerate(state.fields)}
    return FluxSurfaces(
        levels, r, z, q, 4 * np.pi**2 * weights.mean(axis=1), fields, weights, angle_weights
    )
