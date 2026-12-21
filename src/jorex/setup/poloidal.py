"""Prescribed axisymmetric flux on a limiter, in the JOREK sign convention."""

import numpy as np

from ..core.flux import _boundary_flux, limiter_edges
from ..core.mesh import _periodic_spectrum
from ..physics.rmp import boundary_nodes


def wall_coefficients(mesh, table):
    """Fix the value and tangential derivative, leaving the normal derivative free.

    Return the global vector in the zero-contact-flux gauge and the removed
    constant. The minimum can lie strictly inside a cubic edge.
    """
    nodes = boundary_nodes(mesh)
    data = np.asarray(table)
    if data.shape != (len(nodes), 3) or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError(f"Expected {len(nodes)} finite rows of psi, dpsi/dR, dpsi/dZ")
    row, dof = np.nonzero(mesh.boundary[nodes, None] & np.array([3, 1, 2]))
    directions = mesh.x[nodes[row], dof]
    slopes = np.einsum("ni,ni->n", data[row, 1:], directions)
    fixed = mesh.index[nodes[row], dof]
    values = np.where(dof == 0, data[row, 0], slopes)
    vector = np.zeros(int(mesh.index.max()) + 1)
    vector[fixed] = values
    if not np.allclose(vector[fixed], values, atol=1e-13, rtol=1e-13):
        raise ValueError("Conflicting poloidal flux at a shared boundary degree")
    minimum = _boundary_flux(vector[mesh.index[mesh.vertex]] * mesh.size, limiter_edges(mesh))
    vector[np.unique(mesh.index[nodes, 0])] -= minimum
    return vector, minimum


def polar_flux_table(mesh, points, flux, center):
    """Resample the periodic flux spline on the same angles as the polar wall."""
    if np.allclose(points[0], points[-1], rtol=0, atol=1e-12):
        if not np.isclose(flux[0], flux[-1], rtol=1e-12, atol=1e-12):
            raise ValueError("A repeated closing point must have the same psi_boundary")
        points, flux = points[:-1], flux[:-1]
    r, z = (points - center).T
    angle = np.unwrap(np.arctan2(z, r))
    if angle[1] < angle[0]:
        angle, flux = angle[::-1], flux[::-1]
    # define_boundary.f90 samples the periodic spline at 256 uniform angles.
    coeff = _periodic_spectrum(np.r_[angle, angle[0] + 2 * np.pi], np.r_[flux, flux[0]])
    r, z = (mesh.x[boundary_nodes(mesh), 0] - center).T
    k = np.arange(len(coeff))
    modes = np.exp(1j * np.outer(np.arctan2(z, r), k)) * coeff
    psi = np.sum(modes.real, axis=1)
    slope = -(modes.imag @ k) / (r**2 + z**2)
    return np.column_stack((psi, -z * slope, r * slope))
