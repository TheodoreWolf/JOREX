"""Initial, axisymmetric cubic Bézier grids for fixed-boundary equilibria."""

from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral

import numpy as np
from scipy.interpolate import CubicSpline


class CellRegion(IntEnum):
    """Flux domains of the initial axisymmetric grid."""

    CORE = 1
    SOL = 2
    LOWER_PRIVATE = 3
    UPPER_PRIVATE = 4
    WALL_EXTENSION = 5


class BoundaryRegion(IntEnum):
    """Physical edges, independent of the fixed-degree bit mask at nodes."""

    INTERIOR = 0
    INNER_WALL = 1
    OUTER_WALL = 2
    LOWER_INNER_TARGET = 3
    LOWER_OUTER_TARGET = 4
    UPPER_INNER_TARGET = 5
    UPPER_OUTER_TARGET = 6
    LOWER_DOME = 7
    UPPER_DOME = 8


@dataclass(frozen=True)
class CubicMesh:
    """Geometry and zero-based connectivity in the same layout as a Restart."""

    x: np.ndarray
    vertex: np.ndarray
    size: np.ndarray
    index: np.ndarray
    boundary: np.ndarray
    regions: np.ndarray | None = None
    boundary_regions: np.ndarray | None = None

    def __post_init__(self):
        n, ne = len(self.x), len(self.vertex)
        if (
            self.x.shape != (n, 4, 2)
            or self.vertex.shape != (ne, 4)
            or self.size.shape != (ne, 4, 4)
            or self.index.shape != (n, 4)
            or self.boundary.shape != (n,)
            or not n
            or not ne
        ):
            raise ValueError("Expected a bicubic quadrilateral mesh")
        if (
            not np.isfinite(self.x).all()
            or not np.isfinite(self.size).all()
            or np.any(self.x[:, 0, 0] <= 0)
        ):
            raise ValueError("Expected finite geometry at positive major radius")
        if (
            self.vertex.dtype.kind not in "iu"
            or self.index.dtype.kind not in "iu"
            or self.boundary.dtype.kind not in "iu"
            or not np.isin(self.boundary, (0, 1, 2, 3)).all()
            or not np.array_equal(np.unique(self.vertex), np.arange(n))
        ):
            raise ValueError("Invalid vertex connectivity or boundary markers")
        indices = np.unique(self.index)
        if not np.array_equal(indices, np.arange(len(indices))):
            raise ValueError("Expected consecutive zero-based degree indices")
        _validate_regions(ne, self.regions, self.boundary_regions)


def _validate_regions(elements, regions, boundary_regions):
    if regions is None and boundary_regions is None:
        return
    for values, shape, names in (
        (regions, (elements,), CellRegion),
        (boundary_regions, (elements, 4), BoundaryRegion),
    ):
        if (
            not isinstance(values, np.ndarray)
            or values.shape != shape
            or values.dtype.kind not in "iu"
            or not np.isin(values, list(names)).all()
        ):
            raise ValueError(f"Invalid {names.__name__} labels")


@dataclass(frozen=True)
class GridSpacing:
    """Background plus two Gaussians for JOREK's meshac2 point distribution."""

    centers: tuple[float, float] = (999.0, 999.0)
    widths: tuple[float, float] = (999.0, 999.0)
    background: float = 0.6

    def __post_init__(self):
        if (
            len(self.centers) != 2
            or len(self.widths) != 2
            or not np.isfinite((*self.centers, *self.widths, self.background)).all()
            or min(self.widths) <= 0
            or not 0 <= self.background <= 1
        ):
            raise ValueError(
                "Expected two finite grid peaks, positive widths and background in [0,1]"
            )

    def points(self, n, *, bc_type="natural"):
        """Inverse cumulative distribution and its natural-spline derivative."""
        _count(n, "point count", 2)
        x = np.linspace(0.0, 1.0, 10001)
        peaks = sum(
            0.39894 / w * np.exp(-0.5 * ((x - c) / w) ** 2)
            for c, w in zip(self.centers, self.widths, strict=True)
        )
        density = self.background + (1 - self.background) * peaks
        cumulative = np.r_[0.0, np.cumsum((density[1:] + density[:-1]) * 0.5)]
        if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
            raise ValueError("Invalid grid density")
        cumulative /= cumulative[-1]
        u = np.linspace(0.0, 1.0, n)
        y = np.interp(u, cumulative, x)
        y[0], y[-1] = 0.0, 1.0
        dy = CubicSpline(u, y, bc_type=bc_type)(u, 1)
        if not (np.all(np.diff(y) > 0) and np.all(dy > 0)):
            raise ValueError("Grid accumulation is too strong for this resolution")
        return y, dy


def _count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _sizes(ds, dt):
    s = np.array([1.0, -1.0, -1.0, 1.0]) * np.asarray(ds)[..., None]
    t = np.array([1.0, 1.0, -1.0, -1.0]) * np.asarray(dt)[..., None]
    return np.stack((np.ones_like(s), s, t, s * t), axis=-1)


def rectangular_mesh(
    n_r, n_z, r_begin, r_end, z_begin, z_end, *, radial_spacing=None, vertical_spacing=None
):
    """Cartesian R,Z grid with unit coordinate tangents and edge/corner flags."""
    _count(n_r, "n_r", 3)
    _count(n_z, "n_z", 3)
    if not (0 < r_begin < r_end and z_begin < z_end):
        raise ValueError("Expected increasing bounds with positive major radius")

    def axis(start, end, count, spacing):
        if spacing is None:
            return np.linspace(start, end, count)
        # The rectangular generator drops the first point of an n+1 grid.
        return start + (end - start) * spacing.points(count + 1)[0][1:]

    r = axis(r_begin, r_end, n_r, radial_spacing)
    z = axis(z_begin, z_end, n_z, vertical_spacing)
    x = np.zeros((n_z * n_r, 4, 2))
    x[:, 0] = np.stack(np.meshgrid(r, z), axis=-1).reshape(-1, 2)
    x[:, 1:3] = np.eye(2)
    nodes = np.arange(len(x), dtype=np.int32).reshape(n_z, n_r)
    vertex = nodes[:-1, :-1].ravel()[:, None] + np.array([0, 1, n_r + 1, n_r])
    boundary = np.zeros_like(nodes)
    boundary[:, [0, -1]] |= 2
    boundary[[0, -1], :] |= 1
    dr, dz = np.meshgrid(np.diff(r) / 3, np.diff(z) / 3)
    size = _sizes(dr.ravel(), dz.ravel())
    index = np.arange(4 * len(x), dtype=np.int32).reshape(-1, 4)
    return CubicMesh(x, vertex.astype(np.int32), size, index, boundary.ravel())


def _radial_coefficients(ellip, tria_u, tria_l, quad_u, quad_l):
    """Fourier coefficients of the radius sampled at uniform geometric angle."""
    angle = np.linspace(0.0, 2 * np.pi, 256)
    tria = np.where(angle < np.pi, tria_u, tria_l)
    quad = np.where(angle < np.pi, quad_u, quad_l)
    r = np.cos(angle + tria * np.sin(angle) + quad * np.sin(2 * angle))
    z = ellip * np.sin(angle)
    theta = np.unwrap(np.arctan2(z, r))
    if not np.isfinite(theta).all() or np.any(np.diff(theta) <= 0):
        raise ValueError("The polar boundary must be single valued in geometric angle")
    radius = np.hypot(r, z)
    radius[-1] = radius[0]
    return _periodic_spectrum(theta, radius)


def _periodic_spectrum(theta, values):
    spline = CubicSpline(theta, values, bc_type="periodic")
    sample = spline(2 * np.pi * np.arange(256) / 256)
    modes = np.fft.rfft(sample, norm="forward")[:-1]
    modes[1:] *= 2
    return modes


def _contour_coefficients(contour, r_geo, z_geo):
    """Periodic R,Z samples in either winding direction about the grid center."""
    points = np.asarray(contour, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite R,Z boundary points")
    if len(points) > 1 and np.allclose(points[0], points[-1], rtol=0, atol=1e-12):
        points = points[:-1]
    if len(points) < 4 or np.any(points[:, 0] <= 0):
        raise ValueError("Expected at least four distinct boundary points with positive R")
    r, z = (points - [r_geo, z_geo]).T
    angle = np.unwrap(np.arctan2(z, r))
    radius = np.hypot(r, z)
    if angle[1] < angle[0]:
        angle, radius = angle[::-1], radius[::-1]
    theta = np.r_[angle, angle[0] + 2 * np.pi]
    if np.any(radius == 0) or np.any(np.diff(theta) <= 0) or np.any(np.diff(theta) >= np.pi):
        raise ValueError("Expected an ordered star-shaped boundary enclosing R_geo,Z_geo")
    return _periodic_spectrum(theta, np.r_[radius, radius[0]])


def _polar_mesh(x, n_pol, fix_axis_nodes):
    """One shared axis value, separate tangents and a periodic last element."""
    nodes = np.arange(len(x), dtype=np.int32).reshape(-1, n_pol)
    next_node = np.roll(nodes, -1, axis=1)
    vertex = np.stack((nodes[:-1], nodes[1:], next_node[1:], next_node[:-1]), axis=-1).reshape(
        -1, 4
    )
    size = np.tile(_sizes(1.0, 1.0), (len(vertex), 1, 1))
    if fix_axis_nodes:
        size[vertex < n_pol, 2:] = 0.0
    index = np.arange(4 * len(x), dtype=np.int32).reshape(-1, 4)
    index[:n_pol, 0] = 0
    index[:n_pol, 1:] -= np.arange(n_pol)[:, None]
    index[n_pol:] -= n_pol - 1
    boundary = np.zeros(len(x), np.int32)
    boundary[-n_pol:] = 2
    return CubicMesh(x, vertex, size, index, boundary)


def polar_mesh(
    n_radial,
    n_pol,
    r_geo,
    z_geo,
    amin=None,
    *,
    contour=None,
    ellip=1.0,
    tria_u=0.0,
    tria_l=0.0,
    quad_u=0.0,
    quad_l=0.0,
    fix_axis_nodes=False,
    radial_spacing=GridSpacing(),
    poloidal_spacing=GridSpacing(),
):
    """Periodic polar grid with smoothly continued Fourier boundary shaping.

    The number of radial nodes includes the axis and wall. Derivative
    coefficients are inward Bézier offsets after applying the element signs.
    Supply an ordered star-shaped (R,Z) contour in place of amin and shaping.
    """
    if contour is not None:
        if amin is not None or (ellip, tria_u, tria_l, quad_u, quad_l) != (1, 0, 0, 0, 0):
            raise ValueError("Choose either a contour or analytic polar shaping")
        amin = 1.0  # the tabulated radii already carry physical units
    elif amin is None:
        raise ValueError("Expected amin or a polar contour")
    x = _polar_geometry(
        n_radial,
        n_pol,
        r_geo,
        z_geo,
        amin,
        ellip,
        tria_u,
        tria_l,
        quad_u,
        quad_l,
        radial_spacing,
        poloidal_spacing,
        contour=contour,
    )
    return _polar_mesh(x, n_pol, fix_axis_nodes)


def _polar_geometry(
    n_radial,
    n_pol,
    r_geo,
    z_geo,
    amin,
    ellip,
    tria_u,
    tria_l,
    quad_u,
    quad_l,
    radial_spacing,
    poloidal_spacing,
    *,
    inner=0.0,
    angle_start=0.0,
    contour=None,
):
    _count(n_radial, "n_radial", 3)
    _count(n_pol, "n_pol", 4)
    if not (amin > 0 and ellip > 0):
        raise ValueError("Expected positive minor radius and elongation")
    c = (
        _radial_coefficients(ellip, tria_u, tria_l, quad_u, quad_l)
        if contour is None
        else _contour_coefficients(contour, r_geo, z_geo)
    )
    theta, dtheta = poloidal_spacing.points(n_pol + 1)
    theta = angle_start + theta[:-1] * 2 * np.pi
    rho, drho = radial_spacing.points(n_radial)
    rho = rho[:, None]
    k = np.arange(len(c))
    # Continue the mean radius linearly and Fourier mode m as rho**m.
    power = np.maximum(1, k)
    z = c[:, None] * np.exp(1j * k[:, None] * theta)
    shape = np.concatenate((z.real, -k[:, None] * z.imag), axis=1)
    radius, angular = np.split(amin * (rho**power @ shape), 2, axis=1)
    radial, mixed = np.split(amin * ((power * rho ** (power - 1)) @ shape), 2, axis=1)
    u = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    v = np.stack((-np.sin(theta), np.cos(theta)), axis=-1)
    # Only the mean radius is nonzero on the inner circle of an annulus.
    offset = inner / c[0].real
    if not 0.0 <= offset < 1.0:
        raise ValueError("The core must fit inside the polar annulus")
    radius += amin * inner * (1 - rho)
    ds = (1 - offset) * drho[:, None, None] / (3 * (n_radial - 1))
    dt = dtheta[None, :-1, None] * 2 * np.pi / (3 * n_pol)
    x = np.empty((n_radial, n_pol, 4, 2))
    x[:, :, 0] = np.array([r_geo, z_geo]) + radius[..., None] * u
    x[:, :, 1] = ds * radial[..., None] * u
    x[:, :, 2] = dt * (radius[..., None] * v + angular[..., None] * u)
    x[:, :, 3] = ds * dt * (radial[..., None] * v + mixed[..., None] * u)
    return x.reshape(-1, 4, 2)


def square_polar_mesh(
    n_r,
    n_z,
    n_radial,
    r_begin,
    r_end,
    z_begin,
    z_end,
    amin,
    *,
    ellip=1.0,
    tria_u=0.0,
    tria_l=0.0,
    quad_u=0.0,
    quad_l=0.0,
    radial_spacing=GridSpacing(),
    poloidal_spacing=GridSpacing(),
):
    """Join a Cartesian core to a polar annulus with one transition layer.

    The inner ring has one segment per edge of the core. Each side uses
    the same value and tangential indices as the adjacent core elements.
    The two incident sides share a new radial derivative at each corner.
    """
    core = rectangular_mesh(n_r, n_z, r_begin, r_end, z_begin, z_end)
    _count(n_radial, "n_radial", 3)
    n_pol = 2 * (n_r + n_z - 2)
    diagonal = np.hypot(r_end - r_begin, z_end - z_begin)
    ring = _polar_geometry(
        n_radial,
        n_pol,
        (r_begin + r_end) / 2,
        (z_begin + z_end) / 2,
        amin,
        ellip,
        tria_u,
        tria_l,
        quad_u,
        quad_l,
        radial_spacing,
        poloidal_spacing,
        inner=(1 + 2 / (n_radial - 1)) * diagonal / 2,
        angle_start=-0.75 * np.pi,
    )
    annulus = _polar_mesh(ring, n_pol, False)

    # Orient normal derivatives outwards on all four sides of the core.
    n = len(core.x)
    nodes = np.arange(n, dtype=np.int32).reshape(n_z, n_r)
    core.x[nodes[:, 0], 1] *= -1
    core.x[nodes[0], 2] *= -1
    core.size[core.vertex % n_r == 0, 1] *= -1
    core.size[core.vertex < n_r, 2] *= -1
    sides = (nodes[0], nodes[:, -1], nodes[-1, ::-1], nodes[::-1, 0])
    edge = np.concatenate(sides)
    x, index = core.x[edge], core.index[edge]
    horizontal = np.r_[np.ones(n_r, bool), np.zeros(n_z, bool)]
    horizontal = np.tile(horizontal, 2)
    x[horizontal] = x[horizontal][:, [0, 2, 1, 3]]
    index[horizontal] = index[horizontal][:, [0, 2, 1, 3]]
    starts = np.cumsum([0, n_r, n_z, n_r])
    corners = starts - np.arange(4)
    for i, start in enumerate(starts):
        x[[start, start - 1], 1] = ring[corners[i], 1]
        index[[start, start - 1], 1] = 4 * n + i

    # Work from each side's physical length and direction. This also
    # handles different point counts in R and Z without a stride assumption.
    a = np.delete(np.arange(len(edge), dtype=np.int32), np.roll(starts, -1) - 1)
    b = a + 1
    offset = n + len(edge)
    j = np.arange(n_pol, dtype=np.int32)
    k = np.roll(j, -1)
    join = np.stack((n + a, offset + j, offset + k, n + b), axis=1)
    gap = np.linalg.norm(ring[j, 0] - x[a, 0], axis=1) / 3
    radial = np.stack((x[a, 1], ring[j, 1], ring[k, 1], x[b, 1]), axis=1)
    ds = np.stack((gap, -gap, -gap[k], gap[k]), axis=1) / np.linalg.norm(radial, axis=-1)
    tangent = (x[b, 0] - x[a, 0]) / 3
    dt = np.ones_like(ds)
    dt[:, 0] = np.sum(tangent * x[a, 2], axis=1)
    dt[:, 2] = -1
    dt[:, 3] = -np.sum(tangent * x[b, 2], axis=1)
    size = np.stack((np.ones_like(ds), ds, dt, ds * dt), axis=-1)
    outer = 4 * n + 4 + np.arange(4 * len(ring), dtype=np.int32).reshape(-1, 4)
    return CubicMesh(
        np.concatenate((core.x, x, ring)),
        np.concatenate((core.vertex, join, annulus.vertex + offset)),
        np.concatenate((core.size, size, annulus.size)),
        np.concatenate((core.index, index, outer)),
        np.concatenate((np.zeros(offset, np.int32), annulus.boundary)),
    )


def _aligned_mesh(n_flux, n_tht, center, width, h_axis, evaluate, spacing, fix_axis_nodes):
    """Map sqrt(normalized flux) and angle to cubic Bézier coefficients.

    evaluate returns positions, physical flux gradients and Hessians at
    the requested ray intersections. At the axis use the quadratic limit.
    """
    _count(n_flux, "n_flux", 3)
    _count(n_tht, "n_tht", 4)
    theta = np.arange(n_tht) * (2 * np.pi / n_tht)
    rays = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    tangent = np.stack((-np.sin(theta), np.cos(theta)), axis=1)
    s, gradient = spacing.points(n_flux, bc_type="not-a-knot")
    ds = 1 / (3 * (n_flux - 1))
    dt = 2 * np.pi / (3 * n_tht)
    x = np.zeros((n_flux, n_tht, 4, 2))
    curvature = h_axis / (2 * width)
    c = np.einsum("ni,ij,nj->n", rays, curvature, rays)
    if not np.all(c > 0):
        raise ValueError("Expected a positive definite magnetic axis")
    dc = np.einsum("ni,ij,nj->n", tangent, curvature, rays)
    scale = ds * gradient[0] / np.sqrt(c)
    x[0, :, 0] = center
    x[0, :, 1] = scale[:, None] * rays
    x[0, :, 3] = (dt * scale)[:, None] * (tangent - (dc / c)[:, None] * rays)

    # Keep the last surface slightly inside the Dirichlet wall.
    fraction = s[1:] * np.sqrt(1.0 - 1.0e-8)
    dpsi = 2 * width * s[1:] * gradient[1:] * (1.0 - 1.0e-8) * ds
    out = x[1:].reshape(-1, 4, 2)
    for start in range(0, len(out), 256):
        ids = np.arange(start, min(start + 256, len(out)))
        i, j = np.divmod(ids, n_tht)
        u, v = rays[j], tangent[j]
        location, g, h = evaluate(u, fraction[i])
        radius = ((location - center) * u).sum(axis=1)
        radial = (g * u).sum(axis=1)
        if not np.all(radial > 0):
            raise ValueError("Flux must increase along every outward ray")
        angular = (g * v).sum(axis=1)
        dx = radius[:, None] * (v - (angular / radial)[:, None] * u)
        derivative = angular + np.einsum("ni,nij,nj->n", u, h, dx)
        scale = dpsi[i] / radial
        out[ids, 0] = location
        out[ids, 1] = scale[:, None] * u
        out[ids, 2] = dt * dx
        out[ids, 3] = (dt * scale)[:, None] * (v - (derivative / radial)[:, None] * u)
    return _polar_mesh(x.reshape(-1, 4, 2), n_tht, fix_axis_nodes)
