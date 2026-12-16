"""GEQDSK equilibria, JOREK profile conversion and closed flux surfaces."""

import re
from dataclasses import dataclass, replace
from itertools import islice
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root

from ..core.mesh import CubicMesh, GridSpacing, _aligned_mesh
from ..physics.profiles import EquilibriumProfiles, FluxProfile, NumericalProfile

_MU0 = 4.0e-7 * np.pi
_DEFAULT_SPACING = GridSpacing()
_REAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+|[+-]\d{3}(?![\d.]))?")


def _numbers(lines):
    """Respect fixed-width fields, including adjacent signs and omitted exponent letters.

    Some writers restart the 5E16.9 format at each new Z or boundary
    point. Treat short records as complete, without padding them with zeros.
    """
    for line in lines:
        text = line.rstrip()
        if not text:
            continue
        fields = []
        if len(text) % 16 == 0:
            fields = [text[i : i + 16].strip() for i in range(0, len(text), 16)]
        if not fields or not all(_REAL.fullmatch(f) for f in fields):
            fields = _REAL.findall(text)
            if _REAL.sub("", text).strip(" \t,"):
                raise ValueError("Malformed GEQDSK numeric record")
        for field in fields:
            number = re.sub(r"(?<=[0-9.])([+-]\d{3})$", r"E\1", field)
            value = float(number.replace("d", "e").replace("D", "E"))
            if not np.isfinite(value):
                raise ValueError("Nonfinite GEQDSK value")
            yield value


def _tabulated(x, y):
    return FluxProfile(
        float(y[0]),
        float(y[-1]),
        (0.0, 0.0, 0.0, 1.0, 99.0),
        table=NumericalProfile(x, y),
    )


@dataclass(frozen=True)
class GEQDSK:
    """Dimensional GEQDSK data in the original file convention.

    The flux grid is indexed as psi[Z,R]. The 1-D source profiles follow
    the file order from magnetic axis to separatrix. Pressure is in Pa,
    flux in Wb per radian, lengths in m and plasma current in A.
    """

    title: str
    r: np.ndarray
    z: np.ndarray
    psi: np.ndarray
    r_axis: float
    z_axis: float
    psi_axis: float
    psi_boundary: float
    r_ref: float
    b_ref: float
    current: float
    fpol: np.ndarray
    pressure: np.ndarray
    ffprime: np.ndarray
    pprime: np.ndarray
    q: np.ndarray
    boundary: np.ndarray
    limiter: np.ndarray

    @property
    def psi_n(self):
        return np.linspace(0.0, 1.0, len(self.r))

    def integrated_profiles(self):
        """Reconstruct pressure and F from p' and FF' using their edge values.

        Some files contain pressure and F samples that are inconsistent
        with the gradients used for the original Grad-Shafranov balance.
        Only use this explicit alternative when the derivatives are trusted.
        """
        dpsi = (self.psi_boundary - self.psi_axis) / (len(self.r) - 1)

        def integrate(gradient, boundary):
            delta = cumulative_trapezoid(gradient, dx=dpsi, initial=0.0)
            return boundary + (delta - delta[-1])

        pressure = integrate(self.pprime, self.pressure[-1])
        square = integrate(2.0 * self.ffprime, self.fpol[-1] ** 2)
        if np.any(square <= 0) or np.any(self.fpol * self.fpol[-1] <= 0):
            raise ValueError("Cannot reconstruct a nonvanishing toroidal field from FF'")
        if np.any(pressure < 0):
            raise ValueError("Integrated GEQDSK pressure becomes negative")
        return replace(self, pressure=pressure, fpol=np.copysign(np.sqrt(square), self.fpol[-1]))

    def jorek_profiles(self, *, pres_bnd=10.0, r_ref=None):
        """Convert the 1-D profiles as in JOREK's eqdsk2jorek utility.

        Use the sign of plasma current for the historical FF' convention.
        Density is prescribed by the converter. Its temperature is the
        normalized total pressure divided by density. Set r_ref=2.96 for
        JOREK's JET preset. No extrapolated negative pressure is accepted.
        """
        if not np.isfinite(pres_bnd) or pres_bnd < 0:
            raise ValueError("Expected a nonnegative external pressure in Pa")
        if r_ref is None:
            r_ref = self.r_ref
        if not np.isfinite(r_ref) or r_ref <= 0:
            raise ValueError("Expected a positive reference radius")
        if not self.current:
            raise ValueError("The JOREK profile convention needs nonzero plasma current")
        n = len(self.r)
        n_sol = (n - 1) // 2
        x = np.concatenate((self.psi_n, 1.0 + 0.5 * np.arange(1, n_sol + 1) / n_sol))
        cutoff = 0.5 * (1.0 - np.tanh((x - 1.0) / 0.005))
        density = 0.99 * cutoff + 0.01
        drive = np.pad(self.ffprime, (0, n_sol), mode="edge")
        drive[n - 2] = self.ffprime[-1]
        drive *= -np.sign(self.current) * cutoff
        slope = (self.pressure[-1] - self.pressure[-2]) * (n - 1)
        difference = pres_bnd - self.pressure[-1]
        outside = (
            self.pressure[-1] + difference * np.tanh((x[n:] - 1.0) * slope / difference)
            if difference != 0
            else np.full(n_sol, pres_bnd)
        )
        pressure = np.concatenate((self.pressure, outside))
        if np.any(pressure < 0):
            raise ValueError(
                "The JOREK pressure extension becomes negative. Check the input pressure "
                "and choose pres_bnd consistent with the edge pressure and gradient"
            )
        return EquilibriumProfiles(
            -r_ref * self.b_ref,
            _tabulated(x, density),
            _tabulated(x, _MU0 * pressure / density),
            _tabulated(x, drive),
        )

    def closed_profiles(self, *, edge=0.98, density=None, ion_fraction=None, rotation=None):
        """Restrict the physical profiles to the chosen closed flux surface.

        Orient flux to increase outwards. The JOREX source in Δ*ψ is the
        negative of the conventional FF' in that orientation. Density is
        not supplied by GEQDSK. Default to uniform normalized density 1.
        If supplied, density and rotation use the new local flux coordinate.
        """
        _check_edge(edge)
        x = self.psi_n
        grid = x * edge
        wall = np.interp(edge, x, self.fpol)
        if wall == 0:
            raise ValueError("GEQDSK needs a nonzero toroidal field at the limiter")
        pressure = _MU0 * np.interp(grid, x, self.pressure)
        if np.any(pressure <= 0):
            raise ValueError("Choose an interior flux surface with positive pressure")
        if density is None:
            density = FluxProfile(1.0, 1.0, (0.0, 0.0, 0.0, 1.0, 99.0))
        width = edge * abs(self.psi_boundary - self.psi_axis)
        rho = density.evaluate(x, width, xp=np)[0]
        if not np.all(rho > 0):
            raise ValueError("Expected a positive density profile")
        temperature = pressure / rho
        electron = None
        if ion_fraction is not None:
            if not 0 < ion_fraction < 1:
                raise ValueError("ion_fraction must be between zero and one")
            electron = _tabulated(x, (1 - ion_fraction) * temperature)
            temperature = ion_fraction * temperature
        sign = np.sign(self.psi_boundary - self.psi_axis)
        current = -sign * np.interp(grid, x, self.ffprime)
        return EquilibriumProfiles(
            -wall,
            density,
            _tabulated(x, temperature),
            _tabulated(x, current),
            electron_temperature=electron,
            rotation=rotation,
        )

    def aligned_mesh(
        self, n_flux, n_tht, *, edge=0.98, spacing=_DEFAULT_SPACING, fix_axis_nodes=False
    ) -> CubicMesh:
        """Trace the closed, star-shaped core without crossing an X-point.

        Use the bicubic interpolation of the supplied R,Z flux grid for
        the contour geometry, including both first and mixed derivatives.
        Solve force balance on this mesh with the matching closed_profiles.
        """
        _check_edge(edge)
        sign = np.sign(self.psi_boundary - self.psi_axis)
        spline = RectBivariateSpline(self.r, self.z, sign * (self.psi - self.psi_axis).T)

        def derivative(points, dr=0, dz=0):
            return spline.ev(points[..., 0], points[..., 1], dx=dr, dy=dz)

        def gradient(points):
            return np.stack([derivative(points, 1, 0), derivative(points, 0, 1)], axis=-1)

        def hessian(points):
            rz = derivative(points, 1, 1)
            return np.stack(
                [
                    np.stack([derivative(points, 2, 0), rz], axis=-1),
                    np.stack([rz, derivative(points, 0, 2)], axis=-1),
                ],
                axis=-2,
            )

        guess = np.array([self.r_axis, self.z_axis])
        axis = root(gradient, guess, jac=hessian)
        center = axis.x
        h_axis = hessian(center)
        cell = np.array([self.r[1] - self.r[0], self.z[1] - self.z[0]])
        span = abs(self.psi_boundary - self.psi_axis)
        if (
            np.max(abs(center - guess) / cell) > 2
            or np.linalg.norm(gradient(center) * cell) > 1.0e-8 * span
            or np.linalg.eigvalsh(h_axis).min() <= 0
        ):
            raise ValueError("Could not locate a nondegenerate magnetic axis on the GEQDSK grid")
        minimum = float(derivative(center))
        width = edge * span - minimum
        if not width > 0 or abs(minimum) > 0.02 * span:
            raise ValueError("GEQDSK axis flux and grid disagree")
        lower = np.array([self.r[0], self.z[0]])
        upper = np.array([self.r[-1], self.z[-1]])

        def intersections(rays, fractions):
            # Find the first outward crossing. The far end of a ray can
            # fall back below the target in the private flux region.
            distance = np.where(rays > 0, upper - center, lower - center)
            limits = np.full_like(rays, np.inf)
            np.divide(distance, rays, out=limits, where=rays != 0)
            limit = np.min(limits, axis=1)
            if np.any(limit <= 0):
                raise ValueError("Magnetic axis outside the GEQDSK grid")
            n = 2 * max(len(self.r), len(self.z))
            radii = limit[:, None] * np.linspace(0.0, 1.0, n + 1)
            samples = derivative(center + radii[..., None] * rays[:, None, :])
            level = minimum + width * fractions**2
            hit = samples >= level[:, None]
            first = np.argmax(hit, axis=1)
            interior = np.arange(n)[None, :] < first[:, None]
            if np.any(first == 0) or np.any(
                (np.diff(samples, axis=1) < -1.0e-9 * width) & interior
            ):
                raise ValueError(
                    "Expected nested GEQDSK surfaces inside the grid. Choose a smaller edge"
                )
            lo = limit * (first - 1) / n
            hi = limit * first / n
            for _ in range(43):
                mid = 0.5 * (lo + hi)
                above = derivative(center + mid[:, None] * rays) >= level
                lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
            points = center + 0.5 * (lo + hi)[:, None] * rays
            return points, gradient(points), hessian(points)

        return _aligned_mesh(
            n_flux, n_tht, center, width, h_axis, intersections, spacing, fix_axis_nodes
        )


def _check_edge(edge):
    if isinstance(edge, bool) or not isinstance(edge, Real) or not 0 < edge <= 1:
        raise ValueError("Expected 0 < edge <= 1 in original normalized flux")


def read_eqdsk(path) -> GEQDSK:
    """Read a fixed-width or whitespace-delimited G-EQDSK text file."""
    with Path(path).open(encoding="ascii", errors="replace") as file:
        head = file.readline().rstrip()
        match = re.search(r"\s+(\d+)\s+(\d+)\s*$", head)
        if match:
            nr, nz = map(int, match.groups())
            title = head[: match.start()].strip()
        elif len(head) >= 60 and head[52:60].isdigit():
            nr, nz = int(head[52:56]), int(head[56:60])
            title = head[:52].strip()
        else:
            raise ValueError("Expected GEQDSK header ending in grid dimensions")
        if nr < 4 or nz < 4:
            raise ValueError("GEQDSK needs at least four nodes on each axis")
        numbers = _numbers(file)

        def take(count):
            # Avoid allocating a header-declared number of entries up front.
            data = np.fromiter(islice(numbers, count), dtype=np.float64)
            if len(data) != count:
                raise ValueError("Truncated GEQDSK data")
            return data

        header = take(20)
        rdim, zdim, rref, rleft, zmid, ra, za, pa, pb, bref, current = header[:11]
        if rdim <= 0 or zdim <= 0 or rref <= 0:
            raise ValueError("Invalid GEQDSK grid dimensions or reference radius")
        fpol, pressure, ffprime, pprime = take(4 * nr).reshape(4, nr)
        psi = take(nr * nz).reshape(nz, nr)
        q = take(nr)
        counts = take(2)
        if np.any((counts < 0) | (counts != np.floor(counts))):
            raise ValueError("Expected nonnegative GEQDSK contour counts")
        boundary, limiter = (take(2 * int(n)).reshape(-1, 2) for n in counts)

    r = np.linspace(rleft, rleft + rdim, nr)
    z = np.linspace(zmid - zdim / 2, zmid + zdim / 2, nz)
    if not (r[0] <= ra <= r[-1] and z[0] <= za <= z[-1]):
        raise ValueError("GEQDSK magnetic axis is outside the R,Z grid")
    # Fiesta exports may exchange the two fluxes in the first header
    # record. Compare both repeated pairs with the grid at the stated axis.
    if not np.allclose((pa, pb), header[[11, 17]], atol=0.0, rtol=1.0e-8):
        at_axis = RectBivariateSpline(r, z, psi.T).ev(ra, za)
        if header[11] != header[17] and abs(at_axis - header[11]) < abs(at_axis - pa):
            pa, pb = header[[11, 17]]
    if pa == pb:
        raise ValueError("GEQDSK has zero flux span")
    return GEQDSK(
        title,
        r,
        z,
        psi,
        ra,
        za,
        pa,
        pb,
        rref,
        bref,
        current,
        fpol,
        pressure,
        ffprime,
        pprime,
        q,
        boundary,
        limiter,
    )
