"""Single- and double-null Grad–Shafranov equilibria on connected cubic flux patches.

In coordinates q = (R²-R₀²)/(2 R₀ a), y = (Z-Z₀)/b the poloidal flux is

    ψ / width = q² + 2q(c y²+d y) + A y² - 1 = u² + g(y) - 1.

Taking u = q+c y²+d y makes the branches of each surface explicit. The
radial Grad–Shafranov operator annihilates q and maps q² to 2 R²/(R₀ a)².
The resulting source is affine in R², so both FF' and p' are constant.
The axis is at (u,y)=(0,0) and the selected saddles are at (0,±1).
"""

import warnings
from dataclasses import dataclass

import jax
import numpy as np

from ..core.mesh import BoundaryRegion, CellRegion, CubicMesh, _count
from ..core.ordered_inputs import _basis
from ..models.model199 import ReducedMHD, _reduced_current_source
from ..physics.profiles import EquilibriumProfiles, FluxProfile
from ..solvers.assembly import _fixed_blocks
from .initialization import Equilibrium, _check_convergence, _Elements, _factor

_current_source = jax.jit(_reduced_current_source)


@dataclass(frozen=True)
class _Solution:
    r0: float
    z0: float
    a: float
    b: float
    width: float
    xcase: int

    @property
    def c(self):
        return 1.0 if self.xcase == 3 else 0.8

    @property
    def d(self):
        return (1 / self.c - self.c) * (-1 if self.xcase == 1 else 1)

    @property
    def k(self):
        return 3 - self.c**2

    def g(self, y):
        return y**2 * (self.k - 2 * self.c * self.d * y - self.c**2 * y**2)

    def dg(self, y):
        return 2 * y * (self.k - 3 * self.c * self.d * y - 2 * self.c**2 * y**2)

    def ddg(self, y):
        return 2 * (self.k - 6 * self.c * self.d * y - 6 * self.c**2 * y**2)

    def invert(self, level, end, leg):
        """Invert a monotone half of g between the midplane, null and target."""
        lo = np.full_like(level, 1.0 if leg else 0.0)
        hi = np.full_like(level, abs(end))
        sign = np.sign(end)
        for _ in range(51):
            mid = (lo + hi) / 2
            left = (self.g(sign * mid) > level) if leg else (self.g(sign * mid) < level)
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        return sign * (lo + hi) / 2

    def source(self):
        """Return the constant −F dF/dψ and −dp/dψ."""
        drive = 2 * (self.k + self.d**2 - self.c * self.r0 / self.a) / self.b**2
        pressure = 2 / (self.r0 * self.a) ** 2 + 2 * self.c / (self.r0 * self.a * self.b**2)
        return self.width * drive, self.width * pressure

    def coefficients(self, uy, s, t):
        """Map unit (u,y) tangents and their mixed partials into R,Z,ψ."""
        u, y = uy.T
        us, ys = s.T
        ut, yt = t.T
        q = u - y * (self.c * y + self.d)
        square = self.r0**2 + 2 * self.r0 * self.a * q
        if np.any(square <= 0):
            raise ValueError("Divertor crosses R=0. Increase R_geo or decrease amin")
        r = np.sqrt(square)
        factor = self.r0 * self.a / r
        slope = 2 * self.c * y + self.d
        rs, rt = factor * (us - slope * ys), factor * (ut - slope * yt)
        rst = -rs * rt / r - 2 * self.c * factor * ys * yt
        x = np.stack(
            (
                np.column_stack((r, rs, rt, rst)),
                np.column_stack((self.z0 + self.b * y, self.b * ys, self.b * yt, 0 * y)),
            ),
            axis=-1,
        )
        psi = self.width * np.column_stack(
            (
                u**2 + self.g(y) - 1,
                2 * u * us + self.dg(y) * ys,
                np.zeros_like(y),  # the poloidal tangent follows a flux surface
                2 * us * ut + self.ddg(y) * ys * yt,
            )
        )
        return x, psi


def _patch(solution, levels, pole, side, n, target):
    """One quadrant from the polar seam towards the midplane or a target.

    An open contour crosses the seam at u=±sqrt(ψ_N−1). A closed or
    private contour turns at u=0. Parameterize the two sides of the
    separatrix separately to avoid dividing by the gradient at a null.
    """
    level = levels[:, None]
    p = np.linspace(0.0, 1.0, n + 1)
    has_null = solution.xcase == 3 or solution.xcase == (1 if pole < 0 else 2)
    if has_null:
        # At a null, the natural distance between flux layers scales
        # as sqrt(|ψ_N-1|). Match the first angular panel to that scale.
        first = np.sqrt(levels[levels > 1][0] - 1)
        length = np.sqrt(1 - solution.g(pole * target)) if target else np.pi / 2
        ratio = np.clip(1.4 * n * first / length, 0.1, 1.0)
        p = p * (ratio + (1 - ratio) * p)
    if target is not None:
        stop = solution.g(pole * target)
        if stop >= levels[0]:
            raise ValueError("Divertor target must extend beyond the last private surface")
        gy = np.minimum(level, 1.0) * (1 - p**2) + stop * p**2
        y = solution.invert(gy, pole * target, True)
        y[:, -1] = pole * target
    else:
        cap = np.minimum(level, 1.0) if has_null else level
        gy = cap * np.cos(0.5 * np.pi * p) ** 2
        if not has_null and solution.g(pole) < levels[-1]:
            raise ValueError("The outermost surface crosses the opposite pole")
        y = solution.invert(gy, pole, False)
        y[:, -1] = 0.0
        y[0] = 0.0
    if has_null:
        y[levels >= 1.0, 0] = pole
    u = side * np.sqrt(np.maximum(level - gy, 0))
    return np.stack((u, y), axis=-1)


def _patches(solution, closed, private, opened, n_tht, n_leg, n_open, target):
    """Join patches by logical seam coordinates, including the collapsed axis."""
    ids = {}
    points, cells, domains, boundaries = [], [], [], []
    for pole in (-1, 1):
        has_null = solution.xcase == 3 or solution.xcase == (1 if pole < 0 else 2)
        for side in (-1, 1):
            wall = BoundaryRegion.INNER_WALL if side < 0 else BoundaryRegion.OUTER_WALL
            plate = (
                (BoundaryRegion.LOWER_INNER_TARGET, BoundaryRegion.LOWER_OUTER_TARGET)
                if pole < 0
                else (BoundaryRegion.UPPER_INNER_TARGET, BoundaryRegion.UPPER_OUTER_TARGET)
            )[int(side > 0)]
            dome = BoundaryRegion.LOWER_DOME if pole < 0 else BoundaryRegion.UPPER_DOME
            quarter = pole + 1 + int(side > 0)
            panels = n_tht // 4 + int(quarter < n_tht % 4)
            for leg in range(1 + has_null):
                n = n_leg - 1 if leg else panels
                inside = private if leg else closed
                levels = np.r_[inside, opened]
                grid = _patch(solution, levels, pole, side, n, target if leg else None)
                nodes = np.empty((len(levels), n + 1), dtype=np.int32)
                sep = len(inside) - 1
                for i, j in np.ndindex(nodes.shape):
                    # The two signs of u meet inside each cap. Outside
                    # the separatrix each side continues onto its own leg.
                    if j == 0:
                        key = (
                            pole,
                            side if has_null and i > sep else 0,
                            leg if i < sep else 0,
                            i - sep,
                            0,
                        )
                    elif not leg and j == n:
                        key = (0, side, 0, i - sep, 0)
                    else:
                        key = (pole, side, leg, i - sep, j)
                    if key not in ids:
                        ids[key] = len(points)
                        points.append(grid[i, j])
                    nodes[i, j] = ids[key]

                # s increases with flux. t is counter-clockwise around
                # the core and around the corresponding private cap.
                reverse = (pole == side) != bool(leg)
                if reverse:
                    nodes = nodes[:, ::-1]
                vertex = np.stack(
                    (nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]), axis=-1
                )
                region = np.full(vertex.shape[:2], CellRegion.SOL, dtype=np.int32)
                if leg:
                    region[:sep] = (
                        CellRegion.LOWER_PRIVATE if pole < 0 else CellRegion.UPPER_PRIVATE
                    )
                else:
                    region[:sep] = CellRegion.CORE
                region[sep + n_open :] = CellRegion.WALL_EXTENSION
                boundary = np.zeros_like(vertex)
                boundary[-1, :, 1] = wall
                if leg:
                    boundary[0, :, 3] = dome
                    boundary[:, 0 if reverse else -1, 0 if reverse else 2] = plate
                cells.append(vertex.reshape(-1, 4))
                domains.append(region.ravel())
                boundaries.append(boundary.reshape(-1, 4))
    return (
        np.array(points),
        np.concatenate(cells),
        np.concatenate(domains),
        np.concatenate(boundaries),
    )


def _unit(a):
    lengths = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(lengths > 0, lengths, 1)


def _geometry(solution, points, cells, regions, boundaries, fix_axis_nodes):
    """Construct signed Bézier offsets. Each X-point has four local frames.

    Eight sectors meet there. Opposite radial spokes share a derivative,
    as do the opposite separatrix tangents. All four frames share the
    value and each has its own mixed derivative.
    """
    here = points[cells]
    ds = here[:, [1, 0, 3, 2]] - here
    dt = here[:, [3, 2, 1, 0]] - here
    radial = np.zeros_like(points)
    np.add.at(radial, cells, _unit(ds) * np.array([1, -1, -1, 1])[None, :, None])
    radial = _unit(radial)
    tangent = _unit(np.column_stack((-solution.dg(points[:, 1]), 2 * points[:, 0])))
    axis = (points == 0).all(axis=1)
    index = np.arange(4 * len(points), dtype=np.int32).reshape(-1, 4)
    index[axis, 0] = index[axis, 0][0]
    nulls = np.flatnonzero((points[:, 0] == 0) & (abs(points[:, 1]) == 1))
    for node in nulls:
        where = cells == node
        pole = points[node, 1]
        slope = np.sqrt(-solution.ddg(pole) / 2)
        vertical = abs(ds[where][:, 1]) > abs(ds[where][:, 0])
        positive = np.prod(dt[where], axis=1) > 0
        frame = 2 * vertical.astype(int) + positive
        extra = np.arange(len(points), len(points) + 3)
        group = np.r_[node, extra]
        cells[where] = group[frame]
        points = np.vstack((points, points[[node] * 3]))
        radial = np.vstack((radial, np.zeros((3, 2))))
        tangent = np.vstack((tangent, np.zeros((3, 2))))
        radial[group] = np.repeat(np.eye(2), 2, axis=0)
        tangent[group] = _unit(np.array([[-slope, 1.0], [slope, 1.0]] * 2))
        index = np.vstack((index, 4 * extra[:, None] + np.arange(4)))
        index[group, 0] = index[node, 0]
        index[group, 1] = index[group[[0, 0, 2, 2]], 1]
        index[group, 2] = index[group[[0, 1, 0, 1]], 2]

    _, index = np.unique(index, return_inverse=True)
    index = index.reshape(-1, 4).astype(np.int32)
    x, psi = solution.coefficients(points, radial, tangent)

    def size(chord, direction):
        scale = np.linalg.norm(chord, axis=-1) / 3
        return np.copysign(scale, np.sum(chord * direction[cells], axis=-1))

    s, t = size(ds, radial), size(dt, tangent)
    # At the turn of a hyperbola, the chord to the next angular point
    # can greatly exceed the local radius of curvature. Cap the tangent
    # using the curvature of u²+g(y)=constant, to avoid a folded strip.
    u, y = points.T
    tu, ty = tangent.T
    gradient = np.hypot(2 * u, solution.dg(y))
    curvature = abs(2 * tu**2 + solution.ddg(y) * ty**2)
    radius = np.divide(
        gradient, curvature, out=np.full_like(u, np.inf), where=(curvature > 0) & (gradient > 1e-12)
    )
    t = np.copysign(np.minimum(abs(t), 0.4 * radius[cells]), t)
    # Angular and mixed geometry vanish at the collapsed edge, but the
    # field degrees there remain active unless explicitly fixed.
    collapsed = 0.0 if fix_axis_nodes else np.array([1.0, 1.0, -1.0, -1.0])
    t = np.where(t == 0, collapsed, t)
    sizes = np.stack((np.ones_like(s), s, t, s * t), axis=-1)
    flags = np.zeros(len(x), dtype=np.int32)
    edges = np.where(boundaries != 0)
    for end in (0, 1):
        np.bitwise_or.at(flags, cells[edges[0], (edges[1] + end) % 4], 1 + edges[1] % 2)
    mesh = CubicMesh(x, cells, sizes, index, flags, regions, boundaries)
    return mesh, psi


def _check_null_sectors(mesh):
    """Check between Gauss points where narrow flux layers turn sharply."""
    values = mesh.index[:, 0]
    nearby = np.any(np.bincount(values)[values[mesh.vertex]] == 4, axis=1)
    grid = np.linspace(0, 1, 17)
    ds, dt = _basis(np.repeat(grid, 17), np.tile(grid, 17))[1:3]
    x = (mesh.x[mesh.vertex[nearby]] * mesh.size[nearby, ..., None]).reshape(-1, 16, 2)
    rs, zs = np.moveaxis(ds @ x, -1, 0)
    rt, zt = np.moveaxis(dt @ x, -1, 0)
    if np.any(rs * zt - rt * zs <= 0):
        raise ValueError("Folded X-point patch. Refine n_tht and n_leg or widen the flux layers")


def _profiles(solution, f0):
    """A balanced analytical control with uniform density and linear pressure."""
    ff, minus_dp = solution.source()
    slope = minus_dp * solution.width

    def constant(value):
        return FluxProfile(value, value, (0.0, 0.0, 0.0, 1.0, 99.0))

    temperature = FluxProfile(2 * slope, slope, (-1.0, 0.0, 0.0, 1.0, 99.0))
    return EquilibriumProfiles(f0, constant(1.0), temperature, constant(ff))


def _mix_picard(fe, history, psi, correction, relaxation):
    """Anderson mixing of the last four differences of damped Picard iterates."""
    # Compare flux corrections at Gauss points. A norm of the coefficients
    # would mix values and derivatives in differently scaled local frames.
    change = fe.value @ correction
    trial = psi - relaxation * correction
    if len(history) == 5:
        history.pop(0)
    history.append((change, trial))
    if len(history) == 1:
        return trial
    differences = np.column_stack([old - change for old, _ in history[:-1]])
    factors = np.linalg.lstsq(differences, -change, rcond=1e-10)[0]
    # Differences vanish identically on prescribed boundary degrees.
    return trial + sum(
        factor * (old - trial) for factor, (_, old) in zip(factors, history[:-1], strict=True)
    )


def solve_diverted_equilibrium(
    equilibrium: Equilibrium,
    profiles: EquilibriumProfiles | None = None,
    *,
    tolerance: float = 1.0e-10,
    max_iterations: int = 200,
    relaxation: float = 0.5,
    taper_private: bool = True,
) -> Equilibrium:
    """Balance prescribed profiles on an existing single- or double-null grid.

    Keep the initial cubic flux trace on walls, domes and target plates.
    Each Picard iteration locates the magnetic axis and active separatrix
    anew. By default the current drive and initial thermodynamic fields use
    the reduced-MHD private-flux tapers. Set taper_private=False to continue
    the flux functions unmodified into the private legs.
    """
    mesh = equilibrium.mesh
    if mesh.regions is None:
        raise ValueError("Expected a diverted mesh with X-point regions")
    _check_convergence(tolerance, max_iterations, relaxation)
    if profiles is None:
        profiles = equilibrium.profiles
    fe = _Elements(mesh)
    weight = fe.area / fe.r
    stiffness = fe.stiffness(weight)
    solve, free = _factor(stiffness, _fixed_blocks(mesh))
    # Start at the supplied field so that the critical-point search has
    # its original topology. Only free coefficients receive corrections.
    psi = np.empty(fe.n)
    psi[mesh.index] = equilibrium.psi
    physics = ReducedMHD(equilibrium=profiles)
    history = []
    best_error = np.inf
    for i in range(1, max_iterations + 1):
        nodal = psi[mesh.index]
        locations, saddles = fe.diverted_locations(nodal)
        axis, xpoint = float(locations[0]), float(locations[3])
        if not (np.isfinite(axis) and np.isfinite(xpoint) and axis < xpoint):
            raise ValueError("Expected a finite magnetic axis below the separatrix flux")
        flux = fe.value @ psi
        if taper_private:
            source = np.asarray(
                _current_source(fe.r, flux, axis, xpoint, physics, z=fe.z, saddles=saddles)
            )
        else:
            width = xpoint - axis
            source = profiles.current(fe.r, (flux - axis) / width, width, xp=np)
        load = fe.value.T @ (weight * source)
        residual = stiffness @ psi + load
        scale = np.linalg.norm(load[free])
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("The equilibrium needs a finite, nonzero current drive")
        error = np.linalg.norm(residual[free]) / scale
        if error < tolerance:
            # The reduced current constraint and induction equation both
            # test j with dR dZ / R, unlike the volume-weighted scalar fields.
            current = fe.project(source, weight=weight)[mesh.index]
            return Equilibrium(
                mesh,
                profiles,
                nodal,
                current,
                axis,
                i,
                float(error),
                boundary_flux=xpoint,
                taper_private=taper_private,
            )
        if error > 2.0 * best_error:
            # Restart Anderson mixing on a residual spike.
            history.clear()
        best_error = min(best_error, error)
        psi = _mix_picard(fe, history, psi, solve(residual), relaxation)
    raise RuntimeError(
        f"Diverted Grad-Shafranov failed after {max_iterations} iterations, residual {error:.3e}"
    )


def diverted_equilibrium(
    n_flux,
    n_tht,
    n_open,
    n_private,
    n_leg,
    *,
    xcase=1,
    r_geo=10.0,
    z_geo=0.0,
    amin=1.0,
    ellip=1.5,
    flux_width=0.1,
    dpsi_open=0.04,
    dpsi_private=0.04,
    leg_length=0.25,
    n_wall=0,
    wall_width=0.04,
    fix_axis_nodes=False,
    f0=10.0,
    profiles=None,
    solve_balance: bool = False,
    tolerance: float = 1.0e-10,
    max_iterations: int = 200,
    relaxation: float = 0.5,
    taper_private: bool = True,
):
    """Construct an analytic lower (1), upper (2) or balanced double null (3).

    The axis and separatrix count in n_flux. n_tht counts poloidal elements
    around the core. n_open and n_private are layers outside the core and
    inside each private cap. n_leg counts nodes from the null to the plate,
    at |Z-Z_geo| = (1 + leg_length) * ellip * amin. n_wall extends the open
    grid by wall_width. All three radial widths use sqrt(normalized flux).

    By default the scalar profiles balance the analytic ψ. Supplying other
    profiles gives a prescribed, generally unbalanced initial condition.
    With solve_balance=True, solve the discrete Grad–Shafranov equation
    for the chosen profiles using the analytic field as boundary data.
    """
    for value, name, minimum in (
        (n_flux, "n_flux", 3),
        (n_tht, "n_tht", 8),
        (n_open, "n_open", 1),
        (n_private, "n_private", 1),
        (n_leg, "n_leg", 2),
        (n_wall, "n_wall", 0),
        (xcase, "xcase", 1),
    ):
        _count(value, name, minimum)
    if xcase > 3:
        raise ValueError("Expected xcase 1, 2 or 3")
    positive = (r_geo, amin, ellip, flux_width, dpsi_open, dpsi_private, leg_length, wall_width)
    if not np.isfinite((*positive, z_geo, f0)).all() or min(positive) <= 0 or f0 == 0:
        raise ValueError("Expected positive finite grid dimensions and nonzero F0")
    if dpsi_private >= 1 or (1 + dpsi_open + (wall_width if n_wall else 0)) ** 2 >= 2:
        raise ValueError("Expected private and open layers strictly within 0 < ψ_N < 2")
    solution = _Solution(r_geo, z_geo, amin, amin * ellip, flux_width, xcase)
    closed = np.sin(np.linspace(0, np.pi / 2, n_flux)) ** 2
    private = (1 - dpsi_private * np.linspace(1, 0, n_private + 1) ** 2) ** 2
    opened = (1 + dpsi_open * np.linspace(0, 1, n_open + 1)[1:] ** 2) ** 2
    if n_wall:
        wall = (1 + dpsi_open + wall_width * np.linspace(0, 1, n_wall + 1)[1:]) ** 2
        opened = np.r_[opened, wall]

    patches = _patches(solution, closed, private, opened, n_tht, n_leg, n_open, 1 + leg_length)
    mesh, psi = _geometry(solution, *patches, fix_axis_nodes)
    _check_null_sectors(mesh)
    ff, minus_dp = solution.source()
    r, rs, rt, rst = mesh.x[..., 0].T
    current = minus_dp * np.column_stack((r**2, 2 * r * rs, 2 * r * rt, 2 * (rs * rt + r * rst)))
    current[:, 0] += ff
    if profiles is None:
        profiles = _profiles(solution, f0)
    if solve_balance:
        return solve_diverted_equilibrium(
            Equilibrium(mesh, profiles, psi, current, -flux_width, 0, np.nan),
            tolerance=tolerance,
            max_iterations=max_iterations,
            relaxation=relaxation,
            taper_private=taper_private,
        )
    # Report the discretization residual of the sampled polynomial, as
    # distinct from convergence of an iterative equilibrium calculation.
    fe = _Elements(mesh)
    global_psi = np.empty(fe.n)
    global_psi[mesh.index] = psi
    weight = fe.area / fe.r
    source = profiles.current(fe.r, 1 + (fe.value @ global_psi) / flux_width, flux_width, xp=np)
    if not np.allclose(source, ff + minus_dp * fe.r**2, rtol=1e-10, atol=1e-13):
        warnings.warn(
            "Prescribed profiles do not balance the analytic diverted flux. "
            "The initial current is Δ*ψ of the supplied magnetic geometry.",
            RuntimeWarning,
            stacklevel=2,
        )
    load = fe.value.T @ (weight * source)
    residual = fe.stiffness(weight) @ global_psi + load
    free = np.ones(fe.n, dtype=bool)
    free[_fixed_blocks(mesh)] = False
    error = np.linalg.norm(residual[free]) / max(np.linalg.norm(load[free]), 1e-30)
    return Equilibrium(mesh, profiles, psi, current, -flux_width, 0, float(error))
