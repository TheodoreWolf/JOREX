"""Fixed-boundary Grad–Shafranov solve and cubic MHD initial conditions.

This host setup factors scalar sparse matrices once. The returned Restart is
also the input to the JAX time integrators. Coordinates and fields use JOREK
units and signs, with the magnetic axis at a minimum of poloidal flux.
"""

from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from ..core.elements import gauss4
from ..core.flux import _axis_location, _diverted_locations, flux_search
from ..core.fourier import resolve_spectrum
from ..core.layout import SUPPORTED_MODELS, FieldLayout
from ..core.mesh import (
    CellRegion,
    CubicMesh,
    GridSpacing,
    _aligned_mesh,
    _count,
    polar_mesh,
    rectangular_mesh,
    square_polar_mesh,
)
from ..core.ordered_inputs import _basis, _intersections, _quadrature, _surface_tree
from ..core.restart import Restart
from ..models.reference.kink import _table
from ..physics.profiles import EquilibriumProfiles
from ..physics.rmp import boundary_nodes
from ..physics.transport import vertical_taper
from ..solvers.assembly import _fixed_blocks
from .device_equilibrium import build_solver
from .eqdsk import GEQDSK, read_eqdsk
from .namelist import _array, _group, _integer, _logical, _real, _spectrum, load_namelist
from .poloidal import polar_flux_table, wall_coefficients

_locate_axis = jax.jit(_axis_location)
_locate_diverted = jax.jit(partial(_diverted_locations, include_saddles=True))


def _weighted(a, weight, b):
    return (a.T @ b.multiply(weight[:, None])).tocsc()


def _factor(matrix, fixed=()):
    """Eliminate prescribed zero values and inactive axis derivatives."""
    free = matrix.diagonal() != 0
    if len(fixed):
        free[fixed] = False
    if not free.any():
        raise ValueError("No unconstrained degrees in the equilibrium solve")
    lu = splu(matrix[free][:, free].tocsc())

    def solve(rhs):
        result = np.zeros_like(rhs, dtype=float)
        result[free] = lu.solve(rhs[free])
        return result

    return solve, free


class _Elements:
    """Sparse maps from global cubic coefficients to four-by-four Gauss points."""

    def __init__(self, mesh, external_flux=None):
        self.mesh = mesh
        self.wall = None
        self.contact = 0.0
        if external_flux is not None:
            self.wall, self.contact = wall_coefficients(mesh, external_flux)
        # Several angular sectors meet at a single axis value on polar
        # meshes. Its distinct radial derivatives can admit nearby extrema.
        self.collapsed = np.count_nonzero(mesh.index[:, 0] == mesh.index[0, 0]) >= 4
        if self.collapsed or mesh.regions is not None:
            self.rz = mesh.x[mesh.vertex] * mesh.size[..., None]
        self.nodes = mesh.index[mesh.vertex].reshape(-1, 16)
        self.n = int(mesh.index.max()) + 1
        size = mesh.size.reshape(-1, 1, 16)
        h, hs, ht = _quadrature()[1][:3, None] * size
        x = mesh.x[mesh.vertex].reshape(-1, 16, 2)
        rs, zs = np.moveaxis(hs @ x, -1, 0)
        rt, zt = np.moveaxis(ht @ x, -1, 0)
        det = rs * zt - rt * zs
        self.r = (h @ x[..., 0, None]).ravel()
        self.z = (h @ x[..., 1, None]).ravel()
        if not (np.all(det > 0) and np.all(self.r > 0)):
            raise ValueError("Expected positive Jacobian and major radius at every Gauss point")
        w = np.asarray(gauss4()[1])
        self.area = (det * np.outer(w, w).ravel()).ravel()

        def operator(a):
            col = np.repeat(self.nodes, 16, axis=0).ravel()
            ptr = np.arange(0, len(col) + 1, 16)
            mat = csr_matrix((a.ravel(), col, ptr), shape=(len(self.r), self.n))
            mat.sum_duplicates()
            return mat

        self.value = operator(h)
        self.dr = operator((zt[..., None] * hs - zs[..., None] * ht) / det[..., None])
        self.dz = operator((rs[..., None] * ht - rt[..., None] * hs) / det[..., None])

    def stiffness(self, weight):
        return _weighted(self.dr, weight, self.dr) + _weighted(self.dz, weight, self.dz)

    @cached_property
    def _diverted_search(self):
        return jnp.asarray(self.rz), jnp.asarray(flux_search(self.mesh))

    def diverted_locations(self, nodal):
        psi = nodal[self.mesh.vertex] * self.mesh.size
        return _locate_diverted(psi, *self._diverted_search)

    def project(self, field, *, weight=None):
        if weight is None:
            weight = self.r * self.area
        solve, _ = _factor(_weighted(self.value, weight, self.value))
        # Project deviations from a constant. A large constant background
        # (notably F0) otherwise pollutes small mixed derivatives through
        # cancellation in the mass solve.
        baseline = field[0]
        variation = field - baseline
        result = solve(self.value.T @ (weight * variation))
        error = variation - self.value @ result
        result += solve(self.value.T @ (weight * error))
        result[self.mesh.index[:, 0]] += baseline
        return result

    def minimum(self, psi, samples, *, location=False):
        """Refine low-flux quadrature points to locate the interior minimum.

        Corners of a rectangular Dirichlet boundary are stationary too.
        Ranking by flux here keeps the iteration away from those roots.
        """
        if self.collapsed:
            coeff = psi[self.nodes].reshape(self.mesh.size.shape) * self.mesh.size
            axis, element, uv = _locate_axis(coeff, self.rz)
            if float(axis) < 0:
                return (int(element), np.asarray(uv)) if location else float(axis)
        q = samples.reshape(-1, 16)
        ids = np.argsort(q.min(axis=1))[:8]
        point = _quadrature()[0][np.argmin(q[ids], axis=1)]
        coeff = psi[self.nodes[ids]] * self.mesh.size[ids].reshape(-1, 16)
        best = np.inf
        for _ in range(16):
            terms = np.einsum("bqi,qi->bq", _basis(*point.T), coeff)
            value, ds, dt, st, ss, tt = terms
            k = value.argmin()
            if value[k] < best:
                best, element, uv = value[k], ids[k], point[k].copy()
            det = ss * tt - st * st
            safe = (det > 0) & (ss > 0)
            delta = np.stack((dt * st - ds * tt, ds * st - dt * ss), axis=1)
            delta = np.divide(delta, det[:, None], out=np.zeros_like(delta), where=safe[:, None])
            trial = np.clip(point + np.clip(delta, -0.25, 0.25), 0.0, 1.0)
            if np.max(abs(trial - point)) < 1.0e-11:
                break
            point = trial
        nodal = np.min(psi[self.mesh.index[:, 0]])
        if location:
            if nodal < best - 1.0e-10 * abs(nodal):
                raise ValueError("Could not locate the flux minimum")
            return element, uv
        return float(min(best, nodal))


@dataclass(frozen=True)
class Equilibrium:
    """Converged scalar fields in vertex,degree order on a fixed boundary."""

    mesh: CubicMesh
    profiles: EquilibriumProfiles
    psi: np.ndarray
    current: np.ndarray
    axis_flux: float
    iterations: int
    relative_residual: float
    boundary_flux: float = 0.0
    taper_private: bool = False

    @property
    def width(self):
        return self.boundary_flux - self.axis_flux


@partial(jax.jit, static_argnums=0)
def _source_derivatives(profiles, radius, flux, axis):
    """Differentiate the current drive, including profile normalization."""

    def source(psi, a):
        return profiles.current(radius, (psi - a) / -a, -a)

    _, linear = jax.linearize(source, flux, axis)
    return linear(jnp.ones_like(flux), 0.0), linear(jnp.zeros_like(flux), 1.0)


def _newton_correction(fe, profiles, psi, flux, axis, weight, stiffness, fixed, residual):
    # d(psi_axis)/d(psi_nodes) is the interpolation row at the stationary
    # point. The displacement of that point drops out because grad psi=0.
    e, uv = fe.minimum(psi, flux, location=True)
    row = _basis(*uv)[0] * fe.mesh.size[e].ravel()
    local = fe.nodes[e]
    dpsi, daxis = _source_derivatives(profiles, fe.r, flux, axis)
    diagonal = stiffness + _weighted(fe.value, weight * np.asarray(dpsi), fe.value)
    update = fe.value.T @ (weight * np.asarray(daxis))
    # Factor the sparse part once and apply the moving-axis rank-one
    # correction without materializing a dense global Jacobian.
    solve, _ = _factor(diagonal, fixed)
    z, y = solve(np.column_stack((residual, update))).T
    denominator = 1.0 + row @ y[local]
    if not np.isfinite(denominator) or abs(denominator) < 1.0e-13:
        raise RuntimeError("Singular moving-axis update in Grad-Shafranov Newton solve")
    return z - y * ((row @ z[local]) / denominator)


def _check_iteration(mesh, method, tolerance, max_iterations, relaxation):
    if mesh.regions is not None:
        raise ValueError("This solver requires an isoflux wall. Use diverted_equilibrium")
    if method not in ("picard", "newton"):
        raise ValueError("Expected picard or newton equilibrium method")
    _check_convergence(tolerance, max_iterations, relaxation)


def _check_convergence(tolerance, max_iterations, relaxation):
    if not 0 < tolerance < 1 or not 0 < relaxation <= 1:
        raise ValueError("Expected a positive tolerance below one and relaxation in (0,1]")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")


def prepare_equilibrium(
    mesh: CubicMesh,
    profiles: EquilibriumProfiles,
    *,
    method="newton",
    tolerance=1.0e-10,
    max_iterations=200,
    relaxation=1.0,
    external_flux=None,
):
    """Prepare a differentiable fixed-boundary equilibrium solver on a fixed mesh.

    The returned solver accepts scalar ffprime_scale and pressure_scale
    multipliers, both defaulting to unity. Check result.converged before
    using the solution or its derivatives. The implicit derivative assumes
    the same isolated magnetic axis and nonsingular linearized equilibrium.
    """
    _check_iteration(mesh, method, tolerance, max_iterations, relaxation)
    return build_solver(
        _Elements(mesh, external_flux), profiles, method, tolerance, max_iterations, relaxation
    )


def solve_equilibrium(
    mesh: CubicMesh,
    profiles: EquilibriumProfiles,
    *,
    tolerance=1.0e-10,
    max_iterations=200,
    relaxation=1.0,
    method="picard",
    backend="scipy",
    external_flux=None,
):
    """Solve Δ*ψ = FF' − R²p' by Picard or moving-axis Newton iteration.

    The profiles are renormalized using the current magnetic axis every
    iteration. The convergence test uses the nonlinear residual in the free
    rows of the weak equations, before damping or solving for a correction.
    external_flux provides (psi, dpsi/dR, dpsi/dZ) in boundary_nodes(mesh)
    order. Only the value and tangential derivatives are prescribed. The
    minimum on the cubic wall sets the last closed surface.
    """
    _check_iteration(mesh, method, tolerance, max_iterations, relaxation)
    fe = _Elements(mesh, external_flux)
    if backend == "jax":
        result = build_solver(fe, profiles, method, tolerance, max_iterations, relaxation)()
        if not bool(result.converged):
            raise RuntimeError(
                f"Grad-Shafranov failed after {int(result.iterations)} iterations, residual {float(result.relative_residual):.3e}"
            )
        psi = np.asarray(result.psi)
        axis = float(result.axis_flux)
        return Equilibrium(
            mesh,
            profiles,
            psi,
            _nodal_current(mesh, profiles, psi, axis, fe.contact),
            axis,
            int(result.iterations),
            float(result.relative_residual),
            fe.contact,
        )
    if backend != "scipy":
        raise ValueError("Expected equilibrium backend scipy or jax")
    weight = fe.area / fe.r
    stiffness = fe.stiffness(weight)
    fixed = _fixed_blocks(mesh)
    solve, free = _factor(stiffness, fixed)
    # Start with a smooth Poisson solution satisfying the same boundary data.
    # This avoids a vanishing flux span even on grids without a central node.
    rhs = -(fe.value.T @ weight)
    psi = solve(rhs) if fe.wall is None else fe.wall + solve(rhs - stiffness @ fe.wall)
    for i in range(1, max_iterations + 1):
        flux = fe.value @ psi
        axis = fe.minimum(psi, flux)
        if not (np.isfinite(axis) and axis < 0):
            raise ValueError("Expected a finite magnetic axis below the fixed boundary flux")
        current = profiles.current(fe.r, (flux - axis) / -axis, -axis, xp=np)
        load = fe.value.T @ (weight * current)
        residual = stiffness @ psi + load
        scale = np.linalg.norm(load[free])
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("The equilibrium needs a finite, nonzero current drive")
        error = np.linalg.norm(residual[free]) / scale
        if error < tolerance:
            nodal = psi[mesh.index]
            nodal[:, 0] += fe.contact
            axis += fe.contact
            return Equilibrium(
                mesh,
                profiles,
                nodal,
                _nodal_current(mesh, profiles, nodal, axis, fe.contact),
                axis,
                i,
                float(error),
                fe.contact,
            )
        correction = (
            solve(residual)
            if method == "picard"
            else _newton_correction(
                fe, profiles, psi, flux, axis, weight, stiffness, fixed, residual
            )
        )
        psi -= relaxation * correction
    raise RuntimeError(
        f"Grad-Shafranov failed after {max_iterations} iterations, residual {error:.3e}"
    )


def _nodal_current(mesh, profiles, psi, axis, boundary=0.0):
    """Evaluate FF' − R²p' and its two tangents and mixed derivative at nodes."""
    width = boundary - axis
    s = (psi[:, 0] - axis) / width
    ff, df, d2f = profiles.magnetic_drive(s, width, xp=np, curvature=True)
    rho, d, dd, ddd = profiles.density.evaluate(s, width, xp=np, third=True)
    temp, t, tt, ttt = profiles.total_temperature(s, width, xp=np, third=True)
    dp = d * temp + rho * t
    d2p = dd * temp + 2 * d * t + rho * tt
    d3p = ddd * temp + 3 * dd * t + 3 * d * tt + rho * ttt
    radius = mesh.x[..., 0]
    r = radius[:, 0]
    result = (df - r**2 * d2p)[:, None] * psi - (2 * r * dp)[:, None] * radius
    result[:, 0] = ff - r**2 * dp
    result[:, 3] += (
        (d2f - r**2 * d3p) * psi[:, 1] * psi[:, 2]
        - 2 * dp * radius[:, 1] * radius[:, 2]
        - 2 * r * d2p * (radius[:, 1] * psi[:, 2] + psi[:, 1] * radius[:, 2])
    )
    return result


@jax.jit
def _taper_field(field, edge, z, saddles, width):
    """Apply the height taper to cubic data, including both mixed cross terms."""

    def taper(value, height):
        return edge + (value - edge) * vertical_taper(height, saddles, width)

    def along_s(values, ds):
        return jax.jvp(taper, values, ds)

    values, ds, dt, dst = zip(field.T, z.T, strict=True)
    (value, s), (t, st) = jax.jvp(along_s, (values, ds), (dt, dst))
    return jnp.column_stack((value, s, t, st))


def _profile_field(equilibrium, profile, saddles=None, taper_width=0.05):
    psi = equilibrium.psi
    width = equilibrium.width
    s = (psi[:, 0] - equilibrium.axis_flux) / width
    value, slope, curvature = profile.evaluate(s, width, xp=np, curvature=True)
    result = slope[:, None] * psi
    result[:, 0] = value
    result[:, 3] += curvature * psi[:, 1] * psi[:, 2]
    if saddles is not None:
        z = equilibrium.mesh.x[..., 1]
        return np.asarray(_taper_field(result, profile.edge, z, saddles, taper_width))
    return result


def _rotation_field(equilibrium, normalized):
    """Map an input parallel speed or angular frequency onto cubic DOFs."""
    profiles = equilibrium.profiles
    rotation = _profile_field(equilibrium, profiles.rotation)
    if normalized:
        return rotation
    # Vpar = 2 pi R^2 Omega / F0. Include the mixed partial of R^2
    # and both cross terms of the product with Omega.
    r, rs, rt, rst = equilibrium.mesh.x[:, :, 0].T
    omega, os, ot, ost = rotation.T
    return (
        2
        * np.pi
        / profiles.f0
        * np.column_stack(
            (
                r * r * omega,
                r * r * os + 2 * r * rs * omega,
                r * r * ot + 2 * r * rt * omega,
                r * r * ost + 2 * r * (rs * ot + rt * os) + 2 * (rs * rt + r * rst) * omega,
            )
        )
    )


def _potential_fields(equilibrium, fe):
    """Initialize Phi/F0 and enforce the discrete cylindrical vorticity constraint."""
    profiles = equilibrium.profiles
    if profiles.f0 == 0:
        raise ValueError("A potential profile requires nonzero F0")
    u = _profile_field(equilibrium, profiles.potential) / profiles.f0
    # Solve (v, w)_R = -(grad v, grad u)_R on unconstrained rows,
    # retaining the homogeneous wall vorticity. Drop the constant gauge
    # before applying the stiffness to avoid cancellation.
    index = fe.mesh.index
    coeff = np.zeros(fe.n)
    coeff[index] = u
    coeff[np.unique(index[:, 0])] -= u[0, 0]
    weight = fe.r * fe.area
    mass = _weighted(fe.value, weight, fe.value)
    solve, _ = _factor(mass, _fixed_blocks(fe.mesh))
    w = solve(-(fe.stiffness(weight) @ coeff))
    return u, w[index]


def _magnetic_profile(equilibrium, fe):
    profile = equilibrium.profiles
    psi = equilibrium.psi[fe.mesh.vertex].reshape(-1, 16)
    shape = fe.mesh.size.reshape(-1, 16)
    flux = ((psi * shape) @ _quadrature()[1][0].T).ravel()
    norm = (flux - equilibrium.axis_flux) / equilibrium.width
    if profile.fprofile is not None:
        values = profile.fprofile.sample(norm, cubic=True, xp=np)
        return fe.project(values)[fe.mesh.index]
    grid, f, _ = _table(profile, diverted=equilibrium.mesh.regions is not None)
    fm = np.interp(norm, grid, f)
    square = profile.f0**2 + equilibrium.width * (fm**2 - profile.f0**2)
    if not np.all(square > 0):
        raise ValueError("Nonpositive equilibrium F squared")
    return fe.project(np.copysign(np.sqrt(square), profile.f0))[fe.mesh.index]


def initial_state(
    equilibrium: Equilibrium,
    *,
    model=199,
    tstep,
    n_tor=None,
    n_plane=None,
    n_period=1,
    modes=None,
    amplitudes=None,
    seeds=None,
    random_seed=None,
    normalized_velocity_profile=True,
    neutrals=False,
    impurities=False,
):
    """Project a fixed-boundary equilibrium and seed each real Fourier slot.

    amplitudes supplies one value per nonconstant cosine or sine slot. A
    scalar populates all slots. The default perturbations reproduce the
    deterministic w (199, 303 and 401) and A3 (710) seeds in initial_conditions.f90.
    Alternatively pass seeds mapping field names to slot amplitudes. Omitted
    fields are unperturbed except for u solved from w in Model 199. An
    integer random_seed rotates each Fourier pair by an independent uniform
    angle, preserving the relative phase between fields in each mode.
    """
    n_tor, n_plane, n_period, modes = resolve_spectrum(n_tor, n_plane, n_period, modes)
    if model not in SUPPORTED_MODELS or not np.isfinite(tstep) or tstep <= 0:
        raise ValueError(
            "Expected Model 199, 303, 401, 600, 710 or 750 and a finite positive timestep"
        )
    electron = equilibrium.profiles.electron_temperature
    two_temp = (electron is not None) if model in (600, 750) else None
    layout = FieldLayout.for_model(
        model, two_temperature=two_temp, neutrals=neutrals, impurities=impurities
    )
    if layout.two_temperature != (electron is not None):
        raise ValueError("Field layout and separate ion and electron temperature profiles disagree")
    fields = layout.fields
    if seeds is None:
        if amplitudes is None:
            amplitudes = 1.0e-10 if layout.model == 199 else 1.0e-12
        seeds = {"A3" if layout.full_mhd else "w": amplitudes}
    elif amplitudes is not None:
        raise ValueError("Choose either amplitudes or field-specific seeds")
    if random_seed is not None:
        _count(random_seed, "random_seed", 0)
        rng = np.random.default_rng(random_seed)
        phase = rng.uniform(0.0, 2 * np.pi, n_tor // 2)
    slots = {}
    for name, spectrum in seeds.items():
        if name not in fields:
            raise ValueError(f"Unknown Model {layout.model} seed field {name}")
        a = np.broadcast_to(np.asarray(spectrum, dtype=float), (n_tor - 1,))
        if not np.isfinite(a).all():
            raise ValueError("Expected finite perturbation amplitudes")
        if random_seed is not None:
            pair = (a[::2] + 1j * a[1::2]) * np.exp(1j * phase)
            a = np.stack((pair.real, pair.imag), axis=-1).ravel()
        slots[name] = a
    mesh = equilibrium.mesh
    fe = _Elements(mesh)
    saddles = None
    if equilibrium.taper_private:
        _, saddles = fe.diverted_locations(equilibrium.psi)
    values = np.zeros((len(mesh.x), n_tor, 4, layout.n_fields))
    values[:, 0, :, 0] = equilibrium.psi
    if electron is not None:
        values[:, 0, :, layout.te] = _profile_field(equilibrium, electron, saddles)
    if layout.vpar is not None and equilibrium.profiles.rotation is not None:
        values[:, 0, :, layout.vpar] = _rotation_field(equilibrium, normalized_velocity_profile)
    values[:, 0, :, layout.rho] = _profile_field(
        equilibrium, equilibrium.profiles.density, saddles, taper_width=0.1
    )
    values[:, 0, :, layout.ti] = _profile_field(
        equilibrium, equilibrium.profiles.temperature, saddles
    )
    if equilibrium.profiles.neutral_density is not None:
        if layout.rhon is None:
            raise ValueError("A neutral density profile requires a fluid neutral field")
        values[:, 0, :, layout.rhon] = _profile_field(
            equilibrium, equilibrium.profiles.neutral_density
        )
    width = equilibrium.width
    s = (equilibrium.psi[:, 0] - equilibrium.axis_flux) / width
    seed = equilibrium.psi * ((1 - 2 * s) / width)[:, None]
    seed[:, 0] = s * (1 - s)
    if mesh.regions is not None:
        # Private flux can have the same ψ as a closed surface. Taper
        # the seed and its first derivatives to zero at the separatrix.
        seed = equilibrium.psi * (((1 - s) * (1 - 3 * s)) / width)[:, None]
        seed[:, 0] = s * (1 - s) ** 2
        seed[mesh.vertex[mesh.regions != CellRegion.CORE]] = 0.0
    for name, amplitude in slots.items():
        values[:, 1:, :, fields.index(name)] = seed[:, None] * amplitude[None, :, None]
    if not layout.full_mhd:
        values[:, 0, :, 2] = equilibrium.current
        if equilibrium.profiles.potential is not None:
            values[:, 0, :, 1], values[:, 0, :, 3] = _potential_fields(equilibrium, fe)
        fprof = None
        if layout.model == 199 and "u" not in slots and np.any(slots.get("w", 0.0)):
            # JOREK solves the scalar Poisson problem ∇²u = w with the
            # cylindrical volume factor R. All slots share the seed shape.
            weight = fe.r * fe.area
            solve, _ = _factor(fe.stiffness(weight), _fixed_blocks(mesh))
            global_seed = np.zeros(fe.n)
            global_seed[mesh.index] = seed
            u = solve(-(fe.value.T @ (weight * (fe.value @ global_seed))))
            values[:, 1:, :, 1] = u[mesh.index][:, None, :] * slots["w"][None, :, None]
    else:
        if equilibrium.profiles.potential is not None:
            raise ValueError("Phi profiles require a reduced model with a stream function")
        if equilibrium.taper_private and equilibrium.profiles.fprofile is None:
            raise ValueError(
                "Full-MHD startup with a tapered diverted equilibrium requires an explicit "
                "fprofile or solve_diverted_equilibrium(..., taper_private=False)"
            )
        fprof = _magnetic_profile(equilibrium, fe)
    return Restart(
        values=values,
        deltas=np.zeros_like(values),
        x=mesh.x,
        size=mesh.size,
        vertex=mesh.vertex,
        index=mesh.index,
        boundary=mesh.boundary,
        regions=mesh.regions,
        boundary_regions=mesh.boundary_regions,
        n_tor=n_tor,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
        t_now=0.0,
        tstep=tstep,
        index_now=0,
        model=layout.model,
        neutrals=layout.neutrals,
        impurities=layout.impurities,
        fprof_eq=fprof,
    )


def _boundary_table(nml, path, eqdsk):
    """Read the fixed contour and its scalar gauge or varying wall flux."""
    count = _integer(nml.pop("n_boundary", 0), "n_boundary")
    filename = nml.pop("r_z_psi_bnd_file", "none")
    if not isinstance(filename, str):
        raise TypeError("Expected a filename for R_Z_psi_bnd_file")
    external = filename.strip().lower() != "none"
    names = ("r_boundary", "z_boundary", "psi_boundary")
    inline = any(key in nml for key in names)
    if not external and not count and not inline:
        return None, 0.0
    if eqdsk is not None or nml.get("xpoint") or nml.get("n_r") or nml.get("n_z"):
        raise ValueError("A tabulated fixed boundary requires a polar grid without EQDSK or xpoint")
    if external:
        if inline:
            raise ValueError("Supply one boundary table, inline or in R_Z_psi_bnd_file")
        with (Path(path).parent / filename.strip()).open() as f:
            rows = (
                line.partition("!")[0].lower().replace("d", "e").replace(",", " ") for line in f
            )
            data = np.loadtxt(rows, ndmin=2)
    else:
        try:
            data = np.column_stack([nml.pop(key) for key in names])
        except KeyError as exc:
            raise ValueError(f"Missing {exc.args[0]} in fixed boundary") from exc
    if (
        data.shape != (count or len(data), 3)
        or len(data) < 4
        or data.dtype.kind not in "fiu"
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected n_boundary rows of finite R, Z and psi values")
    psi_mean = float(np.mean(data[:, 2]))
    if not np.allclose(data[:, 2], psi_mean, rtol=1e-12, atol=1e-12):
        return data[:, :2], data[:, 2]
    return data[:, :2], psi_mean


def _initial_mesh(nml, fix_axis, contour=None):
    def number(name, default=None):
        if default is None and name not in nml:
            raise ValueError(f"Initial grid requires {name}")
        return _real(nml.pop(name, default), name)

    def spacing(axis, bg, default):
        return GridSpacing(
            _array(nml, "xr_" + axis, (999.0, 999.0)),
            _array(nml, "sig_" + axis, (999.0, 999.0)),
            number("bgf_" + bg, default),
        )

    nr = _integer(nml.pop("n_r", 0), "n_r")
    nz = _integer(nml.pop("n_z", 0), "n_z")
    radial = _integer(nml.pop("n_radial", 0), "n_radial")
    if contour is not None:
        return polar_mesh(
            radial,
            _integer(nml.pop("n_pol", 0), "n_pol"),
            number("r_geo"),
            number("z_geo", 0.0),
            number("amin") if "amin" in nml else None,
            ellip=number("ellip", 1.0),
            tria_u=number("tria_u", 0.0),
            tria_l=number("tria_l", 0.0),
            quad_u=number("quad_u", 0.0),
            quad_l=number("quad_l", 0.0),
            contour=contour,
            fix_axis_nodes=fix_axis,
            radial_spacing=spacing("r", "rpolar", 0.6),
            poloidal_spacing=spacing("tht", "tht", 0.6),
        )
    if (nr or nz) and not radial:
        r = spacing("r", "r", 0.7)
        z = spacing("z", "z", 0.7)
        accumulate = min(*r.centers, *z.centers) < 1.1
        if fix_axis:
            raise ValueError("Expected a rectangular wall without fixed axis nodes")
        return rectangular_mesh(
            nr,
            nz,
            number("r_begin"),
            number("r_end"),
            number("z_begin"),
            number("z_end"),
            radial_spacing=r if accumulate else None,
            vertical_spacing=z if accumulate else None,
        )
    shaping = {
        "ellip": number("ellip", 1.0),
        "tria_u": number("tria_u", 0.0),
        "tria_l": number("tria_l", 0.0),
        "quad_u": number("quad_u", 0.0),
        "quad_l": number("quad_l", 0.0),
        "radial_spacing": spacing("r", "rpolar", 0.6),
        "poloidal_spacing": spacing("tht", "tht", 0.6),
    }
    if nr or nz:
        r0, r1 = number("r_begin"), number("r_end")
        z0, z1 = number("z_begin"), number("z_end")
        for name, mid in (("r_geo", (r0 + r1) / 2), ("z_geo", (z0 + z1) / 2)):
            if abs(number(name, mid) - mid) > 1.0e-10:
                raise ValueError(f"Expected {name} at the center of the rectangular core")
        if fix_axis:
            raise ValueError("The square-polar core has no collapsed axis nodes")
        # n_pol follows from the core perimeter in this generator.
        nml.pop("n_pol", None)
        return square_polar_mesh(nr, nz, radial, r0, r1, z0, z1, number("amin"), **shaping)
    return polar_mesh(
        radial,
        _integer(nml.pop("n_pol", 0), "n_pol"),
        number("r_geo"),
        number("z_geo", 0.0),
        number("amin"),
        fix_axis_nodes=fix_axis,
        **shaping,
    )


def initialize_from_namelist(
    path,
    model=199,
    *,
    n_tor=None,
    n_plane=None,
    n_period=None,
    modes=None,
    amplitudes=None,
    seeds=None,
    random_seed=None,
    equilibrium_backend="scipy",
    eqdsk=None,
    eqdsk_edge=0.98,
    ion_fraction=None,
    two_temperature=None,
    neutrals=None,
    impurities=None,
):
    """Build a fresh state and its run configuration without an input restart.

    The Fourier layout is compile-time data in JOREK. Supply it explicitly
    here or in the namelist. The default is three slots and four planes.
    """
    nml = _group(path)

    n_tor, n_plane, n_period, modes = _spectrum(
        nml, n_tor=n_tor, n_plane=n_plane, n_period=n_period, modes=modes, startup=True
    )
    if eqdsk is not None and not isinstance(eqdsk, GEQDSK):
        eqdsk = read_eqdsk(eqdsk)
    config = load_namelist(
        path,
        model,
        n_tor=n_tor,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
        two_temperature=two_temperature,
        neutrals=neutrals,
        impurities=impurities,
        eqdsk=eqdsk,
        eqdsk_edge=eqdsk_edge,
        ion_fraction=ion_fraction,
    )
    if config.restart:
        raise ValueError("restart=.true. requires a restart file")
    # Grid-only JOREK inputs use nstep=0. Preserve their suggested restart
    # timestep without manufacturing an evolution block.
    initial_dt = config.blocks[0].dt if config.blocks else _real(nml.get("tstep", 1.0), "tstep")
    n_flux = _integer(nml.pop("n_flux", 0), "n_flux")
    if _logical(nml, "rz_grid_inside_wall"):
        raise ValueError("Unsupported grid option rz_grid_inside_wall")
    contour, wall_flux = _boundary_table(nml, path, eqdsk)
    vacuum = _real(nml.pop("rect_grid_vac_psi", 0.0), "rect_grid_vac_psi")
    if vacuum and (
        contour is not None
        or eqdsk is not None
        or nml.get("xpoint")
        or nml.get("n_radial")
        or not (nml.get("n_r") and nml.get("n_z"))
    ):
        raise ValueError("rect_grid_vac_psi requires a rectangular grid")
    if n_flux > 1 and (vacuum or np.ndim(wall_flux)):
        raise ValueError("Flux-aligned remeshing requires a constant psi_boundary")
    physics = config.physics
    profiles = physics.profile if model in (710, 750) else physics.equilibrium
    tolerance = _real(nml.pop("equil_accuracy", 1.0e-10), "equil_accuracy")
    relaxation = 1.0 - _real(nml.pop("amix", 0.0), "amix")
    # Prescribed F gives a source inversely proportional to the
    # current flux width. Undamped Picard can cycle between two widths.
    direct = profiles.fprofile is not None
    method = (
        "newton" if _logical(nml, "newton_gs_fixbnd", eqdsk is not None or direct) else "picard"
    )

    def equilibrium(grid, external_flux=None):
        return solve_equilibrium(
            grid,
            profiles,
            tolerance=tolerance,
            relaxation=relaxation,
            method=method,
            backend=equilibrium_backend,
            external_flux=external_flux,
        )

    def pair(name):
        return tuple(
            _real(nml.pop(name + str(i), default), name + str(i))
            for i, default in enumerate((9999.0, 99999.0), 1)
        )

    if _logical(nml, "xpoint"):
        from .diverted import diverted_equilibrium

        for key in ("wall_file", "n_wall_blocks", "n_limiter"):
            nml.pop(key, None)
        wall = _logical(nml, "grid_to_wall")
        n_wall = _integer(nml.pop("n_wall", int(wall)), "n_wall")
        if wall and not n_wall:
            raise ValueError("grid_to_wall requires positive n_wall")
        eq = diverted_equilibrium(
            n_flux,
            _integer(nml.pop("n_tht", 0), "n_tht"),
            _integer(nml.pop("n_open", 0), "n_open"),
            _integer(nml.pop("n_private", 0), "n_private"),
            _integer(nml.pop("n_leg", 0), "n_leg"),
            xcase=_integer(nml.pop("xcase", 1), "xcase"),
            r_geo=config.r_geo,
            z_geo=_real(nml.pop("z_geo", 0.0), "z_geo"),
            amin=_real(nml.pop("amin", 1.0), "amin"),
            ellip=_real(nml.pop("ellip", 1.5), "ellip"),
            flux_width=_real(nml.pop("flux_width", 0.1), "flux_width"),
            dpsi_open=_real(nml.pop("dpsi_open", 0.04), "dpsi_open"),
            dpsi_private=_real(nml.pop("dpsi_private", 0.04), "dpsi_private"),
            leg_length=_real(nml.pop("leg_length", 0.25), "leg_length"),
            n_wall=n_wall,
            wall_width=_real(nml.pop("wall_width", 0.04), "wall_width"),
            fix_axis_nodes=physics.fix_axis_nodes,
            profiles=profiles,
        )
    elif eqdsk is not None:
        # The grid follows the supplied dimensional flux contours. Re-solve
        # the weak Grad-Shafranov equations to balance the imported profiles.
        mesh = eqdsk.aligned_mesh(
            n_flux,
            _integer(nml.pop("n_tht", 0), "n_tht"),
            edge=eqdsk_edge,
            spacing=GridSpacing(pair("xr"), pair("sig")),
            fix_axis_nodes=physics.fix_axis_nodes,
        )
        eq = equilibrium(mesh)
    else:
        center = (config.r_geo, _real(nml.get("z_geo", 0.0), "z_geo"))
        mesh = _initial_mesh(nml, physics.fix_axis_nodes, contour)
        external = None
        if np.ndim(wall_flux):
            external = polar_flux_table(mesh, contour, wall_flux, center)
            wall_flux = 0.0
        elif vacuum:
            r = mesh.x[boundary_nodes(mesh), 0, 0]
            external = np.column_stack((vacuum * r**2, 2 * vacuum * r, np.zeros_like(r)))
        eq = equilibrium(mesh, external)
        if n_flux > 1:
            mesh = flux_aligned_mesh(
                eq,
                n_flux,
                _integer(nml.pop("n_tht", 0), "n_tht"),
                spacing=GridSpacing(pair("xr"), pair("sig")),
                fix_axis_nodes=physics.fix_axis_nodes,
            )
            eq = equilibrium(mesh)
    state = initial_state(
        eq,
        model=model,
        n_tor=n_tor,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
        tstep=initial_dt,
        amplitudes=amplitudes,
        seeds=seeds,
        random_seed=random_seed,
        neutrals=physics.layout.neutrals,
        impurities=physics.layout.impurities,
        normalized_velocity_profile=(
            physics.parallel.normalized_velocity_profile if model in (303, 401, 600) else True
        ),
    )
    if wall_flux:
        # All equilibrium and profile operations above use the zero-wall
        # gauge. Only the value DOF of the mean potential shifts.
        state.values[:, 0, 0, 0] += wall_flux
    unused = tuple(k for k in config.ignored_keys if k in nml)
    return state, replace(config, ignored_keys=unused)


def _physical_derivatives(data):
    """Physical gradient and Hessian of psi, including the curved metric."""
    _, ds, dt, st, ss, tt = data
    inverse = np.linalg.inv(np.stack((ds[:, :2], dt[:, :2]), axis=1))
    gradient = np.einsum("nij,nj->ni", inverse, np.stack((ds[:, 2], dt[:, 2]), axis=1))
    terms = np.stack((ss, st, st, tt), axis=1)
    adjusted = terms[:, :, 2] - np.einsum("nki,ni->nk", terms[:, :, :2], gradient)
    hessian = inverse @ adjusted.reshape(-1, 2, 2) @ inverse.swapaxes(1, 2)
    return gradient, hessian


_FLUX_SPACING = GridSpacing((9999.0, 99999.0), (9999.0, 99999.0))


def flux_aligned_mesh(
    equilibrium: Equilibrium, n_flux, n_tht, *, spacing=_FLUX_SPACING, fix_axis_nodes=False
):
    """Build a grid of nested, star-shaped surfaces at fixed geometric angles.

    Use sqrt(normalized flux) for the radial coordinate. Tangents and mixed
    derivatives follow by implicit differentiation on the *old* geometry.
    The caller can then solve for force balance again on the new mesh.
    """

    _count(n_flux, "n_flux", 3)
    _count(n_tht, "n_tht", 4)
    mesh = equilibrium.mesh
    if mesh.regions is not None:
        raise ValueError("Refine the diverted patches through diverted_equilibrium")
    width = equilibrium.width
    fe = _Elements(mesh)
    psi = np.empty(fe.n)
    psi[mesh.index] = equilibrium.psi
    element, uv = fe.minimum(psi, fe.value @ psi, location=True)
    fields = np.concatenate((mesh.x, equilibrium.psi[..., None]), axis=2)
    coeff = (fields[mesh.vertex] * mesh.size[..., None]).reshape(-1, 16, 3)
    axis = _basis(*uv) @ coeff[element]
    center = axis[0, :2]
    # Use the Hessian at the axis for the limiting radial derivative.
    # A collapsed central edge can have singular (s,t) coordinates there.
    if abs(np.linalg.det(axis[1:3, :2])) < 1.0e-15:
        probe = np.clip(uv, 1e-4, 1 - 1e-4)
        axis = _basis(*probe) @ coeff[element]
    _, h_axis = _physical_derivatives(axis[:, None])
    tree = _surface_tree(coeff, center, equilibrium.axis_flux, width)

    def evaluate(u, fraction):
        data, _, _ = _intersections(coeff, tree, center, u, fraction, width)
        return data[0, :, :2], *_physical_derivatives(data)

    return _aligned_mesh(n_flux, n_tht, center, width, h_axis[0], evaluate, spacing, fix_axis_nodes)
