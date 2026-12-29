"""Small-mesh host solver for closed-surface stellarator Models 180 and 183."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..core.fourier import physical_modes
from ..core.geometry3d import ToroidalQuadrature
from ..io.gvec import GvecEquilibrium
from ..models.model183 import StellaratorPhysics, point_systems

_IDEAL = StellaratorPhysics()


@dataclass(frozen=True)
class StellaratorState:
    """Packed [global degree * harmonic, variable] state and accepted history."""

    values: np.ndarray
    deltas: np.ndarray
    previous_dt: float = 0.0
    time: float = 0.0


def _solve(matrix, rhs):
    x = spsolve(matrix.tocsc(), rhs)
    # Check against the assembled equations before accepting a step.
    scale = np.linalg.norm(rhs, np.inf) + np.linalg.norm(abs(matrix) @ abs(x), np.inf)
    if not np.isfinite(x).all() or np.linalg.norm(matrix @ x - rhs, np.inf) > 1e-10 * scale:
        raise ArithmeticError("Singular or inaccurate stellarator solve")
    return x


def _vacuum(grid, gvec, f0, active, jorek_compatibility):
    if gvec.vacuum is not None:
        if f0 is not None:
            raise ValueError("Supply either B_vac or F0")
        b, db = grid.coordinates(gvec.vacuum)
        return b, 2 * np.einsum("qi,qij->qj", b, db)
    if f0 is None or not np.isfinite(f0) or f0 == 0:
        raise ValueError("GVEC file without B_vac requires nonzero F0 (VMEC rbtor)")
    # Harmonic Neumann problem for a vacuum field tangent to the last
    # closed surface. The inhomogeneous boundary load is integrated by
    # parts using div(grad(phi)) = 0. Pin one mean value to fix the gauge.
    mesh = gvec.mesh
    if len(grid.phi) < 2 * (mesh.spectrum.n_tor - 1) * mesh.nfp // grid.spectrum.n_period:
        raise ValueError("Too few planes for the Model 180 vacuum solve")
    op = grid.trial(mesh.spectrum, coordinates=True, laplacian=False)
    indices = np.repeat(active, mesh.spectrum.n_tor)
    indices[0] = False
    grad = [d[:, indices] for d in op[1:4]]
    stiff = sum(g.T @ g.multiply(grid.weight[:, None]) for g in grad)
    if jorek_compatibility:
        # boundary_matrix_open_chi_correction integrates the surface term
        # directly. With finite quadrature the two forms differ slightly.
        load = f0 * grid.wall_load()[indices]
    else:
        load = grad[2].T @ (grid.weight * f0 / grid.r)
    coeff = np.zeros(len(indices))
    coeff[indices] = _solve(stiff, load)
    nodal = coeff.reshape(-1, mesh.spectrum.n_tor)[mesh.mean.index].transpose(0, 2, 1)
    return grid.potential(nodal[..., None], f0)


def _active(mesh, nt, jorek_compatibility):
    """JOREK retains angular offsets on the collapsed edge with fix_axis_nodes off."""
    mean = mesh.mean
    active = np.ones(int(mean.index.max()) + 1, dtype=bool)
    if not jorek_compatibility:
        active[mean.index[:nt, 2]] = False
    if not np.any(mean.size[mean.vertex < nt, 3]):
        if jorek_compatibility:
            raise ValueError("JOREK compatibility requires fix_axis_nodes=False")
        active[mean.index[:nt, 3]] = False
    return active


class Stellarator:
    """Fixed-wall, coupled Fourier finite elements with sparse direct host solves."""

    def __init__(
        self,
        gvec: GvecEquilibrium,
        *,
        f0=None,
        spectrum=None,
        n_plane=None,
        with_vpar=True,
        density=1.0,
        subtract_equilibrium=False,
        jorek_compatibility=False,
    ):
        if spectrum is None:
            spectrum = gvec.mesh.spectrum
        modes = physical_modes(spectrum.n_tor, spectrum.n_period, spectrum.modes)
        if n_plane is None:
            highest = max(modes[-1], gvec.mesh.nfp * (gvec.mesh.spectrum.n_tor // 2))
            n_plane = max(1, 4 * (highest // spectrum.n_period) + 1)
        if not np.isfinite(density) or density <= 0:
            raise ValueError("Expected positive normalized density")
        self.grid = grid = ToroidalQuadrature(gvec.mesh, spectrum, n_plane)
        nt = gvec.n_theta
        active = _active(gvec.mesh, nt, jorek_compatibility)
        self.vacuum, self.grad_b2 = _vacuum(grid, gvec, f0, active, jorek_compatibility)
        b2 = np.sum(self.vacuum**2, axis=1)
        if not np.all(b2 > 0) or not np.isfinite(self.grad_b2).all():
            raise ValueError("Invalid or vanishing vacuum field")
        mean = gvec.mesh.mean
        self.n_var = 7 if with_vpar else 6
        # Model 183 boundary type 2 fixes the value and poloidal tangent.
        active[mean.index[-nt:, ::2]] = False
        self.free = np.repeat(active, spectrum.n_tor)
        self.shape = (len(self.free), self.n_var)
        values = np.zeros(self.shape)
        values[mean.index[:, 0] * spectrum.n_tor, 4] = density
        values[mean.index * spectrum.n_tor, 5] = 4.0e-7 * np.pi * gvec.pressure / density
        values[0, 5] = 4.0e-7 * np.pi * gvec.pressure[:nt, 0].mean() / density
        values[mean.index[:nt, 2] * spectrum.n_tor, 5] = 0
        # Model 180. Integrate curl(B_gvec) against grad(chi) by parts.
        # The current sign in JOREK is zj = -grad(chi).curl(B) / Bv².
        total, _ = grid.coordinates(gvec.magnetic)
        h, *grad = [a[:, self.free] for a in grid.operators[:4]]
        weight = grid.weight[:, None]
        cross = np.cross(self.vacuum, total)
        load = -sum(d.T @ (grid.weight * c) for d, c in zip(grad, cross.T, strict=True))
        mass = h.T @ h.multiply(weight * b2[:, None])
        along = sum(d.multiply(b[:, None]) for d, b in zip(grad, self.vacuum.T, strict=True))
        stiffness = sum(
            d.T @ d.multiply(weight * b2[:, None]) for d in grad
        ) - along.T @ along.multiply(weight)
        values[self.free, 2] = _solve(mass, load)
        values[self.free, 0] = _solve(stiffness, -load)
        self.initial = StellaratorState(values, np.zeros_like(values))
        self._check(values)
        self.equilibrium = (
            self.sample(values[:, 4:6]) if subtract_equilibrium else np.zeros((len(grid.r), 5, 2))
        )

    def sample(self, values):
        """Value, three gradient components and Laplacian at quadrature points."""
        return np.stack([a @ values for a in self.grid.operators], axis=1)

    def nodal(self, values):
        """Return the JOREX [node, harmonic, degree, variable] layout."""
        return values.reshape(-1, self.grid.spectrum.n_tor, self.n_var)[
            self.grid.mesh.mean.index
        ].transpose(0, 2, 1, 3)

    def fields(self, state):
        """Return B and velocity in (R, Z, phi) at the quadrature points."""
        q = self.sample(state.values)
        magnetic = self.vacuum + np.cross(q[:, 1:4, 0], self.vacuum)
        velocity = np.cross(q[:, 1:4, 1], self.vacuum) / np.sum(self.vacuum**2, axis=1)[:, None]
        if self.n_var == 7:
            velocity += q[:, 0, 6, None] * magnetic
        return magnetic, velocity

    def _check(self, values):
        if values.shape != self.shape or not np.isfinite(values).all():
            raise ValueError("Invalid stellarator state")
        if np.any(self.grid.operators[0] @ values[:, 4:6] <= 0):
            raise ValueError("Nonpositive stellarator density or temperature at quadrature")

    def system(self, state, dt, physics=_IDEAL, *, theta=1.0, gear=False):
        """Assemble the coupled linearized system restricted to free increments."""
        if not np.isfinite(dt) or dt <= 0 or not 0 < theta <= 1:
            raise ValueError("Require dt > 0 and 0 < theta <= 1")
        if gear and theta != 1.0:
            raise ValueError("Gear time integration requires theta == 1")
        if not np.isfinite(physics).all() or min(physics) < 0 or physics.gamma <= 1:
            raise ValueError("Invalid transport coefficients or adiabatic index")
        if physics.eta == 0 and physics.eta_ohmic != 0:
            raise ValueError("Ohmic heating requires resistivity")
        self._check(state.values)
        if (
            not np.isfinite(state.time)
            or not np.isfinite(state.previous_dt)
            or state.previous_dt < 0
            or state.deltas.shape != self.shape
            or not np.isfinite(state.deltas).all()
        ):
            raise ValueError("Invalid stellarator history")
        zeta = dt / (dt + state.previous_dt) if gear and state.previous_dt else 0.0
        q = self.sample(state.values)
        history = self.sample(state.deltas) * (dt / state.previous_dt) if zeta else np.zeros_like(q)
        n = self.n_var
        operators = [d[:, self.free] for d in self.grid.operators]
        matrix = sparse.csr_matrix((self.free.sum() * n,) * 2)
        rhs = np.zeros(matrix.shape[0])
        # Assemble in bounded batches. JAX differentiates the local weak
        # form only. Global connectivity and the sparse solve stay on host.
        for start in range(0, len(q), 256):
            sl = slice(start, start + 256)
            m = len(q[sl])
            a, b = point_systems(
                q[sl],
                history[sl],
                self.vacuum[sl],
                self.grad_b2[sl],
                self.equilibrium[sl],
                physics,
                dt,
                theta,
                zeta,
            )
            weight = self.grid.weight[sl, None, None]
            blocks = np.asarray(a).reshape(m, 5 * n, 5 * n) * weight
            local = sparse.bsr_matrix(
                (blocks, np.arange(m), np.arange(m + 1)), shape=(m * 5 * n,) * 2
            ).tocsr()
            local.eliminate_zeros()
            perm = np.arange(5 * m).reshape(5, m).T.ravel()
            h = sparse.vstack([d[sl] for d in operators], format="csr")[perm]
            trial = sparse.kron(h, sparse.eye(n), format="csr")
            matrix += trial.T @ (local @ trial)
            rhs += trial.T @ (weight * np.asarray(b)).ravel()
        return matrix, rhs

    def step(self, state, dt, physics=_IDEAL, *, theta=1.0, gear=False):
        """One JOREK linearized theta step, optionally with variable-step Gear history."""
        matrix, rhs = self.system(state, dt, physics, theta=theta, gear=gear)
        deltas = np.zeros_like(state.values)
        deltas[self.free] = _solve(matrix, rhs).reshape(-1, self.n_var)
        values = state.values + deltas
        self._check(values)
        return StellaratorState(values, deltas, dt, state.time + dt)
