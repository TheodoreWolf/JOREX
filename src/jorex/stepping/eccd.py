"""Coupled cubic finite-element equations for the Model 305 and 306 ECCD currents."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import splu

from ..core.elements import gauss4
from ..core.ordered_inputs import _plane_basis, _quadrature
from ..physics.actuators import ParallelCurrent
from ..solvers.assembly import _layout
from ..solvers.linear import LinearSolveError
from .timestep import advance


@dataclass(frozen=True)
class CurrentState:
    """One or two fields and their Gear increments, (branch, node, harmonic, degree)."""

    values: np.ndarray
    deltas: np.ndarray


def _local(h, xy, psi, current, delta, plane, weights, drive, amplitude, dt, prev, physics):
    """Assemble current rows, including the full normalized B variation in the psi column."""
    hz, hp = plane
    (r, z), (rs, zs), (rt, zt) = ((b @ xy).T for b in h)
    jac = rs * zt - rt * zs
    if np.any(jac <= 0) or np.any(r <= 0):
        raise ValueError("Expected positive R and Jacobian in ECCD assembly")

    def tensor(b, tor=hz):
        return np.einsum("qi,mp->qpim", b, tor).reshape(len(r) * hz.shape[1], -1)

    v = tensor(h[0])
    dr = tensor((zt[:, None] * h[1] - zs[:, None] * h[2]) / jac[:, None])
    dz = tensor((rs[:, None] * h[2] - rt[:, None] * h[1]) / jac[:, None])
    dp = tensor(h[0], hp)
    test = (v * np.repeat(r * jac * weights, hz.shape[1])[:, None]).T
    f0 = physics.f0
    pr, pz = dr @ psi, dz @ psi
    norm = np.sqrt(f0**2 + pr**2 + pz**2)
    # JJ_par * B.grad / |B| in Model 305, with the toroidal derivative in radians.
    speed = drive.parallel_velocity
    along = (
        pz[:, None] * dr - pr[:, None] * dz + np.repeat(f0 / r, hz.shape[1])[:, None] * dp
    ) / norm[:, None]
    source = amplitude * np.exp(
        -0.5 * ((np.hypot(r - drive.r_geo, z) - drive.radius) / drive.width) ** 2
    )
    source = np.repeat(source, hz.shape[1])
    theta_dt = physics.theta * dt
    zeta = physics.zeta * 2 * dt / (dt + prev)
    for i, nu in enumerate(drive.decay):
        sign = -1 if len(drive.decay) == 2 and i == 0 else 1
        j = current[i]
        transport = speed * along - nu * v
        rhs = test @ (dt * (sign * source + transport @ j) + zeta * dt / prev * (v @ delta[i]))
        left = test @ ((1 + zeta) * v - theta_dt * transport)
        # Move the flux increment column to the right. The second term
        # differentiates 1/|B| and is needed even for axisymmetric fields.
        variation = ((dr @ j)[:, None] * dz - (dz @ j)[:, None] * dr) / norm[:, None]
        variation -= ((along @ j) / norm**2)[:, None] * (pr[:, None] * dr + pz[:, None] * dz)
        yield left, theta_dt * speed * (test @ variation), rhs


class CurrentSystem:
    """Factor the current blocks once per fluid timestep on the accepted mesh."""

    def __init__(self, state, physics, drive, amplitude, dt, prev):
        if state.refinement is not None and state.refinement.hanging:
            raise ValueError("Parallel ECCD requires a mesh without hanging nodes")
        if not np.isfinite(physics.f0) or not physics.f0:
            raise ValueError("Parallel ECCD requires nonzero finite F0")
        n = state.n_tor
        count = len(drive.decay)
        shape = (count, *state.values.shape[:-1])
        memory = drive.fields
        if memory is None:
            memory = CurrentState(np.zeros(shape), np.zeros(shape))
        if not isinstance(memory, CurrentState):
            raise TypeError("Expected CurrentState")
        for field in (memory.values, memory.deltas):
            if field.shape != shape or field.dtype != np.float64 or not np.isfinite(field).all():
                raise ValueError(f"Expected finite float64 ECCD fields with shape {shape}")
        self.values = memory.values
        self.index = state.index
        layout = _layout(state, False, physics.fix_axis_nodes)
        size = len(layout.indptr) - 1
        plane = _plane_basis(n, state.n_plane, state.n_period, state.modes)
        basis = _quadrature()[1][:3]
        weights = np.asarray(gauss4()[1])
        weights = np.outer(weights, weights).ravel()
        blocks = np.zeros((count, 2, len(layout.cols), n, n))
        loads = np.zeros((count, size, n))
        for e, nodes in enumerate(state.vertex):
            h = basis * state.size[e].reshape(16)
            xy = state.x[nodes].reshape(16, 2)
            psi = state.values[nodes, :, :, 0].transpose(0, 2, 1).reshape(-1)

            def local(a, nodes=nodes):
                return a[:, nodes].transpose(0, 1, 3, 2).reshape(count, -1)

            terms = _local(
                h,
                xy,
                psi,
                local(memory.values),
                local(memory.deltas),
                plane,
                weights,
                drive,
                amplitude,
                dt,
                prev,
                physics,
            )
            for i, (left, coupling, rhs) in enumerate(terms):
                for k, mat in enumerate((left, coupling)):
                    np.add.at(
                        blocks[i, k], layout.slots[e], mat.reshape(16, n, 16, n).swapaxes(1, 2)
                    )
                np.add.at(loads[i], layout.ids[e], rhs.reshape(16, n))

        self.systems = []
        for i in range(count):
            left, coupling = (
                bsr_matrix((a, layout.cols, layout.indptr), shape=(size * n, size * n)).tocsc()
                for a in blocks[i]
            )
            # Neither Model 305 nor 306 imposes a wall penalty on jEC.
            # Collapsed polar derivatives can have identically zero basis.
            left.eliminate_zeros()
            coupling.eliminate_zeros()
            empty = left.getnnz(axis=1) == 0
            if empty.any():
                left.setdiag(np.where(empty, 1.0, left.diagonal()))
            try:
                factor = splu(left)
            except RuntimeError as exc:
                raise LinearSolveError("Could not factor the ECCD current block") from exc
            self.systems.append((factor.solve, coupling, loads[i].ravel()))
        self.mapping = np.unique(state.index, return_index=True)[1]

    def increment(self, flux):
        """Solve the current rows for a given plasma flux increment."""
        n = flux.shape[1]
        packed = flux.transpose(0, 2, 1).reshape(-1, n)[self.mapping].ravel()
        result = []
        for solve, coupling, rhs in self.systems:
            change = solve(rhs + coupling @ packed)
            if not np.isfinite(change).all():
                raise LinearSolveError("Nonfinite ECCD increment")
            result.append(change.reshape(-1, n)[self.index].transpose(0, 2, 1))
        return np.stack(result)


def coupled_step(state, updated, sources, systems, physics, dt, options):
    """Block Gauss-Seidel on the JOREK linearization, always from the same old state."""
    if options.get("newton") is not None:
        raise ValueError("Parallel ECCD implements the JOREK linearization only")
    current = sum(op.values.sum(axis=0) for op in systems.values())
    changes = {i: op.increment(np.zeros_like(current)) for i, op in systems.items()}
    for _ in range(12):
        total = sum(change.sum(axis=0) for change in changes.values())
        loads = sources._replace(parallel=ParallelCurrent(current, total))
        plasma, solve = advance(
            state, physics=replace(physics, actuation=loads), tstep=dt, **options
        )
        corrected = {i: op.increment(plasma.deltas[..., 0]) for i, op in systems.items()}
        if all(
            np.linalg.norm(corrected[i] - x) <= 1.0e-11 * max(np.linalg.norm(x), 1.0e-30)
            for i, x in changes.items()
        ):
            channels = list(updated.eccd)
            for i, op in systems.items():
                fields = CurrentState(op.values + changes[i], changes[i])
                channels[i] = replace(channels[i], fields=fields)
            return plasma, solve, replace(updated, eccd=tuple(channels)), loads
        changes = corrected
    raise LinearSolveError("Parallel ECCD and induction failed to converge")
