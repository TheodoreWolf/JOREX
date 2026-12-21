"""Fixed-boundary Model 199 evolution with quintic fields on cubic geometry."""

from dataclasses import dataclass, replace
from functools import partial
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import bsr_matrix

from ..core.elements import cubic_basis, gauss8, quintic_basis
from ..core.fourier import validate_spectrum
from ..core.refinement import BezierSpace
from ..models.model199 import ReducedMHD, _reduced_from_quad
from ..solvers.galerkin import _rule, _solve, condense


@dataclass(frozen=True)
class QuinticState:
    """Native (node, harmonic, 9, 6) fields and last accepted increment.

    Use zero deltas at startup. tstep is the previous step length, or the
    proposed first step at startup. Flux limits are supplied by the caller.
    """

    space: BezierSpace
    values: np.ndarray
    deltas: np.ndarray
    tstep: float
    psi_axis: float
    psi_bnd: float
    n_plane: int = 4
    n_period: int = 1
    modes: tuple[int, ...] | None = None
    t_now: float = 0.0
    index_now: int = 0

    def __post_init__(self):
        if self.space.order != 5 or self.space.polar_axis or not self.space.wall.size:
            raise ValueError("Expected a fixed-boundary quintic space without a polar axis")
        nodes = len(self.space.mesh.x)
        object.__setattr__(self, "values", np.asarray(self.values))
        object.__setattr__(self, "deltas", np.asarray(self.deltas))
        if (
            self.values.ndim != 4
            or self.values.shape[0] != nodes
            or self.values.shape[2:] != (9, 6)
            or self.deltas.shape != self.values.shape
        ):
            raise ValueError("Expected values and deltas shaped (nodes, harmonics, 9, 6)")
        modes = validate_spectrum(self.values.shape[1], self.n_plane, self.n_period, self.modes)
        if self.modes is not None:
            object.__setattr__(self, "modes", modes)
        if not np.isfinite([self.psi_axis, self.psi_bnd]).all() or self.psi_bnd <= self.psi_axis:
            raise ValueError("Expected finite, increasing profile flux limits")
        if (
            isinstance(self.index_now, bool)
            or not isinstance(self.index_now, Integral)
            or self.index_now < 0
            or not np.isfinite(self.t_now)
        ):
            raise ValueError("Expected a nonnegative step index and finite time")
        _check_step(self.tstep)
        for data in (self.values, self.deltas):
            if data.dtype != np.float64 or not np.isfinite(data).all():
                raise ValueError("Expected finite float64 field coefficients")
            if self.space.hanging:
                # In a quintic space the independent blocks are the nine
                # degrees of each non-hanging node, in node order.
                independent = np.ones(nodes, bool)
                independent[list(self.space.hanging.values())] = False
                native = data.swapaxes(1, 2)
                free = native[independent].reshape(-1, data.shape[1], 6)
                if not np.allclose(native, self.space.expand(free), rtol=1e-11, atol=1e-12):
                    raise ValueError("Field or history violates hanging-node constraints")

    def refine(self, elements):
        """Subdivide leaves and transfer every harmonic of both time levels."""
        fine = self.space.refine(elements)

        def transfer(data):
            return fine.prolong(data.swapaxes(1, 2)).swapaxes(1, 2)

        return replace(self, space=fine, values=transfer(self.values), deltas=transfer(self.deltas))


def _check_step(dt):
    if isinstance(dt, bool) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a finite positive timestep")


def _check_physics(physics):
    if not isinstance(physics, ReducedMHD) or physics.model != 199:
        raise ValueError("Quintic fields require Model 199")
    if physics.fix_axis_nodes or physics.sheath is not None:
        raise ValueError("Quintic fields require fixed walls without axis or target conditions")


def element_system(
    values,
    deltas,
    x,
    size,
    field_size,
    psi_axis,
    psi_bnd,
    dt,
    dt_prev,
    physics,
    *,
    n_plane=4,
    n_period=1,
    modes=None,
):
    """Return a local tangent and load in vertex, degree, field, harmonic order.

    Pass mesh.x[vertices], mesh.size[e] and space.size[e] separately.
    Integrate 36 trial and test functions on a 16-coefficient map.
    """
    _check_physics(physics)
    if (
        values.ndim != 4
        or values.shape[0] != 4
        or values.shape[2:] != (9, 6)
        or values.shape != deltas.shape
    ):
        raise ValueError("Expected values and deltas shaped (4, harmonics, 9, 6)")
    if x.shape != (4, 4, 2) or size.shape != (4, 4) or field_size.shape != (4, 9):
        raise ValueError("Expected cubic geometry and quintic field scales")
    if any(a.dtype != jnp.float64 for a in (values, deltas, x, size, field_size)):
        raise TypeError("Quintic MHD requires float64 coefficients")
    validate_spectrum(values.shape[1], n_plane, n_period, modes)
    q, w = gauss8()
    s, t = jnp.repeat(q, 8), jnp.tile(q, 8)
    geometry = (jax.vmap(cubic_basis)(s, t) * size).reshape(64, 6, 16)
    rz = geometry @ x.reshape(16, 2)
    h = (jax.vmap(quintic_basis)(s, t) * field_size).reshape(64, 6, 36)
    jac = rz[:, 1, 0] * rz[:, 2, 1] - rz[:, 1, 1] * rz[:, 2, 0]
    weights = jnp.where((rz[:, 0, 0] > 0) & (jac > 0), jnp.outer(w, w).ravel(), jnp.nan)
    return _reduced_from_quad(
        values,
        deltas,
        h,
        rz,
        weights,
        psi_axis,
        psi_bnd,
        dt,
        dt_prev,
        physics,
        n_plane=n_plane,
        n_period=n_period,
        modes=modes,
    )


@partial(jax.jit, static_argnames=("n_plane", "n_period", "modes"))
def _batch(
    values, deltas, x, size, field_size, axis, bound, dt, prev, physics, *, n_plane, n_period, modes
):
    return jax.vmap(
        lambda v, d, coords, sz, fs: element_system(
            v,
            d,
            coords,
            sz,
            fs,
            axis,
            bound,
            dt,
            prev,
            physics,
            n_plane=n_plane,
            n_period=n_period,
            modes=modes,
        )
    )(values, deltas, x, size, field_size)


def assemble(state: QuinticState, physics: ReducedMHD, *, tstep=None, batch_size=4):
    """Return the constrained CSR tangent and flat load for an implicit increment."""
    _check_physics(physics)
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("Expected a positive integer batch size")
    dt = state.tstep if tstep is None else tstep
    _check_step(dt)
    previous = state.tstep if state.index_now else dt
    space, mesh = state.space, state.space.mesh
    n_tor = state.values.shape[1]
    width = 6 * n_tor
    ne = len(mesh.vertex)
    n = space.constraint.shape[0]
    ids = space.index[mesh.vertex].reshape(ne, 36)
    # Accumulate small field/harmonic blocks, keeping just one dense element
    # batch in memory. Each row and column is a native quintic degree.
    keys, slots = np.unique(ids[:, :, None] * n + ids[:, None, :], return_inverse=True)
    slots = slots.reshape(ne, 36, 36)
    rows, cols = np.divmod(keys, n)
    indptr = np.r_[0, np.bincount(rows, minlength=n).cumsum()]
    blocks = np.zeros((len(keys), width, width))
    rhs = np.zeros((n, width))
    batch_size = min(batch_size, ne)
    for start in range(0, ne, batch_size):
        cells = np.minimum(start + np.arange(batch_size), ne - 1)
        v = mesh.vertex[cells]
        matrix, load = _batch(
            state.values[v],
            state.deltas[v],
            mesh.x[v],
            mesh.size[cells],
            space.size[cells],
            state.psi_axis,
            state.psi_bnd,
            dt,
            previous,
            physics,
            n_plane=state.n_plane,
            n_period=state.n_period,
            modes=state.modes,
        )
        count = min(batch_size, ne - start)
        matrix, load = np.asarray(matrix)[:count], np.asarray(load)[:count]
        if not np.isfinite(matrix).all() or not np.isfinite(load).all():
            raise ValueError(f"Non-finite quintic system or invalid geometry in batch at {start}")
        if physics.linear_run:
            # JOREK freezes n=0 by replacing each *local* diagonal first.
            matrix = matrix.copy()
            mean = np.arange(0, 36 * width, n_tor)
            matrix[:, mean, mean] = 1e15
        local = matrix.reshape(count, 36, width, 36, width).swapaxes(2, 3)
        np.add.at(blocks, slots[start : start + count], local)
        np.add.at(rhs, ids[start : start + count], load.reshape(count, 36, width))

    matrix = bsr_matrix((blocks, cols, indptr), shape=(n * width, n * width)).tocsr()
    matrix.eliminate_zeros()
    load = rhs.ravel()
    if space.hanging:
        matrix, load = condense(space, matrix, load)
    # The fixed value and two tangential derivatives are independent wall
    # blocks. Retain their loads and all off-diagonal couplings.
    diagonal = matrix.diagonal().reshape(-1, width)
    diagonal[space.wall] = 1e12
    if physics.linear_run:
        diagonal[space.wall, ::n_tor] = 1e15
    matrix.setdiag(diagonal.ravel())
    return matrix, load


def advance(state: QuinticState, physics: ReducedMHD, *, tstep=None, batch_size=4) -> QuinticState:
    """Take one linearly implicit step, retaining the increment for variable-step Gear."""
    dt = state.tstep if tstep is None else tstep
    _check_step(dt)
    time = state.t_now + dt
    if not np.isfinite(time) or time <= state.t_now:
        raise ValueError("The timestep must advance time to a finite value")
    matrix, load = assemble(state, physics, tstep=dt, batch_size=batch_size)
    solution = _solve(matrix, load).reshape(-1, 6, state.values.shape[1])
    delta = state.space.expand(solution).transpose(0, 3, 1, 2)
    values = state.values + delta
    if physics.linear_run:
        values[:, 0] = state.values[:, 0]
        delta[:, 0] = state.deltas[:, 0]
    return replace(
        state, values=values, deltas=delta, tstep=dt, t_now=time, index_now=state.index_now + 1
    )


def harmonic_energies(state: QuinticState) -> np.ndarray:
    """Return JOREK's magnetic and kinetic energies by real Fourier component."""
    space, mesh = state.space, state.space.mesh
    weights, geometry, field = _rule(5)
    total = np.zeros((2, state.values.shape[1]))
    for e, vertices in enumerate(mesh.vertex):
        coords = mesh.x[vertices] * mesh.size[e, ..., None]
        position, ds, dt = geometry @ coords.reshape(16, 2)
        r = position[:, 0]
        rs, zs = ds.T
        rt, zt = dt.T
        jac = rs * zt - rt * zs
        if not np.all(r > 0) or not np.all(jac > 0):
            raise ValueError(f"Expected positive R and Jacobian in element {e}")
        h, hs, ht = field * space.size[e].ravel()
        coeff = state.values[vertices].transpose(0, 2, 1, 3).reshape(36, -1, 6)
        rho = np.abs(h @ coeff[:, 0, 4])
        gradients = coeff[:, :, :2].reshape(36, -1)
        fs, ft = hs @ gradients, ht @ gradients
        dr = (zt[:, None] * fs - zs[:, None] * ft) / jac[:, None]
        dz = (rs[:, None] * ft - rt[:, None] * fs) / jac[:, None]
        psi2, u2 = (dr**2 + dz**2).reshape(64, -1, 2).transpose(2, 0, 1)
        total[0] += (jac * weights / r) @ psi2
        total[1] += (jac * weights * r**3 * rho) @ u2
    total[:, 1:] *= 0.5
    return total
