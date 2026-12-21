"""Constrained host Galerkin assembly for scalar fields and cubic restart blocks."""

from functools import cache

import jax
import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, eye, kron
from scipy.sparse.linalg import splu

from ..core.elements import cubic_basis, gauss8, quintic_basis
from ..core.refinement import BezierSpace, _same_mesh
from ..core.restart import Restart
from .assembly import assemble, unpack_increment


def condense(space: BezierSpace, matrix, rhs):
    """Apply C.T A C and C.T b, repeating C for each component within a block."""
    rhs = np.asarray(rhs)
    c = space.constraint
    width, remainder = divmod(rhs.size, c.shape[0])
    if not width or remainder or rhs.ndim != 1 or matrix.shape != (rhs.size, rhs.size):
        raise ValueError("Expected a native block matrix and matching flat RHS")
    if width != 1:
        c = kron(c, eye(width), format="csr")
    return (c.T @ csr_matrix(matrix) @ c).tocsr(), c.T @ rhs


def block_constraint(space: BezierSpace, width: int):
    """Repeat C within each field block, preserving structural zeros for solver reuse."""
    c = space.constraint
    blocks = c.data[:, None, None] * np.eye(width)
    return bsr_matrix((blocks, c.indices, c.indptr), shape=(width * c.shape[0], width * c.shape[1]))


def _solve(matrix, rhs):
    # Factor A directly in CSC. Factoring the transpose can lose substantial
    # accuracy for the nonsymmetric systems with 1e12 wall penalties.
    lu = splu(matrix.tocsc())
    answer = lu.solve(rhs)
    answer += lu.solve(rhs - matrix @ answer)
    if not np.isfinite(answer).all():
        raise ValueError("Non-finite Galerkin solution")
    return answer


def solve_increment(space: BezierSpace, state: Restart, batches, *, linear_run=False):
    """Solve native ordered cubic element batches with the space's constraints.

    Keep the host assembler's wall and optional linear-run penalties. Return
    increments in restart layout, including all dependent degrees of freedom.
    """
    if space.order != 3 or not _same_mesh(state, space.mesh):
        raise ValueError("Expected a cubic restart matching the constrained mesh")
    native = assemble(state, batches, linear_run=linear_run)
    reduced = _solve(*condense(space, *native))
    blocks = reduced.reshape(space.constraint.shape[1], -1)
    return unpack_increment(state, (space.constraint @ blocks).ravel())


@cache
def _rule(order):
    x, w = gauss8()
    s, t = np.repeat(x, 8), np.tile(x, 8)

    def table(basis):
        return np.asarray(jax.vmap(basis)(s, t))[:, :3].transpose(1, 0, 2, 3).reshape(3, 64, -1)

    geometry = table(cubic_basis)
    return np.outer(w, w).ravel(), geometry, geometry if order == 3 else table(quintic_basis)


def _weighted(value, r, z, measure):
    samples = value(r, z) if callable(value) else value
    samples = np.broadcast_to(np.asarray(samples, dtype=float), measure.shape)
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite Galerkin integrand")
    return measure * samples


def assemble_scalar(space: BezierSpace, source, *, diffusion=1.0, reaction=0.0):
    """Assemble -div(diffusion grad u) + reaction u = source in planar R,Z.

    Inputs are constants or vectorized callables of (R,Z). The returned
    independent matrix and load include every wall row, before Dirichlet data.
    """
    return _assemble_scalar(space, source, diffusion, reaction, natural=False)


def _assemble_scalar(space, source, diffusion, reaction, *, natural):
    mesh = space.mesh
    weights, geometry, field = _rule(space.order)
    ids = space.index[mesh.vertex].reshape(len(mesh.vertex), -1)
    matrices = np.empty((*ids.shape, ids.shape[1]))
    loads = np.empty(ids.shape)
    has_reaction = False
    for e, vertices in enumerate(mesh.vertex):
        coordinates = mesh.x[vertices] * mesh.size[e, ..., None]
        point, ds, dt = geometry @ coordinates.reshape(16, 2)
        r, z = point.T
        rs, zs = ds.T
        rt, zt = dt.T
        jac = rs * zt - rt * zs
        if not np.all(jac > 0) or not np.all(r > 0):
            raise ValueError(f"Expected positive R and Jacobian at Gauss points in element {e}")

        measure = weights * jac
        h, hs, ht = field * space.size[e].ravel()
        hr = (zt[:, None] * hs - zs[:, None] * ht) / jac[:, None]
        hz = (rs[:, None] * ht - rt[:, None] * hs) / jac[:, None]
        k = _weighted(diffusion, r, z, measure)
        mass = _weighted(reaction, r, z, measure)
        has_reaction = has_reaction or np.any(mass)
        matrices[e] = (hr.T * k) @ hr + (hz.T * k) @ hz + (h.T * mass) @ h
        loads[e] = h.T @ _weighted(source, r, z, measure)

    if natural and not has_reaction:
        raise ValueError("Pure Neumann diffusion requires a nullspace constraint")
    n = space.constraint.shape[0]
    rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
    matrix = csr_matrix((matrices.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))
    rhs = np.bincount(ids.ravel(), weights=loads.ravel(), minlength=n)
    return condense(space, matrix, rhs)


def solve_scalar(space: BezierSpace, source, *, diffusion=1.0, reaction=0.0, dirichlet=True):
    """Solve the planar problem and return (node, degree) coefficients.

    Apply zero Dirichlet data on all marked edges by elimination. Set
    dirichlet=False for a natural boundary, e.g. an L2 mass projection.
    """
    free = np.ones(space.constraint.shape[1], dtype=bool)
    if dirichlet:
        free[space.wall] = False
    matrix, rhs = _assemble_scalar(space, source, diffusion, reaction, natural=free.all())
    solution = np.zeros_like(rhs)
    solution[free] = _solve(matrix[free][:, free], rhs[free])
    return space.expand(solution)
