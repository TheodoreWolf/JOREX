"""Implicit differentiation of fixed-boundary Grad–Shafranov equilibria.

The geometry and sparse pattern are static. On the device, the derivative
of the local current drive gives a symmetric finite-element matrix. Motion
of the magnetic axis adds one outer product. Retaining that term matters
even on meshes whose axis node is shared by every poloidal sector.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from ..core.elements import cubic_basis
from ..core.flux import _axis_location, _stationary_point
from ..core.ordered_inputs import _quadrature
from ..solvers.assembly import _fixed_blocks
from ..solvers.radial import _graph_order, apply_family, factor


class EquilibriumSolution(NamedTuple):
    """Nodal poloidal flux and convergence diagnostics on the JAX device."""

    psi: jax.Array
    axis_flux: jax.Array
    relative_residual: jax.Array
    iterations: jax.Array
    converged: jax.Array


def _operators(fe):
    """Prepare the fixed sparse geometry and a band index for each element entry."""
    mesh = fe.mesh
    weight = fe.area / fe.r
    stiffness = fe.stiffness(weight).tocoo()
    free = stiffness.diagonal() != 0
    free[_fixed_blocks(mesh)] = False
    if not free.any():
        raise ValueError("No unconstrained degrees in the equilibrium solve")

    i = np.repeat(fe.nodes, 16, axis=1).ravel()
    j = np.tile(fe.nodes, (1, 16)).ravel()
    graph = csr_matrix((np.ones(len(i), np.int32), (i, j)), shape=(fe.n, fe.n))
    rows = np.repeat(np.arange(fe.n, dtype=np.int32), np.diff(graph.indptr))
    order, inverse, width = _graph_order(graph, rows, graph.indices)
    pad = (-fe.n) % width
    rings = (fe.n + pad) // width

    def slots(row, col):
        row, col = inverse[row] + pad, inverse[col] + pad
        band = 1 + col // width - row // width
        return (band, row // width, row % width, col % width)

    bands = np.zeros((3, rings, width, width))
    ii, jj = stiffness.row, stiffness.col
    bands[slots(ii, jj)] = np.where(free[ii] & free[jj], stiffness.data, 0.0)
    constrained = np.flatnonzero(~free)
    bands[slots(constrained, constrained)] = 1.0
    first = np.arange(pad)
    bands[1, 0, first, first] = 1.0
    # A single flattened scatter index cuts the size of the Jacobian schedule.
    entries = np.ravel_multi_index(slots(i, j), bands.shape)
    if bands.size > np.iinfo(np.int32).max:
        raise ValueError("Equilibrium band layout exceeds the device index range")
    h = _quadrature()[1][0][None] * mesh.size.reshape(-1, 1, 16)
    h *= free[fe.nodes][:, None]
    return jax.device_put(
        (
            bands,
            entries.astype(np.int32),
            order,
            inverse,
            fe.nodes,
            mesh.index,
            mesh.size,
            h,
            weight.reshape(-1, 16),
            fe.r.reshape(-1, 16),
        )
    )


def build_solver(fe, profiles, method, tolerance, max_iterations, relaxation):
    """Create a compiled device function for one mesh and fixed profile shapes."""
    bands, entries, order, inverse, nodes, index, size, h, weight, radius = _operators(fe)
    n = fe.n
    pad = bands.shape[1] * bands.shape[2] - n
    rz = jnp.asarray(fe.rz) if fe.collapsed else None
    points = jnp.asarray(_quadrature()[0])
    # Eliminate nonzero Dirichlet data once on the fixed geometry. The
    # device solve and both implicit solves operate on homogeneous increments.
    if fe.wall is not None:
        wall = jnp.asarray(fe.wall)
        wall_samples = jnp.asarray((fe.value @ fe.wall).reshape(-1, 16))
        load = fe.stiffness(fe.area / fe.r) @ fe.wall
        load[_fixed_blocks(fe.mesh)] = 0.0
        wall_load = jnp.asarray(load)

    def axis_row(psi, flux):
        coeff = psi[nodes].reshape(size.shape) * size
        if rz is not None:
            _, element, uv = _axis_location(coeff, rz)
        else:
            # Exclude spurious stationary corners of a Cartesian box by
            # starting in the eight elements with the lowest interior flux.
            _, ids = jax.lax.top_k(-jnp.min(flux, axis=1), min(8, len(nodes)))
            starts = points[jnp.argmin(flux[ids], axis=1)]
            values, _, roots = jax.vmap(_stationary_point)(coeff[ids], starts)
            k = jnp.argmin(values)
            element, uv = ids[k], roots[k]
        # At a stationary point the derivatives through its coordinates vanish.
        shape = cubic_basis(*jax.lax.stop_gradient(uv))[0] * size[element]
        return jnp.zeros(n).at[nodes[element]].add(shape.ravel())

    def project(source):
        local = jnp.einsum("eqi,eq->ei", h, weight * source)
        return jnp.zeros(n).at[nodes].add(local)

    def solve_bands(a, lu, rhs):
        return apply_family(a, lu, rhs[order])[inverse]

    def matvec(a, x):
        y = jnp.pad(x[order], (pad, 0)).reshape(a.shape[1:3])
        prev, current, nxt = a
        value = (
            jnp.einsum("rij,rj->ri", prev, jnp.roll(y, 1, axis=0))
            + jnp.einsum("rij,rj->ri", current, y)
            + jnp.einsum("rij,rj->ri", nxt, jnp.roll(y, -1, axis=0))
        )
        return value.ravel()[pad:][inverse]

    def source(flux, axis, scales):
        width = -axis
        s = (flux - axis) / width
        ff = profiles.magnetic_drive(s, width)[0]
        dp = profiles.pressure_gradient(s, width)
        return scales[0] * ff - scales[1] * radius**2 * dp

    def evaluate(psi, scales):
        flux = jnp.einsum("eqi,ei->eq", h, psi[nodes])
        total = psi
        if fe.wall is not None:
            total = total + wall
            flux = flux + wall_samples
        row = axis_row(total, flux)
        axis = row @ total
        load = project(source(flux, axis, scales))
        residual = matvec(bands, psi) + load
        if fe.wall is not None:
            residual = residual + wall_load
        error = jnp.linalg.norm(residual) / jnp.linalg.norm(load)
        return flux, axis, row, residual, error

    def linearization(flux, axis, row, scales):
        # Locality gives the diagonal derivatives from only two JVPs.
        _, linear = jax.linearize(lambda x, a: source(x, a, scales), flux, axis)
        local = linear(jnp.ones_like(flux), jnp.zeros_like(axis))
        update = project(linear(jnp.zeros_like(flux), jnp.ones_like(axis)))
        correction = jnp.einsum("eqi,eq,eqj->eij", h, weight * local, h)
        jac = bands.ravel().at[entries].add(correction.ravel()).reshape(bands.shape)
        lu = factor(jac)

        def direct(b, u=update, v=row):
            x = solve_bands(jac, lu, b)
            y = solve_bands(jac, lu, u)
            return x - y * ((v @ x) / (1.0 + v @ y))

        return jac, update, direct

    @jax.custom_jvp
    def root(scales):
        lu = factor(bands)
        rhs = -project(jnp.ones_like(radius))
        if fe.wall is not None:
            rhs = rhs - wall_load
        initial = solve_bands(bands, lu, rhs)

        def cond(carry):
            iteration, _, (_, axis, _, _, error) = carry
            return (
                (iteration < max_iterations)
                & (axis < 0)
                & (error >= tolerance)
                & jnp.isfinite(error)
            )

        def step(carry):
            i, psi, (flux, axis, row, residual, _) = carry
            if method == "picard":
                delta = solve_bands(bands, lu, residual)
            else:
                _, _, solve = linearization(flux, axis, row, scales)
                delta = solve(residual)
            psi = psi - relaxation * delta
            return i + 1, psi, evaluate(psi, scales)

        it, psi, _ = jax.lax.while_loop(cond, step, (1, initial, evaluate(initial, scales)))
        return psi, it.astype(jnp.float64)

    @root.defjvp
    def root_jvp(primals, tangents):
        (scales,), (direction,) = primals, tangents
        psi, iterations = root(scales)
        flux, axis, row, _, _ = evaluate(psi, scales)
        a, update, solve = linearization(flux, axis, row, scales)
        # Implicit differentiation avoids storing the Picard/Newton iterates.
        # The sparse part is symmetric. Transposition exchanges only the
        # two vectors of the moving-axis outer product.
        rhs = -project(source(flux, axis, direction))
        derivative = jax.lax.custom_linear_solve(
            lambda x: matvec(a, x) + update * (row @ x),
            rhs,
            solve=lambda _, b: solve(b),
            transpose_solve=lambda _, b: solve(b, row, update),
        )
        return (psi, iterations), (derivative, jnp.zeros_like(iterations))

    @jax.jit
    def solve(ffprime_scale=1.0, pressure_scale=1.0):
        scales = jnp.asarray([ffprime_scale, pressure_scale], jnp.float64)
        if scales.shape != (2,):
            raise ValueError("Expected scalar drive multipliers. Use vmap for a batch.")
        psi, it = root(scales)
        _, axis, _, _, error = evaluate(psi, scales)
        converged = (axis < 0.0) & jnp.isfinite(axis) & (error < tolerance)
        nodal = psi[index]
        if fe.wall is not None:
            nodal = (psi + wall)[index].at[:, 0].add(fe.contact)
            axis = axis + fe.contact
        return EquilibriumSolution(
            nodal, axis, jax.lax.stop_gradient(error), it.astype(jnp.int32), converged
        )

    return solve
