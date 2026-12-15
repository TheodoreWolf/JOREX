"""JAX block-tridiagonal solves for a circular mesh ordered by radial ring."""

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import numpy as np


def partition(matrix, ring_blocks):
    """Group adjacent sparse rows into rings, padding the shared axis with identities."""
    n = len(matrix.indptr) - 1
    if not 0 < ring_blocks <= n or matrix.blocksize not in ((18, 18), (24, 24)):
        raise ValueError("Expected 18x18 or 24x24 blocks and a valid ring size")
    pad = (-n) % ring_blocks
    i = np.repeat(np.arange(n, dtype=np.int32), np.diff(matrix.indptr)) + pad
    j = matrix.indices + pad
    ring = i // ring_blocks
    band = j // ring_blocks - ring + 1
    if np.any(abs(band - 1) > 1):
        raise ValueError("Matrix connects nonadjacent rings")
    return (n + pad) // ring_blocks, pad, (band, ring, i % ring_blocks, j % ring_blocks)


def family_bands(data, slots, rings, pad, width, family):
    """Extract one principal mode family and its two immediate off-diagonals."""
    m = family.size
    blocks = data[:, family[:, None], family]
    bands = jnp.zeros((3, rings, width, width, m, m), dtype=data.dtype)
    bands = bands.at[slots].set(blocks, unique_indices=True)
    bands = bands.swapaxes(3, 4).reshape(3, rings, width * m, width * m)
    first = jnp.arange(pad * m)
    return bands.at[1, 0, first, first].set(1.0)


def factor(bands):
    """Equilibrate and eliminate one radial ring at a time, reusing LU in GMRES."""

    # lower[j] and upper[j] multiply the unknowns at j-1 and j+1.
    peaks = jnp.max(jnp.abs(bands), axis=2)
    col = jnp.maximum(
        1e-20,
        jnp.maximum(
            peaks[1], jnp.maximum(jnp.roll(peaks[0], -1, axis=0), jnp.roll(peaks[2], 1, axis=0))
        ),
    )
    scales = jnp.stack((jnp.roll(col, 1, axis=0), col, jnp.roll(col, -1, axis=0)))
    bands = bands / scales[:, :, None, :]
    peaks = jnp.max(jnp.abs(bands), axis=3)
    row = jnp.maximum(peaks[0], jnp.maximum(peaks[1], peaks[2]))
    lower, diagonal, upper = bands / row[None, :, :, None]

    def reduce(previous, parts):
        left, center, right = parts
        lu = la.lu_factor(center - left @ previous)
        transformed = la.lu_solve(lu, right)
        return transformed, (lu, transformed)

    _, (factors, right) = jax.lax.scan(reduce, jnp.zeros_like(upper[0]), (lower, diagonal, upper))
    return col, row, lower, factors, right


def _mv(a, x):
    return jnp.einsum("...ij,...j->...i", a, x)


def _solve(factored, rhs):
    col, row, lower, factors, right = factored

    def forward(y, parts):
        lu, left, b = parts
        z = la.lu_solve(lu, b - left @ y)
        return z, z

    def backward(x, parts):
        upper, y = parts
        z = y - upper @ x
        return z, z

    zero = jnp.zeros_like(rhs[0])
    _, y = jax.lax.scan(forward, zero, (factors, lower, rhs / row))
    _, x = jax.lax.scan(backward, zero, (right, y), reverse=True)
    return x / col


def apply_family(bands, factored, vector):
    # One residual correction is important for the small derivative DOFs
    # near the axis. Compute it in the original, unscaled equations.
    shape = bands.shape[1:3]
    pad = int(np.prod(shape)) - vector.size
    rhs = jnp.pad(vector, (pad, 0)).reshape(shape)
    x = _solve(factored, rhs)
    lower, diagonal, upper = bands
    residual = rhs - (
        _mv(lower, jnp.roll(x, 1, axis=0)) + _mv(diagonal, x) + _mv(upper, jnp.roll(x, -1, axis=0))
    )
    return (x + _solve(factored, residual)).ravel()[pad:]


def _build_families(data, slots, *, rings, pad, ring_blocks, block_width):
    """Extract and factor both principal mode families without nested JIT."""
    ids_const = np.flatnonzero(np.arange(block_width) % 3 == 0)
    ids_harm = np.flatnonzero(np.arange(block_width) % 3 != 0)
    bands_const = family_bands(data, slots, rings, pad, ring_blocks, ids_const)
    bands_harm = family_bands(data, slots, rings, pad, ring_blocks, ids_harm)
    return ((bands_const, factor(bands_const)), (bands_harm, factor(bands_harm)))


_jit_build_families = partial(
    jax.jit, static_argnames=("rings", "pad", "ring_blocks", "block_width")
)(_build_families)


def build_preconditioner(matrix, ring_blocks, data, *, partitioned=None):
    rings, pad, slots = partition(matrix, ring_blocks) if partitioned is None else partitioned
    return _jit_build_families(
        data,
        slots,
        rings=rings,
        pad=pad,
        ring_blocks=ring_blocks,
        block_width=matrix.blocksize[0],
    )


def apply(families, vector):
    v = vector.reshape(-1, 3)
    a = apply_family(*families[0], v[:, 0])
    bc = apply_family(*families[1], v[:, 1:].ravel())
    return jnp.concatenate((a[:, None], bc.reshape(-1, 2)), axis=1).ravel()
