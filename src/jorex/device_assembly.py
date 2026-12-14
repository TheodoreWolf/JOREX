"""Ordered JAX assembly for the fully device-side numerical solve.

Only the topology, boundary masks and schedules are computed on the host.
Each block gathers its contributions in the same order as numpy.add.at.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import bsr_matrix

from .assembly import _batches, _layout


@dataclass(frozen=True)
class DeviceBSR:
    """Canonical BSR with host structure and device coefficients."""

    data: jax.Array
    indices: np.ndarray
    indptr: np.ndarray
    original_diagonal: jax.Array | None = None

    @property
    def blocksize(self):
        return self.data.shape[1:]

    @property
    def shape(self):
        n = (len(self.indptr) - 1) * self.blocksize[0]
        return (n, n)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def has_canonical_format(self):
        # _layout constructs sorted, unique BSR keys with np.unique.
        return True

    def host(self):
        """Materialize the matrix only for an explicitly requested certificate."""
        return bsr_matrix((np.asarray(self.data), self.indices, self.indptr), shape=self.shape)


def _groups(index):
    """Partition the output rows by their number of contributions.

    Most rows have just one, two or four contributors. A few at the
    magnetic axis can have hundreds. Separate groups avoid padding the
    entire operator out to that maximum.
    """
    labels = index.ravel()
    if labels.size > np.iinfo(np.int32).max:
        raise ValueError("Too many assembly contributions")
    sizes = np.bincount(labels)
    order = np.argsort(labels, kind="stable").astype(np.int32)
    start = sizes.cumsum() - sizes
    groups = []
    for n in np.unique(sizes):
        out = np.flatnonzero(sizes == n).astype(np.int32)
        sources = order[start[out, None] + np.arange(n)]
        groups.append((out, sources.T.copy()))
    return tuple(groups)


def _reduce(local, groups, linear_stride):
    vector = local.ndim == 2
    width = local.shape[-1] // 16
    if not vector:
        local = local.reshape(-1, 16, width, 16, width)
    else:
        local = local.reshape(-1, width)
    count = sum(len(out) for out, _ in groups)
    shape = (width,) if vector else (width, width)
    result = jnp.empty((count, *shape), dtype=local.dtype)
    for dest, table in groups:

        def add(i, total, table=table):
            index = table[i]
            if vector:
                x = local[index]
            else:
                test, trial = (index // 16) % 16, index % 16
                x = local[index // 256, test, :, trial, :]
                if linear_stride:
                    # The linear freeze is per element diagonal, before
                    # coincident axis rows have been identified.
                    field = jnp.arange(width)
                    frozen = (field[:, None] == field) & (field % linear_stride == 0)
                    x = jnp.where((test == trial)[:, None, None] & frozen, 1e15, x)
            return jax.lax.optimization_barrier(total + x)

        initial = jnp.zeros((len(dest), *shape), dtype=local.dtype)
        accumulated = jax.lax.fori_loop(0, len(table), add, initial)
        # The serial assembly always starts from a positive zero.
        result = result.at[dest].set(
            jnp.where(accumulated == 0, 0.0, accumulated),
            indices_are_sorted=True,
            unique_indices=True,
        )
    return result


@partial(jax.jit, static_argnames=("linear_stride",))
def _assemble(elements, loads, blocks, rows, penalties, diagonal, *, linear_stride):
    valid = jnp.isfinite(elements).all() & jnp.isfinite(loads).all()
    a = _reduce(elements, blocks, linear_stride)
    b = _reduce(loads, rows, 0)
    # Keep the complete diagonal before imposing penalties. Harmonic
    # corrections need the original diagonal at constrained rows.
    raw = None if diagonal is None else jnp.diagonal(a, axis1=1, axis2=2)[diagonal]
    diag, field, values = penalties
    a = a.at[diag, field, field].set(values, unique_indices=True)
    return a, b.ravel(), valid, raw


def assemble(state, batches, *, linear_run=False, fix_axis_nodes=False, keep_diagonal=False):
    layout = _layout(state, linear_run, fix_axis_nodes)
    elements, loads = [], []
    for _, _, matrix, vector in _batches(batches, layout, jnp.asarray):
        elements.append(matrix)
        loads.append(vector)
    a, b, valid, raw = _assemble(
        jnp.concatenate(elements),
        jnp.concatenate(loads),
        _groups(layout.slots),
        _groups(layout.ids),
        layout.penalties,
        layout.diagonal if keep_diagonal else None,
        linear_stride=state.n_tor if linear_run else 0,
    )
    if not bool(valid):
        raise ValueError("Non-finite element contribution")
    return DeviceBSR(a, layout.cols, layout.indptr, raw), b
