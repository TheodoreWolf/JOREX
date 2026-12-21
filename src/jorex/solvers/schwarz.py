"""Restricted additive Schwarz on the BSR graph.

Partition field-block rows on the host. Each device solve uses its own
principal submatrix, enlarged by a bounded number of neighbours. Only the
rows owned by a patch are retained, with no reductions at shared vertices.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee


class Restriction(NamedTuple):
    nodes: np.ndarray  # [patch, local row], cores first, then halo, n for padding
    owner: np.ndarray  # global -> flattened index in the disjoint cores

    @property
    def core_size(self):
        """Padded number of owned rows, balanced across patches."""
        return (len(self.owner) + len(self.nodes) - 1) // len(self.nodes)


class Subdomains(NamedTuple):
    restriction: Restriction
    entries: np.ndarray  # [patch, row, col] -> BSR index, nnz for missing

    @property
    def factor_blocks(self):
        """Number of dense field blocks stored per Fourier family."""
        count, width = self.restriction.nodes.shape
        return count * self.restriction.core_size * width


def _cores(graph, indices, count):
    """Bisect recursively along graph layers, balancing the remaining patch sizes."""
    if count == 1:
        yield indices
        return
    local = graph[indices][:, indices]
    order = reverse_cuthill_mckee(local, symmetric_mode=True)
    left = count // 2
    split = len(indices) * left // count
    yield from _cores(graph, indices[order[:split]], left)
    yield from _cores(graph, indices[order[split:]], count - left)


def partition(matrix, size, overlap):
    """Plan ceil(n / size) disjoint cores with at most overlap adjacent block rows.

    Rank candidate neighbours by the number of edges back to the core, with
    ties broken by block index. Even a merged axis cannot enlarge a patch
    past its budget. The undirected graph gives A and A.T identical patches.
    """
    n = len(matrix.indptr) - 1
    nnz = len(matrix.indices)
    index = csr_matrix(
        (np.arange(1, nnz + 1, dtype=np.int32), matrix.indices, matrix.indptr), shape=(n, n)
    )
    graph = index.sign()
    graph = graph.maximum(graph.T)
    count = (n + size - 1) // size
    size = (n + count - 1) // count
    owner = np.empty(n, np.int32)
    patches = []
    for i, core in enumerate(_cores(graph, np.arange(n, dtype=np.int32), count)):
        owner[core] = i * size + np.arange(len(core))
        if overlap:
            neighbours, visits = np.unique(graph[core].indices, return_counts=True)
            outside = ~np.isin(neighbours, core)
            order = np.argsort(-visits[outside], kind="stable")
            halo = neighbours[outside][order[:overlap]]
            patches.append(np.concatenate((core, halo)))
        else:
            patches.append(core)

    width = max(map(len, patches))
    nodes = np.full((count, width), n, np.int32)
    entries = np.full((count, width, width), nnz, np.int32)
    for i, patch in enumerate(patches):
        nodes[i, : len(patch)] = patch
        local = index[patch][:, patch].tocoo()
        entries[i, local.row, local.col] = local.data - 1
    return Subdomains(Restriction(nodes, owner), entries)


def _restricted_inverse(local, size):
    """Equilibrate, pivot and solve A.T X = E for just the core columns of I."""
    col = jnp.maximum(1e-20, jnp.max(jnp.abs(local), axis=0))
    local = local / col
    row = jnp.maximum(1e-20, jnp.max(jnp.abs(local), axis=1))
    lu = la.lu_factor(local / row[:, None])
    rhs = jnp.eye(len(local), size, dtype=local.dtype)
    inverse = la.lu_solve(lu, rhs, trans=1).T
    return inverse / col[:size, None] / row[None, :]


def factor(plan: Subdomains, blocks, *, transpose=False):
    """Return the owned inverse rows of each patch in the original units."""
    nodes, owner = plan.restriction
    count, width = nodes.shape
    size = plan.restriction.core_size
    m = blocks.shape[-1]
    n = width * m

    def build(parts):
        indices, entries = parts
        local = jnp.take(blocks, entries, axis=0, mode="fill", fill_value=0.0)
        local = local.swapaxes(1, 2).reshape(n, n)
        diag = jnp.arange(n)
        local = local.at[diag, diag].add(jnp.repeat(indices == len(owner), m))
        return _restricted_inverse(local.T if transpose else local, size * m)

    # Bound the dense workspace per family. Only the restricted inverse
    # persists after a batch, regardless of interface size or graph valence.
    batch = min(count, max(1, (64 * 1024**2) // (n * n * blocks.dtype.itemsize)))
    return jax.lax.map(build, (nodes, plan.entries), batch_size=batch)


def apply(plan: Restriction, inverse, vector):
    """Gather local right-hand sides, solve and restore the global row order."""
    nodes, owner = plan
    x = vector.reshape(len(owner), -1)
    b = jnp.take(x, nodes, axis=0, mode="fill", fill_value=0.0)
    result = jnp.einsum("bij,bj->bi", inverse, b.reshape(len(nodes), -1))
    return result.reshape(-1, x.shape[1])[owner].ravel()
