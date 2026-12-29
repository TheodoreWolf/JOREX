"""Host assembly for unrefined, fixed-boundary cubic meshes.

Use the restart's native degrees of freedom without an axis transformation
or vacuum response. Both models can freeze the axisymmetric background.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import bsr_matrix

from ..core.layout import NumericalAssemblyError
from ..core.restart import Restart
from ..physics.sheath import _NODAL_PENALTY, _target_plan, _target_system, _Targets


def _fixed_blocks(state: Restart) -> np.ndarray:
    """Map boundary flags to the degrees fixed by mod_boundary_conditions.f90."""
    boundary = state.boundary
    if not np.isin(boundary, [0, 1, 2, 3]).all():
        raise ValueError("Unsupported boundary marker")
    # Marker 1 fixes value and s derivative, marker 2 value and t derivative.
    # Marker 3 fixes both sets. The mixed derivative is always unconstrained.
    mask = (boundary[:, None] & np.array([3, 1, 2, 0])) != 0
    return np.unique(state.index[mask]).astype(np.int64)


@dataclass(frozen=True)
class _Layout:
    width: int
    ids: np.ndarray
    slots: np.ndarray
    cols: np.ndarray
    indptr: np.ndarray
    diagonal: np.ndarray
    penalties: tuple[np.ndarray, np.ndarray, np.ndarray]
    targets: _Targets | None


def _layout(
    state,
    linear_run,
    fix_axis_nodes,
    driven_slots=(),
    *,
    open_targets=False,
    open_neutrals=False,
    nodal=False,
):
    width = len(state.fields) * state.n_tor
    if state.full_mhd or fix_axis_nodes:
        # Only the polar axis has a collapsed edge. The four local frames
        # at a diverted X-point also share a value, with active derivatives.
        values = state.index[:, 0]
        corners = values[state.vertex]
        collapsed = corners == np.roll(corners, -1, axis=1)
        axis = np.isin(values, corners[collapsed])
        zeros = state.size[:, :, 2:] == 0
        if (fix_axis_nodes and not axis.any()) or np.any(
            zeros != (fix_axis_nodes & axis[state.vertex, None])
        ):
            raise ValueError("fix_axis_nodes disagrees with the restart grid")
    n = int(state.index.max()) + 1
    ne = len(state.vertex)
    ids = state.index[state.vertex].reshape(ne, 16).astype(np.int64)
    if not np.array_equal(np.unique(ids), np.arange(n)):
        raise ValueError("Mesh must cover every zero-based degree index")

    # Build the block sparsity pattern once. The inverse maps each local
    # (vertex, degree) pair of test and trial functions into the sorted BSR.
    pairs = ids[:, :, None] * n + ids[:, None, :]
    keys, slots = np.unique(pairs, return_inverse=True)
    slots = slots.reshape(pairs.shape)
    rows, cols = np.divmod(keys, n)
    indptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=n))))

    # The scalar penalties are independent of the element data. Construct
    # them in JOREK order so each constrained entry is written only once.
    diagonal = np.searchsorted(keys, np.arange(n, dtype=np.int64) * (n + 1))
    penalty = np.full(width, 1e12)
    if linear_run:
        penalty[:: state.n_tor] = 1e15
    wall_values = np.zeros((n, width))
    wall_values[_fixed_blocks(state)] = penalty
    targets = None
    if open_targets:
        if linear_run:
            raise ValueError("Mach-one targets require an evolving axisymmetric background")
        targets = _target_plan(state, ids, slots)
        # At marker 3 the pinned nodal routine fixes both directions of
        # rho, T and rhon. Only Mach one overwrites the plate velocity.
        # Retain the established integral plasma trace at these junctions.
        nodes = state.vertex[targets.elements[:, None], targets.local[:, :4] // 4]
        interior = targets.active & (state.boundary[nodes] != 3)
        plasma = interior if nodal else targets.active
        end = width - int(state.neutrals) * state.n_tor
        wall_values[targets.rows[plasma], 4 * state.n_tor : end] = 0.0
        if open_neutrals:
            wall_values[targets.rows[interior], end:] = 0.0
    if state.full_mhd:
        # A3 fixes all wall derivatives in addition to the field constraints.
        wall = np.unique(state.index[state.boundary != 0])
        wall_values[wall, : state.n_tor] = penalty[: state.n_tor]
        if driven_slots:
            # The RMP supplies only A3 and its tangential derivative. In
            # these slots the full-MHD wall leaves the remaining magnetic
            # degrees free, including AR and AZ (model710, lines 361–407).
            driven = np.asarray(driven_slots)
            if np.any((driven < 1) | (driven >= state.n_tor)):
                raise ValueError("Invalid driven magnetic harmonics")
            magnetic = (driven[:, None] + state.n_tor * np.arange(3)).ravel()
            wall_values[np.ix_(wall, magnetic)] = 0.0
            wall_values[np.ix_(_fixed_blocks(state), driven)] = penalty[driven]
    if fix_axis_nodes:
        # The axis override runs last, even on n=0 in a linear run.
        wall_values[state.index[axis, 2:].ravel()] = 1e12
    row, field = np.nonzero(wall_values)
    penalties = (diagonal[row], field, wall_values[row, field])
    return _Layout(width, ids, slots, cols, indptr, diagonal, penalties, targets)


def _batches(batches, layout, convert):
    ne, width = len(layout.ids), layout.width
    cursor = 0
    for start, matrix, vector in batches:
        matrix, vector = convert(matrix), convert(vector)
        count = len(matrix)
        stop = start + count
        if start != cursor or count == 0 or stop > ne:
            raise ValueError(f"Expected contiguous element batches at offset {cursor}")
        shape = (count, 16 * width)
        if vector.shape != shape or matrix.shape != (*shape, shape[1]):
            raise ValueError("Incompatible element matrix or RHS shape")
        if matrix.dtype != np.float64 or vector.dtype != np.float64:
            raise TypeError("Element matrix and RHS must be float64")
        yield start, stop, matrix, vector
        cursor = stop
    if cursor != ne:
        raise ValueError(f"Received {cursor} of {ne} elements")


def _target_options(state, physics):
    if physics is None:
        return {}
    if physics.layout != state.layout or getattr(physics, "sheath", None) is None:
        raise ValueError("Expected matching reduced physics with sheath targets enabled")
    return {
        "open_targets": True,
        "open_neutrals": physics.sheath.open_neutrals,
        "nodal": not physics.sheath.mach_one_bnd_integral,
    }


def _target_terms(state, targets, physics):
    return _target_system(
        targets,
        state.values,
        state.x,
        state.vertex,
        state.size,
        state.tstep,
        physics,
        state.n_plane,
        state.n_period,
        state.modes,
    )


def assemble(
    state: Restart,
    batches: Iterable[tuple[int, np.ndarray, np.ndarray]],
    *,
    linear_run=False,
    fix_axis_nodes=False,
    diagonal_out: np.ndarray | None = None,
    driven_slots: tuple[int, ...] = (),
    sheath_physics=None,
    scale_nodal=False,
) -> tuple[bsr_matrix, np.ndarray]:
    """Assemble ordered (start, ELM, RHS) batches from the mesh replay.

    Each global block is one restart index, ordered by field then harmonic.
    Several nodes can share one block, including within a single axis element.
    The returned matrix is unscaled, with field-major harmonics inside each block.
    If supplied, diagonal_out receives the scalar diagonal before the wall and
    axis overwrites, with shape (number of blocks, block width).
    Pass the enabled ReducedMHD configuration as sheath_physics to add
    target fluxes and impose integral or nodal Mach-one conditions.
    With scale_nodal, divide complete nodal equations by the penalty
    before the solver's column equilibration.
    """
    layout = _layout(
        state,
        linear_run,
        fix_axis_nodes,
        driven_slots,
        **_target_options(state, sheath_physics),
    )
    n, width = len(layout.indptr) - 1, layout.width
    blocks = np.zeros((len(layout.cols), width, width))
    rhs = np.zeros((n, width))
    for start, stop, matrix, vector in _batches(batches, layout, np.asarray):
        count = stop - start
        if not np.isfinite(matrix).all() or not np.isfinite(vector).all():
            raise NumericalAssemblyError(f"Non-finite element contribution in batch at {start}")

        # Unbuffered addition retains repeated indices and JOREK's serial
        # element order, including the two coincident vertices on the axis.
        if linear_run:
            # construct_matrix_mod replaces each element diagonal *before*
            # summing shared rows. The load and off-diagonals are retained.
            matrix = matrix.copy()
            zero = np.arange(0, 16 * width, state.n_tor)
            matrix[:, zero, zero] = 1e15
        local = matrix.reshape(count, 16, width, 16, width).swapaxes(2, 3)
        np.add.at(blocks, layout.slots[start:stop], local)
        np.add.at(rhs, layout.ids[start:stop], vector.reshape(count, 16, width))

    nodal = None
    if layout.targets is not None:
        targets = layout.targets
        edge, load, nodal = _target_terms(state, targets, sheath_physics)
        edge, load = np.asarray(edge), np.asarray(load)
        if not np.isfinite(edge).all() or not np.isfinite(load).all():
            raise NumericalAssemblyError("Non-finite sheath contribution")
        start = 4 * state.n_tor
        # Match the conflict-free endpoint order of the device scatter.
        for end in (slice(0, 2), slice(2, 4)):
            np.add.at(blocks[:, start:], targets.slots[:, end], edge[:, end])
            np.add.at(rhs[:, start:], targets.rows[:, end], load[:, end])

    if diagonal_out is not None:
        if diagonal_out.shape != (n, width) or diagonal_out.dtype != np.float64:
            raise ValueError("Expected a float64 diagonal buffer of shape (blocks, width)")
        # Gather after assembly so shared axis indices include cross terms.
        diagonal_out[:] = blocks.diagonal(axis1=1, axis2=2)[layout.diagonal]

    # Penalties retain all off-diagonal couplings and the forcing.
    diag, field, values = layout.penalties
    blocks[diag, field, field] = values
    if nodal is not None:
        coefficients, load = np.asarray(nodal.coefficients), np.asarray(nodal.load)
        if not np.isfinite(coefficients).all() or not np.isfinite(load).all():
            raise NumericalAssemblyError("Non-finite nodal Mach-one contribution")
        blocks[nodal.slots, nodal.velocity, nodal.col_fields] = coefficients
        rhs[nodal.rows, nodal.velocity] = load
        if scale_nodal:
            blocks[targets.row_slots[:, None], nodal.velocity] *= 1 / _NODAL_PENALTY
            rhs[nodal.rows, nodal.velocity] *= 1 / _NODAL_PENALTY
    matrix = bsr_matrix((blocks, layout.cols, layout.indptr), shape=(n * width, n * width))
    return matrix, rhs.ravel()


def unpack_increment(state: Restart, increment: np.ndarray) -> np.ndarray:
    """Expand the solver vector into (node, harmonic, degree, field) increments."""
    increment = np.asarray(increment)
    shape = (int(state.index.max()) + 1, len(state.fields), state.n_tor)
    if increment.shape != (np.prod(shape),):
        raise ValueError("Incorrect solver vector length for the restart's degree indices")
    if increment.dtype != np.float64:
        raise TypeError("Expected a float64 solver vector")
    return increment.reshape(shape)[state.index].transpose(0, 3, 1, 2)
