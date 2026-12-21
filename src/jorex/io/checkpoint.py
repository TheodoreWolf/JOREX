"""Compact restart state for Jorex and numerical comparisons against JOREK."""

from pathlib import Path

import h5py
import numpy as np

from ..core.fourier import validate_spectrum
from ..core.mesh import _validate_regions
from ..core.refinement import bezier_space
from ..core.restart import Restart
from ..diagnostics.magnetic import first_harmonic_norms

_COUNTS = ("n_tor", "n_period", "n_plane", "index_now")
_TIMES = ("t_now", "tstep")
_MESH = ("vertex", "index", "boundary", "x", "size")
_SOLUTION = ("values", "deltas")


def _validate(state: Restart) -> None:
    for name in ("model", *_COUNTS):
        v = np.asarray(getattr(state, name))
        if v.shape or v.dtype.kind not in "iu" or v < (0 if name == "index_now" else 1):
            raise ValueError(f"Invalid {name}={v}")
    if state.n_tor % 2 == 0:
        raise ValueError("n_tor must be odd")
    validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    if state.x.ndim != 3 or state.vertex.ndim != 2:
        raise ValueError("Expected x and vertex shapes (nodes, 4, 2) and (elements, 4)")
    nodes, elements = len(state.x), len(state.vertex)
    if not nodes or not elements:
        raise ValueError("Expected a nonempty mesh")
    fields = (nodes, state.n_tor, 4, len(state.fields))
    extra = {}
    _validate_regions(elements, state.regions, state.boundary_regions)
    if state.restart_tstep is not None:
        if state.index_now < 2:
            raise ValueError("restart_tstep requires at least two steps")
        extra["restart_tstep"] = ()
    if state.full_mhd:
        extra["fprof_eq"] = (nodes, 4)
        if state.initial_flux_width is not None or state.index_now:
            extra["initial_flux_width"] = ()
    elif state.fprof_eq is not None or state.initial_flux_width is not None:
        raise ValueError("Only full MHD uses fprof_eq and initial_flux_width")
    for name, shape in {
        **extra,
        "vertex": (elements, 4),
        "index": (nodes, 4),
        "boundary": (nodes,),
        "x": (nodes, 4, 2),
        "size": (elements, 4, 4),
        "values": fields,
        "deltas": fields,
        "t_now": (),
        "tstep": (),
    }.items():
        v = np.asarray(getattr(state, name))
        if v.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {v.shape}")
        if name in ("vertex", "index", "boundary"):
            if v.dtype.kind not in "iu":
                raise ValueError(f"{name}: expected integers, got {v.dtype}")
        elif v.dtype != np.float64 or not np.isfinite(v).all():
            raise ValueError(f"{name}: expected finite float64 data, got {v.dtype}")
    if state.initial_flux_width is not None and state.initial_flux_width <= 0:
        raise ValueError("initial_flux_width must be positive")
    if state.restart_tstep is not None and (
        state.restart_tstep <= 0 or state.restart_tstep == state.tstep
    ):
        raise ValueError("restart_tstep must be positive and different from tstep")
    if state.vertex.min() < 0 or state.vertex.max() >= nodes:
        raise ValueError("vertex contains out-of-range node IDs")
    if state.index.min() != 0 or state.index.max() != np.unique(state.index).size - 1:
        raise ValueError("index must number the global blocks consecutively from zero")
    if state.refinement is not None:
        bezier_space(state)


def write_checkpoint(path: str | Path, state: Restart) -> None:
    """Exclusively create a Jorex checkpoint readable with load_restart.

    This includes the state needed for replay and omits the diagnostic
    histories and auxiliary datasets of a full Fortran restart.
    """
    _validate(state)
    with h5py.File(path, "x") as f:
        _write_state(f, state, compact=True)


def _write_state(f, state, *, compact):
    """Common state in the Fortran HDF5 layout. Full restarts use INTEGER(4)."""
    if state.model in (600, 750):
        f.attrs["jorex_neutrals"] = int(state.neutrals)
        f.attrs["jorex_impurities"] = int(state.impurities)
    integer = np.int64 if compact else np.int32
    for name, value in {
        "rst_hdf5_version": 2,
        "jorek_model": state.model,
        "n_order": 3,
        "n_dim": 2,
        "n_var": len(state.fields),
        "n_degrees": 4,
        "n_vertex_max": 4,
        "n_coord_tor": 1,
        "n_nodes": len(state.x),
        "n_elements": len(state.vertex),
    }.items():
        f[name] = np.array([value], dtype=integer)
    for name in _COUNTS:
        f[name] = np.array([getattr(state, name)], dtype=integer)
    for name in _TIMES:
        f[name] = [getattr(state, name)]
    # The Fortran HDF5 interface reverses all axes. Coordinates have one
    # constant harmonic, and both index maps use one-based IDs on disk.
    if state.full_mhd:
        f["Fprof_eq"] = state.fprof_eq.T
        if compact and state.initial_flux_width is not None:
            f["initial_flux_width"] = [state.initial_flux_width]
    if compact and state.restart_tstep is not None:
        f["restart_tstep"] = [state.restart_tstep]
    if compact and state.modes is not None:
        f["jorex_modes"] = np.asarray(state.modes, dtype=integer)
    if compact and state.regions is not None:
        f["jorex_regions"] = state.regions.T
        f["jorex_boundary_regions"] = state.boundary_regions.T
    if compact and state.refinement is not None:
        f["jorex_polar_axis"] = np.array([state.refinement.polar_axis], dtype=integer)
        triples = np.asarray(state.refinement.hanging, dtype=integer).reshape(-1, 3)
        f["jorex_hanging"] = triples.T + 1
    f["x"] = state.x[:, None, :, :].T
    for name in ("vertex", "index"):
        f[name] = np.asarray(getattr(state, name), dtype=integer).T + 1
    f["boundary"] = state.boundary.astype(integer, copy=False)
    for name in ("size", *_SOLUTION):
        f[name] = getattr(state, name).T


def compare_step(
    actual: Restart,
    expected: Restart,
    atol: float = 1e-12,
    *,
    b1_rtol: float | None = None,
) -> dict[str, float]:
    """Check the mesh, metadata, values, increments and optionally B1.

    b1_rtol tests the unaligned first nonzero stored magnetic mode.
    """
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if b1_rtol is not None and (not np.isfinite(b1_rtol) or b1_rtol < 0):
        raise ValueError("b1_rtol must be finite and nonnegative")
    _validate(actual)
    _validate(expected)
    for name in (
        "model",
        "neutrals",
        "impurities",
        *_COUNTS,
        *_TIMES,
        "initial_flux_width",
        "restart_tstep",
    ):
        a, b = getattr(actual, name), getattr(expected, name)
        if a != b:
            raise ValueError(f"{name}: got {a}, expected {b}")
    if actual.mode_numbers != expected.mode_numbers:
        raise ValueError("Physical modes disagree")
    if actual.refinement != expected.refinement:
        raise ValueError("Mesh mismatch in refinement constraints")
    for name in (*_MESH, "fprof_eq", "regions", "boundary_regions"):
        if not np.array_equal(getattr(actual, name), getattr(expected, name)):
            raise ValueError(f"Mesh mismatch in {name}")
    with np.errstate(over="ignore"):
        error = {
            name: np.abs(getattr(actual, name) - getattr(expected, name)) for name in _SOLUTION
        }
    maxima = {name: float(err.max()) for name, err in error.items()}
    worst = max(maxima, key=maxima.get)
    if maxima[worst] > atol:
        err = error[worst]
        index = np.unravel_index(err.argmax(), err.shape)
        node, harmonic, degree, field = index
        raise AssertionError(
            f"{worst} max_abs={maxima[worst]:.17g} exceeds atol={atol:.17g} at "
            f"index_now={actual.index_now}, t_now={actual.t_now:.17g}, "
            f"node={node}, harmonic={harmonic}, degree={degree}, field={actual.fields[field]} "
            f"(got {getattr(actual, worst)[index]:.17g}, expected {getattr(expected, worst)[index]:.17g})"
        )
    if b1_rtol is not None:
        norms = first_harmonic_norms(actual, expected)
        if norms.relative > b1_rtol:
            raise AssertionError(
                f"n={actual.mode_numbers[1]} magnetic field relative error {norms.relative:.17g} exceeds b1_rtol={b1_rtol:.17g} "
                f"(absolute error {norms.absolute:.17g})"
            )
        maxima.update(b1_absolute=norms.absolute, b1_relative=norms.relative)
    return maxima
