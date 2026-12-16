"""Replay the source-ordered plane integrals from the step-30 restart."""

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from parity import compare_blocks

from jorex.core.ordered_inputs import ordered_inputs
from jorex.core.restart import load_restart
from jorex.models.reference.planes import ordered_batches, ordered_element

DATA = Path(__file__).parent / "data"


def _check(label, result, reference):
    """Report bitwise parity and allow a few rounding errors per field block."""
    result = np.asarray(result)
    assert result.shape == reference.shape
    assert result.dtype == reference.dtype == np.float64
    assert np.isfinite(result).all() and np.isfinite(reference).all()
    differences = np.count_nonzero(result.view(np.uint64) != reference.view(np.uint64))
    if differences:
        # In the induction equation eta*(j - j_eq) subtracts two almost
        # equal currents. A single ulp of j_eq on CPU can produce a larger
        # relative error in the temperature derivative and the forcing.
        budget = np.full((6,) * result.ndim, 8)
        budget[(0, 5) if result.ndim == 2 else 0] = 1024
        compare_blocks(label, result, reference, k=budget)
    return differences


def test_ordered_element_against_fortran():
    state = load_restart(DATA / "tear_begin.h5")
    e = 267  # Fortran element 268
    data = ordered_inputs(state)
    inputs = {
        key: value[e] if value.shape[:1] == (len(state.vertex),) else value
        for key, value in data.items()
    }
    matrix, rhs = jax.jit(ordered_element)(inputs)
    with np.load(DATA / "tear_circ_199.npz") as ref:
        np.testing.assert_array_equal(state.vertex[e] + 1, ref["vertex"])
        for key, result in (("ELM", matrix), ("RHS", rhs)):
            count = _check(key, result, ref[key])
            print(f"Element 268 {key} bitwise differences={count}/{result.size}")


@pytest.mark.parametrize("tstep, batch_size", [(3000, 0), (0, 1), (-1, 1), (np.inf, 1)])
def test_ordered_batches_invalid_settings(tstep, batch_size):
    state = replace(load_restart(DATA / "tear_begin.h5"), tstep=tstep)
    with pytest.raises(ValueError, match="timestep|batch size"):
        next(ordered_batches(state, batch_size))


def test_reduced_model_rescales_evolution_and_preserves_constraints():
    state = load_restart(DATA / "tear_begin.h5")
    _, a, b = next(ordered_batches(state, 2))
    _, c, d = next(ordered_batches(replace(state, tstep=1500.0), 2))
    # Flux, velocity, density and temperature evolve. The current and
    # vorticity constraints retain their full weight.
    evolving = np.isin((np.arange(288) // 3) % 6, [0, 1, 4, 5])
    assert np.any(b[:, evolving]) and np.any(a[:, ~evolving])
    np.testing.assert_array_equal(d[:, evolving], 0.5 * b[:, evolving])
    np.testing.assert_array_equal(d[:, ~evolving], b[:, ~evolving])
    np.testing.assert_array_equal(c[:, ~evolving], a[:, ~evolving])
    assert np.any(c[:, evolving] != a[:, evolving])


def test_ordered_batches_against_fortran(pytestconfig):
    restart = pytestconfig.getoption("--restart")
    if restart is None or not (restart.parent / "mesh" / "ELM.npy").is_file():
        pytest.skip("requires the full mesh capture beside --restart")
    state = load_restart(restart)
    if state.t_now != 90000 or state.vertex.shape != (476, 4):
        pytest.skip("requires the tear_circ_199 step 30 restart")
    mesh = restart.parent / "mesh"
    np.testing.assert_array_equal(state.vertex + 1, np.load(mesh / "vertex.npy"))
    refs = {key: np.load(mesh / f"{key}.npy", mmap_mode="r") for key in ("ELM", "RHS")}
    n = len(state.vertex)
    assert refs["ELM"].shape == (n, 288, 288)
    assert refs["RHS"].shape == (n, 288)
    differences = dict.fromkeys(refs, 0)
    seen = 0
    for start, matrix, rhs in ordered_batches(state, batch_size=32):
        assert start == seen
        assert len(matrix) == len(rhs) == min(32, n - start)
        for key, batch in (("ELM", matrix), ("RHS", rhs)):
            for e, result in enumerate(np.asarray(batch), start):
                differences[key] += _check(f"{key}[{e + 1}]", result, refs[key][e])
        seen += len(matrix)
    assert seen == n
    for key, count in differences.items():
        print(f"Mesh {key} bitwise differences={count}/{refs[key].size}")
