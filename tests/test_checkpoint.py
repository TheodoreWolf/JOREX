from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step, write_checkpoint

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def end():
    return load_restart(DATA / "tear_end.h5")


@pytest.mark.parametrize("name", ["tear_end", "kink_linear1"])
def test_first_harmonic_comparison_preserves_phase_and_energy(name):
    path = DATA / (name + ".h5")
    expected = load_restart(path)
    # A 90-degree phase shift preserves energy but has sqrt(2) field error.
    values = expected.values.copy()
    values[:, 1], values[:, 2] = expected.values[:, 2], -expected.values[:, 1]
    rotated = replace(expected, values=values)
    error = compare_step(rotated, expected, atol=1, b1_rtol=2)
    np.testing.assert_allclose(error["b1_relative"], np.sqrt(2), rtol=1e-13)
    with h5py.File(path) as f:
        energy = f["energies"][-1, 0, 1:].sum()
    np.testing.assert_allclose(error["b1_absolute"] ** 2, 2 * energy, rtol=1e-12, atol=0)
    with pytest.raises(AssertionError, match="n=1 magnetic field"):
        compare_step(rotated, expected, atol=1, b1_rtol=0.1)


@pytest.mark.parametrize("name", ["tear_end", "kink_linear1"])
def test_first_harmonic_resolves_subspacing_differences(name):
    state = load_restart(DATA / f"{name}.h5")
    values = state.values.copy()
    index = (32, 1, 1, 0)
    values[index] = 0.0
    base = replace(state, values=values)

    def perturbed(exponent):
        changed = values.copy()
        changed[index] = 2.0**exponent
        return replace(base, values=changed)

    # At this node either change disappears in the interpolated total
    # field. Squaring the smaller one directly would also underflow.
    unit = compare_step(perturbed(0), base, atol=1, b1_rtol=1e100)
    for exponent in (-120, -640):
        actual = perturbed(exponent)
        result = compare_step(actual, base, b1_rtol=1)
        for key in ("b1_absolute", "b1_relative"):
            expected = np.ldexp(unit[key], exponent)
            assert expected > 0
            np.testing.assert_allclose(result[key], expected, rtol=2e-15, atol=0)
        with pytest.raises(AssertionError, match="n=1 magnetic field"):
            compare_step(actual, base, b1_rtol=0)


def test_zero_harmonic_reference(end):
    values = end.values.copy()
    values[:, 1:] = 0
    zero = replace(end, values=values)
    assert compare_step(zero, zero, b1_rtol=0)["b1_relative"] == 0
    with pytest.raises(AssertionError, match="relative error inf"):
        compare_step(end, zero, atol=1, b1_rtol=1)
    with pytest.raises(ValueError, match="b1_rtol"):
        compare_step(end, end, b1_rtol=np.nan)


@pytest.mark.parametrize("case", ["begin", "end"])
def test_checkpoint_round_trip(tmp_path, case):
    source = DATA / f"tear_{case}.h5"
    state = load_restart(source)
    path = tmp_path / "step.h5"
    write_checkpoint(path, state)
    with h5py.File(path) as saved, h5py.File(source) as original:
        assert set(saved) < set(original)
        for name in saved:
            np.testing.assert_array_equal(saved[name][()], original[name][()], err_msg=name)
    with pytest.raises(FileExistsError):
        write_checkpoint(path, state)
    assert compare_step(load_restart(path), state, atol=0) == {"values": 0.0, "deltas": 0.0}


@pytest.mark.parametrize("name", ["values", "deltas"])
def test_single_entry_error(end, name):
    data = getattr(end, name).copy()
    data[17, 2, 1, 5] += 2.0**-36
    perturbed = replace(end, **{name: data})
    with pytest.raises(
        AssertionError,
        match=rf"{name} max_abs=.*index_now=31, t_now=93000, node=17, harmonic=2, degree=1, field=T",
    ):
        compare_step(perturbed, end)
    diff = abs(data[17, 2, 1, 5] - getattr(end, name)[17, 2, 1, 5])
    expected = {"values": 0.0, "deltas": 0.0}
    expected[name] = diff
    assert compare_step(perturbed, end, atol=diff) == expected


@pytest.mark.parametrize("name", ["t_now", "tstep", "index_now", "n_plane", "n_period"])
def test_metadata_requires_exact_match(end, name):
    value = getattr(end, name)
    changed = np.nextafter(value, np.inf) if isinstance(value, float) else value + 1
    with pytest.raises(ValueError, match=name):
        compare_step(replace(end, **{name: changed}), end, atol=1)


@pytest.mark.parametrize("name", ["vertex", "index", "boundary", "x", "size"])
def test_mesh_requires_exact_match(end, name):
    data = getattr(end, name).copy()
    if data.dtype == np.float64:
        data.flat[0] = np.nextafter(data.flat[0], np.inf)
    else:
        data.flat[0] += 1
    with pytest.raises(ValueError, match=name):
        compare_step(replace(end, **{name: data}), end, atol=1)


@pytest.mark.parametrize(
    "name, bad",
    [
        ("deltas", lambda a: a[:-1]),
        ("values", lambda a: a.astype(np.float32)),
        ("size", lambda a: np.full_like(a, np.nan)),
        ("deltas", lambda a: np.full_like(a, np.inf)),
        ("t_now", lambda a: np.float32(a)),
    ],
)
def test_invalid_state_rejected_before_writing(tmp_path, end, name, bad):
    state = replace(end, **{name: bad(getattr(end, name))})
    with pytest.raises(ValueError, match=name):
        compare_step(end, state)
    path = tmp_path / "bad.h5"
    with pytest.raises(ValueError, match=name):
        write_checkpoint(path, state)
    assert not path.exists()


@pytest.mark.parametrize("atol", [-1, np.inf, np.nan])
def test_invalid_tolerance(end, atol):
    with pytest.raises(ValueError, match="atol"):
        compare_step(end, end, atol)
