"""Independent Model 600 rollouts against the pinned JOREK element driver."""

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from jorex.core.flux import _profile_geometry
from jorex.models.model199 import _reduced_current_source
from jorex.setup.initialization import _Elements
from tools.capture_diverted import CASES, DATA, configure, initial, replay, summarize


@pytest.fixture(scope="module")
def state():
    with pytest.warns(RuntimeWarning, match="do not balance"):
        return initial()


@pytest.fixture(scope="module")
def reference():
    with np.load(DATA / "reference.npz") as archive:
        return dict(archive)


@pytest.fixture(scope="module")
def history(state, tmp_path_factory):
    @cache
    def solve(name):
        run = configure(tmp_path_factory.mktemp(name), state, name)
        delta = replay(state, run)
        return delta, summarize(state, delta)

    return solve


def test_drive_and_cold_branches(tmp_path, state):
    # At s=1 the pressure-gradient term is 1.32 inside and half
    # that on the null. The -0.66 FF' offset persists in private flux.
    physics = configure(tmp_path, state, "full").physics
    drive = _reduced_current_source(
        10.0,
        np.zeros(3),
        -0.1,
        0.0,
        physics,
        z=np.array([-4.0, -1.5, 1.5]),
        saddles=np.array([[1.0, -1.5, 1.0], [1.0, 1.5, 0.0]]),
    )
    np.testing.assert_allclose(drive, [-0.66, 0.0, 0.66], atol=1e-14)
    fe = _Elements(state)
    coeff = np.empty((state.index.max() + 1, 2))
    coeff[state.index] = state.values[:, 0, :, 4:6]
    cold = (fe.value @ coeff) < [0.994, 0.00108]
    np.testing.assert_array_equal(cold.sum(axis=0), [152, 180])


def test_field_increments_and_moving_nulls(state, history, reference):
    delta, _ = history("full")
    ref = reference["delta"]
    assert delta.shape == ref.shape == (4, 275, 7)
    for actual, expected in [(delta, ref), (delta.cumsum(axis=0), ref.cumsum(axis=0))]:
        error = np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
        np.testing.assert_array_less(error, 2e-6)

    # Geometry used at the start of each solve. The polar sectors admit
    # several near-axis roots. Both saddle positions and fluxes move.
    for inc, expected in zip(delta, reference["geometry"], strict=True):
        axis, boundary, saddles = _profile_geometry(state)
        np.testing.assert_array_equal(saddles[:, 2], 1)
        assert abs(axis - expected[0]) < 1e-7
        psi = axis + saddles[:, 0] * (boundary - axis)
        np.testing.assert_allclose(psi, expected[1:3], rtol=0, atol=2e-13)
        np.testing.assert_allclose(saddles[:, 1], expected[3:], rtol=0, atol=2e-10)
        state = replace(state, values=state.values + inc[state.index][:, None])


@pytest.mark.parametrize("name", CASES)
def test_diverted_histories(name, history, reference):
    _, fields = history(name)
    np.testing.assert_allclose(fields["norms"], reference[f"{name}_norms"], rtol=2e-6)
    for key in ("targets", "means", "fluxes"):
        expected = reference[f"{name}_{key}"]
        # Normalize each field separately, including nearly cancelling means.
        scale = np.maximum(abs(expected).max(axis=(0, 1)), 1e-13)
        np.testing.assert_array_less(abs(fields[key] - expected) / scale, 1e-5)


def test_signed_control_responses(history, reference):
    def response(control, key, locations, fields, enabled="full"):
        expected = reference[f"{enabled}_{key}"] - reference[f"{control}_{key}"]
        actual = history(enabled)[1][key] - history(control)[1][key]
        change = actual[:, locations, fields]
        np.testing.assert_allclose(change, expected[:, locations, fields], rtol=1e-5, atol=0)
        return change

    plates = slice(None)
    private = slice(2, 4)
    # Plate order is lower inner/outer, then upper inner/outer.
    velocity = history("full")[1]["targets"][:, :, 2]
    assert np.all(velocity * [-1, 1, 1, -1] > 0)
    assert np.all(abs(history("fixed")[1]["targets"]) < 1e-16)
    assert np.all(abs(history("fixed")[1]["fluxes"]) < 1e-20)
    assert np.all(response("fixed", "fluxes", plates, slice(None)) > 0)
    assert np.all(response("no_heat", "targets", plates, 1) < 0)
    assert np.all(response("no_reflection", "targets", plates, 0) > 0)
    assert np.all(response("zero_angle", "targets", plates, 0) < 0)
    assert np.all(response("no_smoothing", "targets", plates, 2) / velocity < -4)

    cold = response("no_cold", "targets", plates, slice(0, 2))
    assert np.all(cold[:, :, 0] * [1, -1, 1, -1] > 0)
    assert np.all(cold[:, :, 1] < 0)
    assert np.all(response("flat", "means", private, slice(4, 6)) < 0)
    sources = response("no_sources", "means", private, slice(4, 6))
    assert np.all(sources > 0)
    assert np.all(sources[:, 1] > 3 * sources[:, 0])  # lower-only source reflection
    assert np.all(response("vertical_only", "means", 1, 0) > 0)  # SOL
    assert np.all(response("open_current", "means", private, 0, enabled="vertical_only") < 0)
