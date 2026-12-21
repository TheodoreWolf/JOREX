"""Round-trip and diagnose the same-width layouts produced by both modular models."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex import FieldLayout, compare_trajectory, load_restart, write_checkpoint

DATA = Path(__file__).parent / "data/trajectories"


@pytest.mark.parametrize(
    "model,split,neutral,impure",
    list(product((600, 750), (False, True), (False, True), (False, True))),
)
def test_all_layouts(model, split, neutral, impure, tmp_path):
    case = {
        (600, False): "transport_600",
        (600, True): "species_600",
        (750, False): "single_750",
        (750, True): "exchange_750",
    }[model, split]
    base = load_restart(DATA / case / "initial.h5")
    assert base.layout.two_temperature is split and not base.neutrals
    layout = FieldLayout.for_model(
        model, two_temperature=split, neutrals=neutral, impurities=impure
    )
    coeff, history = (np.zeros((*base.values.shape[:-1], layout.n_fields)) for _ in (0, 1))
    n = base.layout.n_fields
    coeff[..., :n] = base.values
    history[..., :n] = base.deltas
    if neutral:
        coeff[..., layout.rhon] = 0.08 * base.values[..., layout.rho]
        history[..., layout.rhon] = coeff[..., layout.rhon] * 0.03
    if impure:
        coeff[..., layout.rhoimp] = 0.004 * base.values[..., layout.rho]
        history[..., layout.rhoimp] = coeff[..., layout.rhoimp] * (-0.012)
    state = replace(base, values=coeff, deltas=history, neutrals=neutral, impurities=impure)
    assert state.layout == layout
    path = tmp_path / "compact.h5"
    write_checkpoint(path, state)
    restored = load_restart(path)
    assert restored.layout == layout
    np.testing.assert_array_equal(restored.values, state.values)
    np.testing.assert_array_equal(restored.deltas, state.deltas)
    with pytest.raises(ValueError, match="Impurity layout"):
        load_restart(path, impurities=not impure)
    with h5py.File(path, "r+") as f:
        for key in ("jorex_impurities", "jorex_neutrals"):
            if key in f.attrs:
                del f.attrs[key]
    assert load_restart(path, impurities=impure, neutrals=neutral).layout == layout
    if impure:
        perturbed = replace(state, values=state.values.copy())
        perturbed.values[..., layout.rhoimp] *= 1.103
        if neutral:
            perturbed.values[..., layout.rhon] *= 0.968
        comparison = compare_trajectory([perturbed], [state])
        errors = comparison.errors()
        assert errors["impurity_density"] == pytest.approx(0.103)
        assert errors["density"] == 0.0
        if neutral:
            assert errors["neutral_density"] == pytest.approx(0.032)
        with pytest.raises(AssertionError, match="impurity_density"):
            comparison.assert_matches(0.1)
