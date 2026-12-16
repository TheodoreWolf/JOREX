"""Compare modal energies with the diagnostics from unmodified Fortran runs."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.diagnostics.energies import harmonic_energies

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    "name",
    ["tear_end", "tear_step33", "kink_linear1", "kink_step23", "kink_transport", "tear710_step1"],
)
def test_fortran_energies(name):
    path = DATA / (name + ".h5")
    state = load_restart(path)
    with h5py.File(path) as f:
        assert f["xtime"][-1] == state.t_now
        expected = f["energies"][-1]
    result = harmonic_energies(state)
    assert result.shape == (2, 3) and result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=2e-12, atol=0.0)


def test_harmonic_energy_symmetries():
    state = load_restart(DATA / "tear710_step1.h5")
    baseline = harmonic_energies(state)
    assert (baseline > 0).all()
    values = state.values.copy()
    values[:, 1] = state.values[:, 2]
    values[:, 2] = -state.values[:, 1]
    turned = harmonic_energies(replace(state, values=values))
    np.testing.assert_array_equal(turned, baseline[:, [0, 2, 1]])
    values[:, 1:] = 0
    mean = harmonic_energies(replace(state, values=values))
    np.testing.assert_array_equal(mean[:, 0], baseline[:, 0])
    np.testing.assert_array_equal(mean[:, 1:], 0.0)


def test_harmonic_energies_require_supported_geometry():
    state = load_restart(DATA / "tear710_step1.h5")
    with pytest.raises(ValueError, match="n_period"):
        harmonic_energies(replace(state, n_period=0))
    with pytest.raises(ValueError, match="Fprof_eq"):
        harmonic_energies(replace(state, fprof_eq=None))
    with pytest.raises(ValueError, match="Jacobians"):
        harmonic_energies(replace(state, x=-state.x))
    values = state.values.copy()
    values[0, 0, 0, 3] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        harmonic_energies(replace(state, values=values))
