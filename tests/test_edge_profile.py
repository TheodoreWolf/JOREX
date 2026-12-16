"""Circular Model 710 FF_coef(6), including the F' current table."""

from pathlib import Path

import numpy as np
import pytest

from jorex import cli
from jorex.core.restart import load_restart
from jorex.models.model710 import FullMHD
from jorex.models.reference.kink import CircularProfile, _table, kink_inputs, restart_flux_width

DATA = Path(__file__).parent / "data"
CASE = "kink_circ_710_mpi2"
SCALED = 2.0868578002537954


@pytest.mark.parametrize(
    ("profile", "scale"),
    (
        (CircularProfile.KINK, 1.0),
        (CircularProfile.KINK, SCALED),
        (CircularProfile.TEAR, SCALED),
        (CircularProfile.TEAR, 1e7),
    ),
)
def test_fortran_table(profile, scale):
    values = np.array(_table(profile, scale), dtype="<f8")
    x, f, df = values
    assert values.shape == (3, 300) and np.isfinite(values).all()
    assert x[0] == 0 and x[-1] == 1.5 and np.all(np.diff(x) > 0)
    assert np.all(f > 0) and np.any(df != 0)


@pytest.mark.parametrize(
    ("setting", "error"),
    (("true", TypeError), ('"1.0"', TypeError), ("nan", ValueError), ("inf", ValueError)),
)
def test_bad_coefficient(tmp_path, setting, error):
    path = tmp_path / "test.toml"
    path.write_text(f"ff_coef6 = {setting}\n")
    with pytest.raises(error):
        cli._physics(CASE, path)


def test_current_and_curl_use_same_profile(tmp_path):
    path = tmp_path / "test.toml"
    path.write_text(f"ff_coef6 = {SCALED}\n")
    physics = cli._physics(CASE, path)
    assert physics == FullMHD(ff_coef6=SCALED, two_rank=True)
    assert physics != FullMHD(two_rank=True)
    state = load_restart(DATA / "kink_begin.h5")
    args = {"two_rank": True, "second": True, "rank_one_flux_width": restart_flux_width(state)}
    base, width = kink_inputs(state, **args)
    scaled, new_width = kink_inputs(state, ff_coef6=physics.ff_coef6, **args)
    assert new_width == width
    for key in ("source", "fprime", "grad_f"):
        assert np.isfinite(scaled[key]).all()
        assert np.any(scaled[key] != base[key])
