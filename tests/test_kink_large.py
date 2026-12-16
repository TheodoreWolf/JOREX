"""Optional 580-element replay of the upstream circular kink mesh."""

import os
from pathlib import Path

import pytest

from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD
from jorex.stepping.timestep import advance


def test_large_kink_step():
    directory = os.environ.get("JOREX_KINK_LARGE_DIR")
    if not directory:
        pytest.skip("set JOREX_KINK_LARGE_DIR to the directory containing kink21.h5 and kink22.h5")
    data = Path(directory)
    start = load_restart(data / "kink21.h5")
    assert (start.model, start.index_now, len(start.vertex)) == (710, 21, 580)
    updated, solve = advance(
        start, physics=FullMHD(two_rank=True), batch_size=8, gmres_restart=200, max_iter=600
    )
    assert 0 <= solve.residual < 1e-8 * solve.initial_residual
    # Use the upstream kink_circ_710 tolerance for this larger system.
    errors = compare_step(updated, load_restart(data / "kink22.h5"), atol=1e-7)
    print(f"580-element step 22 ({solve.iterations} GMRES iterations) max_abs={errors}")
