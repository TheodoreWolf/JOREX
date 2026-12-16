"""Replay the bundled public JOREK equilibria with the pure-JAX solver."""

import gc
from pathlib import Path

import jax
import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.diagnostics.energies import harmonic_energies
from jorex.models.model710 import FullMHD
from jorex.solvers.linear import SolverSession
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"

# Case key -> (model, elements, dt)
CASES = {
    "199_regression": (199, 476, 3000),
    "199_tutorial": (199, 640, 3000),
    "710_kink": (710, 1248, 300),
    "710_tear": (710, 4050, 1000),
}


def start(key):
    state = load_restart(DATA / f"public_{key}.h5")
    model, size, dt = CASES[key]
    assert (state.model, len(state.vertex), state.tstep) == (model, size, dt)
    assert (state.index_now, state.t_now, state.initial_flux_width) == (0, 0, None)
    assert (state.n_tor, state.n_plane, state.n_period) == (3, 4, 1)
    assert np.isfinite(harmonic_energies(state)).all()
    return state


@pytest.mark.parametrize("key", CASES)
def test_public_start(key):
    start(key)


@pytest.fixture
def public_steps(pytestconfig):
    count = pytestconfig.getoption("--public-steps")
    if count is None:
        pytest.skip("Use --public-steps N for the full public meshes")
    if jax.default_backend() != "gpu":
        pytest.fail("The large public replays require a GPU")
    yield count
    jax.clear_caches()
    gc.collect()


@pytest.mark.parametrize("key", CASES)
def test_public_jax(public_steps, key):
    state = start(key)
    physics = None
    if key == "710_kink":
        physics = FullMHD(two_rank=True, linear_run=True, fix_axis_nodes=True)
    elif key == "710_tear":
        physics = FullMHD.tearing(two_rank=True)
    interval = 22 if state.model == 199 else 10
    session = SolverSession(iter_precon=interval)
    for i in range(1, public_steps + 1):
        old = state
        state, info = advance(
            old,
            physics=physics,
            solver_session=session,
            batch_size=32,
            require_positive=True,
        )
        assert (state.index_now, state.t_now) == (i, i * old.tstep)
        assert 0 < info.iterations < 200
        assert info.residual < 1e-8 * info.initial_residual
        assert np.isfinite(harmonic_energies(state)).all()
