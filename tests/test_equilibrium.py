from pathlib import Path

import numpy as np
import pytest

from jorex.core.flux import fixed_boundary_fluxes
from jorex.core.restart import Restart, load_restart


@pytest.fixture
def quadratic_flux(synthetic_element):
    values, deltas, x, size, _ = synthetic_element
    values = values.copy()
    # psi = -1/2 + (s - 1/4)^2 + 2(t - 5/8)^2. Leave nonaxisymmetric
    # harmonics populated so using the first toroidal plane would fail.
    s = np.array([0, 1, 1, 0]) - 0.25
    t = np.array([0, 0, 1, 1]) - 0.625
    values[:, 0, :, 0] = np.column_stack((-0.5 + s**2 + 2 * t**2, 2 * s, 4 * t, np.zeros(4)))
    return Restart(
        values=values,
        deltas=deltas,
        x=x,
        size=size[None],
        vertex=np.arange(4)[None],
        boundary=np.array([0, 2, 2, 0]),
        index=np.arange(16).reshape(4, 4),
        index_now=0,
        n_tor=3,
        n_plane=4,
        n_period=1,
        t_now=0,
        tstep=3000,
    )


def test_interior_axis_and_edge_extremum(quadratic_flux):
    # Neither the axis nor the minimum along the s=1 edge is a vertex.
    np.testing.assert_allclose(
        fixed_boundary_fluxes(quadratic_flux), [-0.5, 0.0625], atol=1e-15, rtol=0
    )


def test_rejects_missing_limiter(quadratic_flux):
    quadratic_flux.boundary[:] = 0
    with pytest.raises(ValueError, match="boundary"):
        fixed_boundary_fluxes(quadratic_flux)


def test_rejects_flat_flux(quadratic_flux):
    quadratic_flux.values[:] = 0
    with pytest.raises(ValueError, match="magnetic axis"):
        fixed_boundary_fluxes(quadratic_flux)


def test_restart_fluxes_against_fortran(pytestconfig):
    path = pytestconfig.getoption("--restart")
    if path is None:
        pytest.skip("pass the tear_circ_199 step 30 restart to check the assembly fluxes")
    state = load_restart(path)
    with np.load(Path(__file__).parent / "data" / "tear_circ_199.npz") as ref:
        # The general --restart option also accepts runs from other time steps.
        if state.t_now != 90000 or state.vertex.shape != (476, 4):
            pytest.skip("the captured fluxes correspond to the tear_circ_199 step 30 mesh")
        expected = np.array([ref["psi_axis"], ref["psi_bnd"]])
    np.testing.assert_allclose(
        fixed_boundary_fluxes(state), expected, rtol=8 * np.finfo(float).eps, atol=0
    )
