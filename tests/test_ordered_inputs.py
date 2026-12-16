"""Checks for the strict host inputs to the circular tearing step."""

from pathlib import Path

import numpy as np
import pytest

from jorex.core.ordered_inputs import ordered_inputs
from jorex.core.restart import Restart, load_restart
from jorex.physics.transport import transport

REFERENCE = Path(__file__).parent / "data" / "tear_circ_199.npz"


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype == np.float64
    np.testing.assert_array_equal(
        actual.view(np.uint64), expected.reshape(actual.shape).view(np.uint64)
    )


def _compare_input(name, actual, expected):
    # Transcendentals and fused multiply-adds differ slightly between
    # libm, XLA CPU and CUDA. Keep the interpolation checks exact.
    if name in ("current_source", "eta_T", "visco_T", "deta_dT", "dvisco_dT"):
        assert actual.dtype == expected.dtype == np.float64
        np.testing.assert_array_max_ulp(actual, expected.reshape(actual.shape), maxulp=8)
    else:
        _assert_bits(actual, expected)


def test_circular_point_data():
    # Keep the five non-flux fields of the captured element. Give it a
    # quadratic psi with a known axis and limiter so it can stand alone.
    with np.load(REFERENCE) as ref:
        x, size, values, deltas = (ref[k] for k in ("x", "size", "values", "deltas"))
        expected = ref["eq_g"]
    s = np.array([0, 1, 1, 0]) - 0.25
    t = np.array([0, 0, 1, 1]) - 0.625
    values[..., 0] = 0
    values[:, 0, 0, 0] = -0.5 + s**2 + 2 * t**2
    values[:, 0, 1, 0] = 2 * s / (3 * np.abs(size[:, 1]))
    values[:, 0, 2, 0] = 4 * t / (3 * np.abs(size[:, 2]))
    values[:, 1, 0, 0] = 0.125
    state = Restart(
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
    data = ordered_inputs(state)
    np.testing.assert_allclose(
        [data["psi_axis"], data["psi_bnd"]], [-0.5, 0.0625], atol=1e-15, rtol=0
    )
    _assert_bits(data["eq_g"][0, ..., 1:], expected[..., 1:])
    # A perturbation proportional to cos(phi) differentiates to -sin(phi).
    expected_dp = np.broadcast_to([0, -0.125, 0, 0.125], (1, 16, 4))
    np.testing.assert_allclose(data["eq_p"][..., 0], expected_dp, atol=1e-15, rtol=0)
    coeff = transport(expected[..., 5])
    for name in ("eta_T", "visco_T", "deta_dT", "dvisco_dT"):
        np.testing.assert_allclose(
            data[name][0], np.asarray(getattr(coeff, name)).reshape(16, 4), rtol=2e-15, atol=0
        )


def test_ordered_inputs_against_fortran(pytestconfig):
    path = pytestconfig.getoption("--restart")
    if path is None:
        pytest.skip("pass --restart with the tear_circ_199 step 30 restart")
    state = load_restart(path)
    if state.t_now != 90000 or state.vertex.shape != (476, 4):
        pytest.skip("the captured inputs correspond to the tear_circ_199 step 30 mesh")
    data = ordered_inputs(state)
    with np.load(REFERENCE) as ref:
        np.testing.assert_array_equal(state.vertex[267] + 1, ref["vertex"])
        for name in ("psi_axis", "psi_bnd"):
            _assert_bits(data[name], ref[name])
        for name in ("eq_g", "current_source"):
            _compare_input(name, data[name][267], ref[name])
            mesh_capture = path.parent / "mesh" / f"{name}.npy"
            if mesh_capture.exists():
                _compare_input(name, data[name], np.load(mesh_capture))

    # A diagnostic capture can include the unprojected Fortran intermediates.
    capture = path.parent / "element199.npz"
    if capture.exists():
        with np.load(capture) as ref:
            for name in ("HZ", "HZ_p"):
                _assert_bits(data[name], ref[name])
            for name in (
                "x_g",
                "x_s",
                "x_t",
                "y_g",
                "y_s",
                "y_t",
                "eq_s",
                "eq_t",
                "eq_p",
                "eta_T",
                "deta_dT",
                "visco_T",
                "dvisco_dT",
            ):
                _compare_input(name, data[name][267], ref[name])
            _assert_bits(data["xjac"][267], ref["xjac"][..., 0])
