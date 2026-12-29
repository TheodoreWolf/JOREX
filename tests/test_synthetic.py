"""Signed synthetic measurements and JOREK postprocessing controls."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import Restart, load_namelist, load_restart, rectangular_mesh
from jorex.core.ordered_inputs import _basis
from jorex.diagnostics.synthetic import synthetic_chord, thomson_profiles
from jorex.physics.two_temperature import _CHARGE, _MU_ZERO

DATA = Path(__file__).parent / "data" / "trajectories"


def _annulus():
    mesh = rectangular_mesh(4, 5, 1.0, 2.0, -1.0, 1.0)
    values = np.zeros((len(mesh.x), 3, 4, 6))
    values[:, 0, :, 0] = mesh.x[:, :, 1]  # B_R = 1/R
    values[:, 0, 0, 4:] = [2, 0.25]
    values[:, 2, 0, 4] = 0.5
    return Restart(
        **vars(mesh),
        values=values,
        deltas=np.zeros_like(values),
        index_now=0,
        t_now=0.0,
        tstep=1.0,
        n_tor=3,
        n_period=1,
        n_plane=4,
    )


def test_two_passes_and_vacuum():
    state = _annulus()
    ray = ((3, 0.15, 0), (3, 0.15, np.pi))
    signal = synthetic_chord(state, *ray, central_density=1.5, f0=2, emissivity=lambda _: 8 * np.pi)
    assert signal.length == pytest.approx(2, abs=1e-12)
    assert signal.line_density == pytest.approx(6e20)
    assert abs(signal.magnetic_integral) < 1e7
    assert signal.brightness == pytest.approx(4)
    assert signal.rotation is None
    outside = synthetic_chord(state, (1, 2, 0), (2, 2, 0), central_density=1, f0=2)
    assert outside.length == outside.line_density == 0


def test_oblique_ray_refinement_and_reversal():
    state = _annulus()
    ray = ((0.5, -0.6, np.pi / 2), (2.5, 0.9, np.pi / 2))
    opts = {"central_density": 1.0, "f0": 3, "wavelength": 1e-4}
    low = synthetic_chord(state, *ray, order=2, **opts)
    high = synthetic_chord(state, *ray, **opts)
    reverse = synthetic_chord(state, *reversed(ray), **opts)
    assert high.length == pytest.approx(1.25, abs=1e-11)
    assert high.line_density == pytest.approx(2.5e20 * 1.25)
    expected = 2.5e20 * np.log(2)
    assert abs(low.magnetic_integral - expected) > 1e-9 * expected
    assert high.magnetic_integral == pytest.approx(expected, rel=1e-12)
    assert high.rotation == pytest.approx(2.631e-13 * 1e-8 * expected, rel=5e-4)
    assert high.rotation == pytest.approx(-reverse.rotation)
    assert high.line_density == pytest.approx(reverse.line_density)
    with pytest.raises(ValueError, match="distinct"):
        synthetic_chord(state, ray[0], ray[0], **opts)
    with pytest.raises(ValueError, match="emissivity"):
        synthetic_chord(state, *ray, emissivity=lambda _: -5, **opts)


def test_toroidal_chord_and_sine_mode_control():
    state = _annulus()
    # Straight line x=1.2, -0.9 <= y <= 0.9, in the plane Z=0.
    alpha = np.arctan2(0.9, 1.2)
    ray = ((1.5, 0, -alpha), (1.5, 0, alpha))
    opts = {"central_density": 1.0, "f0": 2, "order": 16}
    signal = synthetic_chord(state, *ray, **opts)
    assert signal.length == pytest.approx(1.8)
    # Integral of rho along the ray has no odd part. The radial field
    # contributes an even product with the sine perturbation.
    assert signal.line_density == pytest.approx(3.6e20)
    expected = 8 * alpha + np.arcsinh(0.9 / 1.2) - 0.9 / 1.5
    assert signal.magnetic_integral / 1e20 == pytest.approx(expected, rel=1e-10)
    state.values[:, 2, 0, 4] = 0
    off = synthetic_chord(state, *ray, **opts)
    assert off.magnetic_integral / 1e20 == pytest.approx(8 * alpha, rel=1e-10)


@pytest.mark.parametrize("case", ["wave_303", "exchange_401"])
def test_thomson_matches_jorek_postprocessor(case):
    directory = DATA / case
    initial = load_restart(directory / "initial.h5")
    f0 = load_namelist(directory / "input", initial).physics.f0
    with np.load(directory / "reference.npz") as ref:
        state = replace(
            initial, values=ref["values"][-1] if "values" in ref else ref["final_values"]
        )
    with np.load(directory / "postprocess.npz") as ref:
        # Each element centre has a unique inverse even on a polar mesh.
        # Invert at the true centres. Rounding the VTK locations to single
        # precision before inversion moves the samples along the gradients.
        basis = _basis(np.array([0.5]), np.array([0.5]))[0, 0]
        geom = (state.x[state.vertex] * state.size[..., None]).reshape(-1, 16, 2)
        points = basis @ geom
        np.testing.assert_allclose(points, ref["points"][4::9, :2], atol=1e-6)
        phi = 2 * np.pi / (state.n_plane * state.n_period)
        ne, te = thomson_profiles(
            state, np.column_stack([points, np.full(len(points), phi)]), central_density=1.2, f0=f0
        )
        raw = ref["T_e"] if state.layout.two_temperature else ref["T"] / 2
        # JOREK writes the sampled VTK fields in single precision. Compare
        # relative L2 error as in the independent field-line replay.
        for measured, original in (
            (ne / 1.2e20, ref["rho"][4::9]),
            (te * (_CHARGE * _MU_ZERO * 1.2e20), raw[4::9]),
        ):
            assert np.linalg.norm(measured - original) < 1e-7 * np.linalg.norm(original)


@pytest.mark.parametrize("slope", [1e-15, 1e-10, -1e-7, 1e-4, 0.04])
def test_almost_horizontal_chord(slope):
    signal = synthetic_chord(
        _annulus(), (0.2, 0.11, 0), (2.6, 0.11 + 2.4 * slope, 0), central_density=1, f0=2
    )
    assert signal.length == pytest.approx(np.hypot(1, slope), abs=1e-11)
