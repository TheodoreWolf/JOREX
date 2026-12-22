"""Static STARWALL coupling, PF controls and a fresh Model 199 evolution."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import (
    EquilibriumProfiles,
    FluxProfile,
    ReducedMHD,
    harmonic_energies,
    polar_mesh,
    rectangular_mesh,
    solve_equilibrium,
    volume_integrals,
)
from jorex.io.starwall import read_starwall
from jorex.stepping.free_boundary import CurrentFeedback, initialize_free_boundary
from jorex.stepping.vacuum import FreeBoundary

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def reference():
    with np.load(DATA / "free_equilibrium_199/reference.npz") as ref:
        yield ref


@pytest.fixture(scope="module")
def drive():
    response = read_starwall(DATA / "vacuum_199/starwall-response.dat")
    return FreeBoundary(response, [0, 4], [[20000, -10000], [32000, -10000]])


@pytest.fixture(scope="module")
def mesh():
    return polar_mesh(9, 8, 10.0, 0.0, 1.0)


@pytest.fixture(scope="module")
def physics():
    shape = (-1.2, 0.0, 0.0, 0.05, 0.8)
    profiles = EquilibriumProfiles(
        10.0,
        FluxProfile(1.0, 0.1, shape),
        FluxProfile(1e-6, 1e-8, shape),
        FluxProfile(1.173, 0.0, shape, (1.0, 10.0, 1.0, False)),
    )
    return ReducedMHD(equilibrium=profiles, theta=1.0, zeta=0.5)


def _start(mesh, physics, drive, **kwargs):
    return initialize_free_boundary(
        mesh, physics, drive, tstep=2.0, n_tor=5, n_plane=8, tolerance=1e-11, **kwargs
    )


@pytest.fixture(scope="module")
def powered(mesh, physics, drive):
    return _start(mesh, physics, drive)


def _relative(actual, expected, tol):
    assert np.linalg.norm(actual - expected) <= tol * np.linalg.norm(expected)


def test_equilibrium_and_controls(mesh, physics, drive, powered, reference):
    off = _start(mesh, physics, replace(drive, pf_currents=np.zeros((2, 2))))
    feedback = _start(
        mesh, physics, drive, feedback=CurrentFeedback(130000.0, 0.5, 0.1, 4), relaxation=0.15
    )
    np.testing.assert_allclose(mesh.x, reference["x"], atol=1e-13, rtol=0)
    for name, result in (("on", powered), ("off", off), ("feedback", feedback)):
        eq, state = result.equilibrium, result.state
        plasma = state.plasma
        assert eq.relative_residual < 1e-11 and eq.iterations > 1
        assert result.integrated_current == pytest.approx(reference[name + "_current"], rel=1e-9)
        assert result.current_factor == pytest.approx(
            reference[name + "_current_FB_fact"][0], rel=1e-9
        )
        assert eq.width == pytest.approx(reference[name + "_width"], rel=1e-9)
        np.testing.assert_allclose(state.wall_curr, reference[name + "_wall_curr"], atol=1e-15)
        np.testing.assert_allclose(
            drive.response.wall_to_pf @ state.wall_curr,
            4e-7 * np.pi * reference[name + "_I_coils"],
            atol=1e-15,
            rtol=1e-13,
        )
        np.testing.assert_array_equal(state.dwall_curr, 0)
        np.testing.assert_array_equal(state.old_dpsibnd_vec, 0)
        for k in range(6):
            _relative(plasma.values[:, 0, :, k], reference[name + "_mean"][..., k], 1e-9)
        totals = volume_integrals(plasma, f0=physics.f0)
        np.testing.assert_allclose(
            [totals["R_axis_t"], totals["Z_axis_t"]], reference[name + "_axis"], rtol=0, atol=2e-9
        )
        # The limiter contact is strictly inside one cubic edge.
        assert eq.boundary_flux < eq.psi[mesh.boundary != 0, 0].min() - 1e-7
        assert totals["psi_bnd_t"] == pytest.approx(eq.boundary_flux, abs=1e-12)
    delta = powered.state.plasma.values[:, 0] - off.state.plasma.values[:, 0]
    expected = reference["on_mean"] - reference["off_mean"]
    for k in (0, 2, 4, 5):
        _relative(delta[..., k], expected[..., k], 2e-8)
    assert powered.integrated_current < off.integrated_current - 900
    assert feedback.integrated_current == pytest.approx(130000.0, rel=1e-10)
    assert feedback.current_factor > 1.4
    assert feedback.physics.equilibrium is feedback.equilibrium.profiles
    assert feedback.physics.t_0 == physics.t_0 * feedback.current_factor
    assert feedback.physics.t_1 == physics.t_1 * feedback.current_factor
    assert feedback.physics.ff_coef == physics.ff_coef * feedback.current_factor
    assert feedback.physics.t_slope == physics.equilibrium.temperature.coefficients[0]
    assert physics.equilibrium.ffprime.core == 1.173


def test_continuation_from_equilibrium(powered, drive, reference):
    state = powered.state
    plasma = state.plasma
    for k in (1, 3):
        for slot in range(1, plasma.n_tor):
            _relative(plasma.values[:, slot, :, k], reference["seed"][..., k], 1e-8)
    _relative(plasma.deltas[:, -1, :, 1], reference["last_u_delta"], 1e-8)
    np.testing.assert_array_equal(plasma.deltas[:, :-1], 0)
    for i in range(3):
        old = state.plasma
        np.testing.assert_allclose(drive.currents_at(old.t_now), reference["I_coils"][i])
        state = drive.advance(state, physics=powered.physics)
        new = state.plasma
        assert new.index_now == i + 1 and new.t_now == reference["xtime"][i]
        for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec"):
            _relative(getattr(state, key), reference[key][i], 1e-8)
        _relative(
            drive.response.wall_to_pf @ state.wall_curr, reference["pf_coil_curr"][:, i], 1e-9
        )
        trace = new.values[new.boundary != 0, :3][:, :, [0, 2]][..., [0, 2]]
        for k in range(2):
            for slot in range(3):
                _relative(trace[:, slot, :, k], reference["boundary"][i, :, slot, :, k], 1e-7)
        np.testing.assert_allclose(
            harmonic_energies(new), reference["energies"][i], rtol=1e-6, atol=1e-21
        )
        totals = volume_integrals(new, f0=powered.physics.f0, flux_state=old)
        for key in ("psi_axis_t", "psi_bnd_t", "R_bnd_t", "Z_bnd_t", "Ip_tot_t", "Wmag_tot_t"):
            assert totals[key] == pytest.approx(reference[key][i], rel=1e-8)
    assert np.linalg.norm(state.wall_curr - powered.state.wall_curr) > 1e-3


def test_mean_only_response_and_fixed_boundary(mesh, physics, drive, powered):
    # Drop all harmonics except the mean and eliminate transient induction.
    sr = drive.response
    mean = np.arange(len(sr.ee)).reshape(sr.n_bnd, -1, 2)[:, 0].ravel()
    response = replace(
        sr,
        i_tor=(1,),
        ee=sr.ee[np.ix_(mean, mean)],
        ey=sr.ey[mean],
        ye=np.zeros_like(sr.ye[:, mean]),
        eta_thin_w=0.0,
    )
    # Interpolate the startup current, vary the gauge used during iteration,
    # and reverse node storage without changing the order of first encounter.
    other = replace(
        drive, response=response, times=[-1, 1], pf_currents=[[8000, -10000], [32000, -10000]]
    )
    shuffled = replace(
        mesh,
        x=mesh.x[::-1],
        vertex=len(mesh.x) - 1 - mesh.vertex,
        index=mesh.index[::-1],
        boundary=mesh.boundary[::-1],
    )
    result = initialize_free_boundary(
        shuffled,
        physics,
        other,
        tstep=5.0,
        n_tor=1,
        psi_offset=0.015,
    )
    _relative(result.equilibrium.psi[::-1], powered.equilibrium.psi, 1e-8)
    np.testing.assert_array_equal(result.state.wall_curr, powered.state.wall_curr)
    fixed = solve_equilibrium(mesh, physics.equilibrium)
    boundary = mesh.boundary != 0
    np.testing.assert_array_equal(fixed.psi[boundary][:, [0, 2]], 0)
    assert np.ptp(powered.equilibrium.psi[boundary, 0]) > 0.005
    assert np.linalg.norm(powered.equilibrium.psi[boundary, 2]) > 1e-3
    assert np.linalg.norm((powered.equilibrium.psi - fixed.psi)[~boundary, 0]) > 0.1


def test_invalid_or_unconverged(mesh, physics, drive):
    with pytest.raises(ValueError, match="timestep"):
        initialize_free_boundary(mesh, physics, drive, tstep=True)
    with pytest.raises(ValueError, match="psi_offset"):
        _start(mesh, physics, drive, psi_offset=np.inf)
    with pytest.raises(ValueError, match="single-temperature"):
        _start(mesh, ReducedMHD(), drive)
    with pytest.raises(ValueError, match="evolving mean"):
        _start(mesh, replace(physics, linear_run=True), drive)
    with pytest.raises(ValueError, match="interval"):
        CurrentFeedback(1e5, interval=0)
    with pytest.raises(ValueError, match="target"):
        CurrentFeedback(-1e5)
    with pytest.raises(ValueError, match="corners"):
        _start(rectangular_mesh(5, 5, 9, 11, -1, 1), physics, drive)
    with pytest.raises(ValueError, match="STARWALL n_bnd"):
        _start(polar_mesh(9, 10, 10.0, 0.0, 1.0), physics, drive)
    with pytest.raises(ValueError, match="outside"):
        _start(mesh, physics, replace(drive, times=[1, 5]))
    with pytest.raises(ValueError, match="undetermined"):
        singular = replace(drive.response, ee=np.zeros_like(drive.response.ee))
        _start(mesh, physics, replace(drive, response=singular))
    with pytest.raises(RuntimeError, match="Free-boundary Grad-Shafranov failed"):
        _start(mesh, physics, drive, max_iterations=1)
