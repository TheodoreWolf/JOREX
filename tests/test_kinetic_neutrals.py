"""Model 600 charge-exchange trajectories, projection and coupled timesteps."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import (
    Restart,
    TwoTemperature,
    load_namelist,
    load_restart,
    polar_mesh,
    read_ccd,
    rectangular_mesh,
    sample_fields,
)
from jorex.core.refinement import bezier_space
from jorex.diagnostics.integrals import _samples
from jorex.physics.kinetic_neutrals import NeutralParticles, evolve_neutrals
from jorex.physics.two_temperature import _AMU, _CHARGE, _MU_ZERO
from jorex.stepping.neutrals import (
    advance_kinetic_neutrals,
    load_kinetic_checkpoint,
    write_kinetic_checkpoint,
)

DATA = Path(__file__).parent / "data"


def reference_case():
    mesh = rectangular_mesh(3, 3, 9, 11, -1, 1)
    values = np.zeros((9, 3, 4, 7))
    r, z = mesh.x[:, 0].T
    r = r - 10
    values[:, 0, 0, 0] = -0.24 * (1 - r**2) * (1 - z**2)
    values[:, 0, 1, 0] = 0.48 * r * (1 - z**2)
    values[:, 0, 2, 0] = 0.48 * z * (1 - r**2)
    values[:, 0, 3, 0] = -0.96 * r * z
    values[:, 1, 0, 0] = 0.25 * z
    values[:, 1, 2, 0] = 0.25
    values[:, 0, 0, 1] = 1e-4 * r
    values[:, 0, 1, 1] = 1e-4
    values[:, 2, 0, 1] = 2e-4 * z
    values[:, 2, 2, 1] = 2e-4
    values[:, 0, 0, 4] = 0.7 + 0.12 * r
    values[:, 0, 0, 5] = 9e-4 + 3e-4 * z
    values[:, 1, 0, 5] = 2e-4
    values[:, 0, 0, 6] = 0.003
    values[:, 2, 0, 6] = -0.002
    state = Restart(
        values,
        np.zeros_like(values),
        **vars(mesh),
        index_now=0,
        n_tor=3,
        n_period=1,
        n_plane=4,
        t_now=0.0,
        tstep=1.0,
        model=600,
    )
    physics = load_namelist(DATA / "kinetic_neutrals.input", state).physics
    p = NeutralParticles(
        [[9.995, 0.32, -0.74]], [[80000.0, 10000.0, -55000.0]], [2e16], 2.0, seed=17
    )
    return state, physics, p


def test_eligibility_and_split_temperature():
    state, physics, _ = reference_case()
    physics = replace(
        physics,
        equilibrium=None,
        two_temperature=TwoTemperature(),
        t_min_neg=8e-4,
        parallel=replace(physics.parallel, rho_min_neg=0.8),
    )
    values = np.zeros((*state.values.shape[:3], 8))
    # Only the first of these markers is eligible. In particular the
    # continuation never lifts a raw 0.5 eV temperature above the cutoff.
    unit = _MU_ZERO * _CHARGE * 1e20
    values[:, 0, 0, 4] = 0.4
    values[:, 0, 0, 5] = 50 * unit
    values[:, 0, 0, 7] = 20 * unit
    values[1, 0, 0, 4] = 0
    values[2, 0, 0, 7] = 0.5 * unit
    values[3, 0, 0, 5] = 0.5 * unit
    state = replace(state, values=values, deltas=np.zeros_like(values))
    position = np.column_stack((state.x[:5, 0], np.zeros(5)))
    particles = NeutralParticles(position, np.zeros_like(position), [1e15] * 4 + [0], mass=2)
    calls = []

    def rate(ne, te):
        calls.append((ne, te))
        return np.full_like(ne, 1e-12)

    draws = np.tile([0.1, 1.0, 0.0, np.exp(-0.5), 0.0], (1, 5, 1))
    step = evolve_neutrals(state, particles, physics=physics, ccd=rate, uniforms=draws)
    assert len(calls) == 1
    ne, te = calls[0]
    np.testing.assert_allclose(ne, [(0.4 + 0.4 / np.e) * 1e20])
    np.testing.assert_allclose(te, [(4e-4 + 4e-4 * np.exp((20 * unit - 8e-4) / 4e-4)) / unit])
    np.testing.assert_array_equal(step.exchanges, [1, 0, 0, 0, 0])
    # One standard deviation in Z, set by Ti, independent of corrected Te.
    np.testing.assert_allclose(
        step.particles.velocity[0], [0, np.sqrt(50 * _CHARGE / (2 * _AMU)), 0]
    )
    assert step.energy[0] < 0
    assert step.particles.rng_state == particles.rng_state
    np.testing.assert_array_equal(step.particles.weight, particles.weight)
    np.testing.assert_array_equal(particles.velocity, 0)


@pytest.mark.parametrize("fix", [False, True])
def test_signed_projection_on_polar_mesh(fix):
    state, physics, _ = reference_case()
    mesh = polar_mesh(4, 8, 10.0, 0.0, amin=1.0, ellip=1.2, fix_axis_nodes=fix)
    physics = replace(physics, fix_axis_nodes=fix)
    values = np.zeros((len(mesh.x), 3, 4, 7))
    values[:, 0, 0, 4:6] = [1.0, 0.001]
    state = replace(state, **vars(mesh), values=values, deltas=np.zeros_like(values), n_period=3)
    p = NeutralParticles(
        [[9.87, 0.12, 0.45], [10.05, -0.23, -0.34]],
        [[2000.0, -500.0, -5000.0], [450.0, 300.0, 8700.0]],
        [1e16, 2e16],
        2.0,
    )
    # The two neutral velocities collapse to zero, with opposite parallel
    # projections and positive plasma energy in both cases.
    step = evolve_neutrals(
        state,
        p,
        physics=physics,
        ccd=lambda ne, te: 1e-12,
        uniforms=np.tile([0.1, 1.0, 0.0, 1.0, 0.0], (1, 2, 1)),
    )
    np.testing.assert_array_equal(step.particles.velocity, 0.0)
    field = sample_fields(state, p.position, f0=physics.f0).magnetic
    m = p.weight * p.mass * _AMU
    assert step.momentum[0] < 0 < step.momentum[1]
    np.testing.assert_allclose(step.momentum, m * np.sum(field * p.velocity, axis=1))
    np.testing.assert_allclose(step.energy, 0.5 * m * np.sum(p.velocity**2, axis=1))

    # Independently integrate the projected sources against all toroidal
    # tests. Constant spatial tests eliminate both the mass inverse and filter.
    values[..., 0], values[..., 1] = step.feedback
    phi = 2 * np.pi * np.arange(4) / 4
    tests = np.array([np.ones(4), np.cos(phi), np.sin(phi)])
    integrals = sum(
        (q[:2] * (area * r)).sum(axis=1) @ tests.T * (2 * np.pi / 4)
        for _, r, _, area, q, *_ in _samples(state)
    )
    phase = 3 * p.position[:, 2]
    expected = np.stack((step.momentum, step.energy)) @ np.stack(
        (np.ones(2), np.cos(phase), np.sin(phase)), axis=1
    )
    expected[0] *= _MU_ZERO / step.fluid_dt
    expected[1] *= _MU_ZERO / (1.5 * state.tstep)
    np.testing.assert_allclose(integrals, expected, rtol=2e-12, atol=0.0)
    for field in step.feedback:
        np.testing.assert_array_equal(field[:8, :, 0], np.broadcast_to(field[0, :, 0], (8, 3)))
        if fix:
            np.testing.assert_array_equal(field[:8, :, 2:], 0)


def test_crossing_wall_and_inactive_markers(tmp_path):
    state, physics, _ = reference_case()
    p = NeutralParticles(
        [[9.8, 0.32, 6.28], [9.9, 0.99, -0.12], [9.7, 0.4, -0.21]],
        [[8e5, 1e5, 2e5], [1000.0, 1e5, -2e4], [0.0, 0.0, 0.0]],
        [1e13, 2e13, 1e13],
        2,
        active=[True, True, False],
    )
    step = evolve_neutrals(state, p, physics=physics, ccd=None, particle_dt=2e-7)
    assert step.substeps == 4
    np.testing.assert_array_equal(step.particles.active, [True, False, False])
    assert step.particles.position[0, 2] > 2 * np.pi
    # The first marker crosses an interior edge. The second leaves the grid
    # on the first push and contributes nothing to the next three substeps.
    for i, dt in enumerate([step.fluid_dt, step.fluid_dt / 4, 0.0]):
        r, z, phi = p.position[i]
        vr, vz, vphi = p.velocity[i]
        expected = (r + dt * vr + 1j * dt * vphi) * np.exp(1j * phi)
        end = step.particles.position[i]
        np.testing.assert_allclose(end[0] * np.exp(1j * end[2]), expected, rtol=2e-15)
        np.testing.assert_allclose(end[1], z + dt * vz)
        np.testing.assert_allclose(
            np.linalg.norm(step.particles.velocity[i]), np.linalg.norm(p.velocity[i])
        )
    path = tmp_path / "loss.h5"
    write_kinetic_checkpoint(path, state, step.particles)
    with pytest.raises(ValueError, match="load_kinetic_checkpoint"):
        load_restart(path)
    assert load_restart(path, allow_particles=True).index_now == state.index_now
    restored, markers = load_kinetic_checkpoint(path)
    assert markers.mass == p.mass
    np.testing.assert_array_equal(markers.active, step.particles.active)
    after = evolve_neutrals(restored, markers, physics=physics, ccd=1e-12)
    np.testing.assert_array_equal(after.exchanges, [1, 0, 0])
    np.testing.assert_array_equal(after.particles.position[1:], step.particles.position[1:])


def test_invalid_controls():
    state, physics, p = reference_case()
    with pytest.raises(ValueError, match="nonnegative"):
        evolve_neutrals(state, p, physics=physics, ccd=lambda ne, te: -1)
    with pytest.raises(ValueError, match="particle_dt"):
        evolve_neutrals(state, p, physics=physics, ccd=None, particle_dt=0.0)
    with pytest.raises(ValueError, match="draws"):
        evolve_neutrals(state, p, physics=physics, ccd=1e-14, uniforms=np.zeros((1, 1, 4)))
    with pytest.raises(ValueError, match="without fluid neutrals"):
        evolve_neutrals(replace(state, neutrals=True), p, physics=physics, ccd=1e-14)
    with pytest.raises(ValueError, match="impurities"):
        evolve_neutrals(replace(state, impurities=True), p, physics=physics, ccd=1e-14)
    refined = bezier_space(state).refine([0]).prolong_restart(state)
    with pytest.raises(ValueError, match="hanging nodes"):
        evolve_neutrals(refined, p, physics=physics, ccd=1e-14)
    with pytest.raises(ValueError, match="weights"):
        replace(p, weight=[-1.0])
    with pytest.raises(ValueError, match="outside"):
        evolve_neutrals(state, replace(p, position=[[12, 0, 0]]), physics=physics, ccd=None)


def test_subcycling_and_cutoff_bypass():
    state, physics, p = reference_case()
    state.values[..., 4] = 0

    def forbidden(ne, te):
        pytest.fail("No eligible markers for CCD lookup")

    step = evolve_neutrals(state, p, physics=physics, ccd=forbidden, tstep=0.5, particle_dt=2e-7)
    assert step.substeps == 2
    assert step.particles.rng_state == p.rng_state
    np.testing.assert_array_equal(step.exchanges, 0)
    np.testing.assert_array_equal(step.feedback, 0)
    assert step.particles.position[0, 1] == pytest.approx(
        p.position[0, 1] + step.fluid_dt * p.velocity[0, 1]
    )


def test_cross_polar_axis_and_leave_after_exchange():
    state, physics, _ = reference_case()
    mesh = polar_mesh(4, 8, 10.0, 0.0, amin=1.0)
    values = np.zeros((len(mesh.x), 3, 4, 7))
    values[:, 0, 0, 4:6] = [1.0, 0.001]
    state = replace(state, **vars(mesh), values=values, deltas=np.zeros_like(values))
    p = NeutralParticles([[10.01, 0.0, 0.123]], [[-1e5, 0.0, 0.0]], [1e12], 2.0)
    crossing = evolve_neutrals(state, p, physics=physics, ccd=None, particle_dt=2e-7)
    assert crossing.particles.active[0]
    np.testing.assert_allclose(
        crossing.particles.position, p.position + p.velocity * crossing.fluid_dt, rtol=0, atol=1e-14
    )

    # Force a radial thermal kick just inside the wall. The one local
    # exchange must survive as feedback even though the particle is lost.
    edge = replace(p, position=[[10.99999, 0.0, 0.0]])
    draws = np.tile([0.1, 0.5, 0.25, 1.0, 0.0], (4, 1, 1))
    step = evolve_neutrals(
        state, edge, physics=physics, ccd=1e-12, particle_dt=2e-7, uniforms=draws
    )
    assert not step.particles.active[0]
    assert step.exchanges[0] == 1
    assert step.energy[0] > 0 and step.feedback.energy.any()
    assert step.particles.position[0, 0] > 11.0


def _check_fields(actual, reference):
    # Include mixed derivatives, both signs and all real Fourier harmonics.
    for field, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(field, expected, atol=2e-10 * np.max(abs(expected)), rtol=0)


def test_fortran_trajectory_and_projection(tmp_path):
    state, physics, p = reference_case()
    # Express the Fortran control's 6e-14 m³/s as a constant log₁₀ cm³/s table.
    path = tmp_path / "ccd96_h.dat"
    path.write_text(
        "1 2 3 1 1\n------\n10 15\n0 2 5\n----/ Z1= 1 /\n" + " ".join([str(np.log10(6e-8))] * 6)
    )
    with np.load(DATA / "kinetic_neutrals.npz") as ref:
        for name, ccd, smoothing in (
            ("on", read_ccd(path), 1e-10),
            ("off", None, 1e-10),
            ("mass", 6e-14, 0),
        ):
            step = evolve_neutrals(
                state, p, physics=physics, ccd=ccd, particle_dt=2e-7, filter_hyper=smoothing
            )
            assert step.substeps == 4 and step.particles.active[0]
            orbit = ref["off_particle" if ccd is None else "on_particle"]
            np.testing.assert_allclose(step.particles.position[0], orbit[:3], rtol=2e-14)
            np.testing.assert_allclose(step.particles.velocity[0], orbit[3:], rtol=2e-13)
            _check_fields(step.feedback, ref[name + "_source"])
            if ccd is None:
                assert step.particles.rng_state == p.rng_state
                assert step.exchanges[0] == 0
                np.testing.assert_array_equal(step.feedback, 0)
            else:
                assert step.exchanges[0] == 3
                assert step.momentum[0] < 0 < step.energy[0]
                # "Total energy exchange to plasma [W]" in the JOREK log,
                # printed to six significant digits by evolve_ncs_ics.
                assert step.energy[0] / step.fluid_dt == pytest.approx(407735, abs=0.5)
                loss = (
                    0.5
                    * p.mass
                    * _AMU
                    * p.weight
                    * (np.sum(p.velocity**2) - np.sum(orbit[3:] ** 2))
                )
                np.testing.assert_allclose(step.energy, loss, rtol=1e-13)


def test_fortran_coupled_response_and_replay(tmp_path):
    state, physics, p = reference_case()
    options = {
        "physics": physics,
        "particle_dt": 2e-7,
        "batch_size": 4,
        "device_assembly": False,
        "gmres_rtol": 1e-12,
        "refinement_steps": 1,
    }
    on, _, first = advance_kinetic_neutrals(state, p, ccd=6e-14, **options)
    off, _, _ = advance_kinetic_neutrals(state, p, ccd=None, **options)
    assert on.index_now == 1 and on.t_now == state.tstep
    assert physics.charge_exchange is None
    enabled = on.deltas[..., 5:7].transpose(3, 0, 1, 2)
    control = off.deltas[..., 5:7].transpose(3, 0, 1, 2)
    response = enabled - control
    assert response[0, 4, 0, 0] > 0 > response[1, 4, 0, 0]
    with np.load(DATA / "kinetic_neutrals.npz") as ref:
        _check_fields(control, ref["off_fluid"])
        _check_fields(response, ref["on_fluid"] - ref["off_fluid"])

    checkpoint = tmp_path / "coupled.h5"
    write_kinetic_checkpoint(checkpoint, on, first.particles)
    with pytest.raises(FileExistsError):
        write_kinetic_checkpoint(checkpoint, on, first.particles)
    continued, _, second = advance_kinetic_neutrals(on, first.particles, ccd=6e-14, **options)
    replay, _, again = advance_kinetic_neutrals(
        *load_kinetic_checkpoint(checkpoint), ccd=6e-14, **options
    )
    assert second.exchanges[0] == again.exchanges[0] == 1
    assert second.particles.rng_state == again.particles.rng_state != first.particles.rng_state
    for key in ("position", "velocity", "weight", "active"):
        np.testing.assert_array_equal(getattr(second.particles, key), getattr(again.particles, key))
    np.testing.assert_array_equal(second.feedback, again.feedback)
    np.testing.assert_array_equal(continued.values, replay.values)
    np.testing.assert_array_equal(continued.deltas, replay.deltas)
