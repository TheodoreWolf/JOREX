"""Full-orbit and coupled Model 600 checks, including unmodified kinetic_main."""

from dataclasses import replace
from pathlib import Path

import h5py
import jax
import numpy as np
import pytest

from jorex import (
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    Restart,
    RunawayParticles,
    RunawayTracker,
    TwoTemperature,
    load_namelist,
    load_restart,
    modal_energies,
    rectangular_mesh,
)
from jorex.core.elements import cubic_basis

DATA = Path(__file__).parent / "data/kinetic_runaways"
INITIAL = DATA.parent / "trajectories/transport_600/initial.h5"
C = 2.997924580105029e8
E = 1.602176565e-19
AMU = 1.660539040e-27
MU0 = 4e-7 * np.pi
MASS = 0.000548579870184805
T_NORM = np.sqrt(MU0 * 2.01410177811 * AMU * 1e20)


def _rectangle(n_tor=1):
    mesh = rectangular_mesh(3, 3, 9.0, 11.0, -1.0, 1.0)
    v = np.zeros((9, n_tor, 4, 7))
    state = Restart(
        v,
        np.zeros_like(v),
        mesh.x,
        mesh.vertex,
        mesh.size,
        mesh.boundary,
        mesh.index,
        0,
        n_tor,
        1,
        2 * n_tor,
        0.0,
        1.0,
        model=600,
    )
    return state, ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport())


def _integrals(state, moments):
    # Integrate each coefficient field over R,Z with an independent higher order rule.
    q, w = np.polynomial.legendre.leggauss(6)
    s, t = np.meshgrid((q + 1) / 2, (q + 1) / 2)
    h = np.asarray(jax.vmap(cubic_basis)(s.ravel(), t.ravel()))[:, 0]
    shape = h[None] * state.size[:, None]
    r = np.einsum("eqvd,evd->eq", shape, state.x[state.vertex, :, 0])
    # All four rectangular cells have unit poloidal Jacobian.
    return np.einsum(
        "eqvd,eq,q,fevhd->fh",
        shape,
        r,
        np.outer(w, w).ravel() / 4,
        np.asarray(moments)[:, state.vertex],
    )


def test_uniform_field_gyro_orbit_conserves_energy_and_converges():
    state, physics = _rectangle()
    # psi=-R^2/2 gives a 1 T vertical field. Keep R B_phi negligible.
    r = state.x[:, 0, 0]
    state.values[:, 0, 0, 0] = -0.5 * r * r
    state.values[:, 0, 1, 0] = -r
    physics = replace(physics, f0=1e-15)
    particles = RunawayParticles([[10.0, 0.2, 0.0]], [[5.0e5, 0.0, 0.0]], [1.0e13])
    duration = 1.0e-10
    gamma = np.hypot(1, particles.p[0, 0] / (MASS * C))
    angle = duration * E / (gamma * MASS * AMU)
    exact = particles.p[0, 0] * np.array([np.cos(angle), np.sin(angle), 0.0])
    errors = []
    for steps in [8, 16, 32]:
        tracker = RunawayTracker(state, physics=physics, tstep_particles=duration / (steps - 0.1))
        end, _, count = tracker.track(state, particles, tstep=duration / T_NORM)
        assert end.active[0] and count == steps
        assert np.linalg.norm(end.p) == pytest.approx(np.linalg.norm(particles.p), rel=2e-14)
        errors.append(np.linalg.norm(end.p[0] - exact) / np.linalg.norm(exact))
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=0.08)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_sparse_phi_and_inductive_electric_field(index):
    state, physics = _rectangle(3)
    # Exercise the eight-field Ti/Te layout with species normalization.
    physics = replace(physics, two_temperature=TwoTemperature(central_density=0.25))
    fields = np.zeros((9, 3, 4, 8))
    state = replace(state, n_plane=8, n_period=2, modes=(0, 6), values=fields, deltas=fields.copy())
    state.values[:, 2, 0, 1] = 3e-3
    state.deltas[:, 0, 0, 0] = -8e-7
    dt = 9e-13
    norm = 0.5 * T_NORM
    # At startup use the requested interval. After a step the stored delta
    # spans the previous step, including a timestamp override on restart.
    delta_dt = (dt, 2 * dt, 4 * dt)[index]
    state = replace(
        state,
        index_now=index,
        t_now=(0, 2, 6)[index] * dt / norm,
        tstep=2 * dt / norm,
        restart_tstep=4 * dt / norm if index == 2 else None,
    )
    tracker = RunawayTracker(state, physics=physics)
    particles = RunawayParticles([[10.1, 0.1, 0.0]], [[0.0, 0.0, 0.0]], [1.0])
    # The first half drift vanishes. The kick is parallel to B, and the
    # initial particle at rest contributes no current or pressure.
    end, m, count = tracker.track(state, particles, tstep=dt / norm)
    assert count == 1
    np.testing.assert_array_equal(m, 0.0)
    e_phi = (8e-7 / delta_dt - physics.f0 * 6 * 3e-3 / norm) / 10.1
    np.testing.assert_allclose(end.p[0], [0.0, dt * E * e_phi / AMU, 0.0], atol=1e-11)


def test_weighted_projection_fourier_norms_and_current_sign():
    state, physics = _rectangle(3)
    tracker = RunawayTracker(state, physics=physics, filter_hyper=0.0)
    phi = 0.7
    p_phi, p_z = 7.0e5, 2.0e5
    p = np.array([[-np.sin(phi) * p_phi, -np.cos(phi) * p_phi, p_z]])
    particles = RunawayParticles([[10.3, 0.4, phi]], p, [2.0e14])
    _, forward, _ = tracker.track(state, particles, tstep=8.0e-13 / T_NORM)
    _, reverse, _ = tracker.track(state, replace(particles, p=-p), tstep=8.0e-13 / T_NORM)
    np.testing.assert_allclose(reverse[:2], forward[:2], rtol=1e-12)
    np.testing.assert_allclose(reverse.j_phi, -forward.j_phi, rtol=1e-12)
    gm = np.hypot(9.10938291e-31, AMU * np.linalg.norm(p) / C)
    v_phi, v_z = np.array([p_phi, p_z]) / np.hypot(MASS, np.linalg.norm(p) / C)
    total = MU0 * particles.weight[0] * np.array([gm * v_phi**2, gm * v_z**2 / 2, E * 10.3 * v_phi])
    phases = np.array([1.0, 2 * np.cos(phi), 2 * np.sin(phi)])
    np.testing.assert_allclose(
        _integrals(state, forward), np.outer(total, phases) / (2 * np.pi), rtol=2.0e-12
    )


def test_crossing_and_loss_deposit_only_live_substeps():
    state, physics = _rectangle()
    tracker = RunawayTracker(state, physics=physics, tstep_particles=1.01e-12)
    # The first marker crosses R=10. The second exits at the first half drift.
    particles = RunawayParticles(
        [[9.99995, 0.3, 0.0], [10.99995, 0.2, 0.0]], [[5.0e5, 0, 0]] * 2, [0.0, 1.0e13]
    )
    end, moments, count = tracker.track(state, particles, tstep=4e-12 / T_NORM)
    _, first, _ = tracker.track(state, particles, tstep=1e-12 / T_NORM)
    assert count == 4 and end.x[0, 0] > 10.0
    np.testing.assert_array_equal(end.active, [True, False])
    np.testing.assert_array_equal(end.p[1], particles.p[1])
    assert np.max(np.abs(first.p_perp)) > 0
    np.testing.assert_allclose(np.asarray(moments) * 4, first)
    _, later, _ = tracker.track(state, end, tstep=1e-12 / T_NORM)
    np.testing.assert_array_equal(later, 0.0)
    with pytest.raises(ValueError, match="outside"):
        tracker.track(state, replace(particles, x=particles.x + 10.0), tstep=1e-12 / T_NORM)


def test_jit_element_crossing_relocation_callback():
    from jorex.diagnostics.field_lines import _geometry, _locate
    from jorex.physics.kinetic_runaways import _drift

    # Host relocation inside jax.pure_callback requires a visible CPU backend
    # even when the default backend is GPU (e.g. JAX_PLATFORMS=cuda,cpu).
    assert jax.default_backend() in ("cpu", "gpu")
    assert jax.devices("cpu")

    state, physics = _rectangle()
    geometry = _geometry(state)
    start_rz = np.array([[9.99995, -0.00005]])
    cell0, uv0 = _locate(geometry, start_rz)
    target_xyz = jax.numpy.array([[10.00025, 0.0, 0.00025]])
    pos, cell1, uv1 = jax.device_get(
        jax.jit(_drift)(jax.device_put(geometry), target_xyz, cell0, uv0)
    )
    assert int(cell1[0]) >= 0 and int(cell1[0]) != int(cell0[0])
    np.testing.assert_allclose(pos[0, :2], [10.00025, 0.00025], atol=1e-14)
    assert np.all((0.0 <= uv1) & (uv1 <= 1.0))

    # Exercise the same relocation path inside JIT-compiled _subcycle via track.
    tracker = RunawayTracker(state, physics=physics, tstep_particles=1.0e-12)
    particles = RunawayParticles([[9.99995, -0.00005, 0.0]], [[3.0e5, 0.0, 3.0e5]], [1.0e13])
    end, moments, count = tracker.track(state, particles, tstep=4.0e-12 / T_NORM)
    assert count == 4 and end.active[0]
    assert end.x[0, 0] > 10.0 and end.x[0, 1] > 0.0
    assert np.max(np.abs(moments)) > 0.0


def test_inputs_and_particle_restart(tmp_path):
    from jorex.core.refinement import bezier_space

    state, physics = _rectangle()
    refined = bezier_space(state).refine([0]).prolong_restart(state)
    with pytest.raises(ValueError, match="hanging nodes"):
        RunawayTracker(refined, physics=physics)
    with pytest.raises(ValueError, match="Model 600"):
        RunawayTracker(replace(state, model=750), physics=physics)
    with pytest.raises(ValueError, match="tstep_particles"):
        RunawayTracker(state, physics=physics, tstep_particles=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        RunawayParticles([[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [-1.0])
    with pytest.raises(ValueError, match="finite"):
        RunawayParticles([[1.0, 0.0, 0.0]], [[np.nan, 0.0, 0.0]], [1.0])
    tracker = RunawayTracker(state, physics=physics)
    loaded = RunawayParticles.from_jorek(DATA / "particles.h5")
    assert loaded.weight.sum() == 3.0e15 and loaded.active.all()
    with pytest.raises(ValueError, match="mesh"):
        tracker.track(replace(state, x=state.x * 2), loaded)
    path = tmp_path / "part.h5"
    path.write_bytes((DATA / "particles.h5").read_bytes())
    with h5py.File(path, "r+") as f:
        f["groups/REs/q"][2] = 1
    with pytest.raises(ValueError, match="electron"):
        RunawayParticles.from_jorek(path)
    with pytest.raises(ValueError, match="runaway checkpoint"):
        RunawayTracker.from_checkpoint(INITIAL, physics=physics)


def test_kinetic_main_three_steps_and_continuation(tmp_path):
    def relative(a, b, axis):
        return np.max(np.linalg.norm(a - b, axis=axis) / np.linalg.norm(b, axis=axis))

    state = control = load_restart(INITIAL)
    particles = passive = RunawayParticles.from_jorek(DATA / "particles.h5")
    physics = load_namelist(DATA / "control", state).physics
    tracker = RunawayTracker(
        state,
        physics=physics,
        tstep_particles=1.0e-12,
        filter_perp=1.0e-4,
        filter_hyper=1.0e-9,
        filter_par=0.5,
    )
    errors = np.zeros(5)
    with np.load(DATA / "reference.npz") as ref:
        for i in range(3):
            step = tracker.advance(state, particles, tstep=0.004, batch_size=8)
            off = tracker.advance(control, passive, tstep=0.004, batch_size=8, feedback=False)
            assert step.substeps == 83 and step.particles.active.all()
            state, particles = step.plasma, step.particles
            control, passive = off.plasma, off.particles
            if i == 0:
                np.testing.assert_array_equal(particles.p, passive.p)
                # Restart after the first solve, retaining the initial smoother.
                path = tmp_path / "combined.h5"
                tracker.write_checkpoint(path, state, particles)
                with pytest.raises(ValueError, match="RunawayTracker.from_checkpoint"):
                    load_restart(path)
                assert load_restart(path, allow_particles=True).index_now == state.index_now
                restored, plasma, markers = RunawayTracker.from_checkpoint(path, physics=physics)
                original = tracker.track(state, particles)
                replay = restored.track(plasma, markers)
                np.testing.assert_array_equal(original[0].p, replay[0].p)
                np.testing.assert_allclose(original[1], replay[1], rtol=1e-11, atol=1e-14)
                tracker, state, particles = restored, plasma, markers
            assert state.t_now == pytest.approx((i + 1) * 0.004)
            response = (state.values - control.values)[:, :, 0, :][..., [0, 1, 5]]
            energy = modal_energies(state)
            for slots in (slice(0, 1), slice(1, 3), slice(3, 5)):
                m = np.asarray(step.moments)[:, ::5, slots]
                expected = ref["moments"][i, :, :, slots]
                errors = np.maximum(
                    errors,
                    [
                        np.max(abs(particles.x - ref["x"][i])),
                        relative(particles.p, ref["p"][i], None),
                        relative(m.reshape(3, -1), expected.reshape(3, -1), 1),
                        relative(response[:, slots], ref["response"][i, :, slots], (0, 1)),
                        np.max(abs(energy / ref["energies"][i] - 1)),
                    ],
                )
    assert np.linalg.norm(particles.p - passive.p) > 1.0e-7
    print("Max |x| error, relative p, moments, signed response and modal energy", errors)
    assert np.all(errors < [1.0e-10, 1.0e-9, 1.0e-8, 1.0e-4, 1.0e-5]), errors
