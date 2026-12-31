"""Differentiable Fourier and coil drives, including diverted boundary traces."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    RMP,
    AdaptiveTime,
    BoundaryRegion,
    EquilibriumProfiles,
    FluxProfile,
    NewtonOptions,
    ReducedMHD,
    advance,
    advance_adaptive,
    boundary_nodes,
    diverted_equilibrium,
    initial_state,
    load_namelist,
    prepare_distributed_stepper,
    prepare_stepper,
    rectangular_mesh,
    solve_equilibrium,
)
from jorex.physics.rmp import RMPBasis

OPTIONS = {"batch_size": 4, "gmres_rtol": 1e-11}
DRIVE = np.array([0.4, -0.2])


@pytest.fixture(scope="module")
def equilibrium():
    constant = FluxProfile(1.0, 1.0, (0.0, 0.0, 0.0, 1.0, 5.0))
    profiles = EquilibriumProfiles(10.0, constant, constant, constant)
    return solve_equilibrium(rectangular_mesh(3, 3, 9.0, 11.0, -1.0, 1.0), profiles)


@pytest.fixture(scope="module")
def state(equilibrium):
    return initial_state(equilibrium, n_tor=3, n_plane=4, tstep=0.01, seeds={})


@pytest.fixture(scope="module")
def profile(state):
    table = np.full((len(boundary_nodes(state)), 3), 1e-5)
    return RMP(table, -table, ramp="linear", ramp_up_time=0.04)


def _check_gradient(loss, drive, state):
    # Reuse one executable for the adjoint, both sides of the finite
    # difference and the forward solution returned for parity checks.
    run = jax.jit(jax.value_and_grad(loss, has_aux=True))
    args = (state.values, state.deltas)
    (value, solution), gradient = run(drive, *args)
    assert np.isfinite(value) and np.all(np.abs(gradient) > 1e-12)
    fd = np.empty_like(drive)
    for idx in np.ndindex(drive.shape):
        h = np.zeros_like(drive)
        h[idx] = 1e-4
        fd[idx] = (run(drive + h, *args)[0][0] - run(drive - h, *args)[0][0]) / (2 * h[idx])
    np.testing.assert_allclose(gradient, fd, rtol=2e-5, atol=1e-12)
    return solution


def _energy(values):
    return jnp.sum(jnp.square(1e5 * values[:, 1:, 0, 0]))


def test_fourier_phase_and_independent_harmonics(equilibrium, profile):
    state = initial_state(equilibrium, n_tor=5, n_plane=8, tstep=0.01, seeds={})
    tables = np.concatenate((profile.cosine, 2 * profile.cosine))
    rmp = RMP(tables, tables)
    stepper = prepare_stepper(state, rmp=rmp, **OPTIONS)
    assert stepper.n_rmp_channels == rmp.n_channels == 4
    load = stepper.boundary_load
    assert load.flux_basis.shape == (4, len(load.indices))
    assert load.allow_scalar and load.rmp is rmp
    np.testing.assert_array_equal(load.flux_basis.sum(axis=0), load.flux)
    phases = jnp.array([0.0, 0.7, jnp.pi / 2])
    controls = jnp.stack((jnp.cos(phases), jnp.sin(phases), phases, -2 * phases), axis=1)

    def wall(drive):
        _, delta = stepper.step(state.values, state.deltas, rmp_delta=drive)
        return delta[boundary_nodes(state), 1:, 0, 0]

    result = jax.jit(jax.vmap(wall))(controls)
    expected = controls[:, None, :] * np.repeat(tables[:, :, 0].T, 2, axis=1)
    np.testing.assert_allclose(result, expected, atol=1e-13)
    rhs = jnp.zeros(stepper.n_rows * stepper.block_width)
    for plan in (load, RMPBasis([rmp]).prepare(state)):
        assert plan.allow_scalar
        actual = plan.apply(rhs, state.values, 0.0, 1.0, rmp_delta=0.3)
        np.testing.assert_allclose(actual[load.indices], 0.3e12 * load.flux)
    second = replace(profile, first_mode=2)
    slots = RMPBasis([second, profile, second])._slots(5)
    np.testing.assert_array_equal(slots, np.arange(1, 5, dtype=np.int32), strict=True)


def test_validation(state, profile):
    with pytest.raises(TypeError, match="exclude_targets"):
        replace(profile, exclude_targets=1)
    with pytest.raises(ValueError, match="labeled diverted"):
        replace(profile, exclude_targets=True).prepare(state)
    with pytest.raises(ValueError, match="at least one"):
        RMPBasis([])
    with pytest.raises(TypeError, match="RMP"):
        RMPBasis([profile, None])
    with pytest.raises(ValueError, match="rmp_delta requires"):
        advance(state, rmp_delta=1.0)
    bare = prepare_stepper(state)
    assert bare.n_rmp_channels == 0
    basis = RMPBasis([profile, profile])
    driven = prepare_stepper(state, rmp=basis)
    for stepper, bad in ((bare, DRIVE), (driven, 0.0), (driven, np.ones(3))):
        for name, options in (
            ("step", {}),
            ("adaptive_step", {}),
            ("rollout", {"steps": 3}),
            ("rollout_until", {"t_end": 0.1, "max_steps": 10}),
        ):
            with pytest.raises(ValueError, match="rmp_delta"):
                getattr(stepper, name)(state.values, state.deltas, rmp_delta=bad, **options)
    with pytest.raises(ValueError, match="sequence shape"):
        driven.rollout(state.values, state.deltas, steps=2, rmp_delta=np.ones((2, 1)))
    with pytest.raises(ValueError, match="rmp_delta"):
        profile.prepare(state).apply(None, state.values, 0.0, 1.0, rmp_delta=np.ones(1))


def test_overlapping_coils_and_independent_ramps(state, profile):
    nodes = boundary_nodes(state)
    z = state.x[nodes, 0, 1, None]
    upper = profile.cosine * (1 + 0.5 * z)
    lower = profile.cosine * (1 - 0.5 * z)
    coils = (
        replace(profile, cosine=upper),
        replace(profile, cosine=lower, sine=lower, ramp_up_time=0.02),
    )
    basis = RMPBasis(iter(coils))
    assert basis.channels == coils
    stepper = prepare_stepper(state, physics=ReducedMHD(), rmp=basis, **OPTIONS)
    load = stepper.boundary_load
    assert not load.allow_scalar and stepper.n_rmp_channels == 2
    np.testing.assert_array_equal(load.indices, np.unique(load.indices))
    rhs = jnp.zeros(stepper.n_rows * stepper.block_width)
    args = (rhs, state.values, 0.0, state.tstep)
    expected = sum(ch.prepare(state).apply(*args) for ch in coils)
    np.testing.assert_allclose(load.apply(*args), expected, atol=1e-9)
    np.testing.assert_allclose(load.apply(*args, rmp_delta=[0.25, 0.5]), expected, atol=1e-9)

    def loss(drive, v, d):
        result = stepper.step(v, d, rmp_delta=drive)
        return _energy(result[0]), result

    values, delta = _check_gradient(loss, DRIVE, state)
    wall = sum(
        a * np.stack((ch.cosine[0, :, 0], ch.sine[0, :, 0]), axis=1)
        for a, ch in zip(DRIVE, coils, strict=True)
    )
    np.testing.assert_allclose(delta[nodes, 1:, 0, 0], wall, atol=1e-13)
    host, _ = advance(state, physics=stepper.physics, rmp=basis, rmp_delta=DRIVE, **OPTIONS)
    np.testing.assert_allclose(values, host.values, rtol=1e-8, atol=1e-12)
    distributed = prepare_distributed_stepper(state, physics=stepper.physics, rmp=basis, **OPTIONS)
    _, distributed_delta = jax.jit(distributed.step)(state.values, state.deltas, rmp_delta=DRIVE)
    np.testing.assert_allclose(distributed_delta, delta, rtol=1e-8, atol=1e-12)


def test_newton_drive_gradient(state, profile):
    stepper = prepare_stepper(
        state, physics=ReducedMHD(), rmp=profile, newton=NewtonOptions(), **OPTIONS
    )

    def loss(drive, v, d):
        _, delta, info = stepper.step(v, d, rmp_delta=drive, return_info=True)
        # Include the axisymmetric response in the nonlinear root adjoint.
        return jnp.sum(jnp.square(1e5 * delta[:, :, 0, 0])), info

    info = _check_gradient(loss, DRIVE, state)
    assert info["status"] == 0 and info["newton_iterations"] > 0


def test_adaptive_backoff_and_step_doubling(state, profile):
    # The absolute defect drops from 1.18e-9 to 1.48e-10 on the first retry.
    # Incorrectly applying the full drive twice would dwarf either error.
    control = AdaptiveTime(require_positive=False, error_rtol=1e-12, error_atol=4e-10)
    stepper = prepare_stepper(state, physics=ReducedMHD(), rmp=profile, **OPTIONS)

    def run(drive, v, d):
        return stepper.adaptive_step(v, d, rmp_delta=drive, control=control, return_info=True)

    values, delta, used, attempts, ok, info = jax.jit(run)(DRIVE, state.values, state.deltas)
    assert ok and attempts == 2 and info["status"] == 0 and used == 0.5 * state.tstep
    np.testing.assert_allclose(delta[0, 1:, 0, 0], [2e-6, 1e-6], atol=1e-13)
    host, _, tries = advance_adaptive(
        state, physics=stepper.physics, rmp=profile, rmp_delta=DRIVE, control=control, **OPTIONS
    )
    assert tries == attempts
    np.testing.assert_allclose(values, host.values, atol=1e-11)


def test_checkpointed_sequence_with_physics_and_cache(state, profile):
    physics = ReducedMHD()
    stepper = prepare_stepper(state, rmp=profile, physics=physics, iter_precon=20, **OPTIONS)
    sequence = np.stack((DRIVE, DRIVE[::-1] * 0.25))
    parameters = jax.tree.map(lambda x: jnp.stack([x, x]), physics)

    def loss(drive, v, d):
        values, _, trajectory, stats = stepper.rollout(
            v,
            d,
            steps=2,
            rmp_delta=drive,
            physics=parameters,
            scan_physics=True,
            checkpoint=True,
            return_stats=True,
        )
        return _energy(values), (trajectory, stats)

    trajectory, stats = _check_gradient(loss, sequence, state)
    np.testing.assert_array_equal(stats["refreshed"], [True, False])
    np.testing.assert_allclose(
        trajectory[:, 0, 1:, 0, 0], sequence.cumsum(axis=0) * [1e-5, -1e-5], atol=1e-13
    )

    def chain(v, d, drive):
        cache = stepper.initial_factor_cache()
        history = stepper.initial_history()
        for _ in range(2):
            v, d, history, cache = stepper.step(
                v,
                d,
                history=history,
                factor_cache=cache,
                rmp_delta=drive,
                return_history=True,
                return_factor_cache=True,
            )
        return v

    expected = jax.jit(chain)(state.values, state.deltas, DRIVE)
    repeated = stepper.rollout(state.values, state.deltas, steps=2, rmp_delta=DRIVE)[0]
    np.testing.assert_allclose(repeated, expected, atol=1e-12)


@pytest.mark.parametrize("adaptive", [None, AdaptiveTime(require_positive=False)])
def test_clipped_rollout_until(state, profile, adaptive):
    stepper = prepare_stepper(state, physics=ReducedMHD(), rmp=profile, **OPTIONS)

    def run(v, d, drive):
        return stepper.rollout_until(
            v, d, t_end=1.5 * state.tstep, max_steps=2, adaptive=adaptive, rmp_delta=drive
        )

    values, _, time, count, _ = jax.jit(run)(state.values, state.deltas, DRIVE)
    assert time == 1.5 * state.tstep and count == 2
    np.testing.assert_allclose(values[0, 1:, 0, 0], DRIVE * [1.5e-5, -1.5e-5], atol=1e-13)


@pytest.fixture(scope="module")
def diverted():
    eq = diverted_equilibrium(3, 8, 1, 1, 3, xcase=2)
    return initial_state(eq, model=303, n_tor=3, n_plane=4, tstep=1e-5, seeds={})


def _target_trace(state):
    targets = (
        BoundaryRegion.LOWER_INNER_TARGET,
        BoundaryRegion.LOWER_OUTER_TARGET,
        BoundaryRegion.UPPER_INNER_TARGET,
        BoundaryRegion.UPPER_OUTER_TARGET,
    )
    trace = np.zeros(state.index.shape, dtype=bool)
    for cell, side in np.argwhere(np.isin(state.boundary_regions, targets)):
        for end in (side, (side + 1) % 4):
            node = state.vertex[cell, end]
            trace[node, [0, 1 + side % 2]] = True
    assert trace.any()
    return trace


def test_jorek_cutoff_uses_first_remaining_value(diverted):
    trace = _target_trace(diverted)
    # Encounter a target edge first, without changing the global numbering.
    cells = np.flatnonzero(trace[diverted.vertex, 0].any(axis=1))
    for cell in cells:
        order = np.roll(np.arange(len(diverted.vertex)), -cell)
        state = replace(
            diverted,
            vertex=diverted.vertex[order],
            boundary_regions=diverted.boundary_regions[order],
        )
        nodes = boundary_nodes(state)
        if trace[nodes[0], 0]:
            break
    assert trace[nodes[0], 0]
    pos = np.flatnonzero(~trace[nodes, 0])[0]
    table = np.ones((len(nodes), 3))
    table[pos, 0] = 3.0
    profile = RMP(table, table, ramp="jorek", exclude_targets=True)
    plan = profile.prepare(state)
    assert plan.node == nodes[pos]
    rhs = jnp.zeros((state.index.max() + 1) * len(state.fields) * state.n_tor)
    values = state.values.copy()
    values[nodes[pos], 1, 0, 0] = 2.0
    assert np.any(plan.apply(rhs, values, 0.0, 1.0))
    values[nodes[pos], 1, 0, 0] = 4.0
    np.testing.assert_array_equal(plan.apply(rhs, values, 0.0, 1.0), 0.0)
    all_targets = np.where(state.boundary_regions, BoundaryRegion.LOWER_INNER_TARGET, 0)
    with pytest.raises(ValueError, match="no driven"):
        profile.prepare(replace(state, boundary_regions=all_targets))


@pytest.mark.parametrize("integral", [True, False])
def test_diverted_sheath_with_full_and_wall_only_coils(diverted, tmp_path, integral):
    state = diverted
    nodes = boundary_nodes(state)
    table = 1e-6 * np.tile([1.0, 0.35, -0.85], (len(nodes), 1))
    np.savetxt(tmp_path / "cos.dat", table)
    np.savetxt(tmp_path / "sin.dat", -table)
    path = tmp_path / "input"
    path.write_text(f"""&in1
 xpoint=.true., xcase=2, n_tor=3, n_plane=4, nstep=1, tstep=1d-5,
 bc_natural_open=.true., mach_one_bnd_integral=.{str(integral).lower()}.,
 rmp_on=.true., rmp_psi_cos_file='cos.dat', rmp_psi_sin_file='sin.dat'
/
""")
    config = load_namelist(path, state)
    physics = config.physics
    assert physics.sheath.mach_one_bnd_integral is integral
    path.write_text(path.read_text().replace("&in1", "&in1 use_newton=.true.,"))
    with pytest.raises(ValueError, match="Sheath targets do not support Newton corrections"):
        load_namelist(path, state)
    full = config.rmp
    wall = replace(full, exclude_targets=True)
    basis = RMPBasis((full, wall))
    with pytest.raises(ValueError, match="Newton"):
        prepare_stepper(state, physics=physics, rmp=basis, newton=NewtonOptions())
    stepper = prepare_stepper(state, physics=physics, rmp=basis, **OPTIONS)
    trace = _target_trace(state)
    wall_trace = (state.boundary[:, None] & [3, 1, 2, 0] != 0) & ~trace
    junction = (state.boundary == 3) & trace[:, 0]
    assert junction.any() and wall_trace[junction].sum() == junction.sum()
    # Verify exact zeros in the prescribed trace before the penalty solve.
    rhs = jnp.zeros(stepper.n_rows * stepper.block_width)
    load = wall.prepare(state).apply(rhs, state.values, 0.0, state.tstep, rmp_delta=1.0)
    prescribed = load.reshape(-1, len(state.fields), state.n_tor)[state.index, 0, 1:]
    np.testing.assert_array_equal(prescribed[trace], 0.0)
    assert np.all(np.abs(prescribed[wall_trace]) > 0)

    def loss(drive, v, d):
        solution = stepper.step(v, d, rmp_delta=drive)
        return _energy(solution[0]), solution

    run = jax.jit(jax.value_and_grad(loss, has_aux=True))
    for channel, profile in enumerate((full, wall)):
        drive = 0.4 * np.eye(2)[channel]
        (_, (values, delta)), grad = run(drive, state.values, state.deltas)
        assert np.isfinite(grad).all() and np.all(grad != 0.0)
        h = 1e-4 * DRIVE
        plus = run(drive + h, state.values, state.deltas)[0][0]
        minus = run(drive - h, state.values, state.deltas)[0][0]
        np.testing.assert_allclose(grad @ DRIVE, (plus - minus) / 2e-4, rtol=2e-5)
        host, _ = advance(state, physics=physics, rmp=profile, rmp_delta=0.4, **OPTIONS)
        np.testing.assert_allclose(values, host.values, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(delta, host.deltas, rtol=1e-7, atol=1e-9)
        psi = np.asarray(delta[:, 1:, :, 0]).transpose(0, 2, 1)
        if profile.exclude_targets:
            np.testing.assert_allclose(psi[trace], 0.0, atol=1e-14)
        else:
            assert np.all(np.abs(psi[trace]) > 1e-14)
        np.testing.assert_allclose(psi[wall_trace], 0.4e-12 * prescribed[wall_trace], atol=1e-14)


def test_rmp_basis_rejects_overlapping_open_loop_jorek_ramp_and_exposes_distributed_channels(
    equilibrium,
):
    state = initial_state(equilibrium, n_tor=5, n_plane=8, tstep=0.01, seeds={})
    nodes = boundary_nodes(state)
    t1 = 1e-6 * np.ones((len(nodes), 3))
    c1 = RMP(t1, t1, first_mode=1, ramp="jorek")
    c2 = RMP(2 * t1, -t1, first_mode=1, ramp="jorek")
    c3 = RMP(t1, t1, first_mode=2, ramp="jorek")

    # Overlapping channels with ramp='jorek' raise when driven open-loop (rmp_delta=None)
    # but remain allowed with explicit rmp_delta.
    overlap_load = RMPBasis((c1, c2)).prepare(state)
    rhs = jnp.zeros((state.index.max() + 1) * len(state.fields) * state.n_tor)
    with pytest.raises(ValueError, match="overlapping channels"):
        overlap_load.apply(rhs, state.values, 0.0, state.tstep)
    explicit = overlap_load.apply(
        rhs, state.values, 0.0, state.tstep, rmp_delta=jnp.array([0.5, 0.25])
    )
    assert np.linalg.norm(np.asarray(explicit)) > 0

    # Non-overlapping jorek channels in RMPBasis remain allowed open-loop.
    disjoint_basis = RMPBasis((c1, c3))
    disjoint_load = disjoint_basis.prepare(state)
    open_loop = disjoint_load.apply(rhs, state.values, 0.0, state.tstep)
    assert np.linalg.norm(np.asarray(open_loop)) > 0

    # DistributedStepper mirrors DeviceStepper.n_rmp_channels.
    dist = prepare_distributed_stepper(
        state,
        devices=jax.local_devices()[:1],
        physics=ReducedMHD(),
        rmp=disjoint_basis,
        batch_size=8,
    )
    assert dist.n_rmp_channels == 2
