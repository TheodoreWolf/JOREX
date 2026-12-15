"""Prescribed magnetic perturbations on a fixed limiter."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import RMP, boundary_nodes, load_namelist, load_restart, prepare_stepper

DATA = Path(__file__).parent / "data/trajectories"


def _drive(name="rmp_303"):
    initial = "exchange_401" if name == "rmp_401" else "wave_303"
    state = load_restart(DATA / initial / "initial.h5")
    return state, load_namelist(DATA / name / "input", state)


@pytest.mark.parametrize("ramp", ["linear", "sigmoid"])
def test_bounded_increments_telescope_even_across_the_start_time(ramp):
    sample = np.ones((4, 3))
    rmp = RMP(sample, sample, start_time=100.0, ramp_up_time=700.0, ramp=ramp)
    times = np.array([0, 50, 103, 201, 750, 1080, 1250], dtype=np.float64)
    steps = jax.jit(jax.vmap(rmp.increment))(times[:-1], np.diff(times))
    assert steps[0] == steps[-1] == 0.0
    assert np.all(steps >= 0)
    assert float(steps.sum()) == pytest.approx(1.0)
    assert float(rmp.increment(0, 450.0)) == pytest.approx(0.5)
    assert float(rmp.increment(0, 1200.0)) == pytest.approx(1.0)
    derivative = jax.jit(jax.grad(lambda dt: rmp.increment(150.0, dt)))(100.0)
    eps = 0.001
    fd = (rmp.increment(150.0, 100.0 + eps) - rmp.increment(150.0, 100.0 - eps)) / (2 * eps)
    np.testing.assert_allclose(derivative, fd, rtol=1.0e-8)
    shallow = replace(rmp, growth_rate=1.0e-30)
    assert float(shallow.increment(100, 200)) == pytest.approx(2 / 7)


def test_spectrum_and_projected_corner_constraints_with_renumbered_nodes():
    state = load_restart(DATA / "rectangle_199/initial.h5")
    # Reverse node storage, preserving vertex encounter order and global DOFs.
    state = replace(
        state,
        boundary=state.boundary[::-1],
        index=state.index[::-1],
        x=state.x[::-1],
        vertex=len(state.x) - 1 - state.vertex,
        values=state.values[::-1],
        deltas=state.deltas[::-1],
    )
    nodes = boundary_nodes(state)
    assert not np.array_equal(nodes, np.sort(nodes))
    assert np.count_nonzero(state.boundary[nodes] == 3) == 4
    table = (np.arange(len(nodes) * 3).reshape(-1, 3) + 1.0) * 1.0e-7
    rmp = RMP(table, -2 * table, first_mode=2, ramp="linear", ramp_up_time=4)
    plan = rmp.prepare(state)
    n = state.index.max() + 1
    expected = np.zeros((n, len(state.fields), state.n_tor))
    for i, node in enumerate(nodes):
        for k, bit in enumerate((3, 1, 2)):
            if state.boundary[node] & bit:
                value = table[i, 0] if k == 0 else table[i, 1:] @ state.x[node, k]
                expected[state.index[node, k], 0, 3:] = np.array([value, -2 * value]) * 2.5e11
    actual = plan.apply(jnp.zeros(expected.size), state.values, 0.0, 1.0)
    np.testing.assert_allclose(actual.reshape(expected.shape), expected, rtol=5.0e-15)


def test_files_spectrum_and_start_time(tmp_path):
    state, cfg = _drive("rmp_second_303")
    assert cfg.rmp.first_slot == 3
    assert cfg.rmp.ramp == "jorek"
    folder = DATA / "rmp_second_303"
    path = tmp_path / "input"
    original = (folder / "input").read_text()
    for file in ("rmp_cos.dat", "rmp_sin.dat"):
        (tmp_path / file).write_text((folder / file).read_text().replace("e", "D"))
    path.write_text(original)
    start = replace(state, t_now=176.0)
    assert load_namelist(path, start).rmp.start_time == 176.0
    (tmp_path / "RMP_start_time.dat").write_text("2.5d1 ! turn on\n")
    assert load_namelist(path, start).rmp.start_time == 25.0
    path.write_text(original.replace("RMP_har_sin_spectrum(1)=5", "RMP_har_sin_spectrum(1)=3"))
    with pytest.raises(ValueError, match="consecutive"):
        load_namelist(path, state)
    with pytest.raises(ValueError, match="exceeds"):
        replace(cfg.rmp, first_mode=3).prepare(state)
    with pytest.raises(ValueError, match="boundary nodes"):
        RMP(np.ones((1, 3)), np.ones((1, 3))).prepare(state)
    with pytest.raises(ValueError, match="finite"):
        replace(cfg.rmp, sine=np.full_like(cfg.rmp.sine, np.nan))
    with pytest.raises(ValueError, match="same shape"):
        replace(cfg.rmp, sine=cfg.rmp.sine[:, :2])
    with pytest.raises(ValueError, match="ramp_up_time"):
        replace(cfg.rmp, ramp_up_time=0)
    with pytest.raises(ValueError, match="Unequal"):
        RMP.from_files(tmp_path / "rmp_cos.dat", tmp_path / "rmp_sin.dat", modes=37)


def test_driven_device_rollout_matches_jorek_and_resolves_the_ramp():
    state, cfg = _drive()
    stepper = prepare_stepper(
        state, batch_size=8, iter_precon=cfg.iter_precon, **cfg.solver_options
    )

    def run(v, d, t0):
        return stepper.rollout(
            v,
            d,
            steps=len(cfg.timesteps),
            dt=cfg.timesteps,
            t0=t0,
            restart_history=True,
            return_stats=True,
        )

    run = jax.jit(run)
    x, _, h, stats = run(state.values, state.deltas, 0.0)
    assert np.all(np.asarray(stats["status"]) == 0)
    with np.load(DATA / "rmp_303/reference.npz") as ref:
        expected = ref["final_values"][:, 1:, :, 0]
        actual = np.asarray(x)[:, 1:, :, 0]
        assert np.linalg.norm(actual - expected) < 1.0e-5 * np.linalg.norm(expected)
        vpar = ref["parallel_velocity"]
        assert np.linalg.norm(np.asarray(h)[..., 6] - vpar) < 1.0e-5 * np.linalg.norm(vpar)
    # Sample values from the independent JOREK HDF5 files, including the
    # first step past nominal saturation and the subsequent cutoff.
    scale = np.array(
        [
            0.0001,
            0.0128627,
            0.0773614,
            0.2988162,
            0.6739070,
            0.9000733,
            0.9712862,
            0.9913038,
            0.9987850,
            1.0034094,
            1.0034094,
            1.0034094,
            1.0034094,
            1.0034094,
        ]
    )
    nodes = boundary_nodes(state)
    for slot, table in enumerate(
        (cfg.rmp.cosine[0], cfg.rmp.sine[0], cfg.rmp.cosine[1], cfg.rmp.sine[1]), 1
    ):
        delta = np.asarray(h)[:, nodes, slot, 0, 0] - state.values[nodes, slot, 0, 0]
        np.testing.assert_allclose(delta, scale[:, None] * table[None, :, 0], rtol=0, atol=4.0e-14)
    _, _, shifted, _ = run(state.values, state.deltas, 300.0)
    fraction = shifted[0, nodes[0], 1, 0, 0] / cfg.rmp.cosine[0, 0, 0]
    assert float(fraction) == pytest.approx(scale[3] - scale[2], abs=1.0e-7)
