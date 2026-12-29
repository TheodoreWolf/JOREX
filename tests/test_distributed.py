"""Spatial row and Fourier family redistribution on two local JAX devices."""

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from jorex import (
    ModeFamilies,
    compare_trajectory,
    load_namelist,
    load_restart,
    modal_energies,
    prepare_distributed_stepper,
)

DATA = Path(__file__).parent / "data/trajectories"
two_devices = pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="Use JAX_NUM_CPU_DEVICES=2 JAX_PLATFORMS=cpu or two GPUs",
)


def test_reject_invalid_mesh_and_missing_families():
    state = load_restart(DATA / "axisymmetric_199/initial.h5")
    device = jax.local_devices()[0]
    for devices in ([], [device, device]):
        with pytest.raises(ValueError, match="distinct local"):
            prepare_distributed_stepper(state, devices=devices)
    if jax.local_device_count() >= 2:
        with pytest.raises(ValueError, match="one mode family"):
            prepare_distributed_stepper(state, devices=jax.local_devices()[:2])


@two_devices
@pytest.mark.parametrize("case", ["polar_710", "tearing_199"])
def test_sharded_fortran_trajectory(case):
    # Five slots across two devices exercise padded family and row batches.
    root = DATA / case
    state = load_restart(root / "initial.h5")
    config = load_namelist(root / "input", state)
    solver = prepare_distributed_stepper(
        state, devices=jax.local_devices()[:2], batch_size=6, **config.solver_options
    )
    assert max(solver.exchange.elements) < len(state.vertex)
    assert len(solver.shard.cols.addressable_shards) == 2
    assert min(solver.communication().values()) > 0

    @jax.jit
    def step(v, d, dt, history):
        return solver.step(v, d, dt, history=history, return_info=True, return_history=True)

    values, deltas = state.values, state.deltas
    history = solver.initial_history(restart_history=config.restart)
    failed_v, failed_d, failed_history, failure = step(values, deltas, 0.0, history)
    assert int(failure["status"]) != 0
    assert np.isnan(failed_v).all() and np.isnan(failed_d).all()
    assert failed_history.has_previous == history.has_previous
    assert np.isnan(failed_history.previous_dt)
    assert np.isnan(failed_history.initial_flux_width)
    assert np.isnan(failed_history.time)
    actual = []
    with np.load(root / "reference.npz") as data:
        for dt, time, energy in zip(config.timesteps, data["times"], data["energies"], strict=True):
            values, deltas, history, info = step(values, deltas, dt, history)
            assert int(info["status"]) == 0
            assert float(info["verified_residual"]) < 1e-8
            assert float(history.time) == time
            actual.append(replace(state, t_now=time, values=np.asarray(values)))
            reference = np.column_stack((energy[:, 0], energy[:, 1::2] + energy[:, 2::2]))
            np.testing.assert_allclose(modal_energies(actual[-1]), reference, rtol=1e-3, atol=0)
        if "values" in data:
            expected = [replace(s, values=v) for s, v in zip(actual, data["values"], strict=True)]
        else:
            actual = actual[-1:]
            expected = [replace(actual[0], values=data["final_values"])]
    comparison = compare_trajectory(actual, expected)
    print(case, comparison.assert_matches(rtol=1e-3))


@two_devices
@pytest.mark.parametrize("spatial", ["graph", "patches", "dissection"])
def test_weighted_overlap_matches_dense_solve(spatial):
    from types import SimpleNamespace

    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from jorex.solvers import distributed
    from jorex.solvers.assembly import _layout
    from jorex.solvers.device_assembly import DeviceBSR
    from jorex.solvers.radial import partition

    # One fused row creates a 7/8 split and different block counts.
    index = np.arange(16, dtype=np.int32).reshape(4, 4)
    index[-1, -1] = 0
    grid = SimpleNamespace(
        n_tor=3,
        fields=range(6),
        full_mhd=False,
        index=index,
        boundary=np.zeros(4, np.int32),
        vertex=np.arange(4)[None],
    )
    layout = _layout(grid, False, False)
    groups = ModeFamilies(((0, 1), (0, 2)), weights=(0.3, 0.7))
    if spatial == "patches":
        groups = groups.with_subdomains(5, 2)
    if spatial == "dissection":
        groups = groups.with_dissection(8)

    rng = np.random.default_rng(18)
    n = len(layout.indptr) - 1
    a = rng.normal(size=(n * 18, n * 18)) + 100 * np.eye(n * 18)
    b = rng.normal(size=len(a))
    blocks = a.reshape(n, 18, n, 18).swapaxes(1, 2).reshape(-1, 18, 18)
    matrix = DeviceBSR(blocks, layout.cols, layout.indptr)
    _, _, plan = partition(matrix, mode_families=groups)
    shard, exchange, rows = distributed.partition(layout, groups, 2, 1)
    padded = np.zeros((len(shard.cols), 18, 18))
    padded[exchange.unpad] = blocks

    def run(data, local, rhs):
        return distributed.solve(
            data,
            rhs,
            local,
            rows,
            exchange,
            plan,
            groups,
            restart=24,
            max_iter=80,
            rtol=1e-12,
            atol=1e-36,
        )

    axis = distributed.AXIS
    sharded = jax.jit(
        jax.shard_map(
            run,
            mesh=Mesh(np.array(jax.local_devices()[:2]), (axis,)),
            in_specs=(P(axis), P(axis), P()),
            out_specs=P(),
            check_vma=False,
        )
    )
    result = sharded(padded, shard, b)
    assert int(result.status) == 0 and float(result.verified) < 1e-11
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), rtol=1e-9, atol=1e-13)
    assert int(sharded(np.zeros_like(padded), shard, b).status) != 0
    if spatial == "graph":

        def loss(data, rhs):
            x = sharded(data, shard, rhs).x
            return 0.5 * (x @ x)

        da, db = jax.jit(jax.grad(loss, argnums=(0, 1)))(padded, b)
        x = np.linalg.solve(a, b)
        adjoint = np.linalg.solve(a.T, x)
        np.testing.assert_allclose(db, adjoint, rtol=1e-9, atol=1e-15)
        expected = -np.outer(adjoint, x).reshape(n, 18, n, 18).swapaxes(1, 2)
        np.testing.assert_allclose(da[exchange.unpad], expected.reshape(blocks.shape), atol=1e-15)


@two_devices
def test_distributed_failed_solve_preserves_invalid_history_and_weighted_verification():
    state = load_restart(DATA / "tearing_199/initial.h5")
    cfg = load_namelist(DATA / "tearing_199/input", state)
    devices = jax.local_devices()[:2]
    # A positive-timestep iteration limit failure must mask fields and history
    # rather than advancing time or establishing Gear history.
    failing = prepare_distributed_stepper(
        state,
        devices=devices,
        physics=cfg.physics,
        batch_size=8,
        max_iter=1,
        gmres_restart=1,
        gmres_rtol=1e-15,
    )
    hist0 = failing.initial_history()._replace(has_previous=jax.numpy.bool_(False))
    v, d, hist1, info = failing.step(
        state.values, state.deltas, dt=0.1, history=hist0, return_history=True, return_info=True
    )
    assert int(info["status"]) != 0
    assert np.isnan(np.asarray(v)).all() and np.isnan(np.asarray(d)).all()
    assert np.isnan(float(hist1.time)) and np.isnan(float(hist1.previous_dt))
    assert not bool(hist1.has_previous)

    # Imbalanced weights on an identity matrix must not silently confirm a bad first pass.
    from types import SimpleNamespace

    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from jorex.solvers import distributed
    from jorex.solvers.assembly import _layout
    from jorex.solvers.device_assembly import DeviceBSR
    from jorex.solvers.radial import partition

    groups = ModeFamilies(((0,), (1, 2)), weights=(2.0, 1.0e-10))
    grid = SimpleNamespace(
        n_tor=3,
        fields=range(6),
        full_mhd=False,
        index=np.arange(16, dtype=np.int32).reshape(4, 4),
        boundary=np.zeros(4, np.int32),
        vertex=np.arange(4)[None],
    )
    layout = _layout(grid, False, False)
    n = len(layout.indptr) - 1
    eye = np.eye(n * 18)
    blocks = eye.reshape(n, 18, n, 18).swapaxes(1, 2).reshape(-1, 18, 18)
    matrix = DeviceBSR(blocks, layout.cols, layout.indptr)
    _, _, plan = partition(matrix, mode_families=groups)
    shard, exchange, rows = distributed.partition(layout, groups, 2, 1)
    padded = np.zeros((len(shard.cols), 18, 18))
    padded[exchange.unpad] = blocks
    b = np.ones(n * 18)

    def run(data, local, rhs):
        return distributed.solve(
            data,
            rhs,
            local,
            rows,
            exchange,
            plan,
            groups,
            restart=4,
            max_iter=20,
            rtol=1e-8,
            atol=1e-36,
        )

    axis = distributed.AXIS
    sharded = jax.jit(
        jax.shard_map(
            run,
            mesh=Mesh(np.array(devices), (axis,)),
            in_specs=(P(axis), P(axis), P()),
            out_specs=P(),
            check_vma=False,
        )
    )
    res = sharded(padded, shard, b)
    assert int(res.status) == 0 and np.any(np.asarray(res.corrections) > 0)
    np.testing.assert_allclose(np.asarray(res.x), b, rtol=1e-12)
