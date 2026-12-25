"""Force balance, safeguarded corrections, rejection and implicit sensitivities."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import bsr_matrix

from jorex import (
    AdaptiveTime,
    FullMHD,
    NewtonOptions,
    Solve,
    SolverSession,
    advance,
    advance_adaptive,
    load_namelist,
    load_restart,
    prepare_stepper,
)
from jorex.solvers.linear import LinearSolveError
from jorex.solvers.newton import solve_newton, solve_newton_device
from jorex.solvers.radial import partition

DATA = Path(__file__).parent / "data/trajectories"


@pytest.mark.parametrize(
    "bad",
    [
        {"rtol": 0.0},
        {"rtol": 1.0},
        {"gamma": np.nan},
        {"alpha": -1},
        {"max_backtracks": -1},
        {"max_iterations": True},
        {"max_iterations": 0},
        {"jorek_linear_residual": 1},
    ],
)
def test_newton_policy(bad):
    with pytest.raises(ValueError):
        NewtonOptions(**bad)


def _problem():
    # Eight independent copies of x + x^3 = 10. Starting at zero the
    # undamped predictor is 10 and the positive root is 2.
    state = SimpleNamespace(
        values=np.zeros((1, 1, 1, 8)),
        deltas=np.zeros((1, 1, 1, 8)),
        fields=tuple(range(8)),
        index=np.array([[0]]),
        model=710,
        n_tor=1,
    )
    matrix = bsr_matrix(np.eye(8), blocksize=(8, 8))
    return state, matrix


def test_backtracking_and_zero_rhs():
    fake, matrix = _problem()
    # Use an actual immutable restart with one independent test block.
    state = replace(
        load_restart(DATA / "nonlinear_710/initial.h5"),
        values=fake.values,
        deltas=fake.deltas,
        n_tor=1,
        index=fake.index,
    )
    phys = FullMHD(theta=1.0)

    def assemble(s, p):
        x = s.values.ravel()
        return s, bsr_matrix(np.diag(1 + 3 * p.theta * x**2), blocksize=(8, 8)), 10 - x**3

    def solve(m, b, *args):
        return Solve(
            np.asarray(b) / m.diagonal(),
            1,
            float(np.linalg.norm(b)),
            0.0,
            correction_iterations=(2,),
        )

    def run(options, rhs):
        return solve_newton(state, phys, matrix, rhs, options, assemble, solve, False)

    result = run(NewtonOptions(rtol=1.0e-11), np.full(8, 10.0))
    assert result.newton.damping[0] == 0.25
    assert np.all(np.diff(result.newton.relative_residuals) < 0)
    assert result.correction_iterations == (2,) * result.iterations
    np.testing.assert_allclose(result.increment, 2.0, rtol=1.0e-11)
    with pytest.raises(LinearSolveError, match="line search"):
        run(NewtonOptions(max_backtracks=1), np.full(8, 10.0))
    result = run(NewtonOptions(), np.zeros(8))
    assert result.iterations == 0 and result.newton.relative_residuals == (0.0,)


@pytest.mark.parametrize("krylov", ["gmres", "fgmres", "bicgstab"])
def test_device_root_derivative_and_rejection(krylov):
    _, matrix = _problem()
    rings, pad, slots = partition(matrix, 1)
    stepper = SimpleNamespace(
        slots=jax.device_put(slots),
        rings=rings,
        pad=pad,
        ring_blocks=1,
        model=710,
        n_fields=8,
        n_rows=1,
        n_tor=1,
        block_width=8,
        mode_families=None,
        cols=jnp.zeros(1, jnp.int32),
        gather=jnp.zeros((1, 1), jnp.int32),
        gmres_restart=5,
        krylov=krylov,
        max_iter=12,
        linear_run=False,
        gmres_rtol=1.0e-11,
        transpose_rtol=None,
        newton=NewtonOptions(rtol=1.0e-11),
        _unpack_increment=lambda dx: dx,
    )

    def assemble(x, d, load, prev, width, phys):
        return jnp.diag(1 + 3 * phys.theta * x**2)[None], load - x**3, width

    stepper._assemble_step = assemble
    phys = FullMHD(theta=1.0)
    zeros = jnp.zeros(8)

    def run(load):
        data, rhs, _ = assemble(zeros, zeros, load, None, 0.0, phys)
        x, stats = solve_newton_device(stepper, zeros, zeros, load, None, 0.0, phys, data, rhs)
        return x[0], stats

    (value, stats), grad = jax.jit(jax.value_and_grad(run, has_aux=True))(10.0)
    np.testing.assert_allclose(value, 2.0, rtol=1.0e-11)
    np.testing.assert_allclose(grad, 1 / 13, rtol=1.0e-10)
    assert stats[2] == 0 and stats[3] > 1 and stats[4] <= 1.0e-11 and stats[5] == 0
    vals = jax.jit(jax.vmap(lambda b: jax.jvp(lambda x: run(x)[0], (b,), (1.0,))))(
        jnp.array([0.0, 10.0])
    )
    np.testing.assert_allclose(vals[0], [0.0, 2.0], atol=1.0e-10)
    np.testing.assert_allclose(vals[1], [1.0, 1 / 13], atol=1.0e-10)
    stepper.newton = NewtonOptions(max_iterations=1)
    x, stats = run(10.0)
    assert jnp.isnan(x) and stats[2] == 7


def _tearing():
    state = load_restart(DATA / "tearing_199/initial.h5")
    config = load_namelist(DATA / "newton_199/input", state)
    options = config.solver_options
    options["newton"] = NewtonOptions()
    return state, config, options


def test_rejected_predictor_rolls_back_and_retries():
    state, _, options = _tearing()
    session = SolverSession(22)
    before = session.reuse_history()
    options.update(
        batch_size=8,
        restart_history=True,
        solver_session=session,
        newton=NewtonOptions(max_iterations=1, rtol=5.0e-7),
    )
    with pytest.raises(LinearSolveError, match="after 1 corrections"):
        advance(state, tstep=100.0, **options)
    assert session.reuse_history() == before
    recovered, info, attempts = advance_adaptive(
        state, tstep=100.0, control=AdaptiveTime(max_retries=3), **options
    )
    assert attempts == 2 and recovered.tstep == 50.0 and recovered.t_now == state.t_now + 50.0
    assert recovered.index_now == state.index_now + 1 and session.factorizations == 1
    assert info.newton.relative_residuals[-1] <= 5.0e-7
    assert info.newton.damping == (1.0,)


def test_force_balance_on_gear_trajectory():
    state, cfg, options = _tearing()
    stepper = prepare_stepper(state, batch_size=8, iter_precon=cfg.iter_precon, **options)

    def run(values, deltas):
        return stepper.rollout(
            values,
            deltas,
            dt=cfg.timesteps,
            steps=len(cfg.timesteps),
            restart_history=True,
            return_stats=True,
        )

    _, delta, history, stats = jax.jit(run)(state.values, state.deltas)
    assert np.all(np.asarray(stats["status"]) == 0)
    assert np.all(np.asarray(stats["newton_iterations"]) == 2)
    assert np.max(stats["newton_relative_residual"]) <= options["newton"].rtol
    assert stats["factorizations"] == 1
    np.testing.assert_array_equal(stats["correction_iterations"], 0)

    session = SolverSession(cfg.iter_precon, cfg.max_steps_no_update)
    with np.load(DATA / "newton_199/reference.npz") as ref:
        expected = ref["final_values"]
    for i, length in enumerate(cfg.timesteps):
        state, info = advance(
            state,
            batch_size=8,
            tstep=length,
            solver_session=session,
            restart_history=i == 0,
            check_linear_residual=True,
            **options,
        )
        assert info.newton.relative_residuals[-1] <= options["newton"].rtol
        assert info.iterations == sum(info.newton.linear_iterations)
        # A converged nonlinear step need not solve the predictor equation.
        assert info.linear_residual.relative > options["newton"].rtol
        error = np.linalg.norm(history[i, :, 1:] - state.values[:, 1:])
        assert error < 2.0e-6 * np.linalg.norm(state.values[:, 1:])
    assert np.linalg.norm(delta - state.deltas) < 1.0e-6 * np.linalg.norm(state.deltas)
    # Compare signed non-axisymmetric flux on the same four-step Fortran run.
    error = np.linalg.norm(state.values[:, 1:, :, 0] - expected[:, 1:, :, 0])
    assert error < 0.005 * np.linalg.norm(expected[:, 1:, :, 0])
