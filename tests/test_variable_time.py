"""Compare changed timesteps to independent Fortran checkpoints, including Gear history."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD, GearStep
from jorex.solvers.linear import SolverSession
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("case", ["gear", "reduced"])
def test_changed_step_against_fortran(case):
    gear = case == "gear"
    p = FullMHD(two_rank=True, theta=1.0, zeta=0.5) if gear else None
    dt = (125.0, 250.0, 250.0) if gear else (1500.0,)
    setup = DATA / ("kink_begin.h5" if gear else "tear_begin.h5")
    state = expected = load_restart(setup)
    session = SolverSession(iter_precon=10 if gear else 22)
    with np.load(DATA / "variable_steps.npz") as oracle:
        for j, step in enumerate(dt):
            state, info = advance(
                state,
                physics=p,
                solver_session=session,
                tstep=step,
                batch_size=8,
                check_linear_residual=True,
                require_positive=True,
            )
            k = expected.index_now + 1
            delta = oracle[case + str(k)]
            expected = replace(
                expected,
                index_now=k,
                t_now=expected.t_now + step,
                tstep=step,
                values=expected.values + delta,
                deltas=delta,
            )
            assert session.factorizations == min(j + 1, 2)
            assert info.iterations == ((2, 2, 6)[j] if gear else 45)
            observed = compare_step(state, expected, atol=1e-10, b1_rtol=1e-6)
            print(case, k, info.iterations, observed)


def test_gear_normalization_uses_the_saved_step():
    terms = GearStep.from_steps(0.5, 125.0, 300.0)
    assert terms.zeta == 125.0 / 425.0
    assert terms.previous == 300.0
    assert terms.history(1.5, 125.0) == 1.5 * terms.zeta * 125.0 / 300.0
    assert GearStep.from_steps(0.5, 250.0, 125.0).zeta == 2 / 3


def test_decimal_gear_restart_against_fortran():
    start = load_restart(DATA / "kink_ramp17.h5")
    assert start.tstep == 0.01 and start.restart_tstep == 0.009999999999999995
    params = FullMHD(two_rank=True, theta=1.0, zeta=0.5)
    session = SolverSession(iter_precon=10)
    state, result = advance(
        start, physics=params, batch_size=8, solver_session=session, restart_history=True
    )
    assert result.iterations == 1
    with np.load(DATA / "variable_steps.npz") as oracle:
        delta = oracle["ramp18"]
    expected = replace(
        start, index_now=18, t_now=start.t_now + 0.01, values=start.values + delta, deltas=delta
    )
    print("ramp", compare_step(state, expected, atol=1e-15))
