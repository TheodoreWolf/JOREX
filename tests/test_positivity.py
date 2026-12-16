"""Continuous positivity checks on cubic fields and the timestep transaction."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import cli
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step, write_checkpoint
from jorex.models.model710 import FullMHD
from jorex.solvers.linear import SolverSession
from jorex.solvers.positivity import PositivityError, positive_bounds
from jorex.stepping import timestep

DATA = Path(__file__).parent / "data"


def constant():
    base = load_restart(DATA / "tear710_initial.h5")
    values = np.zeros_like(base.values[:4])
    values[:, 0, 0, -2:] = 1
    return replace(
        base,
        values=values,
        vertex=np.arange(4)[None],
        size=np.ones((1, 4, 4)),
    )


@pytest.mark.parametrize("name", ["tear_begin", "kink_linear0", "tear710_initial", "tear710_step1"])
def test_saved_states(name):
    bounds = positive_bounds(load_restart(DATA / f"{name}.h5"))
    assert bounds.density > 0 and bounds.temperature > 0


def test_between_planes():
    state = constant()
    state.values[:, 1:, 0, -1] = 0.5
    actual = positive_bounds(state)
    assert 0.999999999999 < actual.density <= 1
    assert 0.29289321881344 < actual.temperature <= 1 - np.sqrt(0.5)
    # Even the lowest cardinal value is positive. The minimum over the circle is negative.
    state.values[:, 1:, 0, -1] = 0.8
    with pytest.raises(PositivityError, match="Negative temperature.*element 1"):
        positive_bounds(state)


def test_subdivision_interior_and_nonuniform_phase():
    x = constant()
    # Density = (s - 1/2)^2 + 0.01. A negative interior Bernstein
    # coefficient needs subdivision before positivity can be proved.
    x.values[:, 0, 0, -2] = 0.26
    x.values[:, 0, 1, -2] = -1 / 3
    assert 0.009999999999 < positive_bounds(x).density <= 0.010000000001
    # Now the density dips below zero only between Gauss nodes.
    x.values[:, 0, 0, -2] = 0.24
    with pytest.raises(PositivityError, match="Negative density.*0.5"):
        positive_bounds(x)
    # A sign change of the cosine term gives control values 0, +2, -2, 0.
    # On the element its magnitude never exceeds 1/sqrt(3).
    x = constant()
    x.values[:, 1, 1, -2] = [2, -2, -2, 2]
    assert 0 < positive_bounds(x).density <= 1 - 1 / np.sqrt(3)


def test_unresolved_is_distinct_from_negative():
    x = constant()
    x.values[:, 0, 0, -1] = 0
    with pytest.raises(PositivityError, match="Could not establish"):
        positive_bounds(x)
    x.values[0, 0, 0, -1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        positive_bounds(x)
    with pytest.raises(ValueError, match="cosine/sine"):
        positive_bounds(replace(x, n_tor=5))


def test_input_and_output_rejection_do_not_consume_a_step(monkeypatch):
    x = load_restart(DATA / "tear710_initial.h5")
    session = SolverSession(iter_precon=10)
    before = session.reuse_history()
    args = {"physics": FullMHD.tearing(two_rank=True), "batch_size": 8, "solver_session": session}
    invalid = replace(x, values=x.values.copy())
    invalid.values[:, 0, 0, -2] = -1
    with pytest.raises(PositivityError, match="Negative density"):
        timestep.advance(invalid, require_positive=True, **args)
    assert session.reuse_history() == before

    unpack = timestep.unpack_increment

    def spoil(*a, **kw):
        delta = unpack(*a, **kw).copy()
        delta[:, 0, 0, -1] = -10
        return delta

    with monkeypatch.context() as patch:
        patch.setattr(timestep, "unpack_increment", spoil)
        with pytest.raises(PositivityError, match="Negative temperature"):
            timestep.advance(x, require_positive=True, **args)
    assert session.reuse_history() == before
    result, info = timestep.advance(x, require_positive=True, **args)
    reference, other = timestep.advance(
        x, **dict(args, solver_session=SolverSession(iter_precon=10))
    )
    compare_step(result, reference, atol=0)
    assert info.iterations == other.iterations
    assert session.factorizations == 1


def test_cli_refuses_invalid_input(monkeypatch, tmp_path):
    x = load_restart(DATA / "tear_begin.h5")
    x.values[:, 0, 0, -1] = -1
    path = tmp_path / "start.h5"
    write_checkpoint(path, x)
    out = tmp_path / "next.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(path),
            "--case",
            "tear_circ_199",
            "--require-positive",
            "--output",
            str(out),
        ],
    )
    with pytest.raises(PositivityError, match="Negative temperature"):
        cli.main()
    assert not out.exists()
