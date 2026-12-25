"""Tests for CLI verified residual reporting and atomic rolling checkpoints."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex import cli
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.solvers.linear import LinearSolveError, Solve
from jorex.stepping.stepper import StepRejected

DATA = Path(__file__).parent / "data"


def _fake_step(state, *, scale=1.0e-4):
    """Build a valid consecutive Restart without running a full PDE solve."""
    dt = state.tstep
    t_next = state.t_now + dt
    delta = np.zeros_like(state.deltas)
    # Perturb a non-axis, non-boundary n=1 entry gently so positivity and mesh stay valid.
    delta[0, 1, 0, 0] = scale
    flux_width = state.initial_flux_width
    if state.full_mhd and flux_width is None:
        flux_width = float(np.ptp(state.values[:, 0, 0, 0]))
    updated = replace(
        state,
        values=state.values + delta,
        deltas=delta,
        t_now=t_next,
        index_now=state.index_now + 1,
        initial_flux_width=flux_width,
        restart_tstep=None,
    )
    info = Solve(
        increment=np.zeros(1),
        iterations=3,
        initial_residual=1.0,
        residual=1.0e-9,
        verified_residual=2.5e-9,
        correction_iterations=(4, 2),
    )
    return updated, info


def test_cli_reports_verified_residual(tmp_path, monkeypatch, capsys):
    ckpt = tmp_path / "rolling.h5"
    out = tmp_path / "final.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710",
            "--physics",
            str(DATA.parents[1] / "tools/kink710/linear.toml"),
            "--batch-size",
            "8",
            "--steps",
            "1",
            "--check-linear-residual",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
        ],
    )
    cli.main()
    stdout = capsys.readouterr().out
    fields = dict(item.split("=") for item in stdout.split() if "=" in item)
    assert float(fields["relative_preconditioned_residual"]) < 1.0e-8
    assert float(fields["verified_relative_residual"]) < 1.0e-8
    assert float(fields["assembled_relative_residual"]) < 1.0e-8
    assert "automatic_corrections" not in fields
    expected = load_restart(DATA / "kink_linear1.h5")
    compare_step(load_restart(ckpt), expected, atol=1.0e-15)
    compare_step(load_restart(out), load_restart(ckpt), atol=0)
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("exc_cls", [LinearSolveError, StepRejected])
def test_cli_checkpoint_preserves_last_accepted_step_on_failure(tmp_path, monkeypatch, exc_cls):
    initial = load_restart(DATA / "kink_linear0.h5")
    step1, info1 = _fake_step(initial)
    calls = {"n": 0}

    def fake_advance(state, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return step1, info1
        raise exc_cls("simulated failure on step 2")

    monkeypatch.setattr(cli, "advance", fake_advance)
    ckpt = tmp_path / "rolling.h5"
    out = tmp_path / "final.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710",
            "--steps",
            "2",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
        ],
    )
    with pytest.raises(exc_cls, match="simulated failure"):
        cli.main()
    assert ckpt.exists()
    assert not out.exists()
    compare_step(load_restart(ckpt), step1, atol=0)
    assert list(tmp_path.glob("*.tmp")) == []


def test_cli_checkpoint_written_before_reference_assertion(tmp_path, monkeypatch):
    initial = load_restart(DATA / "kink_linear0.h5")
    ref = load_restart(DATA / "kink_linear1.h5")
    step1, info1 = _fake_step(initial, scale=1.0e-2)
    step1 = replace(step1, initial_flux_width=ref.initial_flux_width)
    monkeypatch.setattr(cli, "advance", lambda state, **kwargs: (step1, info1))
    ckpt = tmp_path / "rolling.h5"
    out = tmp_path / "final.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710",
            "--steps",
            "1",
            "--reference",
            str(DATA / "kink_linear1.h5"),
            "--atol",
            "0",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
        ],
    )
    with pytest.raises(AssertionError):
        cli.main()
    assert ckpt.exists()
    assert not out.exists()
    compare_step(load_restart(ckpt), step1, atol=0)


def test_cli_checkpoint_atomic_replace_leaves_previous_intact_on_write_error(
    tmp_path, monkeypatch, capsys
):
    initial = load_restart(DATA / "kink_linear0.h5")
    step1, info1 = _fake_step(initial, scale=1.0e-4)
    step2, info2 = _fake_step(step1, scale=2.0e-4)
    steps = iter([(step1, info1), (step2, info2)])
    monkeypatch.setattr(cli, "advance", lambda state, **kwargs: next(steps))

    real_write = cli.write_checkpoint
    writes = {"n": 0}

    def failing_write(path, current):
        writes["n"] += 1
        if writes["n"] == 2:
            Path(path).write_bytes(b"partial-corrupt-data")
            raise OSError("simulated disk full")
        real_write(path, current)

    monkeypatch.setattr(cli, "write_checkpoint", failing_write)
    ckpt = tmp_path / "rolling.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710",
            "--steps",
            "2",
            "--checkpoint",
            str(ckpt),
        ],
    )
    with pytest.raises(OSError, match="disk full"):
        cli.main()
    stdout = capsys.readouterr().out
    assert "verified_relative_residual=2.500000000e-09" in stdout
    assert "automatic_corrections=2 automatic_correction_iterations=6" in stdout
    assert ckpt.exists()
    compare_step(load_restart(ckpt), step1, atol=0)
    assert list(tmp_path.glob("*.tmp")) == []


def test_cli_checkpoint_jorek_format_accumulates_and_survives_later_failure(tmp_path, monkeypatch):
    initial = load_restart(DATA / "kink_linear0.h5")
    step1, info1 = _fake_step(initial, scale=1.0e-4)
    step2, info2 = _fake_step(step1, scale=2.0e-4)
    calls = {"n": 0}

    def fake_advance(state, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return step1, info1
        if calls["n"] == 2:
            return step2, info2
        raise LinearSolveError("step 3 failed")

    monkeypatch.setattr(cli, "advance", fake_advance)
    ckpt = tmp_path / "jorek_rolling.h5"
    out = tmp_path / "jorek_final.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710",
            "--steps",
            "3",
            "--output-format",
            "jorek",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
        ],
    )
    with pytest.raises(LinearSolveError, match="step 3 failed"):
        cli.main()
    assert ckpt.exists()
    assert not out.exists()
    compare_step(load_restart(ckpt), step2, atol=0)
    with h5py.File(ckpt) as f:
        assert f["RCS_version"][0] == b"JOREX"
        np.testing.assert_allclose(f["xtime"][:], [step1.t_now, step2.t_now], rtol=0, atol=0)
        assert f["energies"].shape == (2, 2, initial.n_tor)
        assert np.isfinite(f["dWmag_tot_dt"][0])
    assert list(tmp_path.glob("*.tmp")) == []

    # Also verify --output-format jorek works with --checkpoint alone (no --output).
    solo_ckpt = tmp_path / "jorek_solo.h5"
    solo_steps = iter([(step1, info1), (step2, info2)])
    monkeypatch.setattr(cli, "advance", lambda state, **kwargs: next(solo_steps))
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "kink_linear0.h5"),
            "--case",
            "kink_circ_710",
            "--steps",
            "2",
            "--output-format",
            "jorek",
            "--checkpoint",
            str(solo_ckpt),
        ],
    )
    cli.main()
    compare_step(load_restart(solo_ckpt), step2, atol=0)
    with h5py.File(solo_ckpt) as f:
        assert f["xtime"].shape == (2,)


def test_cli_checkpoint_validation(tmp_path, monkeypatch):
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"keep-me")
    base = [
        "jorex",
        str(DATA / "kink_linear0.h5"),
        "--case",
        "kink_circ_710",
        "--steps",
        "1",
    ]
    bad_argvs = [
        [*base, "--checkpoint", str(existing)],
        [*base, "--checkpoint", str(tmp_path / "same.h5"), "--output", str(tmp_path / "same.h5")],
        [*base, "--checkpoint", str(tmp_path / "same.vtk"), "--vtk", str(tmp_path / "same.vtk")],
        [*base, "--checkpoint", str(tmp_path / "missing_dir" / "ckpt.h5")],
    ]
    for argv in bad_argvs:
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
    assert existing.read_bytes() == b"keep-me"
