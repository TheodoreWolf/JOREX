"""Unit tests for tools/capture_trajectory.py layout and metadata handling."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex import FieldLayout

TOOL = Path(__file__).resolve().parents[1] / "tools/capture_trajectory.py"
_SPEC = importlib.util.spec_from_file_location("capture_trajectory", TOOL)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
capture = _MODULE.capture


def _write_run(
    run_dir: Path,
    layout: FieldLayout,
    *,
    steps: int = 2,
    mark_neutrals: bool | None = None,
    mark_impurities: bool | None = None,
    step_attrs: dict[str, int] | None = None,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "input").write_text("&in1\n/\n")
    n_nodes, n_tor = 3, 3
    rng = np.random.default_rng(1000 * layout.model + layout.n_fields + int(layout.impurities) * 31)
    snapshots = []
    for step in range(steps + 1):
        # Distinct per-field values so any slice mismatch is immediately caught.
        values = rng.normal(size=(layout.n_fields, 4, n_tor, n_nodes))
        for k in range(layout.n_fields):
            values[k] += 10.0 * (k + 1) + 100.0 * step
        snapshots.append(values.T.copy())
        path = run_dir / f"jorek{step:06d}.h5"
        with h5py.File(path, "w") as f:
            if step == 0:
                if mark_neutrals is not None:
                    f.attrs["jorex_neutrals"] = int(mark_neutrals)
                if mark_impurities is not None:
                    f.attrs["jorex_impurities"] = int(mark_impurities)
            elif step_attrs:
                for k, v in step_attrs.items():
                    f.attrs[k] = v
            f.create_dataset("index_now", data=np.array([step], dtype=np.int32))
            f.create_dataset("jorek_model", data=np.array([layout.model], dtype=np.int32))
            f.create_dataset("t_now", data=np.array([float(step)], dtype=np.float64))
            f.create_dataset("xtime", data=np.arange(step + 1, dtype=np.float64))
            f.create_dataset("values", data=values)
            f.create_dataset(
                "energies", data=np.ones((step + 1, 2, n_tor), dtype=np.float64) * (step + 1)
            )
    return snapshots


@pytest.mark.parametrize(
    ("model", "two_t", "neutrals", "impurities", "pass_neutrals", "pass_impurities"),
    [
        # Model 600: (T, rhoimp) — previously mislabeled as (Ti, Te)
        (600, False, False, True, None, True),
        # Model 600: (Ti, Te, rhoimp) — 9 fields with impurities
        (600, True, False, True, None, True),
        # Model 600: (T, rhon) — previously rejected with --neutrals
        (600, False, True, False, True, None),
        # Model 600: (T, rhon, rhoimp) — both extra species
        (600, False, True, True, True, True),
        # Model 750: (T, rhoimp) — 9 fields with impurities
        (750, False, False, True, None, True),
        # Model 750: (Ti, Te, rhoimp) — previously mislabeled as jorex_neutrals=1
        (750, True, False, True, None, True),
        # Model 750: (T, rhon, rhoimp) — both extra species
        (750, False, True, True, True, True),
        # Model 750: (Ti, Te, rhon, rhoimp) — 11 fields
        (750, True, True, True, None, True),
    ],
)
def test_capture_modular_layouts_and_slices(
    tmp_path, model, two_t, neutrals, impurities, pass_neutrals, pass_impurities
):
    layout = FieldLayout.for_model(
        model, two_temperature=two_t, neutrals=neutrals, impurities=impurities
    )
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "out"
    snapshots = _write_run(run_dir, layout, steps=2)

    capture(run_dir, out_dir, neutrals=pass_neutrals, impurities=pass_impurities)

    with h5py.File(out_dir / "initial.h5") as init:
        assert "jorex_neutrals" in init.attrs and bool(init.attrs["jorex_neutrals"]) is neutrals
        assert (
            "jorex_impurities" in init.attrs and bool(init.attrs["jorex_impurities"]) is impurities
        )

    with np.load(out_dir / "reference.npz") as ref:
        expected_steps = np.stack(snapshots[1:], axis=0)
        np.testing.assert_array_equal(ref["values"], expected_steps)
        if two_t:
            np.testing.assert_array_equal(
                ref["temperatures"], expected_steps[..., [layout.ti, layout.te]]
            )
        else:
            assert "temperatures" not in ref
        if layout.vpar is not None:
            np.testing.assert_array_equal(
                ref["parallel_velocity"], expected_steps[..., layout.vpar]
            )
        else:
            assert "parallel_velocity" not in ref
        if neutrals:
            np.testing.assert_array_equal(ref["neutral_density"], expected_steps[..., layout.rhon])
        else:
            assert "neutral_density" not in ref
        if impurities:
            np.testing.assert_array_equal(
                ref["impurity_density"], expected_steps[..., layout.rhoimp]
            )
        else:
            assert "impurity_density" not in ref


def test_capture_preserves_existing_attrs_and_checks_conflicts(tmp_path):
    layout = FieldLayout.for_model(600, two_temperature=False, neutrals=False, impurities=True)
    run_dir = tmp_path / "run_marked"
    _write_run(run_dir, layout, mark_neutrals=False, mark_impurities=True)

    # Without explicit flags, existing HDF5 attributes select the exact layout.
    out_dir = tmp_path / "out_auto"
    capture(run_dir, out_dir)
    with h5py.File(out_dir / "initial.h5") as init:
        assert int(init.attrs["jorex_neutrals"]) == 0
        assert int(init.attrs["jorex_impurities"]) == 1
    with np.load(out_dir / "reference.npz") as ref:
        assert "impurity_density" in ref
        assert "temperatures" not in ref
        assert "neutral_density" not in ref

    # Conflicting flags must raise.
    with pytest.raises(ValueError, match="Neutral layout"):
        capture(run_dir, tmp_path / "conflict_n", neutrals=True)
    with pytest.raises(ValueError, match="Impurity layout"):
        capture(run_dir, tmp_path / "conflict_i", impurities=False)

    # Shared initial checks both neutral and impurity metadata.
    out_shared = tmp_path / "out_shared"
    capture(run_dir, out_shared, shared_initial=out_dir / "initial.h5", impurities=True)
    assert not (out_shared / "initial.h5").exists()

    wrong_shared = tmp_path / "wrong_initial.h5"
    wrong_shared.write_bytes((out_dir / "initial.h5").read_bytes())
    with h5py.File(wrong_shared, "r+") as f:
        f.attrs["jorex_impurities"] = 0
    with pytest.raises(ValueError, match="shared initial"):
        capture(run_dir, tmp_path / "out_bad_shared", shared_initial=wrong_shared)

    # Conflicting attributes on a subsequent step must raise.
    bad_step_run = tmp_path / "run_bad_step"
    _write_run(
        bad_step_run,
        layout,
        mark_neutrals=False,
        mark_impurities=True,
        step_attrs={"jorex_impurities": 0},
    )
    with pytest.raises(ValueError, match="Field layout changed"):
        capture(bad_step_run, tmp_path / "out_bad_step")


def test_capture_cli_impurities_flag(tmp_path):
    layout = FieldLayout.for_model(750, two_temperature=True, neutrals=False, impurities=True)
    run_dir = tmp_path / "cli_run"
    out_dir = tmp_path / "cli_out"
    snapshots = _write_run(run_dir, layout, steps=1)

    result = subprocess.run(
        [sys.executable, str(TOOL), str(run_dir), str(out_dir), "--impurities", "--final-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    with h5py.File(out_dir / "initial.h5") as init:
        assert int(init.attrs["jorex_neutrals"]) == 0
        assert int(init.attrs["jorex_impurities"]) == 1
    with np.load(out_dir / "reference.npz") as ref:
        np.testing.assert_array_equal(ref["final_values"], snapshots[-1])
        np.testing.assert_array_equal(
            ref["temperatures"], snapshots[-1][None, ..., [layout.ti, layout.te]]
        )
        np.testing.assert_array_equal(
            ref["impurity_density"], snapshots[-1][None, ..., layout.rhoimp]
        )
        assert "neutral_density" not in ref
