"""Fortran-compatible restarts, integral histories, and continued time stepping."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from jorex import FullMHD, JorekHistory, compare_step, load_namelist, load_restart, write_checkpoint
from jorex.cli import main

DATA = Path(__file__).parent / "data"
TRAJ = DATA / "trajectories"


def _compare_layout(path, reference):
    with h5py.File(path) as f, h5py.File(reference) as ref:
        assert set(f) == set(ref)
        for key in ref:
            assert f[key].shape == ref[key].shape, key
            assert f[key].dtype == ref[key].dtype, key
        for name in (
            "axis_node",
            "neighbours",
            "index",
            "vertex",
            "n_dof",
            "freeboundary",
            "treat_axis",
        ):
            np.testing.assert_array_equal(f[name], ref[name])
        for name in ("sqrt_mu0_rho0", "sqrt_mu0_over_rho0", "t_norm"):
            np.testing.assert_allclose(f[name], ref[name], rtol=1.0e-14)


@pytest.mark.parametrize(
    ("folder", "kind"),
    [
        ("wave_303", "polar"),
        ("square_polar_199", "hybrid"),
        ("rectangle_199", "rectangle"),
        ("nonlinear_710", "polar"),
        ("exchange_401", "polar"),
    ],
)
def test_native_initial_mesh(tmp_path, folder, kind):
    source = TRAJ / folder / "initial.h5"
    state = load_restart(source)
    config = load_namelist(source.parent / "input", state)
    output = tmp_path / "jorek_restart.h5"
    JorekHistory(state, config, source=source).write(output)
    compare_step(load_restart(output), state, atol=0)
    with h5py.File(output) as h, h5py.File(source) as ref:
        assert set(h) == set(ref)
        for key in ("axis_node", "neighbours", "n_dof", "parents", "vertex", "index", "axis_dof"):
            np.testing.assert_array_equal(h[key], ref[key])
        assert np.any(h["axis_node"][:] == b"T") == (kind == "polar")
        assert h["central_density"][0] == config.central_density
        assert h["freeboundary"].dtype == np.dtype("S1")
        assert "xtime" not in h


def test_volume_only_history(tmp_path):
    from jorex import ReducedMHD

    source = DATA / "tear_begin.h5"
    first = load_restart(source)
    last = load_restart(DATA / "tear_end.h5")
    with pytest.raises(ValueError, match="explicit physics"):
        JorekHistory(first, source=source, balances=True)
    with pytest.raises(TypeError, match="balances"):
        JorekHistory(first, source=source, balances="no")
    histories = []
    for enabled in (True, False):
        history = JorekHistory(first, physics=ReducedMHD.tearing(), source=source, balances=enabled)
        history.append(last)
        output = tmp_path / f"history_{enabled}.h5"
        history.write(output)
        with h5py.File(output) as f:
            assert bool(np.isfinite(f["Magwork_tot_t"][-1])) is enabled
            histories.append(f["thermal_tot_t"][:])
    np.testing.assert_array_equal(*histories)


def test_resume_with_history(tmp_path):
    source = DATA / "tear_begin.h5"
    first = load_restart(source)
    last = load_restart(DATA / "tear_end.h5")
    history = JorekHistory(first, source=source)
    history.append(last)
    output = tmp_path / "jorek_restart.h5"
    history.write(output)
    compare_step(load_restart(output), last, atol=0)
    with pytest.raises(FileExistsError):
        history.write(output)
    _compare_layout(output, DATA / "tear_end.h5")
    with h5py.File(output) as f, h5py.File(source) as orig, h5py.File(DATA / "tear_end.h5") as ref:
        for name in ("xtime", "energies", "psi_axis_t", "thermal_tot_t", "heat_src_tot_t"):
            np.testing.assert_array_equal(f[name][:-1], orig[name][:])
        for key in (
            "xtime",
            "energies",
            "E_tot_t",
            "thermal_tot_t",
            "Wmag_tot_t",
            "current_t",
            "density_tot_t",
            "kin_perp_tot_t",
            "area_t",
            "volume_t",
            "psi_axis_t",
            "helicity_tot_t",
            "beta_p_t",
            "beta_t_t",
            "li3_tot_t",
        ):
            np.testing.assert_allclose(
                f[key][-1], ref[key][-1], rtol=1.0e-8, atol=1.0e-26, err_msg=key
            )
        assert np.isnan(f["heat_src_tot_t"][-1])
        assert "missing" in f["heat_src_tot_t"].attrs


def test_initial_flux_preserved_on_fortran_restart(tmp_path):
    initial = load_restart(DATA / "tear710_initial.h5")
    physics = FullMHD.tearing()
    history = JorekHistory(initial, physics=physics)
    for name in ("tear710_step1", "tear710_restart2"):
        source = DATA / (name + ".h5")
        state = load_restart(source)
        history.append(state)
        path = tmp_path / source.name
        history.write(path)
        _compare_layout(path, source)
        compare_step(load_restart(path), state, atol=0)
        with h5py.File(path) as f, h5py.File(source) as ref:
            for k in (
                "psi_eq",
                "Fprof_eq",
                "xtime",
                "psi_axis_t",
                "Wmag_tot_t",
                "thermal_tot_t",
                "Ip_tot_t",
                "density_tot_t",
                "volume_t",
                "E_tot_t",
            ):
                np.testing.assert_allclose(f[k], ref[k], rtol=1.0e-8, atol=1.0e-17, err_msg=k)
        history = JorekHistory(state, physics=physics, source=path)


def test_history_checks_and_gear_elapsed(tmp_path):
    source = DATA / "tear_begin.h5"
    state = load_restart(source)
    with pytest.raises(ValueError, match="source history"):
        JorekHistory(state)
    compact = tmp_path / "compact.h5"
    write_checkpoint(compact, state)
    with pytest.raises(ValueError, match="xtime"):
        JorekHistory(state, source=compact)
    with pytest.raises(ValueError, match="t_now"):
        JorekHistory(replace(state, t_now=state.t_now + 1.0), source=source)
    h = JorekHistory(state, source=source)
    with pytest.raises(ValueError, match="consecutive"):
        h.append(state)
    new_time = state.t_now + 0.01
    next_state = replace(
        state,
        t_now=new_time,
        tstep=0.01,
        index_now=state.index_now + 1,
        restart_tstep=new_time - state.t_now,
    )
    with pytest.raises(ValueError, match="Changing x"):
        h.append(replace(next_state, x=next_state.x + 1.0e-5))
    h.append(next_state)
    path = tmp_path / "resumed.h5"
    h.write(path)
    compare_step(load_restart(path), next_state, atol=0)


def test_jorek_cli(tmp_path, monkeypatch):
    folder = TRAJ / "axisymmetric_199"
    path = tmp_path / "equilibrium.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            "--namelist",
            str(folder / "input"),
            "--model",
            "199",
            "--n-tor",
            "1",
            "--n-plane",
            "1",
            "--equilibrium-only",
            "--vtk",
            str(tmp_path / "initial.vtk"),
            "--output-format",
            "jorek",
            "--output",
            str(path),
        ],
    )
    main()
    assert load_restart(path).index_now == 0
    assert b"step 0 " in (tmp_path / "initial.vtk").read_bytes().splitlines()[1]
    with h5py.File(path) as f:
        assert f["RCS_version"][0] == b"JOREX"
        assert "neighbours" in f and "energies" not in f


@pytest.mark.parametrize("folder", ["neutral_750", "neutral_single_750"])
def test_model750_neutral_restart_history_preservation(tmp_path, folder):
    """Model 750 neutral-only restarts preserve and accumulate all 4 history datasets."""
    source = TRAJ / folder / "initial.h5"
    initial = load_restart(source, neutrals=True)
    config = load_namelist(source.parent / "input", initial)
    from jorex import volume_integrals

    base = volume_integrals(initial, f0=config.physics.profile.f0, physics=config.physics)
    width = base["psi_bnd_t"] - base["psi_axis_t"]
    step1 = replace(initial, index_now=1, t_now=0.08, tstep=0.08, initial_flux_width=width)
    step2 = replace(initial, index_now=2, t_now=0.16, tstep=0.08, initial_flux_width=width)

    p1 = tmp_path / f"{folder}_1.h5"
    pr = tmp_path / f"{folder}_rewritten.h5"
    p2 = tmp_path / f"{folder}_2.h5"

    h1 = JorekHistory(initial, config, source=source)
    h1.append(step1)
    h1.write(p1)

    JorekHistory(load_restart(p1), config, source=p1).write(pr)
    channels = (
        "xtime_radiation",
        "xtime_rad_power",
        "xtime_rad_cooling_power",
        "xtime_E_ion",
        "xtime_E_ion_power",
    )
    with h5py.File(p1) as orig, h5py.File(pr) as rewritten:
        for key in channels:
            assert key in rewritten
            assert np.isfinite(rewritten[key][:]).all(), key
            np.testing.assert_array_equal(rewritten[key][:], orig[key][:])

    h2 = JorekHistory(load_restart(pr), config, source=pr)
    h2.append(step2)
    h2.write(p2)
    with h5py.File(p2) as f:
        t_norm = float(f["t_norm"][0])
        for key in channels:
            assert f[key].shape == (2,), key
            assert np.isfinite(f[key][:]).all(), key
        np.testing.assert_allclose(
            f["xtime_radiation"][:], np.cumsum(0.08 * t_norm * f["xtime_rad_power"][:]), rtol=1e-14
        )
        np.testing.assert_allclose(
            f["xtime_E_ion"][:], np.cumsum(0.08 * t_norm * f["xtime_E_ion_power"][:]), rtol=1e-14
        )
