"""CARIDDI mode in one-rank JOREK 638fdb26, with synthetic response data."""

import struct
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from data.cariddi_199.generate import response, structure

from jorex import (
    ReducedMHD,
    harmonic_energies,
    load_namelist,
    load_restart,
    polar_mesh,
    volume_integrals,
)
from jorex.io.cariddi import read_cariddi, wall_current_density, wall_dofs
from jorex.io.checkpoint import write_checkpoint
from jorex.io.starwall import read_starwall
from jorex.stepping.free_boundary import initialize_free_boundary
from jorex.stepping.vacuum import FreeBoundary, _interface

DATA = Path(__file__).parent / "data/cariddi_199"
BASE = DATA.parent / "trajectories/direct_199"


def _case(folder, version=6, sign=1, layout="mixed"):
    path = folder / "starwall-response.dat"
    structure(folder, response(path, version, layout))
    with pytest.warns(UserWarning, match="negative JOREK phi") if version < 6 else nullcontext():
        sr = read_cariddi(path)
    times = np.array([0, 5, 25, 30, 50])
    first = 93000 + 42000 * np.clip((times - 5) / 20, 0, 1)
    second = np.full_like(times, -64000)
    rmp = -14000 + 46000 * np.clip(times / 30, 0, 1)
    return FreeBoundary(
        sr,
        times,
        sign * np.column_stack((first, second)) if sr.pf_indices else np.empty((len(times), 0)),
        rmp_currents=sign * rmp[:, None] if sr.rmp_indices else None,
        wall_resistivity_fact=1.3,
    )


def _resume(path, drive, plasma, ref):
    # Recreate the step-two input for the restart branch without storing a
    # full HDF5 snapshot. The four vacuum vectors come directly from JOREK.
    write_checkpoint(path, plasma)
    with h5py.File(path, "a") as file:
        file["freeboundary"] = [b"T"]
        file["resistive_wall"] = [b"T"]
        file["n_wall_curr"] = [7]
        file["n_dof_starwall"] = [48]
        file["n_coils"] = [4]
        for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec", "I_coils"):
            file[key] = ref["drive_" + key][1]
    return drive.restart(path)


@pytest.mark.parametrize(
    ("case", "version", "sign"), [("drive", 6, 1), ("reverse", 4, -1), ("off", 6, 0), ("n1", 6, 1)]
)
def test_coupled_trajectory(tmp_path, case, version, sign):
    drive = _case(tmp_path, version, sign, "n1" if case == "n1" else "mixed")
    plasma = load_restart(BASE / "initial.h5")
    physics = replace(load_namelist(BASE / "input", plasma).physics, theta=1.0, zeta=0.5)

    def check(branch, coupling, state, steps, ref):
        prefix = branch + "_"
        restart = None
        for i, dt in enumerate(steps):
            old = state.plasma
            np.testing.assert_allclose(coupling.currents_at(old.t_now), ref[prefix + "I_coils"][i])
            state = coupling.advance(state, physics=physics, tstep=dt)
            if branch == "drive" and i == 1:
                restart = _resume(tmp_path / "resume.h5", drive, state.plasma, ref)
            now = state.plasma
            assert now.t_now == ref[prefix + "xtime"][i]
            for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec"):
                np.testing.assert_allclose(
                    getattr(state, key), ref[prefix + key][i], atol=3e-12, rtol=2e-8
                )
            # Compare each harmonic and both value and tangent on all eight nodes.
            trace = now.values[plasma.boundary != 0, :3][:, :, [0, 2]][..., [0, 2]]
            expected = ref[prefix + "boundary"][i]

            def norm(a):
                return np.linalg.norm(a, axis=(0, 2))

            assert np.all(norm(trace - expected) < 1e-7 * norm(expected) + 1e-13)
            change = (now.values - plasma.values).reshape(-1, 6)
            np.testing.assert_allclose(
                np.linalg.norm(change, axis=0), ref[prefix + "changes"][i], rtol=2e-6
            )
            np.testing.assert_allclose(
                harmonic_energies(now), ref[prefix + "energies"][i], rtol=3e-6, atol=1e-21
            )
            totals = volume_integrals(now, f0=physics.f0, flux_state=old)
            for key in ("Ip_tot_t", "Wmag_tot_t"):
                assert totals[key] == pytest.approx(ref[prefix + key][i], rel=1e-8)
        # CARIDDI_wall_curr writes the signed Cartesian components as float32.
        np.testing.assert_allclose(
            wall_current_density(tmp_path, state.wall_curr), ref[prefix + "vectors"], rtol=1e-7
        )
        return totals["Ip_tot_t"], restart

    with np.load(DATA / "reference.npz") as ref:
        current, restart = check(case, drive, drive.initialize(plasma), (10, 10, 15, 15), ref)
        if case == "drive":
            check("resume", *restart, (15, 15), ref)
        if case in ("drive", "reverse"):
            assert sign * (current - ref["off_Ip_tot_t"][-1]) < -80000


def test_restart_current_offset_and_history_checks(tmp_path):
    drive = _case(tmp_path)
    plasma = replace(load_restart(BASE / "initial.h5"), index_now=2, t_now=20.0, tstep=10.0)
    path = tmp_path / "resume.h5"
    with np.load(DATA / "reference.npz") as ref:
        shifted, state = _resume(path, drive, plasma, ref)
        with pytest.raises(ValueError, match="FreeBoundary.restart"):
            load_restart(path)
        assert load_restart(path, allow_freeboundary=True).index_now == plasma.index_now
        assert state.restart_history
        for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec"):
            np.testing.assert_array_equal(getattr(state, key), ref["drive_" + key][1])
        for i, time in enumerate((20.0, 35.0)):
            np.testing.assert_allclose(shifted.currents_at(time), ref["resume_I_coils"][i])
            np.testing.assert_allclose(drive.currents_at(time), ref["drive_I_coils"][i + 2])
    with h5py.File(path, "a") as file:
        file["I_coils"][0] = 1.0
    with pytest.raises(ValueError, match="diagnostic"):
        drive.restart(path)
    with h5py.File(path, "a") as file:
        file["n_wall_curr"][0] = 8
    with pytest.raises(ValueError, match="n_wall_curr"):
        drive.restart(path)


def test_sparse_current_map(tmp_path):
    structure(tmp_path, np.eye(7))
    # The two tables may be in different orders, and omitted coefficients are zero.
    (tmp_path / "gmat.dat").write_text("2 2 0 -1 0\n1 2 2D+00 0 0\n")
    modes = 4e-7 * np.pi * np.arange(1, 8)
    np.testing.assert_allclose(wall_current_density(tmp_path, modes), [[2, 0, 0], [0, -7, 0]])


@pytest.mark.parametrize("version", (3, 4, 5, 6))
def test_layout_normalization_and_separate_transform(tmp_path, version):
    drive = _case(tmp_path, version)
    sr = drive.response
    assert sr.i_tor == (1, 3, 2)
    assert sr.phi_sign == (1 if version == 6 else -1)
    assert sr.coil_names == ("Dia_001", "RMP_001", "PF_001", "PF_002")
    assert sr.ind_start_coils == 3 and sr.coil_to_wall.shape == (7, 4)
    assert sr.eta_thin_w == 0.022
    assert sr.ee[3, 2] == pytest.approx(0.0006 * np.cos(18) * 2 * np.pi)
    assert sr.ey[4, 0] == pytest.approx(0.058 * np.sin(5 / 3))
    assert sr.ye[2, 1] == pytest.approx(0.012 * np.cos(3) * 2 * np.pi)
    assert not sr.coil_to_wall.flags.writeable
    imposed = drive.currents_at(20.0)
    np.testing.assert_allclose(imposed, [0, 50000 / 3, 124500, -64000])
    actual = wall_dofs(tmp_path, sr.coil_to_wall @ (4e-7 * np.pi * imposed))
    expected = np.zeros(7)
    expected[2:6] = imposed
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    np.testing.assert_allclose(actual[sr.coil_slice], imposed, atol=1e-10)


def test_zero_resistance_and_signed_sources(tmp_path):
    drive = _case(tmp_path)
    plasma = load_restart(BASE / "initial.h5")
    physics = load_namelist(BASE / "input", plasma).physics
    state = drive.initialize(plasma)
    trace, _ = _interface(plasma, drive.response)
    reverse = replace(drive, pf_currents=-drive.pf_currents, rmp_currents=-drive.rmp_currents)
    off = replace(drive, pf_currents=np.zeros_like(drive.pf_currents), rmp_currents=None)

    def load(coupling, factor):
        return replace(coupling, wall_resistivity_fact=factor)._wall_step(
            state, physics, 10, trace
        )[1]

    passive_wall = _case(tmp_path, layout="passive")
    assert passive_wall.response.coil_names == ()
    np.testing.assert_array_equal(load(passive_wall, 1), load(off, 1))
    np.testing.assert_array_equal(load(drive, 0), load(off, 0))
    positive, negative, passive = [load(item, 1) for item in (drive, reverse, off)]
    np.testing.assert_allclose(positive - passive, passive - negative)
    assert np.linalg.norm(positive - passive) > 1e-3


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("file_version", 2, "file_version"),
        ("n_tor", 2, "degrees"),
        ("ncoil", 0, "counts"),
        ("n_diag_coils", -1, "counts"),
        ("ind_start_coils", 0, "ind_start_coils"),
        ("ind_start_coils", 5, "ind_start_coils"),
        ("ind_start_rmp_coils", 3, "overlapping"),
        ("ind_start_diag_coils", 5, "offsets"),
    ],
)
def test_invalid_header(tmp_path, key, value, error):
    path = tmp_path / "response.dat"
    response(path)
    raw = bytearray(path.read_bytes())
    struct.pack_into("<i", raw, raw.index(key.encode().ljust(24)) + 24, value)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=error):
        read_cariddi(path)


def test_distinct_formats_and_bad_inputs(tmp_path):
    drive = _case(tmp_path)
    with pytest.raises(TypeError, match="STARWALL"):
        initialize_free_boundary(polar_mesh(9, 8, 10.0, 0.0, 1.0), ReducedMHD(), drive, tstep=2.0)
    with pytest.raises(ValueError, match="iwall"):
        read_starwall(tmp_path / "starwall-response.dat")
    with pytest.raises(ValueError, match="n_tor"):
        read_cariddi(DATA.parent / "vacuum_199/starwall-response.dat")
    path = tmp_path / "starwall-response.dat"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated CARIDDI array s_ww_inv"):
        read_cariddi(path)
    with pytest.raises(ValueError, match="RMP current column"):
        replace(drive, rmp_currents=np.ones((5, 2)))
    with pytest.raises(ValueError, match="PF current column"):
        replace(drive, pf_currents=np.ones((5, 4)))
    with pytest.raises(ValueError, match="freeboundary"):
        drive.restart(BASE / "initial.h5")
    with pytest.raises(ValueError, match="S_mat.bin"):
        wall_dofs(tmp_path, np.zeros(6))
    (tmp_path / "gmat.dat").write_text("1 5 1 2 3\n")
    with pytest.raises(ValueError, match="local degree"):
        wall_current_density(tmp_path, np.zeros(7))
