"""Full-MHD and evolving-species balance histories against JOREK 638fdb26."""

from dataclasses import replace
from pathlib import Path

import f90nml
import h5py
import numpy as np
import pytest
from test_impurity600 import _case as _start600
from test_impurity600 import _polynomial_tables
from test_impurity750 import _initial as _start750

from jorex import (
    JorekHistory,
    SolverSession,
    advance,
    load_namelist,
    load_restart,
    read_adas,
    volume_integrals,
)
from jorex.diagnostics.integrals import _samples

DATA = Path(__file__).parent / "data"


def _initial(tmp_path, name):
    if name in ("nonlinear_710", "ohmic_750"):
        folder = DATA / "trajectories" / name
        start = folder if name == "nonlinear_710" else folder.parent / "exchange_750"
        state = load_restart(start / "initial.h5")
        return state, load_namelist(folder / "input", state)

    _polynomial_tables(tmp_path / "adas")
    if name.startswith("600"):
        return _start600(tmp_path, 1 if name == "600_1t" else 2, combined=name == "600_combined")

    separate = name == "750_2t"
    state = _start750(separate)
    folder = "control_750" if separate else "single_750"
    nml = f90nml.read(DATA / "trajectories" / folder / "input")
    nml["in1"].update(
        linear_run=False,
        tstep_n=1.5,
        nstep_n=3,
        imp_type="Ne",
        adas_dir="adas/",
        index_main_imp=1,
        d_par_imp=0.01,
        d_perp_imp=0.0001,
        te_ev_min=5.0,
    )
    path = tmp_path / "input"
    nml.write(path)
    return state, load_namelist(path, state)


@pytest.mark.parametrize(
    "name", ["nonlinear_710", "ohmic_750", "600_1t", "600_2t", "600_combined", "750_1t", "750_2t"]
)
def test_balance_trajectory(tmp_path, name):
    state, config = _initial(tmp_path, name)
    history = JorekHistory(state, config)
    session = SolverSession(config.iter_precon, config.max_steps_no_update)
    for step, dt in enumerate(config.timesteps):
        state, _ = advance(
            state,
            tstep=dt,
            batch_size=8,
            solver_session=session,
            restart_history=step == 0,
            **config.solver_options,
        )
        history.append(state)
    path = tmp_path / "history.h5"
    history.write(path)
    ref = np.genfromtxt(DATA / "balances" / f"{name}.txt", names=True)
    with h5py.File(path) as h:
        for key in ref.dtype.names:
            np.testing.assert_allclose(h[key][:], ref[key], rtol=5e-7, err_msg=key)
        if state.full_mhd:
            for key in (
                "Magwork_tot_t",
                "thmwork_tot_t",
                "visco_dissip_tot_t",
                "viscopar_dissip_tot_t",
                "friction_dissip_tot_t",
                "Px_t",
                "Py_t",
                "dPx_dt",
                "dPy_dt",
                "flux_Pvn_t",
                "flux_kinpar_t",
                "viscopar_flux_t",
                "part_flux_Vpar_t",
                "part_flux_Vperp_t",
            ):
                assert np.isnan(h[key][:]).all(), key
            if not (state.impurities and state.layout.two_temperature):
                assert np.isnan(h["xtime_P_ei"][:]).all()
            # Preserve the older volume-only conventions.
            np.testing.assert_array_equal(h["kin_perp_tot_t"][:], 0.0)
            np.testing.assert_array_equal(h["kin_par_tot_t"][:], 0.0)


def test_full_current_and_mean_field_sources(tmp_path):
    state, cfg = _initial(tmp_path, "nonlinear_710")
    p = replace(cfg.physics, keep_current=False, eta_ohmic=1.0e-6, particles=1e-6, heat=1e-9)

    def row(s):
        return volume_integrals(s, physics=p, f0=p.profile.f0, balances=True)

    state.values[:, 1:] = 0.0
    base = row(state)
    assert base["mag_ener_src_tot"] == 0 and base["ohmic_tot_t"] > 0
    # A_R = (a + c R) sin(n phi), A_Z = b Z cos(n phi). Their current
    # perturbations have zero mean. Each adds a positive quadratic loss.
    state.values[:, 2, :, 1] = 0.6 * state.x[:, :, 0]
    state.values[:, 2, 0, 1] += 0.2
    radial = row(state)
    state.values[:, 1, :, 2] = 0.05 * state.x[:, :, 1]
    both = row(state)
    assert both["ohmic_tot_t"] > radial["ohmic_tot_t"] > base["ohmic_tot_t"]
    # The c R contribution cancels between (d_phi A_R)/R and d_R d_phi A_R.
    wave = state.mode_numbers[1]
    phase = 2 * np.pi * wave * np.arange(state.n_plane) / (state.n_plane * state.n_period)
    for _, r, *_, mean, current in _samples(state, balances=True):
        expected = wave * (0.2 * np.cos(phase) / r + 0.05 * np.sin(phase))
        np.testing.assert_allclose(current - mean, expected, atol=1e-10)
    state.values[:, 1:] *= 2
    doubled = row(state)
    np.testing.assert_allclose(
        doubled["ohmic_tot_t"] - base["ohmic_tot_t"],
        4 * (both["ohmic_tot_t"] - base["ohmic_tot_t"]),
        rtol=1e-10,
    )
    # A sizeable A3 perturbation must leave the mean-field sources alone.
    state.values[:, 1, 0, 0] = 0.2
    helical = row(state)
    for key in ("Ip_tot_t", "heat_src_tot_t", "part_src_tot_t"):
        assert base[key] != 0
        np.testing.assert_allclose(helical[key], base[key], rtol=1e-13)


def test_impurity_charge_and_exchange_controls(tmp_path):
    state, cfg = _initial(tmp_path, "600_2t")
    split = replace(cfg.physics.two_temperature, thermalization=False)
    p = replace(
        cfg.physics,
        two_temperature=split,
        eta_t_dependent=True,
        modular=replace(cfg.physics.modular, eta_coul_log_dep=False),
    )

    def row():
        return volume_integrals(state, physics=p, f0=p.f0, balances=True)

    active = row()
    assert active["xtime_P_ei"] > 0
    state.values[..., -1] = 0.0
    off = row()
    assert off["npart_tot_t"] == 0 and off["xtime_rad_power"] == 0
    assert active["ohmic_tot_t"] > off["ohmic_tot_t"] > 0
    state.values[..., state.layout.te] = state.values[..., state.layout.ti]
    assert row()["xtime_P_ei"] == 0


def test_full_impurity_resistivity_uses_first_charge_limit(tmp_path):
    state, cfg = _initial(tmp_path, "750_2t")
    p = replace(cfg.physics, eta_t_dependent=True, eta_ohmic=1e-7)
    first = read_adas(tmp_path / "adas", "D")
    capped = replace(p, impurity=replace(p.impurity, charge_table=first))

    def row(settings):
        return volume_integrals(state, physics=settings, f0=p.profile.f0, balances=True)

    neon, limited = row(p), row(capped)
    assert neon["ohmic_tot_t"] > limited["ohmic_tot_t"] > 0
    # The main table still determines the exchange and the radiation.
    for key in ("xtime_P_ei", "xtime_rad_power"):
        np.testing.assert_allclose(neon[key], limited[key], rtol=1e-12)
