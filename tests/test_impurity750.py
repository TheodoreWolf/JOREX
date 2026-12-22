"""Evolving impurity transport, coronal cooling and restarts for Model 750."""

import os
from dataclasses import replace
from pathlib import Path

import f90nml
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    FluidNeutrals,
    FullMHD,
    FullTransport,
    Impurity750,
    JorekHistory,
    SolverSession,
    TwoTemperature,
    advance,
    compare_physics,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    read_adas,
    write_checkpoint,
)
from jorex.models.model710 import _history, _point, mass_matrix, weak_form
from jorex.physics.impurity750 import charge_state, impurity_integrands
from jorex.physics.modular import full_resistivity
from jorex.physics.two_temperature import _AMU, _CHARGE, _MU_ZERO

DATA = Path(__file__).parent / "data/trajectories"


@pytest.fixture
def tables(tmp_path):
    # Synthetic one-stage ladder. SCD=ACD gives <Z>=<Z²>=1/2 and
    # PLT=PRB gives a constant 1e-33 W m³ at the coronal grid points.
    for kind in ("scd", "acd", "plt", "prb"):
        value = -27 if kind in ("plt", "prb") else -8
        rows = ["1 2 3 1 1", "------", "12 15", "0 2 5", "----/ Z1= 1 /"]
        rows += [f"{value} {value}"] * 3
        (tmp_path / f"{kind}12_h.dat").write_text("\n".join(rows))
    return tmp_path


def _case(tables, separate=False, **settings):
    impurity = Impurity750(read_adas(tables, "D"), **settings)
    return FullMHD(
        eta=0.0,
        modular=FullTransport(central_mass=2.0, eta_coul_log_dep=False),
        two_temperature=TwoTemperature(thermalization=False, central_mass=2.0)
        if separate
        else None,
        impurity=impurity,
    )


@pytest.mark.parametrize("separate", [False, True])
def test_pressure_radiation_and_mass(tables, separate):
    p = _case(tables, separate)
    u = _CHARGE * _MU_ZERO * 1.0e20
    temps = [19 * u, 20 * u] if separate else [40 * u]
    # rho + alpha_e*rhoimp = 1 puts ne on the 10^20 grid point.
    q = jnp.zeros((4, p.n_fields)).at[0, 6:].set(jnp.array([1.1, *temps, 0.2]))
    te = p.layout.te
    args = (2.0, 4.0, jnp.zeros(3), jnp.eye(3))
    jac, rhs, mass = _point(q, *args, p)
    loss = (p.gamma - 1.0) * _MU_ZERO**1.5 * np.sqrt(2.0 * _AMU) * 1.0e50 * 1.0e-33
    np.testing.assert_allclose(rhs[0, 0, te], -0.2 * loss, rtol=1.0e-13)
    np.testing.assert_allclose(jac[0, 0, te, 0, 6], -0.2 * loss, rtol=1.0e-13)
    np.testing.assert_allclose(jac[0, 0, te, 0, -1], -0.9 * loss, rtol=1.0e-13)
    np.testing.assert_allclose(mass[te, te], 1.0 if separate else 1.05)
    np.testing.assert_allclose(mass[te, -1], -10 * u)
    if separate:
        assert rhs[0, 0, 7] == 0
        assert mass[7, -1] == 0 and mass[7, 7] == 1.1
    np.testing.assert_array_equal(mass[-1], jnp.eye(p.n_fields)[-1])
    increment = jnp.arange(p.n_fields, dtype=float)
    previous = _history(q, 2.0, 4.0, jnp.eye(3), increment, physics=p)
    np.testing.assert_allclose(previous[0], mass @ increment)
    off = replace(p, impurity=replace(p.impurity, ne_si_min=1.0e20))
    assert weak_form(q, *args, off)[0, 0, te] == 0
    off = replace(p, impurity=replace(p.impurity, te_ev_min=21.0))
    assert weak_form(q, *args, off)[0, 0, te] == 0
    for ri in (0.0, -1.0e-4):
        assert weak_form(q.at[0, -1].set(ri), *args, p)[0, 0, te] == 0


@pytest.mark.parametrize("separate", [False, True])
def test_mass_transport_and_neutral_order(tables, separate):
    p = _case(tables, separate, d_perp_imp=0.3, d_par_imp=0.5, constant_imp_source=0.02)
    p = replace(p, neutrals=FluidNeutrals(), d_perp=0.1, d_parallel=0.2)
    assert p.layout.rhoimp == p.n_fields - 1
    assert p.layout.rhon == p.n_fields - 2
    q = jnp.zeros((4, p.n_fields)).at[0, 6].set(1.0).at[0, -1].set(0.2)
    q = q.at[1, -1].set(0.4).at[3, -1].set(-0.6)
    args = (2.0, 4.0, jnp.zeros(3), jnp.eye(3))
    rhs = jax.jit(weak_form)(q, *args, p)
    # For toroidal B, grad_R uses D_perp and grad_phi uses D_par.
    np.testing.assert_allclose(rhs[0, 1, -1], -0.3 * 0.4)
    np.testing.assert_allclose(rhs[1, 0, -1], 0.5 * 0.6 / 4.0)
    np.testing.assert_allclose(rhs[0, 1, 6], -(0.3 - 0.1) * 0.4)
    np.testing.assert_allclose(rhs[1, 0, 6], (0.5 - 0.2) * 0.6 / 4.0)
    assert rhs[0, 0, 6] == rhs[0, 0, -1] == 0.02
    np.testing.assert_array_equal(rhs[:, :, -2], 0.0)
    flowing = q.at[0, 3].set(0.3).at[0, 5].set(0.4)
    change = weak_form(flowing, *args, p)[0, 0, -1]
    np.testing.assert_allclose(change, 0.02 - 0.3 * 0.4 + 0.4 * 0.6 / 2.0 - 0.3 * 0.2 / 2.0)

    def transport(d):
        setting = replace(p.impurity, d_perp_imp=d)
        return weak_form(q, *args, replace(p, impurity=setting))[0, 1, -1]

    np.testing.assert_allclose(jax.grad(transport)(0.3), -0.4)


def test_ion_ladder_and_mixture(tables):
    (tables / "ion_h.dat").write_text("0 1.5D1\n")
    path = tables / "input"
    path.write_text(
        "&in1 with_impurities=.true., imp_type='D','H', n_adas=2, "
        "index_main_imp=2, central_mass=2., nimp_bg=2.d16,4.d16, "
        "d_perp_imp=1.d-5,0.2,0.,0.1,0.9, d_par_imp=0.02 /"
    )
    p = load_namelist(path, 750).physics
    cfg = p.impurity
    assert cfg.table.species == "H" and cfg.charge_data.species == "D"
    assert len(cfg.backgrounds) == 1 and cfg.backgrounds[0].density == 2.0e16
    assert cfg.diffusivity is not None and cfg.d_par_imp == 0.02
    q = jnp.zeros((4, p.n_fields)).at[0, 6:].set(jnp.array([1.0, 1.0e-3, 0.1]))
    charge = charge_state(q[0], p)
    u = _CHARGE * _MU_ZERO * 1.0e20
    np.testing.assert_allclose([charge.energy, charge.hydrogen], [7.5 * u, 13.6 * u])
    m = mass_matrix(q, 2.0, 4.0, physics=p)
    np.testing.assert_allclose(m[7, 6], 1.0e-3 + (p.gamma - 1.0) * 13.6 * u)
    np.testing.assert_allclose(m[7, -1], -0.25e-3 + (p.gamma - 1.0) * (7.5 - 13.6) * u)
    (tables / "ion_h.dat").write_text("1 15.0\n")
    with pytest.raises(ValueError, match="consecutive stages"):
        load_namelist(path, 750)


def test_adas_background_and_diagnostic_cutoff(tables):
    path = tables / "input"
    path.write_text(
        "&in1 with_impurities=.true., imp_type='H','D', n_adas=2, "
        "central_mass=2., rho_1=1.d-4, nimp_bg=8.d16,2.d16 /"
    )
    p = load_namelist(path, 750, two_temperature=False).physics
    u = _CHARGE * _MU_ZERO * 1.0e20
    # At the diagnostic's strict 1e-8 cutoff the second species still
    # radiates. Keep both test values above the 1e-5*rho_1 smooth floor.
    ri = jnp.array([1.0e-8, 0.2])
    v = jnp.zeros((9, 2)).at[6].set(1 + ri * 0.5).at[7].set(40 * u).at[-1].set(ri)
    ni, ne, power, _ = impurity_integrands(v, p)
    np.testing.assert_allclose(ni, 1.0 + 0.25 * ri)
    np.testing.assert_array_equal(ni, ne)
    np.testing.assert_allclose(power, [2.0e3, 2.002e6], rtol=1e-13)


@pytest.mark.parametrize("separate", [False, True])
def test_cold_edge_background_uses_raw_te(tmp_path, separate):
    """mod_integrals3D evaluates main impurity at Te_corr_eV and backgrounds at raw Te_eV."""
    # Temperature-dependent plt so corrected Te and raw Te yield distinct rates.
    for suffix in ("12_h", "96_ne"):
        z = 1 if suffix == "12_h" else 10
        for kind in ("scd", "acd", "plt", "prb"):
            rows = [f"{z} 2 3 1 {z}", "------", "12 15", "0 2 5"]
            for k in range(1, z + 1):
                rows.append(f"----/ Z1= {k} /")
                for t in (0, 2, 5):
                    val = (-27.0 + 0.4 * t) if kind == "plt" else (-28.0 if kind == "prb" else -8.0)
                    rows.append(f"{val} {val}")
            (tmp_path / f"{kind}{suffix}.dat").write_text("\n".join(rows) + "\n")
    path = tmp_path / "input"
    u = _CHARGE * _MU_ZERO * 1.0e20
    # Set T_1 (or Ti_1+Te_1) to 60 eV so raw Te = 10 eV > te_ev_min=5 eV sits inside continuation.
    temp_keys = f"ti_1={30 * u}, te_1={30 * u}" if separate else f"t_1={60 * u}"
    path.write_text(
        f"&in1 with_impurities=.true., imp_type='Ne','H', n_adas=2, {temp_keys}, "
        "central_mass=2., rho_1=1.d-4, te_ev_min=5., nimp_bg=0.,5.d17 /"
    )
    p = load_namelist(path, 750, two_temperature=separate).physics
    raw_ev = 10.0
    it = 8 if separate else 7
    raw_t = (1.0 if separate else 2.0) * raw_ev * u
    from jorex.physics.transport import corr_neg_temp

    factor = 2.0 if separate else 1.0
    corrected = float(corr_neg_temp(raw_t * factor, t_1=p.profile.t1) / factor)
    corr_ev = corrected * factor / (2.0 * u)
    assert corr_ev > raw_ev * 1.5

    # Compare background-only point (ri=1e-8, on strict cutoff) and main+background point (ri=0.05).
    ri = jnp.array([1.0e-8, 0.05])
    v = jnp.zeros((p.n_fields, 2)).at[6].set(1.0).at[it].set(raw_t).at[-1].set(ri)
    _, _, power, _ = impurity_integrands(v, p)

    bg_table = p.impurity.backgrounds[0].table
    main_table = p.impurity.table
    charge = charge_state(v.at[it].set(corrected), p, diagnostic=True)
    rho_corr = corr_neg_temp(jnp.array(1.0), t_1=p.profile.density.edge)
    ri_corr = corr_neg_temp(ri, t_1=p.profile.density.edge, corr_neg_temp_coef=(0.0, 1e-5))
    ne_si = (rho_corr + charge.alpha_e * ri_corr) * 1.0e20

    bg_raw, _ = bg_table.coefficient(ne_si, raw_ev, tangent=False)
    bg_corr, _ = bg_table.coefficient(ne_si, corr_ev, tangent=False)
    assert not np.allclose(bg_raw, bg_corr, rtol=1e-2, atol=0.0)
    np.testing.assert_allclose(power[0], ne_si[0] * 5.0e17 * bg_raw[0], rtol=1e-13)

    # At point 1, main impurity uses corr_ev while background still uses raw_ev.
    main_corr, _ = main_table.coefficient(ne_si[1], corr_ev, tangent=False)
    expected1 = ne_si[1] * (main_corr * charge.ratio * ri_corr[1] * 1.0e20 + 5.0e17 * bg_raw[1])
    np.testing.assert_allclose(power[1], expected1, rtol=1e-13)


def test_mass_fallback_warning_model750(tmp_path):
    for suffix, z in (("12_h", 1), ("96_ne", 10)):
        for kind in ("scd", "acd", "plt", "prb"):
            val = -27 if kind in ("plt", "prb") else -8
            rows = [f"{z} 2 3 1 {z}", "------", "12 15", "0 2 5"]
            for k in range(1, z + 1):
                rows.append(f"----/ Z1= {k} /")
                rows += [f"{val} {val}"] * 3
            (tmp_path / f"{kind}{suffix}.dat").write_text("\n".join(rows))
    deut = read_adas(tmp_path, "D")
    ne = read_adas(tmp_path, "Ne")
    with pytest.warns(RuntimeWarning, match="2.0 u"):
        FullMHD(modular=FullTransport(), impurity=Impurity750(deut))
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FullMHD(modular=FullTransport(), impurity=Impurity750(ne))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_coulomb_log_uses_electron_density(tables):
    p = _case(tables, True)
    p = replace(p, modular=replace(p.modular, eta_coul_log_dep=True))
    q = jnp.zeros(10).at[6:].set(jnp.array([1.1, 0.001, 0.001, 0.2]))
    charge = charge_state(q, p)
    actual = full_resistivity(q[8], q[6], p, 1e-5, charge=charge)
    expected = full_resistivity(q[8], 1.0, p, 1e-5)
    np.testing.assert_allclose(actual, expected)


def test_startup_seed(tables):
    nml = f90nml.read(DATA / "single_750/startup.input")
    nml["in1"].update(n_radial=8, n_pol=8, n_flux=0, imp_type="H")
    path = tables / "input"
    nml.write(path)
    state, config = initialize_from_namelist(
        path, 750, impurities=True, two_temperature=False, seeds={"rhoimp": 1.0e-6}
    )
    assert state.layout == config.physics.layout and state.layout.rhoimp == 8
    np.testing.assert_array_equal(state.values[:, 0, :, -1], 0.0)
    assert np.linalg.norm(state.values[:, 1:, :, -1]) > 0


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("gas", [False, True])
def test_restart_build_switches(tables, separate, gas):
    folder = DATA / ("exchange_750" if separate else "single_750")
    original = load_restart(folder / "initial.h5")
    values = np.pad(original.values, ((0, 0),) * 3 + ((0, 1 + gas),))
    values[:, 0, 0, -1] = 1.0e-3
    state = replace(
        original, values=values, deltas=np.zeros_like(values), impurities=True, neutrals=gas
    )
    path = tables / "input"
    path.write_text("&in1 imp_type='D' /")
    cfg = load_namelist(path, state)
    assert state.layout == cfg.physics.layout
    for name in ("compact", "output"):
        target = tables / name
        if name == "compact":
            write_checkpoint(target, state)
        else:
            JorekHistory(state, cfg).write(target)
        check = load_restart(target)
        np.testing.assert_array_equal(check.values, state.values)
        assert compare_physics(check, state).impurity_error == 0.0
        with pytest.raises(ValueError, match="Impurity layout"):
            load_restart(target, impurities=False)
        with h5py.File(target, "r+") as f:
            del f.attrs["jorex_impurities"]
            del f.attrs["jorex_neutrals"]
        assert load_restart(target, impurities=True, neutrals=gas).fields == state.fields
    with pytest.raises(ValueError, match="Impurity layout"):
        load_namelist(path, state, impurities=False)


@pytest.mark.parametrize(
    "extra",
    [
        "index_main_imp=0",
        "index_main_imp=2",
        "n_adas=6",
        "nimp_bg=-1",
        "use_imp_adas=.false.",
        "d_par_imp=-1",
        "n_spi=2",
    ],
)
def test_invalid_impurity_namelist(tables, extra):
    path = tables / "input"
    path.write_text(f"&in1 with_impurities=.true., imp_type='D', {extra} /")
    with pytest.raises(ValueError):
        load_namelist(path, 750)


def _initial(separate):
    name = "exchange_750" if separate else "single_750"
    start = load_restart(DATA / name / "initial.h5")

    def seed(a):
        ri = 0.03 * a[..., 6]
        ri[:, 1:] = 5000 * a[:, 1:, :, 0]
        return np.concatenate((a, ri[..., None]), axis=-1)

    return replace(start, values=seed(start.values), deltas=seed(start.deltas), impurities=True)


@pytest.mark.parametrize("separate", [False, True])
def test_signed_transport_and_cooling(tmp_path, separate):
    """Three nonlinear steps per case, JOREK 638fdb26. See docs/impurity750.md."""
    directory = os.environ.get("JOREX_ADAS_DIR")
    for kind in ("scd", "acd", "plt", "prb"):
        name = f"{kind}96_ne.dat"
        if not directory or not (Path(directory) / name).is_file():
            pytest.skip("set JOREX_ADAS_DIR to the directory containing the 96_ne ADF11 files")
        # Use exactly the four tables from the reference run, without an
        # optional ionization ladder that would change the energy equation.
        (tmp_path / name).symlink_to((Path(directory) / name).resolve())
    nml = f90nml.read(DATA / ("control_750" if separate else "single_750") / "input")
    nml["in1"].update(
        linear_run=False,
        tstep_n=1.5,
        nstep_n=3,
        imp_type="Ne",
        index_main_imp=1,
        d_par_imp=0.01,
        d_perp_imp=0.0001,
        te_ev_min=5.0,
    )
    path = tmp_path / "input"
    nml.write(path)
    start = _initial(separate)
    config = load_namelist(path, start)
    p = config.physics
    active = p.impurity
    cold = replace(active, te_ev_min=1.0e8)
    control = replace(cold, d_par_imp=jnp.asarray(0.0), d_perp_imp=jnp.asarray(0.0))

    def run(setting):
        state = start
        session = SolverSession(config.iter_precon, config.max_steps_no_update)
        history = JorekHistory(state, config) if setting is active else None
        samples = []
        for i, dt in enumerate(config.timesteps):
            state, _ = advance(
                state,
                batch_size=8,
                tstep=dt,
                solver_session=session,
                restart_history=i == 0,
                **{**config.solver_options, "physics": replace(p, impurity=setting)},
            )
            if history is not None:
                history.append(state)
            ri, temp = state.values[..., -1], state.values[..., -2]
            samples.append(
                [
                    ri[:, 0, 0].mean(),
                    ri[60, 4, 0],
                    state.values[:, 0, 0, 6].mean(),
                    temp[:, 0, 0].mean(),
                    temp[24, 1, 0],
                ]
            )
        if history is not None:
            history.write(tmp_path / "evolved.h5")
        return np.array(samples)

    baseline, transport, cooling = map(run, (control, cold, active))
    with h5py.File(tmp_path / "evolved.h5") as f:
        power = f["xtime_rad_power"][:]
        np.testing.assert_allclose(f["xtime_radiation"][:], np.cumsum(1.5 * f["t_norm"][0] * power))
    observed = np.column_stack(((transport - baseline)[:, :3], (cooling - transport)[:, 3:], power))
    reference = np.loadtxt(DATA / "impurity_750.txt")
    np.testing.assert_allclose(observed, reference[3:] if separate else reference[:3], rtol=3e-5)
