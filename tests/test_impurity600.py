"""Evolving Model 600 impurity mass, charge moments and signed JOREK controls."""

import os
from dataclasses import replace
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    BackgroundImpurity,
    ChargeExchangeFeedback,
    FieldLayout,
    Impurity600,
    JorekHistory,
    ModularTransport,
    NumericalProfile,
    ParallelFlow,
    ReducedMHD,
    compare_physics,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    prepare_stepper,
    read_adas,
    volume_integrals,
    write_checkpoint,
)
from jorex.physics.impurity600 import impurity_coefficients, impurity_integrands, mass_factors
from jorex.physics.two_temperature import _CHARGE, _MU_ZERO

DATA = Path(__file__).parent / "data/impurity600"


def _polynomial_tables(directory):
    """Small, synthetic log-linear rates for the combined neutral/impurity test."""
    directory.mkdir()
    for suffix, z in (("96_ne", 10), ("12_h", 1)):
        for kind in ("scd", "acd", "plt", "prb"):
            rows = [f"{z} 2 3 1 {z}", "------", "12 15", "0 2 5"]
            for k in range(1, z + 1):
                rows.append(f"----/ Z1= {k} /")
                for t in (0, 2, 5):
                    x = {
                        "scd": -9.0 + 0.5 * t - 0.2 * k,
                        "acd": -9.0,
                        "plt": -25.5 + 0.1 * t,
                        "prb": -26.0,
                    }[kind]
                    rows.append(f"{x} {x}")
            (directory / f"{kind}{suffix}.dat").write_text("\n".join(rows) + "\n")
    (directory / "ion_ne.dat").write_text("".join(f"{q} {10 * (q + 1)}\n" for q in range(10)))


def _case(folder, n, *, combined=False):
    path = folder / "input"
    source = (DATA / f"{n}t.input").read_text()
    seeds = {
        "rhoimp": (0.012, -0.006),
        "rho": (0.001, 0.001),
        "vpar": (0.00015, 0.00010),
        "u": (0.00004, -0.00002),
    }
    if combined:
        source = source.replace(
            'n_adas=1, imp_type="Ne"', 'n_adas=2, imp_type="Ne","D", nimp_bg=0.,2.d16'
        )
        source = (
            source.rstrip()[:-1]
            + """
 rhon_0=0.004, rhon_1=0.002, rhon_coef=-0.5,0.,0.,0.15,0.8
 D_neutral_x=0.001, D_neutral_y=0.002, D_neutral_p=0.03
/
"""
        )
        seeds["rhon"] = (0.0005, -0.00025)
    path.write_text(source)
    state, cfg = initialize_from_namelist(
        path, 600, impurities=True, neutrals=combined, n_tor=3, n_plane=4, seeds=seeds
    )
    # JOREK starts rhoimp at zero. Supply a nonzero axisymmetric restart
    # to exercise its transport and charge feedback from the first step.
    np.testing.assert_array_equal(state.values[:, 0, :, -1], 0.0)
    state.values[:, 0, 0, -1] = 0.025
    return state, cfg


@pytest.mark.parametrize("n,combined", [(1, False), (2, False), (1, True), (2, True)])
def test_species_layout_startup_and_restart(tmp_path, n, combined):
    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, n, combined=combined)
    layout = state.layout
    assert (
        layout
        == cfg.physics.layout
        == FieldLayout.for_model(600, two_temperature=n == 2, neutrals=combined, impurities=True)
    )
    assert layout.rhoimp == layout.n_fields - 1
    if not combined:
        source = np.zeros_like(state.values[..., 0])
        with pytest.raises(ValueError, match="fluid impurities"):
            replace(cfg.physics, charge_exchange=ChargeExchangeFeedback(source, source))
    assert state.fields[-1] == "rhoimp" and ("rhon" in state.fields) == combined
    if combined:
        assert layout.rhon == layout.rhoimp - 1
        assert len(cfg.physics.modular.impurities) == 1
        assert cfg.physics.modular.impurities[0].table.species == "D"
    assert np.linalg.norm(state.values[:, 1:, :, -1]) > 0
    perturbed = state.values.copy()
    perturbed[..., -1] *= 1.125
    sample = compare_physics(replace(state, values=perturbed), state)
    np.testing.assert_allclose(sample.impurity_error, 0.125)
    if combined:
        assert sample.neutral_error == 0
    for compact in (False, True):
        path = tmp_path / f"test{compact}.h5"
        if compact:
            write_checkpoint(path, state)
        else:
            JorekHistory(state, cfg).write(path)
        restored = load_restart(path)
        assert restored.layout == layout
        np.testing.assert_array_equal(restored.values, state.values)
        assert load_namelist(tmp_path / "input", restored).physics.layout == layout
        with pytest.raises(ValueError, match="layout"):
            load_restart(path, impurities=False)
        with h5py.File(path, "r+") as h:
            del h.attrs["jorex_neutrals"], h.attrs["jorex_impurities"]
        assert load_restart(path, impurities=True, neutrals=combined).layout == layout
        if not combined:
            assert not load_restart(path).impurities
    with pytest.raises(ValueError, match="layout"):
        load_namelist(tmp_path / "input", state, impurities=False)


def test_switches_and_transport_controls(tmp_path):
    with pytest.raises(ValueError, match="600 or 750"):
        FieldLayout.for_model(401, impurities=True)
    with pytest.raises(TypeError, match="impurities"):
        FieldLayout.from_width(600, 8, impurities=1)
    _polynomial_tables(tmp_path / "adas")
    path = tmp_path / "input"
    base = "&in1 with_impurities=.true., imp_type='Ne', adas_dir='adas/', "
    for setting, message in (
        ("index_main_imp=0", "index_main_imp"),
        ("index_main_imp=2", "index_main_imp"),
        ("D_par_imp=-1", "d_par"),
        ("using_spi=.true.", "injection"),
        ("tauic=1.", "tauIC"),
    ):
        path.write_text(base + setting + " /")
        with pytest.raises(ValueError, match=message):
            load_namelist(path, 600)
    (tmp_path / "diff").write_text("0.0 0.01\n0.5 0.03\n1 0.06\n")
    path.write_text(
        base + "D_perp_imp_file='diff', D_par_imp=0.2, D_prof_neg=0.3, "
        "D_prof_imp_neg_thresh=0.1, D_prof_tot_neg_thresh=0.5, nimp_bg=1.d16 /"
    )
    with pytest.raises(ValueError, match="Conflicting"):
        load_namelist(path, 600, impurities=False)
    physics = load_namelist(path, 600).physics
    assert physics.modular.impurities == ()
    fields = jnp.zeros((4, 8)).at[:, 4].set(jnp.array([1.0, 1.0, 0.2, 0.4]))
    fields = fields.at[:, -1].set(jnp.array([0.2, 0.01, 0.3, 0.2]))
    result = physics.impurity.diffusion(fields, 0.25, 0.04, 0.5, physics.cutoffs)
    np.testing.assert_allclose(
        result,
        [
            [0.04, 0.04, 0.3, 0.3],
            [0.5, 0.5, 0.3, 0.3],
            [0.02, 0.3, 0.02, 0.3],
            [0.2, 0.3, 0.2, 0.3],
        ],
    )


def test_charge_pressure_exchange_and_cutoffs(tmp_path):
    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, 2)
    physics = cfg.physics
    table = physics.impurity.table
    unit = _CHARGE * _MU_ZERO * 0.25e20
    mass, ratio = mass_factors("Ne", physics.two_temperature.central_mass)
    assert mass == 20
    np.testing.assert_allclose(mass_factors("C", 2.4), (2.0, 1.2))
    fields = jnp.asarray(state.values[0, 0, 0]).at[5].set(31 * unit).at[7].set(20 * unit)

    def point(q):
        return impurity_coefficients(q, physics, 0.0, 0.0)

    imp, factor = point(fields)
    z, dz, _, z2, _, e, de = table.charge_moments(20.0)
    np.testing.assert_allclose(imp.electron_density, 0.975 + 0.025 * ratio * z)
    np.testing.assert_allclose(imp.dalpha, ratio * dz / unit)
    np.testing.assert_allclose(imp.potential.impurity, unit * ratio * e)
    np.testing.assert_allclose(imp.potential.slope, ratio * de)
    assert z2 > z**2 and factor.value > 1.0
    assert imp.exchange.heating > 0 and imp.exchange.ion > 0 and imp.exchange.electron < 0
    assert point(fields.at[5].set(12 * unit))[0].exchange.heating < 0
    assert imp.radiation.rate > 0
    for q in (fields.at[-1].set(0.0), fields.at[-1].set(-0.02), fields.at[7].set(0.5 * unit)):
        np.testing.assert_array_equal(point(q)[0].radiation, 0.0)

    def cooling(x):
        v = point(fields.at[-1].set(x))[0]
        return v.electron_density * v.density * v.radiation.rate

    auto = jax.grad(cooling)(0.025)
    np.testing.assert_allclose(auto, (cooling(0.025001) - cooling(0.024999)) / 2.0e-6, rtol=2e-9)


def test_optional_ionization_files(tmp_path):
    _polynomial_tables(tmp_path / "adas")
    table = read_adas(tmp_path / "adas", "Ne", ionization=True)
    np.testing.assert_array_equal(table.ionization, 10 * np.arange(1, 11))
    (tmp_path / "adas" / "ion96_ne.dat").write_text("".join(f"{q} {q + 1}D+0\n" for q in range(10)))
    specific = read_adas(tmp_path / "adas", "Ne", ionization=True)
    np.testing.assert_array_equal(specific.ionization, np.arange(1, 11))
    (tmp_path / "adas" / "ion96_ne.dat").write_text("1 20\n")
    with pytest.raises(ValueError, match="ionization"):
        read_adas(tmp_path / "adas", "Ne", ionization=True)
    assert read_adas(tmp_path / "adas", "Ne").ionization is None
    with pytest.raises(ValueError, match="600"):
        ReducedMHD(parallel=ParallelFlow(), impurity=Impurity600(table))
    assert ReducedMHD(
        parallel=ParallelFlow(), modular=ModularTransport(), impurity=Impurity600(table)
    ).layout.impurities


def _trajectory(state, cfg):
    solver = prepare_stepper(state, batch_size=4, **cfg.solver_options)
    step = jax.jit(solver.step)

    def evolve(physics):
        v, d = state.values, state.deltas
        out = []
        for _ in cfg.timesteps:
            v, d = step(v, d, physics=physics)
            out.append(np.asarray(v)[:, :, 0, 4:])
        return np.stack(out)

    return evolve


def _check_fields(actual, expected):
    for k in range(expected.shape[-1]):
        error = np.linalg.norm(actual[..., k] - expected[..., k])
        assert error < 1e-8 * np.linalg.norm(expected[..., k]), (k, error)


@pytest.mark.parametrize("n", [1, 2])
def test_neon_trajectories_and_signed_controls(n, tmp_path):
    folder = os.environ.get("JOREX_ADAS_DIR")
    files = [f"{kind}96_ne.dat" for kind in ("scd", "acd", "plt", "prb")]
    if not folder or not all((Path(folder) / file).is_file() for file in files):
        pytest.skip("Set JOREX_ADAS_DIR to a directory containing the four 96_ne files")
    # Select just these four files, even if the local data set contains
    # extra ionization energies or unrelated radiators.
    tables = tmp_path / "adas"
    tables.mkdir()
    for file in files:
        (tables / file).symlink_to((Path(folder) / file).resolve())
    state, cfg = _case(tmp_path, n)
    solver = prepare_stepper(state, batch_size=4, **cfg.solver_options)
    step = jax.jit(solver.step)

    def evolve(physics, history=None):
        v, d = state.values, state.deltas
        cur = state
        out = []
        for i, dt in enumerate(cfg.timesteps, 1):
            v, d = step(v, d, physics=physics)
            if history is not None:
                cur = replace(
                    cur,
                    values=np.asarray(v),
                    deltas=np.asarray(d),
                    index_now=i,
                    t_now=cur.t_now + dt,
                    tstep=dt,
                )
                history.append(cur)
            out.append(np.asarray(v)[:, :, 0, 4:])
        return np.stack(out)

    p = cfg.physics
    history = JorekHistory(state, cfg)
    active = evolve(p, history=history)
    out_path = tmp_path / f"neon{n}_history.h5"
    history.write(out_path)
    # Archived JOREK mod_integrals3D.f90 values for neon1 (1T) and neon2 (2T) steps 1-3.
    expected_diag = (
        {
            "density_tot_t": [4.80643592851885e21, 4.80643594959921e21, 4.80643598217434e21],
            "thermal_tot_t": [41882.8060728527, 41882.244229783, 41881.6788231768],
            "thermal_i_tot_t": [20941.4030364264, 20941.1221148915, 20940.8394115884],
            "thermal_e_tot_t": [20941.4030364264, 20941.1221148915, 20940.8394115884],
            "E_tot_t": [104728.166369038, 104727.603857362, 104727.037793223],
            "beta_p_t": [0.4044276864857, 0.404422262390177, 0.404416804792699],
            "xtime_rad_power": [9300923.15858547, 9372964.09955674, 9444438.68039026],
            "xtime_radiation": [0.602970743021051, 1.21061183746472, 1.82288656669684],
            "xtime_E_ion": [0.0, 0.0, 0.0],
        }
        if n == 1
        else {
            "density_tot_t": [4.806435928527e21, 4.80643594963162e21, 4.80643598224683e21],
            "thermal_tot_t": [47384.4902231374, 47383.9293646019, 47383.3649068808],
            "thermal_i_tot_t": [26340.9276374895, 26338.8486949466, 26336.7709560275],
            "thermal_e_tot_t": [21043.562585648, 21045.0806696553, 21046.5939508534],
            "E_tot_t": [111602.182761525, 111601.621228979, 111601.056107274],
            "beta_p_t": [0.444219695676796, 0.444214439074827, 0.444209149761054],
            "xtime_rad_power": [9309944.50891908, 9382871.66428241, 9455245.39895247],
            "xtime_radiation": [0.603555589301465, 1.21183898253229, 1.82481430191121],
            "xtime_E_ion": [0.0, 0.0, 0.0],
        }
    )
    with h5py.File(out_path) as f:
        for key, ref_arr in expected_diag.items():
            np.testing.assert_allclose(f[key][:], ref_arr, rtol=1e-9, atol=1e-12, err_msg=key)
        np.testing.assert_array_equal(f["xtime_rad_cooling_power"][:], 0.0)
    te = state.layout.te - 4
    with np.load(DATA / f"{n}t.npz") as ref:
        delta = active - state.values[:, :, 0, 4:]
        _check_fields(delta, ref["delta"])
        _check_fields(delta[:, :, 1:], ref["delta"][:, :, 1:])
        dark = evolve(replace(p, modular=replace(p.modular, te_ev_min=1e10)))
        cooling = (active[-1] - dark[-1])[..., te]
        assert cooling[0, 0] < -1e-8
        _check_fields(cooling[..., None], ref["dark"][..., te, None])
        for name, changes in (
            ("nodiff", {"d_perp": 0.0, "d_par": 0.0}),
            ("nosrc", {"constant_source": 0.0}),
        ):
            control = evolve(replace(p, impurity=replace(p.impurity, **changes)))
            response = active[-1] - control[-1]
            _check_fields(response, ref[name])
            if name == "nosrc":
                assert response[0, 0, -1] > 6e-4 and response[0, 0, 0] > 6e-4
            else:
                assert response[0, 0, -1] < -5e-5 and np.linalg.norm(response[:, 1:, -1]) > 1e-5
        if n == 2:
            control = evolve(
                replace(p, two_temperature=replace(p.two_temperature, thermalization=False))
            )
            response = active[-1] - control[-1]
            assert response[0, 0, 1] < -2e-8 and response[0, 0, te] > 2e-8
            _check_fields(response[..., [1, te]], ref["noex"][..., [1, te]])


def test_gear_history_and_signed_exchange(tmp_path):
    from jorex.models.model199 import Parameters, Profiles, _ParallelPoint, _point_system
    from jorex.physics.modular import ModularPoint
    from jorex.physics.two_temperature import species_coefficients

    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, 2)
    p = cfg.physics
    q = jnp.zeros((4, 9)).at[0, 4:].set(state.values[0, 0, 0, 4:])
    imp, _ = impurity_coefficients(q[0], p, 0.0, 0.0)
    species = species_coefficients(q[None, None, 0], jnp.zeros((1, 1)), p)
    profiles = Profiles(
        parallel=_ParallelPoint(1.0, 0.0, 0.0, 0.0),
        modular=ModularPoint(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
        species=jax.tree.map(jnp.squeeze, species),
        impurity=imp,
    )
    params = Parameters(1.0, 1.0, 0.5, 0.5, 2.0, *([0.0] * 8))
    rz = jnp.array([[2.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    zero = jnp.zeros_like(q)

    def weak(change, prev, point):
        return _point_system(change, q, prev, rz, params, profiles._replace(impurity=point))

    matrix = jax.jacfwd(weak, has_aux=True)
    lhs, rhs = matrix(zero, zero, imp)
    off, rhs0 = matrix(zero, zero, imp._replace(exchange=None))
    ex = imp.exchange
    np.testing.assert_allclose((rhs - rhs0)[0, [5, 7]], [-2 * ex.heating, 2 * ex.heating])
    np.testing.assert_allclose((lhs - off)[:, 5], -(lhs - off)[:, 7], atol=5e-16)
    np.testing.assert_allclose((lhs - off)[0, 5, 0, 8], ex.impurity)
    np.testing.assert_allclose(rhs[0, [4, 8]], 2 * imp.source)
    _, history = weak(zero, zero.at[0, 8].set(0.01), imp)
    e = imp.potential
    expected = zero.at[0, 8].set(0.01).at[0, 5].set(0.01 * imp.alpha_i * q[0, 5])
    expected = expected.at[0, 7].set(0.01 * (imp.alpha_e * q[0, 7] + 2 / 3 * (e.impurity - e.main)))
    np.testing.assert_allclose(history - rhs, expected, atol=1e-18)


def test_combined_neutral_impurity_trajectory(tmp_path):
    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, 2, combined=True)
    active = _trajectory(state, cfg)(cfg.physics)
    delta = active - state.values[:, :, 0, 4:]
    with np.load(DATA / "combined.npz") as ref:
        _check_fields(delta, ref["delta"])
        _check_fields(delta[:, :, 1:], ref["delta"][:, :, 1:])
    assert delta[-1, 0, 0, -2] < -5e-4 and delta[-1, 0, 0, -1] > 6e-4


@pytest.mark.parametrize("n", [1, 2])
def test_model600_impurity_integrands_and_volume_integrals(tmp_path, n):
    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, n)
    table_ne = read_adas(tmp_path / "adas", "Ne", ionization=True)
    table_d = read_adas(tmp_path / "adas", "D")
    profile = NumericalProfile((0.0, 0.5, 1.0), (1.0, 0.5, 0.0))
    bg = BackgroundImpurity(2.0e16, table_d, profile)
    p = replace(
        cfg.physics,
        t_1=1.0e-3,
        modular=replace(cfg.physics.modular, impurities=(bg,), te_ev_min=1.0, rn0_min=1.0e-8),
        impurity=replace(cfg.physics.impurity, table=table_ne),
    )
    norm = p.two_temperature if n == 2 else p.modular
    n0 = norm.central_density * 1.0e20
    unit = _CHARGE * _MU_ZERO * n0
    ratio = norm.central_mass / 20.0  # Exact mod_integrals3D ratio without legacy factor.
    assert not np.isclose(ratio, mass_factors("Ne", norm.central_mass)[1])

    # Choose raw Te above te_ev_min but below t_1 so continuation lifts corr_ev > raw_ev.
    raw_ev = 10.0
    raw_t = (1.0 if n == 2 else 2.0) * raw_ev * unit
    assert (2.0 if n == 2 else 1.0) * raw_t < p.t_1
    rho = jnp.array([1.0, 1.0])
    ri = jnp.array([1.0e-8, 0.05])  # First point sits on the strict rn0_min cutoff.
    v = jnp.zeros((p.n_fields, 2)).at[p.layout.rho].set(rho).at[p.layout.te].set(raw_t)
    if n == 2:
        v = v.at[p.layout.ti].set(1.5 * raw_t)
    v = v.at[p.layout.rhoimp].set(ri)
    psi_n = jnp.array([0.0, 0.5])

    ni, ne, power, energy = impurity_integrands(v, p, psi_n)
    from jorex.physics.transport import corr_neg_temp, reduced_temperature

    corr_ev = float((1.0 if n == 2 else 0.5) * reduced_temperature(raw_t, p) / unit)
    assert corr_ev > raw_ev * 1.05
    z, _, _, _, _, cost, _ = table_ne.charge_moments(corr_ev)
    expected_ni = rho + (ratio - 1.0) * ri
    expected_ne = rho + (ratio * z - 1.0) * ri
    if n == 2:
        np.testing.assert_allclose(ni, expected_ni, rtol=1e-13)
        np.testing.assert_allclose(ne, expected_ne, rtol=1e-13)
    else:
        np.testing.assert_allclose(ni, 0.5 * (expected_ni + expected_ne), rtol=1e-13)
        np.testing.assert_array_equal(ni, ne)

    rho_corr = corr_neg_temp(
        rho,
        t_1=p.parallel.rho_1,
        t_min_neg=p.parallel.rho_min_neg,
        corr_neg_temp_coef=p.parallel.corr_neg_dens_coef,
    )
    ri_corr = corr_neg_temp(
        ri,
        t_1=p.parallel.rho_1,
        t_min_neg=p.parallel.rho_min_neg,
        corr_neg_temp_coef=(0.0, 1.0e-5),
    )
    ne_si = jnp.maximum((rho_corr + (ratio * z - 1.0) * ri_corr) * n0, 1.0e16)
    main_rate, _ = table_ne.coefficient(ne_si, corr_ev, tangent=False)
    bg_rate_raw, _ = table_d.coefficient(ne_si, raw_ev, tangent=False)
    bg_rate_corr, _ = table_d.coefficient(ne_si, corr_ev, tangent=False)
    assert not np.allclose(bg_rate_raw, bg_rate_corr, rtol=1e-2, atol=0.0)
    expected_power = ne_si * (
        jnp.where(ri > 1.0e-8, main_rate * ratio * ri_corr * n0, 0.0)
        + jnp.array([1.0, 0.5]) * 2.0e16 * bg_rate_raw
    )
    np.testing.assert_allclose(power, expected_power, rtol=1e-13)
    expected_energy = (ri * cost * ratio + (rho - ri) * 13.6) * _CHARGE * n0
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-13)

    # Volume integrals require matching physics and subtract rhoimp from main-ion density.
    with pytest.raises(ValueError, match="Model 600 physics"):
        volume_integrals(state, f0=p.f0)
    totals = volume_integrals(state, f0=p.f0, physics=p)
    assert totals["xtime_rad_power"] > 0.0
    assert totals["xtime_rad_cooling_power"] == 0.0
    assert totals["xtime_E_ion"] > 0.0
    # Removing rhoimp increases main-ion inventory and leaves kinetic energy tied to total rho.
    zero_imp = state.values.copy()
    zero_imp[..., -1] = 0.0
    clean = volume_integrals(replace(state, values=zero_imp), f0=p.f0, physics=p)
    assert totals["density_tot_t"] < clean["density_tot_t"]
    np.testing.assert_allclose(totals["kin_perp_tot_t"], clean["kin_perp_tot_t"], rtol=1e-14)
    np.testing.assert_allclose(totals["kin_par_tot_t"], clean["kin_par_tot_t"], rtol=1e-14)


def test_mass_fallback_warning_model600(tmp_path):
    _polynomial_tables(tmp_path / "adas")
    ne = read_adas(tmp_path / "adas", "Ne")
    deut = read_adas(tmp_path / "adas", "D")
    with pytest.warns(RuntimeWarning, match="2.0 u"):
        ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(), impurity=Impurity600(deut))
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(), impurity=Impurity600(ne))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("n,combined", [(1, False), (2, False), (2, True)])
def test_model600_impurity_history_preservation(tmp_path, n, combined):
    """Model 600 impurity and combined neutral+impurity histories survive rewrite and append."""
    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, n, combined=combined)
    step1 = replace(state, index_now=1, t_now=0.2, tstep=0.2)
    step2 = replace(state, index_now=2, t_now=0.4, tstep=0.2)
    p1 = tmp_path / "step1.h5"
    pr = tmp_path / "rewritten.h5"
    p2 = tmp_path / "step2.h5"

    h1 = JorekHistory(state, cfg)
    h1.append(step1)
    h1.write(p1)

    JorekHistory(load_restart(p1), cfg, source=p1).write(pr)
    with h5py.File(p1) as orig, h5py.File(pr) as rewritten:
        for key in (
            "xtime_radiation",
            "xtime_rad_power",
            "xtime_rad_cooling_power",
            "xtime_E_ion",
            "xtime_E_ion_power",
        ):
            assert key in rewritten
            np.testing.assert_array_equal(rewritten[key][:], orig[key][:])

    h2 = JorekHistory(load_restart(pr), cfg, source=pr)
    h2.append(step2)
    h2.write(p2)
    with h5py.File(p2) as f:
        t_norm = float(f["t_norm"][0])
        for key in ("xtime_radiation", "xtime_rad_power", "xtime_rad_cooling_power", "xtime_E_ion"):
            assert np.isfinite(f[key][:]).all(), key
        np.testing.assert_allclose(
            f["xtime_radiation"][:], np.cumsum(0.2 * t_norm * f["xtime_rad_power"][:]), rtol=1e-14
        )
        np.testing.assert_array_equal(f["xtime_rad_cooling_power"][:], 0.0)
        if combined:
            assert np.isfinite(f["xtime_E_ion_power"][:]).all()
            np.testing.assert_array_equal(f["xtime_E_ion"][:], 0.0)
            np.testing.assert_array_equal(f["xtime_E_ion_power"][:], 0.0)
        else:
            assert np.isfinite(f["xtime_E_ion_power"][0])
