"""Fixed impurity cooling, ADF11 conventions and signed Model 600 controls."""

import os
from dataclasses import replace
from pathlib import Path

import f90nml
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    BackgroundImpurity,
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    SolverSession,
    TwoTemperature,
    advance,
    load_namelist,
    load_restart,
    read_adas,
)
from jorex.models.model199 import Parameters, Profiles, _ParallelPoint, _point_system
from jorex.physics.impurities import background_radiation
from jorex.physics.modular import modular_coefficients
from jorex.physics.transport import transport
from jorex.physics.two_temperature import _CHARGE, _MU_ZERO, species_coefficients

DATA = Path(__file__).parent / "data/trajectories"


@pytest.fixture
def grids(tmp_path):
    # Algebraic interpolation tests only. These polynomials are not atomic
    # data. Equal SCD and ACD give p=(1/2,1/2), PLT=T and PRB=1 in cgs.
    directory = tmp_path / "tables"
    directory.mkdir()
    for kind in ("scd", "acd", "plt", "prb"):
        rows = ["1 2 3 1 1", "------", "12 15", "0 2 5", "----/ Z1= 1 /"]
        for t in (0, 2, 5):
            value = t if kind == "plt" else 0
            rows.append(f"{value}.0D0 {value}.0D0")
        (directory / f"{kind}12_h.dat").write_text("\n".join(rows))
    return directory


def test_log_grid_charge_ladder_and_matrix_slope(grids):
    table = read_adas(grids, "D")
    np.testing.assert_allclose(table.fractions, 0.5)
    # At a coronal grid point the power interpolation is exact. In a cell
    # it interpolates power, not the log of the radiation coefficient.
    grid = np.geomspace(1.0, 4.0e4, 1000)
    te = np.sqrt(grid[161] * grid[162])
    rate, slope = jax.jit(table.coefficient)(1.0e20, te)
    expected = 0.5e-6 * (1.0 + 0.5 * (grid[161] + grid[162]))
    np.testing.assert_allclose(rate, expected, rtol=2e-13)
    np.testing.assert_allclose(slope, 0.5e-6, rtol=2e-13)
    # Power per atom clamps to the first density, division uses actual ne.
    low, _ = table.coefficient(5.0e17, te)
    np.testing.assert_allclose(low, 2 * rate, rtol=2e-13)
    grad = jax.grad(lambda t: table.coefficient(1.0e20, t)[0])(te)
    h = 1.0e-5 * te
    plus, minus = (table.coefficient(1.0e20, t)[0] for t in (te + h, te - h))
    np.testing.assert_allclose(grad, (plus - minus) / (2 * h), rtol=1e-9)
    assert abs(grad / slope - 1) > 1.0e-6


@pytest.mark.parametrize(
    ("original", "broken"),
    [
        ("1 2 3 1 1", "2 2 3 1 2"),
        ("12 15", "12 12"),
        ("0 2 5", "0 2 1"),
        ("Z1= 1", "Z1= 2"),
        ("5.0D0", "nan"),
        ("5.0D0", ""),
    ],
)
def test_invalid_adf11(grids, original, broken):
    path = grids / "plt12_h.dat"
    path.write_text(path.read_text().replace(original, broken))
    with pytest.raises(ValueError, match="plt12_h.dat"):
        read_adas(grids, "H")


def test_profile_mixture_normalization_and_cutoffs(tmp_path, grids):
    (tmp_path / "profile").write_text("0 1 0\n0.5 0.5 0.25\n1 0 1\n")
    path = tmp_path / "input"
    path.write_text(
        "&in1 n_adas=2, adas_dir='tables/', imp_type='H','D', nimp_bg=1d16,2d16, "
        "nimp_bg_file='profile', nimp_bg_profile_type=1,2, "
        "central_density=0.7, central_mass=3., ne_si_min=3.5d19, Te_eV_min=5. /"
    )
    config = load_namelist(path, 600)
    assert not config.ignored_keys
    physics = config.physics
    n0 = 7.0e19
    unit = _MU_ZERO * _CHARGE * n0
    evaluate = jax.jit(background_radiation)
    flux = jnp.array([0.25, 0.5, 1.0])
    temp = jnp.full_like(flux, 2 * 10.3 * unit)
    rho = jnp.ones_like(flux)
    rate, slope = evaluate(temp, rho, flux, physics)
    value, grad = read_adas(grids, "H").coefficient(n0, 10.3)
    factor = (2 / 3) * _MU_ZERO * np.sqrt(_MU_ZERO * 3 * 1.660539040e-27 * n0) * n0
    scale = np.array([1.0, 1.0, 2.0]) * 1e16 * factor
    np.testing.assert_allclose(rate, scale * value, rtol=1e-13)
    np.testing.assert_allclose(slope, scale * grad / (2 * unit), rtol=1e-13)
    off = evaluate(jnp.array([-1.0, 8 * unit, temp[2]]), rho.at[2].set(0.5), flux, physics)
    np.testing.assert_array_equal(off, 0.0)


@pytest.mark.parametrize("split", [False, True])
def test_pressure_row_and_prescribed_matrix(split, grids):
    # Small dimensionless amplitudes keep the polynomial test well scaled.
    imp = BackgroundImpurity(1.0e-10, read_adas(grids, "H"))
    physics = ReducedMHD(
        parallel=ParallelFlow(),
        modular=ModularTransport(impurities=(imp,), eta_coul_log_dep=False),
        two_temperature=TwoTemperature(thermalization=False) if split else None,
    )
    k = 7 if split else 5
    unit = _MU_ZERO * _CHARGE * 1.0e20
    raw = (1 if split else 2) * 10.3 * unit
    state = jnp.zeros((4, physics.n_fields)).at[0, 4:6].set(jnp.array([1.2, raw]))
    state = state.at[0, k].set(raw)
    fields, norm = state[None, None, 0], jnp.zeros((1, 1))
    _, point = modular_coefficients(fields, 1.2, norm, 1.0, transport(raw), physics, None)
    species = species_coefficients(fields, norm, physics) if split else None
    profiles = Profiles(parallel=_ParallelPoint(1.2, 0.0, 0.0, 0.0), modular=point, species=species)
    profiles = jax.tree.map(lambda x: jnp.squeeze(x), profiles)
    rz = jnp.array([[2.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = Parameters(1.0, 1.0, 0.5, 0.0, 2.0, *([0.0] * 8))

    def weak(change, extra):
        return _point_system(
            change, state, jnp.zeros_like(state), rz, p, profiles._replace(modular=extra)
        )

    local = profiles.modular
    rate, slope = local.radiation
    assert rate > 0.0
    assert (slope == 0.0) == split
    matrix = jax.jacfwd(weak, has_aux=True)
    a, b = matrix(jnp.zeros_like(state), local)
    a0, b0 = matrix(jnp.zeros_like(state), local._replace(radiation=None))
    expected = jnp.zeros_like(b).at[0, k].set(-2 * 1.2 * rate)
    np.testing.assert_allclose(b - b0, expected, rtol=2e-13)
    expected = jnp.zeros_like(a).at[0, k, 0, 4].set(rate).at[0, k, 0, k].set(1.2 * slope)
    np.testing.assert_allclose(a - a0, expected, rtol=1e-8)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ("nimp_bg=-1", "nonnegative"),
        ("nimp_bg=1", "imp_type"),
        ("nimp_bg=1, imp_type='Fe'", "imp_type"),
        ("nimp_bg=1, imp_type='C', use_imp_adas=.false.", "Ar"),
        ("n_adas=6", "n_adas"),
        ("n_adas=2, nimp_bg=0,1", "nimp_bg"),
        ("nimp_bg_profile_type=1", "nimp_bg_file"),
        ("index_main_imp=1", "index_main_imp"),
        ("te_ev_min=-1", "te_ev_min"),
        ("with_impurities=.true.", "with_impurities"),
    ],
)
def test_invalid_background_settings(tmp_path, settings, message):
    path = tmp_path / "input"
    path.write_text(f"&in1 {settings} /")
    with pytest.raises(ValueError, match=message):
        load_namelist(path, 600)


def test_argon_fit_sensitivity_and_cold_limit():
    n0 = 1.0e20
    unit = _MU_ZERO * _CHARGE * n0
    settings = ModularTransport(impurities=(BackgroundImpurity(1.0e16, None),))
    physics = ReducedMHD(parallel=ParallelFlow(), modular=settings, t_min_neg=0.0)

    def rate(t, density):
        config = replace(settings, impurities=(BackgroundImpurity(density, None),))
        return background_radiation(t, 1.0, 0.0, replace(physics, modular=config))

    for ev in (0.0, 10.0, 30.0):
        t = 2.0 * unit * ev
        value, slope = rate(t, 1.0e16)
        dt, dn = jax.grad(lambda t, n: rate(t, n).rate, (0, 1))(t, 1.0e16)
        np.testing.assert_allclose([dt, dn], [slope, value / 1.0e16], rtol=1e-13)
        assert np.sign(slope) == (0 if ev == 0 else np.sign(20.0 - ev))


def test_no_silent_adas_fallback(tmp_path):
    path = tmp_path / "input"
    path.write_text("&in1 nimp_bg=1d17, imp_type='C', use_imp_adas=.true. /")
    with pytest.raises(FileNotFoundError, match="scd96_c.dat"):
        load_namelist(path, 600)
    for neutrals in (False, True):
        with pytest.raises(ValueError, match="750 ADAS"):
            load_namelist(path, 750, neutrals=neutrals)
    path.write_text("&in1 nimp_bg=1d17 /")
    assert load_namelist(path, 750, neutrals=True).physics.neutrals.nimp_bg == 1e17
    path.write_text("&in1 nimp_bg=0, imp_type='C', adas_dir='/missing/' /")
    assert not load_namelist(path, 600).physics.modular.impurities


def test_model600_neutrals_use_one_background_radiation_source(tmp_path):
    path = tmp_path / "input"
    path.write_text(
        "&in1 with_neutrals=.true., nimp_bg=1d17, imp_type='Ar', use_imp_adas=.false. /"
    )
    physics = load_namelist(path, 600).physics
    (argon,) = physics.modular.impurities
    assert argon.density == 1e17 and argon.table is None
    assert physics.neutrals.nimp_bg == 0
    with pytest.raises(ValueError, match="background cooling only once"):
        replace(physics, neutrals=replace(physics.neutrals, nimp_bg=1e17))


def _carbon():
    directory = os.environ.get("JOREX_ADAS_DIR")
    if not directory:
        pytest.skip("set JOREX_ADAS_DIR to the directory containing the 96_c ADF11 files")
    return str(Path(directory).resolve())


def test_carbon_against_jorek_radiation_function_linear():
    # JOREK 638fdb26 probe, opt_ju=.false., gradient converted from /K to /eV.
    table = read_adas(_carbon(), "C")
    n = jnp.array([2.5e17, 1.0e20, 6.3e19, 1.0e21, 2.1e22, 2.0e19])
    t = jnp.array([10.3, 27.0, 675.0, 4.0e4, 5.2e4, 1.2])
    reference = [
        [8.896412395385714e-32, -1.054446167997395e-32],
        [2.592458104914509e-34, -2.730564647187015e-35],
        [8.796559653529317e-35, -7.375541348410195e-38],
        [1.264458766850514e-34, -4.251094036652452e-42],
        [6.021232223097680e-36, -4.239329332661778e-42],
        [9.783555629404483e-35, 4.158593099410629e-34],
    ]
    got = jax.jit(table.coefficient)(n, t)
    np.testing.assert_allclose(np.stack(got, axis=-1), reference, rtol=2e-9)


@pytest.mark.parametrize(
    "case, species, mean, node, harmonic, perturbation",
    [
        ("transport_600", "Ar", -3.59987781095e-11, 44, 2, -1.55322631018e-15),
        ("species_600", "Ar", -3.60136472811e-11, 55, 1, 3.47449500993e-12),
        ("transport_600", "C", -7.77254075403e-11, 48, 3, -2.96779097761e-13),
        ("species_600", "C", -7.75847139668e-11, 71, 1, 9.29026048997e-12),
    ],
)
def test_signed_cooling_response(tmp_path, case, species, mean, node, harmonic, perturbation):
    """JOREK three-rank trajectories from 638fdb26, see docs/impurities.md."""
    folder = DATA / case
    nml = f90nml.read(folder / "input")
    group = nml["in1"]
    group.update(central_density=0.0025, tstep_n=20.0, nstep_n=3, imp_type=species, nimp_bg=1.5e15)
    if species == "C":
        group.update(adas_dir=_carbon(), ne_si_min=1e16, te_ev_min=1.0, use_imp_adas=True)
    else:
        group.update(use_imp_adas=False)
    path = tmp_path / "input"
    nml.write(path)
    start = load_restart(folder / "initial.h5")
    config = load_namelist(path, start)
    settings = config.physics.modular
    off = replace(settings, impurities=(replace(settings.impurities[0], density=0.0),))

    def run(modular):
        state = start
        session = SolverSession(config.iter_precon, config.max_steps_no_update)
        for i, dt in enumerate(config.timesteps):
            state, _ = advance(
                state,
                batch_size=8,
                tstep=dt,
                solver_session=session,
                restart_history=i == 0,
                **{**config.solver_options, "physics": replace(config.physics, modular=modular)},
            )
        return state.values[..., 5 if case == "transport_600" else 7]

    response = run(settings) - run(off)
    np.testing.assert_allclose(response[:, 0, 0].mean(), mean, rtol=2e-5)
    np.testing.assert_allclose(response[node, harmonic, 0], perturbation, rtol=1e-3)
