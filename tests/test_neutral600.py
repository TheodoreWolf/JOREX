"""Fixed-boundary Model 600 fluid neutral layouts, balances and Fortran controls."""

from dataclasses import replace
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    BackgroundImpurity,
    FieldLayout,
    FluidNeutrals,
    JorekHistory,
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    prepare_stepper,
    volume_integrals,
    write_checkpoint,
)
from jorex.models.model199 import Profiles, _ParallelPoint, _point_system
from jorex.physics.modular import ModularPoint
from jorex.physics.neutral600 import deuterium_rates, neutral_coefficients
from jorex.physics.two_temperature import _CHARGE, _MU_ZERO

DATA = Path(__file__).parent / "data/neutral600"


@pytest.fixture(scope="module", params=["1t", "2t"])
def case(request):
    name = request.param
    state, cfg = initialize_from_namelist(
        DATA / f"{name}.input",
        600,
        neutrals=True,
        n_tor=3,
        n_plane=4,
        seeds={"rhon": (0.002, -0.001), "vpar": (0.00015, 0.00010), "rho": (0.001, 0.001)},
    )
    return name, state, cfg


def test_restart_and_startup(case, tmp_path):
    name, state, cfg = case
    split = name == "2t"
    layout = state.layout
    assert (
        layout
        == cfg.physics.layout
        == FieldLayout.for_model(600, two_temperature=split, neutrals=True)
    )
    assert layout.fields[5:] == (("Ti", "vpar", "Te", "rhon") if split else ("T", "vpar", "rhon"))
    assert layout.thermal_indices == ((4, 5, 7) if split else (4, 5))
    assert state.values[0, 0, 0, layout.rhon] > 0.014
    assert np.linalg.norm(state.values[:, 1:, :, layout.rhon]) > 0.0
    for compact in (False, True):
        path = tmp_path / f"restart-{compact}.h5"
        if compact:
            write_checkpoint(path, state)
        else:
            JorekHistory(state, cfg).write(path)
        restored = load_restart(path)
        assert restored.layout == layout
        np.testing.assert_array_equal(restored.values, state.values)
        with pytest.raises(ValueError, match="layout"):
            load_restart(path, neutrals=False)
        with h5py.File(path, "r+") as f:
            del f.attrs["jorex_neutrals"]
        assert load_restart(path, neutrals=True).layout == layout
        raw = load_restart(path)
        assert raw.layout.two_temperature and raw.layout.neutrals == split
        if not split:
            with pytest.raises(ValueError, match="Incompatible physics"):
                prepare_stepper(raw, physics=cfg.physics)
    with pytest.raises(ValueError, match="layout"):
        load_namelist(DATA / f"{name}.input", state, neutrals=False)


def test_build_switches(tmp_path):
    with pytest.raises(ValueError, match="Model 600"):
        ReducedMHD(parallel=ParallelFlow(), neutrals=FluidNeutrals())
    with pytest.raises(ValueError, match="Model 600"):
        FieldLayout.from_width(600, 7, neutrals=True)
    with pytest.raises(ValueError, match="Model 600"):
        FieldLayout.from_width(600, 9, neutrals=False)
    path = tmp_path / "input"
    path.write_text("&in1 with_neutrals=.true., central_mass=2.3, rn0_min=1.d-6 /")
    p = load_namelist(path, 600).physics
    assert p.layout.neutrals and p.modular.central_mass == 2.3 and p.modular.rn0_min == 1.0e-6
    with pytest.raises(ValueError, match="Conflicting"):
        load_namelist(path, 600, neutrals=False)
    for option in ("with_vpar=.false.", "delta_n_convection=1", "deuterium_adas=.true."):
        path.write_text(f"&in1 with_neutrals=.true., {option} /")
        with pytest.raises(ValueError, match=option.split("=")[0]):
            load_namelist(path, 600)


def test_neutral_table(tmp_path):
    (tmp_path / "gas").write_text("0.0 0.003\n0.5 0.004\n1.0 0.005\n")
    path = tmp_path / "input"
    path.write_text("&in1 rhon_file='gas' /")
    with pytest.raises(ValueError, match="rhon_file"):
        load_namelist(path, 600)
    p = load_namelist(path, 600, neutrals=True).physics
    value, slope = p.equilibrium.neutral_density.evaluate(0.25, 0.1)
    np.testing.assert_allclose([value, slope], [0.0035, 0.02])


def test_deuterium_rates_against_fortran():
    # atomic_coeff_deuterium at 19 eV, central_density=0.9 and central_mass=2.3.
    unit = _CHARGE * _MU_ZERO * 0.9e20

    def rates(t):
        return jnp.stack(deuterium_rates(t, 0.9, 2.3))

    values, slopes = jax.jvp(rates, (19.0 * unit,), (1.0,))
    np.testing.assert_allclose(
        values,
        [1.370070264050221, 1.983552585155675e-6, 1.187634190622821e-4, 1.023213489704458e-9],
        rtol=2e-12,
    )
    np.testing.assert_allclose(
        slopes,
        [3613.496506372964, -5.835550733266727e-3, 0.223247756405931, -4.597292339378477e-7],
        rtol=2e-12,
    )
    for ev in (-1.0, 0.05, 2.0e4):
        np.testing.assert_array_equal(jax.jacrev(rates)(ev * unit), 0.0)
    np.testing.assert_allclose(rates(0.05 * unit), [0, 1.0052538352381643e-2, 0, 0])
    np.testing.assert_allclose(rates(2e4 * unit), rates(1.1e4 * unit))


@pytest.mark.parametrize("rn", [0.0, 0.08])
def test_particle_momentum_and_pressure_balance(rn, synthetic_element):
    # Identity element mapping, nonzero poloidal and parallel speeds.
    gas = FluidNeutrals(d_neutral_x=0.3, d_neutral_y=0.2, d_neutral_p=0.1)
    physics = ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(), neutrals=gas)
    p = synthetic_element[-1]._replace(dt=1.0, dt_prev=1.0, zeta=0.0, f0=4.0)
    q = jnp.zeros((4, 8)).at[0, 4:].set(jnp.array([1.2, 0.002, 0.01, rn]))
    q = q.at[1, 1].set(0.003).at[1:, 7].set(jnp.array([0.5, -0.2, 0.1]))
    n = neutral_coefficients(q[0], physics)
    profiles = Profiles(
        parallel=_ParallelPoint(1.2, 0.0, 0.0, 0.0),
        modular=ModularPoint(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
        neutrals=n,
    )
    rz = jnp.array([[2.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    zero = jnp.zeros_like(q)
    _, rhs = _point_system(zero, q, zero, rz, p, profiles)
    ion = 1.2 * rn * n.rates.ionization
    rec = 1.2**2 * n.rates.recombination
    source = ion - rec
    assert (source > 0) == bool(rn)
    assert (n.rates.ionization > 0) == bool(rn)
    np.testing.assert_allclose(rhs[0, 4], 2 * source)
    np.testing.assert_allclose(rhs[:, 7], [-2 * source, -0.3, 0.08, -0.005])
    np.testing.assert_allclose(rhs[1, 1], 8 * source * 0.003)
    np.testing.assert_allclose(rhs[0, 6], -2 * source * 0.01 * 4)
    heating = (4 * 0.003**2 + 4 * 0.01**2) * ion / 3
    cooling = 0.002 * rec / 3 + 1.84e-4 * ion
    cooling += 1.2 * (1.2 * n.rates.continuum + n.corrected_density * n.rates.line)
    np.testing.assert_allclose(rhs[0, 5], 2 * (heating - cooling))

    # The previous neutral increment contributes only to its own Gear row.
    gear = p._replace(zeta=0.5, dt_prev=2.0)
    previous = zero.at[0, 7].set(0.03)
    _, history = _point_system(zero, q, previous, rz, gear, profiles)
    np.testing.assert_allclose(history - rhs, zero.at[0, 7].set(0.01))


def test_signed_jorek_evolution_and_ionization_control(case, tmp_path):
    name, state, cfg = case
    solver = prepare_stepper(state, batch_size=4, **cfg.solver_options)
    p = cfg.physics

    @jax.jit
    def step(v, d, cost):
        physics = replace(p, neutrals=replace(p.neutrals, ksi_ion=cost))
        return solver.step(v, d, physics=physics)

    def evolve(cost, history=None):
        v, d = state.values, state.deltas
        cur = state
        out = []
        for i, dt in enumerate(cfg.timesteps, 1):
            v, d = step(v, d, cost)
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

    history = JorekHistory(state, cfg)
    active = evolve(p.neutrals.ksi_ion, history=history)
    out_path = tmp_path / f"neutral_{name}.h5"
    history.write(out_path)
    expected_hist = (
        {
            "xtime_E_ion": [0.13964335, 0.27861736, 0.41692490],
            "xtime_E_ion_power": [7180072.46520703, 7145656.67343009, 7111388.67507845],
            "xtime_rad_cooling_power": [3773109.48457204, 3755485.68798089, 3737928.59581998],
            "xtime_radiation": [0.07341291, 0.14648307, 0.21921176],
        }
        if name == "1t"
        else {
            "xtime_E_ion": [0.13964133, 0.27861132, 0.41691289],
            "xtime_E_ion_power": [7179968.27721241, 7145450.25710623, 7111081.96244112],
            "xtime_rad_cooling_power": [3773070.42153757, 3755408.34701025, 3737813.75078442],
            "xtime_radiation": [0.07341215, 0.14648080, 0.21920726],
        }
    )
    with h5py.File(out_path) as f:
        for key, ref_arr in expected_hist.items():
            np.testing.assert_allclose(f[key][:], ref_arr, rtol=1e-7, err_msg=key)
    control = evolve(0.0)
    change = active - state.values[:, :, 0, 4:]
    response = active[-1] - control[-1]
    te = state.layout.te - 4
    assert change[-1, 0, 0, 0] > 2e-4 and change[-1, 0, 0, -1] < -2e-4
    assert response[0, 0, te] < -3e-9
    assert response[0, 0, 0] < -2e-9 and response[0, 0, -1] > 2e-9
    with np.load(DATA / f"{name}.npz") as ref:
        for actual, expected in ((change, ref["delta"]), (response, ref["response"])):
            # Each field must match independently, preserving both phase and sign.
            for k in range(expected.shape[-1]):
                error = np.linalg.norm(actual[..., k] - expected[..., k])
                assert error < 1.0e-5 * np.linalg.norm(expected[..., k])


def test_neutral_diagnostics_and_history_preservation(case, tmp_path):
    """Neutral radiation/ionization histories match JOREK and survive restart rewrites."""
    name, state, cfg = case
    p = cfg.physics
    totals = volume_integrals(state, f0=p.f0, physics=p)
    assert totals["xtime_rad_power"] > totals["xtime_rad_cooling_power"] > 0.0
    assert totals["xtime_E_ion_power"] > 0.0

    # Analytic background argon adds equally to radiation and cooling power.
    argon = replace(p, modular=replace(p.modular, impurities=(BackgroundImpurity(1.0e17, None),)))
    with_bg = volume_integrals(state, f0=p.f0, physics=argon)
    diff_rad = with_bg["xtime_rad_power"] - totals["xtime_rad_power"]
    diff_cool = with_bg["xtime_rad_cooling_power"] - totals["xtime_rad_cooling_power"]
    assert diff_rad > 0.0
    np.testing.assert_allclose(diff_rad, diff_cool, rtol=1e-13)
    np.testing.assert_allclose(
        with_bg["xtime_E_ion_power"], totals["xtime_E_ion_power"], rtol=1e-13
    )

    # Record step 1, rewrite bit-for-bit, then append step 2 without NaNs.
    step1 = replace(state, index_now=1, t_now=0.1, tstep=0.1)
    step2 = replace(state, index_now=2, t_now=0.2, tstep=0.1)
    first_path = tmp_path / f"{name}_step1.h5"
    rewritten_path = tmp_path / f"{name}_rewritten.h5"
    second_path = tmp_path / f"{name}_step2.h5"

    h1 = JorekHistory(state, cfg)
    h1.append(step1)
    h1.write(first_path)

    # Pure rewrite must preserve all 4 neutral history datasets bit-for-bit.
    JorekHistory(load_restart(first_path), cfg, source=first_path).write(rewritten_path)
    channels = (
        "xtime_radiation",
        "xtime_rad_power",
        "xtime_rad_cooling_power",
        "xtime_E_ion",
        "xtime_E_ion_power",
    )
    with h5py.File(first_path) as f1, h5py.File(rewritten_path) as f2:
        for key in channels:
            assert key in f2
            assert np.isfinite(f2[key][:]).all(), key
            np.testing.assert_array_equal(f2[key][:], f1[key][:])

    # Resuming and appending accumulates cleanly from the restored cumulative totals.
    h2 = JorekHistory(load_restart(rewritten_path), cfg, source=rewritten_path)
    h2.append(step2)
    h2.write(second_path)
    with h5py.File(second_path) as f:
        t_norm = float(f["t_norm"][0])
        for key in channels:
            assert f[key].shape == (2,), key
            assert np.isfinite(f[key][:]).all(), key
        np.testing.assert_allclose(
            f["xtime_radiation"][:], np.cumsum(0.1 * t_norm * f["xtime_rad_power"][:]), rtol=1e-14
        )
        np.testing.assert_allclose(
            f["xtime_E_ion"][:], np.cumsum(0.1 * t_norm * f["xtime_E_ion_power"][:]), rtol=1e-14
        )
