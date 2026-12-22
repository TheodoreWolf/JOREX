"""Surface-dependent current drive, replay conventions and derivatives."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    Bootstrap,
    FullMHD,
    ReducedMHD,
    TwoTemperature,
    advance,
    bootstrap_surfaces,
    flux_surfaces,
    load_namelist,
    load_restart,
)
from jorex.core.flux import _flux_locations, flux_search, limiter_edges
from jorex.models.model199 import reduced_element_system
from jorex.models.model710 import plane_integrals
from jorex.models.reference.kink import kink_inputs
from jorex.physics.bootstrap import _bootstrap_surfaces, _full_delta, _sauter, _source

DATA = Path(__file__).parent / "data/trajectories"


def _case():
    path = DATA / "bootstrap_303"
    initial = load_restart(path / "initial.h5")
    settings = load_namelist(path / "input", initial)
    return initial, settings.physics


def test_intermediate_profiles_against_instrumented_jorek():
    initial, phys = _case()
    assert phys.bootstrap == Bootstrap(0.0002, 0.96, jorek=True)
    surfaces = bootstrap_surfaces(initial, f0=phys.f0, options=phys.bootstrap)
    with np.load(DATA / "bootstrap_303/bootstrap.npz") as ref:
        np.testing.assert_allclose(surfaces.psi_n, ref["psi_n"], rtol=1.0e-12)
        np.testing.assert_allclose(surfaces.q, ref["q"][0], rtol=2.0e-6)
        np.testing.assert_allclose(surfaces.mean_field, ref["mean_field"][0], rtol=1.0e-6)
        np.testing.assert_allclose(
            surfaces.trapped_fraction, ref["trapped_fraction"][0], rtol=1.0e-4
        )
        assert float(surfaces.minor_radius) == pytest.approx(ref["minor_radius"][0], rel=2.0e-6)
    assert surfaces.q[0] == surfaces.q[1] == 0.0
    # Upstream skips the first nonzero surface. Check the finite result
    # independently by integrating dl/(R |grad psi|) on polar rays.
    reference = flux_surfaces(initial, [0.032], f0=phys.f0, n_theta=128)
    physical = bootstrap_surfaces(initial, f0=phys.f0)
    assert float(physical.sample(0.032)[0]) == pytest.approx(reference.q[0], rel=5.0e-4)
    assert np.all(physical.q < 0.0)
    assert np.all(np.diff(physical.trapped_fraction) > 0.0)


@pytest.mark.parametrize("replay", [True, False])
def test_moving_surfaces_and_reverse_derivative(replay):
    state, phys = _case()
    psi = jnp.asarray(state.values[state.vertex, 0, :, 0] * state.size)
    rz = jnp.asarray(state.x[state.vertex] * state.size[..., None])
    edges = limiter_edges(state)

    def quantity(scale):
        table = _bootstrap_surfaces(
            psi * scale, rz, edges, phys.f0, Bootstrap(jorek=replay, cutoff=0.96, n_theta=32)
        )
        q, ft, b = table.sample(jnp.float64(0.5), jorek=replay)
        return q + ft + b

    value, derivative = jax.jit(jax.value_and_grad(quantity))(1.0)
    assert np.isfinite(value)
    f = jax.jit(quantity)
    eps = 2.0e-5
    fd = (f(1.0 + eps) - f(1.0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(derivative, fd, rtol=1.0e-5, atol=1.0e-8)


def test_source_units_direction_cutoff_and_coefficients():
    state, phys = _case()
    opts = replace(phys.bootstrap, jorek=False, minor_radius=0.875)
    assert opts.density_unit == pytest.approx(2.0e16)
    opts = replace(opts, central_density=0.002)
    si = replace(opts, central_density=2.0e17)
    table = bootstrap_surfaces(state, f0=phys.f0, options=opts)
    assert table.minor_radius == 0.875
    s = jnp.array([0.2, 0.5, 0.73, 0.98])

    def current(options, amplitude, width):
        return _source(
            10.0,
            0.2,
            s,
            width,
            ((1.0, -0.1), (1.0e-6, amplitude), (2.0e-6, amplitude)),
            table,
            options,
            phys.f0,
            0.01,
            1.0e-8,
        )

    base = current(si, -1.0e-6, 0.2)
    assert np.all(base[:-1] > 0.0)
    assert base[-1] == 0.0
    np.testing.assert_allclose(base, -current(opts, -1.0e-6, -0.2))
    no_trapped = _sauter(jnp.float64(0.1), jnp.float64(1.0), jnp.float64(0.0))
    np.testing.assert_array_equal(no_trapped, np.zeros(3))
    grad = jax.grad(lambda slope: jnp.sum(current(opts, slope, 0.2)))(-1.0e-6)
    assert np.isfinite(grad) and grad < 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"central_density": np.nan},
        {"central_density": 1.0e-9},
        {"cutoff": 1.001},
        {"n_theta": 12},
        {"minor_radius": 0.0},
        {"minor_radius": -1.0},
        {"jorek": 1},
    ],
)
def test_invalid_bootstrap_options(bad):
    with pytest.raises((TypeError, ValueError)):
        Bootstrap(**bad)


def test_bootstrap_requires_a_profile_and_supported_physics():
    with pytest.raises(ValueError, match="equilibrium"):
        FullMHD(bootstrap=Bootstrap())
    with pytest.raises(ValueError, match="equilibrium"):
        ReducedMHD(bootstrap=Bootstrap())


def test_bootstrap_rejects_two_temperature_model750(tmp_path):
    cfg = load_namelist(DATA / "exchange_750/input", 750)
    with pytest.raises(ValueError, match="two-temperature Model 750"):
        FullMHD(
            profile=cfg.physics.profile,
            two_temperature=TwoTemperature(),
            bootstrap=Bootstrap(),
        )
    with pytest.raises(ValueError, match="two-temperature Model 750"):
        _full_delta({}, None, None, 0.0, 1.0, None, cfg.physics.profile, Bootstrap())
    path = tmp_path / "input"
    text = (DATA / "exchange_750/input").read_text().rstrip()[:-1]
    path.write_text(text + "\n bootstrap=.true.\n/\n")
    with pytest.raises(ValueError, match="Unsupported bootstrap in Model 750"):
        load_namelist(path, 750)


@pytest.mark.parametrize(
    ("case_name", "split"), [("bootstrap_303", False), ("bootstrap_401", True)]
)
def test_model600_bootstrap_matches_reduced_convention(tmp_path, case_name, split):
    folder = DATA / case_name
    base = load_restart(folder / "initial.h5")
    ref_state = replace(
        base, values=base.values[:, :1], deltas=base.deltas[:, :1], n_tor=1, n_plane=1, modes=(0,)
    )
    ref_cfg = load_namelist(folder / "input", ref_state)

    mod_state = replace(ref_state, model=600)
    mod_input = tmp_path / "input"
    text = (folder / "input").read_text().rstrip()[:-1]
    mod_input.write_text(text + "\n eta_coul_log_dep=.false., visco_old_setup=.true.\n/\n")
    mod_cfg = load_namelist(mod_input, mod_state)
    assert mod_cfg.physics.model == 600
    assert (mod_cfg.physics.two_temperature is not None) == split
    assert mod_cfg.physics.bootstrap == ref_cfg.physics.bootstrap

    def response(state, cfg, physics):
        dt = cfg.timesteps[0]
        opts = {**cfg.solver_options, "physics": physics}
        on, _ = advance(state, tstep=dt, batch_size=16, restart_history=True, **opts)
        off, _ = advance(
            state,
            tstep=dt,
            batch_size=16,
            restart_history=True,
            **{**opts, "physics": replace(physics, bootstrap=None)},
        )
        return np.asarray(on.values - off.values)

    ref_resp = response(ref_state, ref_cfg, ref_cfg.physics)
    mod_resp = response(mod_state, mod_cfg, mod_cfg.physics)
    for field, floor in ((0, 1.0e-8), (2, 1.0e-6)):
        expected = ref_resp[..., field]
        actual = mod_resp[..., field]
        assert np.linalg.norm(expected) > floor
        rel = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        assert rel < (1.0e-11 if not split else 1.0e-5)

    # Also verify default Coulomb-log Model 600 preserves the signed induction drive.
    surf = bootstrap_surfaces(mod_state, f0=mod_cfg.physics.f0, options=mod_cfg.physics.bootstrap)
    axis, _, _, bnd, *_ = _flux_locations(
        mod_state.values[mod_state.vertex, 0, :, 0] * mod_state.size,
        mod_state.x[mod_state.vertex] * mod_state.size[..., None],
        flux_search(mod_state),
    )
    e = len(mod_state.vertex) // 2
    v = mod_state.vertex[e]
    args = (
        mod_state.values[v],
        mod_state.deltas[v],
        mod_state.x[v],
        mod_state.size[e],
        axis,
        bnd,
        mod_cfg.timesteps[0],
        mod_cfg.timesteps[0],
    )
    _, ref_rhs_on = reduced_element_system(
        *args, ref_cfg.physics, bootstrap_table=surf, n_plane=1, modes=(0,)
    )
    _, ref_rhs_off = reduced_element_system(
        *args, replace(ref_cfg.physics, bootstrap=None), n_plane=1, modes=(0,)
    )
    default_physics = replace(
        mod_cfg.physics, modular=replace(mod_cfg.physics.modular, eta_coul_log_dep=True)
    )
    _, mod_rhs_on = reduced_element_system(
        *args, default_physics, bootstrap_table=surf, n_plane=1, modes=(0,)
    )
    _, mod_rhs_off = reduced_element_system(
        *args, replace(default_physics, bootstrap=None), n_plane=1, modes=(0,)
    )
    ref_drive = np.asarray(ref_rhs_on - ref_rhs_off)[..., 0]
    mod_drive = np.asarray(mod_rhs_on - mod_rhs_off)[..., 0]
    assert np.linalg.norm(ref_drive) > 1.0e-13
    assert float(np.sum(mod_drive * ref_drive)) > 0.0


def test_model750_single_temperature_bootstrap_matches_710(tmp_path):
    folder = DATA / "bootstrap_710"
    full_state = load_restart(folder / "initial.h5")
    ref_cfg = load_namelist(folder / "input", full_state)

    for table in ("rho.dat", "T.dat", "ffprime.dat"):
        (tmp_path / table).symlink_to((folder / table).resolve())
    mod_input = tmp_path / "input"
    text = (folder / "input").read_text().rstrip()[:-1]
    mod_input.write_text(text + "\n eta_coul_log_dep=.false.\n/\n")
    mod_cfg = load_namelist(mod_input, replace(full_state, model=750))
    assert mod_cfg.physics.model == 750
    assert mod_cfg.physics.two_temperature is None
    assert mod_cfg.physics.bootstrap == ref_cfg.physics.bootstrap

    ref_state = replace(
        full_state,
        values=full_state.values[:, :1],
        deltas=full_state.deltas[:, :1],
        n_tor=1,
        n_plane=1,
        modes=(0,),
    )
    mod_state = replace(ref_state, model=750)

    ref_data, _ = kink_inputs(
        ref_state, profile=ref_cfg.physics.profile, bootstrap=ref_cfg.physics.bootstrap
    )
    ref_base, _ = kink_inputs(ref_state, profile=ref_cfg.physics.profile)
    mod_data, _ = kink_inputs(
        mod_state, profile=mod_cfg.physics.profile, bootstrap=mod_cfg.physics.bootstrap
    )
    mod_base, _ = kink_inputs(mod_state, profile=mod_cfg.physics.profile)
    ref_src = np.asarray(ref_data["source"][..., 2] - ref_base["source"][..., 2])
    mod_src = np.asarray(mod_data["source"][..., 2] - mod_base["source"][..., 2])
    assert np.linalg.norm(ref_src) > 1.0e-5
    np.testing.assert_allclose(mod_src, ref_src, rtol=1.0e-13, atol=1.0e-15)

    def response(state, cfg, physics):
        dt = cfg.timesteps[0]
        opts = {**cfg.solver_options, "mode_families": None, "physics": physics}
        on, _ = advance(state, tstep=dt, batch_size=16, restart_history=True, **opts)
        off, _ = advance(
            state,
            tstep=dt,
            batch_size=16,
            restart_history=True,
            **{**opts, "physics": replace(physics, bootstrap=None)},
        )
        return np.asarray(on.values - off.values)

    ref_resp = response(ref_state, ref_cfg, ref_cfg.physics)
    matched_750 = replace(mod_cfg.physics, jorek_linearization=True)
    mod_resp = response(mod_state, mod_cfg, matched_750)
    for field, floor, limit in ((0, 1.0e-7, 1.0e-5), (1, 1.0e-9, 1.0e-3), (2, 1.0e-9, 1.0e-3)):
        expected = ref_resp[..., field]
        actual = mod_resp[..., field]
        assert np.linalg.norm(expected) > floor
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < limit

    # Also verify default Model 750 settings (jorek_linearization=False, Coulomb log on).
    e = len(mod_state.vertex) // 2
    elem_on = {k: jnp.asarray(v[e]) for k, v in mod_data.items() if k != "spectrum"}
    elem_off = {k: jnp.asarray(v[e]) for k, v in mod_base.items() if k != "spectrum"}
    default_750 = replace(
        mod_cfg.physics, modular=replace(mod_cfg.physics.modular, eta_coul_log_dep=True)
    )
    rhs = jax.jit(lambda elem, dt, p: plane_integrals(elem, dt, p)[4], static_argnums=(2,))
    rhs_ref_on = rhs(
        {k: jnp.asarray(v[e]) for k, v in ref_data.items() if k != "spectrum"},
        ref_cfg.timesteps[0],
        ref_cfg.physics,
    )
    rhs_ref_off = rhs(
        {k: jnp.asarray(v[e]) for k, v in ref_base.items() if k != "spectrum"},
        ref_cfg.timesteps[0],
        replace(ref_cfg.physics, bootstrap=None),
    )
    rhs_mod_on = rhs(elem_on, mod_cfg.timesteps[0], default_750)
    rhs_mod_off = rhs(elem_off, mod_cfg.timesteps[0], replace(default_750, bootstrap=None))
    ref_drive = np.asarray(rhs_ref_on - rhs_ref_off).reshape(-1, 16, 8)[..., 0]
    mod_drive = np.asarray(rhs_mod_on - rhs_mod_off).reshape(-1, 16, 8)[..., 0]
    assert np.linalg.norm(ref_drive) > 1.0e-10
    assert float(np.sum(mod_drive * ref_drive)) > 0.0


def test_cli_bootstrap_model_support(capsys):
    from jorex.cli import _build_parser, _resolve_run_options

    parser = _build_parser()

    def resolve(state, config, *extra):
        parsed = parser.parse_args(["dummy.h5", *extra])
        return _resolve_run_options(parser, parsed, state, config, config.physics, False)[0]

    # Model 600 (single-T) and single-temperature Model 750 accept --bootstrap.
    folder_303 = DATA / "bootstrap_303"
    state_600 = replace(load_restart(folder_303 / "initial.h5"), model=600)
    cfg_600 = load_namelist(folder_303 / "input", state_600)
    phys_600 = resolve(state_600, cfg_600, "--bootstrap", "sauter")
    assert phys_600.bootstrap is not None and not phys_600.bootstrap.jorek

    folder_710 = DATA / "bootstrap_710"
    state_750_single = replace(load_restart(folder_710 / "initial.h5"), model=750)
    cfg_750_single = load_namelist(folder_710 / "input", state_750_single)
    phys_750_single = resolve(state_750_single, cfg_750_single, "--bootstrap", "sauter")
    assert phys_750_single.bootstrap is not None and not phys_750_single.bootstrap.jorek

    # Split-temperature Model 750 is rejected with the updated message.
    folder_750 = DATA / "exchange_750"
    state_750_split = load_restart(folder_750 / "initial.h5")
    cfg_750_split = load_namelist(folder_750 / "input", state_750_split)
    with pytest.raises(SystemExit):
        resolve(state_750_split, cfg_750_split, "--bootstrap", "sauter")
    assert (
        "--bootstrap requires a Model 303, 401, 600, 710 or single-temperature 750 namelist"
        in capsys.readouterr().err
    )
