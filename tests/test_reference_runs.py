"""Compact JOREK trajectories. Compare every energy table and the final fields."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import (
    SolverSession,
    advance,
    compare_trajectory,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    modal_energies,
)

DATA = Path(__file__).parent / "data/trajectories"


def _replay(state, config, geometry, folder, *, mesh_atol=0.0, rtol=1.0e-3, krylov="gmres"):
    with np.load(folder / "reference.npz") as ref:
        energies = ref["energies"]
        vpar = ref["parallel_velocity"] if "vpar" in state.fields else None
        species = ref["temperatures"] if "Te" in state.fields else None
        neutral = ref["neutral_density"] if state.neutrals else None
        times = ref["times"]
        values = ref["final_values"] if "final_values" in ref else ref["values"][-1]
    session = SolverSession(config.iter_precon, config.max_steps_no_update)
    expected = np.concatenate(
        (energies[:, :, :1], energies[:, :, 1::2] + energies[:, :, 2::2]), axis=2
    )
    trial = []
    for i, (dt, t, energy) in enumerate(zip(config.timesteps, times, expected, strict=True)):
        state, info = advance(
            state,
            tstep=dt,
            batch_size=8,
            require_positive=True,
            check_linear_residual=True,
            solver_session=session,
            restart_history=i == 0 and config.restart,
            krylov=krylov,
            **config.solver_options,
        )
        assert state.t_now == t
        if vpar is not None:
            # Reduced kinetic energy does not measure parallel motion.
            # Compare the complete signed coefficients at every time.
            error = np.linalg.norm(state.values[..., 6] - vpar[i])
            assert error <= rtol * np.linalg.norm(vpar[i])
        if neutral is not None:
            exact = neutral[i]
            trial_n = state.values[..., -1]
            # Check the inventory and the signed non-axisymmetric part.
            assert np.linalg.norm(trial_n - exact) <= rtol * np.linalg.norm(exact)
            scale = np.linalg.norm(exact[:, 1:])
            if scale > 0.0:
                assert np.linalg.norm((trial_n - exact)[:, 1:]) <= rtol * scale
        if species is not None:
            # The equilibrium would dominate a norm over all temperature
            # coefficients. Require the signed perturbations and the Ti-Te
            # difference to evolve correctly, independently of the mean.
            ion = state.values[:, 1:, :, state.fields.index("Ti")]
            electron = state.values[:, 1:, :, state.fields.index("Te")]
            ti, te = species[i, :, 1:, :, 0], species[i, :, 1:, :, 1]
            for a, b in ((ion, ti), (electron, te)):
                assert np.linalg.norm(a - b) <= rtol * np.linalg.norm(b)
            if folder.name == "kink_750":
                # Identical species starts with no heating or conduction.
                # The reference imbalance is solver noise (~1e-18).
                assert max(
                    np.linalg.norm(ion - electron), np.linalg.norm(ti - te)
                ) < 1.0e-6 * np.linalg.norm(ti)
            else:
                assert np.linalg.norm((ion - electron) - (ti - te)) <= rtol * np.linalg.norm(
                    ti - te
                )
        assert info.linear_residual.relative < 1.0e-7
        if config.newton is not None:
            assert info.newton is not None
            assert config.newton.jorek_linear_residual
            assert info.newton.relative_residuals[-1] <= config.newton.rtol
            assert np.all(np.diff(info.newton.relative_residuals) < 0)
            if folder.name == "newton_199":
                assert len(info.newton.damping) == (1, 1, 2, 2)[i]
        trial.append(modal_energies(state))
        np.testing.assert_allclose(trial[-1], energy, rtol=rtol, atol=0.0)
        if config.mode_families and config.mode_families.direct:
            assert info.iterations == 0 and session.factorizations == i + 1
    last = replace(
        geometry, values=values, t_now=times[-1], index_now=geometry.index_now + len(times)
    )
    comparison = compare_trajectory([state], [last], mesh_atol=mesh_atol)
    print(folder.name, len(times), comparison.assert_matches(rtol=rtol))
    return np.stack(trial), expected, state.values


@pytest.mark.parametrize(
    ("name", "start"),
    [
        ("transport_750", "exchange_750"),
        ("nonlinear_750", "exchange_750"),
        ("neutral_gear_750", "neutral_750"),
        ("recombination_750", "recombination_750"),
        ("eqdsk_199", "eqdsk_199"),
        ("rmp_303", "wave_303"),
        ("rmp_second_303", "wave_303"),
        ("rmp_401", "exchange_401"),
        # The Model 710 namelist needs the RMP switches exposed. See the guide.
        ("rmp_710", "nonlinear_710"),
        ("undriven_303", "wave_303"),
        ("undriven_401", "exchange_401"),
        ("newton_199", "tearing_199"),
        ("newton_303", "wave_303"),
        ("newton_401", "exchange_401"),
        ("newton_710", "nonlinear_710"),
        ("tear_long", "tearing_199"),
        ("kink_long", "linear_710"),
        ("axisymmetric_199", "axisymmetric_199"),
        ("direct_199", "direct_199"),
        ("drift_710", "nonlinear_710"),
        ("constant_710", "nonlinear_710"),
        ("friction_710", "nonlinear_710"),
        ("neo_710", "nonlinear_710"),
        ("rotation_710", "nonlinear_710"),
        ("angular_303", "wave_303"),
        ("rotation_401", "exchange_401"),
        ("drift_303", "wave_303"),
        ("drift_401", "exchange_401"),
        ("neo_303", "wave_303"),
        ("wave_303", "wave_303"),
        ("exchange_401", "exchange_401"),
        ("control_401", "exchange_401"),
        ("gear_401", "exchange_401"),
        ("gear_303", "wave_303"),
        ("shaped_199", "shaped_199"),
        ("poloidal_199", "poloidal_199"),
    ],
)
def test_reference_restart(name, start):
    state = load_restart(DATA / start / "initial.h5")
    initial = state
    if name == "shaped_199":
        # A general sparse graph has no guarantee of radial block numbering.
        order = np.random.default_rng(1234).permutation(state.index.max() + 1)
        state = replace(state, index=order[state.index])
    config = load_namelist(DATA / name / "input", state)
    _replay(state, config, initial, DATA / name)


@pytest.mark.parametrize(
    ("name", "model", "period", "mesh_atol", "rtol"),
    [
        ("rectangle_199", 199, 1, 1.0e-11, 5.0e-3),
        ("poloidal_199", 199, 1, 1.0e-11, 1.0e-3),
        ("polar_710", 710, 2, 1.0e-11, 1.0e-3),
        ("aligned_199", 199, 1, 8.0e-5, 1.0e-3),
        ("shaped_199", 199, 1, 3.0e-6, 1.0e-3),
        ("square_polar_199", 199, 1, 1.0e-11, 1.0e-2),
        ("linear_710", 710, 2, 3.0e-6, 1.0e-3),
        ("kink_750", 750, 2, 3.0e-6, 1.0e-3),
    ],
)
def test_reference_without_fortran_initialization(name, model, period, mesh_atol, rtol):
    folder = DATA / name
    # No JOREK fields or mesh are passed to the grid, equilibrium or evolution.
    seeds = np.array([1.0, -0.35, 0.45, 0.8]) * (1.0e-6 if model in (710, 750) else 1.0e-5)
    if name == "poloidal_199":
        seeds *= 10  # Resolve the otherwise tiny mean kinetic energy.
    state, config = initialize_from_namelist(
        folder / "startup.input", model, n_tor=5, n_plane=8, n_period=period, amplitudes=seeds
    )
    assert not config.restart
    geometry = load_restart(folder / "initial.h5")
    np.testing.assert_allclose(state.x, geometry.x, rtol=0, atol=mesh_atol)
    _replay(state, config, geometry, folder, mesh_atol=mesh_atol, rtol=rtol)


@pytest.mark.parametrize(
    ("model", "name"),
    [(303, "wave_303"), (401, "exchange_401"), (600, "transport_600"), (600, "species_600")],
)
def test_pressure_wave_from_namelist(model, name):
    folder = DATA / name
    seeds = {
        "vpar": [2.0e-5, 0.0, 0.0, 1.0e-5],
        "rho": [0.0, 0.005, -0.01, 0.0],
        "psi": [3.0e-7, 0.0, 0.0, 1.0e-7],
    }
    if name == "species_600":
        seeds["vpar"] = np.array(seeds["vpar"]) * 32
        seeds["u"] = 0.013 * seeds["vpar"]
        seeds["w"] = -40 * seeds["u"]
    if model == 401 or name == "species_600":
        seeds.update(Ti=[8.0e-8, 0.0, -2.0e-8, 0.0], Te=[-6.0e-8, 0.0, 3.0e-8, 0.0])
    state, config = initialize_from_namelist(
        folder / "startup.input", model, n_tor=5, n_plane=8, seeds=seeds, equilibrium_backend="jax"
    )
    geometry = load_restart(folder / "initial.h5")
    _replay(state, config, geometry, folder, mesh_atol=8.0e-5, rtol=1.0e-3)


@pytest.mark.parametrize(
    ("base", "cases"),
    [
        (
            "transport_600",
            {
                "cutoffs_600": {4: 1.0e-5, 5: 1.0e-5},
                "confined_600": {0: 1.0e-5, 2: 1.0e-5},
                "pinch_600": {4: 1.0e-5, 6: 0.016},
                "pinch_table_600": {4: 1.0e-5, 6: 0.016},
            },
        ),
        (
            "species_600",
            {
                "viscous_600": {5: 2.0e-4},
                "parallel_heat_600": {5: 2.0e-4},
                "heat_table_600": {5: 2.0e-4, 7: 2.0e-4},
                "old_viscosity_600": {1: 2.0e-4, 3: 2.0e-4},
            },
        ),
    ],
)
def test_modular_transport_response(base, cases):
    """Resolve the small signed responses separately from background energy."""
    initial = load_restart(DATA / base / "initial.h5")

    def solve(name):
        folder = DATA / name
        config = load_namelist(folder / "input", initial)
        _, _, trial = _replay(initial, config, initial, folder, rtol=5.0e-4)
        with np.load(folder / "reference.npz") as ref:
            return trial, ref["final_values"]

    baseline, control = solve(base)
    for name, limits in cases.items():
        trial, reference = solve(name)
        for column, rtol in limits.items():
            response = (trial - baseline)[..., column]
            expected = (reference - control)[..., column]
            assert np.linalg.norm(expected) > 1.0e-15
            error = np.linalg.norm(response - expected) / np.linalg.norm(expected)
            print(name, initial.fields[column], error)
            assert error < rtol


def test_single_750_radial_advection():
    folder = DATA / "single_750"
    state = load_restart(folder / "initial.h5")
    config = load_namelist(folder / "input", state)
    # The radial pressure column in 750 uses Te instead of T. Match
    # the pinned build on request and check the default against 710.
    assert not config.physics.jorek_linearization
    stock = replace(config, physics=replace(config.physics, jorek_linearization=True))
    _replay(state, stock, state, folder, rtol=1.0e-4)
    _replay(state, config, state, DATA / "linear_710", rtol=1.0e-4)


def test_neutral_single_750():
    folder = DATA / "neutral_single_750"
    state = load_restart(folder / "initial.h5")
    config = load_namelist(folder / "input", state)
    stock = replace(config, physics=replace(config.physics, jorek_linearization=True))
    _replay(state, stock, state, folder)
    _replay(state, config, state, folder)


def test_neutral_response_750():
    initial = load_restart(DATA / "neutral_750/initial.h5")

    def solve(name):
        folder = DATA / name
        cfg = load_namelist(folder / "input", initial)
        _, _, trial = _replay(initial, cfg, initial, folder)
        with np.load(folder / "reference.npz") as ref:
            return trial, ref["final_values"]

    baseline, control = solve("neutral_750")
    for name in ("neutral_diffusion_750", "ionization_cost_750"):
        trial, expected = solve(name)
        for field in ("rho", "Ti", "Te", "rhon"):
            col = initial.fields.index(field)
            exact = (expected - control)[..., col]
            change = (trial - baseline)[..., col]
            assert np.linalg.norm(exact) > 1.0e-12
            error = np.linalg.norm(change - exact) / np.linalg.norm(exact)
            print(name, field, error)
            assert error < 1.0e-3


def test_exchange_750_from_namelist():
    folder = DATA / "exchange_750"
    state, config = initialize_from_namelist(
        folder / "startup.input",
        750,
        n_tor=5,
        n_plane=8,
        n_period=2,
        seeds={
            "A3": [1.0e-6, -0.35e-6, 0.45e-6, 0.8e-6],
            "Ti": [1.5e-4, 0, -3.0e-5, 0],
            "Te": [-1.2e-4, 0, 4.0e-5, 0],
        },
    )
    geometry = load_restart(folder / "initial.h5")
    _replay(state, config, geometry, folder, mesh_atol=3.0e-6)


@pytest.mark.parametrize(
    ("base", "cases"),
    [
        (
            "control_750",
            {
                "exchange_750": ("Ti", "Te"),
                "conductivity_750": ("Ti", "Te"),
                "drift_750": ("A3", "uR"),
            },
        ),
        (
            "control_750",
            {
                "positive_750": ("A3", "AZ"),
                "negative_750": ("A3", "AZ"),
                "hyper_750": ("rho", "Ti", "Te"),
            },
        ),
        ("resistivity_750", {"ohmic_750": ("Te",)}),
    ],
)
def test_transport_response_750(base, cases):
    initial = load_restart(DATA / "exchange_750/initial.h5")

    def solve(name):
        folder = DATA / name
        if name == "positive_750":
            with pytest.warns(RuntimeWarning, match="amplifies"):
                cfg = load_namelist(folder / "input", initial)
        else:
            cfg = load_namelist(folder / "input", initial)
        _, energies, trial = _replay(initial, cfg, initial, folder)
        with np.load(folder / "reference.npz") as ref:
            return trial, ref["final_values"], energies[-1, 0, 1]

    baseline, control, energy = solve(base)
    for name, fields in cases.items():
        trial, expected, result = solve(name)
        for field in fields:
            col = initial.fields.index(field)
            exact = (expected - control)[..., col]
            change = (trial - baseline)[..., col]
            assert np.linalg.norm(exact) > 1.0e-15
            error = np.linalg.norm(change - exact) / np.linalg.norm(exact)
            print(name, field, error)
            assert error < 1.0e-3
        if name == "positive_750":
            assert result > energy
        elif name == "negative_750":
            assert result < energy


@pytest.mark.parametrize("model", [303, 401])
def test_taylor_galerkin_response(model):
    # The absolute state tolerance would allow a missing TG term.
    # Test the response to turning stabilization on, from the same state.
    initial = load_restart(DATA / f"taylor_{model}/initial.h5")

    def pair(name):
        folder = DATA / f"{name}_{model}"
        config = load_namelist(folder / "input", initial)
        return _replay(initial, config, initial, folder)

    enabled, ref_on, _ = pair("taylor")
    control, ref_off, _ = pair("unstabilized")
    for quantity in range(2):
        predicted = (enabled - control)[:, quantity, 1:]
        expected = (ref_on - ref_off)[:, quantity, 1:]
        error = np.linalg.norm(predicted - expected) / np.linalg.norm(expected)
        print("Stabilization response", model, quantity, error)
        assert error < 0.01


@pytest.mark.parametrize("model", [303, 401, 710])
def test_bootstrap_response(model):
    """Require the signed current response, even when only weakly visible in energy."""
    folder = DATA / f"bootstrap_{model}"
    start = load_restart(folder / "initial.h5")

    def pair(path, rtol):
        cfg = load_namelist(path / "input", start)
        assert (cfg.physics.bootstrap is not None) == (path == folder)
        _, _, predicted = _replay(start, cfg, start, path, rtol=rtol)
        with np.load(path / "reference.npz") as data:
            return predicted, data["final_values"]

    x, y = pair(folder, 5.0e-3 if model == 401 else 1.0e-3)
    a, b = pair(DATA / f"nobootstrap_{model}", 1.0e-3)

    def response(reference, field, limit):
        predicted = (x - a)[:, 0, :, field]
        expected = (reference - b)[:, 0, :, field]
        error = np.linalg.norm(predicted - expected) / np.linalg.norm(expected)
        print("Bootstrap response", model, start.fields[field], error)
        assert error < limit

    response(y, 0, 0.015 if model == 401 else 0.005)
    if model == 710:
        # Full MHD evolves the three vector potentials directly.
        response(y, 1, 0.005)
        response(y, 2, 0.005)
    elif model == 303:
        response(y, 2, 0.005)
    else:
        # JOREK's limiter search sometimes falls back to the input amin.
        # Reuse the same prediction against a controlled Fortran run with
        # an analytic outboard radius for this circular boundary.
        response(y, 2, 0.055)
        with np.load(DATA / "bootstrap_circle_401/reference.npz") as data:
            response(data["final_values"], 0, 1.0e-4)
            response(data["final_values"], 2, 1.0e-4)


@pytest.mark.parametrize("method", ["bicgstab", "fgmres"])
def test_krylov_against_bicgstab_gear(method):
    state = load_restart(DATA / "wave_303" / "initial.h5")
    folder = DATA / "bicg_303"
    config = load_namelist(folder / "input", state)
    _replay(state, config, state, folder, krylov=method, rtol=1.0e-5)


@pytest.mark.parametrize("method", ["bicgstab", "fgmres"])
def test_krylov_device_gear(method):
    import jax

    from jorex import prepare_stepper

    state = load_restart(DATA / "wave_303/initial.h5")
    folder = DATA / "bicg_303"
    cfg = load_namelist(folder / "input", state)
    stepper = prepare_stepper(
        state, krylov=method, batch_size=8, iter_precon=cfg.iter_precon, **cfg.solver_options
    )

    @jax.jit
    def rollout(v, d):
        return stepper.rollout(
            v, d, steps=cfg.steps, dt=cfg.timesteps, restart_history=cfg.restart, return_stats=True
        )

    final, _, history, stats = rollout(state.values, state.deltas)
    assert np.all(np.asarray(stats["status"]) == 0)
    assert np.all(np.asarray(stats["iterations"]) > 0)
    with np.load(folder / "reference.npz") as ref:
        expected = ref["parallel_velocity"][:, :, 1:]
        actual = np.asarray(history)[:, :, 1:, :, 6]
        for v, target in zip(actual, expected, strict=True):
            assert np.linalg.norm(v - target) < 1.0e-5 * np.linalg.norm(target)
        end = replace(state, t_now=ref["times"][-1], index_now=state.index_now + cfg.steps)
        report = compare_trajectory(
            [replace(end, values=np.asarray(final))], [replace(end, values=ref["final_values"])]
        )
        report.assert_matches(rtol=1.0e-5)


def test_dissection_device_rollout_on_square_polar():
    import jax

    from jorex import ModeFamilies, prepare_stepper
    from jorex.solvers.assembly import _layout
    from jorex.solvers.device_assembly import DeviceBSR
    from jorex.solvers.radial import partition

    folder = DATA / "square_polar_199"
    start = load_restart(folder / "initial.h5")
    cfg = load_namelist(folder / "input", start)
    params = cfg.solver_options
    params["mode_families"] = (
        cfg.mode_families or ModeFamilies.default(start.n_tor)
    ).with_dissection(32)
    stepper = prepare_stepper(start, batch_size=8, iter_precon=cfg.iter_precon, **params)
    layout = _layout(start, False, False)
    graph = DeviceBSR(np.empty((0, layout.width, layout.width)), layout.cols, layout.indptr)
    rings, pad, _ = partition(graph)
    width = (len(layout.indptr) - 1 + pad) // rings
    assert stepper.slots.factor_blocks < 0.5 * (6 * rings * width**2)

    @jax.jit
    def rollout(v, d):
        return stepper.rollout(
            v, d, steps=cfg.steps, dt=cfg.timesteps, restart_history=cfg.restart, return_stats=True
        )

    final, _, history, stats = rollout(start.values, start.deltas)
    assert np.all(np.asarray(stats["status"]) == 0)
    assert 0 < int(stats["factorizations"]) < cfg.steps
    with np.load(folder / "reference.npz") as ref:
        expected = ref["energies"]
        modal = np.concatenate(
            (expected[:, :, :1], expected[:, :, 1::2] + expected[:, :, 2::2]), axis=2
        )
        for frame, energy in zip(np.asarray(history), modal, strict=True):
            np.testing.assert_allclose(
                modal_energies(replace(start, values=frame)), energy, rtol=1.0e-5
            )
        values = ref["final_values"] if "final_values" in ref else ref["values"][-1]
        end = replace(start, index_now=start.index_now + cfg.steps, t_now=ref["times"][-1])
        compare_trajectory(
            [replace(end, values=np.asarray(final))], [replace(end, values=values)]
        ).assert_matches(1.0e-5)


def test_prescribed_toroidal_field_against_integrated_710():
    # FFprime specifies the same physical field in the stock Fortran run.
    folder = DATA / "linear_710"
    state, config = initialize_from_namelist(
        folder / "fprofile.input",
        710,
        n_tor=5,
        n_plane=8,
        n_period=2,
        amplitudes=np.array([1.0, -0.35, 0.45, 0.8]) * 1.0e-6,
    )
    assert config.physics.profile.fprofile is not None
    reference = load_restart(folder / "initial.h5")
    np.testing.assert_allclose(state.x, reference.x, atol=1.5e-5, rtol=0)
    np.testing.assert_allclose(state.fprof_eq, reference.fprof_eq, atol=1.5e-6, rtol=0)
    _replay(state, config, reference, folder, mesh_atol=1.5e-5)
