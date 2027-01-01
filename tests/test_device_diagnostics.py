"""Device observations against host diagnostics and directional finite differences."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.diagnostics.energies import harmonic_energies, modal_energies, prepare_modal_energies
from jorex.diagnostics.field_lines import sample_fields
from jorex.diagnostics.integrals import (
    DeviceVolumeSummary,
    prepare_volume_summary,
    volume_integrals,
)
from jorex.diagnostics.synthetic import DevicePointSample, prepare_point_probes, thomson_profiles
from jorex.diagnostics.targets import (
    DeviceTargetHeatFlux,
    prepare_target_heat_flux,
    target_heat_flux,
)
from jorex.models.model199 import ParallelFlow, ReducedMHD
from jorex.physics.modular import ModularTransport
from jorex.physics.neutrals import FluidNeutrals
from jorex.physics.sheath import Sheath
from jorex.physics.two_temperature import TwoTemperature
from jorex.setup.diverted import diverted_equilibrium
from jorex.setup.initialization import initial_state

DATA = Path(__file__).parent / "data" / "trajectories"
POINTS = np.array([[9.87, -0.42, 0.45], [10.25, 0.5, -0.6], [10.52, -0.16, 1.12]])
CASES = ["tearing_199", "wave_303", "exchange_401", "polar_710", "neutral_750"]
VOLUME_KEYS = {
    "thermal_total": "thermal_tot_t",
    "thermal_core": "pressure_in_t",
    "thermal_edge": "pressure_out_t",
    "density_total": "density_tot_t",
    "density_core": "density_in_t",
    "ip_total": "Ip_tot_t",
    "ip_core": "current_t",
    "wmag_total": "Wmag_tot_t",
    "kin_perp_total": "kin_perp_tot_t",
    "kin_par_total": "kin_par_tot_t",
    "volume_core": "volume_t",
    "beta_t": "beta_t_t",
    "beta_n": "beta_n_t",
    "psi_axis": "psi_axis_t",
    "psi_bnd": "psi_bnd_t",
}


def _evolved(case):
    directory = DATA / case
    state = load_restart(directory / "initial.h5")
    with np.load(directory / "reference.npz") as ref:
        values = ref["values"][-1] if "values" in ref else ref["final_values"]
    return replace(state, values=values)


@pytest.fixture(scope="module")
def diverted():
    return diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)


def _targets(eq, model=303):
    split = model == 401
    if split:
        eq = replace(
            eq, profiles=replace(eq.profiles, electron_temperature=eq.profiles.temperature)
        )
    state = initial_state(eq, model=model, tstep=1e-4, seeds={}, neutrals=model == 600)
    # Include both incoming and outgoing flow with a nonzero torus integral.
    r, z = state.x[:, 0].T
    state.values[:, 0, 0, 6] = 0.002 * (r - 9) * z + 0.001
    state.values[:, 1, 0, 6] = 0.0005
    state.values[:, 2, 0, 6] = 0.0001
    physics = ReducedMHD(
        parallel=ParallelFlow(),
        sheath=Sheath(gamma_sheath_i=-0.03, gamma_sheath_e=2.2)
        if split
        else Sheath(gamma_sheath=3.1),
        two_temperature=TwoTemperature() if split else None,
        modular=ModularTransport() if model == 600 else None,
        neutrals=FluidNeutrals() if model == 600 else None,
    )
    return state, physics


def _check_volume(result, state, **kwargs):
    reference = volume_integrals(state, **kwargs)
    assert isinstance(result, DeviceVolumeSummary)
    assert result._fields == tuple(VOLUME_KEYS)
    for field, key in VOLUME_KEYS.items():
        value = getattr(result, field)
        assert value.shape == () and value.dtype == jnp.float64
        np.testing.assert_allclose(value, reference[key], rtol=1e-12, err_msg=field)


def _check_points(result, state, points, f0, central_density):
    reference = sample_fields(state, points, f0=f0)
    assert isinstance(result, DevicePointSample)
    fields = np.column_stack([reference.fields[name] for name in state.fields])
    np.testing.assert_allclose(result.values, fields, rtol=1e-12)
    for name in ("magnetic", "velocity", "psi_n"):
        np.testing.assert_allclose(getattr(result, name), getattr(reference, name), rtol=1e-12)
    if central_density is None:
        assert result.ne is result.te_ev is None
    else:
        ne, te = thomson_profiles(state, points, central_density=central_density, f0=f0)
        np.testing.assert_allclose(result.ne, ne, rtol=1e-12)
        np.testing.assert_allclose(result.te_ev, te, rtol=1e-12)


def _check_heat(result, state, physics, **kwargs):
    reference = target_heat_flux(state, physics, **kwargs)
    assert isinstance(result, DeviceTargetHeatFlux)
    assert result.region.dtype == jnp.int32
    np.testing.assert_array_equal(result.region, reference.region)
    np.testing.assert_array_equal(result.area, reference.area)
    parallel_scale = (
        float(np.max(np.abs(reference.parallel_heat_flux))) if len(reference.area) else 0.0
    )
    # At exact grazing incidence, b_pol . normal cancels O(1) terms down to
    # ~1e-13..1e-17, so allow 1-ULP backend contraction differences (~1e-15).
    np.testing.assert_allclose(result.incidence, reference.incidence, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result.parallel_heat_flux, reference.parallel_heat_flux, rtol=1e-13)
    np.testing.assert_allclose(
        result.surface_heat_flux,
        reference.surface_heat_flux,
        rtol=1e-13,
        atol=1e-14 * parallel_scale,
    )
    np.testing.assert_allclose(result.peak_parallel, reference.parallel_heat_flux.max(), rtol=1e-13)
    np.testing.assert_allclose(
        result.peak_surface,
        reference.surface_heat_flux.max(),
        rtol=1e-13,
        atol=1e-14 * parallel_scale,
    )
    power = reference.surface_heat_flux * reference.area
    # Opposite walls can cancel to many digits. Allow for reduction order.
    np.testing.assert_allclose(
        result.total_power,
        power.sum(),
        rtol=1e-13,
        atol=max(3e-15 * abs(power).sum(), 1e-14 * parallel_scale * float(reference.area.sum())),
    )


@pytest.mark.parametrize("case", CASES)
def test_circular_observations(case):
    state = _evolved(case)
    if state.full_mhd:
        # Nonzero toroidal derivatives in B, and a large enough helical A3
        # to distinguish the mean-only core mask from a per-plane split.
        state.values[:, 2, :, 1] += 0.001 * state.x[:, :, 0]
        state.values[:, 1, :, 2] += 0.003 * state.x[:, :, 1]
        state.values[:, 1, 0, 0] += 0.06
    energies = prepare_modal_energies(state)
    result = jax.jit(energies)(state.values)
    assert result.shape == (2, len(state.mode_numbers))
    np.testing.assert_allclose(result, modal_energies(state), rtol=1e-12)

    f0 = None if state.full_mhd else -9.5
    probe = prepare_point_probes(state, POINTS, f0=f0, central_density=1.2)
    _check_points(jax.jit(probe)(state.values), state, POINTS, f0, 1.2)
    options = {"f0": -9.5, "r_geo": 9.8, "gamma": 1.4, "central_density": 1.2}
    summary = prepare_volume_summary(state, **options)
    _check_volume(jax.jit(summary)(state.values), state, **options)


def test_harmonics_and_sparse_modes():
    state = replace(_evolved("polar_710"), modes=(0, 2, 6))
    harmonics = prepare_modal_energies(state, harmonic=True)
    np.testing.assert_allclose(
        jax.jit(harmonics)(state.values), harmonic_energies(state), rtol=1e-12
    )
    state = load_restart(DATA / "axisymmetric_199" / "initial.h5")
    result = jax.jit(prepare_modal_energies(state))(state.values)
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, modal_energies(state), rtol=1e-12)


def test_kinetic_energy_at_zero_density():
    state = _evolved("wave_303")
    energies = prepare_modal_energies(state)
    state.values[:, 0, :, 1] = state.x[:, :, 0]
    state.values[..., state.layout.rho] = 0.0
    gradient = jax.jit(jax.grad(lambda v: energies(v)[1].sum()))(state.values)
    np.testing.assert_array_equal(gradient, 0.0)


def test_collapsed_polar_edge():
    state = load_restart(DATA / "polar_710" / "initial.h5")
    # The polar axis has no unique inverse for the spatial derivatives.
    ids, counts = np.unique(state.index[:, 0], return_counts=True)
    point = state.x[state.index[:, 0] == ids[counts.argmax()], 0][0]
    sample = jax.jit(prepare_point_probes(state, point))(state.values)
    _check_points(sample, state, point, None, None)
    assert np.isfinite(sample.magnetic).all()


@pytest.mark.parametrize("case", ["wave_303", "exchange_401"])
def test_grazing_incidence_and_default_sheath(case):
    state = _evolved(case)
    physics = ReducedMHD(
        parallel=ParallelFlow(),
        two_temperature=TwoTemperature() if state.layout.two_temperature else None,
    )
    measure = prepare_target_heat_flux(state, physics)
    result = jax.jit(measure)(state.values)
    assert np.max(abs(result.incidence)) < 1e-10
    _check_heat(result, state, physics)


@pytest.mark.parametrize("model", [303, 401, 600])
def test_diverted_target_heat_and_volume(diverted, model):
    state, physics = _targets(diverted, model)
    options = {"central_density": 1.4, "central_mass": 2.1}
    measure = prepare_target_heat_flux(state, physics, **options)
    result = jax.jit(measure)(state.values)
    _check_heat(result, state, physics, **options)
    assert np.min(result.surface_heat_flux) < 0 < result.peak_surface
    assert result.total_power < 0
    if model == 303:
        wall = prepare_target_heat_flux(state, physics, targets_only=False)
        profile = jax.jit(wall)(state.values)
        assert len(profile.area) > len(result.area)
        _check_heat(profile, state, physics, targets_only=False)
    if model == 600:
        # Both private lobes have flux below the separatrix.
        summary = jax.jit(prepare_volume_summary(state, f0=physics.f0))(state.values)
        _check_volume(summary, state, f0=physics.f0)
        assert 0 < summary.thermal_core < summary.thermal_total
        _check_points(
            jax.jit(prepare_point_probes(state, POINTS[:, :2], f0=physics.f0))(state.values),
            state,
            POINTS[:, :2],
            physics.f0,
            None,
        )


def test_empty_target_selection(diverted):
    state, physics = _targets(diverted)
    state = replace(state, boundary_regions=np.zeros_like(state.boundary_regions))
    result = jax.jit(prepare_target_heat_flux(state, physics))(state.values)
    assert all(a.shape == (0,) for a in result[:5])
    assert result.peak_parallel == result.peak_surface == result.total_power == 0


def test_batched_observations_and_field_overrides():
    state = _evolved("wave_303")
    physics = ReducedMHD(parallel=ParallelFlow())
    energies = prepare_modal_energies(state)
    probe = prepare_point_probes(state, POINTS, f0=physics.f0, central_density=1.5)
    measure = prepare_target_heat_flux(state, physics)
    summary = prepare_volume_summary(state, f0=physics.f0)

    def observe(v, field):
        return (
            energies(v),
            probe(v, f0=field),
            measure(v, replace(physics, f0=field)),
            summary(v, f0=field),
        )

    changed = state.values.copy()
    changed[:, 0, :, 0] *= 0.9
    changed[:, 0, 0, 0] += 0.001
    changed[:, 0, 0, 4] *= 1.2
    changed[:, 0, 0, 6] += 0.002
    # Give both walls a resolvable normal field when changing the flux gauge.
    batch = np.stack([state.values, changed])
    batch[:, :, 0, :, 0] += 0.03 * state.x[:, :, 1] + 0.1 * state.x[:, :, 0]
    fields = jnp.array([7.5, -8.0])
    out = jax.jit(jax.vmap(observe))(batch, fields)
    for i, values in enumerate(batch):
        current = replace(state, values=values)
        field = float(fields[i])
        energy, sample, heat, totals = jax.tree.map(lambda a, i=i: a[i], out)
        np.testing.assert_allclose(energy, modal_energies(current), rtol=1e-12)
        _check_points(sample, current, POINTS, field, 1.5)
        _check_heat(heat, current, replace(physics, f0=field))
        _check_volume(totals, current, f0=field)


def _directional_derivative(objective, values, direction, step=1e-6):
    objective = jax.jit(objective)
    gradient = jax.jit(jax.grad(objective))(values)
    assert np.isfinite(gradient).all()
    exact = np.sum(np.asarray(gradient) * direction)
    plus = objective(values + step * direction)
    minus = objective(values - step * direction)
    finite_difference = (plus - minus) / (2 * step)
    assert abs(finite_difference) > 1e-10
    np.testing.assert_allclose(exact, finite_difference, rtol=3e-6)
    return gradient


@pytest.mark.parametrize("case", ["wave_303", "polar_710"])
def test_energy_and_probe_gradients(case):
    state = _evolved(case)
    energies = prepare_modal_energies(state)
    rng = np.random.default_rng(71)
    direction = rng.normal(size=state.values.shape)
    _directional_derivative(lambda v: energies(v).sum(), state.values, direction)

    f0 = None if state.full_mhd else 10.0
    probe = prepare_point_probes(state, POINTS, f0=f0, central_density=1.4)

    def objective(v):
        sample = probe(v)
        return (
            sample.magnetic.sum()
            + sample.velocity.sum()
            + sample.psi_n.sum()
            + 1e-20 * sample.ne.sum()
            + sample.te_ev.sum()
        )

    # Scale the mean without moving the selected limiter edge.
    direction[:, 0, :, 0] = state.values[:, 0, :, 0]
    direction[..., state.layout.te] *= 1e-5
    _directional_derivative(objective, state.values, direction)


def test_target_gradients_and_stagnation(diverted):
    state, physics = _targets(diverted)
    measure = prepare_target_heat_flux(state, physics)

    def heat(v):
        result = measure(v)
        return result.total_power + result.parallel_heat_flux.mean()

    direction = np.zeros_like(state.values)
    direction[..., 6] = state.values[..., 6]
    direction[..., 0] = 0.25 * state.values[..., 0]
    _directional_derivative(heat, state.values, direction)
    stopped = state.values.copy()
    stopped[..., 6] = 0.0
    direction[..., 0] = 0.0
    _directional_derivative(heat, stopped, direction)
    grad = jax.jit(jax.grad(lambda v: measure(v).parallel_heat_flux.sum()))(stopped)
    np.testing.assert_array_equal(grad, 0.0)

    def updated(x):
        sheath = replace(physics.sheath, gamma_sheath=x[1])
        return measure(state.values, replace(physics, f0=x[0], sheath=sheath))

    parameters = np.array([8.0, 2.3])
    expected = replace(physics, f0=8.0, sheath=Sheath(gamma_sheath=2.3))
    _check_heat(jax.jit(updated)(parameters), state, expected)
    grad = _directional_derivative(
        lambda x: updated(x).parallel_heat_flux.mean(), parameters, np.ones(2)
    )
    assert np.all(grad != 0.0)


def test_smooth_core_follows_moving_separatrix(diverted):
    state, physics = _targets(diverted)
    # Select the upper null unambiguously, then vary its flux in all four frames.
    r, z = state.x[:, 0].T
    upper = np.isclose(r, np.sqrt(80)) & np.isclose(z, 1.5)
    state.values[upper, 0, 0, 0] -= 1e-4
    direction = np.zeros_like(state.values)
    direction[upper, 0, 0, 0] = 1.0
    summarize = prepare_volume_summary(state, f0=physics.f0, core_mask="smooth", core_width=0.04)

    def core(v):
        result = summarize(v)
        return 1e-5 * result.thermal_core + 1e-22 * result.density_core + result.beta_n

    _directional_derivative(core, state.values, direction, step=1e-7)
    result = jax.jit(summarize)(state.values)
    np.testing.assert_allclose(result.psi_bnd, -1e-4, atol=1e-14)
    np.testing.assert_allclose(result.thermal_core + result.thermal_edge, result.thermal_total)
    assert result.thermal_core != pytest.approx(
        volume_integrals(state, f0=physics.f0)["pressure_in_t"]
    )


def test_full_current_gradient():
    state = _evolved("polar_710")
    summarize = prepare_volume_summary(state, f0=10.0)
    direction = np.zeros_like(state.values)
    direction[:, 0, :, 0] = state.values[:, 0, :, 0]
    _directional_derivative(lambda v: summarize(v).ip_total, state.values, direction)


def test_missing_flux_range_and_optional_signals():
    state = _evolved("wave_303")
    point = POINTS[0, :2]
    disabled = prepare_point_probes(state, point, f0=9, compute_psi_n=False)
    result = jax.jit(disabled)(state.values)
    assert result.values.shape == (1, len(state.fields))
    assert np.isnan(result.psi_n).all() and result.ne is result.te_ev is None
    np.testing.assert_allclose(result.magnetic, sample_fields(state, point, f0=9).magnetic)
    probe = prepare_point_probes(state, point, f0=9)
    flat = state.values.copy()
    flat[..., 0] = 0
    assert np.isnan(jax.jit(probe)(flat).psi_n).all()

    mixture = replace(
        state, model=600, impurities=True, values=np.pad(state.values, ((0, 0),) * 3 + ((0, 1),))
    )
    sample = prepare_point_probes(mixture, point, f0=9, central_density=1.0)(mixture.values)
    assert sample.ne is None and sample.te_ev[0] > 0
    with pytest.raises(ValueError, match="impurities"):
        prepare_volume_summary(mixture, f0=9)


def test_undefined_betas():
    state = _evolved("wave_303")
    summarize = prepare_volume_summary(state, f0=0.0)
    result = jax.jit(summarize)(state.values)
    assert result.beta_t == result.beta_n == 0
    no_current = state.values.copy()
    no_current[..., 2] = 0
    result = jax.jit(summarize)(no_current, f0=10.0)
    assert result.beta_t > 0 and result.beta_n == 0
    assert jax.grad(lambda field: summarize(no_current, f0=field).beta_n)(0.0) == 0


def test_preparation_validation():
    state = _evolved("wave_303")
    physics = ReducedMHD(parallel=ParallelFlow())
    for name, invalid in [
        ("core_mask", "maybe"),
        ("core_width", 0.0),
        ("core_width", np.nan),
        ("central_density", -1.0),
        ("gamma", 1.0),
    ]:
        with pytest.raises(ValueError, match=name):
            prepare_volume_summary(state, f0=10.0, **{name: invalid})
    with pytest.raises(ValueError, match="outside"):
        prepare_point_probes(state, [22.0, 0.0], f0=10)
    with pytest.raises(ValueError, match="points"):
        prepare_point_probes(state, [10.0, 0.0, np.nan], f0=10)
    with pytest.raises(ValueError, match="central_density"):
        prepare_point_probes(state, POINTS, f0=10, central_density=0.0)
    with pytest.raises(ValueError, match="f0"):
        prepare_point_probes(state, POINTS)
    with pytest.raises(ValueError, match="n_plane"):
        prepare_modal_energies(replace(state, n_plane=1))
    with pytest.raises(ValueError, match="Fprof_eq"):
        prepare_modal_energies(replace(_evolved("polar_710"), fprof_eq=None))
    with pytest.raises(ValueError, match="matching"):
        prepare_target_heat_flux(state, ReducedMHD())
    with pytest.raises(ValueError, match="parallel flow"):
        prepare_target_heat_flux(_evolved("tearing_199"), ReducedMHD())
    with pytest.raises(ValueError, match="region"):
        prepare_target_heat_flux(state, physics, targets_only=True)
    with pytest.raises(ValueError, match="density and mass"):
        prepare_target_heat_flux(state, physics, central_mass=0.0)
