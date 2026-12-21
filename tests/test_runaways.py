"""Prescribed Model 600 kinetic moments, weak loads and implicit response."""

from dataclasses import replace
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    RunawayMoments,
    SpeciesHeat,
    TwoTemperature,
    advance,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    modal_energies,
    prepare_stepper,
)
from jorex.models.model199 import _quadrature, reduced_element_system
from jorex.physics.modular import coulomb_log

DATA = Path(__file__).parent / "data/trajectories"


@pytest.mark.parametrize(("split", "keep"), [(False, False), (True, True)])
def test_rep_weak_form_and_tangent(synthetic_element, split, keep):
    # A curved element with a sparse toroidal spectrum. Both pressure
    # components include a radial slope, which must drop out of d/dZ.
    _, _, x, size, _ = synthetic_element
    n_plane, n_period, modes = 10, 2, (0, 4)
    temp, current = 0.8, 0.6
    dt = 0.03
    physics = ReducedMHD(
        parallel=ParallelFlow(rho_1=0.1),
        modular=ModularTransport(),
        two_temperature=TwoTemperature(electron=SpeciesHeat(t_0=temp)) if split else None,
        t_0=temp,
        eta=0.23,
        eta_ohmic=0.17,
        keep_current=keep,
    )
    nf, te = physics.n_fields, physics.layout.te
    values = np.zeros((4, 3, 4, nf))
    values[:, 0, 0, [0, 2, 4, 5]] = [0.3, current, 1.0, temp]
    values[:, 0, 0, te] = temp
    p, b, j = np.zeros((3, 4, 3, 4))
    p[:, 1] = x[..., 1] * 0.4 + x[..., 0] * 0.5
    b[:, 1] = x[..., 1] * -0.1 + x[..., 0] * 0.2
    b[:, 2] = x[..., 1] * -0.2
    # Signed current reverses between planes, so heating can rise or fall.
    j[:, :, 0] = [0.05, 0.0, -0.11]

    def element(settings):
        return reduced_element_system(
            jnp.asarray(values),
            jnp.zeros_like(values),
            x,
            size,
            0.0,
            1.0,
            dt,
            dt,
            settings,
            n_plane=n_plane,
            n_period=n_period,
            modes=modes,
        )

    a, rhs = element(replace(physics, runaways=RunawayMoments(p, b, j)))
    a0, rhs0 = element(physics)
    # Direct quadrature against the test functions, independent of the FFT
    # assembly and of the interpolation of the auxiliary fields.
    test, rz, weights = map(np.asarray, _quadrature(x, size, 3, n_plane, n_period, modes))
    v = test[:, 0]
    r = rz[:, 0, 0]
    measure = dt * weights * np.linalg.det(rz[:, 1:])
    phase = np.tile(2 * np.pi * np.arange(n_plane) * 2 / n_plane, 16)
    re = 0.05 - 0.11 * np.sin(phase)
    induction = np.zeros_like(r) if keep else -measure * physics.eta * re / r
    force = -measure * r * (0.3 * np.cos(phase) - 0.2 * np.sin(phase))
    heat = measure * (2 / 3) * physics.eta_ohmic / r
    heating = heat * ((current - re) ** 2 - current**2)
    expected = np.zeros((16, nf, 3))
    for row, term in ((0, induction), (1, force), (te, heating)):
        expected[:, row] = (v.T @ term).reshape(16, 3)
    np.testing.assert_allclose(rhs - rhs0, expected.ravel(), atol=3e-15)

    # Only the resistive terms vary with the fluid trial. Include the
    # density and temperature slopes of the normalized Coulomb logarithm.
    log, d_temp, d_rho = coulomb_log(1.0, temp, 1.0, separate=split)
    slopes = ((4, d_rho / log), (te, d_temp / log - 1.5 / temp))
    tangent = np.zeros((16, nf, 3, 16, nf, 3))

    def block(row, col, term):
        delta = -physics.theta * (v.T * term) @ v
        tangent[:, row, :, :, col] = delta.reshape(16, 3, 16, 3)

    for col, slope in slopes:
        block(0, col, induction * slope)
        block(te, col, heating * slope)
    block(te, 2, -2 * re * heat)
    np.testing.assert_allclose(a - a0, tangent.reshape(a.shape), atol=3e-15)


def test_runaway_moment_validation():
    a = np.zeros((4, 3, 4))
    moments = RunawayMoments(a, a, a)
    with pytest.raises(ValueError, match="Model 600"):
        ReducedMHD(parallel=ParallelFlow(), runaways=moments)
    plasma = ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport())
    with pytest.raises(TypeError, match="RunawayMoments"):
        replace(plasma, runaways=True)
    with pytest.raises(TypeError, match="float64"):
        replace(plasma, runaways=moments._replace(j_phi=a.astype(np.float32)))
    with pytest.raises(ValueError, match="finite"):
        replace(plasma, runaways=moments._replace(p_par=a + np.nan))
    with pytest.raises(ValueError, match="shape"):
        replace(plasma, runaways=moments._replace(p_perp=a[:, :1]))
    state = load_restart(DATA / "transport_600/initial.h5")
    bad = replace(plasma, runaways=moments)
    with pytest.raises(ValueError, match="shape"):
        advance(state, physics=bad)
    stepper = prepare_stepper(state, physics=plasma)
    with pytest.raises(ValueError, match="shape"):
        stepper.step(state.values, state.deltas, physics=bad)


@pytest.mark.parametrize("model", [600, 750])
def test_reject_runaway_fluid_and_kinetic_evolution(tmp_path, model):
    path = tmp_path / "input"
    for option in ("with_refluid", "with_runaways", "with_re", "use_rep", "restart_particles"):
        path.write_text(f"&in1 {option}=.true. /")
        with pytest.raises(ValueError, match="Unsupported|RunawayMoments"):
            load_namelist(path, model)
    for option in ("coupling_scheme='ReP'", "init_function='re_gaussian'"):
        path.write_text(f"&in1 part_group_configs(2)%{option} /")
        with pytest.raises(ValueError, match="RunawayMoments"):
            load_namelist(path, model)
    path.write_text("&in1 with_refluid=.false. use_rep=.false. restart_particles=.false. /")
    assert load_namelist(path, model).physics.model == model


def test_selection_of_kinetic_groups(tmp_path):
    path = tmp_path / "input"
    settings = """
        part_group_configs(1)%id='D1 '
        part_group_configs(1)%coupling_scheme='ncs'
        part_group_configs(1)%use_kin_cx=.true.
        part_group_configs(3)%id='R01'
        part_group_configs(3)%coupling_scheme='rep'
        part_group_configs(3)%init_function='re_gaussian'
        part_group_configs(4)%id='P01'
    """
    path.write_text(f"&in1\n{settings}\npart_groups_in_use='P01'\n/")
    assert "part_group_configs" in load_namelist(path, 600).ignored_keys
    path.write_text(f"&in1\n{settings}\npart_groups_in_use='P01','R01'\n/")
    with pytest.raises(ValueError, match="RunawayMoments"):
        load_namelist(path, 600)
    path.write_text(f"&in1\n{settings}\npart_groups_in_use='D1'\n/")
    with pytest.raises(ValueError, match=r"\(1\)%use_kin_cx"):
        load_namelist(path, 600)


def test_read_projected_moments(tmp_path):
    path = tmp_path / "restart.h5"
    # JOREK writes the array in Fortran order and assigns indices at runtime.
    aux = np.arange(8 * 4 * 3 * 6, dtype=np.float64).reshape(8, 4, 3, 6)
    with h5py.File(path, "w") as file:
        file["jorek_model"] = [600]
        file["n_aux_var"] = [8]
        file["n_nodes"] = [6]
        file["n_tor"] = [3]
        file["aux_values"] = aux
    moments = RunawayMoments.from_restart(path, indices=(3, 4, 5))
    np.testing.assert_array_equal(moments.p_par, aux[2].T)
    np.testing.assert_array_equal(moments.p_perp, aux[3].T)
    np.testing.assert_array_equal(moments.j_phi, aux[4].T)
    for indices in ((0, 1, 2), (1, 2, 9), (1, 2, 2)):
        with pytest.raises(ValueError, match="indices"):
            RunawayMoments.from_restart(path, indices=indices)
    with h5py.File(path, "r+") as file:
        del file["aux_values"]
    with pytest.raises(ValueError, match="aux_values"):
        RunawayMoments.from_restart(path, indices=(1, 2, 3))


def test_all_current_carried_by_runaways_on_host(tmp_path):
    # From rest, assigning the entire zj to runaways removes the ordinary
    # resistive decay and Ohmic heat. Keep a partial last assembly batch.
    path = tmp_path / "input"
    path.write_text(
        """&in1
        n_r=3 n_z=3 r_begin=9 r_end=11 z_begin=-1 z_end=1
        nstep=1 tstep=0.001 n_tor=1 n_plane=1
        eta=1.d-3 eta_ohmic=1.d-6 visco=0. d_perp=0. zk_perp=0. zk_par=0.
        eta_t_dependent=.false. eta_coul_log_dep=.false. visco_t_dependent=.false.
        keep_current_prof=.false. T_0=1.d-6 T_1=1.d-6
        particlesource=0. heatsource=0. FF_0=1.173 FF_1=0.
        /"""
    )
    state, config = initialize_from_namelist(path, 600)
    current = state.values[..., 2]
    zero = np.zeros_like(current)
    driven = replace(config.physics, runaways=RunawayMoments(zero, zero, current))
    active, _ = advance(state, physics=driven, device_assembly=False, batch_size=3)
    control, _ = advance(state, physics=config.physics, device_assembly=False, batch_size=3)
    for column, lower_bound in ((0, 1e-6), (5, 1e-12)):
        size = np.linalg.norm(control.deltas[..., column])
        assert size > lower_bound
        assert np.linalg.norm(active.deltas[..., column]) < 1e-6 * size


@pytest.mark.parametrize("case", ["transport_600", "species_600"])
def test_prescribed_rep_trajectory(case):
    """Compare signed nodal responses to the matched Fortran controls."""
    start = load_restart(DATA / case / "initial.h5")
    base = load_namelist(DATA / case / "input", start).physics
    physics = replace(
        base,
        keep_current=False,
        eta_ohmic=1e-7,
        modular=replace(base.modular, eta_coul_log_dep=False),
    )
    stepper = prepare_stepper(start, physics=physics, batch_size=8)
    p, b, j = np.zeros((3, *start.values.shape[:3]))
    p[:, 0, 0], b[:, 0, 0] = 3e-7, 1e-7
    p[:, 1], b[:, 1] = 2e-7 * start.x[..., 1], -6e-8 * start.x[..., 1]
    j[:, 0, 0], j[:, 2, 0] = 0.25, 0.10

    @jax.jit
    def step(values, deltas, moments):
        return stepper.step(values, deltas, dt=2.5, physics=replace(physics, runaways=moments))

    active = RunawayMoments(p, b, j)
    off = jax.tree.map(np.zeros_like, active)
    driven = control = (start.values, start.deltas)
    max_response_error = max_energy_error = 0.0
    with np.load(DATA.parent / "runaways.npz") as ref:
        for expected, energy in zip(ref[case], ref[case + "_energies"], strict=True):
            driven = step(*driven, active)
            control = step(*control, off)
            change = np.asarray(driven[0] - control[0])[:, :3, 0, :]
            response = change[..., [0, 1, start.layout.te]]
            # Separate norms for the mean and the first cosine/sine pair.
            for slots in (slice(None, 1), slice(1, 3)):
                error = np.linalg.norm((response - expected)[:, slots], axis=(0, 1))
                scale = np.linalg.norm(expected[:, slots], axis=(0, 1))
                assert np.all(error <= 1e-3 * scale), error / scale
                max_response_error = max(max_response_error, np.max(error / scale))
            state = replace(start, values=np.asarray(driven[0]))
            actual = modal_energies(state)
            np.testing.assert_allclose(actual, energy, rtol=1e-3)
            max_energy_error = max(max_energy_error, np.max(np.abs(actual / energy - 1)))
    print(
        case,
        "relative errors (signed response, modal energy)",
        max_response_error,
        max_energy_error,
    )
