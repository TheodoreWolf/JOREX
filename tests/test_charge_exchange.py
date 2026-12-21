"""Kinetic neutral transfer in Model 600 and fluid namelist safeguards."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import load_namelist
from jorex.physics.charge_exchange import kinetic_charge_exchange

VELOCITY = np.array([40000.0, 12000.0, -28000.0])
FLOW = np.array([-700.0, 3400.0, 800.0])
FIELD = np.array([1.2, -0.7, 2.5])
DRAWS = np.array([0.2, 0.35, 0.12, 0.61, 0.73])


def event(**overrides):
    inputs = {
        "velocity": VELOCITY,
        "flow": FLOW,
        "magnetic_field": FIELD,
        "uniforms": DRAWS,
        "weight": 2.0e13,
        "mass": 2.0,
        "ccd": 3.0e-14,
        "dt": 2.5e-7,
        "raw_density": 4.0e19,
        "raw_te_ev": 12.0,
    }
    return kinetic_charge_exchange(**(inputs | overrides))


@pytest.mark.parametrize(
    "ti, expected",
    [
        (
            None,
            [
                23166.155423294225,
                401.65778677492062,
                -22934.322531351303,
                0.25918177931828212,
                -3.8685227895694337e-11,
                4.8659930027177710e-5,
                -4.8613291103824118e-11,
                3.9640630589666821e-11,
                4.0243435399354237e-11,
                -1.9445316441529642e-11,
            ],
        ),
        (
            36.0,
            [
                40637.393774481097,
                -1793.2810517843536,
                -40309.052507527223,
                0.25918177931828212,
                1.3518423086566563e-9,
                -2.4955688065673832e-5,
                1.6987751462750472e-9,
                -2.0330058246483476e-11,
                -4.1394870060294053e-11,
                6.7951005851001871e-10,
            ],
        ),
    ],
)
def test_charge_exchange_against_fortran(ti, expected):
    # Isolated evolve_ncs_ics and Model 600 weak terms at unit basis,
    # volume, theta and normalized timestep. See docs/charge_exchange.md.
    change = jax.jit(event)(raw_ti_ev=ti)
    assert change.exchanged
    aux = change.projection_weights(central_density=2.25, central_mass=2.014, fluid_dt=1.0e-6)
    pressure = aux.pressure(0.031, 1.4)
    lhs = -jax.grad(aux.pressure)(0.031, 1.4)
    actual = [
        *change.velocity,
        change.probability,
        change.momentum,
        change.energy,
        aux.momentum,
        aux.energy,
        pressure,
        lhs,
    ]
    np.testing.assert_allclose(actual, expected, rtol=5.0e-14, atol=0.0)


@pytest.mark.parametrize(
    "inputs",
    [
        {"weight": 0.0},
        {"ccd": 0.0},
        {"raw_density": 1.0e14, "electron_density": 4.0e19},
        {"raw_te_ev": 1.0, "thermal_ev": 12.0},
        {"raw_ti_ev": -1.0, "thermal_ev": 12.0},
        {"uniforms": [0.3, *DRAWS[1:]]},
    ],
)
def test_no_exchange(inputs):
    change = event(**inputs)
    assert not change.exchanged
    np.testing.assert_array_equal(change.velocity, VELOCITY)
    assert change.momentum == change.energy == 0.0


def test_charge_exchange_field_reversal_and_raw_limits():
    # The local field enters the projected momentum, never the sampling law.
    pair = jax.vmap(lambda b: event(magnetic_field=b))(jnp.stack((FIELD, -FIELD)))
    assert pair.momentum[0] == -pair.momentum[1] != 0.0
    assert pair.energy[0] == pair.energy[1] > 0.0
    corrected = event(raw_density=1.0e19, electron_density=4.0e19, raw_te_ev=4.0, thermal_ev=12.0)
    np.testing.assert_array_equal(corrected.velocity, pair.velocity[0])
    assert not event(raw_density=1.0e19).exchanged


def test_charge_exchange_balance():
    # Unit radial draws give zero thermal speed, so exchanging the input
    # velocities exactly reverses both transfers.
    draws = DRAWS.copy()
    draws[1:4:2] = 1.0
    forward = event(uniforms=draws)
    reverse = event(uniforms=draws, velocity=FLOW, flow=VELOCITY)
    np.testing.assert_array_equal(forward.velocity, FLOW)
    np.testing.assert_array_equal(reverse.velocity, VELOCITY)
    assert forward.momentum == -reverse.momentum != 0.0
    assert forward.energy == -reverse.energy > 0.0


@pytest.mark.parametrize("model", [600, 750])
def test_charge_exchange_namelist(tmp_path, model):
    path = tmp_path / "input"
    settings = """
        part_group_configs(1)%id='N01'
        part_group_configs(1)%use_kin_cx=.f.
        part_group_configs(3)%id='D01'
        part_group_configs(3)%coupling_scheme='ncs'
        part_group_configs(3)%use_kin_cx=.true.
    """
    path.write_text(f"&in1\n{settings}\n/")
    with pytest.raises(ValueError, match=r"kinetic charge exchange.*\(3\)%use_kin_cx"):
        load_namelist(path, model, neutrals=model == 750)
    path.write_text(f"&in1\n{settings}\npart_groups_in_use='N01'\n/")
    assert "part_group_configs" in load_namelist(path, model).ignored_keys
    path.write_text("&in1\npart_group_configs(1)%use_kin_cx=.false.\n/")
    assert load_namelist(path, model).physics.model == model
    path.write_text("&in1\npart_group_configs(1)%use_kin_cx=1\n/")
    with pytest.raises(TypeError, match="use_kin_cx"):
        load_namelist(path, model)


@pytest.mark.parametrize("key", ["with_charge_exchange", "charge_exchange", "use_kin_cx"])
def test_no_fluid_charge_exchange_switch(tmp_path, key):
    path = tmp_path / "input"
    path.write_text(f"&in1\n{key}=.true.\n/")
    with pytest.raises(ValueError, match="no fluid charge exchange"):
        load_namelist(path, 750, neutrals=True)


def test_jorek_kinetic_namelist(pytestconfig):
    src = pytestconfig.getoption("--jorek-src")
    if src is None:
        pytest.skip("pass --jorek-src to read JOREK's kinetic particle regression case")
    path = src / "reg_tests/testcases/particle_imp_xpoint_600/input"
    with pytest.raises(ValueError, match=r"kinetic charge exchange.*\(1\)%use_kin_cx"):
        load_namelist(path, 600)


@pytest.mark.parametrize("split", [False, True])
def test_projected_feedback_signed_rows_and_tangent(synthetic_element, split):
    from dataclasses import replace

    from jorex import (
        ChargeExchangeFeedback,
        FluidNeutrals,
        ModularTransport,
        ParallelFlow,
        ReducedMHD,
        TwoTemperature,
    )
    from jorex.models.model199 import _quadrature, reduced_element_system

    # Prescribed fields on a curved element. Reverse the node order of
    # the projected fields to exercise the global-to-local gather.
    _, _, x, size, _ = synthetic_element
    p = ReducedMHD(
        modular=ModularTransport(eta_coul_log_dep=False),
        parallel=ParallelFlow(),
        two_temperature=TwoTemperature() if split else None,
        eta_t_dependent=False,
        visco_t_dependent=False,
    )
    nf, dt = p.n_fields, 0.03
    values = np.zeros((4, 3, 4, nf))
    values[:, 0, 0, [4, 5, 6]] = [1.0, 1.0e-6, 0.07]
    if split:
        values[:, 0, 0, 7] = 1e-6
    momentum, energy = np.zeros((2, 4, 3, 4))
    momentum[:, 0] = x[::-1, :, 0] * 0.2
    momentum[:, 1, 0] = -0.3
    energy[:, 2, 0] = 0.06
    feedback = ChargeExchangeFeedback(momentum, energy)
    with pytest.raises(ValueError, match="without fluid neutrals"):
        replace(p, charge_exchange=feedback, neutrals=FluidNeutrals())

    @jax.jit
    def element(physics):
        return reduced_element_system(
            values,
            np.zeros_like(values),
            x,
            size,
            0.0,
            1.0,
            dt,
            dt,
            physics,
            vertex=jnp.arange(3, -1, -1),
        )

    a, rhs = element(replace(p, charge_exchange=feedback))
    a0, rhs0 = element(p)
    test, rz, weights = map(np.asarray, _quadrature(x, size, 3, 4, 1))
    v, r = test[:, 0], rz[:, 0, 0]
    measure = dt * weights * np.linalg.det(rz[:, 1:]) * r
    phase = np.tile(np.pi / 2 * np.arange(4), 16)
    mom = 0.2 * r - 0.3 * np.cos(phase)
    heat = 0.06 * np.sin(phase) - (2 / 3) * 0.07 * mom
    expected = np.zeros((16, nf, 3))
    expected[:, 6] = (v.T @ (measure * mom)).reshape(16, 3)
    expected[:, 5] = (v.T @ (measure * heat)).reshape(16, 3)
    np.testing.assert_allclose(rhs - rhs0, expected.ravel(), atol=2e-15)
    tangent = np.zeros((16, nf, 3, 16, nf, 3))
    work = (v.T * (p.theta * (2 / 3) * measure * mom)) @ v
    tangent[:, 5, :, :, 6] = work.reshape(16, 3, 16, 3)
    np.testing.assert_allclose(a - a0, tangent.reshape(a.shape), atol=2e-15)


def test_charge_exchange_on_mesh(tmp_path):
    from dataclasses import replace

    from jorex import ChargeExchangeFeedback, advance, initialize_from_namelist

    path = tmp_path / "input"
    path.write_text("""&in1
        n_r=3 n_z=3 r_begin=9 r_end=11 z_begin=-1 z_end=1
        nstep=1 tstep=0.001 n_tor=1 n_plane=1
        eta=0. visco=0. d_perp=0. zk_perp=0. zk_par=0.
        eta_t_dependent=.false. eta_coul_log_dep=.false. visco_t_dependent=.false.
        T_0=1.d-6 T_1=1.d-6 particlesource=0. heatsource=0.
        /""")
    state, config = initialize_from_namelist(path, 600)
    source = np.zeros_like(state.values[..., 0])
    source[:, 0, 0] = 1e-6 * (1 + state.x[:, 0, 1])
    p = replace(config.physics, charge_exchange=ChargeExchangeFeedback(source, -0.03 * source))
    host, _ = advance(state, physics=p, batch_size=3, device_assembly=False)
    device, _ = advance(state, physics=p, batch_size=3, device_assembly=True)
    np.testing.assert_allclose(device.deltas, host.deltas, rtol=1.0e-7, atol=1.0e-15)
    control, _ = advance(state, physics=config.physics, batch_size=3, device_assembly=False)
    center = np.argmin(np.hypot(state.x[:, 0, 0] - 10.0, state.x[:, 0, 1]))
    change = (host.deltas - control.deltas)[center, 0, 0]
    assert change[6] > 1e-10
    assert change[5] < -1e-12
