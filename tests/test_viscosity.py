"""Profile-dependent viscosity, fourth-order diffusion and prescribed trials."""

from dataclasses import replace
from pathlib import Path

import f90nml
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    FullMHD,
    FullTransport,
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    SolverSession,
    TransportCutoffs,
    TwoTemperature,
    advance,
    load_namelist,
    load_restart,
)
from jorex.models.model199 import reduced_element_system
from jorex.models.model710 import _point, weak_form
from jorex.physics.modular import modular_coefficients
from jorex.physics.transport import hyper_coefficients, transport


def _config(tmp_path, model, options):
    path = tmp_path / "input"
    path.write_text(f"&in1\n {options}\n/\n")
    return load_namelist(path, model)


@pytest.mark.parametrize("model", [199, 710, 750])
@pytest.mark.parametrize("key", ["eta_num_t_dependent", "visco_num_t_dependent"])
def test_constant_only_models(tmp_path, model, key):
    with pytest.raises(ValueError, match=key):
        _config(tmp_path, model, f"{key}=.true.")
    assert key not in _config(tmp_path, model, f"{key}=.false.").ignored_keys


@pytest.mark.parametrize(
    ("model", "options", "message"),
    [
        (303, "eta_num_psin_dependent=.true.", "eta_num_psin_dependent"),
        (401, "ZK_i_perp_num_tanh=1.", "zk_i_perp_num_tanh"),
        (750, "D_perp_num_tanh=1.", "d_perp_num_tanh"),
        (600, "eta_num_psin_dependent=.true., eta_num_prof(2)=0.", "eta_num_prof"),
        (600, "D_perp_num_tanh=1., D_perp_num_tanh_sig=0.", "d_perp_num_tanh"),
        (600, "ZK_i_perp_num=1., ZK_perp_num=1.", "temperature profiles"),
        (600, "ZK_e_perp_num=-1.", "zk_e_perp_num"),
        (303, "visco_num_T_dependent=1", "Fortran logical"),
    ],
)
def test_invalid_profiles(tmp_path, model, options, message):
    with pytest.raises((ValueError, TypeError), match=message):
        _config(tmp_path, model, options)


def test_modular_heat_coefficients_require_matching_fields():
    with pytest.raises(ValueError, match="zk_i_perp_num"):
        ReducedMHD(
            parallel=ParallelFlow(zk_perp_num=1e-9),
            modular=ModularTransport(),
            two_temperature=TwoTemperature(),
        )
    with pytest.raises(ValueError, match="zk_perp_num"):
        ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(zk_e_perp_num=1e-9))


def test_reduced_hyper_temperature_powers_caps_and_frozen_trials():
    flow = ParallelFlow(eta_num_t_dependent=True, visco_num_t_dependent=True)
    p = ReducedMHD(parallel=flow, t_max_eta=2e-6, eta_num=0.25, visco_num=2.0)
    raw = jnp.array([5e-7, 1e-6, 4e-6])
    eta, slope, visco = hyper_coefficients(raw, 0.5, p)
    factor = np.array([0.5, 1.0, 2.0]) ** -1.5
    np.testing.assert_allclose(eta, 0.25 * factor)
    np.testing.assert_allclose(visco, 2.0 * factor)
    assert slope is None

    split = replace(p, two_temperature=TwoTemperature())
    eta, slope, visco = hyper_coefficients(raw, 0.5, split)
    factor = np.array([1.0, 2.0, 8.0]) ** -3
    np.testing.assert_allclose(eta, 0.25 * factor)
    np.testing.assert_allclose(visco, 2.0 * factor)
    np.testing.assert_allclose(slope, -3 * eta / raw)


def test_modular_split_continuation_and_independent_limits():
    flow = ParallelFlow(eta_num_t_dependent=True, visco_num_t_dependent=True)
    m = ModularTransport(t_min=2e-9, t_max_visco=1e-6, eta_coul_log_dep=False)
    p = ReducedMHD(
        parallel=flow, modular=m, two_temperature=TwoTemperature(), eta_num=1.0, visco_num=2.0
    )
    raw = jnp.array([-1e-8, 2e-9, 5e-9, 2e-6])
    # corr_neg_temp(2 Te) / 2 on the cold continuation, raw T_min below it.
    t = np.array([2e-9, 2.5e-9 * (1 + np.exp(-1.2)), 5e-9, 2e-6])
    eta, slope, visco = hyper_coefficients(raw, 0.0, p)
    np.testing.assert_allclose(eta, (5e-7 / t) ** 3)
    np.testing.assert_allclose(visco, 2 * eta)
    np.testing.assert_allclose(slope, np.where(raw < m.t_min, 0, -3 * eta / t))
    fields = jnp.zeros((len(t), 8)).at[:, 7].set(raw)
    c, _ = modular_coefficients(fields, 1.0, 0.5, 1.0, transport(raw), p, None)
    np.testing.assert_allclose(c.visco_T, p.visco * (5e-7 / np.minimum(t, m.t_max_visco)) ** 1.5)
    np.testing.assert_allclose(
        c.dvisco_dT, np.where((raw < m.t_min) | (raw > m.t_max_visco), 0, -1.5 * c.visco_T / t)
    )


def test_401_xpoint_hyperdiffusion_uses_electron_floor():
    p = ReducedMHD(
        parallel=ParallelFlow(eta_num_t_dependent=True, visco_num_t_dependent=True),
        two_temperature=TwoTemperature(),
        cutoffs=TransportCutoffs(t_min=2.5e-7),
        eta_num=0.25,
        visco_num=2.0,
    )
    te = jnp.array([1e-7, 2.5e-7, 5e-7])
    eta, slope, visco = hyper_coefficients(te, 0.5, p)
    np.testing.assert_allclose(eta, [2.0, 2.0, 0.25])
    np.testing.assert_allclose(visco, 8 * eta)
    np.testing.assert_allclose(slope, [0.0, -6.0 / te[1], -0.75 / te[2]])


def test_flux_profiles_take_precedence_and_remain_differentiable(tmp_path):
    config = _config(
        tmp_path,
        600,
        """
      eta_num=2., eta_num_T_dependent=.true., eta_num_psin_dependent=.true.
      eta_num_prof(2)=0.25, visco_num=3., visco_num_T_dependent=.true.
      D_perp_num=0.5, D_perp_num_tanh=1.
      ZK_i_perp_num=0.1, ZK_i_perp_num_tanh=0.4, ZK_i_perp_num_tanh_psin=0.5
      ZK_e_perp_num=0.2, ZK_e_perp_num_tanh=0.2, ZK_e_perp_num_tanh_sig=0.3
    """,
    )
    assert not config.ignored_keys
    p = config.physics
    assert p.n_fields == 8
    flux = jnp.array([0.3, 0.5, 0.8])
    eta, slope, visco = jax.jit(hyper_coefficients)(jnp.float64(1e-6), flux, p)
    np.testing.assert_allclose(eta, 1 - np.tanh((flux - 0.8) / 0.25))
    assert slope is None
    np.testing.assert_allclose(visco, 3.0 / 8)
    density, ion, electron = p.modular.perpendicular_hyperdiffusion(flux, p.parallel, split=True)
    np.testing.assert_allclose(density, 0.5 + 0.5 * (1 - np.tanh((flux - 0.3) / 0.1)))
    np.testing.assert_allclose(ion, 0.1 + 0.2 * (1 - np.tanh((flux - 0.5) / 0.1)))
    np.testing.assert_allclose(electron, 0.2 + 0.1 * (1 - np.tanh((flux - 0.3) / 0.3)))

    def core_value(center):
        params = replace(p, modular=replace(p.modular, eta_num_prof=(center, 0.25)))
        return hyper_coefficients(1e-6, 0.8, params)[0]

    np.testing.assert_allclose(jax.jit(jax.grad(core_value))(0.8), 4.0)


def test_implicit_temperature_column_and_frozen_hyperviscosity(synthetic_element):
    values, _, x, size, _ = synthetic_element
    values = jnp.pad(values, ((0, 0), (0, 0), (0, 0), (0, 1)))
    flow = ParallelFlow(eta_num_t_dependent=True, visco_num_t_dependent=True)
    m = ModularTransport(eta_coul_log_dep=False)
    p = ReducedMHD(t_0=1.0, parallel=flow, modular=m, eta=0.0, visco=0.0)
    dt = 0.05

    @jax.jit
    def assemble(fields, strength):
        physics = replace(p, eta_num=strength, visco_num=strength)
        return reduced_element_system(
            fields, jnp.zeros_like(fields), x, size, 0.0, 1.0, dt, dt, physics
        )

    def response(fields):
        a, b = assemble(fields, 1.0)
        c, d = assemble(fields, 0.0)
        return a - c, b - d

    matrix, _ = response(values)
    # Vary only a cosine temperature coefficient. The outer derivative sees
    # both coefficients. JOREK includes only eta_num in the implicit column.
    h = 1e-5
    direction = jnp.zeros_like(values).at[0, 1, 0, 5].set(1)
    diff = (response(values + h * direction)[1] - response(values - h * direction)[1]) / (2 * h)
    column = matrix[:, 5 * 3 + 1].reshape(-1, 7, 3)
    diff = diff.reshape(-1, 7, 3)
    assert np.linalg.norm(diff[:, 0]) > 1e-5 and np.linalg.norm(diff[:, 1]) > 1e-5
    np.testing.assert_allclose(column[:, 0], -p.theta * diff[:, 0], rtol=1e-7, atol=1e-10)
    np.testing.assert_array_equal(column[:, 1], 0.0)
    # The w trial sees the same plane-dependent coefficient as the load.
    w_trial = jnp.zeros_like(values).at[0, 2, 0, 3].set(1)
    dw = (response(values + h * w_trial)[1] - response(values - h * w_trial)[1]) / (2 * h)
    column = matrix[:, 3 * 3 + 2].reshape(-1, 7, 3)
    assert np.linalg.norm(column[:, 1, 0]) > 1e-5
    np.testing.assert_allclose(
        column[:, 1], -p.theta * dw.reshape(-1, 7, 3)[:, 1], rtol=1e-7, atol=1e-10
    )


def test_full_viscosity_uses_raw_limits_and_prescribed_trial_only():
    settings = FullTransport(t_min=2e-13, t_max_visco=2e-12, eta_coul_log_dep=False)
    p = FullMHD(
        modular=settings, viscosity=1e-20, viscosity_t_dependent=True, jorek_linearization=True
    )
    args = (2.0, 4.0, jnp.zeros(3), jnp.array([[0.0, 0.0, 1.0]]), p)
    # The radial equation has only the curl stress for this test function.
    q = jnp.zeros((4, 8)).at[0, 6].set(1.0).at[1, 4].set(1.0)
    for temp, effective, active in [
        (1e-13, settings.t_min, False),
        (settings.t_min, 1e-12, True),
        (settings.t_max_visco, settings.t_max_visco, True),
        (4e-12, settings.t_max_visco, False),
    ]:
        jac, rhs, _ = _point(q.at[0, 7].set(temp), *args)
        mu = p.viscosity * (effective / p.profile.t0) ** -1.5
        np.testing.assert_allclose(rhs[0, 0, 3], mu)
        np.testing.assert_allclose(jac[0, 0, 3, 0, 7], -1.5 * mu / effective if active else 0)
    assert jax.grad(lambda t: weak_form(q.at[0, 7].set(t), *args)[0, 0, 3])(5e-13) == 0.0


# Each case starts from a bundled restart. The controls keep the numerical
# coefficients but turn off the profile switches. See docs/viscosity.md.
_DATA = Path(__file__).parent / "data"
_TEMPERATURE = {"eta_num_t_dependent": True, "visco_num_t_dependent": True}
_CASES = {
    "wave_303": {"active": (_TEMPERATURE, (0, 3))},
    "exchange_401": {"active": (_TEMPERATURE, (0, 3))},
    "transport_600": {
        "eta": ({"eta_num_t_dependent": True}, (0, 2)),
        "active": (
            dict(
                **_TEMPERATURE,
                eta_num_psin_dependent=True,
                eta_num_prof=[0.65, 0.12],
                d_perp_num_tanh=3e-9,
                d_perp_num_tanh_psin=0.45,
                zk_perp_num_tanh=2e-9,
            ),
            (0, 4, 5),
        ),
    },
    "species_600": {
        "visco": ({"visco_num_t_dependent": True}, (1, 3)),
        "active": (
            dict(
                **_TEMPERATURE,
                zk_i_perp_num_tanh=2e-9,
                zk_e_perp_num_tanh=4e-9,
                zk_e_perp_num_tanh_psin=0.6,
                zk_i_perp_num_tanh_sig=0.15,
            ),
            (0, 3, 5, 7),
        ),
    },
}


@pytest.mark.parametrize("base", _CASES)
def test_signed_jorek_response(tmp_path, base):
    folder = _DATA / "trajectories" / base
    initial = load_restart(folder / "initial.h5")

    def solve(options):
        nml = f90nml.read(folder / "input")
        group = nml["in1"]
        group.update(nstep_n=2, eta_num=1e-10, visco_num=2e-10)
        if base == "wave_303":
            group["t_max_eta"] = 6e-7
        if base == "species_600":
            group.update(zk_i_perp_num=1e-10, zk_e_perp_num=3e-10)
        group.update(options)
        path = tmp_path / "input"
        nml.write(path, force=True)
        config = load_namelist(path, initial)
        assert not options.keys() & set(config.ignored_keys)
        session = SolverSession(config.iter_precon, config.max_steps_no_update)
        state = initial
        for i, dt in enumerate(config.timesteps):
            state, _ = advance(
                state,
                tstep=dt,
                batch_size=8,
                require_positive=True,
                solver_session=session,
                restart_history=i == 0,
                **config.solver_options,
            )
        return state.values

    baseline = solve({})
    with np.load(_DATA / "hyperdiffusion.npz") as reference:
        for name, (options, indices) in _CASES[base].items():
            response = (solve(options) - baseline)[..., indices]
            expected = reference[f"{base}_{name}"]
            for j, index in enumerate(indices):
                exact = expected[..., j]
                assert np.linalg.norm(exact) > 1e-15
                error = np.linalg.norm(response[..., j] - exact) / np.linalg.norm(exact)
                print(base, name, initial.fields[index], error)
                assert error < 1e-3
