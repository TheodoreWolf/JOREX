"""External current and potential profiles and species-resolved source envelopes."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import advance, initialize_from_namelist, load_namelist
from jorex.models.model199 import _reduced_current_source
from jorex.physics.two_temperature import species_coefficients


def _input(folder, text):
    path = folder / "input"
    path.write_text(f"&in1\n{text}\n/\n")
    return path


@pytest.mark.parametrize("model", [199, 303, 401, 600])
def test_reduced_external_field_and_analytic_potential(tmp_path, model):
    # A negative guide field reverses the flow for a given potential,
    # but preserves the sign of the magnetic drive when F and F' both flip.
    (tmp_path / "F").write_text("0 -4.5\n.2 -4.32\n.6 -4.08\n1 -4\n")
    path = _input(
        tmp_path,
        """
        Fprofile_file='F' phi_0=2.d-4 phi_1=0. phi_coef=-1., 0., 0., 1., 99.
        nu_phi_source=.3
        """,
    )
    config = load_namelist(path, model)
    assert config.ignored_keys == ()
    p = config.physics
    assert p.f0 == -4.0 and p.nu_phi_source == 0.3
    s, width = 0.25, 0.5
    phi, dphi = p.equilibrium.potential.evaluate(s, width)
    np.testing.assert_allclose([phi, dphi], [1.5e-4, -4e-4])
    drive = _reduced_current_source(2.0, width * s, 0.0, width, p)
    expected = (4.0 + 0.5 * (1.0 - s) ** 2) * (1.0 - s) / width
    expected -= 4 * p.equilibrium.pressure_gradient(s, width)
    np.testing.assert_allclose(drive, expected, rtol=1e-13)


def test_reduced_profile_initialization_and_step_controls(tmp_path):
    (tmp_path / "phi").write_text("0 5.d-4\n.4 3.d-4\n1 0\n")
    (tmp_path / "F").write_text("0. 10.03\n1. 10.\n")
    path = _input(
        tmp_path,
        """
        n_r=5 n_z=5 r_begin=9 r_end=11 z_begin=-1 z_end=1
        nstep=1 tstep=0.001 n_tor=1 n_plane=1
        Fprofile_file='F' Phi_file='phi' nu_phi_source=500.
        eta=1.d-3 visco=0. d_perp=0. zk_perp=0. zk_par=0.
        eta_t_dependent=.false. visco_t_dependent=.false.
        T_0=1.d-6 T_1=1.d-6
        particlesource=0. heatsource=0.
        """,
    )
    target, config = initialize_from_namelist(path, 199)
    p = config.physics
    assert p.f0 == 10.0
    psi, u, current, w = target.values[:, 0, :, :4].transpose(2, 0, 1)
    # Constant pressure gives j = 0.03 F / width. Recover width on the wall.
    wall = target.boundary != 0
    width = 0.3 / current[wall, 0].mean()
    np.testing.assert_allclose(u, -psi * 5.0e-5 / width, atol=1e-17)
    assert np.linalg.norm(w) > 0
    np.testing.assert_array_equal(w[wall, 0], 0.0)

    # From rest, the theta-method relaxes to a known fraction of a linear
    # flux target. The density and induction coupling are small at this dt.
    values = target.values.copy()
    values[..., [1, 3]] = 0
    rest = replace(target, values=values)
    driven, _ = advance(rest, physics=p, batch_size=8)
    free, _ = advance(rest, physics=replace(p, nu_phi_source=0.0), batch_size=8)
    decay, _ = advance(rest, physics=replace(p, keep_current=False), batch_size=8)
    a = p.nu_phi_source * target.tstep
    gain = a / (1.0 + p.theta * a)
    np.testing.assert_allclose(driven.values[:, 0, 0, 1], gain * u[:, 0], rtol=1e-7, atol=1e-14)
    np.testing.assert_allclose(driven.values[:, 0, 0, 3], gain * w[:, 0], rtol=1e-5, atol=1e-12)
    assert np.linalg.norm(free.values[:, 0, 0, 1]) < 1e-12
    assert np.linalg.norm(driven.deltas[:, 0, 0, 0]) < 1e-12
    assert np.linalg.norm(decay.deltas[:, 0, 0, 0]) > 1e-6


@pytest.mark.parametrize(
    "model, text, message",
    [
        (199, "nu_phi_source=1.", "requires a potential"),
        (303, "Phi_0=1., nu_phi_source=-1.", "nu_phi_source"),
        (401, "Phi_file='Phi', F0=0.", "nonzero F0"),
        (710, "Phi_file='Phi'", "cannot evolve phi_file"),
        (750, "Phi_0=1.", "stream function"),
        (710, "nu_phi_source=1.", "nu_phi_source"),
        (600, "Ti_0=.01, heatsource_i_sig=0.", "heat width"),
    ],
)
def test_profile_validation(tmp_path, model, text, message):
    (tmp_path / "Phi").write_text("0 0.5\n1 0\n")
    with pytest.raises(ValueError, match=message):
        load_namelist(_input(tmp_path, text), model)


def test_model600_species_heating_profiles(tmp_path):
    path = _input(
        tmp_path,
        """
        Ti_0=.01 Te_0=.02 thermalization=.false.
        heatsource_i=2. heatsource_i_psin=.4 heatsource_i_sig=.3
        heatsource_e=3. heatsource_e_psin=.6 heatsource_e_sig=.2
        heatsource_gauss_i(2)=4. heatsource_gauss_i_psin(2)=.1 heatsource_gauss_i_sig(2)=.03
        heatsource_gauss_e=5. heatsource_gauss_e_psin=.7 heatsource_gauss_e_sig=.15
        """,
    )
    config = load_namelist(path, 600)
    assert config.ignored_keys == ()
    s = jnp.array([[0.1], [0.4], [0.7]])
    state = jnp.ones((3, 1, 8))
    point = jax.jit(species_coefficients)(state, s, config.physics)
    ion = 1 - np.tanh((s - 0.4) / 0.3) + 4 * np.exp(-(((s - 0.1) / 0.03) ** 2))
    electron = 1.5 * (1 - np.tanh((s - 0.6) / 0.2)) + 5 * np.exp(-(((s - 0.7) / 0.15) ** 2))
    np.testing.assert_allclose(point.ion.source, ion, rtol=1e-13)
    np.testing.assert_allclose(point.electron.source, electron, rtol=1e-13)

    # Upstream JOREK Model 600 defaults species envelopes independently of 1-T keys.
    path = _input(
        tmp_path,
        """
        Ti_0=.01 Te_0=.02 thermalization=.false.
        heatsource_psin=.4 heatsource_sig=.25
        heatsource_gauss_psin=.2 heatsource_gauss_sig=.05
        heatsource_i=2. heatsource_e=3.
        heatsource_gauss_i=4. heatsource_gauss_e=5.
        """,
    )
    cfg = load_namelist(path, 600)
    assert {
        "heatsource_psin",
        "heatsource_sig",
        "heatsource_gauss_psin",
        "heatsource_gauss_sig",
    }.issubset(cfg.ignored_keys)
    point = jax.jit(species_coefficients)(state, s, cfg.physics)
    ion_default = 1 - np.tanh((s - 1.0) / 0.1) + 4 * np.exp(-(((s - 0.9) / 0.1) ** 2))
    elec_default = 1.5 * (1 - np.tanh((s - 1.0) / 0.1)) + 5 * np.exp(-(((s - 0.9) / 0.1) ** 2))
    np.testing.assert_allclose(point.ion.source, ion_default, rtol=1e-13)
    np.testing.assert_allclose(point.electron.source, elec_default, rtol=1e-13)


@pytest.mark.parametrize("model", [600, 750])
def test_modular_temperature_build_selector(tmp_path, model):
    path = _input(tmp_path, "with_TiTe=.true.")
    cfg = load_namelist(path, model)
    assert cfg.ignored_keys == ()
    assert cfg.physics.two_temperature is not None
    with pytest.raises(ValueError, match="Conflicting with_TiTe"):
        load_namelist(path, model, two_temperature=False)
    path = _input(tmp_path, "heatsource_gauss_i=1.e-7")
    assert load_namelist(path, model).physics.two_temperature is not None
    for bad in (
        "with_TiTe=.false. heatsource_e=1.e-7",
        "T_0=1.d-6 heatsource_i=0. heatsource_e=0.",
        "with_TiTe=.true. T_0=1.d-6 Ti_0=5.d-7",
    ):
        with pytest.raises(ValueError, match="temperature profiles disagree"):
            load_namelist(_input(tmp_path, bad), model)


def test_with_tite_validation_across_models(tmp_path):
    # Model 600-only species envelope keys must not flip Model 750 to two-temperature.
    cfg = load_namelist(_input(tmp_path, "T_0=1.d-4 heatsource_i_psin=0.4"), 750)
    assert cfg.physics.two_temperature is None
    assert "heatsource_i_psin" in cfg.ignored_keys

    for model in (199, 303, 710):
        assert load_namelist(_input(tmp_path, "with_TiTe=.false."), model).ignored_keys == ()
        with pytest.raises(ValueError, match="with_TiTe"):
            load_namelist(_input(tmp_path, "with_TiTe=.true."), model)
    assert load_namelist(_input(tmp_path, "with_TiTe=.true."), 401).ignored_keys == ()
    with pytest.raises(ValueError, match="with_TiTe"):
        load_namelist(_input(tmp_path, "with_TiTe=.false."), 401)
