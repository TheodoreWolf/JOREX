"""Signed controls for cold transport in X-point and modular models."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import FullMHD, HeatCutoffs, ReducedMHD, TransportCutoffs, load_namelist
from jorex.models.model199 import reduced_element_system
from jorex.models.model710 import weak_form
from jorex.physics.transport import transport
from jorex.physics.two_temperature import species_coefficients


def _options(tmp_path, model, text, *, xpoint=True):
    path = tmp_path / "input"
    grid = "xpoint=.t. n_open=1 n_private=1 n_leg=3" if xpoint else ""
    path.write_text(f"&in1\n{grid}\n{text}\n/\n")
    return load_namelist(path, model)


def test_reduced_floor_does_not_change_ohmic_heating():
    t = jnp.array([0.25, 0.5, 1.0])
    coeff = jax.jit(transport)(
        t, signed=True, t_0=1.0, t_min=0.5, eta=2.0, visco=3.0, eta_ohmic=4.0
    )
    factor = np.maximum(t, 0.5) ** -1.5
    np.testing.assert_allclose(coeff.eta_T, 2 * factor)
    np.testing.assert_allclose(coeff.visco_T, 3 * factor)
    np.testing.assert_allclose(coeff.eta_T_ohm, 4 * t**-1.5)
    np.testing.assert_allclose(coeff.deta_dT, [0, -6 * factor[1], -3])
    np.testing.assert_allclose(coeff.dvisco_dT, [0, -9 * factor[1], -4.5])


@pytest.mark.parametrize("model", [199, 303])
def test_cold_element_matches_constant_coefficients(tmp_path, synthetic_element, model):
    text = """
      D_prof_neg_thresh=2. D_prof_neg=0.17 ZK_prof_neg_thresh=1.2 ZK_prof_neg=0.13
      T_0=1. T_1=0.01 eta=0.1 visco=0.2 zk_par=0.3
    """
    if model == 303:
        text += " T_min=1.5 T_min_ZKpar=1.25"
    config = _options(tmp_path, model, text)
    p = config.physics
    assert p.cutoffs is not None and "d_prof_neg" not in config.ignored_keys
    assert _options(tmp_path, model, text, xpoint=False).physics.cutoffs is None
    u, du, x, size, _ = synthetic_element
    if model == 303:
        u, du = (np.pad(a, ((0, 0), (0, 0), (0, 0), (0, 1))) for a in (u, du))

    @jax.jit
    def assemble(physics):
        return reduced_element_system(u, du, x, size, 0.0, 1.0, 0.025, 0.025, physics)

    constant = replace(p, cutoffs=None, d_perp=0.17, zk_perp=0.13)
    if model == 303:
        constant = replace(
            constant,
            parallel=replace(p.parallel, zkpar_t_dependent=False),
            eta_t_dependent=False,
            visco_t_dependent=False,
            eta=0.1 * 1.5**-1.5,
            visco=0.2 * 1.5**-1.5,
            zk_par=0.3 * 1.25**2.5,
        )
    actual = assemble(p)
    control = assemble(replace(p, cutoffs=None))
    for a, b, c in zip(actual, assemble(constant), control, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
        assert np.linalg.norm(a - c) > 1e-5


def test_species_use_separate_raw_temperatures_and_floors(tmp_path):
    p = _options(
        tmp_path,
        401,
        """
        Ti_0=1. Te_0=1. Ti_min_ZKpar=0.5 Te_min_ZKpar=0.25
        ZK_i_par=2. ZK_e_par=3. ZK_i_perp=0.1 ZK_e_perp=0.2
        ZK_prof_neg_thresh=0.3 ZK_prof_neg=0.9 thermalization=.f.
    """,
    ).physics
    fields = jnp.ones((1, 2, 8)).at[0, :, 5].set(jnp.array([0.4, 0.2]))
    fields = fields.at[0, :, 7].set(jnp.array([0.1, 0.5]))
    heat = jax.jit(species_coefficients)(fields, jnp.zeros((1, 2)), p)
    np.testing.assert_allclose(heat.ion.perpendicular, [[0.1, 0.9]])
    np.testing.assert_allclose(heat.electron.perpendicular, [[0.9, 0.2]])
    np.testing.assert_allclose(heat.ion.parallel, 2 * 0.5**2.5)
    np.testing.assert_allclose(heat.electron.parallel, [[3 * 0.25**2.5, 3 * 0.5**2.5]])
    np.testing.assert_array_equal(heat.ion.derivative, 0)
    np.testing.assert_allclose(heat.electron.derivative, [[0, 7.5 * 0.5**1.5]])


def test_full_induction_and_heat_flux_floor_with_zero_slope(tmp_path):
    p = _options(
        tmp_path,
        710,
        """
        T_0=0.002 T_min=0.001 eta=0.01 ZK_par=2. ZK_par_max=0.01
    """,
    ).physics
    # A unit toroidal field isolates eta in the AR equation and k_parallel
    # in the phi-derivative channel. The cold floor overrides the cap.
    q = jnp.zeros((4, 8)).at[0, 6].set(1.0).at[3, 7].set(1.0)
    basis, source = jnp.array([[1.0, 0.0, 1.0]]), jnp.zeros((1, 3))

    def coefficients(t, physics):
        plain, phi = weak_form(q.at[0, 7].set(t), 1.0, 1.0, source, basis, physics, 0.5)
        return jnp.array([plain[0, 1], -phi[0, 7]])

    np.testing.assert_allclose(coefficients(5e-4, p), [0.01 * 0.5**-1.5, 2 * 0.5**2.5])
    np.testing.assert_array_equal(jax.jacfwd(coefficients)(5e-4, p), 0.0)
    assert coefficients(1e-3, p)[1] == p.k_parallel_max


@pytest.mark.parametrize("model", [600, 750])
def test_modular_override_after_conductivity_floor(tmp_path, model):
    p = _options(
        tmp_path,
        model,
        """
        T_min=0.3 T_min_ZKpar=-1d12 ZK_par_neg_thresh=0.1 ZK_par_neg=1.1
    """,
        xpoint=False,
    ).physics
    settings = p.cutoffs
    for enabled in [True, False]:
        k, slope = settings.heat.parallel_value(
            jnp.array([0.05, 0.1, 0.3]), 2.0, 4.0, 3.0, 1.0, enabled, settings, p.modular
        )
        np.testing.assert_allclose(k, [1.1, 3 * 0.3**2.5 if enabled else 2.0, 2.0])
        np.testing.assert_allclose(slope, [0, 0 if enabled else 4, 4])


@pytest.mark.parametrize("model", [ReducedMHD, FullMHD])
def test_invalid_cutoffs(model):
    with pytest.raises(ValueError, match="T_min"):
        model(cutoffs=TransportCutoffs(t_min=0))
    with pytest.raises(ValueError, match="ZK_par_neg"):
        model(cutoffs=TransportCutoffs(heat=HeatCutoffs(parallel=(0.1, -1))))
