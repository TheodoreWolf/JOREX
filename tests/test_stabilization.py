"""Model 750 pulse evolution with JOREK shock capturing or VMS."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    FullMHD,
    FullTransport,
    advance,
    compare_trajectory,
    harmonic_energies,
    load_namelist,
    load_restart,
)
from jorex.models.model710 import weak_form
from jorex.physics.stabilization import Stabilization, element_length, shock_diffusivity, vms_point

DATA = Path(__file__).parent / "data"
REFERENCE = DATA / "stabilization_750"


def _pulse():
    state = load_restart(DATA / "trajectories/exchange_750/initial.h5")
    state.values[19:22, 0, 0, 3] = 0.025
    state.values[19:22, 1, 0, 4] = -0.008
    state.values[19:22, 0, 0, 6] += 0.25
    state.values[19:22, 1, 0, 7] += 0.00012
    return state


@pytest.mark.parametrize("scheme", ["control", "sc", "vms"])
def test_pulse_rollout(scheme):
    state = _pulse()
    cfg = load_namelist(REFERENCE / f"{scheme}.input", state)
    assert (cfg.physics.stabilization is None) == (scheme == "control")
    with np.load(REFERENCE / f"{scheme}.npz") as reference:
        times, values, energies = (reference[key] for key in ("times", "values", "energies"))
    actual, expected = [], []
    for dt, t, v, energy in zip(cfg.timesteps, times, values, energies, strict=True):
        # JOREK used MUMPS. Verify JOREX with its default family preconditioner.
        state, _ = advance(
            state,
            tstep=dt,
            physics=cfg.physics,
            batch_size=2,
            gmres_rtol=1e-10,
            restart_history=not actual,
        )
        actual.append(state)
        expected.append(replace(state, values=v, t_now=t))
        np.testing.assert_allclose(harmonic_energies(state), energy, rtol=1e-6, atol=1e-30)
        np.testing.assert_allclose(state.values, v, rtol=1e-7, atol=1e-10)
    compare_trajectory(actual, expected).assert_matches(rtol=1e-6)
    if scheme != "control":
        with np.load(REFERENCE / "control.npz") as disabled:
            effect = np.linalg.norm(values - disabled["values"])
        assert effect > 1e-4
        assert np.linalg.norm(np.stack([s.values for s in actual]) - values) < 1e-5 * effect


def test_pressure_sensor_vanishes_and_scales_cubically():
    corners = jnp.array([[2.0, 0.0], [5.0, 0.0], [5.0, 2.0], [2.0, 2.0]])
    assert element_length(corners) == 2.0
    p = FullMHD(modular=FullTransport(), stabilization=Stabilization(d_perp_sc_num=1))
    q = jnp.zeros((4, 8)).at[0, 6:].set(1.0).at[0, 5].set(3)
    assert shock_diffusivity(q, 2, 1, p, 0.5) == 0
    # A purely toroidal pressure gradient. dphi/R = 1, U.grad p = 3.
    q = q.at[3, 6].set(2)
    fn = lambda h: shock_diffusivity(q, 2, h, p, 0.5)
    assert fn(1.0) == 3.0 and fn(2.0) == 24.0
    assert jax.grad(fn)(1.0) == 9.0
    with_source = replace(
        p,
        particles=2,
        particle_center=0.5,
        stabilization=replace(p.stabilization, add_sources_in_sc=True),
    )
    assert shock_diffusivity(q, 2, 1, with_source, 0.5) == 4.0
    # The pressure magnitude uses n_corr=1e-12. The pressure gradient
    # still uses n, while the advected temperature is multiplied by n_corr.
    thin = q.at[0, 6].set(0.5e-12).at[3, 6].set(0).at[3, 7].set(2)
    assert shock_diffusivity(thin, 2, 1, p, 0.5) == pytest.approx(1.5)


def test_single_temperature_compression_and_parallel_heat():
    base = FullMHD(modular=FullTransport(), eta=0.0)
    q = jnp.zeros((4, 8)).at[0, 3].set(1).at[0, 6:].set(jnp.array([2.0, 3.0]))
    # Radial speed one at R=2 gives div u=1/2 even with constant coefficients.
    # Strong mass and energy residuals are 1 and 5. For a radial unit test
    # derivative the energy operator combines them as T*1 + rho*5 = 13.
    p = replace(base, stabilization=Stabilization(vms=(1.0,) * 8))
    load = vms_point(
        q,
        jnp.zeros((6, 8)),
        2.0,
        4.0,
        jnp.array([0.0, 0.0, 2.0]),
        jnp.zeros(3),
        jnp.array([[0.0, 1.0, 0.0]]),
        jnp.zeros((1, 2)),
        0.5,
        1.0,
        p,
        jnp.zeros(3),
    )
    np.testing.assert_allclose(load[0, 0, 6:], [-1.0, -13.0])

    # A toroidal pressure gradient gives tau_sc=3. With d_phi T=2 and
    # a unit test value, the extra weak heat flux is -3*2/R**2 per unit.
    q = jnp.zeros((4, 8)).at[0, 6:].set(1).at[0, 5].set(3).at[3, 7].set(2)

    def heat(coefficient):
        p = replace(base, stabilization=Stabilization(zk_par_sc_num=coefficient))
        return weak_form(q, 2.0, 4.0, jnp.zeros(3), jnp.array([[1.0, 0.0, 0.0]]), p, length=1.0)[
            1, 0, 7
        ]

    flux, gradient = jax.jit(jax.value_and_grad(heat))(2.0)
    np.testing.assert_allclose([flux, gradient], [-3.0, -1.5])

    # eta_araz_simple zeros the poloidal current sources in VMS induction while preserving sp.
    source = jnp.array([2.5, -3.5, 4.5])
    vms_p = replace(base, eta=0.2, keep_current=True, stabilization=Stabilization(vms=(1.0,) * 8))
    full_src = vms_point(
        q,
        jnp.zeros((6, 8)),
        2.0,
        4.0,
        jnp.array([0.0, 0.0, 2.0]),
        source,
        jnp.array([[1.0, 1.0, 1.0]]),
        jnp.zeros((1, 2)),
        0.5,
        1.0,
        vms_p,
        jnp.zeros(3),
    )
    simple_src = vms_point(
        q,
        jnp.zeros((6, 8)),
        2.0,
        4.0,
        jnp.array([0.0, 0.0, 2.0]),
        source,
        jnp.array([[1.0, 1.0, 1.0]]),
        jnp.zeros((1, 2)),
        0.5,
        1.0,
        replace(vms_p, eta_araz_simple=True),
        jnp.zeros(3),
    )
    zero_pol_src = vms_point(
        q,
        jnp.zeros((6, 8)),
        2.0,
        4.0,
        jnp.array([0.0, 0.0, 2.0]),
        jnp.array([0.0, 0.0, 4.5]),
        jnp.array([[1.0, 1.0, 1.0]]),
        jnp.zeros((1, 2)),
        0.5,
        1.0,
        vms_p,
        jnp.zeros(3),
    )
    np.testing.assert_allclose(simple_src, zero_pol_src, rtol=1e-14, atol=1e-14)
    assert not np.allclose(simple_src, full_src)

    # Single-temperature Model 750 freezes tau_sc in the implicit Jacobian even
    # when jorek_linearization=False, so SC adds no d(tau_sc)/du velocity rows.
    from jorex.models.model710 import _point

    sc_p = replace(
        base,
        jorek_linearization=False,
        stabilization=Stabilization(d_perp_sc_num=0.5, zk_perp_sc_num=0.5),
    )
    q_sc = (
        jnp.zeros((4, 8))
        .at[0, 3:6]
        .set(jnp.array([1.2, -0.7, 2.0]))
        .at[0, 6:]
        .set(jnp.array([1.5, 2.0]))
        .at[1, 6:]
        .set(jnp.array([0.3, 0.4]))
    )
    basis = jnp.array([[1.0, 0.5, -0.25]])
    jac_sc, _, _ = _point(q_sc, 2.0, 4.0, jnp.zeros(3), basis, sc_p, 0.5, length=1.0)
    jac_base, _, _ = _point(
        q_sc, 2.0, 4.0, jnp.zeros(3), basis, replace(sc_p, stabilization=None), 0.5, length=1.0
    )
    # Frozen tau_sc only adds linear diffusion in rho (col 6) and T (col 7),
    # never velocity couplings into the density/energy rows.
    np.testing.assert_allclose(
        jac_sc[:, :, 6:, :, 3:6], jac_base[:, :, 6:, :, 3:6], rtol=1e-14, atol=1e-14
    )
    assert np.max(np.abs(jac_sc[:, :, 6:, 1:3, 6:] - jac_base[:, :, 6:, 1:3, 6:])) > 1e-3


def test_stabilization_guards(tmp_path):
    with pytest.raises(ValueError, match="nonnegative"):
        Stabilization(d_perp_sc_num=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        Stabilization(d_perp_sc_num=jnp.array(-1.0))
    with pytest.raises(ValueError, match="finite"):
        Stabilization(d_perp_sc_num=jnp.array(jnp.nan))
    with pytest.raises(ValueError, match="finite"):
        Stabilization(d_perp_sc_num=jnp.ones(2))
    with pytest.raises(ValueError, match="one VMS"):
        FullMHD(modular=FullTransport(), stabilization=Stabilization(vms=(1.0,)))
    for setting, match in (
        ("use_sc=.true., use_vms=.true.", "Combined"),
        ("use_sc=.true., visco_sc_num=1., dn_pol_sc_num=1.", "dn_pol_sc_num"),
        ("use_sc=.true., visco_sc_num=1., vms_coeff_rho=1.", "vms_coeff_rho"),
        ("use_vms=.true., vms_coeff_ti=1., vms_coeff_rhon=1.", "vms_coeff_rhon"),
    ):
        path = tmp_path / "input"
        path.write_text(f"&in1\n{setting}\n/\n")
        with pytest.raises(ValueError, match=match):
            load_namelist(path, _pulse())
