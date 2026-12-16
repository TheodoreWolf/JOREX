"""Tests for configurable Model 199 (ReducedMHD), CLI TOML loading, and top-level exports."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jorex
from jorex.cli import _physics, main
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model199 import ReducedMHD
from jorex.stepping.timestep import advance, prepare_stepper

DATA = Path(__file__).parent / "data"


def test_top_level_exports():
    expected = {
        "CircularProfile",
        "DeviceStepper",
        "FullMHD",
        "PositiveBounds",
        "PositivityError",
        "ReducedMHD",
        "Restart",
        "Solve",
        "SolverSession",
        "advance",
        "compare_step",
        "harmonic_energies",
        "load_restart",
        "positive_bounds",
        "prepare_stepper",
        "solve_linear_device",
        "solve_linear_device_with_info",
        "while_loop_bounded",
        "whilei_loop",
        "write_checkpoint",
    }
    assert expected <= set(jorex.__all__)
    for name in expected:
        assert hasattr(jorex, name)


def test_reduced_mhd_validation_and_pytree():
    default = ReducedMHD.tearing()
    assert default == ReducedMHD()
    assert default.eta == 1e-6 and default.f0 == 10.0

    # Pytree round-trip supports negative cotangents without failing __post_init__
    leaves, treedef = jax.tree_util.tree_flatten(default)
    neg = jax.tree_util.tree_unflatten(treedef, [-2.5 for _ in leaves])
    assert neg.eta == -2.5 and neg.eta_t_dependent is True

    with pytest.raises(TypeError, match="boolean"):
        ReducedMHD(eta_t_dependent=1)
    with pytest.raises(ValueError, match="corr_neg_temp_coef"):
        ReducedMHD(corr_neg_temp_coef=(0.5,))
    with pytest.raises(ValueError, match="theta"):
        ReducedMHD(theta=1.5)
    with pytest.raises(ValueError, match="zeta"):
        ReducedMHD(zeta=0.6)
    with pytest.raises(ValueError, match="t_0"):
        ReducedMHD(t_0=0.0)
    with pytest.raises(ValueError, match="Negative"):
        ReducedMHD(eta=-1e-6)


def test_reduced_mhd_tearing_matches_fixed_199():
    state = load_restart(DATA / "tear_begin.h5")
    expected = load_restart(DATA / "tear_end.h5")
    physics = ReducedMHD.tearing()

    dev_state, dev_info = advance(state, physics=physics, device_assembly=True)
    host_state, host_info = advance(state, physics=physics, device_assembly=False)
    assert dev_info.iterations == host_info.iterations
    np.testing.assert_allclose(dev_state.values, host_state.values, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(dev_state.deltas, host_state.deltas, rtol=1e-13, atol=1e-13)
    # Physical agreement with the Fortran reference step (different summation order from planes.py)
    compare_step(dev_state, expected, atol=1e-10, b1_rtol=1e-7)

    # Model isolation
    kink = load_restart(DATA / "kink_begin.h5")
    with pytest.raises(ValueError, match="710"):
        advance(kink, physics=physics)


def test_reduced_mhd_gear_ohmic_sources_and_cli(tmp_path, monkeypatch):
    toml_path = tmp_path / "reduced.toml"
    toml_path.write_text(
        "theta = 1.0\n"
        "zeta = 0.5\n"
        "eta = 2e-6\n"
        "eta_num = 1e-9\n"
        "eta_ohmic = 1e-6\n"
        "d_par = 1e-3\n"
        "particles = 1e-8\n"
        "heat = 1e-11\n"
        "corr_neg_temp_coef = [0.5, 0.5]\n"
    )
    parsed = _physics("reduced_199", toml_path)
    assert parsed == ReducedMHD.tearing(
        theta=1.0,
        zeta=0.5,
        eta=2e-6,
        eta_num=1e-9,
        eta_ohmic=1e-6,
        d_par=1e-3,
        particles=1e-8,
        heat=1e-11,
        corr_neg_temp_coef=(0.5, 0.5),
    )
    assert _physics("reduced_199", None) == ReducedMHD.tearing()

    out_path = tmp_path / "reduced_out.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            str(DATA / "tear_begin.h5"),
            "--case",
            "reduced_199",
            "--physics",
            str(toml_path),
            "--steps",
            "2",
            "--tstep",
            "1500.0",
            "1000.0",
            "--output",
            str(out_path),
        ],
    )
    main()
    cli_state = load_restart(out_path)
    assert cli_state.index_now == 32
    assert cli_state.tstep == 1000.0

    # Compare CLI output against explicit advance() calls
    s0 = load_restart(DATA / "tear_begin.h5")
    s1, info1 = advance(s0, physics=parsed, tstep=1500.0)
    s2, info2 = advance(s1, physics=parsed, tstep=1000.0)
    assert info1.iterations > 0 and info2.iterations > 0
    compare_step(cli_state, s2, atol=0)


def test_reduced_mhd_stepper_and_parameter_grad():
    state = load_restart(DATA / "tear_begin.h5")
    base = ReducedMHD.tearing(eta_ohmic=1e-6, heat=1e-10)
    stepper = prepare_stepper(state, physics=base, batch_size=32, gmres_rtol=1e-11)
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)

    ref, _ = advance(state, physics=base, gmres_rtol=1e-11)
    next_v, next_d = jax.jit(stepper.step)(values, deltas, state.tstep)
    np.testing.assert_allclose(np.asarray(next_v), ref.values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(next_d), ref.deltas, rtol=1e-12, atol=1e-14)

    rng = np.random.default_rng(1990)
    weights = jnp.asarray(rng.standard_normal(values.shape))

    @jax.jit
    def loss(eta, heat, zk_par):
        phys = replace(base, eta=eta, heat=heat, zk_par=zk_par)
        nv, _ = stepper.step(values, deltas, state.tstep, physics=phys)
        return jnp.sum((nv - values) * weights)

    p0 = (jnp.float64(base.eta), jnp.float64(base.heat), jnp.float64(base.zk_par))
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*p0)
    assert all(bool(jnp.isfinite(g)) for g in grads)

    for idx, (g_ad, eps) in enumerate(zip(grads, (1e-9, 1e-11, 1e-3), strict=True)):
        plus, minus = list(p0), list(p0)
        plus[idx] = p0[idx] + eps
        minus[idx] = p0[idx] - eps
        g_fd = float((loss(*plus) - loss(*minus)) / (2 * eps))
        np.testing.assert_allclose(float(g_ad), g_fd, rtol=1e-4, atol=1e-10)
