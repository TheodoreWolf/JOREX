"""Hydrogenic charge-exchange rates in particles/mod_particle_evolution."""

import io
import os
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import kinetic_charge_exchange, read_ccd


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "ccd96_h.dat"
    path.write_text(
        """1 3 3 1 1 /HYDROGEN
---------------------------
 12 14 15
 0 1 2
------------------ / Z1= 1
 -8 -7.5 -7.7
 -7 -6.5 -6.9
 -8 -7.5 -7.2
"""
    )
    return path


def test_ccd_interpolation_and_extrapolation(table):
    ccd = read_ccd(table)
    # First temperature interval has log rate -14 + 1.5*x - 0.5*x³
    # at log10(ne) = 18. Both tails use secant slopes of magnitude one.
    n = np.array([1e17, 1e18, 1e19, 1e20])[:, None]
    t = 10.0 ** np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    log_rate = -14.0 + np.array([-0.5, 0, 0.6875, 1, 0.6875, 0, -0.5])
    log_rate = log_rate + 0.25 * (np.log10(n) - 18.0)
    np.testing.assert_allclose(jax.jit(ccd)(n, t), 10.0**log_rate, rtol=5e-14)
    np.testing.assert_allclose(ccd(1e22, 10.0), 10.0**-13.3, rtol=5e-14)
    dn, dt = jax.grad(ccd, argnums=(0, 1))(1e19, 10.0**0.5)
    rate = 10.0 ** (-14.0 + 0.25 + 0.6875)
    np.testing.assert_allclose([dn, dt], [0.25 * rate / 1e19, 1.125 * rate / 10**0.5], rtol=5e-14)


def test_ccd_right_derivatives_at_knots(table):
    ccd = read_ccd(table)
    # At 100 eV the right secant has slope -1 while the spline has -1.5.
    # At 1e20 m⁻³ the slopes are +0.3 on the right and +0.25 on the left.
    n, t = 1.0e20, 100.0
    rate, (dn, dt) = jax.jit(jax.value_and_grad(ccd, argnums=(0, 1)))(n, t)
    np.testing.assert_allclose([dn * n / rate, dt * t / rate], [0.3, -1.0], rtol=5e-14)


def test_ccd_invalid_fields_and_tables(table):
    ccd = read_ccd(table)
    for n, t in ((0.0, 3.0), (4e19, -1.0)):
        rate, tangents = jax.value_and_grad(ccd, argnums=(0, 1))(n, t)
        np.testing.assert_array_equal([rate, *tangents], np.zeros(3))
    with pytest.raises(ValueError, match="CCD file"):
        read_ccd(table.with_name("acd96_h.dat"))
    table.write_text(table.read_text().replace("1 3 3 1 1", "2 3 3 1 2"))
    with pytest.raises(ValueError, match="Z=1"):
        read_ccd(table)


def test_ccd_kinetic_threshold(table):
    ccd = read_ccd(table)

    @jax.jit
    def sample(rate, te):
        return kinetic_charge_exchange(
            velocity=jnp.array([3e4, 0.0, 4e4]),
            flow=jnp.zeros(3),
            magnetic_field=jnp.array([0.0, 0.0, 1.0]),
            uniforms=jnp.array([0.5, 0.35, 0.12, 0.61, 0.73]),
            weight=2.0e13,
            mass=2.0,
            ccd=rate(1e19, te),
            dt=1e-6,
            raw_density=1e19,
            raw_te_ev=te,
        )

    hot, cold = sample(ccd, 10.0), sample(ccd, 100.0)
    np.testing.assert_allclose(hot.probability, -np.expm1(-(10**0.25)), rtol=5e-14)
    assert hot.exchanged and hot.energy != 0
    assert not cold.exchanged and cold.energy == 0


def test_ccd_upstream(pytestconfig, tmp_path, table):
    root = pytestconfig.getoption("--jorek-src")
    if root is None:
        pytest.skip("pass --jorek-src for live OPEN-ADAS comparison")
    root = root.resolve()
    (tmp_path / "version.h").touch()
    subprocess.run(
        [
            "gfortran",
            "-cpp",
            "-O2",
            "-fdefault-real-8",
            "-fdefault-double-8",
            "-ffree-line-length-none",
            "-I.",
            root / "models/constants.f90",
            root / "grids/grid_utils/spline.f90",
            root / "tools/mod_interp_splinear.f90",
            root / "tools/mod_openadas.f90",
            Path(__file__).parent / "fortran/ccd.f90",
            "-o",
            "probe",
        ],
        cwd=tmp_path,
        check=True,
    )
    # The upstream loader also requires ACD and SCD. Only CCD is queried.
    for name in ("acd96_h.dat", "scd96_h.dat"):
        shutil.copyfile(table, tmp_path / name)
    rng = np.random.default_rng(600)
    n, t = 10 ** rng.uniform([[13], [-1.5]], [[22], [4.5]], size=(2, 512))
    inputs = io.StringIO()
    np.savetxt(inputs, np.column_stack([n, t]))
    paths = [table]
    if location := os.getenv("JOREX_CCD_DIR"):
        paths.append(Path(location) / table.name)
    for path in paths:
        if path != table:
            shutil.copyfile(path, table)
        subprocess.run(
            [tmp_path / "probe"], cwd=tmp_path, check=True, input=inputs.getvalue(), text=True
        )
        ref, dn, dt = np.loadtxt(tmp_path / "rates.txt").T
        evaluate = jax.value_and_grad(read_ccd(table), argnums=(0, 1))
        rate, (grad_n, grad_t) = jax.jit(jax.vmap(evaluate))(n, t)
        np.testing.assert_allclose(rate, ref, rtol=2e-13)
        # Compare dimensionless sensitivities even where a slope vanishes.
        np.testing.assert_allclose(grad_n * n / rate, dn * n / ref, atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(grad_t * t / rate, dt * t / ref, atol=1e-13, rtol=1e-12)
