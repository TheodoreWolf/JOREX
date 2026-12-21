import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

from jorex.core.elements import gauss8, quintic_basis
from jorex.core.interpolation import interpolate


def test_quintic_reproduction_and_gauss8():
    points, weights = gauss8()
    powers = np.arange(16)
    np.testing.assert_allclose(
        weights @ points[:, None] ** powers, 1 / (1 + powers), rtol=0, atol=3e-15
    )
    # s**5 t**4 only has nonzero data at (1,1). The inward derivative
    # signs alternate, including for the two third-order coefficients.
    data = np.zeros((4, 1, 9, 1))
    data[2, 0, :, 0] = [1, -1, -0.8, 0.8, 1, 0.6, -0.8, -0.6, 0.6]
    s, t = np.repeat(points, 8), np.tile(points, 8)
    actual = jax.jit(
        jax.vmap(lambda u, v: interpolate(data, np.ones((4, 9)), quintic_basis(u, v)))
    )(s, t)
    expected = np.column_stack(
        (
            s**5 * t**4,
            5 * s**4 * t**4,
            4 * s**5 * t**3,
            20 * s**4 * t**3,
            20 * s**3 * t**4,
            12 * s**5 * t**2,
        )
    )
    np.testing.assert_allclose(actual[:, :, 0, 0], expected, atol=3e-14, rtol=3e-14)
    with pytest.raises(ValueError, match="vmap"):
        quintic_basis(points, 0.3)


def test_quintic_upstream(pytestconfig, tmp_path):
    root = pytestconfig.getoption("--jorek-src")
    if root is None:
        pytest.skip("pass --jorek-src for live quintic basis comparison")
    src = root.resolve() / "elements"
    probe = Path(__file__).parent / "fortran" / "quintic.f90"
    subprocess.run(
        [
            "gfortran",
            "-cpp",
            "-DGAUSS_ORDER=8",
            "-ffree-line-length-none",
            "-I",
            src,
            src / "gauss.f90",
            probe,
            "-o",
            "probe",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([tmp_path / "probe"], cwd=tmp_path, check=True)
    reference = np.fromfile(tmp_path / "quintic.bin", dtype=np.float64)
    x, w = gauss8()
    np.testing.assert_array_equal(np.r_[x, w], reference[:16])
    actual = jax.vmap(quintic_basis)(np.repeat(x, 8), np.tile(x, 8))
    expected = reference[16:].reshape(64, 6, 9, 4).swapaxes(-1, -2)
    np.testing.assert_allclose(actual, expected, atol=3e-14, rtol=3e-14)
