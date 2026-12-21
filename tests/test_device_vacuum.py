"""Static device vacuum checks against independent pinned Fortran fields."""

import numpy as np
import pytest

from jorex.physics.pf_coils import pf_response, read_pf_coils
from tools.capture_device_vacuum import CASES, capture, compile_probe
from tools.device_vacuum import DATA, check_exterior, check_fields


@pytest.mark.parametrize("device,shape", [("nstx", (74, 9)), ("aug", (36, 13)), ("iter", (64, 12))])
def test_pf_fields(device, shape):
    with np.load(DATA / f"{device}.npz") as data:
        assert data["unit"].shape == (shape[0], 3, shape[1])
        check_fields(data)


def test_iter_vacuum_response():
    with np.load(DATA / "iter.npz") as data:
        base, driven, reverse = data["currents"]
        delta = np.zeros(len(base))
        delta[[0, 5]] = [-30000, 30000]
        np.testing.assert_array_equal(driven - base, delta)
        np.testing.assert_array_equal(reverse - base, -delta)
        # The small perturbation must remain visible against the steady field.
        br = data["combined"][:, :, 1]
        assert (br[1] - br[0]).min() < -1.5e-3
        assert (br[1] < br[0]).all() and (br[0] < br[2]).all()
        check_exterior(data)


def test_pf_filament_geometry(tmp_path):
    path = tmp_path / "coils"
    path.write_text(
        'ncoils\n2\nnfila name nturns\n2 "PF 1" 4D0\n1 CS 3\n'
        "---\ncoil 1\n---\n1 0 1.5d0\n2 0 2.4\n---\ncoil 2\n---\n1 1 3\n"
    )
    coils = read_pf_coils(path)
    assert list(coils) == ["PF 1", "CS"]
    np.testing.assert_array_equal(coils["PF 1"][:, 2], [0.375, 0.6])
    with pytest.raises(ValueError, match="singular"):
        pf_response([[1, 1]], coils)
    with pytest.raises(ValueError, match="positive radius"):
        pf_response([[0, 0]], coils)
    with pytest.raises(ValueError, match="order"):
        pf_response([[1, 2]], coils, order=1)


def test_device_probe_upstream(pytestconfig, tmp_path):
    root = pytestconfig.getoption("--jorek-src")
    if root is None:
        pytest.skip("pass --jorek-src to regenerate the device vacuum references")
    root = root.resolve()
    probe = compile_probe(root, tmp_path)
    for device, (case, coil_file) in CASES.items():
        live = capture(probe, root / "reg_tests/testcases" / case, coil_file)
        with np.load(DATA / f"{device}.npz") as saved:
            assert live.keys() == set(saved.files)
            for key, values in live.items():
                if key in {"unit", "combined", "ring", "loads"}:
                    np.testing.assert_allclose(
                        values, saved[key], rtol=1e-11, atol=1e-13 * abs(saved[key]).max()
                    )
                else:
                    np.testing.assert_array_equal(values, saved[key])
