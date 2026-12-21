"""Live parity checks against JOREK's cubic, non-FFT model 199 element."""

import subprocess
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from parity import compare_blocks

from jorex.core.elements import cubic_basis, fourier_basis, gauss4
from jorex.core.interpolation import interpolate
from jorex.core.restart import load_restart


@pytest.fixture(scope="session")
def fortran_probe(pytestconfig, tmp_path_factory):
    src = pytestconfig.getoption("--jorek-src")
    if src is None:
        pytest.skip("pass --jorek-src to compile and run the reference element")
    build = Path(__file__).parent / "fortran" / "build.sh"
    work = tmp_path_factory.mktemp("fortran")
    # The cubic build warns about the inactive quintic branch. Show compiler
    # output only on failure. A missing compiler is an error in this mode.
    result = subprocess.run(
        ["bash", build, src.resolve()], cwd=work, capture_output=True, text=True, check=False
    )
    if result.returncode:
        pytest.fail(result.stdout + result.stderr, pytrace=False)
    return work / "probe"


def _reference(probe, work, element, *options):
    values, deltas, x, size, params = element
    with (work / "element.bin").open("wb") as stream:
        np.asarray(params, dtype=np.float64).tofile(stream)
        size.ravel(order="F").tofile(stream)
        for vertex in range(4):
            for array in (x, values, deltas):
                array[vertex].ravel(order="F").tofile(stream)
    subprocess.run([probe, *options], cwd=work, check=True)
    with (work / "reference.bin").open("rb") as stream:

        def read(*shape):
            data = np.fromfile(stream, dtype=np.float64, count=prod(shape))
            return data.reshape(shape, order="F")

        # The first index in a Fortran stream varies fastest. Permute each
        # record into the JAX axis order before making any comparisons.
        reference = {
            "nodes": read(4),
            "weights": read(4),
            "fourier": read(3, 4, 3).transpose(1, 2, 0),  # plane, derivative, mode
            "basis": read(4, 4, 6, 7, 7).transpose(4, 3, 2, 0, 1),  # s, t, deriv, vertex, degree
            "fields": read(4, 6, 4, 4, 7).transpose(2, 3, 0, 4, 1),  # s, t, plane, deriv, field
            "rhs": read(288),
            "matrix": read(288, 288),
        }
        assert not stream.read(1), "unexpected extra output from probe.f90"
    return reference


@pytest.fixture(scope="module")
def reference(fortran_probe, tmp_path_factory, synthetic_element):
    return _reference(fortran_probe, tmp_path_factory.mktemp("synthetic"), synthetic_element)


def _compare(label, actual, expected, k):
    """Compare every entry in FP64, with a unit floor for values near zero."""
    actual = np.asarray(actual)
    assert actual.shape == expected.shape, label
    assert actual.dtype == expected.dtype == np.float64, label
    assert np.isfinite(actual).all() and np.isfinite(expected).all(), label
    err = np.abs(actual - expected)
    scaled = err / (np.finfo(np.float64).eps * (1 + np.abs(expected)))
    worst = tuple(int(i) for i in np.unravel_index(scaled.argmax(), scaled.shape))
    report = f"{label}: max_abs={err.max():.6e}, max_scaled={scaled.max():.3f} at {worst}"
    print(report)
    assert scaled.max() <= k, f"{report}, JAX={actual[worst]}, Fortran={expected[worst]}"


def _basis_grid(q):
    return jax.vmap(jax.vmap(cubic_basis, (None, 0)), (0, None))(q, q)


def _fourier_grid():
    return jax.vmap(lambda phi: fourier_basis(phi, 3))(jnp.arange(4) * (jnp.pi / 2))


def test_quadrature_and_bases(reference):
    points, weights = gauss4()
    _compare("nodes", points, reference["nodes"], k=0)
    _compare("weights", weights, reference["weights"], k=0)
    q = jnp.concatenate((jnp.array([0.0]), points, jnp.array([0.5, 1.0])))
    _compare("cubic basis", jax.jit(_basis_grid)(q), reference["basis"], k=8)
    _compare("Fourier basis", _fourier_grid(), reference["fourier"], k=8)


@jax.jit
def _plane_fields(values, size):
    points, _ = gauss4()
    basis = _basis_grid(points)
    modes = jax.vmap(jax.vmap(lambda b: interpolate(values, size, b)))(basis)
    fourier = _fourier_grid()
    fields = jnp.einsum("stdhf,ph->stpdf", modes, fourier[:, 0])
    phi = jnp.einsum("sthf,ph->stpf", modes[:, :, 0], fourier[:, 1])
    # probe.f90 writes g, s, t, phi, st, ss, tt, in that order.
    return jnp.concatenate((fields[:, :, :, :3], phi[..., None, :], fields[:, :, :, 3:]), axis=3)


def test_interpolated_fields(reference, synthetic_element):
    values, _, _, size, _ = synthetic_element
    _compare("plane fields", _plane_fields(values, size), reference["fields"], k=16)


def _compare_system(element, reference, *, restart=False):
    from jorex.models.model199 import element_system

    matrix, rhs = jax.jit(element_system)(*element)
    # Each entry includes contributions from 4 x 4 Gauss points and 4 planes.
    _compare("RHS", rhs, reference["rhs"], k=64)
    if restart:
        compare_blocks("restart matrix", matrix, reference["matrix"], k=512)
    else:
        _compare("matrix", matrix, reference["matrix"], k=64)


def test_element_system(reference, synthetic_element):
    _compare_system(synthetic_element, reference)


def test_xpoint_transport(fortran_probe, tmp_path, synthetic_element, reference):
    """Activate the two replacements on different subsets of one element."""
    from jorex import HeatCutoffs, ReducedMHD, TransportCutoffs
    from jorex.models.model199 import reduced_element_system

    expected = _reference(fortran_probe, tmp_path, synthetic_element, "xpoint")
    masks = np.abs(expected["fields"][..., 0, 4:6]) < [1.1, 0.8]
    assert np.all(masks.any(axis=(0, 1, 2))) and np.all((~masks).any(axis=(0, 1, 2)))
    assert np.any(masks[..., 0] != masks[..., 1])
    for key in ("matrix", "rhs"):
        assert np.linalg.norm(expected[key] - reference[key]) > 1e-6
    *inputs, params = synthetic_element
    options = params._asdict()
    dt, prev = options.pop("dt"), options.pop("dt_prev")
    physics = ReducedMHD(
        **options,
        keep_current=False,
        eta_t_dependent=False,
        visco_t_dependent=False,
        cutoffs=TransportCutoffs(density=(1.1, 0.17), heat=HeatCutoffs(perpendicular=(0.8, 0.13))),
    )
    matrix, rhs = jax.jit(reduced_element_system)(*inputs, 0.0, 1.0, dt, prev, physics)
    _compare("X-point RHS", rhs, expected["rhs"], k=64)
    _compare("X-point matrix", matrix, expected["matrix"], k=64)


def test_restart_element(fortran_probe, tmp_path, pytestconfig, synthetic_element):
    path = pytestconfig.getoption("--restart")
    if path is None:
        pytest.skip("pass --restart to replay a real mesh element")
    state = load_restart(path)
    assert (state.n_tor, state.n_period, state.n_plane) == (3, 1, 4)
    e = len(state.vertex) // 2
    ids = state.vertex[e]
    # Use the restart's geometry and state with the same fixed transport
    # coefficients on both sides. This does not replay the whole step.
    element = (
        state.values[ids],
        state.deltas[ids],
        state.x[ids],
        state.size[e],
        synthetic_element[-1],
    )
    expected = _reference(fortran_probe, tmp_path, element)
    _compare(
        "restart plane fields", _plane_fields(element[0], element[3]), expected["fields"], k=16
    )
    _compare_system(element, expected, restart=True)
