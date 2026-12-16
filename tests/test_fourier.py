import jax
import numpy as np
import pytest

from jorex.core.fourier import cardinal_sum, combine


def test_batched_fourier_projection():
    # Integer data and the four cardinal angles make direct quadrature exact.
    rng = np.random.default_rng(199)
    p, n, k, kn = rng.integers(-9, 10, size=(4, 2, 4, 96, 96)).astype(np.float64)
    rp, rk = rng.integers(-9, 10, size=(2, 2, 4, 96)).astype(np.float64)
    h = np.array([[1, 1, 0], [1, 0, 1], [1, -1, 0], [1, 0, -1]])
    dh = np.column_stack((np.zeros(4), -h[:, 2], h[:, 1]))
    expected = sum(
        np.einsum("bpij,pr,pc->birjc", a, test, trial)
        for a, test, trial in ((p, h, h), (n, h, dh), (k, dh, h), (kn, dh, dh))
    )
    force = np.einsum("bpi,pr->bir", rp, h) + np.einsum("bpi,pr->bir", rk, dh)
    args = (p, n, k, kn, rp, rk)
    for matrix, rhs in (
        jax.jit(jax.vmap(combine))(*args),
        jax.jit(jax.vmap(cardinal_sum))(*args),
        combine(*args, xp=np),
    ):
        np.testing.assert_array_equal(matrix, expected.reshape(2, 288, 288), strict=True)
        np.testing.assert_array_equal(rhs, force.reshape(2, 288), strict=True)


def test_cardinal_quarter_turn():
    # Exercise cancellation over a wide dynamic range. Cyclically shifting
    # the sample planes must exactly permute and sign-flip the two axes.
    rng = np.random.default_rng(710)

    def sample(shape):
        return np.ldexp(rng.standard_normal(shape), rng.integers(-60, 60, size=shape))

    terms = (*sample((4, 4, 128, 128)), *sample((2, 4, 128)))
    project = jax.jit(cardinal_sum)
    matrix, rhs = map(np.asarray, project(*terms))
    rotated, load = project(*(np.roll(term, -1, axis=0) for term in terms))
    index = np.arange(384).reshape(-1, 3)[:, [0, 2, 1]].ravel()
    signs = np.tile([1, 1, -1], 128)
    np.testing.assert_array_equal(rotated, matrix[np.ix_(index, index)] * np.outer(signs, signs))
    np.testing.assert_array_equal(load, rhs[index] * signs)


def test_zero_mode_overlap_rounding():
    # Fortran first adds and then subtracts large auxiliary sine terms
    # in the overlapping cosine column. Algebraic cancellation gives 1 instead.
    p, n, k, kn = np.zeros((4, 4, 96, 96))
    rp, rk = np.zeros((2, 4, 96))
    p[0, 0, 0] = 1
    n[0, 0, 0] = 2.0**56
    n[1, 1, 0] = -1
    k[1, 1, 0], k[3, 1, 0] = -(2.0**56), 2.0**56
    matrix, _ = jax.jit(combine)(p, n, k, kn, rp, rk)
    assert matrix[1, 1] == 0  # cosine/cosine
    assert matrix[5, 1] == 0  # sine/cosine


def test_kink_second_derivative_projection():
    rng = np.random.default_rng(710)
    nn = rng.integers(-8, 9, size=(4, 128, 128)).astype(np.float64)
    zeros, rhs = np.zeros_like(nn), np.zeros((4, 128))
    h = np.array([[1, 1, 0], [1, 0, 1], [1, -1, 0], [1, 0, -1]])
    ddh = h * np.array([0, -1, -1])
    expected = np.einsum("pij,pr,pc->irjc", nn, h, ddh)
    matrix, _ = jax.jit(combine)(zeros, zeros, zeros, zeros, rhs, rhs, nn)
    np.testing.assert_array_equal(matrix, expected.reshape(384, 384), strict=True)


def test_fourier_fortran_bits(pytestconfig):
    restart = pytestconfig.getoption("--restart")
    if restart is None or not (restart.parent / "element199.npz").is_file():
        pytest.skip("requires the intermediate plane capture element199.npz beside --restart")
    with np.load(restart.parent / "element199.npz", allow_pickle=False) as ref:
        names = ("ELM_p", "ELM_n", "ELM_k", "ELM_kn", "RHS_p", "RHS_k")
        matrix, rhs = jax.jit(combine)(*(ref[name] for name in names))
        for key, result in (("ELM", matrix), ("RHS", rhs)):
            np.testing.assert_array_equal(
                np.asarray(result).view(np.uint64), ref[key].view(np.uint64), strict=True
            )
