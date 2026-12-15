"""Numerical checks for integrated element quantities."""

import numpy as np


def compare_blocks(label, actual, expected, k):
    """Bound every entry by k eps times the peak magnitude in its field block.

    A block groups all degrees and Fourier components of one equation and
    (for a matrix) one trial field. Individual harmonics can be tiny differences
    of large plane contributions. Blocks that vanish must remain exactly zero.
    """
    actual = np.asarray(actual)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    n_tor = actual.shape[0] // (16 * 6)
    shape = (16, 6, n_tor) * actual.ndim
    axes = tuple(i for i in range(len(shape)) if i % 3 != 1)
    peak = np.abs(expected.reshape(shape)).max(axis=axes)
    error = np.abs(actual - expected)
    worst = error.reshape(shape).max(axis=axes)
    nonzero = peak > 0
    assert np.all(worst[~nonzero] == 0), f"{label}: nonzero entry in empty block"
    relative = np.divide(worst, peak, out=np.zeros_like(worst), where=nonzero)
    block = tuple(int(i) for i in np.unravel_index(relative.argmax(), relative.shape))
    report = (
        f"{label}: max_abs={error.max():.6e}, worst_block={block}, "
        f"max_block_relative={relative.max():.6e}"
    )
    print(report)
    assert np.all(relative <= k * np.finfo(np.float64).eps), report
