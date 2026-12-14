"""Error-free transformations on normal-range FP64 inputs."""

import jax

# Preserve the intermediate binary64 roundings in Dekker's product and TwoSum.
# A contraction or reassociation can erase the rounding error we need to keep.
_rounded = jax.lax.optimization_barrier


def _split(x):
    c = _rounded((2**27 + 1.0) * x)
    hi = c - _rounded(c - x)
    return hi, x - hi


def two_product(x, y):
    """A double precision product and its rounding error for normal-range inputs."""
    p = _rounded(x * y)
    a, b = _split(x)
    c, d = _split(y)
    remainder = _rounded(a * c) - p
    remainder += _rounded(a * d)
    remainder += _rounded(b * c)
    return p, remainder + _rounded(b * d)


def two_sum(x, y):
    """Return the rounded sum and the error without assuming an operand order."""
    hi = _rounded(x + y)
    v = _rounded(hi - x)
    return hi, (x - (hi - v)) + (y - v)
