"""Error-free transformations on normal-range FP64 inputs."""

import jax


# Preserve the intermediate binary64 roundings in Dekker's product and TwoSum.
# A contraction or reassociation can erase the rounding error we need to keep.
def rounded(value):
    """Preserve a binary64 rounding before a cancellation or dot-product sum.

    In particular, fusing only one side of a determinant or Maxwell stress
    can leak a large equilibrium term into a small perturbation on CPU.
    """
    return jax.lax.optimization_barrier(value)


def determinant(a, b, c, d):
    """Form a*d - b*c with symmetric rounding on both diagonals."""
    return rounded(a * d) - rounded(b * c)


def _split(x):
    c = rounded((2**27 + 1.0) * x)
    hi = c - rounded(c - x)
    return hi, x - hi


def two_product(x, y):
    """A double precision product and its rounding error for normal-range inputs."""
    p = rounded(x * y)
    a, b = _split(x)
    c, d = _split(y)
    remainder = rounded(a * c) - p
    remainder += rounded(a * d)
    remainder += rounded(b * c)
    return p, remainder + rounded(b * d)


def two_sum(x, y):
    """Return the rounded sum and the error without assuming an operand order."""
    hi = rounded(x + y)
    v = rounded(hi - x)
    return hi, (x - (hi - v)) + (y - v)
