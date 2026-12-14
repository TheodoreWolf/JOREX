"""Four-plane Fourier assembly for JOREK's three-slot, single-period models."""

import jax.numpy as jnp


def _radix4(planes):
    """Return Re F0, Re F1, Im F1, Re F2 of the unnormalized forward DFT."""
    a, b, c, d = planes
    even = a + c
    odd = b + d
    return even + odd, a - c, d - b, even - odd


def cardinal_sum(p, n, k, kn, rp, rk):
    """Direct projection of a single element at 0, π/2, π and 3π/2.

    At each node only one of cos(phi) and sin(phi) is nonzero. Pairing
    opposite planes first treats the two axes identically, even for a
    perturbation small enough to be lost in a sum with the mean. The four
    inputs are the plain, trial-phi, test-phi and mixed products.
    """
    even, odd = p[0] + p[2], p[1] + p[3]
    cosine, sine = p[0] - p[2], p[1] - p[3]
    zz = even + odd
    zc, zs = cosine - (n[1] - n[3]), sine + (n[0] - n[2])
    cz, sz = cosine - (k[1] - k[3]), sine + (k[0] - k[2])
    cc, ss = even + (kn[1] + kn[3]), odd + (kn[0] + kn[2])
    cs = (n[0] + n[2]) - (k[1] + k[3])
    sc = (k[0] + k[2]) - (n[1] + n[3])
    size = p.shape[-1]
    blocks = jnp.stack((zz, zc, zs, cz, cc, cs, sz, sc, ss), axis=-1)
    matrix = blocks.reshape(size, size, 3, 3).swapaxes(1, 2).reshape(3 * size, 3 * size)
    mean = (rp[0] + rp[2]) + (rp[1] + rp[3])
    cosine = (rp[0] - rp[2]) - (rk[1] - rk[3])
    sine = (rp[1] - rp[3]) + (rk[0] - rk[2])
    return matrix, jnp.stack((mean, cosine, sine), axis=-1).ravel()


def combine(p, n, k, kn, rp, rk, nn=None, *, xp=jnp):
    """Combine plane integrals in the order of model199/mod_elt_matrix_fft.f90.

    The four (..., 4, size, size) matrices multiply undifferentiated, trial-phi,
    test-phi and doubly differentiated basis products, respectively. The two
    (..., 4, size) RHS arrays use the test basis and its phi derivative. Each
    output DOF carries (constant, cosine, sine) as its fastest varying index.
    An optional nn matrix multiplies the second phi derivative of the trial.
    Use the default JAX backend for jit/vmap or pass xp=numpy for CPU diagnostics.
    """
    batch = p.shape[:-3]
    size = p.shape[-1]
    if size not in (96, 128):
        raise ValueError("Expected 16 basis functions and 6 or 8 fields")
    if any(a.shape != (*batch, 4, size, size) for a in (p, n, k, kn)):
        raise ValueError("Expected four plane matrices shaped (..., 4, size, size)")
    if any(a.shape != (*batch, 4, size) for a in (rp, rk)):
        raise ValueError("Expected two plane vectors shaped (..., 4, size)")
    if any(a.dtype != xp.float64 for a in (p, n, k, kn, rp, rk)):
        raise TypeError("Fourier assembly requires float64 plane integrals")

    def transform(a):
        return _radix4(xp.moveaxis(a, len(batch), 0))

    p0, pc, pi, p2 = transform(p)
    n0, nc, ni, n2 = transform(n)
    k0, kc, ki, k2 = transform(k)
    kn0, _, _, kn2 = transform(kn)

    # Sum and difference frequencies for each pair of real harmonics.
    # The zero-mode sine slot overlaps the cosine slot in the Fortran loops.
    # In cc and sc, keep the resulting add/subtract pairs: removing them
    # changes rounding when a small existing entry meets a large contribution.
    zz = p0 + p0
    zc = pc + pc + ni + ni
    zs = -pi - pi + nc + nc
    cz = pc + pc + ki + ki
    cc = p2 + p0 + nc - nc + kc - kc - kn2 + kn0
    cs = n2 + n0 + k2 - k0
    sz = -pi - pi + kc + kc
    sc = n2 - n0 - ki + ki + k2 + k0
    ss = -p2 + p0 + kn2 + kn0
    if nn is not None:
        if nn.shape != p.shape or nn.dtype != xp.float64:
            raise ValueError("Expected an FP64 second-derivative plane matrix matching p")
        # Only the two n=1 trial harmonics survive differentiation twice.
        # Accumulate the two frequencies separately, including the overlap
        # of the constant sine slot with the first cosine slot.
        a0, ac, ai, a2 = transform(nn)
        zc, zs = zc - ac - ac, zs + ai + ai
        cc, ss = cc + ai - ai - a2 - a0, ss + a2 - a0
        cs = cs + ac - ac
    pairs = xp.stack((zz, zc, zs, cz, cc, cs, sz, sc, ss), axis=-1)
    pairs = pairs.reshape(*batch, size, size, 3, 3).swapaxes(-3, -2)
    matrix = 0.5 * pairs.reshape(*batch, 3 * size, 3 * size)

    r0, rc, ri, _ = transform(rp)
    _, dc, di, _ = transform(rk)
    rhs = xp.stack((r0, rc + di, -ri + dc), axis=-1)
    return matrix, rhs.reshape(*batch, 3 * size)
