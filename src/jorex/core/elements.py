"""Cubic and quintic Bézier and real Fourier bases in JOREK's nodal convention."""

from operator import index

import jax
import jax.numpy as jnp

from .fourier import physical_modes


def gauss4() -> tuple[jax.Array, jax.Array]:
    """Return JOREK's four Gauss nodes and weights on [0, 1]."""
    # Keep the rounded binary64 inputs from elements/gauss.f90 for parity.
    points = jnp.array(
        [0.0694318442029735, 0.3300094782075720, 0.6699905217924280, 0.9305681557970265],
        dtype=jnp.float64,
    )
    weights = jnp.array(
        [0.173927422568727, 0.326072577431273, 0.326072577431273, 0.173927422568727],
        dtype=jnp.float64,
    )
    return points, weights


def gauss8() -> tuple[jax.Array, jax.Array]:
    """Return the eight-point rule from elements/gauss.f90 on [0, 1]."""
    x = [0.019855071751232, 0.101666761293187, 0.237233795041836, 0.408282678752176]
    w = [0.050614268145188, 0.111190517226687, 0.156853322938944, 0.181341891689181]
    return jnp.array(
        x + [0.591717321247825, 0.762766204958165, 0.898333238706813, 0.980144928248768]
    ), jnp.array(w + w[::-1])


def _cubic_line(x: float | jax.Array) -> jax.Array:
    """Tabulate [derivative order, endpoint, nodal value or control offset]."""
    x = jnp.asarray(x, dtype=jnp.float64)
    if x.ndim:
        raise ValueError("s and t must be scalars. Use vmap for multiple points.")
    y = 1 - x
    return jnp.array(
        [
            [[y**2 * (1 + 2 * x), 3 * y**2 * x], [x**2 * (3 - 2 * x), 3 * x**2 * y]],
            [[-6 * x * y, 3 * y * (1 - 3 * x)], [6 * x * y, 3 * x * (2 - 3 * x)]],
            [[6 * (2 * x - 1), 6 * (3 * x - 2)], [6 * (1 - 2 * x), 6 * (1 - 3 * x)]],
        ]
    )


def cubic_basis(s: float | jax.Array, t: float | jax.Array) -> jax.Array:
    """Evaluate the cubic basis at one point on the reference square.

    The (6, 4, 4) axes are (H, H_s, H_t, H_st, H_ss, H_tt), vertices
    (0,0), (1,0), (1,1), (0,1), then nodal coefficients (p0, u, v, w).
    Apply jax.vmap(cubic_basis) to evaluate paired vectors of s and t.
    """
    # Each derivative selects one order on each line at all four vertices.
    ds = jnp.array([0, 1, 0, 1, 2, 0])[:, None]
    dt = jnp.array([0, 0, 1, 1, 0, 2])[:, None]
    a = _cubic_line(s)[ds, jnp.array([0, 1, 1, 0])]
    b = _cubic_line(t)[dt, jnp.array([0, 0, 1, 1])]
    # The s coefficient varies fastest within each vertex.
    return (b[..., :, None] * a[..., None, :]).reshape(6, 4, 4)


# (s, t) derivative orders, in mod_node_indices.f90 order.
_QUINTIC = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2))


def _quintic_line(x):
    """Value, inward first difference and second difference at each end."""
    x = jnp.asarray(x, dtype=jnp.float64)
    if x.ndim:
        raise ValueError("s and t must be scalars. Use vmap for multiple points.")
    u = jnp.stack((x, 1 - x))
    v = u[::-1]
    # B0+B1+B2, B1+2*B2, B2 in the degree-five Bernstein basis.
    h = jnp.stack((v**3 * (1 + 3 * u + 6 * u**2), 5 * u * v**3 * (1 + 3 * u), 10 * u**2 * v**3))
    d = jnp.stack(
        (-30 * u**2 * v**2, 5 * v**2 * (1 + 2 * u - 15 * u**2), 10 * u * v**2 * (2 - 5 * u))
    )
    dd = jnp.stack(
        (60 * u * v * (u - v), 60 * u * v * (5 * u - 3), 20 * v * (1 - 8 * u + 10 * u**2))
    )
    return jnp.stack((h, d * jnp.array([1, -1]), dd)).swapaxes(1, 2)


def _quintic_jets(s, t):
    ds, dt = jnp.array(_QUINTIC).T
    a = _quintic_line(s)[ds[:, None], jnp.array([0, 1, 1, 0])]
    b = _quintic_line(t)[dt[:, None], jnp.array([0, 0, 1, 1])]
    return a[..., ds] * b[..., dt]


def quintic_basis(s: float | jax.Array, t: float | jax.Array) -> jax.Array:
    """Six rows as in cubic_basis, with nine coefficients per vertex.

    The additional columns are ss, tt, sst, stt and sstt. Divide inward
    derivatives by 5 for each first order and 20 for each second order.
    """
    return _quintic_jets(s, t)[:6]


def fourier_basis(
    phi: float | jax.Array,
    n_tor: int,
    n_period: int = 1,
    *,
    coordinates: bool = False,
    modes: tuple[int, ...] | None = None,
) -> jax.Array:
    """Return values and first and second phi derivatives, shape (3, n_tor).

    Columns are 1, cos(k phi), sin(k phi), ... for the specified physical modes
    (including zero), or successive multiples of n_period by default.
    For mesh coordinates pass n_coord_tor, n_coord_period and coordinates=True
    to negate the sine columns. Keep n_tor static under jit. For multiple
    planes use e.g. jax.vmap(lambda phi: fourier_basis(phi, 3))(angles).
    """
    n_tor = index(n_tor)
    if n_tor < 1 or n_tor % 2 == 0:
        raise ValueError("n_tor must be a positive odd integer")
    phi = jnp.asarray(phi, dtype=jnp.float64)
    if phi.ndim:
        raise ValueError("phi must be a scalar. Use vmap for multiple planes.")
    k = jnp.arange(1, n_tor // 2 + 1, dtype=jnp.float64) * n_period
    if modes is not None:
        k = jnp.asarray(physical_modes(n_tor, n_period, modes)[1:], dtype=jnp.float64)
    angle = k * phi
    c, s = jnp.cos(angle), jnp.sin(angle)
    cosine = jnp.stack((c, -k * s, -(k**2) * c))
    sine = jnp.stack((s, k * c, -(k**2) * s)) * jnp.where(coordinates, -1.0, 1.0)
    pairs = jnp.stack((cosine, sine), axis=-1).reshape(3, n_tor - 1)
    constant = jnp.array([[1.0], [0.0], [0.0]], dtype=jnp.float64)
    return jnp.concatenate((constant, pairs), axis=1)
