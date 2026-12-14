"""Source-ordered quadrature for the fixed tear_circ_199 restart.

The implicit solve is sensitive to the order of sums and products. Keep the
plane contributions separate until the four-point transform, as in JOREK's
models/model199/mod_elt_matrix_fft.f90. The independent direct formulation
in model199.py supports general time and transport parameters.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .elements import gauss4
from .fourier import combine


def plane_integrals(inputs, *, xp=jnp):
    """Evaluate one element. Axes are Gauss point, plane, test DOF, trial DOF."""
    f = inputs

    def point(name):
        return f[name].reshape(16, -1, 1, 1)

    def field(name):
        return xp.moveaxis(f[name], -1, 0)[..., None, None]

    def separate(value):
        # An FP64 product must be rounded before adding the next term.
        return jax.lax.optimization_barrier(value) if xp is jnp else value

    def dot(a, b, c, d):
        return separate(a * b) + separate(c * d)

    def cross(a, b, c, d):
        return separate(a * b) - separate(c * d)

    r = point("x_g")
    rs, rt, zs, zt = map(point, ("x_s", "x_t", "y_s", "y_t"))
    jac = point("xjac")
    source = point("current_source")
    eta, mu, deta, dmu = map(point, ("eta_T", "visco_T", "deta_dT", "dvisco_dT"))
    size = f["size"].reshape(1, 1, 16, 1)
    h, hs, ht = (f[name].reshape(16, 1, 16, 1) for name in ("H", "H_s", "H_t"))
    v, vs, vt = h * size, hs * size, ht * size
    dx = cross(zt, hs, zs, ht)
    dy = cross(rs, ht, rt, hs)
    vx, vy = dx * size / jac, dy * size / jac

    # The trial basis divides before multiplying by the coefficient scale.
    def trial(a):
        return a.swapaxes(-1, -2)

    t, ts, tt = map(trial, (v, vs, vt))
    tx, ty = trial(dx / jac * size), trial(dy / jac * size)
    _, _, j, w, rho, temp = field("eq_g")
    rho, temp = xp.abs(rho), xp.abs(temp)
    ds, dt, dp = map(field, ("eq_s", "eq_t", "eq_p"))
    gx = cross(zt, ds, zs, dt) / jac
    gy = cross(rs, dt, rt, ds) / jac
    px, ux, _, wx, rx, cx = gx
    py, uy, _, wy, ry, cy = gy
    ps, us, js, _, dens_s, temp_s = ds
    pt, ut, jt, _, dens_t, temp_t = dt
    _, up, jp, _, dens_p, temp_p = dp

    r2 = r * r
    rho_hat = r2 * rho
    rx_hat = dot(2 * r, rho, r2, rx)
    ry_hat = r2 * ry
    speed2 = r2 * dot(ux, ux, uy, uy)
    pressure_s = dot(dens_s, temp, rho, temp_s)
    pressure_t = dot(dens_t, temp, rho, temp_t)
    f0 = 10.0
    step = inputs.get("tstep", 3000.0)
    implicit = 0.5 * step
    bb = separate((100.0 + separate(px * px) + separate(py * py)) / r2)
    dv = cross(vx, py, vy, px) / r
    dv_k = separate(f0 / r * v) / r
    dt_b = cross(tx, py, ty, px) / r
    dt_n = separate(f0 / r * t) / r
    ddv = cross(vx, ty, vy, tx) / r
    dbb = 2 * dot(tx, px, ty, py) / r2
    grad_product = dot(vx, tx, vy, ty)
    grad_w = dot(vx, wx, vy, wy)
    advect = cross(vs, ut, vt, us)
    rotate = cross(vx, ry_hat, vy, rx_hat)

    # Induction, momentum and the two algebraic constraints.
    rhs = [
        separate(v * eta * (j - source) / r * jac * step)
        + separate(v * cross(ps, ut, pt, us) * step)
        - separate(v * f0 / r * up * jac * step),
        -separate(0.5 * speed2 * rotate * jac * step)
        - separate(rho_hat * r2 * w * advect * step)
        + separate(v * cross(ps, jt, pt, js) * step)
        - separate(mu * r * grad_w * jac * step)
        - separate(v * f0 / r * jp * jac * step)
        + separate(r2 * cross(vs, pressure_t, vt, pressure_s) * step),
        -(dot(vx, px, vy, py) + separate(v * j)) / r * jac,
        -(dot(vx, ux, vy, uy) + separate(v * w)) * r * jac,
    ]
    p = {
        (0, 0): separate(v * t / r * jac) - separate(v * cross(ts, ut, tt, us) * implicit),
        (0, 1): -v * cross(ps, tt, pt, ts) * implicit,
        (0, 2): -eta * v * t / r * jac * implicit,
        (0, 5): -deta * v * t * (j - source) / r * jac * implicit,
        (1, 0): -v * cross(ts, jt, tt, js) * implicit,
        (1, 1): -separate(r * rho_hat * grad_product * jac)
        + separate(rho_hat * r2 * w * cross(vs, tt, vt, ts) * implicit)
        + separate(r2 * dot(tx, ux, ty, uy) * rotate * jac * implicit),
        (1, 2): -v * cross(ps, tt, pt, ts) * implicit,
        (1, 3): separate(rho_hat * r2 * t * advect * implicit)
        + separate(r * grad_product * mu * jac * implicit),
        (1, 4): separate(
            0.5 * speed2 * cross(vx, r2 * ty, vy, dot(2 * r, t, r2, tx)) * jac * implicit
        )
        + separate(r2 * t * r2 * w * advect * implicit)
        - separate(r2 * cross(vs * tt, temp, vt * ts, temp) * implicit)
        - separate(r2 * cross(vs * t, temp_t, vt * t, temp_s) * implicit),
        (1, 5): -separate(r2 * cross(vs * dens_t, t, vt * dens_s, t) * implicit)
        - separate(r2 * cross(vs * rho, tt, vt * rho, ts) * implicit)
        + separate(dmu * t * grad_w * r * jac * implicit),
        (2, 0): grad_product / r * jac,
        (2, 2): v * t / r * jac,
        (3, 1): grad_product * r * jac,
        (3, 3): v * t * r * jac,
    }
    coupling = f0 / r * v * t * jac * implicit
    n = {(0, 1): coupling, (1, 2): coupling}
    k, kn = {}, {}
    rhs_k = [xp.zeros_like(v)] * 4

    # The density and temperature equations share their transport operator.
    def transport(i, value, sx, sy, ss, st, sp, parallel, compression):
        perp = 1e-7
        a = (parallel - perp) * r
        anis = separate(a / bb)
        iso = perp * r
        along = (separate(f0 / r * sp) + separate(sx * py) - separate(sy * px)) / r
        dalong = cross(sx, ty, sy, tx) / r
        adv = cross(ss, ut, st, us)
        comp = v * 2 * compression * r
        rhs.append(
            separate(v * r2 * adv * step)
            + separate(comp * value * uy * jac * step)
            - separate(anis * dv * along * jac * step)
            - separate(iso * dot(vx, sx, vy, sy) * jac * step)
        )
        rhs_k.append(
            -separate(anis * dv_k * along * jac * step) - separate(iso * (v * sp / r2) * jac * step)
        )
        p[i, 0] = (
            -separate(a * dbb / (bb * bb) * dv * along * jac * implicit)
            + separate(anis * ddv * along * jac * implicit)
            + separate(anis * dv * dalong * jac * implicit)
        )
        k[i, 0] = -separate(a * dbb / (bb * bb) * dv_k * along * jac * implicit) + separate(
            anis * dv_k * dalong * jac * implicit
        )
        p[i, 1] = -separate(v * r2 * cross(ss, tt, st, ts) * implicit) - separate(
            comp * value * ty * jac * implicit
        )
        p[i, i] = (
            separate(v * t * r * jac)
            - separate(v * r2 * cross(ts, ut, tt, us) * implicit)
            - separate(comp * t * uy * jac * implicit)
            + separate(anis * dv * dt_b * jac * implicit)
            + separate(iso * grad_product * jac * implicit)
        )
        k[i, i] = anis * dv_k * dt_b * jac * implicit
        n[i, i] = anis * dv * dt_n * jac * implicit
        kn[i, i] = separate(anis * dv_k * dt_n * jac * implicit) + separate(
            iso * (v * t / r2) * jac * implicit
        )

    transport(4, rho, rx, ry, dens_s, dens_t, dens_p, 0.0, 1.0)
    transport(5, temp, cx, cy, temp_s, temp_t, temp_p, 1.0, 5.0 / 3.0 - 1.0)

    weights = xp.asarray(gauss4()[1])
    wst = xp.outer(weights, weights).reshape(16, 1, 1, 1)

    def integrate(values):
        terms = separate(values * wst)
        if xp is np:
            return np.add.accumulate(terms, axis=0)[-1]
        return jax.lax.fori_loop(1, 16, lambda q, total: total + terms[q], terms[0])

    def matrix(entries):
        zero = xp.zeros((4, 16, 16), dtype=xp.float64)
        blocks = {ij: xp.broadcast_to(integrate(a), zero.shape) for ij, a in entries.items()}
        rows = [xp.stack([blocks.get((i, j), zero) for j in range(6)], axis=-1) for i in range(6)]
        return xp.stack(rows, axis=2).reshape(4, 96, 96)

    def vector(entries):
        fields = [xp.broadcast_to(integrate(a), (4, 16, 1)) for a in entries]
        return xp.concatenate(fields, axis=2).reshape(4, 96)

    return matrix(p), matrix(n), matrix(k), matrix(kn), vector(rhs), vector(rhs_k)


def ordered_element(inputs):
    return combine(*plane_integrals(inputs))


def ordered_batches(state, batch_size=32):
    """Stream the fixed-case Fourier element systems, with deterministic quadrature."""
    from .ordered_inputs import ordered_inputs

    if not np.isfinite(state.tstep) or state.tstep <= 0 or batch_size < 1:
        raise ValueError("Expected a positive timestep and batch size")
    data = ordered_inputs(state)
    constants = {k: data[k] for k in ("H", "H_s", "H_t")}
    if state.tstep != 3000.0:
        constants["tstep"] = state.tstep
    keys = (
        "size",
        "x_g",
        "x_s",
        "x_t",
        "y_s",
        "y_t",
        "xjac",
        "current_source",
        "eq_g",
        "eq_s",
        "eq_t",
        "eq_p",
        "eta_T",
        "visco_T",
        "deta_dT",
        "dvisco_dT",
    )
    ne = len(state.vertex)
    for start in range(0, ne, batch_size):
        idx = np.minimum(start + np.arange(batch_size), ne - 1)
        a, b = _batch(constants, {key: data[key][idx] for key in keys})
        count = min(batch_size, ne - start)
        yield start, a[:count], b[:count]


@jax.jit
def _batch(constants, batch):
    return jax.vmap(lambda x: ordered_element({**constants, **x}))(batch)
