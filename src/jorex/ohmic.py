"""Current density and implicit Ohmic heating for Model 710.

The weak induction equation only needs first derivatives. Heating uses the
strong curl of B, so its trial functions also need second derivatives.
"""

import jax
import jax.numpy as jnp


def current_density(q, q2, r, grad_f, f=0.0):
    """Curl of B in R, Z, phi order, for each equilibrium gradient.

    q2 contains RR, RZ, ZZ, R-phi, Z-phi and phi-phi derivatives. Field
    indices 0 through 2 are the potentials A3, AR and AZ respectively.
    """
    _, dr, dz, dp = q
    rr, rz, zz, rp, zp, pp = q2
    # Keep the metric terms, including the equilibrium part of B_phi,
    # through the two curls. Cancelling them symbolically changes rounding.
    rounded = jax.lax.optimization_barrier
    bp = dr[2] - dz[1] + f / r
    bp_r = rr[2] - rz[1] + grad_f[:, 0] / r - f / r**2
    bp_z = rz[2] - zz[1] + grad_f[:, 1] / r
    br_p = (zp[0] - pp[2]) / r
    bz_p = (pp[1] - rp[0]) / r
    bz_r = rounded(-1 / r**2 * (dp[1] - dr[0])) + (rp[1] - rr[0]) / r
    br_z = (zz[0] - zp[2]) / r
    jr = bp_z - bz_p / r
    jz = (br_p - rounded(r * bp_r) - bp) / r
    jp = bz_r - br_z
    return jr, jz, jnp.broadcast_to(jp, jr.shape)


def heating(q, q2, r, basis, basis2, grad_f, df, eta, slope, physics, f=0.0):
    """Pressure source and trial blocks for phi derivative orders 0, 1, 2."""
    jr, jz, jp = (a[:, None] for a in current_density(q, q2, r, grad_f, f))
    v, vr, vz = basis.T
    rr, rz, zz = basis2.T
    rounded = jax.lax.optimization_barrier
    j2 = rounded(jr**2) + rounded(jz**2) + rounded(jp**2)
    prefactor = v[:, None] * (physics.gamma - 1)
    source = prefactor * eta * j2
    derivative = prefactor * eta
    # In the pinned linearization F varies with A3, and JZ contains the
    # additional R**2 denominator on the AR_RZ trial (lines 2141–2152).
    if physics.jorek_linearization:
        ar_rz = rz / r**2
        df = df[:, None]
        if physics.eta_ohmic <= 1e-12:
            derivative = jnp.zeros_like(derivative)
    else:
        ar_rz = rz
        df = 0.0
    ordinary = jnp.stack(
        (
            2
            * derivative
            * (
                rounded(jr * (df * vz / r))
                + rounded(jz * (-(df * vr) / r))
                + rounded(jp * (-rr / r + vr / r**2 - zz / r))
            ),
            2 * derivative * (-rounded(jr * zz) + rounded(jz * (ar_rz + vz / r))),
            2 * derivative * (rounded(jr * rz) + rounded(jz * (-rr - vr / r))),
            prefactor * slope * v * j2,
        ),
        axis=-1,
    )
    first = jnp.stack(
        (
            2 * derivative * (rounded(jr * (vr / r**2)) + rounded(jz * (vz / r**2))),
            2 * derivative * (jp * (vr / r - v / r**2)),
            2 * derivative * (jp * (vz / r)),
        ),
        axis=-1,
    )
    second = jnp.stack((jr * (-v / r**2), jz * (-v / r**2)), axis=-1)
    return source[:, 0], ordinary, first, (2 * derivative[..., 0], second)


def second_phi(parts, dt, weights, r, jac, physics):
    """Accumulate the pressure row of ELM_pnn in test and point order.

    JOREK clears this matrix once per element. Each rank sees its own
    current for every preceding test, even across a partition boundary.
    """
    coef, fields = parts
    initial = jnp.zeros_like(fields[0])

    def add_test(acc, j):
        def add_point(i, total):
            local = coef[i, :, j, None, None, None] * fields[i]
            term = weights[i] * (-dt * physics.theta * local) * r[i] * jac[i]
            return total + jax.lax.optimization_barrier(term)

        if not physics.jorek_linearization:
            acc = initial
        acc = jax.lax.fori_loop(0, 16, add_point, acc)
        return acc, acc[:, j]

    _, rows = jax.lax.scan(add_test, initial, jnp.arange(16))
    return rows.swapaxes(0, 1)
