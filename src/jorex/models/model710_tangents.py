"""Ordered FP64 operations for the Model 710 implicit element matrix.

Each JVP accumulates terms in the order of the corresponding trial functions
in mod_elt_matrix_fft.f90. Reassociating a product before a cancellation can
affect the tiny Fourier coefficients. Only implicit_square deliberately
changes the mathematical derivative, to reproduce the upstream matrix.
"""

import jax

from ..core.compensated import rounded


@jax.custom_jvp
def parallel_laplacian(scale, field, lap):
    """Project velocity diffusion along the field."""
    return scale * parallel_force(field, lap)


@parallel_laplacian.defjvp
def _parallel_laplacian_jvp(primals, tangents):
    # The velocity trial multiplies the scale by B before the Laplacian.
    scale, field, lap = primals
    ds, db, dh = tangents
    tangent = parallel_laplacian(ds, field, lap) + parallel_laplacian(scale, db, lap)
    tangent = jax.lax.fori_loop(0, 3, lambda i, acc: acc + (scale * field[i] * dh[i]), tangent)
    return parallel_laplacian(*primals), tangent


@jax.custom_jvp
def product(x, y):
    """Round stress products and their two variations before adding."""
    return rounded(x * y)


@product.defjvp
def _product_jvp(primals, tangents):
    x, y = primals
    dx, dy = tangents
    return product(x, y), rounded(x * dy) + rounded(dx * y)


@jax.custom_jvp
def advect(velocity, dr, dz, dp, r):
    ur, uz, up = velocity
    return (ur * dr) + (uz * dz) + (up * dp / r)


@advect.defjvp
def _advect_jvp(primals, tangents):
    # For UgradUZ_UZ, JOREK adds the trial velocity to the radial term
    # before adding the trial Z derivative. Keep that order for every field.
    (ur, uz, up), dr, dz, dp, r = primals
    (hr, hz, hp), ddr, ddz, ddp, radius = tangents
    tangent = (
        (hr * dr)
        + (ur * ddr)
        + (hz * dz)
        + (uz * ddz)
        + ((hp * dp + up * ddp) / r)
        - radius * up * dp / r**2
    )
    return advect(*primals), tangent


@jax.custom_jvp
def implicit_square(up):
    return up**2


@implicit_square.defjvp
def _implicit_square_jvp(primals, tangents):
    # mod_elt_matrix_fft.f90:1985 uses 2 * trial * up**2 in the
    # centrifugal term. Only the pinned implicit matrix uses this rule.
    (up,), (trial,) = primals, tangents
    return up**2, 2 * trial * up**2


@jax.custom_jvp
def field_diffusion(term, anisotropy, test, gradient, b2):
    """Subtract diffusion along the field after the isotropic contribution."""
    return term - anisotropy * test * gradient / b2


@field_diffusion.defjvp
def _field_diffusion_jvp(primals, tangents):
    # Differentiate the two projections separately. In particular, division
    # occurs before multiplying by the variation of B squared.
    _, k, test, gradient, b2 = primals
    dt, dk, dv, dg, db = tangents
    derivative = (
        dt
        - k * dv * gradient / b2
        - k * test * dg / b2
        + (k * test * gradient / b2**2 * db)
        - dk * test * gradient / b2
    )
    return field_diffusion(*primals), derivative


@jax.custom_jvp
def drift_velocity(coef, metric, rho, b2, cross):
    """Scale the components of B cross grad(p) in cylindrical coordinates."""
    return coef / (metric * rho * b2) * cross


@drift_velocity.defjvp
def _drift_velocity_jvp(primals, tangents):
    coef, metric, rho, b2, cross = primals
    dk, dm, dr, db, dc = tangents
    increment = (
        (dk / (metric * rho * b2) * cross)
        + (coef / (metric * rho * b2) * dc)
        - (coef / (metric * rho * b2**2) * cross * db)
        - (coef / (metric * rho**2 * b2) * cross * dr)
        - (coef / (metric**2 * rho * b2) * cross * dm)
    )
    return drift_velocity(*primals), increment


@jax.custom_jvp
def drift_induction(base, weight, rho, b2, metric, field, gradient):
    """Include the projected pressure gradient in an induction equation."""
    # Keep the two divisions separate, including inside the JVP.
    return base + ((weight / rho) / b2 * metric * field * gradient)


@drift_induction.defjvp
def _drift_induction_jvp(primals, tangents):
    _, weight, rho, b2, metric, field, gradient = primals
    dx, dw, dr, db, dm, df, dg = tangents
    scaled = weight / rho
    increment = (
        dx
        + ((dw / rho) / b2 * metric * field * gradient)
        + (scaled / b2 * dm * field * gradient)
        + (scaled / b2 * metric * df * gradient)
        + (scaled / b2 * metric * field * dg)
        - (scaled / b2**2 * metric * field * gradient * db)
        - ((weight / rho**2) / b2 * metric * field * gradient * dr)
    )
    return drift_induction(*primals), increment


@jax.custom_jvp
def add_product(base, x, y):
    """Add both tangent products to the existing term one at a time."""
    return (base) + (x * y)


@add_product.defjvp
def _add_product_jvp(primals, tangents):
    _, x, y = primals
    dbase, dx, dy = tangents
    return add_product(*primals), (dbase) + (dx * y) + (x * dy)


@jax.custom_jvp
def parallel_force(b, force):
    """When drift couples B to the force, group all trial B components first."""
    return (b[0] * force[0]) + (b[1] * force[1]) + (b[2] * force[2])


@parallel_force.defjvp
def _parallel_force_jvp(primals, tangents):
    b, force = primals
    db, df = tangents
    result = parallel_force(db, force)
    result = jax.lax.fori_loop(0, 3, lambda i, acc: acc + (b[i] * df[i]), result)
    return parallel_force(*primals), result
