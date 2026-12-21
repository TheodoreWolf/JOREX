"""Mach-one and natural flux integrals on oriented cubic divertor targets."""

from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import _cubic_line, gauss4
from ..core.fourier import synthesize
from ..core.layout import check_real, is_jax_value
from ..core.mesh import BoundaryRegion
from .transport import corr_neg_temp

_GAMMA = 5.0 / 3.0
_TARGETS = (
    BoundaryRegion.LOWER_INNER_TARGET,
    BoundaryRegion.LOWER_OUTER_TARGET,
    BoundaryRegion.UPPER_INNER_TARGET,
    BoundaryRegion.UPPER_OUTER_TARGET,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Sheath:
    """Opt into integral Mach-one outflow and natural heat and density fluxes.

    Use JOREK's internal heat transmission coefficients. None selects the
    model defaults. Supply (center, width, offset) for parallel smoothing,
    or (scale, 0, 0) for a signed tanh. min_sheath_angle is in degrees.
    """

    gamma_sheath: float | None = None
    gamma_sheath_i: float | None = None
    gamma_sheath_e: float | None = None
    density_reflection: float = 0.0
    min_sheath_angle: float | None = None
    vpar_smoothing_coef: tuple[float, float, float] | None = field(
        default=None, metadata={"static": True}
    )

    def validate(self, layout):
        if layout.model not in (303, 401, 600):
            raise ValueError("Sheath requires reduced MHD with parallel flow")
        for name in ("gamma_sheath", "gamma_sheath_i", "gamma_sheath_e"):
            value = getattr(self, name)
            if value is not None:
                if layout.two_temperature == (name == "gamma_sheath"):
                    raise ValueError(f"{name} disagrees with the temperature layout")
                check_real(value, name)
        check_real(self.density_reflection, "density_reflection", nonnegative=True)
        if not is_jax_value(self.density_reflection) and self.density_reflection > 1:
            raise ValueError("density_reflection cannot exceed one")
        angle = self.min_sheath_angle
        if angle is not None:
            if layout.model != 600:
                raise ValueError("min_sheath_angle requires Model 600")
            check_real(angle, "min_sheath_angle", nonnegative=True)
            if not is_jax_value(angle) and angle > 90:
                raise ValueError("min_sheath_angle cannot exceed 90 degrees")
        coeff = self.vpar_smoothing_coef
        if coeff is not None:
            if not isinstance(coeff, tuple) or len(coeff) != 3 or any(map(is_jax_value, coeff)):
                raise ValueError("Expected three static vpar_smoothing_coef values")
            center, width, offset = coeff
            for value in coeff:
                check_real(value, "vpar_smoothing_coef", nonnegative=True)
            if (width == 0 and (center == 0 or offset != 0)) or offset >= 1:
                raise ValueError("Invalid scale or offset in vpar_smoothing_coef")


class _Targets(NamedTuple):
    """Gather eight coefficients and scatter four test rows per physical edge."""

    elements: np.ndarray
    local: np.ndarray
    rows: np.ndarray
    slots: np.ndarray
    active: np.ndarray


def _target_plan(state, ids, slots):
    if state.boundary_regions is None or state.model not in (303, 401, 600):
        raise ValueError("Sheath requires labeled diverted targets in Model 303, 401 or 600")
    target = np.isin(state.boundary_regions, _TARGETS)
    elements, side = np.nonzero(target)
    if not len(elements):
        raise ValueError("No labeled divertor targets")

    # Orient each edge in the positive boundary traversal of the element.
    # The first four coefficients are values and tangents, the last four
    # are the inward derivative offsets and the mixed offsets.
    ends = 4 * np.stack((side, (side + 1) % 4), axis=1)
    tangent = 1 + side[:, None] % 2
    trace = np.stack((ends, ends + tangent), axis=2).reshape(-1, 4)
    local = np.concatenate((trace, trace + 3 - tangent), axis=1)
    rows = ids[elements[:, None], trace]
    blocks = slots[elements[:, None, None], trace[:, :, None], local[:, None, :]]
    for end in (rows[:, :2], rows[:, 2:]):
        if np.unique(end).size != end.size:
            raise ValueError("Target traces must form consistently oriented boundary segments")

    # Keep the common value at a plate/wall or plate/dome junction fixed.
    # The tangential DOF along the target remains free there.
    e, i = np.nonzero((state.boundary_regions != 0) & ~target)
    endpoints = 4 * np.stack((i, (i + 1) % 4), axis=1)
    wall = np.concatenate((endpoints, endpoints + 1 + i[:, None] % 2), axis=1)
    active = ~np.isin(rows, ids[e[:, None], wall])
    return _Targets(elements, local, rows, blocks, active)


def _bohm_factor(bn, coeff):
    """Signed target Mach number for b.n, including the grazing limit."""
    if coeff is None:
        return jnp.sign(bn)
    center, width, offset = coeff
    if width == 0.0:
        return jnp.tanh(bn / center)
    ramp = 0.25 * (1 + jnp.tanh((jnp.abs(bn) - center) / width)) ** 2
    # An overestimated offset must not turn the outflow into an inflow.
    return jnp.sign(bn) * jnp.maximum(0.0, ramp - offset)


def _point_system(change, state, radius, dl, dt, physics):
    """Boundary RHS and implicit variation in (value, d/dξ, outward d/dn)."""
    bc = physics.sheath
    split = physics.two_temperature is not None
    modular = physics.modular
    # With counterclockwise ξ, n=(Z_ξ,-R_ξ)/dl and R dl B.n=ψ_ξ.
    # JOREK freezes B in the Mach constraint but varies ψ_ξ in the fluxes.
    psi_s = state[1, 0]
    b = jnp.sqrt(physics.f0**2 + (psi_s / dl) ** 2 + state[2, 0] ** 2) / radius
    bn = psi_s / (radius * b * dl)
    direction = jnp.where(bn < 0, -1.0, 1.0)
    mach = _bohm_factor(bn, bc.vpar_smoothing_coef)

    def corrected(t):
        if physics.model == 303:
            return jnp.maximum(t, 1.0e-6)
        return corr_neg_temp(
            t,
            t_1=physics.t_1,
            t_min_neg=physics.t_min_neg,
            corr_neg_temp_coef=physics.corr_neg_temp_coef,
        )

    # Like mod_boundary_matrix_open, evaluate the sound-speed slope at
    # the continued temperature, without differentiating the continuation.
    total = corrected(state[0, 5]) + change[0, 5]
    if split:
        total += corrected(state[0, 7]) + change[0, 7]
    cs = jnp.sqrt(_GAMMA * total)
    v = state[0, 6] + change[0, 6]
    normal = v * (psi_s + change[1, 0])
    minimum = viscous = 0.0
    if modular is not None:
        angle = 1.0 if bc.min_sheath_angle is None else bc.min_sheath_angle
        minimum = cs * radius * dl * jnp.deg2rad(angle)
        viscous = (
            (_GAMMA - 1)
            * modular.visco_par_heating
            * radius
            * dl
            * v
            * (state[2, 6] + change[2, 6])
        )

    # Model 401 evaluates the heat matrix at continued rho, Ti and Te,
    # while retaining raw pressure in the load. Density uses continued rho.
    rho = reflected = state[0, 4]
    if physics.model == 401:
        flow = physics.parallel
        reflected = corr_neg_temp(
            rho,
            t_1=flow.rho_1,
            t_min_neg=flow.rho_min_neg,
            corr_neg_temp_coef=flow.corr_neg_dens_coef,
        )
    density = (reflected + change[0, 4]) * (minimum - bc.density_reflection * normal)
    bohm = 1.0e12 * dl * direction * (v * b - cs * mach)

    def heat(i, gamma, default):
        t = state[0, i]
        factor = (default if gamma is None else gamma) - 1
        pressure = (reflected + change[0, 4]) * (
            (corrected(t) if physics.model == 401 else t) + change[0, i]
        )
        return factor * pressure * (normal + minimum), factor * rho * t * (normal + minimum)

    # Keep both derivatives of cs(Ti + Te) in the minimum-angle heat terms.
    # The pinned Model 600 matrix omits the cross-species entries here.
    ion, ion_load = heat(5, bc.gamma_sheath_i, -0.111) if split else heat(5, bc.gamma_sheath, 4.5)
    lhs = [dt * physics.theta * density, dt * physics.theta * (ion + viscous), bohm]
    rhs = [-dt * density, -dt * (ion_load + viscous), -bohm]
    if split:
        electron, electron_load = heat(7, bc.gamma_sheath_e, 3.0)
        lhs.append(dt * physics.theta * electron)
        rhs.append(-dt * electron_load)
    if physics.neutrals is not None:
        # The compact scatter spans every field from rho onward. Leave
        # the final neutral density row empty and its wall penalty intact.
        lhs.append(jnp.zeros_like(density))
        rhs.append(jnp.zeros_like(density))
    return jnp.stack(lhs), jnp.stack(rhs)


def _edge_system(values, x, size, dt, physics, hz):
    """One target in local trace order. Columns include normal derivatives."""
    q, weights = gauss4()
    h, dh = jax.vmap(_cubic_line)(q)[:, :2].reshape(4, 2, 4).transpose(1, 0, 2)
    zero = jnp.zeros_like(h)
    value = jnp.concatenate((h, zero), axis=1) * size
    tangent = jnp.concatenate((dh, zero), axis=1) * size
    inward = jnp.concatenate((zero, 3 * h), axis=1) * size
    radius = value @ x[:, 0]
    rs, zs = (tangent @ x).T
    rt, zt = (inward @ x).T
    dl = jnp.hypot(rs, zs)
    jac = rs * zt - zs * rt
    normal = ((rs * rt + zs * zt)[:, None] * tangent - (dl**2)[:, None] * inward) / jnp.where(
        jac > 0, jac * dl, jnp.nan
    )[:, None]
    basis = jnp.stack((value, tangent, normal), axis=1)
    trial = jnp.einsum("qci,ph->qpcih", basis, hz)
    state = jnp.einsum("qpcih,ihf->qpcf", trial, values)
    point = jax.jacfwd(_point_system, has_aux=True)
    planes = jax.vmap(point, in_axes=(0, 0, None, None, None, None))
    tangent, load = jax.vmap(planes, in_axes=(0, 0, 0, 0, None, None))(
        jnp.zeros_like(state), state, radius, dl, dt, physics
    )
    # Test with the four trace functions. Sum (do not average) the planes.
    test = weights[:, None, None, None] * trial[:, :, 0, :4]
    matrix = jnp.einsum("qpih,qpfcg,qpcjk->ijfhgk", test, tangent, trial)
    rhs = jnp.einsum("qpih,qpf->ifh", test, load)
    width = physics.n_fields * hz.shape[1]
    return matrix.reshape(4, 8, -1, width), rhs.reshape(4, -1)


@partial(jax.jit, static_argnames=("n_plane", "n_period", "modes"))
def _target_system(targets, values, x, vertex, size, dt, physics, n_plane, n_period, modes):
    """Compact BSR contributions for fields starting at plasma density."""
    e, local = targets.elements, targets.local
    node = vertex[e[:, None], local // 4]
    degree = local % 4
    hz = synthesize(jnp.eye(values.shape[1]), n_plane, n_period, modes=modes).T
    blocks, rhs = jax.vmap(_edge_system, in_axes=(0, 0, 0, None, None, None))(
        values[node, :, degree],
        x[node, degree],
        size[e[:, None], local // 4, degree],
        dt,
        physics,
        hz,
    )
    return (
        blocks * targets.active[:, :, None, None, None],
        rhs * targets.active[:, :, None],
    )
