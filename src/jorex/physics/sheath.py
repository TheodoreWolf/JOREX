"""Mach-one and natural flux integrals on oriented cubic divertor targets."""

from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import _cubic_line, gauss4
from ..core.fourier import synthesize
from ..core.layout import check_bool, check_real, is_jax_value
from ..core.mesh import BoundaryRegion
from .transport import corr_neg_temp

_GAMMA = 5.0 / 3.0
_NODAL_PENALTY = 1.0e12
_TARGETS = (
    BoundaryRegion.LOWER_INNER_TARGET,
    BoundaryRegion.LOWER_OUTER_TARGET,
    BoundaryRegion.UPPER_INNER_TARGET,
    BoundaryRegion.UPPER_OUTER_TARGET,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Sheath:
    """Opt into Mach-one outflow and natural heat and density fluxes.

    Use JOREK's internal heat transmission coefficients. None selects the
    model defaults. Supply (center, width, offset) for parallel smoothing,
    or (scale, 0, 0) for a signed tanh. min_sheath_angle is in degrees.
    Select nodal enforcement with mach_one_bnd_integral=False. For fluid
    neutrals, set neutral_reflection (even zero) to free the target trace.
    Line sources are tuples of (flux, R_start, Z_start, R_end, Z_end).
    """

    gamma_sheath: float | None = None
    gamma_sheath_i: float | None = None
    gamma_sheath_e: float | None = None
    density_reflection: float = 0.0
    min_sheath_angle: float | None = None
    vpar_smoothing_coef: tuple[float, float, float] | None = field(
        default=None, metadata={"static": True}
    )
    mach_one_bnd_integral: bool = field(default=True, metadata={"static": True})
    neutral_reflection: float | None = None
    neutral_line_sources: tuple[tuple[float, float, float, float, float], ...] = ()

    @property
    def open_neutrals(self):
        return self.neutral_reflection is not None or bool(self.neutral_line_sources)

    def validate(self, layout):
        if layout.model not in (303, 401, 600):
            raise ValueError("Sheath requires reduced MHD with parallel flow")
        check_bool(self.mach_one_bnd_integral, "mach_one_bnd_integral")
        if self.open_neutrals and not layout.neutrals:
            raise ValueError("Neutral target fluxes require Model 600 with fluid neutrals")
        sources = self.neutral_line_sources
        if not isinstance(sources, tuple) or len(sources) > 10:
            raise ValueError("Expected at most ten neutral_line_sources")
        for source in sources:
            if not isinstance(source, tuple) or len(source) != 5:
                raise ValueError("Expected a flux and two R,Z pairs per neutral line source")
            for value in source:
                check_real(value, "neutral_line_sources")
        for name in ("gamma_sheath", "gamma_sheath_i", "gamma_sheath_e"):
            value = getattr(self, name)
            if value is not None:
                if layout.two_temperature == (name == "gamma_sheath"):
                    raise ValueError(f"{name} disagrees with the temperature layout")
                check_real(value, name)
        for name in ("density_reflection", "neutral_reflection"):
            value = getattr(self, name)
            if name == "neutral_reflection" and value is None:
                continue
            check_real(value, name, nonnegative=True)
            if not is_jax_value(value) and value > 1:
                raise ValueError(f"{name} cannot exceed one")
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
    last_endpoint: np.ndarray
    row_slots: np.ndarray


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

    # The integral plasma trace excludes the shared wall/dome value
    # but retains the tangent along the target at a junction.
    e, i = np.nonzero((state.boundary_regions != 0) & ~target)
    endpoints = 4 * np.stack((i, (i + 1) % 4), axis=1)
    wall = np.concatenate((endpoints, endpoints + 1 + i[:, None] % 2), axis=1)
    active = ~np.isin(rows, ids[e[:, None], wall])
    # mod_boundary_conditions assigns (rather than sums) the nodal
    # equations in element order. Retain the last visit to a shared node,
    # including its edge-specific size and smoothing stencil.
    endpoints = rows[:, ::2].ravel()
    _, last = np.unique(endpoints[::-1], return_index=True)
    last = endpoints.size - 1 - last
    # Row equilibration before a solve must include all the untouched
    # volume columns, even in elements that do not touch a plate edge.
    row_slots = np.unique(slots[np.isin(ids, rows.reshape(-1, 2)[last])])
    return _Targets(elements, local, rows, blocks, active, last, row_slots)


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
    bohm = 1.0e12 * dl * direction * (v * b - cs * mach) if bc.mach_one_bnd_integral else 0.0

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
        # Recycle the full signed incident flux, including the minimum
        # angle term. Plasma reflection is an independent boundary input.
        recycled = jnp.zeros_like(density)
        if bc.neutral_reflection is not None:
            recycled = bc.neutral_reflection * (rho + change[0, 4]) * (normal + minimum)
        lhs.append(-dt * physics.theta * recycled)
        rhs.append(dt * recycled)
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
    if physics.sheath.neutral_line_sources:
        z = value @ x[:, 1]
        source = jnp.zeros_like(radius)
        for flux, r0, z0, r1, z1 in physics.sheath.neutral_line_sources:
            inside = ((radius - r0) * (radius - r1) < 0) & ((z - z0) * (z - z1) < 0)
            source += jnp.where(inside, flux, 0.0)
        injection = jnp.einsum("qpih,q->ih", test, dt * source * radius * dl)
        rhs = rhs.at[:, -1].add(injection)
    width = physics.n_fields * hz.shape[1]
    return matrix.reshape(4, 8, -1, width), rhs.reshape(4, -1)


def _nodal_point(values, x, size, side, end, physics):
    """Cubic value and tangent equations at one end of a target edge.

    The first node is the one being constrained. Subscript b denotes the
    increasing element coordinate, which runs backwards on sides 2 and 3.
    """
    radius = x[0, 0]
    orientation = jnp.where(side < 2, 1.0, -1.0)
    scale = 3 * size[1] * orientation * (1 - 2 * end)
    rb, zb = scale * x[1]
    dl = jnp.hypot(rb, zb)
    psi = values[:, 0]
    psi_b = scale * psi[1]
    # The two derivative scales cancel in the physical gradient.
    rs, zs = x[1]
    rt, zt = x[4]
    jac = rs * zt - zs * rt
    psi_r = (zt * psi[1] - zs * psi[4]) / jac
    psi_z = (rs * psi[4] - rt * psi[1]) / jac
    b = jnp.sqrt(physics.f0**2 + psi_r**2 + psi_z**2) / radius
    bn = orientation * psi_b / (radius * b * dl)
    direction = jnp.where(bn < 0, -1.0, 1.0)
    factor, factor_b = 1.0, 0.0
    coeff = physics.sheath.vpar_smoothing_coef
    if coeff is not None:
        # Only opposite endpoint incidences trigger nodal smoothing.
        crossing = (size[1] * psi[1]) * (size[3] * psi[3]) > 0
        dd = _cubic_line(0.0)[2].reshape(4) * size[:4]
        rbb, zbb = dd @ x[:4]
        dl_b = (rb * rbb + zb * zbb) / dl
        bn_b = (dd @ psi[:4] - psi_b * dl_b / dl) / (radius * b * dl)
        center, width, offset = coeff
        if width > 0:
            y = jnp.tanh((jnp.abs(bn) - center) / width)
            ramp = 0.25 * (1 + y) ** 2 - offset
            slope = 0.5 * (1 + y) * (1 - y**2) * direction * bn_b / width
        else:
            ramp = jnp.tanh(bn / center)
            slope = (1 - ramp**2) * bn_b / center
            direction = jnp.where(crossing, 1.0, direction)
        factor = jnp.where(crossing, ramp, 1.0)
        factor_b = jnp.where(crossing, slope, 0.0)

    limits = physics.modular if physics.modular is not None else physics.cutoffs
    floor = 1.0e-20 if limits is None else limits.t_min
    total = jnp.maximum(values[0, 5], floor)
    total_b = scale * values[1, 5]
    if physics.two_temperature is not None:
        total += jnp.maximum(values[0, 7], floor)
        total_b += scale * values[1, 7]
    cs = jnp.sqrt(_GAMMA * total)
    cs_t = 0.5 * _GAMMA / cs
    cs_tt = -(cs_t**2) / cs
    mach = direction * factor / b
    mach_b = direction * (factor * rb / radius + factor_b) / b
    # At exact grazing the upstream U_b/psi_b is undefined. Omit that
    # correction and its column there, keeping the prescribed sound speed.
    inv_psi = jnp.where(psi[1] == 0, 0.0, 1 / jnp.where(psi[1] == 0, 1.0, psi[1]))
    stream = factor * radius**2 * inv_psi / b
    value = mach * cs + stream * values[1, 1] - values[0, 6]
    tangent = mach * cs_t * total_b + mach_b * cs - scale * values[1, 6]
    # The cubic tangent equation has no second derivative of U.
    slopes = jnp.stack((scale, -stream, -mach * cs_t, -mach * cs_tt * total_b - mach_b * cs_t))
    return slopes, jnp.stack((value, tangent))


class _NodalTerms(NamedTuple):
    """Unique scalar matrix and RHS entries overwritten by the nodal BC."""

    slots: jax.Array
    col_fields: jax.Array
    coefficients: jax.Array
    rows: jax.Array
    velocity: jax.Array
    load: jax.Array


def _nodal_system(targets, values, x, size, physics):
    edge, end = jnp.divmod(targets.last_endpoint, 2)
    # Swap the two endpoint pairs for both trace and inward derivatives
    # so the selected endpoint is always first in the cubic stencil.
    order = jnp.arange(8) ^ (2 * end[:, None])
    side = targets.local[edge, 0] // 4
    slopes, rhs = jax.vmap(_nodal_point, in_axes=(0, 0, 0, 0, 0, None))(
        values[edge[:, None], order, 0],
        x[edge[:, None], order],
        size[edge[:, None], order],
        side,
        end,
        physics,
    )
    scale, stream, temp, temp_b = slopes.T
    # Entries address the value (0) or tangent (1) of this same node.
    entries = [(0, 0, 6, jnp.ones_like(scale)), (0, 1, 1, stream), (1, 1, 6, scale)]
    for field_index in (5, 7) if physics.two_temperature is not None else (5,):
        entries.extend(
            [
                (0, 0, field_index, temp),
                (1, 0, field_index, temp_b),
                (1, 1, field_index, scale * temp),
            ]
        )
    row, col, field_index, coefficients = zip(*entries, strict=True)
    offset = 2 * end[:, None]
    slots = targets.slots[edge[:, None], offset + jnp.array(row), offset + jnp.array(col)]
    rows = targets.rows[edge[:, None], offset + jnp.arange(2)]
    n_tor = values.shape[2]
    harmonic = jnp.arange(n_tor)
    velocity = 6 * n_tor + harmonic
    columns = jnp.array(field_index)[:, None] * n_tor + harmonic
    # Every harmonic gets the same linearization about n=0. Only n=0
    # receives the nonlinear residual, with no theta or timestep factor.
    return _NodalTerms(
        slots[..., None],
        columns,
        _NODAL_PENALTY * jnp.stack(coefficients, axis=1)[..., None],
        rows[..., None],
        velocity,
        _NODAL_PENALTY * rhs[..., None] * (harmonic == 0),
    )


@partial(jax.jit, static_argnames=("n_plane", "n_period", "modes"))
def _target_system(targets, values, x, vertex, size, dt, physics, n_plane, n_period, modes):
    """Compact BSR contributions for fields starting at plasma density."""
    e, local = targets.elements, targets.local
    node = vertex[e[:, None], local // 4]
    degree = local % 4
    hz = synthesize(jnp.eye(values.shape[1]), n_plane, n_period, modes=modes).T
    values = values[node, :, degree]
    x = x[node, degree]
    size = size[e[:, None], local // 4, degree]
    blocks, rhs = jax.vmap(_edge_system, in_axes=(0, 0, 0, None, None, None))(
        values, x, size, dt, physics, hz
    )
    if not physics.sheath.mach_one_bnd_integral:
        return blocks, rhs, _nodal_system(targets, values, x, size, physics)
    # Keep legacy integral plasma masking. The neutral source, like the
    # nodal branch fluxes, integrates the whole edge before wall penalties.
    active = targets.active[..., None]
    if physics.sheath.open_neutrals:
        active = active | (jnp.arange(rhs.shape[-1]) >= rhs.shape[-1] - values.shape[2])
    return blocks * active[:, :, None, :, None], rhs * active, None
