"""Synthetic sightlines through a cubic JOREK mesh, in physical units."""

from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial

from ..core.compensated import rounded
from ..core.flux import _jit_circular_fluxes, flux_search
from ..core.layout import check_bool, check_real
from ..core.ordered_inputs import _basis
from ..core.sampling import _angles, _geometry, _locate, _sample, _validate
from ..physics.two_temperature import _CHARGE, _ELECTRON_MASS, _MU_ZERO
from .field_lines import _points, sample_fields


@dataclass(frozen=True)
class ChordSignal:
    """Plasma path in m, line density in m⁻² and signed integral of ne B·dl in T m⁻².

    Optional Faraday rotation is in radians and optically thin brightness in W m⁻² sr⁻¹.
    """

    length: float
    line_density: float
    magnetic_integral: float
    rotation: float | None
    brightness: float | None


def _electron_density(state, sample, n0, electron_density):
    if electron_density is None:
        if state.impurities:
            raise ValueError("Impurity mixtures require an electron_density(sample) in m^-3")
        ne = n0 * sample.fields["rho"]
    else:
        ne = electron_density(sample)
    return _physical(ne, sample.phi.shape, "electron density")


def _physical(value, shape, name):
    result = np.broadcast_to(np.asarray(value, dtype=float), shape)
    if not np.all(np.isfinite(result) & (result >= 0)):
        raise ValueError(f"Expected finite nonnegative {name}")
    return result


def thomson_profiles(state, points, *, central_density, f0=None, electron_density=None):
    """Ideal local Thomson measurements (electron density in m⁻³, temperature in eV).

    Use JOREK central_density in 10²⁰ m⁻³. On shared-temperature models T = Ti + Te
    with Ti = Te. Points are (R, Z, phi) in metres and radians.
    """
    check_real(central_density, "central_density", positive=True)
    n0 = 1e20 * central_density
    sample = sample_fields(state, points, f0=f0)
    density = _electron_density(state, sample, n0, electron_density)
    te = sample.fields["Te"] if state.layout.two_temperature else 0.5 * sample.fields["T"]
    return density, _physical(te / (_CHARGE * _MU_ZERO * n0), density.shape, "temperature")


class DevicePointSample(NamedTuple):
    """Fields in restart order, (R, Z, phi) vectors and optional Thomson signals."""

    values: jax.Array
    magnetic: jax.Array
    velocity: jax.Array
    psi_n: jax.Array
    ne: jax.Array | None
    te_ev: jax.Array | None


def _point_geometry(state, cells, s, t):
    """Scaled cubic basis and coordinate derivatives for probes and edge traces."""
    nodes = state.vertex[cells]
    basis = _basis(s, t)[:3] * state.size[cells].reshape(1, len(cells), 16)
    rz, ds, dt = np.einsum("dqi,qij->dqj", basis, state.x[nodes].reshape(len(cells), 16, 2))
    rs, zs = ds.T
    rt, zt = dt.T
    return nodes, basis, rz, ds, dt, rs * zt - rt * zs


def _point_fields(coeff, basis, modes):
    """Evaluate each point at its own toroidal angle, then interpolate in (s, t)."""
    n, fields = len(coeff), coeff.shape[-1]
    on_plane = jnp.einsum("qvhif,qh->qvif", coeff, modes).reshape(n, 16, fields)

    # Match the host's nodal accumulation. Reassociating these terms can
    # swamp the small normal field on a nearly tangential wall.
    def add(i, total):
        return total + rounded(basis[:, :, i, None] * on_plane[None, :, i, :])

    return jax.lax.fori_loop(0, 16, add, jnp.zeros((3, n, fields), dtype=on_plane.dtype))


def prepare_point_probes(state, points, *, f0=None, central_density=None, compute_psi_n=True):
    """Locate fixed (R, Z) or (R, Z, phi) probes once, defaulting phi to zero.

    The returned probe(values, *, f0=None) uses the supplied reduced-MHD
    field strength unless overridden. Full MHD uses the equilibrium F profile.
    Normalized flux is NaN when disabled or no closed core is found. Supplying
    central_density in 10²⁰ m⁻³ enables Te in eV and, except for impurity
    mixtures, electron density in m⁻³.
    """
    _validate(state, f0)
    check_bool(compute_psi_n, "compute_psi_n")
    if central_density is not None:
        check_real(central_density, "central_density", positive=True)
    rz, phi = _points(points, None)
    cells, uv = _locate(_geometry(state), rz)
    nodes, basis, p, ds, dt, jac = _point_geometry(state, cells, *uv.T)
    radius = p[:, 0]
    if np.any(radius <= 0) or np.any(jac < -1.0e-13):
        raise ValueError("Nonpositive radius or inverted element")
    # On collapsed polar edges only the inverse-independent terms survive.
    inv = np.divide(1.0, jac, out=np.zeros_like(jac), where=jac > 1.0e-14)
    modes, derivative = _angles(phi, state)
    layout = state.layout
    fprof = None
    if layout.full_mhd:
        fprof = np.sum(basis[0] * state.fprof_eq[nodes].reshape(len(nodes), 16), axis=1)
    nodes, basis, radius, metric, inv, modes, derivative, fprof = jax.device_put(
        (nodes, basis, radius, (*ds.T, *dt.T), inv[:, None], modes, derivative, fprof)
    )
    rs, zs, rt, zt = metric
    flux_mesh = None
    if compute_psi_n:
        flux_mesh = jax.device_put((state.x, state.vertex, state.size, flux_search(state)))
    default_f0 = f0

    def probe(values: jax.Array, *, f0=None) -> DevicePointSample:
        values = jnp.asarray(values)
        coeff = values[nodes]
        v, fs, ft = _point_fields(coeff, basis, modes)
        fr = (zt[:, None] * fs - zs[:, None] * ft) * inv
        fz = (rs[:, None] * ft - rt[:, None] * fs) * inv
        if layout.full_mhd:
            if f0 is not None:
                raise ValueError("Model 710 requires Fprof_eq instead of f0")
            fp = jnp.einsum("qvi,qvhif,qh->qf", basis[0].reshape(-1, 4, 4), coeff, derivative)
            magnetic = jnp.stack(
                (
                    (fz[:, 0] - fp[:, 2]) / radius,
                    (fp[:, 1] - fr[:, 0]) / radius,
                    fprof / radius + fr[:, 2] - fz[:, 1],
                ),
                axis=1,
            )
            velocity = v[:, 3:6]
        else:
            field = default_f0 if f0 is None else f0
            magnetic = jnp.stack((fz[:, 0] / radius, -fr[:, 0] / radius, field / radius), axis=1)
            velocity = jnp.stack(
                (-radius * fz[:, 1], radius * fr[:, 1], jnp.zeros_like(radius)), axis=1
            )
            if layout.vpar is not None:
                velocity += v[:, layout.vpar, None] * magnetic

        psi_n = jnp.full_like(v[:, 0], jnp.nan)
        if flux_mesh is not None:
            axis, bound, outer, _ = _jit_circular_fluxes(values, *flux_mesh)
            valid = outer & jnp.isfinite(axis) & jnp.isfinite(bound) & (axis < bound)
            span = jnp.where(valid, bound - axis, 1.0)
            psi_n = jnp.where(valid, (v[:, 0] - axis) / span, psi_n)

        ne = te_ev = None
        if central_density is not None:
            n0 = 1e20 * central_density
            if not layout.impurities:
                ne = n0 * v[:, layout.rho]
            te = v[:, layout.te] if layout.two_temperature else 0.5 * v[:, layout.te]
            te_ev = te / (_CHARGE * _MU_ZERO * n0)
        return DevicePointSample(v, magnetic, velocity, psi_n, ne, te_ev)

    return probe


def _xyz(point):
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all() or point[0] <= 0:
        raise ValueError("Sightline endpoints must be finite (R > 0, Z, phi)")
    r, z, phi = point
    return np.array([r * np.cos(phi), r * np.sin(phi), z])


def _roots(poly):
    # Discard roundoff in the highest coefficients of straight mesh edges.
    scale = max(abs(poly.coef))
    if scale:
        for root in poly.trim(1e-14 * scale).roots():
            if abs(root.imag) < 1e-8 and -1e-10 <= root.real <= 1 + 1e-10:
                yield float(np.clip(root.real, 0, 1))


def _intersect(radius, height, a, b, c, dz):
    """Solve R(u)² = a t² + b t + c and Z(u) − Z₀ = dz t on one edge."""
    if dz == 0:
        for u in _roots(height):
            yield from _roots(Polynomial([c - radius(u) ** 2, b, a]))
        return
    # For nearly horizontal rays the eliminated polynomial has near-double
    # roots. Seed both radial branches independently from the unsquared Z
    # equation, then polish the two equations together, without dividing
    # small errors in Z by the ray's vertical displacement.
    seeds = []
    if abs(dz) < 1e-3 * np.sqrt(a):
        for u in _roots(height - 0.5 * dz):
            for t in _roots(Polynomial([c - radius(u) ** 2, b, a])):
                seeds.append((t, u))
    equation = a * height**2 + b * dz * height + dz**2 * (c - radius**2)
    for u in _roots(equation):
        t = height(u) / dz
        if -1e-6 <= t <= 1 + 1e-6:
            seeds.append((t, u))
    if not seeds:
        return
    dr, dh = radius.deriv(), height.deriv()
    for t, u in seeds:
        for _ in range(6):
            r = radius(u)
            f = (a * t + b) * t + c - r**2
            g = dz * t - height(u)
            ft, fu, gu = 2 * a * t + b, -2 * r * dr(u), -dh(u)
            det = ft * gu - fu * dz
            if det == 0 or (abs(f) < 1e-14 * (1 + r**2) and abs(g) < 1e-14):
                break
            t, u = t + (fu * g - gu * f) / det, u + (dz * f - ft * g) / det
            if not (-0.01 < u < 1.01 and -0.01 < t < 1.01):
                break
        if 0 < t < 1 and -1e-9 <= u <= 1 + 1e-9:
            yield t


def _crossings(state, start, delta):
    """Split at every intersection with a toroidally swept cubic mesh edge."""
    # Edges have control points p0, p0+offset0, p1+offset1, p1.
    v = state.vertex
    cell, face = np.indices(v.shape)
    nxt = (face + 1) % 4
    degree = 1 + face % 2
    p = state.x[v, 0]
    d0 = state.x[v, degree] * state.size[cell, face, degree, None]
    d1 = state.x[v[cell, nxt], degree] * state.size[cell, nxt, degree, None]
    end = p[cell, nxt]
    z0, dz = start[2], delta[2]
    z = np.stack([p[..., 1], (p + d0)[..., 1], (end + d1)[..., 1], end[..., 1]])
    select = (z.max(0) >= min(z0, z0 + dz)) & (z.min(0) <= max(z0, z0 + dz))
    a, b, c = delta[:2] @ delta[:2], 2 * start[:2] @ delta[:2], start[:2] @ start[:2]
    cuts = [0.0, 1.0]
    seen = set()
    for i, j in zip(*np.nonzero(select), strict=True):
        key = tuple(sorted((v[i, j], v[i, (j + 1) % 4])))
        if key[0] == key[1] or key in seen:
            continue
        seen.add(key)
        off, back, step = d0[i, j], d1[i, j], end[i, j] - p[i, j]
        rz = np.stack([p[i, j], 3 * off, 3 * (step + back - 2 * off), 3 * (off - back) - 2 * step])
        radius, height = map(Polynomial, rz.T)
        cuts.extend(_intersect(radius, height - z0, a, b, c, dz))
    cuts = np.sort(cuts)
    return cuts[np.r_[True, np.diff(cuts) > 1e-10]]


def synthetic_chord(
    state,
    first,
    second,
    *,
    central_density,
    f0=None,
    wavelength=None,
    emissivity=None,
    electron_density=None,
    order=8,
):
    """Integrate a straight 3D ray between two (R, Z, phi) end points.

    Angles follow JOREK. central_density is in 10²⁰ m⁻³, wavelength in metres.
    Optional callbacks take a FieldSample and return total isotropic emissivity
    in W m⁻³ or electron density in m⁻³. Outside the mesh is vacuum. Increasing
    order refines Gauss quadrature separately on each intercepted element.
    """
    _validate(state, f0)
    check_real(central_density, "central_density", positive=True)
    if wavelength is not None:
        check_real(wavelength, "wavelength", positive=True)
    if isinstance(order, bool) or not isinstance(order, Integral) or order < 1:
        raise ValueError("order must be a positive integer")
    start = _xyz(first)
    delta = _xyz(second) - start
    length = np.linalg.norm(delta)
    if length <= 1e-14 * np.linalg.norm(start):
        raise ValueError("Sightline endpoints must be distinct")
    cuts = _crossings(state, start, delta)
    q, w = np.polynomial.legendre.leggauss(order)
    dt = np.diff(cuts)[:, None] / 2
    t = (cuts[:-1, None] + dt * (q + 1)).ravel()
    xyz = start + t[:, None] * delta
    rz = np.column_stack((np.hypot(*xyz[:, :2].T), xyz[:, 2]))
    cell, uv = _locate(_geometry(state), rz, allow_loss=True)
    inside = cell >= 0
    weights = length * (dt * w).ravel()[inside]
    density = magnetic = power = 0.0
    if len(weights):
        phi = np.arctan2(xyz[inside, 1], xyz[inside, 0])
        sample = _sample(state, cell[inside], uv[inside], phi, f0)
        ne = _electron_density(state, sample, 1e20 * central_density, electron_density)
        dx, dy, dz = delta / length
        br, bz, bp = sample.magnetic.T
        b_los = (dx * np.cos(phi) + dy * np.sin(phi)) * br + dz * bz
        b_los += (dy * np.cos(phi) - dx * np.sin(phi)) * bp
        density = float(weights @ ne)
        magnetic = float(weights @ (ne * b_los))
        if emissivity is not None:
            source = _physical(emissivity(sample), weights.shape, "emissivity")
            power = float(weights @ source / (4 * np.pi))
    rotation = None
    if wavelength is not None:
        # Cold-plasma, high-frequency Faraday law with positive B along the ray.
        factor = _CHARGE**3 * _MU_ZERO / (8 * np.pi**2 * _ELECTRON_MASS**2 * 299792458)
        rotation = factor * wavelength**2 * magnetic
    return ChordSignal(
        float(weights.sum()), density, magnetic, rotation, None if emissivity is None else power
    )
