"""Fixed-boundary volume integrals and flux diagnostics for restart histories."""

import jax
import jax.numpy as jnp
import numpy as np

from ..core.elements import gauss4
from ..core.flux import _flux_locations, _profile_geometry, flux_search
from ..core.mesh import CellRegion
from ..core.ordered_inputs import _plane_basis, _quadrature
from ..physics.impurity600 import impurity_integrands as impurity600_integrands
from ..physics.impurity750 import impurity_integrands as impurity750_integrands
from ..physics.neutral600 import deuterium_rates
from ..physics.transport import corr_neg_temp, reduced_temperature
from ..physics.two_temperature import _AMU, _CHARGE, _MU_ZERO
from .balances import _boundary_terms, _volume_terms
from .targets import _units


@jax.jit
def _neutral_integrands(values, physics, psi_n=None):
    """Return W/m³ radiation, radiative cooling and ionization power for neutrals."""
    layout = physics.layout
    split = physics.two_temperature
    norm = split if split is not None else physics.modular
    n0 = norm.central_density * 1.0e20
    mass = norm.central_mass
    unit = _CHARGE * _MU_ZERO * n0
    t_norm = jnp.sqrt(_MU_ZERO * mass * _AMU * n0)
    gamma = physics.gamma if layout.full_mhd else 5.0 / 3.0
    coef_prad_si = 1.0 / ((gamma - 1.0) * _MU_ZERO * t_norm)
    ksi_ion_norm = n0 * physics.neutrals.ksi_ion

    r0 = values[layout.rho]
    rn0 = values[layout.rhon]
    fraction = 1.0 if layout.two_temperature else 0.5
    raw_t = values[layout.te]
    te = fraction * raw_t
    raw_ev = te / unit

    if not layout.full_mhd:
        flow = physics.parallel
        r0_corr = corr_neg_temp(
            r0,
            t_1=flow.rho_1,
            t_min_neg=flow.rho_min_neg,
            corr_neg_temp_coef=flow.corr_neg_dens_coef,
        )
        rn0_corr = corr_neg_temp(
            rn0,
            t_1=flow.rho_1,
            t_min_neg=flow.rho_min_neg,
            corr_neg_temp_coef=(0.0, 1.0e-5),
        )
        rho_min, rn0_min = physics.modular.rho_min, physics.modular.rn0_min
        corr_ev = fraction * reduced_temperature(raw_t, physics) / unit
    else:
        edge = getattr(getattr(physics.profile, "density", None), "edge", 1.0)
        r0_corr = corr_neg_temp(r0, t_1=edge)
        rn0_corr = corr_neg_temp(rn0, t_1=edge, corr_neg_temp_coef=(0.0, 1.0e-5))
        rho_min, rn0_min = 1.0e-20, 1.0e-8
        factor = 2.0 if layout.two_temperature else 1.0
        corr_ev = corr_neg_temp(raw_t * factor, t_1=physics.profile.t1) / (2.0 * unit)

    ion, rec, line, cont = deuterium_rates(te, norm.central_density, mass)
    ion = jnp.where((r0 >= rho_min) & (rn0 >= rn0_min), ion, 0.0)
    rec = jnp.where(r0 >= rho_min, rec, 0.0)
    gamma_scale = (gamma - 1.0) / (2.0 / 3.0)
    line_si = line * (gamma_scale * coef_prad_si)
    cont_si = cont * (gamma_scale * coef_prad_si)
    cont_corr_si = cont_si - rec * ksi_ion_norm * coef_prad_si

    ne_si = r0_corr * n0
    if (
        not layout.full_mhd
        and physics.modular.impurities
        and physics.modular.impurities[0].table is not None
    ):
        m = physics.modular
        enabled = (ne_si > m.ne_si_min) & (raw_ev > m.te_ev_min)
        frad_bg = jnp.zeros_like(r0)
        for item in m.impurities:
            bg_density = item.density
            if item.profile is not None:
                if psi_n is None:
                    raise ValueError(
                        "Normalized flux is required for profiled background impurities"
                    )
                bg_density = bg_density * item.profile.sample(psi_n)
            active = enabled & (bg_density > 0.0)
            rate, _ = item.table.coefficient(
                jnp.where(active, ne_si, 1.0e18),
                jnp.where(active, jnp.maximum(corr_ev, 1.0e-30), 1.0),
                tangent=False,
            )
            frad_bg += jnp.where(active, bg_density * rate, 0.0)
        bg_power = ne_si * frad_bg
    else:
        if not layout.full_mhd and physics.modular.impurities:
            nimp_bg = physics.modular.impurities[0].density
        else:
            nimp_bg = physics.neutrals.nimp_bg
        active = (nimp_bg > 0.0) & (corr_ev > 0.0)
        safe_ev = jnp.where(active, corr_ev, 20.0)
        bg_power = jnp.where(
            active,
            ((2.0 / 3.0) / (gamma - 1.0))
            * ne_si
            * nimp_bg
            * 2.4e-31
            * jnp.exp(-((jnp.log(safe_ev / 20.0) / 0.8) ** 2)),
            0.0,
        )

    rad = r0_corr * rn0_corr * line_si + r0_corr**2 * cont_si + bg_power
    cool = r0_corr * rn0_corr * line_si + r0_corr**2 * cont_corr_si + bg_power
    p_ion = ksi_ion_norm * r0_corr * rn0_corr * ion * coef_prad_si
    return rad, cool, p_ion


def _full_current(r, geometry, derivatives):
    """Δ* A3 for the mean or for each physical plane."""
    _, gs, gt, gst, gss, gtt = geometry
    _, ps, pt, pst, pss, ptt = derivatives
    rs, zs = np.moveaxis(gs, -1, 0)
    rt, zt = np.moveaxis(gt, -1, 0)
    jac = rs * zt - rt * zs
    pr = (ps * zt - pt * zs) / jac
    pz = (pt * rs - ps * rt) / jac

    def hessian(value, metric):
        return value - pr * metric[..., 0] - pz * metric[..., 1]

    # Remove the curvature of the coordinate map before transforming H.
    laplacian = (
        (rt**2 + zt**2) * hessian(pss, gss)
        - 2 * (rs * rt + zs * zt) * hessian(pst, gst)
        + (rs**2 + zs**2) * hessian(ptt, gtt)
    ) / jac**2
    return laplacian - pr / r


def _samples(state, balances=False):
    """Use the same 4x4 rule on each plane as mod_integrals3D.f90."""
    basis = _quadrature()[1]
    w = np.asarray(gauss4()[1])
    plane, derivative = _plane_basis(state.n_tor, state.n_plane, state.n_period, state.modes)
    if balances and not state.full_mhd:
        wave = np.repeat(state.mode_numbers, [1] + [2] * (state.n_tor // 2))
        second = -(wave[:, None] ** 2) * plane
    fields = len(state.fields)
    # Bound temporary storage even on a many-plane production mesh.
    chunk = max(1, 8192 // state.n_plane)
    for start in range(0, len(state.vertex), chunk):
        nodes = state.vertex[start : start + chunk]
        size = state.size[start : start + chunk].reshape(len(nodes), 16)
        mesh = state.x[nodes].reshape(len(nodes), 16, 2) * size[..., None]
        geometry = [(b @ mesh).reshape(-1, 2) for b in basis]
        (r, z), (rs, zs), (rt, zt) = (g.T for g in geometry[:3])
        jac = rs * zt - rt * zs
        if np.any(jac <= 0) or np.any(r <= 0):
            raise ValueError("Expected positive R and element Jacobians")
        area = jac * np.tile(np.outer(w, w).ravel(), len(nodes))
        coeff = (
            state.values[nodes].transpose(0, 1, 3, 4, 2).reshape(len(nodes), 16, -1)
            * size[..., None]
        )

        def evaluate(b, hz=plane, coeff=coeff):
            return ((b @ coeff).reshape(-1, fields, state.n_tor) @ hz).transpose(1, 0, 2)

        values = evaluate(basis[0])
        count = fields if balances else 2
        ds, dt = (evaluate(b)[:count] for b in basis[1:3])
        dr = (ds * zt[:, None] - dt * zs[:, None]) / jac[:, None]
        dz = (dt * rs[:, None] - ds * rt[:, None]) / jac[:, None]
        if state.full_mhd:
            d = [(b @ coeff[..., :1]).ravel() for b in basis]
            current = _full_current(r, geometry, d)[:, None]
        else:
            current = values[2]
        derivatives = None
        if balances and state.full_mhd:
            # mod_integrals3D uses the axisymmetric current for the integral
            # after toroidal averaging, but J² requires the full curl first.
            a3 = coeff[..., : state.n_tor]
            d = [(b @ a3).reshape(-1, state.n_tor) @ plane for b in basis]
            radius = r[:, None]
            j = _full_current(radius, [g[:, None, :] for g in geometry], d)
            sp, tp = (evaluate(b, derivative) for b in basis[1:3])
            ar_rp = (sp[1] * zt[:, None] - tp[1] * zs[:, None]) / jac[:, None]
            az_zp = (tp[2] * rs[:, None] - sp[2] * rt[:, None]) / jac[:, None]
            derivatives = j + evaluate(basis[0], derivative)[1] / radius - ar_rp - az_zp
        elif balances:
            us, ut = (evaluate(b, second)[1] for b in basis[1:3])
            urpp = (us * zt[:, None] - ut * zs[:, None]) / jac[:, None]
            uzpp = (ut * rs[:, None] - us * rt[:, None]) / jac[:, None]
            derivatives = evaluate(basis[0], derivative), urpp, uzpp
        yield start, r[:, None], z[:, None], area[:, None], values, dr, dz, current, derivatives


def volume_integrals(
    state,
    *,
    f0,
    central_density=None,
    r_geo=10.0,
    gamma=5.0 / 3.0,
    flux_state=None,
    physics=None,
    balances=False,
    central_mass=None,
):
    """JOREK integral histories for an unrefined fixed-wall grid.

    Particle counts are in particles, energies in joules and current in A.
    Wmag_tot uses the poloidal flux gradient. JOREK's reduced-flow integrals
    have no u or vpar in Model 710. Use harmonic_energies for its complete
    vector magnetic and kinetic diagnostics. Evolving Model 600 and 750
    impurities require matching physics settings for charge-dependent pressures
    and radiation; neutral-only runs also use physics when supplied.
    With balances=True include work, sources, momentum and outward fluxes.
    Full MHD has no reduced-flow variables, so those terms are NaN.
    Supply the same physics and normalization as the stepper.
    """
    # jorek2_main records the last equilibrium search and the updated
    # fields together. During an advance the flux surface is one step older.
    equilibrium = state if flux_state is None else flux_state
    vertex = equilibrium.vertex
    edges = flux_search(equilibrium)
    psi = equilibrium.values[vertex, 0, :, 0] * equilibrium.size
    rz = equilibrium.x[vertex] * equilibrium.size[..., None]
    axis, ra, za, bnd, rb, zb = np.asarray(_flux_locations(psi, rz, edges))
    if not np.isfinite([axis, ra, za, bnd, rb, zb]).all() or axis >= bnd:
        raise ValueError("Expected a magnetic axis below the limiter flux")
    totals = {}

    def add(name, contribution):
        totals[name] = totals.get(name, 0.0) + float(np.sum(contribution))

    layout = state.layout
    full = layout.full_mhd
    active_imp = layout.impurities
    active_neut = layout.neutrals and not layout.impurities and physics is not None
    if active_imp:
        if physics is None or physics.layout != layout:
            raise ValueError(f"Supply matching Model {layout.model} physics for impurity integrals")
    elif physics is not None and physics.layout != layout:
        raise ValueError(f"Supply matching Model {layout.model} physics for volume integrals")
    if active_imp or active_neut:
        normalization = physics.two_temperature or physics.modular
        central_density = normalization.central_density
        if full:
            gamma = physics.gamma
    if central_density is None:
        norm = (physics.two_temperature or physics.modular) if balances and physics else None
        central_density = getattr(norm, "central_density", 1.0)
    if balances:
        if physics is None or (physics.profile.f0 if full else physics.f0) != f0:
            raise ValueError("Balances require matching physics and F0")
        if full:
            gamma = physics.gamma
        elif gamma != 5.0 / 3.0:
            raise ValueError("Reduced MHD balances require gamma=5/3")
        units = _units(state, physics, central_density, central_mass)
        saddles = None if equilibrium.regions is None else _profile_geometry(equilibrium)[2]
        flux = axis, bnd, saddles
        _boundary_terms(add, state, physics, units, flux)
    need_psi_n = (
        (active_imp or active_neut)
        and not full
        and any(item.profile is not None for item in physics.modular.impurities)
    )
    for start, r, z, area, v, dr, dz, current, derivatives in _samples(state, balances):
        psi = v[0]
        rho = v[layout.rho]
        if layout.two_temperature:
            ti, te = v[layout.ti], v[layout.te]
        else:
            ti = te = 0.5 * v[layout.ti]
        inside = psi.mean(axis=1, keepdims=True) <= bnd if full else psi <= bnd
        if state.regions is not None:
            # Private contours also have ψ < ψ_sep but no connection to
            # the core. Keep their contribution to whole-domain totals.
            regions = state.regions[start : start + len(area) // 16]
            private = np.isin(regions, (CellRegion.LOWER_PRIVATE, CellRegion.UPPER_PRIVATE))
            inside &= ~np.repeat(private, 16)[:, None]
        dv = 2 * np.pi * r * area / state.n_plane
        if balances:
            _volume_terms(
                add, state, physics, units, flux, r, z, dv, v, dr, dz, derivatives, inside
            )
        dmag = dv * (dr[0] ** 2 + dz[0] ** 2) / (2 * _MU_ZERO * r**2)
        psi_n = (psi - axis) / (bnd - axis) if need_psi_n else None
        if active_imp:
            if full:
                ni, ne, power, energy = map(np.asarray, impurity750_integrands(v, physics))
            else:
                ni, ne, power, energy = map(np.asarray, impurity600_integrands(v, physics, psi_n))
            dpart = dv * (rho - v[layout.rhoimp]) * central_density * 1.0e20
            di = dv * ni * ti / (_MU_ZERO * (gamma - 1))
            de = dv * ne * te / (_MU_ZERO * (gamma - 1))
            add("xtime_rad_power", dv * power)
            if not layout.neutrals:
                add("xtime_E_ion", dv * energy)
        else:
            dpart = dv * rho * central_density * 1e20
            heat = dv * rho / (_MU_ZERO * (gamma - 1))
            di, de = heat * ti, heat * te
            if active_neut:
                rad, cool, p_ion = map(np.asarray, _neutral_integrands(v, physics, psi_n))
                add("xtime_rad_power", dv * rad)
                add("xtime_rad_cooling_power", dv * cool)
                add("xtime_E_ion_power", dv * p_ion)
        # The full-MHD current and its inside/outside test use only the
        # constant harmonic. Split this plane-independent integral once.
        amp = -current * area / (_MU_ZERO * r * current.shape[1])
        add("area_t", area * inside / inside.shape[1])
        add("volume_t", dv * inside * state.n_plane / inside.shape[1])
        add("Ip_tot_t", amp)
        add("current_t", amp * inside)
        add("Wmag_tot_t", dmag)
        add("mag_in", dmag * inside)
        add("density_tot_t", dpart)
        add("density_in_t", dpart * inside)
        add("density_out_t", dpart * ~inside)
        add("thermal_i_tot_t", di)
        add("thermal_e_tot_t", de)
        add("pressure_in_t", (di + de) * inside)
        add("pressure_out_t", (di + de) * ~inside)
        add("helicity_tot_t", f0 * (psi - z * dz[0]) / r**2 * dv)
        if not full:
            add("kin_perp_tot_t", dv * rho * r**2 * (dr[1] ** 2 + dz[1] ** 2) / (2 * _MU_ZERO))
        if layout.vpar is not None:
            b2 = (f0**2 + dr[0] ** 2 + dz[0] ** 2) / r**2
            add("kin_par_tot_t", dv * rho * v[layout.vpar] ** 2 * b2 / (2 * _MU_ZERO))
    totals.update(psi_axis_t=axis, R_axis_t=ra, Z_axis_t=za, psi_bnd_t=bnd, R_bnd_t=rb, Z_bnd_t=zb)
    if active_imp:
        totals["xtime_rad_cooling_power"] = 0.0
        if layout.neutrals:
            totals["xtime_E_ion_power"] = 0.0
    if balances and (full or active_imp):
        for key in ("xtime_P_ei", "npart_tot_t", "npart_flux_t", "flux_poynting_t"):
            totals.setdefault(key, np.nan)
    totals.setdefault("kin_perp_tot_t", 0.0)
    totals.setdefault("kin_par_tot_t", 0.0)
    totals["thermal_tot_t"] = totals["thermal_i_tot_t"] + totals["thermal_e_tot_t"]
    totals["E_tot_t"] = sum(
        totals[k] for k in ("Wmag_tot_t", "thermal_tot_t", "kin_perp_tot_t", "kin_par_tot_t")
    )
    pressure = totals["pressure_in_t"] * (gamma - 1)
    current_in = totals["current_t"]
    mag_in = totals.pop("mag_in")
    if current_in:
        totals["beta_p_t"] = 4 * pressure / (r_geo * current_in**2 * _MU_ZERO)
        totals["li3_t"] = 4 * mag_in / (r_geo * current_in**2 * _MU_ZERO)
    if totals["Ip_tot_t"]:
        totals["li3_tot_t"] = (
            4 * totals["Wmag_tot_t"] / (r_geo * totals["Ip_tot_t"] ** 2 * _MU_ZERO)
        )
    if f0 and totals["volume_t"]:
        bgeo = f0 / r_geo
        totals["beta_t_t"] = 2 * pressure * _MU_ZERO / (totals["volume_t"] * bgeo**2)
        if current_in:
            wall_r = state.x[state.boundary != 0, 0, 0]
            totals["beta_n_t"] = (
                100 * totals["beta_t_t"] * bgeo / (current_in * 1.0e-6) * np.ptp(wall_r) / 2
            )
    return totals
