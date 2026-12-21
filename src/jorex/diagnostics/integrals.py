"""Fixed-boundary volume integrals and flux diagnostics for restart histories."""

import numpy as np

from ..core.elements import gauss4
from ..core.flux import _flux_locations, flux_search
from ..core.mesh import CellRegion
from ..core.ordered_inputs import _plane_basis, _quadrature
from ..physics.impurity750 import impurity_integrands
from ..physics.two_temperature import _MU_ZERO


def _full_current(r, geometry, derivatives):
    """Mean toroidal current from Δ* A3. The toroidal derivatives integrate to zero."""
    _, gs, gt, gst, gss, gtt = geometry
    _, ps, pt, pst, pss, ptt = derivatives
    rs, zs = gs.T
    rt, zt = gt.T
    jac = rs * zt - rt * zs
    pr = (ps * zt - pt * zs) / jac
    pz = (pt * rs - ps * rt) / jac

    def hessian(value, metric):
        return value - pr * metric[:, 0] - pz * metric[:, 1]

    # Remove the curvature of the coordinate map before transforming H.
    laplacian = (
        (rt**2 + zt**2) * hessian(pss, gss)
        - 2 * (rs * rt + zs * zt) * hessian(pst, gst)
        + (rs**2 + zs**2) * hessian(ptt, gtt)
    ) / jac**2
    return laplacian - pr / r


def _samples(state):
    """Use the same 4x4 rule on each plane as mod_integrals3D.f90."""
    basis = _quadrature()[1]
    w = np.asarray(gauss4()[1])
    plane = _plane_basis(state.n_tor, state.n_plane, state.n_period, state.modes)[0]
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

        def evaluate(b, coeff=coeff):
            return ((b @ coeff).reshape(-1, fields, state.n_tor) @ plane).transpose(1, 0, 2)

        values = evaluate(basis[0])
        ds, dt = (evaluate(b)[:2] for b in basis[1:3])
        dr = (ds * zt[:, None] - dt * zs[:, None]) / jac[:, None]
        dz = (dt * rs[:, None] - ds * rt[:, None]) / jac[:, None]
        if state.full_mhd:
            d = [(b @ coeff[..., :1]).ravel() for b in basis]
            current = _full_current(r, geometry, d)[:, None]
        else:
            current = values[2]
        yield start, r[:, None], z[:, None], area[:, None], values, dr, dz, current


def volume_integrals(
    state, *, f0, central_density=1.0, r_geo=10.0, gamma=5.0 / 3.0, flux_state=None, physics=None
):
    """JOREK integral histories for an unrefined fixed-wall grid.

    Particle counts are in particles, energies in joules and current in A.
    Wmag_tot uses the poloidal flux gradient. JOREK's reduced-flow integrals
    have no u or vpar in Model 710. Use harmonic_energies for its complete
    vector magnetic and kinetic diagnostics. An evolving Model 750 impurity
    needs its physics settings for charge-dependent pressures and radiation.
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
    active = layout.model == 750 and layout.impurities
    if active:
        if physics is None or physics.layout != layout:
            raise ValueError("Supply matching Model 750 physics for impurity integrals")
        normalization = physics.two_temperature or physics.modular
        central_density, gamma = normalization.central_density, physics.gamma
    for start, r, z, area, v, dr, dz, current in _samples(state):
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
        dmag = dv * (dr[0] ** 2 + dz[0] ** 2) / (2 * _MU_ZERO * r**2)
        if active:
            ni, ne, power, energy = map(np.asarray, impurity_integrands(v, physics))
            dpart = dv * (rho - v[layout.rhoimp]) * central_density * 1.0e20
            di = dv * ni * ti / (_MU_ZERO * (gamma - 1))
            de = dv * ne * te / (_MU_ZERO * (gamma - 1))
            if not layout.neutrals:
                add("xtime_rad_power", dv * power)
                add("xtime_E_ion", dv * energy)
        else:
            dpart = dv * rho * central_density * 1e20
            heat = dv * rho / (_MU_ZERO * (gamma - 1))
            di, de = heat * ti, heat * te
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
