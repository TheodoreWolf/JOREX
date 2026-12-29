"""Work, dissipation, sources and boundary integrals in int3d_new."""

import numpy as np

from ..core.flux import profile_flux
from ..models.model199 import _reduced_current_source
from ..models.reference.kink import current_source
from ..physics.impurity750 import _K_BOLTZ
from ..physics.modular import coulomb_log, viscosity_temperature
from ..physics.neutral600 import deuterium_rates
from ..physics.sources import sources
from ..physics.transport import corr_neg_temp
from ..physics.two_temperature import _AMU, _CHARGE, _ELECTRON_MASS, _MU_ZERO, electron_ion_exchange
from .targets import _boundary_rule


def _temperature(t, physics):
    scale = 2 if physics.two_temperature else 1
    if physics.layout.full_mhd:
        return np.asarray(corr_neg_temp(t * scale, t_1=physics.profile.t1)) / scale
    return (
        np.asarray(
            corr_neg_temp(
                t * scale,
                t_1=physics.t_1,
                t_min_neg=physics.t_min_neg,
                corr_neg_temp_coef=physics.corr_neg_temp_coef,
            )
        )
        / scale
    )


def _density(rho, physics, *, impurity=False):
    if physics.layout.full_mhd:
        edge = getattr(getattr(physics.profile, "density", None), "edge", 0.1)
        flow = None
    else:
        edge = getattr(getattr(physics.equilibrium, "density", None), "edge", 1.0)
        flow = physics.parallel
    coefs = (0.0, 1e-5) if impurity else getattr(flow, "corr_neg_dens_coef", (0.5, 0.5))
    return np.asarray(
        corr_neg_temp(
            rho,
            t_1=getattr(flow, "rho_1", edge),
            t_min_neg=getattr(flow, "rho_min_neg", -1e12),
            corr_neg_temp_coef=coefs,
        )
    )


def _mixture(add, p, dv, v, density, t, n0):
    """Diagnostic charge moments and split electron heating in mod_integrals3D."""
    split = p.two_temperature
    mass = (split or p.modular).central_mass
    table = p.impurity.table
    species_mass = {"Ar": 40.0, "Ne": 20.0}.get(table.species, 2.0)
    ratio = mass / species_mass
    ri = _density(v[-1], p, impurity=True)
    unit = _CHARGE * _MU_ZERO * n0
    ev = t / (unit if split else 2 * unit)
    z, slope, _, z2, *_ = map(np.asarray, table.charge_moments(ev))
    alpha = ratio * z - 1.0
    ne = density + alpha * ri
    corrected = np.asarray(corr_neg_temp(ne, t_min_neg=1.0e-3, corr_neg_temp_coef=(0.1, 0.1)))
    # int3d_new looks up the main species but caps Zeff at the charge
    # of the first ADAS entry. Model 750 permits a different first table.
    upper = getattr(p.impurity, "charge_data", table).fractions.shape[-1] - 1
    zeff = np.clip((density + (ratio * z2 - 1) * ri) / corrected, 1.0, upper)
    add("npart_tot_t", dv * n0 * ratio * v[-1])
    if split:
        ti = _temperature(v[p.layout.ti], p) / unit
        ne_si = np.maximum(n0 * ne, 1e16)

        def frequency(m, number, charge, second):
            # JOREK's exchange diagnostic uses 24 in the hot branch,
            # distinct from the logarithm used in the resistivity.
            cold = ev < 10 * charge**2
            log = np.where(
                cold,
                23.0 - np.log(np.where(cold, charge, 1.0)) + 1.5 * np.log(ev),
                24.0 + np.log(ev),
            ) - 0.5 * np.log(ne_si * 1e-6)
            weighted = _ELECTRON_MASS * ti + _AMU * m * ev
            rate = (
                1.8e-19
                * np.sqrt(1e6 * _ELECTRON_MASS * _AMU * m)
                * second
                * (n0 * 1e-6 * number)
                * log
                / (1e3 * weighted) ** 1.5
            )
            return np.maximum(0.0, rate)

        nu = frequency(mass, density - ri, 1.0, 1.0) + frequency(species_mass, ratio * ri, z, z2)
        add("xtime_P_ei", dv * ne_si * nu * (ti - ev) * _CHARGE)
    # In the volume pressure work the reference uses the raw per-K slope
    # returned by interp_linear without the boundary conversion to JOREK units.
    return ne, zeff, ratio - 1.0, alpha, ratio * slope * (_K_BOLTZ / _CHARGE)


def _resistivity(p, raw, t, ne, zeff, n0):
    split, m = p.two_temperature, p.modular
    core = p.profile.t0 if p.layout.full_mhd else p.t_0
    axis_t = split.electron.t_0 if split else core
    limit = getattr(p, "t_max_eta_ohm", getattr(m, "t_max_eta_ohm", 1e99))
    eta, ohm = p.eta, p.eta_ohmic
    if p.eta_t_dependent:
        limits = m or p.cutoffs

        def scale(cap):
            temp = np.minimum(t, cap)
            if limits:
                temp = np.where(raw < limits.t_min, limits.t_min, temp)
            return (temp / axis_t) ** -1.5

        factor = (
            zeff
            * (1 + 1.198 * zeff + 0.222 * zeff**2)
            / (1 + 2.966 * zeff + 0.753 * zeff**2)
            / (2.42 / 4.719)
        )
        eta = eta * scale(p.t_max_eta) * factor
        ohm = ohm * scale(limit) * factor
    if m is None or m.eta_coul_log_dep:

        def log(n, temp):
            return np.asarray(coulomb_log(n, temp, n0 * 1e-20, separate=split is not None)[0])

        ratio = log(ne, t) / log(1.0, axis_t)
        eta = eta * ratio
        ohm = ohm * ratio
    return eta, ohm


def _volume_terms(add, state, p, units, flux, r, z, dv, v, dr, dz, derivatives, inside):
    n0, time = units
    axis, bnd, saddles = flux
    layout = state.layout
    full = layout.full_mhd
    power = dv / (_MU_ZERO * time)
    psi = v[0].mean(axis=1, keepdims=True) if full else v[0]
    rho = v[layout.rho]
    split, m = p.two_temperature, p.modular
    raw = v[layout.te]
    t = _temperature(raw, p)
    density = _density(rho, p)
    ne, zeff = density, 1.0
    if state.impurities:
        ne, zeff, ai, ae, dae = _mixture(add, p, dv, v, density, t, n0)
    elif split and not full:
        exchange = electron_ion_exchange(density, _temperature(v[layout.ti], p), t, split)
        add("xtime_P_ei", power * np.asarray(exchange.heating))
    if state.neutrals:
        add("npart_tot_t", dv * n0 * v[layout.rhon])
    eta, ohm = _resistivity(p, raw, t, ne, zeff, n0)
    norm = (psi - axis) / (bnd - axis)
    coord = profile_flux(norm, z, saddles)
    if full:
        j = derivatives
        # current.f90 takes the opposite sign to the toroidal component
        # returned by the full-MHD stepper. Only that component is used.
        current = 0.0
        if p.keep_current:
            current = -current_source(
                r,
                psi,
                0.0,
                0.0,
                axis,
                bnd,
                bnd - axis,
                profile=p.profile,
                ff_coef6=p.ff_coef6,
                diverted=saddles is not None,
            )[..., 2]
    else:
        j = v[2]
        current = _reduced_current_source(r, psi, axis, bnd, p, z=z, saddles=saddles)
        if m:
            current = current * m.current_mask(norm, z, saddles)
    add("ohmic_tot_t", power * ohm * (j / r) ** 2)
    add("mag_ener_src_tot", power * eta * j * np.asarray(current) / r**2)
    part, heat = sources(coord.source, p)
    if split:
        heat = split.ion.source(coord.source, p) + split.electron.source(coord.source, p)
    gamma = p.gamma if full else 5.0 / 3.0
    # Mean-field sources have no plane axis to sum in full MHD.
    for name, term in (
        ("part", dv * (n0 / time) * np.asarray(part)),
        ("heat", power * np.asarray(heat) / (gamma - 1.0)),
    ):
        if full:
            term = term * state.n_plane
        add(name + "_src_in_t", term * inside)
        add(name + "_src_out_t", term * ~inside)
        add(name + "_src_tot_t", term)
    if full:
        # var_u, var_w and var_Vpar are index 0 in both full-MHD builds.
        for name in (
            "Magwork_tot_t",
            "thmwork_tot_t",
            "visco_dissip_tot_t",
            "viscopar_dissip_tot_t",
            "friction_dissip_tot_t",
            "Px_t",
            "Py_t",
        ):
            add(name, np.nan)
        return
    dp, urpp, uzpp = derivatives
    w = v[3]
    vp = v[6] if p.parallel else 0.0
    vis = p.visco
    if p.visco_t_dependent:
        vis_t = t
        if m:
            vis_t = np.asarray(viscosity_temperature(raw, t, m))
        elif p.cutoffs:
            vis_t = np.where(raw < p.cutoffs.t_min, p.cutoffs.t_min, t)
        vis = vis * (vis_t / (split.electron.t_0 if split else p.t_0)) ** -1.5
    add("Magwork_tot_t", power * j * ((dz[0] * dr[1] - dr[0] * dz[1]) / r + p.f0 * dp[1] / r**2))
    diss = r**2 * (dr[3] * dr[1] + dz[3] * dz[1]) + 2 * r * w * dr[1] + urpp * dr[1] + uzpp * dz[1]
    # In mod_integrals3D the old-setup switch multiplies the entire expression.
    add("visco_dissip_tot_t", 0.0 if m and m.visco_old_setup else -power * vis * diss)

    def pressure(d):
        if state.impurities:

            def species(i, alpha, slope):
                return (rho + alpha * v[-1]) * d[i] + v[i] * (
                    d[4] + alpha * d[-1] + slope * v[-1] * d[i]
                )

            if split:
                return species(5, ai, 0.0) + species(7, ae, dae)
            return species(5, 0.5 * (ai + ae), 0.5 * dae)
        temp = v[5] + v[7] if split else v[5]
        return temp * d[4] + rho * (d[5] + d[7] if split else d[5])

    add(
        "thmwork_tot_t",
        power
        * vp
        * ((pressure(dr) * dz[0] - pressure(dz) * dr[0]) / r + p.f0 * pressure(dp) / r**2),
    )
    add(
        "viscopar_dissip_tot_t",
        power * p.parallel.visco_par * (dr[6] ** 2 + dz[6] ** 2) if p.parallel else 0.0,
    )
    # JOREK stores normalized Cartesian momentum over one field period.
    phi = np.arange(state.n_plane) * 2 * np.pi / (state.n_plane * state.n_period)
    radial = -r * dz[1] + vp * dz[0] / r
    toroidal = p.f0 * vp / r
    mass = dv * rho / state.n_period if state.n_tor > 1 else 0.0
    add("Px_t", mass * (radial * np.cos(phi) - toroidal * np.sin(phi)))
    add("Py_t", mass * (-radial * np.sin(phi) - toroidal * np.cos(phi)))
    friction = 0.0
    if state.neutrals and not state.impurities:
        rn = v[state.layout.rhon]
        ion = deuterium_rates(raw if split else raw / 2, n0 * 1e-20, (split or m).central_mass)[0]
        speed2 = (
            r**2 * (dr[1] ** 2 + dz[1] ** 2) + vp**2 * (dr[0] ** 2 + dz[0] ** 2 + p.f0**2) / r**2
        )
        friction = (
            power
            * 0.5
            * speed2
            * density
            * rn
            * np.where((rho >= m.rho_min) & (rn >= m.rn0_min), ion, 0.0)
        )
    add("friction_dissip_tot_t", friction)


def _boundary_terms(add, state, p, units, flux):
    n0, time = units
    axis, bnd, saddles = flux
    edge, area, _, _ = _boundary_rule(state)
    v, dr, dz = edge.value, edge.dr, edge.dz
    nr, nz = edge.normal.T
    r, z, _ = edge.points.T
    power = area / (_MU_ZERO * time)
    particles = area * n0 / time
    full = state.full_mhd
    gamma = p.gamma if full else 5.0 / 3.0
    # int3d_new uses the A3 poloidal gradient and F0/R at the boundary
    # even in a full-MHD build.
    br, bz, bp = edge.magnetic(p.profile.f0 if full else p.f0).T
    b2 = br**2 + bz**2 + bp**2
    bn = br * nr + bz * nz
    norm = profile_flux((v[0] - axis) / (bnd - axis), z, saddles).diffusion

    def normal(i):
        return nr * dr[i] + nz * dz[i]

    def parallel(i):
        # The boundary diagnostic projects the poloidal gradient only.
        return (br * dr[i] + bz * dz[i]) * bn / b2

    if state.tstep > 0:
        add("flux_poynting_t", power * edge.delta_psi / state.tstep * normal(0) / r**2)
    if full:
        for name in (
            "flux_Pvn_t",
            "flux_kinpar_t",
            "viscopar_flux_t",
            "part_flux_Vpar_t",
            "part_flux_Vperp_t",
        ):
            add(name, np.nan)
    else:
        rho = v[4]
        vp = v[6] if p.parallel else 0.0
        temp = v[5] + v[7] if p.two_temperature else v[5]
        add("flux_Pvn_t", power * 2.5 * rho * temp * vp * bn)
        add("flux_kinpar_t", power * 0.5 * rho * vp**3 * b2 * bn)
        add(
            "viscopar_flux_t",
            power * p.parallel.visco_par * bp**2 * vp * normal(6) if p.parallel else 0.0,
        )
        add("part_flux_Vpar_t", particles * rho * vp * bn)
        add("part_flux_Vperp_t", particles * rho * r * (dr[1] * nz - dz[1] * nr))
    ir = state.layout.rho
    dpar = p.d_parallel if full else p.d_par
    d = p.d_perp
    if p.particle_diffusivity:
        d = np.asarray(p.particle_diffusivity.evaluate(norm, d))
    add("part_flux_Dpar_t", -particles * dpar * parallel(ir))
    add("part_flux_Dperp_t", -particles * d * (normal(ir) - parallel(ir)))
    if state.neutrals:
        i = state.layout.rhon
        add(
            "npart_flux_t",
            -particles
            * (p.neutrals.d_neutral_x * dr[i] * nr + p.neutrals.d_neutral_y * dz[i] * nz),
        )

    def conduction(i, settings, profile, limits):
        if full and settings is p:
            base, kt, core = p.k_parallel, p.k_perp, p.profile.t0
        else:
            base, kt, core = settings.zk_par, settings.zk_perp, settings.t_0
        kp = base
        if full:
            enabled, cap = p.k_t_dependent, p.k_parallel_max
        else:
            enabled = p.parallel is None or p.parallel.zkpar_t_dependent
            cap = p.parallel.zk_par_max if p.parallel else 1.0e20
        if enabled:
            kp = np.minimum(cap, kp * (_temperature(v[i], p) / core) ** 2.5)
        if profile:
            kt = profile.evaluate(norm, kt)
        if limits:
            kt = limits.perpendicular_value(v[i], kt)
            kp, _ = limits.parallel_value(v[i], kp, 0.0, base, core, enabled, p.cutoffs, p.modular)
        add("flux_qpar_t", -power / (gamma - 1.0) * np.asarray(kp) * parallel(i))
        add("flux_qperp_t", -power / (gamma - 1.0) * np.asarray(kt) * (normal(i) - parallel(i)))

    if p.two_temperature:
        ion, electron = p.two_temperature.ion, p.two_temperature.electron
        conduction(state.layout.ti, ion, ion.diffusivity, p.cutoffs and p.cutoffs.heat)
        conduction(
            state.layout.te, electron, electron.diffusivity, p.cutoffs and p.cutoffs.electron
        )
    else:
        conduction(state.layout.ti, p, p.heat_diffusivity, p.cutoffs and p.cutoffs.heat)
