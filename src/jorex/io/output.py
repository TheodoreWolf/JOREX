"""JOREK v2 HDF5 output for unrefined fixed-boundary runs."""

from pathlib import Path

import h5py
import numpy as np

from ..core.flux import limiter_edges
from ..core.fourier import physical_modes
from ..core.layout import check_bool
from ..core.restart import Restart, load_restart
from ..diagnostics.energies import harmonic_energies
from ..diagnostics.integrals import volume_integrals
from ..models.model199 import ReducedMHD
from ..models.model710 import FullMHD
from ..physics.two_temperature import _AMU, _MU_ZERO
from .checkpoint import _validate, _write_state, compare_step

# The Fortran importer reads even optional balance arrays unconditionally.
# Retain any original values. Mark missing samples explicitly with NaN.
_SCALARS = [
    "E_tot_t",
    "Ip_tot_t",
    "Magwork_tot_t",
    "Px_t",
    "Py_t",
    "R_axis_t",
    "R_bnd_t",
    "Wmag_tot_t",
    "Z_axis_t",
    "Z_bnd_t",
    "area_t",
    "beta_n_t",
    "beta_p_t",
    "beta_t_t",
    "current_t",
    "dE_tot_dt",
    "dPx_dt",
    "dPy_dt",
    "dWmag_tot_dt",
    "density_in_t",
    "density_out_t",
    "density_tot_t",
    "dkinpar_tot_dt",
    "dkinperp_tot_dt",
    "dnpart_tot_dt",
    "dpart_tot_dt",
    "dthermal_tot_dt",
    "flux_Pvn_t",
    "flux_kinpar_t",
    "flux_poynting_t",
    "flux_qpar_t",
    "flux_qperp_t",
    "friction_dissip_tot_t",
    "heat_src_in_t",
    "heat_src_out_t",
    "heat_src_tot_t",
    "helicity_tot_t",
    "kin_par_tot_t",
    "kin_perp_tot_t",
    "li3_t",
    "li3_tot_t",
    "mag_ener_src_tot",
    "npart_flux_t",
    "npart_tot_t",
    "ohmic_tot_t",
    "part_flux_Dpar_t",
    "part_flux_Dperp_t",
    "part_flux_Vpar_t",
    "part_flux_Vperp_t",
    "part_src_in_t",
    "part_src_out_t",
    "part_src_tot_t",
    "pressure_in_t",
    "pressure_out_t",
    "psi_axis_t",
    "psi_bnd_t",
    "thermal_e_tot_t",
    "thermal_i_tot_t",
    "thermal_tot_t",
    "thmwork_tot_t",
    "visco_dissip_tot_t",
    "viscopar_dissip_tot_t",
    "viscopar_flux_t",
    "volume_t",
    "xtime",
    "xtime_P_ei",
    "xtime_rad_power",
]
_XPOINT = ("R_xpoint_t", "Z_xpoint_t", "psi_xpoint_t")
_RATES = {
    "dPx_dt": "Px_t",
    "dPy_dt": "Py_t",
    "dnpart_tot_dt": "npart_tot_t",
    "dE_tot_dt": "E_tot_t",
    "dWmag_tot_dt": "Wmag_tot_t",
    "dkinpar_tot_dt": "kin_par_tot_t",
    "dkinperp_tot_dt": "kin_perp_tot_t",
    "dthermal_tot_dt": "thermal_tot_t",
    "dpart_tot_dt": "density_tot_t",
}


def _topology(state):
    """One-based neighbours in side order. JOREK uses -1 at a collapsed side."""
    nodes, cells = len(state.x), len(state.vertex)
    axis = np.zeros(nodes, dtype=bool)
    neighbours = np.zeros((cells, 4), dtype=np.int32)
    boundary = limiter_edges(state)
    unmatched = {}
    for cell, row in enumerate(state.vertex):
        for side, a in enumerate(row):
            b = row[(side + 1) % 4]
            # The square-polar interface duplicates nodes with different
            # tangent frames but shares the value degree of freedom.
            i, j = state.index[a, 0], state.index[b, 0]
            if i == j:
                axis[a] = axis[b] = True
                neighbours[cell, side] = -1
            elif not boundary[cell, side]:
                key = (min(i, j), max(i, j))
                other = unmatched.pop(key, None)
                if other is None:
                    unmatched[key] = (cell, side)
                else:
                    neighbours[other] = cell + 1
                    neighbours[cell, side] = other[0] + 1
    if unmatched:
        raise ValueError("Unmarked exterior edge in JOREK output")
    dof = (int(state.index.max()) + 1) * state.n_tor * len(state.fields)
    if max(dof, nodes, cells, state.index_now) > np.iinfo(np.int32).max:
        raise ValueError("Mesh or step count exceeds the JOREK INTEGER(4) format")
    shape = {
        "n_dof": dof,
        "n_nodes_max": max(60001, nodes),
        "n_elements_max": max(60001, cells),
        "n_boundary_max": max(1001, int(boundary.sum())),
        "n_pieces_max": 6001,
        "nref_max": 10,
        "n_ref_list": 10,
        "n_aux_var": 0,
        "n_spi_tot": 0,
        "l_pol_domm": 0,
    }
    data = {k: np.array([v], np.int32) for k, v in shape.items()}
    for name in ("n_gen", "n_sons", "nref", "father"):
        data[name] = np.zeros(cells, np.int32)
    for name in ("axis_dof", "parent_elem"):
        data[name] = np.zeros(nodes, np.int32)
    data.update(
        neighbours=neighbours.T,
        sons=np.zeros((4, cells), np.int32),
        contain_node=np.zeros((5, cells), np.int32),
        parents=np.zeros((2, nodes), np.int32),
        ref_lambda=np.zeros(nodes),
        ref_mu=np.zeros(nodes),
        axis_node=np.where(axis, b"T", b"F"),
        constrained=np.full(nodes, b"F"),
        current_prof_initialized=np.array([b"F"], dtype="S1"),
        freeboundary=np.array([b"F"], dtype="S1"),
        treat_axis=np.array([b"F"], dtype="S50"),
        RCS_version=np.array([b"JOREX"], dtype="S50"),
        R_domm=[-10.0],
    )
    return data


def _parameters(state, physics, config, balances):
    supplied = physics is not None or config is not None
    if balances is None:
        balances = supplied
    else:
        check_bool(balances, "balances")
        if balances and not supplied:
            raise ValueError("Balance histories require explicit physics or a RunConfiguration")
    if physics is None:
        if config is not None:
            physics = config.physics
        elif state.model == 199:
            physics = ReducedMHD.tearing()
        else:
            raise ValueError("Supply the physics or RunConfiguration for JOREK output")
    full = isinstance(physics, FullMHD)
    if physics.layout != state.layout:
        raise ValueError("Output physics must match the restart model")
    split = physics.two_temperature
    norm = config if config is not None else split
    if norm is None:
        norm = physics.modular
    mass = getattr(norm, "central_mass", 2.01410177811)
    density = getattr(norm, "central_density", 1.0)
    rho0 = 1.0e20 * density * mass * _AMU
    t_norm = np.sqrt(_MU_ZERO * rho0)
    scalars = {
        "F0": physics.profile.f0 if full else physics.f0,
        "eta": physics.eta,
        "visco": physics.viscosity if full else physics.visco,
        "visco_par": 1.0e-5 if full or physics.parallel is None else physics.parallel.visco_par,
        "central_mass": mass,
        "central_density": density,
        "sqrt_mu0_rho0": t_norm,
        "sqrt_mu0_over_rho0": np.sqrt(_MU_ZERO / rho0),
        "t_norm": t_norm,
    }
    options = {
        "f0": scalars["F0"],
        "central_density": density,
        "r_geo": getattr(config, "r_geo", 10.0),
        "gamma": physics.gamma if full else 5.0 / 3.0,
    }
    if balances or state.impurities or state.neutrals:
        options.update(physics=physics, balances=balances, central_mass=mass)
    return scalars, options


class JorekHistory:
    """Collect diagnostics as states advance, retaining only the latest full state.

    Provide the original HDF5 path as source when resuming a nonzero step.
    The source must contain its timeline and, for Model 710, its initial A3.
    Compact checkpoints cannot reconstruct that information.
    With explicit physics or a configuration, include work and boundary fluxes
    by default. Set balances=False to record the volume histories alone.
    """

    def __init__(self, initial: Restart, config=None, *, source=None, physics=None, balances=None):
        _validate(initial)
        if initial.refinement is not None:
            raise ValueError("Cubic refinement requires compact checkpoint output")
        if initial.mode_numbers != physical_modes(initial.n_tor, initial.n_period):
            raise ValueError("Sparse modes require compact output. JOREK assumes consecutive modes")
        if initial.regions is not None:
            raise ValueError("Diverted meshes require compact output to retain physical regions")
        if config is not None and physics is not None:
            raise ValueError("Choose either a RunConfiguration or explicit physics")
        self._meta, self._options = _parameters(initial, physics, config, balances)
        self._mesh = _topology(initial)
        self._state = initial
        self._history = {key: [] for key in [*_SCALARS, *_XPOINT, "energies"]}
        if initial.neutrals or initial.impurities:
            # mod_import_restart reads these histories unconditionally.
            for key in (
                "xtime_radiation",
                "xtime_rad_cooling_power",
                "xtime_E_ion",
                "xtime_E_ion_power",
            ):
                self._history[key] = []
        if initial.full_mhd:
            self._mesh["psi_eq"] = initial.values[:, 0, :, 0].T.copy()
        if initial.index_now:
            if source is None:
                raise ValueError(
                    "JOREK output requires a source history when resuming a nonzero step"
                )
            self._restore(source)
        elif source is not None and initial.full_mhd:
            with h5py.File(source) as f:
                if "psi_eq" in f:
                    compare_step(
                        initial,
                        load_restart(
                            source, neutrals=initial.neutrals, impurities=initial.impurities
                        ),
                        atol=0,
                    )
                    self._mesh["psi_eq"] = f["psi_eq"][:]

    def _restore(self, source):
        state = self._state
        n = state.index_now
        compare_step(
            state,
            load_restart(source, neutrals=state.neutrals, impurities=state.impurities),
            atol=0,
        )
        with h5py.File(source) as f:
            shapes = {"energies": (n, 2, state.n_tor), **{k: (2, n) for k in _XPOINT}}
            for key in ("xtime", "psi_axis_t", "psi_bnd_t", "energies"):
                if key not in f:
                    raise ValueError(f"Missing {key} from the JOREK source history")
            for key, values in self._history.items():
                shape = shapes.get(key, (n,))
                if key in f and f[key].shape != shape:
                    raise ValueError(f"Invalid {key} history shape")
                a = f[key][:] if key in f else np.full(shape, np.nan)
                values.extend(a.T if key in _XPOINT else a)
            times = self._history["xtime"]
            if (
                not np.isfinite(times).all()
                or times[-1] != state.t_now
                or np.any(np.diff(times) <= 0)
            ):
                raise ValueError("Inconsistent JOREK source timestamps")
            if state.full_mhd:
                if "psi_eq" not in f or f["psi_eq"].shape != (4, len(state.x)):
                    raise ValueError("Missing initial psi_eq from Model 710 source")
                self._mesh["psi_eq"] = f["psi_eq"][:]

    def append(self, state: Restart):
        """Record one accepted update, including the original equilibrium search."""
        _validate(state)
        before = self._state
        if state.refinement is not None:
            raise ValueError("Cubic refinement requires compact checkpoint output")
        if (
            state.index_now != before.index_now + 1
            or state.t_now <= before.t_now
            or state.t_now != before.t_now + state.tstep
        ):
            raise ValueError("Expected consecutive states with a matching time increment")
        for name in (
            "model",
            "fields",
            "n_tor",
            "n_plane",
            "n_period",
            "mode_numbers",
            "regions",
            "boundary_regions",
            "index",
            "vertex",
            "size",
            "x",
            "boundary",
            "fprof_eq",
        ):
            if not np.array_equal(getattr(state, name), getattr(before, name)):
                raise ValueError(f"Changing {name} is unsupported during JOREK output")
        row = volume_integrals(state, flux_state=before, **self._options)
        if state.full_mhd:
            if before.index_now == 0:
                # Preserve the exact normalization used by the stepper even
                # when its ordered axis search differs by a few ulps.
                row["psi_axis_t"] = row["psi_bnd_t"] - state.initial_flux_width
            elif state.initial_flux_width != before.initial_flux_width:
                raise ValueError("Initial flux normalization changed during the run")
        if "xtime_rad_power" in row:
            history = self._history["xtime_radiation"]
            previous = history[-1] if history else 0.0
            row["xtime_radiation"] = (
                previous + state.tstep * self._meta["t_norm"] * row["xtime_rad_power"]
            )
            row.setdefault("xtime_rad_cooling_power", 0.0)
        if state.neutrals and "xtime_E_ion_power" in row:
            history = self._history["xtime_E_ion"]
            previous = history[-1] if history else 0.0
            row["xtime_E_ion"] = (
                previous + state.tstep * self._meta["t_norm"] * row["xtime_E_ion_power"]
            )
        row.update(xtime=state.t_now, energies=harmonic_energies(state))
        row.update({key: np.zeros(2) for key in _XPOINT})
        for key, values in self._history.items():
            values.append(row.get(key, np.nan))
        self._state = state
        self._rates()

    def _rates(self):
        """JOREK fills a centered derivative once the next accepted sample exists."""
        h = self._history
        if len(h["xtime"]) < 2:
            return
        dt = h["xtime"][-1] - h["xtime"][-2]
        rates = _RATES
        if "xtime_E_ion" in h and self._state.impurities:
            rates = {**rates, "xtime_E_ion_power": "xtime_E_ion"}
        for name, field in rates.items():
            y = h[field]
            if not np.isfinite(y[-3:]).all():
                continue
            rate = (y[-1] - y[-2]) / dt
            if len(y) > 2:
                back = h["xtime"][-2] - h["xtime"][-3]
                rate = (back * rate + dt * (y[-2] - y[-3]) / back) / (dt + back)
            h[name][-2] = rate / self._meta["t_norm"]

    def write(self, path: str | Path):
        """Exclusively create a JOREK file. Unimplemented balance channels contain NaNs."""
        with h5py.File(path, "x") as f:
            _write_state(f, self._state, compact=False)
            for name, data in self._mesh.items():
                f[name] = data
            for name, value in self._meta.items():
                f[name] = np.array([value], dtype=np.float64)
            if self._state.index_now:
                for name, values in self._history.items():
                    a = np.asarray(values, dtype=np.float64)
                    f[name] = a.T if name in _XPOINT else a
                    if not np.isfinite(a).all():
                        f[name].attrs["missing"] = "NaN denotes unavailable diagnostics"
