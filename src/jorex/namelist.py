"""Read fixed-boundary JOREK &in1 inputs for reduced and full MHD."""

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import f90nml
import numpy as np

from .bootstrap import Bootstrap
from .eqdsk import GEQDSK, read_eqdsk
from .model199 import ParallelFlow, ReducedMHD
from .model710 import FullMHD
from .modular import FullTransport, ModularTransport
from .neutrals import FluidNeutrals
from .newton import NewtonOptions
from .profiles import Diffusivity, EquilibriumProfiles, FluxProfile, Neoclassical, read_profile
from .radial import ModeFamilies
from .restart import Restart
from .rmp import RMP
from .two_temperature import SpeciesHeat, TwoTemperature


@dataclass(frozen=True)
class TimeBlock:
    steps: int
    dt: float

    def __post_init__(self):
        if (
            type(self.steps) is not int
            or self.steps < 1
            or not math.isfinite(self.dt)
            or self.dt <= 0
        ):
            raise ValueError(
                "Time blocks require positive integer counts and finite positive lengths"
            )


@dataclass(frozen=True)
class RunConfiguration:
    """Physics and solver settings needed to evolve an existing JOREK state."""

    physics: ReducedMHD | FullMHD
    blocks: tuple[TimeBlock, ...]
    mode_families: ModeFamilies | None
    restart: bool
    gmres_restart: int
    max_iter: int
    gmres_rtol: float
    iter_precon: int
    max_steps_no_update: int
    adaptive_time: bool
    ignored_keys: tuple[str, ...]
    central_density: float = 1.0
    central_mass: float = 2.01410177811
    r_geo: float = 10.0
    newton: NewtonOptions | None = None
    rmp: RMP | None = None

    @property
    def steps(self):
        return sum(b.steps for b in self.blocks)

    @property
    def timesteps(self):
        return tuple(b.dt for b in self.blocks for _ in range(b.steps))

    @property
    def solver_options(self):
        """Keyword arguments common to advance and prepare_stepper."""
        return {
            "physics": self.physics,
            "mode_families": self.mode_families,
            "gmres_restart": self.gmres_restart,
            "max_iter": self.max_iter,
            "gmres_rtol": self.gmres_rtol,
            **({"newton": self.newton} if self.newton is not None else {}),
            **({"rmp": self.rmp} if self.rmp is not None else {}),
        }


def _numbers(value):
    return value if isinstance(value, list) else [value]


def _real(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _logical(nml, name, default=False):
    value = nml.pop(name, default)
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a Fortran logical")
    return value


def _array(nml, name, defaults):
    values = _numbers(nml.pop(name, []))
    if len(values) > len(defaults):
        raise ValueError(f"Too many entries in {name}")
    a = list(defaults)
    for i, value in enumerate(values):
        if value is not None:
            a[i] = _real(value, name)
    return tuple(a)


def _schedule(nml):
    counts = _numbers(nml.pop("nstep_n", []))
    lengths = _numbers(nml.pop("tstep_n", []))
    scalar_count = nml.pop("nstep", 0)
    scalar_dt = nml.pop("tstep", 1.0)
    counts = [_integer(0 if n is None else n, "nstep_n") for n in counts]
    if not sum(counts):
        counts = [_integer(scalar_count, "nstep")]
        lengths = [scalar_dt]
    blocks = []
    for i, count in enumerate(counts):
        if count:
            dt = lengths[i] if i < len(lengths) and lengths[i] is not None else 1.0
            blocks.append(TimeBlock(count, _real(dt, "tstep_n")))
    return tuple(blocks)


def _families(nml, n_tor):
    auto = _logical(nml, "autodistribute_modes", True)
    count = nml.pop("n_mode_families", None)
    widths = _numbers(nml.pop("modes_per_family", []))
    slots = _numbers(nml.pop("mode_families_modes", []))
    weights = _numbers(nml.pop("weights_per_family", []))
    if auto:
        return None
    count = _integer(count, "n_mode_families", 1)
    if len(widths) < count or len(weights) > count:
        raise ValueError("Check modes_per_family and weights_per_family lengths")
    # f90nml returns a Fortran array in reversed dimension order.
    if slots and not isinstance(slots[0], list):
        if len(slots) % count:
            raise ValueError("Incomplete mode_families_modes")
        slots = [slots[i : i + count] for i in range(0, len(slots), count)]
    groups = []
    for i in range(count):
        width = _integer(widths[i], "modes_per_family", 1)
        try:
            groups.append(
                tuple(_integer(slots[j][i], "mode_families_modes", 1) - 1 for j in range(width))
            )
        except (TypeError, IndexError) as exc:
            raise ValueError("Incomplete mode_families_modes") from exc
    weights += [None] * (count - len(weights))
    families = ModeFamilies(tuple(groups), tuple(1.0 if w is None else w for w in weights))
    if n_tor is not None:
        families.validate(n_tor)
    return families


def _rmp(nml, directory, n_tor, state):
    if not _logical(nml, "rmp_on"):
        return None
    count = _integer(nml.pop("number_rmp_harmonics", 1), "Number_RMP_harmonics", 1)

    def slots(name, default):
        start = _integer(nml.pop(name, default), name, 2)
        spectrum = nml.pop(name + "_spectrum", None)
        if spectrum is None:
            return list(range(start, start + 2 * count, 2))
        return [_integer(v, name + "_spectrum", 2) for v in _numbers(spectrum)]

    cos = slots("rmp_har_cos", 2)
    sin = slots("rmp_har_sin", 3)
    if (
        len(cos) != count
        or cos[0] % 2
        or cos != list(range(cos[0], cos[0] + 2 * count, 2))
        or sin != [v + 1 for v in cos]
    ):
        raise ValueError("Expected consecutive RMP cosine/sine pairs in one-based JOREK slots")

    def profile(kind):
        value = nml.pop(f"rmp_psi_{kind}_file", "none")
        if not isinstance(value, str) or value.lower() == "none":
            raise ValueError(f"rmp_on requires RMP_psi_{kind}_file")
        return directory / value

    clock = directory / "RMP_start_time.dat"
    start = state.t_now if state is not None else 0.0
    if clock.exists():
        raw = clock.read_text().strip().split("!")[0].strip()
        start = float(raw.lower().replace("d", "e"))
    rmp = RMP.from_files(
        profile("cos"),
        profile("sin"),
        modes=count,
        first_mode=cos[0] // 2,
        growth_rate=_real(nml.pop("rmp_growth_rate", 0.011), "RMP_growth_rate"),
        ramp_up_time=_real(nml.pop("rmp_ramp_up_time", 1000.0), "RMP_ramp_up_time"),
        start_time=start,
        ramp="jorek",
    )
    rmp._slots(n_tor)
    return rmp


def _group(path):
    reader = f90nml.Parser()
    reader.global_start_index = 1
    groups = reader.read(str(path))
    if list(groups) != ["in1"]:
        raise ValueError("Expected one JOREK &in1 namelist")
    return dict(groups["in1"])


_PROFILE_NAMES = {
    "rho",
    "t",
    "te",
    "ti",
    "ffprime",
    "fprofile",
    "d_perp",
    "zk_perp",
    "zk_i_perp",
    "zk_e_perp",
    "v_pinch",
    "rot",
    "neo",
    "phi",
}


def _tables(nml, directory):
    tables = {}
    for key in sorted(_PROFILE_NAMES):
        name = nml.pop(key + "_file", "none")
        if not isinstance(name, str):
            raise TypeError(f"Expected a file name for {key}_file")
        if name.lower().strip() == "none":
            continue
        tables[key] = read_profile(
            directory / name.strip(),
            neo=key == "neo",
            nonnegative=key
            in {"t", "ti", "te", "rho", "d_perp", "zk_perp", "zk_i_perp", "zk_e_perp"},
        )
    return tables


def read_profile_files(path):
    """Load all recognized tables, including profiles for other JOREK models.

    Keys are lowercased input names without the _file suffix. The neo entry
    contains two tables in the file's (amu, aki) order.
    """
    return _tables(_group(path), Path(path).parent)


def _equilibrium(nml, tables, model):
    def profile(name, core, edge, slope):
        core = _real(nml.pop(name + "_0", core), name + "_0")
        edge = _real(nml.pop(name + "_1", edge), name + "_1")
        coef = _array(nml, name + "_coef", (slope, 0.0, 0.0, 1.0, 99.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        table = tables.get("ffprime" if name == "ff" else name)
        peak = None
        if table is not None:
            core, edge = table.y[0], table.y[-1]
        elif name == "ff" and coef[5]:
            peak = (*coef[5:8], coef[8] == 1.0)
        return FluxProfile(core, edge, coef[:5], peak, table)

    rotation = None
    core = _real(nml.pop("v_0", 0.0), "V_0")
    edge = _real(nml.pop("v_1", 0.0), "V_1")
    coef = _array(nml, "v_coef", (0.0, 0.0, 0.0, 0.1, 1.0))
    if "rot" in tables or abs(core) >= 1.0e-19:
        if model == 199:
            raise ValueError("Model 199 has no parallel or toroidal velocity")
        rotation = FluxProfile(core, edge, coef, table=tables.get("rot"))
    fprofile = tables.get("fprofile")
    default_field = 10.0
    if fprofile is not None:
        if "ffprime" in tables:
            raise ValueError("Choose either Fprofile_file or FFprime_file")
        if fprofile.x[0] > 0 or fprofile.x[-1] < 1:
            raise ValueError("Fprofile_file must span normalized flux from 0 to 1")
        default_field = float(fprofile.sample(1.0, cubic=True, xp=np))
    return EquilibriumProfiles(
        _real(nml.pop("f0", default_field), "F0"),
        profile("rho", 1.0, 1.0, 0.0),
        profile("ti", 5e-7, 5e-9, -1.0) if model in (401, 750) else profile("t", 1e-6, 1e-8, -1.0),
        profile("ff", 1.0, 0.0, -1.0),
        profile("te", 5e-7, 5e-9, -1.0) if model in (401, 750) else None,
        rotation,
        fprofile,
    )


def _diffusivity(nml, tables, name, model):
    vals = _array(nml, name, (1.0e-5, 0.0, 0.0, 99.0, 99.0, 0.0))
    table = tables.get(name)
    if table is not None:
        return vals[0], Diffusivity(table=table)
    if not vals[1]:
        return vals[0], None
    return vals[0], Diffusivity(*vals[1:5], vals[5] if model in (710, 750) else 0.0)


def _gaussians(nml, name):
    amps = _array(nml, name, (0.0,) * 5)
    centers = _array(nml, name + "_psin", (0.9,) * 5)
    widths = _array(nml, name + "_sig", (0.1,) * 5)
    return tuple(p for p in zip(amps, centers, widths, strict=True) if p[0])


def _physics(
    nml,
    model,
    tables,
    central_density,
    central_mass,
    eqdsk,
    eqdsk_edge,
    ion_fraction,
    *,
    modular=False,
    neutrals=False,
):
    def real(name, default):
        return _real(nml.pop(name, default), name)

    schemes = {
        "implicit euler": (1.0, 0.0),
        "crank-nicholson": (0.5, 0.0),
        "crank-nicolson": (0.5, 0.0),
        "gears": (1.0, 0.5),
    }
    scheme = str(nml.pop("time_evol_scheme", "Crank-Nicholson")).strip().lower()
    if scheme not in schemes:
        raise ValueError(f"Unsupported time_evol_scheme {scheme!r}")
    theta, zeta = schemes[scheme]
    p = _equilibrium(nml, tables, model)
    bootstrap = None
    if _logical(nml, "bootstrap"):
        if model not in (303, 401, 710):
            raise ValueError(f"Unsupported bootstrap in Model {model}")
        bootstrap = Bootstrap(central_density, real("bootstrap_psin_cutoff", 0.9995), jorek=True)
    if eqdsk is not None:
        if p.fprofile is not None:
            raise ValueError("Choose either an EQDSK or Fprofile_file for the magnetic field")
        if not isinstance(eqdsk, GEQDSK):
            eqdsk = read_eqdsk(eqdsk)
        if ion_fraction is not None and model not in (401, 750):
            raise ValueError("An ion fraction applies only to a two-temperature model")
        if model in (401, 750) and ion_fraction is None:
            ion_fraction = 0.5
        p = eqdsk.closed_profiles(
            edge=eqdsk_edge, density=p.density, ion_fraction=ion_fraction, rotation=p.rotation
        )
    elif ion_fraction is not None or eqdsk_edge != 0.98:
        raise ValueError("Choose an EQDSK file before setting its flux edge or ion fraction")
    d, d_shape = _diffusivity(nml, tables, "d_perp", model)
    k, k_shape = (0.0, None) if model in (401, 750) else _diffusivity(nml, tables, "zk_perp", model)
    split = None
    if model in (401, 750):
        centers = _array(nml, "heatsource_gauss_psin", (0.9,) * 5)
        widths = _array(nml, "heatsource_gauss_sig", (0.1,) * 5)

        def species(label, profile):
            base, shape = _diffusivity(nml, tables, f"zk_{label}_perp", model)
            amps = _array(nml, f"heatsource_gauss_{label}", (0.0,) * 5)
            peaks = tuple(v for v in zip(amps, centers, widths, strict=True) if v[0])
            return SpeciesHeat(
                profile.core,
                real(f"zk_{label}_par", 1.0),
                base,
                real(f"heatsource_{label}", 5.0e-8),
                peaks,
                shape,
            )

        split = TwoTemperature(
            ion=species("i", p.temperature),
            electron=species("e", p.electron_temperature),
            central_density=central_density,
            central_mass=central_mass,
            thermalization=_logical(nml, "thermalization", True),
        )
    visc = real("visco", 1.0e-5)
    visc_temp = _logical(nml, "visco_t_dependent", True)
    k_temp = _logical(nml, "zkpar_t_dependent", True)
    k_max = real("zk_par_max", 1.0e20)
    k_parallel = 0.0 if model in (401, 750) else real("zk_par", 1.0)
    d_parallel = real("d_par", 0.0)
    linear = _logical(nml, "linear_run") | _logical(nml, "keep_n0_const")
    neo = None
    if _logical(nml, "neo"):
        if model == 199:
            raise ValueError("Model 199 does not include neoclassical friction")
        neo = Neoclassical(
            real("amu_neo_const", 0.0), real("aki_neo_const", 0.0), tables.get("neo")
        )
    elif "neo" in tables:
        raise ValueError("neo_file requires NEO=.true.")
    common = {
        "neoclassical": neo,
        "theta": theta,
        "zeta": zeta,
        "eta": real("eta", 1.0e-5),
        "eta_t_dependent": _logical(nml, "eta_t_dependent", True),
        "t_max_eta": real("t_max_eta", 1.0e99),
        "eta_num": real("eta_num", 0.0),
        "visco_num": real("visco_num", 0.0),
        "eta_ohmic": real("eta_ohmic", 0.0),
        "d_perp": d,
        "particle_diffusivity": d_shape,
        "heat_diffusivity": k_shape,
        "keep_current": _logical(nml, "keep_current_prof", True),
        "linear_run": linear,
        "fix_axis_nodes": _logical(nml, "fix_axis_nodes"),
        "particles": real("particlesource", 1.0e-5),
        "heat": 0.0 if model in (401, 750) else real("heatsource", 1.0e-7),
        "edge_particles": real("edgeparticlesource", 0.0),
        "particle_center": real("particlesource_psin", 100.0 if model in (199, 303, 401) else 1.0),
        "particle_width": real("particlesource_sig", 0.1),
        "heat_center": real("heatsource_psin", 1.0),
        "heat_width": real("heatsource_sig", 0.1),
        "edge_center": real("edgeparticlesource_psin", 0.98),
        "edge_width": real("edgeparticlesource_sig", 0.01),
        "particle_gaussians": _gaussians(nml, "particlesource_gauss"),
        "heat_gaussians": () if model in (401, 750) else _gaussians(nml, "heatsource_gauss"),
    }
    if model in (199, 303, 401):
        parallel = None
        if model in (303, 401):
            tg = _array(nml, "tgnum", (0.0,) * (7 if model == 303 else 8))
            parallel = ParallelFlow(
                tgnum=tg if any(tg) else None,
                visco_par=real("visco_par", 1.0e-5),
                tau_ic=real("tauic", 0.0) or None,
                wdia=_logical(nml, "wdia"),
                visco_par_num=real("visco_par_num", 0.0),
                d_perp_num=real("d_perp_num", 0.0),
                zk_perp_num=real("zk_perp_num", 0.0),
                zk_par_max=k_max,
                zkpar_t_dependent=k_temp,
                normalized_velocity_profile=_logical(nml, "normalized_velocity_profile", True),
                rho_1=p.density.edge,
                rho_min_neg=real("rho_min_neg", -1.0e12),
                corr_neg_dens_coef=_array(nml, "corr_neg_dens_coef", (0.5, 0.5)),
            )
        extra = None
        if modular:
            extra = ModularTransport(
                central_density=central_density,
                v_pinch_gauss=real("v_pinch_gauss", 0.0),
                v_pinch_psin=real("v_pinch_psin", 0.0),
                v_pinch_sig=real("v_pinch_sig", 1.0),
                pinch_table=tables.get("v_pinch"),
                visco_heating=real("visco_heating", 0.0),
                visco_par_heating=real("visco_par_heating", 0.0),
                eta_coul_log_dep=_logical(nml, "eta_coul_log_dep", True),
                visco_old_setup=_logical(nml, "visco_old_setup"),
                t_max_visco=real("t_max_visco", 1.0e99),
                t_min=real("t_min", 1.0e-20),
            )
        return ReducedMHD(
            modular=extra,
            bootstrap=bootstrap,
            parallel=parallel,
            two_temperature=split,
            **common,
            equilibrium=p,
            f0=p.f0,
            ff_coef=p.ffprime.core,
            t_0=p.t0,
            t_1=p.t1,
            t_slope=p.temperature.coefficients[0],
            visco=visc,
            visco_t_dependent=visc_temp,
            zk_par=k_parallel,
            zk_perp=k,
            d_par=d_parallel,
            t_min_neg=real("t_min_neg", -1.0e12),
            t_max_eta_ohm=real("t_max_eta_ohm", 1.0e99),
            corr_neg_temp_coef=_array(nml, "corr_neg_temp_coef", (0.5, 0.5)),
        )
    settings = None
    if modular:
        # In the pinned 750 source the sign is reversed in both the
        # force and the matrix. The Python coefficient is a magnitude.
        growing = common["eta_num"] > 0.0
        if growing:
            warnings.warn(
                "Positive eta_num amplifies magnetic perturbations in JOREK Model 750. "
                "Use negative eta_num in the namelist for dissipation.",
                RuntimeWarning,
                stacklevel=3,
            )
        common["eta_num"] = abs(common["eta_num"])
        settings = FullTransport(
            central_mass=central_mass,
            jorek_hyper_resistivity=growing,
            central_density=central_density,
            t_min=real("t_min", 1.0e-20),
            t_max_visco=real("t_max_visco", 1.0e99),
            t_max_eta_ohm=real("t_max_eta_ohm", 1.0e99),
            eta_coul_log_dep=_logical(nml, "eta_coul_log_dep", True),
            zk_i_perp_num=real("zk_i_perp_num", 0.0),
            zk_e_perp_num=real("zk_e_perp_num", 0.0),
        )
    gas = None
    if neutrals:
        gas = FluidNeutrals(
            d_neutral_x=real("d_neutral_x", 1.0e-5),
            d_neutral_y=real("d_neutral_y", 1.0e-5),
            d_neutral_p=real("d_neutral_p", 1.0e-5),
            dn_perp_num=real("dn_perp_num", 0.0),
            ksi_ion=real("ksi_ion", 1.84e-24),
            nimp_bg=_array(nml, "nimp_bg", (0.0,))[0],
        )
    return FullMHD(
        **common,
        neutrals=gas,
        modular=settings,
        two_temperature=split,
        # Avoid the single-temperature 750 radial-advection matrix error.
        jorek_linearization=not (modular and split is None),
        bootstrap=bootstrap,
        profile=p,
        viscosity=visc,
        viscosity_t_dependent=visc_temp,
        k_parallel=k_parallel,
        k_parallel_max=k_max,
        k_t_dependent=k_temp,
        d_parallel=d_parallel,
        k_perp=k,
        tau_ic=real("tauic", 0.0),
        eta_araz_on=_logical(nml, "eta_araz_on", True),
        eta_araz_simple=_logical(nml, "eta_araz_simple"),
        eta_araz_const=real("eta_araz_const", 0.0),
        tau_ic_araz_on=_logical(nml, "tauic_araz_on", True),
        gamma=real("gamma", 5.0 / 3.0),
        d_perp_num=real("d_perp_num", 0.0),
        k_perp_num=real("zk_perp_num", 0.0),
    )


def load_namelist(
    path,
    model: int | Restart,
    *,
    n_tor=None,
    eqdsk=None,
    eqdsk_edge=0.98,
    ion_fraction=None,
    two_temperature=None,
    neutrals=None,
) -> RunConfiguration:
    """Read a JOREK input for a given model or check it against a restart.

    Geometry, output and Fortran implementation settings do not change a
    loaded mesh. Unused input names are returned to the caller for review.
    Unsupported model extensions are rejected before stepping. With an
    optional GEQDSK object or path, the current drive, temperature and
    toroidal field come from its closed core. Density and rotation retain
    the namelist profiles. Model 401 splits pressure equally by default.
    """
    nml = _group(path)
    state = model if isinstance(model, Restart) else None
    model = state.model if state else model
    if model not in (199, 303, 401, 600, 710, 750) or nml.pop("jorek_model", model) != model:
        raise ValueError("Expected matching Model 199, 303, 401, 600, 710 or 750")
    modular = model in (600, 750)
    reduced_modular = model == 600
    selected = _logical(nml, "with_neutrals") if "with_neutrals" in nml else None
    if neutrals is None:
        neutrals = selected if selected is not None else (state.neutrals if state else False)
    if not isinstance(neutrals, bool):
        raise TypeError("neutrals must be boolean")
    if selected is not None and selected != neutrals:
        raise ValueError("Conflicting neutral settings")
    if neutrals and model != 750:
        raise ValueError(f"Unsupported Model {model} build option with_neutrals")
    if state and state.neutrals != neutrals:
        raise ValueError("Neutral layout disagrees with restart")
    if modular:
        # Ti/Te is a JOREK build choice. Check both the restart width and
        # input profiles before using the matching reduced field layout.
        for key in ("with_impurities", "with_runaways", "with_refluid", "with_re"):
            if _logical(nml, key):
                raise ValueError(f"Unsupported Model {model} build option {key}")
        species_keys = any(k.startswith(("ti_", "te_", "zk_i_", "zk_e_")) for k in nml)
        if two_temperature is None:
            two_temperature = state.layout_model in (401, 750) if state else species_keys
        if not isinstance(two_temperature, bool):
            raise TypeError("two_temperature must be boolean")
        if reduced_modular:
            model = 401 if two_temperature else 303
        else:
            model = 750 if two_temperature else 710
        if state and model != state.layout_model:
            raise ValueError("Modular temperature layout disagrees with restart")
        if (species_keys and not two_temperature) or (
            two_temperature and "t_0" in nml and not species_keys
        ):
            raise ValueError("Modular temperature profiles disagree with the field layout")
    elif two_temperature is not None:
        raise ValueError("two_temperature selects the Model 600 or 750 build only")
    specified = nml.get("n_tor", state.n_tor if state else None)
    if n_tor is not None and specified is not None and n_tor != specified:
        raise ValueError("n_tor disagrees with the requested spectrum")
    n_tor = specified if n_tor is None else n_tor
    if n_tor is not None and _integer(n_tor, "n_tor", 1) % 2 != 1:
        raise ValueError("n_tor must be odd")
    for name in ("n_tor", "n_period", "n_plane"):
        if name in nml:
            value = _integer(nml.pop(name), name, 1)
            if state and value != getattr(state, name):
                raise ValueError(f"{name} disagrees with restart")
    for name in (
        "xpoint",
        "freeboundary",
        "freeboundary_equil",
        "resistive_wall",
        "use_pellet",
        "regrid",
        "refinement",
        "use_epf",
        "grid_to_wall",
        "treat_axis",
        "bc_natural_open",
        "shock_capturing",
        "eta_num_t_dependent",
        "visco_num_t_dependent",
    ):
        if _logical(nml, name):
            raise ValueError(f"Unsupported enabled JOREK option {name}")
    for name in (
        *(("visco_heating", "visco_par_heating", "v_pinch_gauss") if not reduced_modular else ()),
        *(("tgnum",) if model not in (303, 401) else ()),
        "v_pinch",
        *(("d_perp_num", "zk_perp_num") if model == 199 else ()),
        *(("tauic",) if model == 199 else ()),
    ):
        if any(_real(v, name) for v in _numbers(nml.pop(name, 0))):
            raise ValueError(f"Unsupported nonzero {name} in Model {model}")
    blocks = _schedule(nml)
    families = _families(nml, n_tor)
    rmp = _rmp(nml, Path(path).parent, n_tor, state)
    if not _logical(nml, "gmres", True):
        if n_tor is None:
            raise ValueError("Pass a restart or n_tor for a coupled mode solve")
        families = ModeFamilies.coupled(n_tor)
    tables = _tables(nml, Path(path).parent)
    supported = {"rho", "ffprime", "d_perp", "neo", "rot"}
    supported.update(
        {"ti", "te", "zk_i_perp", "zk_e_perp"} if model in (401, 750) else {"t", "zk_perp"}
    )
    if model in (710, 750):
        supported.add("fprofile")
    if reduced_modular:
        supported.add("v_pinch")
    unsupported = tables.keys() - supported
    if unsupported:
        names = ", ".join(sorted(k + "_file" for k in unsupported))
        raise ValueError(
            f"Model {model} cannot evolve {names}. Use read_profile_files to inspect them"
        )
    central_density = _real(nml.pop("central_density", 1.0), "central_density")
    central_mass = _real(nml.pop("central_mass", 2.01410177811), "central_mass")
    r_geo = _real(nml.pop("r_geo", 10.0), "r_geo")
    if r_geo <= 0:
        raise ValueError("r_geo must be positive")
    if central_density <= 0 or central_mass <= 0:
        raise ValueError("central_density and central_mass must be positive")
    physics = _physics(
        nml,
        model,
        tables,
        central_density,
        central_mass,
        eqdsk,
        eqdsk_edge,
        ion_fraction,
        modular=modular,
        neutrals=neutrals,
    )
    rtol = _real(nml.pop("gmres_tol", 1.0e-8), "gmres_tol")
    if not 0 < rtol < 1:
        raise ValueError("gmres_tol must be between 0 and 1")
    newton = None
    if _logical(nml, "use_newton"):
        # In mod_newton_solver the first loop pass performs the predictor.
        # Each subsequent pass starts by checking the previous correction.
        limit = _integer(nml.pop("maxnewton", 20), "maxNewton", 1)
        newton = NewtonOptions(
            rtol=rtol,
            max_iterations=max(1, limit - 1),
            gamma=_real(nml.pop("gamma_newton", 0.5), "gamma_Newton"),
            alpha=_real(nml.pop("alpha_newton", 2.0), "alpha_Newton"),
            jorek_linear_residual=True,
        )
    return RunConfiguration(
        physics,
        blocks,
        families,
        _logical(nml, "restart"),
        _integer(nml.pop("gmres_m", 20), "gmres_m", 1),
        _integer(nml.pop("gmres_max_iter", 200), "gmres_max_iter", 1),
        rtol,
        _integer(nml.pop("iter_precon", 10), "iter_precon"),
        _integer(nml.pop("max_steps_noupdate", 10_000_000), "max_steps_noupdate"),
        _logical(nml, "adaptive_time"),
        tuple(sorted(nml)),
        central_density,
        central_mass,
        r_geo,
        newton,
        rmp,
    )
