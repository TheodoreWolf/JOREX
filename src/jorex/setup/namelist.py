"""Read fixed-boundary JOREK &in1 inputs for reduced and full MHD."""

import math
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import f90nml
import numpy as np

from ..core.fourier import physical_modes, resolve_spectrum
from ..core.layout import SUPPORTED_MODELS, FieldLayout
from ..core.mesh import CellRegion
from ..core.restart import Restart
from ..models.model199 import ParallelFlow, ReducedMHD
from ..models.model710 import FullMHD
from ..physics.adas import read_adas
from ..physics.bootstrap import Bootstrap
from ..physics.cutoffs import HeatCutoffs, TransportCutoffs
from ..physics.impurities import BackgroundImpurity
from ..physics.impurity600 import Impurity600
from ..physics.impurity750 import Impurity750
from ..physics.modular import FullTransport, ModularTransport
from ..physics.neutrals import FluidNeutrals
from ..physics.profiles import (
    Diffusivity,
    EquilibriumProfiles,
    FluxProfile,
    Neoclassical,
    read_profile,
)
from ..physics.rmp import RMP
from ..physics.sheath import Sheath
from ..physics.stabilization import _SHOCK_FIELDS, Stabilization
from ..physics.two_temperature import SpeciesHeat, TwoTemperature
from ..solvers.newton import NewtonOptions
from ..solvers.radial import ModeFamilies
from .eqdsk import GEQDSK, read_eqdsk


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


def _spectrum(
    nml, *, n_tor=None, n_plane=None, n_period=None, modes=None, state=None, startup=False
):
    """Merge the startup arguments or restart metadata with the &in1 spectrum."""

    def setting(key, requested):
        if requested is not None:
            _integer(requested, key, 1)
        if state is not None:
            stored = getattr(state, key)
            if requested is not None and requested != stored:
                raise ValueError(f"{key} disagrees with restart")
            requested = stored
        if key not in nml:
            return requested
        value = _integer(nml.pop(key), key, 1)
        if requested is not None and value != requested:
            raise ValueError(
                f"{key} disagrees with " + ("restart" if state else "the requested spectrum")
            )
        return value

    n_tor = setting("n_tor", n_tor)
    n_period = setting("n_period", n_period) or 1
    n_plane = setting("n_plane", n_plane)

    def checked(items):
        if not items:
            raise ValueError("modes must include the mean")
        return physical_modes(n_tor or 2 * len(items) - 1, n_period, items)

    if modes is not None:
        modes = checked(tuple(modes))
    if "modes" in nml:
        specified = checked(_numbers(nml.pop("modes")))
        if modes is not None and modes != specified:
            raise ValueError("modes disagrees with the requested spectrum")
        modes = specified
    if state is not None:
        if modes is not None and modes != state.mode_numbers:
            raise ValueError("Physical modes disagree with restart")
        modes = state.modes
    if not startup and n_tor is None and modes is None:
        # A standalone physics input can omit the compile-time Fourier width.
        return None, n_plane, n_period, None
    return resolve_spectrum(n_tor, n_plane, n_period, modes)


_PROFILE_NAMES = {
    "rho",
    "rhon",
    "t",
    "te",
    "ti",
    "ffprime",
    "fprofile",
    "d_perp",
    "d_perp_imp",
    "zk_perp",
    "zk_i_perp",
    "zk_e_perp",
    "v_pinch",
    "nimp_bg",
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
            neo=key in {"neo", "nimp_bg"},
            nonnegative=key
            in {
                "t",
                "ti",
                "te",
                "rho",
                "rhon",
                "d_perp",
                "d_perp_imp",
                "zk_perp",
                "zk_i_perp",
                "zk_e_perp",
                "nimp_bg",
            },
        )
    return tables


def read_profile_files(path):
    """Load all recognized tables, including profiles for other JOREK models.

    Keys are lowercased input names without the _file suffix. The neo entry
    contains (amu, aki) and nimp_bg contains both density multipliers.
    """
    return _tables(_group(path), Path(path).parent)


def _diverted_defaults(nml, layout, r_geo):
    """Use the same analytical source for fresh grids and continuation."""
    from .diverted import _profiles, _Solution

    amin = _real(nml.pop("amin", 1.0), "amin")
    ellip = _real(nml.pop("ellip", 1.5), "ellip")
    width = _real(nml.pop("flux_width", 0.1), "flux_width")
    xcase = _integer(nml.get("xcase", 1), "xcase", 1)
    if min(amin, ellip, width) <= 0 or xcase > 3:
        raise ValueError("Expected positive amin, ellip, flux_width and xcase 1, 2 or 3")
    solution = _Solution(r_geo, 0.0, amin, amin * ellip, width, xcase)
    profiles = _profiles(solution, _real(nml.get("f0", 10.0), "F0"))
    nml.setdefault("ff_0", profiles.ffprime.core)
    nml.setdefault("ff_1", profiles.ffprime.edge)
    nml.setdefault("ff_coef", list(profiles.ffprime.coefficients))
    species = ("ti", "te") if layout.two_temperature else ("t",)
    for key in species:
        nml.setdefault(key + "_0", profiles.temperature.core / len(species))
        nml.setdefault(key + "_1", profiles.temperature.edge / len(species))


def _equilibrium(nml, tables, layout: FieldLayout):
    def profile(name, core, edge, slope):
        core = _real(nml.pop(name + "_0", core), name + "_0")
        edge = _real(nml.pop(name + "_1", edge), name + "_1")
        center = 0.0 if name in ("phi", "rhon") else 99.0
        width = 0.01 if name == "rhon" else 1.0
        coef = _array(
            nml, name + "_coef", (slope, 0.0, 0.0, width, center, 0.0, 0.0, width, 0.0, 0.0)
        )
        if name == "rhon" and coef[5:] != (0.0, 0.0, 0.01, 0.0, 0.0):
            raise ValueError("Divertor rhon_coef(6:10) profiles are unsupported")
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
        if layout.model == 199:
            raise ValueError("Model 199 has no parallel or toroidal velocity")
        rotation = FluxProfile(core, edge, coef, table=tables.get("rot"))
    potential = None
    if "phi" in tables or any(k in nml for k in ("phi_0", "phi_1", "phi_coef")):
        if layout.full_mhd:
            raise ValueError("Phi profiles require a reduced model with a stream function")
        potential = profile("phi", 0.0, 0.0, 0.0)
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
        profile("ti", 5e-7, 5e-9, -1.0)
        if layout.two_temperature
        else profile("t", 1e-6, 1e-8, -1.0),
        profile("ff", 1.0, 0.0, -1.0),
        profile("te", 5e-7, 5e-9, -1.0) if layout.two_temperature else None,
        rotation,
        fprofile,
        potential,
        profile("rhon", 0.0, 0.0, 0.0) if layout.model == 600 and layout.neutrals else None,
    )


def _diffusivity(nml, tables, name, layout: FieldLayout):
    vals = _array(nml, name, (1.0e-5, 0.0, 0.0, 99.0, 99.0, 0.0))
    table = tables.get(name)
    if table is not None:
        return vals[0], Diffusivity(table=table)
    if not vals[1]:
        return vals[0], None
    return vals[0], Diffusivity(
        *vals[1:5], vals[5] if layout.full_mhd or name == "d_perp_imp" else 0.0
    )


def _gaussians(nml, name):
    amps = _array(nml, name, (0.0,) * 5)
    centers = _array(nml, name + "_psin", (0.9,) * 5)
    widths = _array(nml, name + "_sig", (0.1,) * 5)
    return tuple(p for p in zip(amps, centers, widths, strict=True) if p[0])


def _transport_cutoffs(real, layout, xpoint):
    if not xpoint and not layout.modular:
        return None

    def pair(name, default):
        return real(name + "_thresh", 0.0), real(name, default)

    # In 401, a common perpendicular replacement applies independently to Ti and Te.
    shared = pair("zk_prof_neg", 1e-5) if layout.model == 401 else None

    def channel(label=""):
        key = f"t{label}_min_zkpar"
        minimum = real(key, -1.0e12) if layout.model != 199 else -1.0e12
        prefix = f"zk_{label}_" if label and layout.modular else "zk_"
        options = {}
        if not layout.full_mhd:
            options["perpendicular"] = shared or pair(prefix + "prof_neg", 1e-5)
        if layout.modular:
            options["parallel"] = pair(prefix + "par_neg", 1e-3)
        return HeatCutoffs(None if minimum < -1e10 else minimum, **options)

    settings = {}
    if not layout.modular and layout.model != 199:
        settings["t_min"] = real("t_min", 1.0e-20)
    if not layout.full_mhd:
        threshold, replacement = pair("d_prof_neg", 1.0e-5)
        if layout.model == 600 and not layout.impurities:
            # Without impurities, total and main-ion densities coincide.
            threshold = max(threshold, real("d_prof_tot_neg_thresh", 0.0))
        settings["density"] = (threshold, replacement)
    if layout.two_temperature:
        settings["heat"] = channel("i")
        settings["electron"] = channel("e")
    else:
        settings["heat"] = channel()
    return TransportCutoffs(**settings)


def _hyper_tanh(nml, name):
    amplitude = _real(nml.pop(name, 0.0), name)
    center = _real(nml.pop(name + "_psin", 0.3), name + "_psin")
    width = _real(nml.pop(name + "_sig", 0.1), name + "_sig")
    return (amplitude, center, width) if amplitude else None


def _impurities600(nml, directory, tables, layout, gas, real):
    count = _integer(nml.pop("n_adas", 1), "n_adas", 1)
    if count > 5:
        raise ValueError("n_adas must be at most five")
    main = _integer(nml.pop("index_main_imp", int(layout.impurities)), "index_main_imp")
    if layout.impurities and main != 1:
        # construct_imp_charge_states always uses imp_cor(1).
        raise ValueError("Model 600 with_impurities requires index_main_imp=1")
    if not layout.impurities and main:
        raise ValueError("A nonzero index_main_imp requires an evolving impurity field")
    use_adas = _logical(nml, "use_imp_adas", True) or layout.impurities
    if not use_adas and count != 1:
        raise ValueError("Multiple background impurities require use_imp_adas")
    densities = _array(nml, "nimp_bg", (0.0,) * count)
    if min(densities) < 0:
        raise ValueError("Expected nonnegative nimp_bg")
    symbols = _numbers(nml.pop("imp_type", []))
    profiles = _numbers(nml.pop("nimp_bg_profile_type", []))
    if len(profiles) > count or len(symbols) > count:
        raise ValueError("Too many imp_type or nimp_bg_profile_type entries for n_adas")
    profiles += [0] * (count - len(profiles))
    for i, entry in enumerate(profiles):
        index = _integer(0 if entry is None else entry, "nimp_bg_profile_type")
        if index > 2 or (index and "nimp_bg" not in tables):
            raise ValueError("Use nimp_bg_profile_type=0, or 1 or 2 with nimp_bg_file")
        profiles[i] = tables["nimp_bg"][index - 1] if index else None
    folder = nml.pop("adas_dir", "")
    if not isinstance(folder, str):
        raise TypeError("Expected a directory name for adas_dir")
    if not layout.impurities and not any(densities):
        return None, ()
    if not layout.impurities and not densities[0]:
        raise ValueError("JOREK initializes ADAS only when nimp_bg(1) is positive")
    if len(symbols) != count or not all(isinstance(s, str) for s in symbols):
        raise ValueError("Expected one imp_type per ADAS species for nimp_bg or with_impurities")
    active = None
    result = []
    if layout.impurities:
        if not math.isclose(real("gamma", 5.0 / 3.0), 5.0 / 3.0, rel_tol=1.0e-12):
            raise ValueError("Model 600 with_impurities requires gamma=5/3")
        base, shape = _diffusivity(nml, tables, "d_perp_imp", layout)
        active = Impurity600(
            table=read_adas(directory / folder.strip(), symbols[0].strip(), ionization=True),
            d_perp=base,
            diffusivity=shape,
            d_par=real("d_par_imp", 0.0),
            dn_perp_num=gas.dn_perp_num if gas else real("dn_perp_num", 0.0),
            constant_source=real("constant_imp_source", 0.0),
            density_threshold=real("d_prof_imp_neg_thresh", -1.0e3),
            total_threshold=real("d_prof_tot_neg_thresh", 0.0),
        )
    for density, symbol, profile in zip(
        densities[main:], symbols[main:], profiles[main:], strict=True
    ):
        if not use_adas and symbol.strip() != "Ar":
            raise ValueError("Only imp_type='Ar' supports use_imp_adas=.false.")
        data = read_adas(directory / folder.strip(), symbol.strip()) if use_adas else None
        result.append(BackgroundImpurity(density, data, profile))
    return active, tuple(result)


def _impurity750(nml, directory, tables, layout, gas):
    count = _integer(nml.pop("n_adas", 1), "n_adas", 1)
    main = _integer(nml.pop("index_main_imp", 1), "index_main_imp", 1) - 1
    if count > 5 or main >= count:
        raise ValueError("Expected 1 <= index_main_imp <= n_adas <= 5")
    densities = _array(nml, "nimp_bg", (0.0,) * count)
    if min(densities) < 0:
        raise ValueError("Expected nonnegative nimp_bg")
    symbols = _numbers(nml.pop("imp_type", []))
    if len(symbols) != count or not all(isinstance(s, str) for s in symbols):
        raise ValueError("with_impurities requires one imp_type per ADAS species")
    symbols = [s.strip() for s in symbols]
    folder = nml.pop("adas_dir", "")
    if not isinstance(folder, str):
        raise TypeError("Expected a directory name for adas_dir")
    path = directory / folder.strip()
    use_adas = _logical(nml, "use_imp_adas", True)
    if not use_adas and symbols != ["Ar"]:
        raise ValueError("Only one Ar species supports use_imp_adas=.false.")
    if any(_numbers(nml.pop("nimp_bg_profile_type", []))):
        raise ValueError("Model 750 uses uniform background species only")
    # mod_impurity initializes all tables, even with zero background densities.
    data = [read_adas(path, symbol, ionization=i in (0, main)) for i, symbol in enumerate(symbols)]
    if use_adas:
        backgrounds = tuple(
            BackgroundImpurity(densities[i], data[i]) for i in range(count) if i != main
        )
    else:
        backgrounds = (BackgroundImpurity(densities[0], None),)
    d, profile = _diffusivity(nml, tables, "d_perp_imp", layout)
    return Impurity750(
        table=data[main],
        charge_table=data[0] if main else None,
        backgrounds=backgrounds,
        d_perp_imp=d,
        diffusivity=profile,
        d_par_imp=_real(nml.pop("d_par_imp", 0.0), "d_par_imp"),
        dn_perp_num=gas.dn_perp_num if gas else _real(nml.pop("dn_perp_num", 0.0), "dn_perp_num"),
        ne_si_min=_real(nml.pop("ne_si_min", 1.0e18), "ne_si_min"),
        te_ev_min=_real(nml.pop("te_ev_min", 5.0), "te_ev_min"),
        constant_imp_source=_real(nml.pop("constant_imp_source", 0.0), "constant_imp_source"),
    )


def _physics(
    nml,
    layout: FieldLayout,
    directory,
    tables,
    central_density,
    central_mass,
    eqdsk,
    eqdsk_edge,
    ion_fraction,
    xpoint,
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
    p = _equilibrium(nml, tables, layout)
    bootstrap = None
    if _logical(nml, "bootstrap"):
        if layout.layout_model not in (303, 401, 710):
            raise ValueError(f"Unsupported bootstrap in Model {layout.model}")
        bootstrap = Bootstrap(central_density, real("bootstrap_psin_cutoff", 0.9995), jorek=True)
    if eqdsk is not None:
        if p.fprofile is not None:
            raise ValueError("Choose either an EQDSK or Fprofile_file for the magnetic field")
        if not isinstance(eqdsk, GEQDSK):
            eqdsk = read_eqdsk(eqdsk)
        if ion_fraction is not None and not layout.two_temperature:
            raise ValueError("An ion fraction applies only to a two-temperature model")
        if layout.two_temperature and ion_fraction is None:
            ion_fraction = 0.5
        closed = eqdsk.closed_profiles(
            edge=eqdsk_edge, density=p.density, ion_fraction=ion_fraction, rotation=p.rotation
        )
        p = replace(closed, potential=p.potential, neutral_density=p.neutral_density)
    elif ion_fraction is not None or eqdsk_edge != 0.98:
        raise ValueError("Choose an EQDSK file before setting its flux edge or ion fraction")
    d, d_shape = _diffusivity(nml, tables, "d_perp", layout)
    k, k_shape = (
        (0.0, None) if layout.two_temperature else _diffusivity(nml, tables, "zk_perp", layout)
    )
    split = None
    if layout.two_temperature:
        if layout.model != 600:
            centers = _array(nml, "heatsource_gauss_psin", (0.9,) * 5)
            widths = _array(nml, "heatsource_gauss_sig", (0.1,) * 5)

        def species(label, profile):
            base, shape = _diffusivity(nml, tables, f"zk_{label}_perp", layout)
            amps = _array(nml, f"heatsource_gauss_{label}", (0.0,) * 5)
            if layout.model == 600:
                x = _array(nml, f"heatsource_gauss_{label}_psin", (0.9,) * 5)
                sig = _array(nml, f"heatsource_gauss_{label}_sig", (0.1,) * 5)
                center = real(f"heatsource_{label}_psin", 1.0)
                width = real(f"heatsource_{label}_sig", 0.1)
            else:
                x, sig = centers, widths
                center = width = None
            peaks = tuple(v for v in zip(amps, x, sig, strict=True) if v[0])
            return SpeciesHeat(
                profile.core,
                real(f"zk_{label}_par", 1.0),
                base,
                real(f"heatsource_{label}", 5.0e-8),
                peaks,
                shape,
                heat_center=center,
                heat_width=width,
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
    k_parallel = 0.0 if layout.two_temperature else real("zk_par", 1.0)
    d_parallel = real("d_par", 0.0)
    linear = _logical(nml, "linear_run") | _logical(nml, "keep_n0_const")
    neo = None
    if _logical(nml, "neo"):
        if layout.model == 199:
            raise ValueError("Model 199 does not include neoclassical friction")
        neo = Neoclassical(
            real("amu_neo_const", 0.0), real("aki_neo_const", 0.0), tables.get("neo")
        )
    elif "neo" in tables:
        raise ValueError("neo_file requires NEO=.true.")
    background = (
        _array(nml, "nimp_bg", (0.0,))[0] if layout.model == 750 and not layout.impurities else 0.0
    )
    gas = None
    if layout.neutrals:
        gas = FluidNeutrals(
            d_neutral_x=real("d_neutral_x", 1.0e-5),
            d_neutral_y=real("d_neutral_y", 1.0e-5),
            d_neutral_p=real("d_neutral_p", 1.0e-5),
            dn_perp_num=real("dn_perp_num", 0.0),
            ksi_ion=real("ksi_ion", 1.84e-24),
            nimp_bg=background,
        )
        if layout.model == 600:
            for key in ("old_deuterium_atomic", "deuterium_adas", "deuterium_adas_1e20"):
                if _logical(nml, key):
                    raise ValueError(f"Unsupported Model 600 neutral option {key}")
            if real("delta_n_convection", 0.0):
                raise ValueError("Diffusive Model 600 neutrals require delta_n_convection=0")
            if not math.isclose(real("gamma", 5.0 / 3.0), 5.0 / 3.0, rel_tol=1.0e-12):
                raise ValueError("Model 600 neutrals require gamma=5/3")
    common = {
        "cutoffs": _transport_cutoffs(real, layout, xpoint),
        "neutrals": gas,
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
        "heat": 0.0 if layout.two_temperature else real("heatsource", 1.0e-7),
        "edge_particles": real("edgeparticlesource", 0.0),
        "particle_center": real("particlesource_psin", 100.0 if not layout.full_mhd else 1.0),
        "particle_width": real("particlesource_sig", 0.1),
        "heat_center": 1.0
        if (layout.model == 600 and layout.two_temperature)
        else real("heatsource_psin", 1.0),
        "heat_width": 0.1
        if (layout.model == 600 and layout.two_temperature)
        else real("heatsource_sig", 0.1),
        "edge_center": real("edgeparticlesource_psin", 0.98),
        "edge_width": real("edgeparticlesource_sig", 0.01),
        "particle_gaussians": _gaussians(nml, "particlesource_gauss"),
        "heat_gaussians": () if layout.two_temperature else _gaussians(nml, "heatsource_gauss"),
    }
    nu_phi_source = real("nu_phi_source", 0.0)
    if layout.full_mhd and nu_phi_source:
        raise ValueError("nu_phi_source requires a reduced model with a stream function")
    if not layout.full_mhd:
        parallel = None
        if layout.has_parallel:
            has_tgnum = "tgnum" in nml
            tg = _array(nml, "tgnum", (0.0,) * layout.n_fields)
            if layout.impurities and "tgnum_rhoimp" in nml:
                scalar = real("tgnum_rhoimp", 0.0)
                if has_tgnum and any(tg):
                    raise ValueError("Conflicting tgnum and tgnum_rhoimp settings")
                tg = (*tg[:-1], scalar)
            parallel = ParallelFlow(
                tgnum=tg if any(tg) else None,
                visco_par=real("visco_par", 1.0e-5),
                tau_ic=real("tauic", 0.0) or None,
                wdia=_logical(nml, "wdia"),
                visco_par_num=real("visco_par_num", 0.0),
                eta_num_t_dependent=_logical(nml, "eta_num_t_dependent"),
                visco_num_t_dependent=_logical(nml, "visco_num_t_dependent"),
                d_perp_num=real("d_perp_num", 0.0),
                zk_perp_num=real("zk_perp_num", 0.0),
                zk_par_max=k_max,
                zkpar_t_dependent=k_temp,
                normalized_velocity_profile=_logical(nml, "normalized_velocity_profile", True),
                rho_1=p.density.edge,
                rho_min_neg=real("rho_min_neg", -1.0e12),
                corr_neg_dens_coef=_array(nml, "corr_neg_dens_coef", (0.5, 0.5)),
            )
        extra = active = None
        if layout.modular:
            active, backgrounds = _impurities600(nml, directory, tables, layout, gas, real)
            cutoff = None
            if not _logical(nml, "keep_current_prof_open", True):
                cutoff = (
                    real("keep_current_psin_cutoff", 0.98),
                    real("keep_current_psin_sig", 0.01),
                    real("keep_current_z_sig", 0.02),
                )
            eta_profile = _array(nml, "eta_num_prof", (0.8, 0.03) + (0.0,) * 8)
            extra = ModularTransport(
                current_cutoff=cutoff,
                central_density=central_density,
                central_mass=central_mass,
                rho_min=real("rho_min", 1.0e-20) if layout.neutrals else 1.0e-20,
                rn0_min=real("rn0_min", 1.0e-8) if layout.neutrals else 1.0e-8,
                impurities=backgrounds,
                ne_si_min=real("ne_si_min", 1.0e18),
                te_ev_min=real("te_ev_min", 5.0),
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
                eta_num_prof=eta_profile[:2] if _logical(nml, "eta_num_psin_dependent") else None,
                d_perp_num_tanh=_hyper_tanh(nml, "d_perp_num_tanh"),
                zk_perp_num_tanh=_hyper_tanh(nml, "zk_perp_num_tanh"),
                zk_i_perp_num=real("zk_i_perp_num", 0.0),
                zk_e_perp_num=real("zk_e_perp_num", 0.0),
                zk_i_perp_num_tanh=_hyper_tanh(nml, "zk_i_perp_num_tanh"),
                zk_e_perp_num_tanh=_hyper_tanh(nml, "zk_e_perp_num_tanh"),
            )
        return ReducedMHD(
            modular=extra,
            impurity=active,
            bootstrap=bootstrap,
            parallel=parallel,
            two_temperature=split,
            **common,
            equilibrium=p,
            nu_phi_source=nu_phi_source,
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
    impurity = _impurity750(nml, directory, tables, layout, gas) if layout.impurities else None
    if layout.modular:
        # Model 750 enters construct_radiation_parameters only through
        # impurities_modeling. Preserve the existing neutral-only fit.
        main = _integer(nml.pop("index_main_imp", 0), "index_main_imp")
        if main or (
            background
            and (
                not layout.neutrals
                or _logical(nml, "use_imp_adas", "adas_dir" in nml)
                or nml.get("imp_type", "Ar") != "Ar"
                or nml.get("n_adas", 1) != 1
            )
        ):
            raise ValueError("Model 750 ADAS radiation requires an evolving impurity field")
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
    return FullMHD(
        **common,
        modular=settings,
        impurity=impurity,
        two_temperature=split,
        # Keep the legacy pure-plasma radial-advection correction. Evolving
        # impurities use the pinned implicit charge and radiation slopes.
        jorek_linearization=layout.impurities
        or not (layout.modular and not layout.two_temperature),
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


_SINGLE_TEMPERATURE_KEYS = frozenset(
    {
        "t_0",
        "t_1",
        "t_coef",
        "t_file",
        "zk_par",
        "zk_perp",
        "zk_perp_file",
        "heatsource",
        "heatsource_gauss",
    }
)
_SPECIES_TEMPERATURE_KEYS = frozenset(
    {
        "ti_0",
        "ti_1",
        "ti_coef",
        "ti_file",
        "te_0",
        "te_1",
        "te_coef",
        "te_file",
        "zk_i_par",
        "zk_e_par",
        "zk_i_perp",
        "zk_e_perp",
        "zk_i_perp_file",
        "zk_e_perp_file",
        "heatsource_i",
        "heatsource_e",
        "heatsource_gauss_i",
        "heatsource_gauss_e",
    }
)
_MODEL600_SPECIES_KEYS = frozenset(
    {
        "zk_i_perp_num",
        "zk_e_perp_num",
        "zk_i_perp_num_tanh",
        "zk_e_perp_num_tanh",
        "heatsource_i_psin",
        "heatsource_e_psin",
        "heatsource_i_sig",
        "heatsource_e_sig",
        "heatsource_gauss_i_psin",
        "heatsource_gauss_e_psin",
        "heatsource_gauss_i_sig",
        "heatsource_gauss_e_sig",
    }
)
_MODEL750_SPECIES_KEYS = frozenset({"zk_i_perp_num", "zk_e_perp_num"})
_UNSUPPORTED_TGNUM_KEYS = (
    "tgnum_psi",
    "tgnum_u",
    "tgnum_zj",
    "tgnum_w",
    "tgnum_rho",
    "tgnum_t",
    "tgnum_ti",
    "tgnum_te",
    "tgnum_vpar",
    "tgnum_rhon",
    "tgnum_nre",
    "tgnum_ar",
    "tgnum_az",
    "tgnum_a3",
)


def _selected_particle_groups(nml):
    """Follow JOREK's explicit group selection, retaining the input slot for errors."""
    ids = _numbers(nml.get("part_groups_in_use", "non"))
    selected = {str(name).rstrip() for name in ids if name is not None}
    explicit = ids and ids[0] is not None and str(ids[0]).rstrip() != "non"
    for index, group in enumerate(_numbers(nml.get("part_group_configs", [])), start=1):
        if group is None:
            continue  # f90nml pads sparse arrays with empty records or None.
        if not isinstance(group, dict):
            raise TypeError(f"Expected a particle group record in part_group_configs({index})")
        if explicit and "id" in group and str(group["id"]).rstrip() not in selected:
            continue
        yield index, group


def _check_charge_exchange(nml, model):
    # Neither modular fluid model has a CX switch. The upstream kinetic
    # switch is nested inside a Fortran array of particle group records.
    for key in ("with_charge_exchange", "charge_exchange", "use_kin_cx"):
        if _logical(nml, key):
            raise ValueError(f"Model {model} has no fluid charge exchange option {key}")

    for index, group in _selected_particle_groups(nml):
        if _logical(dict(group), "use_kin_cx"):
            raise ValueError(
                f"Unsupported kinetic charge exchange in Model {model} "
                f"(part_group_configs({index})%use_kin_cx). "
                "This requires kinetic neutral particles and is incompatible with fluid neutrals."
            )


def _resolve_layout(nml, model, state, two_temperature, neutrals, impurities) -> FieldLayout:
    if model not in SUPPORTED_MODELS or nml.pop("jorek_model", model) != model:
        raise ValueError("Expected matching Model 199, 303, 401, 600, 710 or 750")
    modular = model in (600, 750)
    if modular:
        _check_charge_exchange(nml, model)

    def build_switch(key, value, previous, label):
        selected = _logical(nml, key) if key in nml else None
        if value is None:
            value = selected if selected is not None else previous
        if not isinstance(value, bool):
            raise TypeError(f"{key} must be boolean")
        if selected is not None and selected != value:
            raise ValueError(f"Conflicting {label} settings")
        if value and not modular:
            raise ValueError(f"Unsupported Model {model} build option {key}")
        if state and previous != value:
            raise ValueError(f"{label.capitalize()} layout disagrees with restart")
        return value

    neutrals = build_switch(
        "with_neutrals", neutrals, state.neutrals if state else False, "neutral"
    )
    impurities = build_switch(
        "with_impurities", impurities, state.impurities if state else False, "impurity"
    )
    selected_tite = _logical(nml, "with_tite") if "with_tite" in nml else None
    if modular:
        if model == 600:
            for key in ("with_rho", "with_vpar"):
                if not _logical(nml, key, True):
                    raise ValueError(f"Model 600 requires {key}")
        for key in ("with_runaways", "with_refluid", "with_re"):
            if _logical(nml, key):
                raise ValueError(f"Unsupported Model {model} build option {key}")
        if selected_tite is not None:
            if two_temperature is None:
                two_temperature = selected_tite
            elif selected_tite != two_temperature:
                raise ValueError("Conflicting with_TiTe and two_temperature settings")
        allowed_species = _SPECIES_TEMPERATURE_KEYS | (
            _MODEL600_SPECIES_KEYS if model == 600 else _MODEL750_SPECIES_KEYS
        )
        species_keys = bool(allowed_species.intersection(nml))
        single_keys = bool(_SINGLE_TEMPERATURE_KEYS.intersection(nml))
        if model == 600:
            single_keys |= "zk_perp_num" in nml or "zk_perp_num_tanh" in nml
        if two_temperature is None:
            if state is not None:
                two_temperature = state.layout.two_temperature
            elif species_keys and single_keys:
                raise ValueError("Modular temperature profiles disagree with the field layout")
            else:
                two_temperature = species_keys
        if not isinstance(two_temperature, bool):
            raise TypeError("two_temperature must be boolean")
        if state and two_temperature != state.layout.two_temperature:
            raise ValueError("Modular temperature layout disagrees with restart")
        if (species_keys and not two_temperature) or (two_temperature and single_keys):
            raise ValueError("Modular temperature profiles disagree with the field layout")
    else:
        if two_temperature is not None:
            raise ValueError("two_temperature selects the Model 600 or 750 build only")
        if selected_tite is not None and selected_tite != (model == 401):
            raise ValueError(f"Unsupported Model {model} build option with_TiTe")
    return FieldLayout.for_model(
        model, two_temperature=two_temperature, neutrals=neutrals, impurities=impurities
    )


def _sheath(nml, layout, xpoint):
    enabled = _logical(nml, "bc_natural_open")
    integral = _logical(nml, "mach_one_bnd_integral", enabled)
    smooth = _logical(nml, "vpar_smoothing")
    line_keys = (
        "neutral_line_source",
        "neutral_line_r_start",
        "neutral_line_z_start",
        "neutral_line_r_end",
        "neutral_line_z_end",
    )
    has_lines = any(key in nml for key in line_keys)
    if (has_lines or "neutral_reflection" in nml) and (
        not enabled or not layout.neutrals or layout.model != 600
    ):
        raise ValueError(
            "Neutral target fluxes require bc_natural_open and Model 600 with fluid neutrals"
        )
    if not enabled:
        if integral or smooth:
            raise ValueError("Integral Mach-one outflow and smoothing require bc_natural_open")
        return None
    if not xpoint or layout.model not in (303, 401, 600):
        raise ValueError("bc_natural_open requires diverted Model 303, 401 or 600")
    if _logical(nml, "no_mach1_bc") or not _logical(nml, "with_vpar", True):
        raise ValueError("Nodal and integral Mach-one targets require parallel flow and Mach one")
    if "bcs" in nml:
        raise ValueError("Individual bcs overrides are unsupported for labeled targets")
    gamma = 5.0 / 3.0
    if _real(nml.pop("gamma", gamma), "gamma") != gamma:
        raise ValueError("Reduced MHD requires gamma=5/3")
    if not smooth and "vpar_smoothing_coef" in nml:
        raise ValueError("vpar_smoothing_coef requires vpar_smoothing")
    coeff = _array(nml, "vpar_smoothing_coef", (0.01, 0.0, 0.0)) if smooth else None
    sources = ()
    if has_lines:
        arrays = [
            _array(nml, key, (default,) * 10)
            for key, default in zip(line_keys, (0.0, 1e20, 1e20, 2e20, 2e20), strict=True)
        ]
        sources = tuple(s for s in zip(*arrays, strict=True) if s[0])

    def optional(name):
        return _real(nml.pop(name), name) if name in nml else None

    def transmission(suffix, scale, kinetic):
        internal = optional("gamma_sheath" + suffix)
        stangeby = optional("gamma" + suffix + "_stangeby")
        if stangeby is None:
            return internal
        if internal is not None:
            raise ValueError("Specify either JOREK or Stangeby sheath coefficients per species")
        return (gamma - 1) * (scale * stangeby - 1 - kinetic)

    return Sheath(
        gamma_sheath=transmission("", 0.5, gamma / 2),
        gamma_sheath_i=transmission("_i", 1.0, gamma),
        gamma_sheath_e=transmission("_e", 1.0, 0.0),
        density_reflection=_real(nml.pop("density_reflection", 0.0), "density_reflection"),
        min_sheath_angle=optional("min_sheath_angle"),
        vpar_smoothing_coef=coeff,
        mach_one_bnd_integral=integral,
        neutral_reflection=optional("neutral_reflection"),
        neutral_line_sources=sources,
    )


def _stabilization(nml, layout):
    sc = _logical(nml, "use_sc")
    vms = _logical(nml, "use_vms")
    if not (sc or vms):
        return None
    if sc and vms:
        raise ValueError("Combined use_sc and use_vms is unsupported")
    switch = "use_sc" if sc else "use_vms"
    if layout.model != 750 or layout.neutrals or layout.impurities:
        raise ValueError(f"{switch} requires Model 750 without extra species")
    if sc:
        values = {name: _real(nml.pop(name, 0), name) for name in _SHOCK_FIELDS}
        if not any(values.values()):
            raise ValueError("use_sc requires nonzero shock capturing coefficients")
        cfg = Stabilization(**values, add_sources_in_sc=_logical(nml, "add_sources_in_sc"))
    else:
        names = [f"vms_coeff_{field.lower()}" for field in layout.fields]
        coefficients = tuple(_real(nml.pop(k, 0), k) for k in names)
        if not any(coefficients):
            raise ValueError("use_vms requires nonzero VMS coefficients")
        cfg = Stabilization(vms=coefficients)
    for key in tuple(nml):
        # The pinned JOREK matrix gate is use_sc even when use_vms is false.
        # A residual VMS coefficient would change that implicit operator.
        unused = (sc and key.endswith("_sc_num")) or key.startswith("vms_coeff_")
        if unused and _real(nml.pop(key), key) != 0:
            raise ValueError(f"Unsupported nonzero {key} with {switch}")
    cfg.validate(layout)
    return cfg


def load_namelist(
    path,
    model: int | Restart,
    *,
    n_tor=None,
    n_plane=None,
    n_period=None,
    modes=None,
    eqdsk=None,
    eqdsk_edge=0.98,
    ion_fraction=None,
    two_temperature=None,
    neutrals=None,
    impurities=None,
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
    layout = _resolve_layout(
        nml, state.model if state else model, state, two_temperature, neutrals, impurities
    )
    n_tor, _, _, _ = _spectrum(
        nml, n_tor=n_tor, n_plane=n_plane, n_period=n_period, modes=modes, state=state
    )
    diverted = state is not None and state.regions is not None
    xpoint = _logical(nml, "xpoint", diverted)
    if state is not None and xpoint != diverted:
        raise ValueError("xpoint disagrees with restart topology")
    if diverted:
        lower = CellRegion.LOWER_PRIVATE in state.regions
        upper = CellRegion.UPPER_PRIVATE in state.regions
        xcase = int(lower) + 2 * int(upper)
        if _integer(nml.setdefault("xcase", xcase), "xcase", 1) != xcase:
            raise ValueError("xcase disagrees with restart topology")
    if xpoint:
        wall_file = nml.pop("wall_file", "none")
        if not isinstance(wall_file, str):
            raise TypeError("Expected a filename for wall_file")
        if (
            _integer(nml.pop("n_wall_blocks", 0), "n_wall_blocks")
            or _integer(nml.pop("n_limiter", 0), "n_limiter")
            or wall_file.strip().lower() not in ("", "none")
        ):
            raise ValueError("Analytic xpoint grids do not accept external walls or limiter tables")
        if not diverted:
            for key in ("n_open", "n_leg", "n_private"):
                if _integer(nml.get(key, 0), key) == 0:
                    raise ValueError(f"xpoint requires positive {key}")
    if _logical(nml, "grid_to_wall") and not xpoint:
        raise ValueError("grid_to_wall requires xpoint")

    # JOREK selects kinetic runaway coupling per particle group. A group
    # requests particle evolution even when starting without a restart.
    def requests_runaways(group):
        return (
            str(group.get("coupling_scheme", "")).strip().lower() == "rep"
            or str(group.get("init_function", "")).strip().lower() == "re_gaussian"
        )

    if (
        _logical(nml, "use_rep")
        or requests_runaways(nml)
        or any(requests_runaways(group) for _, group in _selected_particle_groups(nml))
    ):
        raise ValueError(
            "The fluid namelist does not configure kinetic runaway particles (rep). "
            "For Model 600 use RunawayTracker or supply prescribed RunawayMoments"
        )
    explicit_using_spi = "using_spi" in nml
    for name in ("using_spi", "jet_mgi", "asdex_mgi"):
        if _logical(nml, name):
            raise ValueError(f"Unsupported impurity injection option {name}")
    spi_counts = [_integer(v, "n_spi") for v in _numbers(nml.pop("n_spi", [])) if v is not None]
    if any(spi_counts) and not explicit_using_spi and layout.model == 750 and layout.impurities:
        raise ValueError("Model 750 impurity injection by SPI is unsupported")
    if any(_real(v, "ns_amplitude") for v in _numbers(nml.pop("ns_amplitude", 0)) if v is not None):
        raise ValueError("Unsupported nonzero impurity injection option ns_amplitude")
    stabilization = _stabilization(nml, layout)
    for name in (
        "freeboundary",
        "freeboundary_equil",
        "resistive_wall",
        "use_pellet",
        "regrid",
        "refinement",
        "use_epf",
        "restart_particles",
        "init_particles_only",
        "treat_axis",
        "shock_capturing",
        *(("eta_num_t_dependent", "visco_num_t_dependent") if not layout.has_parallel else ()),
        *(("eta_num_psin_dependent",) if layout.model != 600 else ()),
    ):
        if _logical(nml, name):
            raise ValueError(f"Unsupported enabled JOREK option {name}")
    for name in (
        *(
            ("d_perp_num_tanh", "zk_perp_num_tanh", "zk_i_perp_num_tanh", "zk_e_perp_num_tanh")
            if layout.model != 600
            else ()
        ),
        *(("zk_i_perp_num", "zk_e_perp_num") if not layout.modular else ()),
        *(("visco_heating", "visco_par_heating", "v_pinch_gauss") if layout.model != 600 else ()),
        *(("tgnum",) if layout.full_mhd or not layout.has_parallel else ()),
        *_UNSUPPORTED_TGNUM_KEYS,
        *(("tgnum_rhoimp",) if not (layout.model == 600 and layout.impurities) else ()),
        "visco_par_par",
        "implicit_heat_source",
        "v_pinch",
        *(("d_perp_num", "zk_perp_num") if layout.model == 199 else ()),
        *(("tauic",) if layout.model == 199 else ()),
    ):
        if any(_real(v, name) for v in _numbers(nml.pop(name, 0)) if v is not None):
            raise ValueError(f"Unsupported nonzero {name} in Model {layout.model}")
    blocks = _schedule(nml)
    families = _families(nml, n_tor)
    rmp = _rmp(nml, Path(path).parent, n_tor, state)
    if not _logical(nml, "gmres", True):
        if n_tor is None:
            raise ValueError("Pass a restart or n_tor for a coupled mode solve")
        families = ModeFamilies.coupled(n_tor)
    tables = _tables(nml, Path(path).parent)
    unsupported = tables.keys() - layout.supported_profiles
    if unsupported:
        names = ", ".join(sorted(k + "_file" for k in unsupported))
        raise ValueError(
            f"Model {layout.model} cannot evolve {names}. Use read_profile_files to inspect them"
        )
    central_density = _real(nml.pop("central_density", 1.0), "central_density")
    central_mass = _real(nml.pop("central_mass", 2.01410177811), "central_mass")
    r_geo = _real(nml.pop("r_geo", 10.0), "r_geo")
    if r_geo <= 0:
        raise ValueError("r_geo must be positive")
    if central_density <= 0 or central_mass <= 0:
        raise ValueError("central_density and central_mass must be positive")
    if xpoint:
        if eqdsk is not None:
            raise ValueError(
                "xpoint grids require an analytic equilibrium, incompatible with EQDSK"
            )
        _diverted_defaults(nml, layout, r_geo)
        nml.pop("xcase", None)
    sheath = _sheath(nml, layout, xpoint)
    physics = _physics(
        nml,
        layout,
        Path(path).parent,
        tables,
        central_density,
        central_mass,
        eqdsk,
        eqdsk_edge,
        ion_fraction,
        xpoint,
    )
    if stabilization is not None:
        physics = replace(physics, stabilization=stabilization)
    if sheath is not None:
        physics = replace(physics, sheath=sheath)
        if rmp is not None or nml.get("use_newton", False):
            raise ValueError("Sheath targets do not support RMP drive or Newton corrections")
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
