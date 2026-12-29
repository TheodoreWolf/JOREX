"""DD4 plasma_profiles exchange using JOREK's cubic RZ × Fourier GGD layout."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from xml.etree.ElementTree import Element, tostring

import numpy as np

from ..core.flux import limiter_edges
from ..core.fourier import physical_modes
from ..core.layout import check_real
from ..core.sampling import _validate
from ..diagnostics.synthetic import synthetic_chord, thomson_profiles
from ..physics.two_temperature import _AMU, _CHARGE, _MU_ZERO


def _imas():
    try:
        import imas
    except ImportError as exc:
        raise ImportError("Install jorex[imas] for IMAS IDS exchange") from exc
    return imas


@dataclass(frozen=True)
class ProfileUnits:
    """JOREK central density (10²⁰ m⁻³), central mass (u) and reduced-model F0 (T m).

    Supply impurity=(mass number, nuclear charge) for a single impurity fluid.
    """

    central_density: float
    central_mass: float
    f0: float | None = None
    impurity: tuple[int, int] | None = None

    def __post_init__(self):
        check_real(self.central_density, "central_density", positive=True)
        check_real(self.central_mass, "central_mass", positive=True)
        if self.impurity is not None:
            a, z = self.impurity
            if type(a) is not int or type(z) is not int or not 1 <= z <= a:
                raise ValueError("Expected impurity (A, Z) with integer A >= Z >= 1")

    @property
    def mass_density(self):
        return self.central_density * 1e20 * self.central_mass * _AMU

    @property
    def time(self):
        return np.sqrt(_MU_ZERO * self.mass_density)

    def check(self, state):
        _validate(state, self.f0)
        if state.impurities != (self.impurity is not None):
            raise ValueError("Impurity specification must match the profile layout")
        if state.mode_numbers != physical_modes(state.n_tor, state.n_period):
            raise ValueError("The JOREK GGD convention requires consecutive Fourier modes")
        if state.refinement is not None:
            raise ValueError("The JOREK GGD convention does not store hanging-node constraints")


def _boundary_nodes(state):
    # Collapsed polar-axis edges and duplicate tangent frames on patch
    # interfaces can each have only one incidence without touching the wall.
    cells, sides = np.nonzero(limiter_edges(state))
    return state.vertex[cells[:, None], (sides[:, None] + np.arange(2)) % 4] + 1


def _write_grid(grid, state):
    grid.identifier.name = "JOREK mesh"
    grid.identifier.index = 0
    grid.space.resize(2)
    rz, tor = grid.space
    rz.coordinates_type.resize(2)
    rz.coordinates_type[0].index = 4
    rz.coordinates_type[1].index = 3
    rz.geometry_type.index = 0
    rz.objects_per_dimension.resize(3)
    nodes, edges, cells = rz.objects_per_dimension
    nodes.object.resize(len(state.x))
    for node, x in zip(nodes.object, state.x, strict=True):
        # IMAS keeps NumPy buffers by reference. An editable IDS must never
        # share coordinate or element arrays with the source restart.
        node.geometry = x[0].copy()
        node.geometry_2d = x.T.copy()
    cells.object.resize(len(state.vertex))
    for cell, v, size in zip(cells.object, state.vertex, state.size, strict=True):
        cell.nodes = v + 1
        cell.geometry_2d = size.T.copy()
    tor.coordinates_type.resize(1)
    tor.coordinates_type[0].index = 5
    tor.identifier.index = 3
    tor.identifier.name = "Toroidal Fourier space"
    tor.geometry_type.index = state.n_period
    tor.objects_per_dimension.resize(1)
    harmonics = tor.objects_per_dimension[0].object
    harmonics.resize(state.n_tor)
    for i, obj in enumerate(harmonics, 1):
        obj.geometry = [float(i)]

    grid.grid_subset.resize(2)
    vertices, boundary = grid.grid_subset
    vertices.identifier.name = "nodes"
    vertices.identifier.index = 1
    vertices.dimension = 1
    boundary.identifier.name = "bnd elements"
    boundary.identifier.index = 44
    boundary.dimension = 2
    exterior = _boundary_nodes(state)
    boundary.element.resize(len(exterior))
    edges.object.resize(len(exterior))
    for entry, edge, pair in zip(boundary.element, edges.object, exterior, strict=True):
        edge.nodes = pair
        entry.object.resize(2)
        for obj, index in zip(entry.object, pair, strict=True):
            obj.dimension = 1
            obj.space = 1
            obj.index = int(index)


def _check_grid(grid, state):
    if len(grid.space) != 2:
        raise ValueError("Expected an RZ × Fourier grid")
    rz, tor = grid.space
    if (
        [int(c.index) for c in rz.coordinates_type] != [4, 3]
        or [int(c.index) for c in tor.coordinates_type] != [5]
        or int(rz.geometry_type.index) != 0
        or int(tor.geometry_type.index) != state.n_period
        or len(rz.objects_per_dimension) != 3
        or len(tor.objects_per_dimension) != 1
    ):
        raise ValueError("Incompatible grid coordinates or periodicity")
    nodes, _, cells = rz.objects_per_dimension
    if not len(grid.grid_subset) or int(grid.grid_subset[0].identifier.index) != 1:
        raise ValueError("Expected nodes in grid subset 1")
    for subset in grid.grid_subset:
        if int(subset.identifier.index) == 44:
            pairs = [sorted(int(obj.index) for obj in e.object) for e in subset.element]
            if sorted(pairs) != sorted(np.sort(_boundary_nodes(state), axis=1).tolist()):
                raise ValueError("Profile boundary does not match the supplied template")
    for actual, expected in (
        (
            [o.geometry for o in tor.objects_per_dimension[0].object],
            np.arange(1, state.n_tor + 1)[:, None],
        ),
        ([o.geometry for o in nodes.object], state.x[:, 0]),
        ([o.geometry_2d for o in nodes.object], state.x.transpose(0, 2, 1)),
        ([o.nodes for o in cells.object], state.vertex + 1),
        ([o.geometry_2d for o in cells.object], state.size.transpose(0, 2, 1)),
    ):
        if not np.array_equal(actual, expected):
            raise ValueError("Profile grid does not match the supplied template")


def _radius_product(values, x, *, divide):
    """Nodal product rule for A3 = R A_phi including both mixed derivative terms."""
    r, rs, rt, rst = x[:, None, :, 0].transpose(2, 0, 1)
    a, b, c, d = values.transpose(2, 0, 1)
    if divide:
        a = a / r
        b, c = (b - rs * a) / r, (c - rt * a) / r
        d = (d - rst * a - rs * c - rt * b) / r
        return np.stack((a, b, c, d), axis=-1)
    return np.stack(
        (a * r, b * r + a * rs, c * r + a * rt, d * r + b * rt + c * rs + a * rst), axis=-1
    )


def _resolve_phi_potential_sign(code_name: str, full_mhd: bool, phi_potential_sign: str | None):
    """Resolve the reduced-MHD electrostatic potential sign convention (+1 or -1)."""
    if phi_potential_sign is not None and phi_potential_sign not in ("physical", "jorek"):
        raise ValueError("Expected phi_potential_sign to be 'physical' or 'jorek'")
    if full_mhd:
        return 1.0
    if code_name == "JOREX":
        if phi_potential_sign == "jorek":
            raise ValueError("JOREX IMAS files use phi_potential_sign='physical'")
        return 1.0
    if phi_potential_sign is None:
        raise ValueError(
            "Foreign reduced-MHD IMAS profiles require explicit "
            "phi_potential_sign ('physical' or 'jorek')"
        )
    return -1.0 if phi_potential_sign == "jorek" else 1.0


def _mappings(state, units, ggd, writing, *, phi_sign: float = 1.0):
    """(field, IDS array, SI factor, vector component) in COCOS 17."""
    yield "rho", ggd.mass_density, units.mass_density, None
    temperature = 1 / (_CHARGE * _MU_ZERO * 1e20 * units.central_density)
    if state.layout.two_temperature:
        yield "Ti", ggd.t_i_average, temperature, None
        yield "Te", ggd.electrons.temperature, temperature, None
    else:
        yield "T", ggd.t_i_average, 0.5 * temperature, None
        yield "T", ggd.electrons.temperature, 0.5 * temperature, None
    if state.full_mhd:
        yield "A3", ggd.a_field, -1, "phi"
        yield "AR", ggd.a_field, 1, "r"
        yield "AZ", ggd.a_field, 1, "z"
        for key, axis, sign in (("uR", "r", 1), ("uZ", "z", 1), ("up", "phi", -1)):
            yield key, ggd.velocity_mass_centre, sign / units.time, axis
    else:
        yield "psi", ggd.psi, -2 * np.pi, None
        # Electrostatic potential is a physical scalar: E = -v x B = -grad(F0*u/t_norm).
        yield "u", ggd.phi_potential, phi_sign * units.f0 / units.time, None
        yield "zj", ggd.r_j_total_phi, 1 / _MU_ZERO, None
        yield "w", ggd.vorticity_over_r, -1 / units.time, "phi"
        if state.layout.has_parallel:
            yield "vpar", ggd.velocity_parallel_over_b_field, 1 / units.time, None
    species = []
    if state.neutrals:
        # The JOREK exporter identifies neutral isotopes with NINT(central_mass).
        # Keep the unrounded mass in the physical normalization.
        mass_number = int(np.floor(units.central_mass + 0.5))
        if mass_number < 1:
            raise ValueError("Neutral isotope mass number must be positive")
        species.append(("rhon", ggd.neutral, mass_number, 1, 1.0))
    if state.impurities:
        a, z = units.impurity
        species.append(("rhoimp", ggd.ion, a, z, units.central_mass / a))
    for key, group, mass, charge, scale in species:
        if writing:
            group.resize(1)
            group[0].element.resize(1)
            group[0].element[0].a = mass
            group[0].element[0].z_n = charge
        elif (
            len(group) != 1
            or len(group[0].element) != 1
            or float(group[0].element[0].a) != mass
            or float(group[0].element[0].z_n) != charge
        ):
            raise ValueError(f"Incompatible species for {key}")
        yield key, group[0].density, 1e20 * units.central_density * scale, None


def _transfer(state, units, ggd, *, writing, phi_sign: float = 1.0):
    n, h, dofs, _ = state.values.shape
    values = state.values if writing else np.empty_like(state.values, dtype=float)
    seen = set()
    for key, array, scale, component in _mappings(state, units, ggd, writing, phi_sign=phi_sign):
        name = "values" if component is None else component
        coeff = "coefficients" if component is None else component + "_coefficients"
        field = values[..., state.fields.index(key)]
        if writing:
            if not len(array):
                array.resize(1)
            obj = array[0]
            obj.grid_index = obj.grid_subset_index = 1
            v = _radius_product(field, state.x, divide=True) if key == "A3" else field
            data = v.transpose(1, 0, 2) * scale
            data[2::2] *= -1  # JOREK and DD4 toroidal angles run in opposite directions.
            packed = data.reshape(h * n, dofs)
            setattr(obj, coeff, packed)
            setattr(obj, name, packed[:, 0].copy())
        else:
            if (
                len(array) != 1
                or int(array[0].grid_index) != 1
                or int(array[0].grid_subset_index) != 1
            ):
                raise ValueError(f"Expected {key} on grid 1, subset 1")
            packed = np.asarray(getattr(array[0], coeff))
            if packed.shape != (n * h, dofs) or not np.array_equal(
                packed[:, 0], getattr(array[0], name)
            ):
                raise ValueError(f"Inconsistent or missing Bézier data for {key}")
            data = packed.reshape(h, n, dofs).transpose(1, 0, 2) / scale
            data[:, 2::2] *= -1
            if key == "A3":
                data = _radius_product(data, state.x, divide=False)
            if key in seen and not np.array_equal(field, data):
                raise ValueError("Unequal ion and electron temperatures in shared-T model")
            field[:] = data
        seen.add(key)
    if seen != set(state.fields) or not np.isfinite(values).all():
        raise ValueError("Incomplete or nonfinite profile data")
    return values


def _parameters(state, units):
    # GGD does not carry the equilibrium toroidal field from the restart.
    # Bind JOREX files to that field and to the reference units used to write them.
    attrs = {
        "model": str(state.model),
        "central_density": str(float(units.central_density)),
        "central_mass": str(float(units.central_mass)),
    }
    if state.full_mhd:
        attrs["fprof_eq_sha256"] = sha256(np.asarray(state.fprof_eq, "<f8").tobytes()).hexdigest()
    else:
        attrs["f0"] = str(float(units.f0))
        attrs["phi_potential_sign"] = "physical"
    return tostring(Element("jorex", attrs), encoding="unicode")


def plasma_profiles_ids(states, units: ProfileUnits):
    """Build an IMAS DD4 plasma_profiles IDS on a fixed JOREK grid."""
    imas = _imas()
    states = tuple(states)
    if not states:
        raise ValueError("Supply at least one state")
    first = states[0]
    units.check(first)
    ids = imas.IDSFactory(version="4.1.1").plasma_profiles()
    ids.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_HETEROGENEOUS
    ids.ids_properties.comment = "JOREX cubic finite elements and real Fourier harmonics"
    ids.code.name = "JOREX"
    ids.code.parameters = _parameters(first, units)
    ids.time = np.array([s.t_now * units.time for s in states])
    if not np.isfinite(ids.time).all() or np.any(np.diff(ids.time) <= 0):
        raise ValueError("Expected strictly increasing finite profile times")
    ids.grid_ggd.resize(1)
    ids.grid_ggd[0].time = float(ids.time[0])
    _write_grid(ids.grid_ggd[0], first)
    ids.ggd.resize(len(states))
    for state, ggd, t in zip(states, ids.ggd, ids.time, strict=True):
        units.check(state)
        if (
            state.layout != first.layout
            or state.n_period != first.n_period
            or state.mode_numbers != first.mode_numbers
            or any(
                not np.array_equal(getattr(state, name), getattr(first, name))
                for name in ("x", "vertex", "size", "fprof_eq")
            )
        ):
            raise ValueError("Mismatched mesh, spectrum or field layout")
        ggd.time = float(t)
        _transfer(state, units, ggd, writing=True)
    ids.validate()
    return ids


def profiles_from_ids(ids, template, units: ProfileUnits, *, phi_potential_sign: str | None = None):
    """Initialize states on a matching template with fresh integrator history.

    For reduced-MHD profiles not written by JOREX, pass
    ``phi_potential_sign="physical"`` (``Phi = +F0*u/t_norm``) or
    ``phi_potential_sign="jorek"`` (pinned ``mod_jorek2IMAS.f90`` sign).
    """
    units.check(template)
    if ids.metadata.name != "plasma_profiles" or not str(
        _imas().util.get_data_dictionary_version(ids)
    ).startswith("4."):
        raise ValueError("Expected a DD4 plasma_profiles IDS")
    code_name = str(ids.code.name)
    if code_name == "JOREX" and str(ids.code.parameters) != _parameters(template, units):
        raise ValueError("Mismatched normalization, equilibrium or model")
    phi_sign = _resolve_phi_potential_sign(code_name, template.full_mhd, phi_potential_sign)
    if len(ids.grid_ggd) != 1 or not len(ids.ggd):
        raise ValueError("Expected a single static grid and at least one profile")
    _check_grid(ids.grid_ggd[0], template)
    times = np.array([float(ggd.time) for ggd in ids.ggd])
    if (
        not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not np.array_equal(times, ids.time)
    ):
        raise ValueError("Inconsistent or unordered profile times")
    states = []
    for t, ggd in zip(times, ids.ggd, strict=True):
        if bool(len(ggd.ion)) != template.impurities or bool(len(ggd.neutral)) != template.neutrals:
            raise ValueError("Incompatible species layout")
        if (
            not template.full_mhd
            and bool(len(ggd.velocity_parallel_over_b_field)) != template.layout.has_parallel
        ):
            raise ValueError("Incompatible reduced-MHD parallel velocity layout")
        states.append(
            replace(
                template,
                values=_transfer(template, units, ggd, writing=False, phi_sign=phi_sign),
                t_now=float(t / units.time),
                index_now=0,
                deltas=np.zeros_like(template.deltas),
                restart_tstep=None,
                initial_flux_width=None,
            )
        )
    return tuple(states)


def write_imas_profiles(path, states, units: ProfileUnits, *, diagnostics=()):
    """Write a new IMAS netCDF file. Refuse to replace an existing file."""
    path = Path(path)
    if path.suffix != ".nc":
        raise ValueError("Use a .nc file for IMAS netCDF exchange")
    if path.exists():
        raise FileExistsError(path)
    ids = plasma_profiles_ids(states, units)
    diagnostics = tuple(diagnostics)
    names = {"plasma_profiles"}
    for diagnostic in diagnostics:
        name = diagnostic.metadata.name
        if name in names or not np.array_equal(diagnostic.time, ids.time):
            raise ValueError("Diagnostic IDSs need unique names and matching profile times")
        names.add(name)
        diagnostic.validate()
    with _imas().DBEntry(str(path), "x", dd_version="4.1.1") as entry:
        entry.put(ids)
        for diagnostic in diagnostics:
            entry.put(diagnostic)


def read_imas_profiles(
    path, template, units: ProfileUnits, *, phi_potential_sign: str | None = None
):
    """Load DD4 GGD slices using the template's mesh, equilibrium and solver metadata."""
    if Path(path).suffix != ".nc":
        raise ValueError("Use a .nc file for IMAS netCDF exchange")
    with _imas().DBEntry(str(path), "r", dd_version="4.1.1") as entry:
        return profiles_from_ids(
            entry.get("plasma_profiles"),
            template,
            units,
            phi_potential_sign=phi_potential_sign,
        )


def synthetic_ids(
    states,
    units: ProfileUnits,
    *,
    chords=None,
    points=None,
    wavelength=None,
    emissivity=None,
    etendue=None,
    electron_density=None,
    order=8,
):
    """Build time-aligned interferometer, polarimeter, bolometer and Thomson IDSs.

    Map channel names to pairs of JOREK (R, Z, phi) points in chords or
    to individual points in points. Wavelength in m enables the polarimeter.
    Emissivity in W/m³ and a common étendue in m² sr enable the bolometer.
    """
    imas = _imas()
    factory = imas.IDSFactory(version="4.1.1")
    states = tuple(states)
    if not states or not (chords or points):
        raise ValueError("Expected states and at least one diagnostic channel")
    if (emissivity is None) != (etendue is None):
        raise ValueError("Bolometry requires both emissivity and etendue")
    if etendue is not None:
        check_real(etendue, "etendue", positive=True)
    if not chords and (wavelength is not None or emissivity is not None):
        raise ValueError("Polarimetry and bolometry require chords")
    times = np.array([s.t_now * units.time for s in states])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing finite diagnostic times")
    for state in states:
        units.check(state)
    result = []

    def prepare(name, count):
        ids = factory.new(name)
        ids.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_HOMOGENEOUS
        ids.code.name = "JOREX"
        ids.time = times.copy()
        result.append(ids)
        if name == "bolometer":
            ids.camera.resize(1)
            ids = ids.camera[0]
            ids.name = "Synthetic chords"
        ids.channel.resize(count)
        return ids.channel

    def position(target, point):
        r, z, phi = point
        target.r, target.z, target.phi = float(r), float(z), -float(phi)

    sampling = {
        "central_density": units.central_density,
        "f0": units.f0,
        "electron_density": electron_density,
    }
    if chords:
        channels = {"interferometer": prepare("interferometer", len(chords))}
        if wavelength is not None:
            channels["polarimeter"] = prepare("polarimeter", len(chords))
        if emissivity is not None:
            channels["bolometer"] = prepare("bolometer", len(chords))
        for i, (label, (first, second)) in enumerate(chords.items()):
            signals = [
                synthetic_chord(
                    s,
                    first,
                    second,
                    wavelength=wavelength,
                    emissivity=emissivity,
                    order=order,
                    **sampling,
                )
                for s in states
            ]
            for kind, group in channels.items():
                channel = group[i]
                channel.name = label
                position(channel.line_of_sight.first_point, first)
                position(channel.line_of_sight.second_point, second)
                if kind == "interferometer":
                    channel.n_e_line.data = [sig.line_density for sig in signals]
                elif kind == "polarimeter":
                    channel.wavelength = wavelength
                    channel.faraday_angle.data = [sig.rotation for sig in signals]
                else:
                    channel.etendue = etendue
                    channel.power.data = [sig.brightness * etendue for sig in signals]
    if points:
        channels = prepare("thomson_scattering", len(points))
        ne, te = np.stack(
            [thomson_profiles(s, list(points.values()), **sampling) for s in states], axis=1
        )
        for i, (label, point) in enumerate(points.items()):
            channels[i].name = label
            position(channels[i].position, point)
            channels[i].n_e.data = ne[:, i]
            channels[i].t_e.data = te[:, i]
    for ids in result:
        ids.validate()
    return tuple(result)
