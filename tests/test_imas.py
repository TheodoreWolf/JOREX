"""Independent COCOS checks and actual IMAS netCDF file round trips."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import load_restart
from jorex.io.imas import (
    ProfileUnits,
    plasma_profiles_ids,
    profiles_from_ids,
    read_imas_profiles,
    write_imas_profiles,
)
from jorex.physics.two_temperature import _AMU, _CHARGE, _MU_ZERO

DATA = Path(__file__).parent / "data" / "trajectories"


def test_unit_guards():
    with pytest.raises(ValueError, match="impurity"):
        ProfileUnits(1, 2, impurity=(2, 3))
    with pytest.raises(ValueError, match="central_density"):
        ProfileUnits(0, 2)
    initial = load_restart(DATA / "wave_303/initial.h5")
    with pytest.raises(ValueError, match="consecutive"):
        ProfileUnits(1, 2, 10).check(
            replace(
                initial,
                n_plane=2 * initial.n_plane,
                modes=tuple(2 * k for k in initial.mode_numbers),
            )
        )


@pytest.mark.parametrize(
    "case",
    ["tearing_199", "wave_303", "exchange_401", "species_600", "linear_710", "neutral_750"],
)
def test_profiles_netcdf(case, tmp_path):
    imas = pytest.importorskip("imas")
    pytest.importorskip("netCDF4")
    initial = load_restart(DATA / case / "initial.h5")
    mixture = case == "species_600"
    if mixture:
        rho = initial.values[..., initial.layout.rho, None]
        values = np.concatenate((initial.values, 0.07 * rho, 0.002 * rho), axis=-1)
        initial = replace(
            initial, values=values, deltas=np.zeros_like(values), impurities=True, neutrals=True
        )
    # Populate all sine, cosine and derivative slots, including weak components.
    rng = np.random.default_rng(720)
    later = replace(
        initial,
        t_now=initial.t_now + 0.025,
        values=initial.values + rng.normal(scale=1e-5, size=initial.values.shape),
    )
    units = ProfileUnits(
        0.72, 2.01410177811, None if initial.full_mhd else 10.0, (20, 10) if mixture else None
    )
    path = tmp_path / "profiles.nc"
    write_imas_profiles(path, [initial, later], units)
    with pytest.raises(FileExistsError):
        write_imas_profiles(path, [initial], units)
    with imas.DBEntry(str(path), "r", dd_version="4.1.1") as db:
        ids = db.get("plasma_profiles")
        ids.validate()
        # Polar-axis edges have two distinct node numbers but zero physical length.
        wall = ids.grid_ggd[0].grid_subset[1]
        assert len(wall.element) == np.count_nonzero(initial.boundary)
        for edge in wall.element:
            a, b = (int(obj.index) - 1 for obj in edge.object)
            assert initial.boundary[a] and initial.boundary[b]
            assert initial.index[a, 0] != initial.index[b, 0]
        g = ids.ggd[1]
        if initial.neutrals:
            assert float(g.neutral[0].element[0].a) == 2.0
        n = len(later.x)
        assert len(g.mass_density[0].values) == n * later.n_tor
        expected = later.values[:, 2, :, later.layout.rho] * (-0.72e20 * units.central_mass * _AMU)
        np.testing.assert_allclose(
            g.mass_density[0].coefficients[2 * n : 3 * n], expected, rtol=1e-14
        )
        if later.full_mhd:
            np.testing.assert_allclose(
                g.a_field[0].phi[:n], -later.values[:, 0, 0, 0] / later.x[:, 0, 0]
            )
        else:
            np.testing.assert_allclose(g.psi[0].values[:n], -2 * np.pi * later.values[:, 0, 0, 0])
            np.testing.assert_allclose(
                g.phi_potential[0].values[:n],
                units.f0 / units.time * later.values[:, 0, 0, 1],
            )
        temp = later.values[:, 0, 0, later.layout.te] / (_CHARGE * _MU_ZERO * 0.72e20)
        np.testing.assert_allclose(
            g.electrons.temperature[0].values[:n],
            temp if later.layout.two_temperature else temp / 2,
        )
    result = read_imas_profiles(path, initial, units)
    for actual, expected in zip(result, (initial, later), strict=True):
        np.testing.assert_allclose(actual.values, expected.values, atol=5e-15, rtol=2e-14)
        assert actual.t_now == pytest.approx(expected.t_now)
        assert actual.index_now == 0 and not np.any(actual.deltas)


def test_phi_potential_matches_physical_exb_sign():
    from types import SimpleNamespace

    from jorex.diagnostics.field_lines import sample_fields
    from jorex.io.imas import _mappings

    state = load_restart(DATA / "wave_303/initial.h5")
    units = ProfileUnits(1.0, 2.0, 10.0)
    dummy = SimpleNamespace(
        mass_density=None,
        t_i_average=None,
        electrons=SimpleNamespace(temperature=None),
        psi=None,
        phi_potential="phi_potential",
        r_j_total_phi=None,
        vorticity_over_r=None,
        velocity_parallel_over_b_field=None,
    )
    factors = {key: scale for key, _, scale, _ in _mappings(state, units, dummy, writing=True)}
    phi_scale = factors["u"]
    assert phi_scale == pytest.approx(units.f0 / units.time)

    # Verify E = -grad(Phi) = -v x B on the poloidal E x B drift for a linear u(R, Z).
    vals = state.values.copy()
    vals[:, :, :, 1] = 0.0
    # u(R, Z) = 2*R - 3*Z -> grad u = (2, -3, 0)
    vals[:, 0, :, 1] = 2.0 * state.x[:, :, 0] - 3.0 * state.x[:, :, 1]
    test_state = replace(state, values=vals)
    sample = sample_fields(test_state, np.array([[10.0, 0.1, 0.0]]), f0=units.f0)
    # Remove parallel velocity from v to isolate poloidal E x B drift.
    b = sample.magnetic[0]
    v = sample.velocity[0] / units.time
    e_vxB = -np.cross(v, b)
    e_grad_phi = -phi_scale * np.array([2.0, -3.0, 0.0])
    np.testing.assert_allclose(e_grad_phi[:2], e_vxB[:2], rtol=1e-12, atol=1e-12)

    # Foreign reduced-MHD files must declare phi_potential_sign explicitly so
    # upstream JOREK files are never silently negated on import.
    from jorex.io.imas import _resolve_phi_potential_sign, _transfer

    assert _resolve_phi_potential_sign("JOREX", False, None) == 1.0
    assert _resolve_phi_potential_sign("JOREX", False, "physical") == 1.0
    assert _resolve_phi_potential_sign("", True, None) == 1.0
    assert _resolve_phi_potential_sign("", False, "physical") == 1.0
    assert _resolve_phi_potential_sign("", False, "jorek") == -1.0
    with pytest.raises(ValueError, match="phi_potential_sign"):
        _resolve_phi_potential_sign("", False, None)
    with pytest.raises(ValueError, match="phi_potential_sign"):
        _resolve_phi_potential_sign("JOREK", False, None)
    with pytest.raises(ValueError, match="physical"):
        _resolve_phi_potential_sign("JOREX", False, "jorek")
    with pytest.raises(ValueError, match="phi_potential_sign"):
        _resolve_phi_potential_sign("JOREK", False, "unknown")

    # Emulate reading a JOREK-exported reduced-MHD slice with negated phi_potential.
    class _Array(list):
        def resize(self, n):
            self[:] = [SimpleNamespace() for _ in range(n)]

    ggd = SimpleNamespace(
        mass_density=_Array(),
        t_i_average=_Array(),
        electrons=SimpleNamespace(temperature=_Array()),
        psi=_Array(),
        phi_potential=_Array(),
        r_j_total_phi=_Array(),
        vorticity_over_r=_Array(),
        velocity_parallel_over_b_field=_Array(),
    )
    # Write with physical sign (+1), manually negate phi_potential to emulate
    # upstream JOREK, and confirm reading with -1 recovers +u while +1 gives -u.
    _transfer(test_state, units, ggd, writing=True, phi_sign=1.0)
    ggd.phi_potential[0].coefficients *= -1.0
    ggd.phi_potential[0].values *= -1.0
    recovered = _transfer(test_state, units, ggd, writing=False, phi_sign=-1.0)
    np.testing.assert_allclose(recovered, test_state.values, rtol=1e-14, atol=1e-14)
    wrong = _transfer(test_state, units, ggd, writing=False, phi_sign=1.0)
    assert np.max(np.abs(test_state.values[..., 1])) > 0
    np.testing.assert_allclose(wrong[..., 1], -test_state.values[..., 1], rtol=1e-14, atol=1e-14)


def test_imas_integrity():
    pytest.importorskip("imas")
    s = load_restart(DATA / "wave_303/initial.h5")
    units = ProfileUnits(1, 2, 10)
    with pytest.raises(ValueError, match="increasing"):
        plasma_profiles_ids([s, s], units)
    ids = plasma_profiles_ids([s], units)
    with pytest.raises(ValueError, match="normalization"):
        profiles_from_ids(ids, s, replace(units, central_density=2))
    with pytest.raises(ValueError, match="grid"):
        profiles_from_ids(ids, replace(s, x=s.x + 1e-3), units)
    with pytest.raises(ValueError, match="physical"):
        profiles_from_ids(ids, s, units, phi_potential_sign="jorek")
    # Foreign reduced-MHD files require explicit phi_potential_sign, and must
    # recover nonzero +u when reading JOREK's negated phi_potential convention
    # while returning -u under physical sign.
    vals_u = s.values.copy()
    vals_u[:, 0, 0, 1] = np.linspace(0.2, 1.4, len(vals_u))
    s_u = replace(s, values=vals_u)
    ids = plasma_profiles_ids([s_u], units)
    ids.code.name = "JOREK"
    with pytest.raises(ValueError, match="phi_potential_sign"):
        profiles_from_ids(ids, s_u, units)
    ids.ggd[0].phi_potential[0].coefficients *= -1
    ids.ggd[0].phi_potential[0].values *= -1
    (jorek_state,) = profiles_from_ids(ids, s_u, units, phi_potential_sign="jorek")
    np.testing.assert_allclose(jorek_state.values, s_u.values, rtol=1e-14, atol=1e-14)
    (phys_state,) = profiles_from_ids(ids, s_u, units, phi_potential_sign="physical")
    np.testing.assert_allclose(phys_state.values[..., 1], -s_u.values[..., 1], rtol=1e-14)
    # Foreign files lack JOREX metadata. Reject inconsistent redundant geometry
    # and make sure a template cannot silently discard a parallel velocity.
    ids = plasma_profiles_ids([s], units)
    ids.code.name = "JOREK"
    geometry = ids.grid_ggd[0].space[0].objects_per_dimension[0].object[0].geometry
    assert not np.shares_memory(geometry, s.x)
    geometry[0] = 0
    with pytest.raises(ValueError, match="grid"):
        profiles_from_ids(ids, s, units, phi_potential_sign="physical")
    ids = plasma_profiles_ids([s], units)
    ids.code.name = "JOREK"
    ids.grid_ggd[0].grid_subset[1].element[0].object[0].index = 0
    with pytest.raises(ValueError, match="boundary"):
        profiles_from_ids(ids, s, units, phi_potential_sign="physical")
    ids = plasma_profiles_ids([s], units)
    ids.code.name = "JOREK"
    ids.ggd[0].velocity_parallel_over_b_field.resize(0)
    with pytest.raises(ValueError, match="parallel velocity"):
        profiles_from_ids(ids, s, units, phi_potential_sign="physical")
    ids = plasma_profiles_ids([s], units)
    ids.ggd[0].psi[0].coefficients[0, 0] += 1.0
    with pytest.raises(ValueError, match="Bézier"):
        profiles_from_ids(ids, s, units)


def test_synthetic_instruments(tmp_path):
    imas = pytest.importorskip("imas")
    pytest.importorskip("netCDF4")
    from jorex.io.imas import synthetic_ids

    state = load_restart(DATA / "wave_303/initial.h5")
    units = ProfileUnits(1.0, 2.0, 10.0)
    first, second = (9.7, 0.2, 0.08), (10.5, 0.25, 0.1)
    states = [state, replace(state, t_now=state.t_now + 1, values=state.values * 1.05)]
    observations = synthetic_ids(
        states,
        units,
        chords={"view": (first, second)},
        points={"core": first},
        wavelength=1e-4,
        emissivity=lambda sample: 4 * np.pi,
        etendue=2e-6,
    )
    path = tmp_path / "instruments.nc"
    write_imas_profiles(path, states, units, diagnostics=observations)
    with imas.DBEntry(str(path), "r", dd_version="4.1.1") as db:
        channel = db.get("interferometer").channel[0]
        assert channel.line_of_sight.first_point.phi == -first[2]
        assert channel.n_e_line.data[1] / channel.n_e_line.data[0] == pytest.approx(1.05)
        ts = db.get("thomson_scattering").channel[0]
        assert ts.t_e.data[1] / ts.t_e.data[0] == pytest.approx(1.05)
        assert np.all(np.abs(db.get("polarimeter").channel[0].faraday_angle.data) > 0)
        power = db.get("bolometer").camera[0].channel[0].power.data
        length = np.sqrt(
            (first[0] - second[0]) ** 2
            + (first[1] - second[1]) ** 2
            + 2 * first[0] * second[0] * (1 - np.cos(first[2] - second[2]))
        )
        np.testing.assert_allclose(power, 2e-6 * length)
