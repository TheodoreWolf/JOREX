"""Fixed cubic traces, moving nulls and force balance at diverted startup."""

import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    BoundaryRegion,
    EquilibriumProfiles,
    FluxProfile,
    NumericalProfile,
    ParallelFlow,
    ReducedMHD,
    Sheath,
    advance,
    diverted_equilibrium,
    harmonic_energies,
    initial_state,
    solve_equilibrium,
)
from jorex.core.flux import _profile_geometry
from jorex.models.model199 import _reduced_current_source
from jorex.physics.transport import vertical_taper
from jorex.setup.diverted import solve_diverted_equilibrium
from jorex.setup.initialization import _Elements
from jorex.solvers.assembly import _fixed_blocks

GRID = (6, 16, 2, 2, 4)


def _pedestal(t0=1.0e-4):
    shape = (0.0, 0.0, 0.0, 0.05, 0.93)
    return EquilibriumProfiles(
        10.0,
        FluxProfile(1.0, 0.5, shape),
        FluxProfile(t0, 0.15 * t0, shape),
        FluxProfile(0.35, 0.35, (0.0, 0.0, 0.0, 1.0, 99.0), (0.015, 0.95, 0.04, True)),
    )


def _check_balance(initial, eq):
    assert eq.iterations > 0
    assert eq.relative_residual < 1.0e-10
    assert eq.axis_flux < eq.boundary_flux
    mesh = eq.mesh
    fixed = _fixed_blocks(mesh)
    trace = np.isin(mesh.index, fixed)
    np.testing.assert_array_equal(eq.psi[trace], initial.psi[trace])
    state = initial_state(eq, tstep=1e-5, n_tor=1, n_plane=1, seeds={})
    axis, boundary, saddles = _profile_geometry(state)
    np.testing.assert_allclose([axis, boundary], [eq.axis_flux, eq.boundary_flux], atol=1e-14)

    # Reassemble both weak equations from the actual mean fields. The current
    # constraint tests j with 1/R, including the free wall-normal derivatives.
    fe = _Elements(mesh)
    coeff = np.empty((fe.n, 2))
    coeff[mesh.index] = state.values[:, 0, :, :3:2]
    flux, current = (fe.value @ coeff).T
    if eq.taper_private:
        source = _reduced_current_source(
            fe.r, flux, axis, boundary, ReducedMHD(equilibrium=eq.profiles), z=fe.z, saddles=saddles
        )
    else:
        source = eq.profiles.current(fe.r, (flux - axis) / eq.width, eq.width, xp=np)
    weight = fe.area / fe.r
    load = fe.value.T @ (weight * np.asarray(source))
    projected = fe.value.T @ (weight * current)
    np.testing.assert_allclose(projected, load, atol=1e-15, rtol=1e-11)
    residual = fe.stiffness(weight) @ coeff[:, 0] + projected
    free = np.ones(fe.n, dtype=bool)
    free[fixed] = False
    assert np.linalg.norm(residual[free]) < 1e-10 * np.linalg.norm(load[free])
    return state, saddles


@pytest.mark.parametrize("xcase", [1, 2, 3])
def test_balance_solovev_profiles(xcase):
    initial = diverted_equilibrium(*GRID, xcase=xcase, n_wall=1)
    before = initial.psi.copy()
    eq = solve_diverted_equilibrium(initial)
    np.testing.assert_array_equal(initial.psi, before)
    assert not initial.taper_private and eq.taper_private
    _, saddles = _check_balance(initial, eq)
    np.testing.assert_array_equal(saddles[:, 2], [xcase != 2, xcase != 1])


@pytest.mark.parametrize("xcase", [1, 3])
def test_pedestal_balance_and_private_domes(xcase):
    profiles = _pedestal()
    initial = diverted_equilibrium(*GRID, xcase=xcase, dpsi_private=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        eq = diverted_equilibrium(
            *GRID, xcase=xcase, dpsi_private=0.1, profiles=profiles, solve_balance=True
        )
    state, saddles = _check_balance(initial, eq)
    assert abs(eq.boundary_flux) > 1e-4
    cell, side = np.where(
        np.isin(state.boundary_regions, [BoundaryRegion.LOWER_DOME, BoundaryRegion.UPPER_DOME])
    )
    dome = np.unique(state.vertex[cell[:, None], (side[:, None] + [0, 1]) % 4])
    s = (eq.psi[:, 0] - eq.axis_flux) / eq.width
    for slot, profile, width in ((4, profiles.density, 0.1), (5, profiles.temperature, 0.05)):
        raw = profile.evaluate(s, eq.width, xp=np)[0]
        span = profile.core - profile.edge
        # These private nodes have the same flux as the hot side of the pedestal.
        assert np.all(raw[dome] > profile.edge + 0.6 * span)
        actual = state.values[:, 0, 0, slot]
        assert np.all(abs(actual[dome] - profile.edge) < 0.02 * span)
        taper = vertical_taper(state.x[:, 0, 1], saddles, width)
        np.testing.assert_allclose(actual, profile.edge + (raw - profile.edge) * taper, rtol=1e-13)


def test_taper_tangents_and_split_temperature():
    initial = diverted_equilibrium(*GRID, xcase=3, dpsi_private=0.1)
    p = _pedestal()
    ion = replace(p.temperature, core=0.4 * p.t0, edge=0.4 * p.t1)
    electron = replace(p.temperature, core=0.6 * p.t0, edge=0.6 * p.t1)
    eq = solve_diverted_equilibrium(
        initial, replace(p, temperature=ion, electron_temperature=electron)
    )
    state = initial_state(eq, model=401, tstep=1e-5, n_tor=1, n_plane=1, seeds={})
    _, _, saddles = _profile_geometry(state)

    # Differentiate the composed profile in local (s,t) coordinates, independently
    # of the nodal chain rule. The height and flux gradients both vary.
    def fields(st):
        s, t = st
        basis = jnp.array([1.0, s, t, s * t])
        flux = (eq.psi @ basis - eq.axis_flux) / eq.width
        z = state.x[..., 1] @ basis
        result = []
        for profile, width in ((p.density, 0.1), (ion, 0.05), (electron, 0.05)):
            value = profile.evaluate(flux, eq.width)[0]
            result.append(profile.edge + (value - profile.edge) * vertical_taper(z, saddles, width))
        return jnp.stack(result, axis=1)

    origin = jnp.zeros(2)
    first = jax.jacfwd(fields)(origin)
    mixed = jax.jacfwd(jax.jacfwd(fields))(origin)[:, :, 0, 1]
    expected = np.stack((fields(origin), first[..., 0], first[..., 1], mixed), axis=1)
    np.testing.assert_allclose(state.values[:, 0][:, :, [4, 5, 7]], expected, atol=1e-12)


def test_direct_f_and_nonzero_separatrix_in_full_mhd():
    initial = diverted_equilibrium(*GRID, dpsi_private=0.1)
    p = _pedestal()
    grid = np.linspace(0.0, 2.0, 41)
    f = NumericalProfile(grid, p.f0 - 0.0035 * (grid - 1.0))
    eq = solve_diverted_equilibrium(initial, replace(p, fprofile=f))
    _check_balance(initial, eq)
    state = initial_state(eq, model=710, tstep=1e-5, n_tor=1, n_plane=1, seeds={})
    # A linear F is exactly representable in the cubic basis.
    expected = -0.0035 * eq.psi / eq.width
    expected[:, 0] += p.f0 + 0.0035 * eq.boundary_flux / eq.width
    np.testing.assert_allclose(state.fprof_eq, expected, atol=1e-8)


def test_untapered_continuation():
    initial = diverted_equilibrium(*GRID, dpsi_private=0.1)
    eq = diverted_equilibrium(
        *GRID, dpsi_private=0.1, profiles=_pedestal(), solve_balance=True, taper_private=False
    )
    assert not eq.taper_private
    state, _ = _check_balance(initial, eq)
    s = (eq.psi[:, 0] - eq.axis_flux) / eq.width
    for slot, profile in ((4, eq.profiles.density), (5, eq.profiles.temperature)):
        np.testing.assert_allclose(state.values[:, 0, 0, slot], profile.evaluate(s, eq.width)[0])
    # Full MHD works with untapered diverted equilibria and rejects tapered ones without fprofile.
    full_untapered = initial_state(eq, model=710, tstep=1e-5, n_tor=1, n_plane=1, seeds={})
    assert np.isfinite(full_untapered.fprof_eq).all()
    tapered = solve_diverted_equilibrium(initial, _pedestal(), taper_private=True)
    with pytest.raises(ValueError, match="tapered diverted equilibrium"):
        initial_state(tapered, model=710, tstep=1e-5, n_tor=1, n_plane=1, seeds={})


@pytest.mark.parametrize("xcase", [1, 3])
def test_model303_initial_transient(xcase):
    profiles = _pedestal(t0=5e-5)
    with pytest.warns(RuntimeWarning, match="do not balance"):
        initial = diverted_equilibrium(
            6, 12, 1, 1, 3, xcase=xcase, dpsi_private=0.1, profiles=profiles
        )
    balanced = solve_diverted_equilibrium(initial)
    physics = ReducedMHD(
        equilibrium=profiles,
        keep_current=True,
        parallel=ParallelFlow(visco_par=1e-7),
        sheath=Sheath(),
        eta=1e-6,
        visco=1e-8,
        eta_t_dependent=False,
        visco_t_dependent=False,
        zk_par=1e-6,
        zk_perp=1e-8,
        d_perp=1e-8,
        t_0=profiles.t0,
        t_1=profiles.t1,
    )

    def transient(eq):
        state = initial_state(eq, model=303, n_tor=1, n_plane=1, seeds={}, tstep=1e-5)
        result, solve = advance(
            state, physics=physics, batch_size=8, device_assembly=False, check_linear_residual=True
        )
        assert solve.linear_residual.relative < 1e-10
        # The sheath launches parallel flow even in equilibrium. Measure the
        # poloidal kinetic energy and the volume norm of the n=0 flux increment.
        fe = _Elements(eq.mesh)
        delta = np.empty(fe.n)
        delta[state.index] = result.deltas[:, 0, :, 0]
        flux = np.sqrt((fe.area * fe.r) @ (fe.value @ delta) ** 2)
        return harmonic_energies(result)[1, 0], flux

    kinetic, flux = transient(initial)
    balanced_kinetic, balanced_flux = transient(balanced)
    assert balanced_kinetic < 0.02 * kinetic
    assert balanced_flux < 1e-4 * flux


def test_solver_validation():
    initial = diverted_equilibrium(*GRID)
    ordinary = replace(initial.mesh, regions=None, boundary_regions=None)
    with pytest.raises(ValueError, match="diverted mesh"):
        solve_diverted_equilibrium(replace(initial, mesh=ordinary))
    with pytest.raises(ValueError, match="isoflux"):
        solve_equilibrium(initial.mesh, initial.profiles)
    for option, invalid in (
        ("tolerance", (0.0, 1.0, np.nan)),
        ("relaxation", (0.0, 1.1, np.nan)),
        ("max_iterations", (0, True, 1.5)),
    ):
        for value in invalid:
            with pytest.raises(ValueError, match=option):
                solve_diverted_equilibrium(initial, **{option: value})
    with pytest.raises(ValueError, match="axis"):
        solve_diverted_equilibrium(replace(initial, psi=np.zeros_like(initial.psi)))
    with pytest.raises(RuntimeError, match="residual"):
        diverted_equilibrium(*GRID, solve_balance=True, max_iterations=1)
