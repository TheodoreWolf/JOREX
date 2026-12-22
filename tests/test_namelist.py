"""JOREK input normalization, numerical profile stencils and restart metadata."""

from dataclasses import replace
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    ModeFamilies,
    NumericalProfile,
    TimeBlock,
    load_namelist,
    load_restart,
    read_profile,
    read_profile_files,
    write_checkpoint,
)

DATA = Path(__file__).parent / "data"


def input_file(tmp_path, contents):
    path = tmp_path / "input"
    path.write_text(f"&in1\n{contents}\n&end\n")
    return path


def test_namelist_indexing_and_overlaps(tmp_path):
    path = input_file(
        tmp_path,
        """
        nstep=100 tstep=3
        nstep_n(1:2)=2*2 nstep_n(4)=1
        tstep_n=1.D-2, 2d-2 tstep_n(4)=0.1
        time_evol_scheme='Gears'
        n_tor=5 n_plane=8 n_period=2
        autodistribute_modes=.false. n_mode_families=2
        modes_per_family=2*3
        mode_families_modes(1,1:3)=1,2,3
        mode_families_modes(2,1:3)=1,4,5
        weights_per_family=0.3,0.7
        gmres_m=12 gmres_max_iter=60 iter_precon=21 gmres_tol=1.d-7
        particlesource_gauss(2)=2.0 particlesource_gauss_psin(2)=0.65
        particlesource_gauss_sig(2)=0.2
        rho_coef(1:3)=-1.,0.15,0.25
        D_perp=2d-7,0.25,0,0.1,0.6
        fix_axis_nodes=.t. linear_run=.t. keep_current_prof=.f.
    """,
    )
    config = load_namelist(path, 199)
    assert config.blocks == (TimeBlock(2, 0.01), TimeBlock(2, 0.02), TimeBlock(1, 0.1))
    assert config.timesteps == (0.01, 0.01, 0.02, 0.02, 0.1)
    assert config.mode_families == ModeFamilies(((0, 1, 2), (0, 3, 4)), (0.3, 0.7))
    assert (config.gmres_restart, config.max_iter, config.iter_precon, config.gmres_rtol) == (
        12,
        60,
        21,
        1.0e-7,
    )
    p = config.physics
    assert p.particle_gaussians == ((2.0, 0.65, 0.2),)
    assert p.equilibrium.density.coefficients[:3] == (-1.0, 0.15, 0.25)
    assert p.linear_run and p.fix_axis_nodes and not p.keep_current
    assert p.zeta == 0.5 and p.theta == 1
    assert p.particle_diffusivity.evaluate(0.6, p.d_perp) == pytest.approx(1.75e-7)


def test_scalar_schedule_and_solver_flags(tmp_path):
    path = input_file(
        tmp_path,
        """
    nstep=3 tstep=2d1 nstep_n=0
    time_evol_scheme="implicit Euler" ! comment
    ZKpar_T_dependent=.f. eta_T_dependent=.false.
    gmres=.f. n_tor=5 T_0=1.d-4 T_1=1.d-6
    """,
    )
    config = load_namelist(path, 710)
    assert config.timesteps == (20.0, 20.0, 20.0)
    assert config.mode_families == ModeFamilies.coupled(5)
    p = config.physics
    assert p.profile.t0 == 1.0e-4 and p.profile.t1 == 1.0e-6
    assert not p.k_t_dependent and not p.eta_t_dependent
    assert p.theta == 1 and p.zeta == 0
    with pytest.raises(ValueError, match="n_tor"):
        load_namelist(path, load_restart(DATA / "kink_begin.h5"))


@pytest.mark.parametrize(
    "bad, message",
    [
        ("nstep_n=1,-2", "nstep_n"),
        ("nstep_n=2 tstep_n=-2.d0", "positive"),
        ("gmres_tol=0", "gmres_tol"),
        ("xpoint=.t.", "xpoint"),
        ("RMP_on=.true.", "rmp_on"),
        ("tstep_n=1. nstep_n=2.5", "nstep_n"),
        ("time_evol_scheme='nonsense'", "time_evol_scheme"),
        ("eta=-2d-3", "Negative"),
        ("autodistribute_modes=.f. n_mode_families=2", "modes_per_family"),
    ],
)
def test_bad_namelist(tmp_path, bad, message):
    with pytest.raises(ValueError, match=message):
        load_namelist(input_file(tmp_path, bad), 199)


def test_nonuniform_profile_values_derivatives_and_cubic():
    x = np.array([0.0, 0.12, 0.27, 0.61, 0.87, 1.0])
    p = NumericalProfile(x, 1 + 2 * x - 3 * x * x)
    s = np.array([-0.1, 0.05, 0.18, 0.4, 0.98, 1.1])
    # The JOREK lookup extrapolates beyond the grid and interpolates the
    # tabulated gradients independently from the piecewise linear value.
    np.testing.assert_allclose(jax.jit(p.sample)([0.05])[0], 1.082)
    for order, exact in enumerate((1 + 2 * s - 3 * s * s, 2 - 6 * s, -6 + 0 * s, 0 * s)):
        np.testing.assert_allclose(p.sample(s, order, cubic=True), exact, atol=1.0e-11)
        if order:
            np.testing.assert_allclose(p.sample(s, order), exact, atol=1.0e-11)
    np.testing.assert_allclose(jax.grad(p.sample)(jnp.float64(0.05)), 1.64)
    np.testing.assert_allclose(p.sample(0.05, 1), 1.7)
    # Two samples have a well-defined linear interpolant and constant slope.
    np.testing.assert_allclose(NumericalProfile((0.0, 1.0), (4.0, 5.0)).sample(s, 1), 1.0)


def test_profile_files_are_relative_to_input(tmp_path, monkeypatch):
    folder = tmp_path / "profiles"
    folder.mkdir()
    (folder / "profile.dat").write_text("0d0, 1.d0 ! center\n0.3 0.8\n1 0.3\n")
    (folder / "neo.dat").write_text("0 1 2\n.5 3 4\n1 7 9\n")
    names = (
        "T",
        "Te",
        "Ti",
        "rho",
        "Phi",
        "rot",
        "v_pinch",
        "D_perp",
        "ZK_perp",
        "Fprofile",
        "ffprime",
    )
    path = input_file(
        folder, "\n".join([f"{n}_file='profile.dat'" for n in names] + ["neo_file='neo.dat'"])
    )
    monkeypatch.chdir(tmp_path)
    tables = read_profile_files(path)
    assert len(tables) == 12
    assert tables["rho"].y == (1.0, 0.8, 0.3)
    assert tables["neo"][1].y == (2.0, 4.0, 9.0)
    with pytest.raises(ValueError, match="cannot evolve"):
        load_namelist(path, 710)
    (folder / "profile.dat").write_text("0 1\n.5 -.2\n1 2\n")
    with pytest.raises(ValueError, match="Negative"):
        read_profile_files(path)
    assert read_profile(folder / "profile.dat").y[1] == -0.2


@pytest.mark.parametrize("text", ["0 1\n", "0 1\n1 nan", "0 1\n0 2", "0 1\n1 2 3", "0 1\nfoo"])
def test_corrupt_profile_files(tmp_path, text):
    p = tmp_path / "T.dat"
    p.write_text(text)
    with pytest.raises(ValueError):
        read_profile(p)


def test_reduced_previous_gear_time_round_trip(tmp_path):
    start = load_restart(DATA / "tear_begin.h5")
    state = replace(start, index_now=2, tstep=0.01, t_now=0.06, restart_tstep=0.06 - 0.05)
    path = tmp_path / "next.h5"
    write_checkpoint(path, state)
    assert load_restart(path).restart_tstep == state.restart_tstep
    with h5py.File(path, "r+") as h:
        del h["restart_tstep"]
        h["xtime"] = [0.05, 0.06]
    assert load_restart(path).restart_tstep == state.restart_tstep


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_prescribed_toroidal_field_has_physical_flux_derivatives(tmp_path, sign):
    from jorex.models.reference.kink import current_source

    x = np.array([0.0, 0.15, 0.4, 0.8, 1.1])
    np.savetxt(tmp_path / "f.dat", np.c_[x, sign * (4.0 + 0.5 * (1.0 - x) ** 2)])
    path = input_file(tmp_path, "Fprofile_file='f.dat'\nT_0=0., T_1=0.")
    p = load_namelist(path, 710).physics.profile
    np.testing.assert_allclose(p.f0, 4.0 * sign, rtol=1.0e-14)
    s, width = 0.3, 0.5
    drive, slope, curvature = p.magnetic_drive(s, width, curvature=True)
    fd = lambda a: p.magnetic_drive(a, width)[0]
    np.testing.assert_allclose(drive, (4.0 + 0.5 * 0.7**2) * 0.7 / width, rtol=2.0e-14)
    np.testing.assert_allclose(slope, jax.grad(fd)(s) / width, rtol=2.0e-14)
    np.testing.assert_allclose(curvature, jax.grad(jax.grad(fd))(s) / width**2, rtol=2.0e-13)
    source = current_source(2.0, s * width, 2.0, 3.0, 0.0, width, 1.0, profile=p)
    np.testing.assert_allclose(source, [-sign * 2.1, sign * 1.4, -drive], rtol=2.0e-13)


def test_prescribed_toroidal_field_validation(tmp_path):
    path = input_file(tmp_path, "Fprofile_file='f.dat'")
    (tmp_path / "f.dat").write_text("0.1 4.5\n0.9 4.1\n")
    with pytest.raises(ValueError, match="span normalized"):
        load_namelist(path, 710)
    with pytest.raises(ValueError, match="span normalized"):
        load_namelist(path, 303)
    (tmp_path / "f.dat").write_text("0 4.5\n1 4.1\n")
    with pytest.raises(ValueError, match="either"):
        load_namelist(path, 710, eqdsk=tmp_path / "g.dat")
    with pytest.raises(ValueError, match="either"):
        load_namelist(input_file(tmp_path, "Fprofile_file='f.dat', FFprime_file='f.dat'"), 710)


@pytest.mark.parametrize("model", [600, 750])
@pytest.mark.parametrize(
    ("setting", "match"),
    [
        ("using_spi=.true.", "injection"),
        ("using_spi=.true., n_spi=20", "injection"),
        ("jet_mgi=.true.", "injection"),
        ("asdex_mgi=.true.", "injection"),
        ("ns_amplitude=1.d20", "ns_amplitude"),
        ("ns_amplitude(2)=1.d20", "ns_amplitude"),
        ("use_sc=.true.", "use_sc"),
        ("use_vms=.true.", "use_vms"),
        ("visco_par_par=1.d-5", "visco_par_par"),
        ("implicit_heat_source=1.d0", "implicit_heat_source"),
    ],
)
def test_modular_unsupported_options_rejected_without_impurities(tmp_path, model, setting, match):
    with pytest.raises(ValueError, match=match):
        load_namelist(input_file(tmp_path, setting), model)


@pytest.mark.parametrize("model", [600, 750])
def test_disabled_modular_options_and_inactive_n_spi_allowed(tmp_path, model):
    cfg = load_namelist(
        input_file(
            tmp_path,
            """
            using_spi=.false., n_spi=1, jet_mgi=.false., asdex_mgi=.false.
            use_sc=.false., use_vms=.false., ns_amplitude=0., ns_amplitude(2)=0.
            visco_par_par=0., implicit_heat_source=0.
            """,
        ),
        model,
    )
    for key in (
        "using_spi",
        "n_spi",
        "jet_mgi",
        "asdex_mgi",
        "use_sc",
        "use_vms",
        "ns_amplitude",
        "visco_par_par",
        "implicit_heat_source",
    ):
        assert key not in cfg.ignored_keys
    # JOREK presets n_spi(1)=1 with using_spi=.false.; non-SPI inputs may carry it.
    assert "n_spi" not in load_namelist(input_file(tmp_path, "n_spi=1"), model).ignored_keys


@pytest.mark.parametrize(
    "key",
    [
        "tgnum_psi",
        "tgnum_u",
        "tgnum_zj",
        "tgnum_w",
        "tgnum_rho",
        "tgnum_T",
        "tgnum_Ti",
        "tgnum_Te",
        "tgnum_vpar",
        "tgnum_rhon",
        "tgnum_nre",
        "tgnum_AR",
        "tgnum_AZ",
        "tgnum_A3",
        "tgnum_rhoimp",
    ],
)
def test_model600_unsupported_scalar_tgnum_keys(tmp_path, key):
    low = key.lower()
    with pytest.raises(ValueError, match=low):
        load_namelist(input_file(tmp_path, f"{key}=0.2d0"), 600)
    cfg = load_namelist(input_file(tmp_path, f"{key}=0.d0"), 600)
    assert low not in cfg.ignored_keys
    assert cfg.physics.parallel.tgnum is None


def test_model600_tgnum_rhoimp_and_array_conflict(tmp_path):
    adas = tmp_path / "adas"
    adas.mkdir()
    for kind in ("scd", "acd", "plt", "prb"):
        rows = ["1 2 3 1 1", "------", "12 15", "0 2 5", "----/ Z1= 1 /"] + ["-8 -8"] * 3
        (adas / f"{kind}12_h.dat").write_text("\n".join(rows) + "\n")
    base = "with_impurities=.true., imp_type='D', adas_dir='adas/', "
    cfg = load_namelist(input_file(tmp_path, base + "tgnum_rhoimp=0.25"), 600)
    assert cfg.physics.parallel.tgnum == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25)
    assert "tgnum_rhoimp" not in cfg.ignored_keys
    with pytest.raises(ValueError, match="Conflicting"):
        load_namelist(input_file(tmp_path, base + "tgnum(8)=0.5, tgnum_rhoimp=0.25"), 600)
    with pytest.raises(ValueError, match="Conflicting"):
        load_namelist(input_file(tmp_path, base + "tgnum(2)=0.5, tgnum_rhoimp=0.25"), 600)
    with pytest.raises(ValueError, match="tgnum_rhoimp"):
        load_namelist(input_file(tmp_path, base + "tgnum_rhoimp=0.25"), 750)
