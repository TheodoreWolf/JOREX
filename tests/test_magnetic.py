"""Analytic curls on an affine square, including nearly cancelling potentials."""

from dataclasses import replace
from decimal import Decimal, localcontext
from math import inf, ldexp
from pathlib import Path

import numpy as np
import pytest

from jorex.core.restart import Restart, load_restart
from jorex.diagnostics.energies import harmonic_energies
from jorex.diagnostics.magnetic import first_harmonic_fit, first_harmonic_norms, magnetic_comparison
from jorex.io.checkpoint import compare_step

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    "ref_name,trial_name",
    [
        ("tear_begin", "tear_end"),
        ("kink_linear0", "kink_linear1"),
        ("tear710_initial", "tear710_step1"),
    ],
)
def test_curved_mesh_norms_match_harmonic_energies(ref_name, trial_name):
    x, y = load_restart(DATA / f"{ref_name}.h5"), load_restart(DATA / f"{trial_name}.h5")
    fit = first_harmonic_fit(y, x)
    all_fields = magnetic_comparison(y, x)
    assert all_fields.first == fit
    assert first_harmonic_norms(y, x) == fit.norms
    ex, ey = harmonic_energies(x)[0], harmonic_energies(y)[0]
    np.testing.assert_allclose(all_fields.mean.reference**2, ex[0], rtol=1e-12)
    np.testing.assert_allclose(all_fields.mean.trial**2, ey[0], rtol=1e-12)
    np.testing.assert_allclose(fit.norms.reference**2, ex[1:].sum(), rtol=1e-12)
    np.testing.assert_allclose(fit.norms.trial**2, ey[1:].sum(), rtol=1e-12)
    np.testing.assert_allclose(all_fields.total.reference**2, ex.sum(), rtol=1e-12)
    np.testing.assert_allclose(all_fields.total.trial**2, ey.sum(), rtol=1e-12)
    assert 0 <= fit.coherence <= 1.0 + 1e-15
    assert fit.norms.absolute > 0 and fit.norms.relative > 0


def affine(model, scale, *, gauge=0):
    # R=3+3s, Z=3t. All cubic control offsets are exactly representable.
    x = np.zeros((4, 4, 2))
    x[:, 0] = [[3, 0], [6, 0], [6, 3], [3, 3]]
    x[:, 1, 0] = [1, -1, -1, 1]
    x[:, 2, 1] = [1, 1, -1, -1]
    c = np.zeros((4, 3, 4, 8 if model == 710 else 6))
    r, z = x.transpose(2, 0, 1)
    if gauge:
        # A3=RZ cos(phi), AR=Z sin(phi), AZ=R sin(phi) has zero curl.
        rz = np.stack([r[:, i % 2] * z[:, i - i % 2] for i in range(4)], axis=1)
        c[:, 1, :, 0] = gauge * rz
        c[:, 2, :, 1] = gauge * z
        c[:, 2, :, 2] = gauge * r
    # Only B_R = scale cos(phi) / R remains.
    c[:, 1, :, 0] += scale * z
    return Restart(
        values=c,
        deltas=np.zeros_like(c),
        x=x,
        vertex=np.arange(4).reshape(1, 4),
        size=np.ones((1, 4, 4)),
        boundary=np.zeros(4, dtype=int),
        index=np.arange(16).reshape(4, 4),
        model=model,
        fprof_eq=np.ones((4, 4)) if model == 710 else None,
        n_tor=3,
        n_period=1,
        n_plane=4,
        tstep=1.0,
        index_now=0,
        t_now=0.0,
    )


def unit_norm(model):
    with localcontext() as c:
        c.prec = 72
        q = [0.0694318442029735, 0.3300094782075720, 0.6699905217924280, 0.9305681557970265]
        w = [0.173927422568727, 0.326072577431273, 0.326072577431273, 0.173927422568727]
        scale = (
            Decimal("3.1415926535897932384626433832795028841971693993751") if model == 710 else 1
        )
        total = sum(
            9 * Decimal(a) * Decimal(b) / (3 + 3 * Decimal(s))
            for s, a in zip(q, w, strict=True)
            for b in w
        )
        return (total * scale / 2).sqrt()


@pytest.mark.parametrize("model,gauge", [(199, 0), (710, 0), (710, 2**38)])
def test_exact_affine_curl_with_weak_signal(model, gauge):
    ref, trial = (affine(model, scale, gauge=gauge) for scale in [1, 3])
    base = unit_norm(model)
    result = first_harmonic_norms(trial, ref)
    assert result.reference == float(base)
    assert result.trial == float(3 * base)
    assert result.absolute == float(2 * base)
    assert result.relative == 2
    errors = compare_step(trial, ref, atol=10, b1_rtol=2)
    assert errors["b1_absolute"] == result.absolute and errors["b1_relative"] == 2
    with pytest.raises(AssertionError, match="magnetic field relative error"):
        compare_step(trial, ref, atol=10, b1_rtol=np.nextafter(2.0, 0.0))


@pytest.mark.parametrize("model", [199, 710])
def test_independent_power_of_two_scaling(model):
    ref = affine(model, 1)
    zero = affine(model, 0)
    base = float(unit_norm(model))
    for e in (-640, 640):
        trial = affine(model, ldexp(1.0, e))
        result = first_harmonic_norms(trial, zero)
        assert result.trial == result.absolute == ldexp(base, e)
        assert result.reference == 0 and result.relative == inf
    assert first_harmonic_norms(ref, ref).relative == 0
    assert first_harmonic_norms(zero, zero).relative == 0
    opposite = affine(model, -1)
    assert first_harmonic_norms(opposite, ref).relative == 2


def test_reject_mismatched_geometry_and_invalid_jacobian():
    ref = affine(710, 1)
    with pytest.raises(ValueError, match="mismatch in x"):
        first_harmonic_norms(replace(ref, x=ref.x * 2), ref)
    inverted = replace(ref, x=ref.x * np.array([1, -1]))
    with pytest.raises(ValueError, match="quadrature"):
        first_harmonic_norms(inverted, inverted)


@pytest.mark.parametrize("model", [199, 710])
def test_zero_and_rigid_rotations(model):
    x, y = affine(model, 1), affine(model, 0)
    for test, ref in ((y, x), (x, y), (y, y)):
        f = first_harmonic_fit(test, ref)
        assert f.phase_degrees is None and f.phase_share is None
        assert f.shape is None and f.coherence is None
    f = first_harmonic_fit(x, x)
    assert f.phase_degrees == f.rotated_relative == f.shape == 0
    assert f.phase_share is None and f.coherence == 1
    for a, b, angle in [(0, 2, -90), (-1, 0, 180), (0, -2, 90), (-1, 1, -135), (1, -1, 45)]:
        values = x.values.copy()
        values[:, 1] = a * x.values[:, 1]
        values[:, 2] = b * x.values[:, 1]
        trial = replace(x, values=values)
        f = first_harmonic_fit(trial, x)
        assert f.norms == first_harmonic_norms(trial, x)
        assert f.phase_degrees == angle
        assert f.amplitude_ratio == np.hypot(a, b)
        assert f.shape < 1e-29 and f.coherence == 1
        expected = abs(np.hypot(a, b) - 1)
        assert f.rotated_relative == pytest.approx(expected, abs=1e-29, rel=5e-16)
        assert f.phase_share == pytest.approx(1 - (expected / f.norms.relative) ** 2)


@pytest.mark.parametrize("model", [199, 710])
@pytest.mark.parametrize("power", [-45, -640])
def test_resolve_sub_spacing_rotation_and_orthogonal_error(model, power):
    x = affine(model, 1)
    tiny = ldexp(1.0, power)
    v = x.values.copy()
    # Add a sine perturbation in B_R and a second one in B_Z. The
    # latter is orthogonal to the reference. All three have a 1/R profile.
    v[:, 2, :, 0] = tiny * (x.x[:, :, 1] + x.x[:, :, 0])
    f = first_harmonic_fit(replace(x, values=v), x)
    assert f.amplitude_ratio == f.coherence == 1
    assert f.phase_degrees == -np.degrees(tiny)
    assert f.norms.relative == np.hypot(tiny, tiny)
    assert f.rotated_relative == f.shape == tiny
    assert f.phase_share == 0.5


def test_orthogonal_fields():
    x = affine(710, 1)
    v = x.values.copy()
    v[:, 1, :, 0] = x.x[:, :, 0]
    f = first_harmonic_fit(replace(x, values=v), x)
    assert f.coherence < 1e-29
    assert f.shape == 1 and f.rotated_relative == f.norms.relative
    assert f.phase_share < 1e-29


def with_mean(s, scale):
    # A constant equilibrium profile produces a toroidal field scale/R.
    # The reduced analog uses a poloidal field with the same radial dependence.
    if s.model == 710:
        profile = np.zeros((4, 4))
        profile[:, 0] = scale
        return replace(s, fprof_eq=profile)
    v = s.values.copy()
    v[:, 0, :, 0] = scale * s.x[:, :, 1]
    return replace(s, values=v)


@pytest.mark.parametrize("model", [199, 710])
def test_total_field_includes_mean_and_unaligned_first_harmonic(model):
    ref = with_mean(affine(model, 1), 1)
    trial = with_mean(affine(model, -1), 2)
    comparison = magnetic_comparison(trial, ref)
    unit = unit_norm(model)
    assert comparison.first == first_harmonic_fit(trial, ref)
    assert comparison.first.norms.relative == 2
    assert comparison.first.rotated_relative == 0
    assert comparison.mean.reference == float(Decimal(2).sqrt() * unit)
    assert comparison.mean.relative == 1
    assert comparison.total.reference == float(Decimal(3).sqrt() * unit)
    assert comparison.total.trial == float(3 * unit)
    assert comparison.total.absolute == float(Decimal(6).sqrt() * unit)
    assert comparison.total.relative == float(Decimal(2).sqrt())


@pytest.mark.parametrize("model", [199, 710])
def test_small_difference_hidden_in_total_energy(model):
    ref = with_mean(affine(model, 0), 1)
    tiny = ldexp(1.0, -640)
    comparison = magnetic_comparison(with_mean(affine(model, tiny), 1), ref)
    assert comparison.mean.absolute == comparison.mean.relative == 0
    assert comparison.total.reference == comparison.total.trial
    assert comparison.total.absolute == comparison.first.norms.absolute > 0
    assert comparison.total.relative == float(Decimal(tiny) / Decimal(2).sqrt())
    assert comparison.first.norms.relative == inf
    zero = with_mean(ref, 0)
    assert magnetic_comparison(ref, zero).total.relative == inf
    assert magnetic_comparison(zero, zero).total.relative == 0


def test_only_total_needs_equilibrium_profile():
    ref = affine(710, 1)
    for f in (None, np.ones(4), np.full((4, 4), np.nan)):
        trial = replace(ref, fprof_eq=f)
        with pytest.raises(ValueError, match="equilibrium profile"):
            magnetic_comparison(trial, ref)
        assert first_harmonic_norms(trial, ref).relative == 0
