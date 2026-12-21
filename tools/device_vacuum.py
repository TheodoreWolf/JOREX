"""Check static device vacuum fields and the ITER exterior map against JOREK."""

import argparse
from pathlib import Path

import jax
import numpy as np
from numpy.linalg import norm

from jorex.core.elements import _cubic_line, gauss4, gauss8
from jorex.physics.pf_coils import pf_response
from jorex.physics.two_temperature import _MU_ZERO

DATA = Path(__file__).resolve().parents[1] / "tests/data/device_vacuum"


def _coils(data):
    rows = np.split(data["filaments"], data["counts"].cumsum()[:-1])
    return dict(zip(data["names"], rows, strict=True))


def _relative(actual, expected, axis=None):
    return norm(actual - expected, axis=axis) / norm(expected, axis=axis)


def check_fields(data):
    """Compare every unit-current column and each signed combined trace."""
    coils = _coils(data)
    points = data["xy"][:, :2]
    response = pf_response(points, coils)
    unit = _relative(response, data["unit"], axis=0)
    combined = np.stack([response @ current for current in data["currents"]])
    total = _relative(combined, data["combined"], axis=1)
    # Resolve the small driven signal separately from the large steady field.
    if len(combined) > 1:
        reference = data["combined"]
        changes = _relative(combined[1:] - combined[0], reference[1:] - reference[0], axis=1)
        total = np.vstack((total, changes))
    coarse = _relative(pf_response(points, coils, order=8), data["unit"], axis=0)
    if not (unit.max() < 6e-7 and total.max() < 1.2e-7 and unit.max() < coarse.max() / 100):
        raise AssertionError(f"PF response mismatch: unit={unit.max()}, total={total.max()}")
    return unit.max(axis=1), total.max(axis=0)


def _edge_samples(xy, nodes, weights):
    """Cubic ITER contour in counterclockwise order with (+1,-1) offset signs."""
    line = np.asarray(jax.vmap(_cubic_line)(nodes))
    local = line[:, :2].reshape(len(nodes), 2, 4) * [1, 1, 1, -1]
    edges = np.arange(len(xy))[:, None]
    cols = (2 * edges + np.arange(4)) % (2 * len(xy))
    shape = np.zeros((len(xy), len(nodes), 2, 2 * len(xy)))
    shape[edges, :, :, cols] = local.transpose(2, 0, 1)
    shape = shape.reshape(-1, 2, 2 * len(xy))
    points, tangent = (shape @ xy.reshape(-1, 2)).transpose(1, 0, 2)
    speed = norm(tangent, axis=1)
    return points, tangent, shape[:, 0], np.tile(weights, len(xy)) * speed


def iter_response(data, *, refined=True):
    """Construct static flux and PF maps to the mean current-equation load.

    Green's identity at two interior rings per edge eliminates the unknown
    exterior field. The rings are test functions only. This construction is
    specific to the smooth, ordered ITER coupling contour in this fixture.
    """
    xy = data["xy"]
    # Place each ring half a local element length inside the surface.
    s, w = np.polynomial.legendre.leggauss(2)
    samples, tangent, _, _ = _edge_samples(xy, (1 + s) / 2, w / 2)
    rings = samples + 0.5 * np.column_stack((-tangent[:, 1], tangent[:, 0]))
    sources = {i: [[r, z, 1.0]] for i, (r, z) in enumerate(rings)}
    points, tangent, basis, ds = _edge_samples(xy, *(gauss8() if refined else gauss4()))
    g, br, bz = pf_response(points, sources).transpose(1, 2, 0) / _MU_ZERO
    tr, tz = (tangent / norm(tangent, axis=1)[:, None]).T
    qg = -(br * tr + bz * tz)
    flux = pf_response(rings, _coils(data))[:, 0, :]
    # Integral G q ds = integral q_G psi ds + psi_PF(ring), q = -B.t
    weighted = ds[:, None] * basis
    matrix = np.linalg.solve(g @ weighted, np.column_stack((qg @ weighted, flux)))
    # The final weak load uses JOREK's standard four-point trace mass matrix.
    _, _, h, w = _edge_samples(xy, *gauss4())
    mass = h.T @ (w[:, None] * h)
    return np.split(mass @ matrix, [2 * len(xy)], axis=1)


def _flux_trace(xy, fields):
    psi, br, bz = fields.T
    r, _, dr, dz = xy.T
    return np.column_stack((psi, r * (dz * br - dr * bz))).ravel()


def check_exterior(data):
    """Check signed loads from independent JOREK fields at Gaussian points."""
    xy, currents = data["xy"], data["currents"]
    fields, reference = data["combined"], data["loads"]
    trace = np.stack([_flux_trace(xy, f) for f in fields])
    ring = _flux_trace(xy, data["ring"])

    def evaluate(refined):
        ee, pf = iter_response(data, refined=refined)
        # The source-free exterior map has a symmetric negative energy form.
        if refined and not (
            norm(ee - ee.T) < 0.002 * norm(ee) and np.linalg.eigvalsh(ee + ee.T).max() < 0
        ):
            raise AssertionError("Loss of vacuum reciprocity or energy sign")
        loads = trace @ ee.T + currents @ pf.T
        return np.vstack((loads, ee @ ring))

    def controls(loads):
        steady, driven, reverse, ring_only = loads
        return np.stack((steady, driven - steady, reverse - steady, ring_only))

    loads = evaluate(True)
    expected, actual = controls(reference), controls(loads)
    fine = _relative(actual, expected, axis=1)
    coarse = _relative(controls(evaluate(False)), expected, axis=1)
    offsets = _relative(actual[:, 1::2], expected[:, 1::2], axis=1)
    if not offsets.max() < 0.02:
        raise AssertionError(f"Exterior offset load mismatch: {offsets=}")
    # The value basis functions form a partition of unity on this contour.
    enclosed = -loads[:, ::2].sum(axis=1) / _MU_ZERO
    if not (fine.max() < 8e-4 and np.all(5 * fine < coarse)):
        raise AssertionError(f"Exterior weak load mismatch: {coarse=} {fine=}")
    np.testing.assert_allclose(enclosed, [0, 0, 0, 1e6], atol=200, rtol=0)
    return coarse, fine, offsets, enclosed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    for device in ("nstx", "aug", "iter"):
        with np.load(args.data / f"{device}.npz") as data:
            unit, total = check_fields(data)
            print(f"{device} relative L2 errors (psi, BR, BZ)  unit {unit}  driven {total}")
            if device == "iter":
                coarse, fine, offsets, enclosed = check_exterior(data)
                print("ITER weak loads (steady, perturbation, reverse, interior ring)")
                print(f"4-point {coarse}\n8-point {fine}\n8-point offset rows {offsets}")
                print(f"enclosed currents [A] {enclosed}")


if __name__ == "__main__":
    main()
