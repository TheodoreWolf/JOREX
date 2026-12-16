"""Evaluate tear_circ_199 element systems in fixed-size batches from a restart."""

import argparse
from pathlib import Path

import jax
import numpy as np

from jorex.core.restart import load_restart
from jorex.models.reference.tearing import tearing_element


def _evaluate_batch(values, deltas, x, vertices, size, psi_axis, psi_bnd):
    return jax.vmap(tearing_element, in_axes=(0, 0, 0, 0, None, None))(
        values[vertices], deltas[vertices], x[vertices], size, psi_axis, psi_bnd
    )


_jit_evaluate_batch = jax.jit(_evaluate_batch)


def replay(state, psi_axis, psi_bnd, batch_size):
    """Yield (start index, local matrices, RHS vectors) without storing a whole mesh of matrices."""
    if (state.n_tor, state.n_plane, state.n_period, state.tstep) != (3, 4, 1, 3000.0):
        raise ValueError(
            "Expected tear_circ_199 restart with three harmonics, four planes and dt=3000"
        )
    if not np.isfinite([psi_axis, psi_bnd]).all() or psi_axis >= psi_bnd:
        raise ValueError("Expected finite assembly fluxes with psi_axis < psi_bnd")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    values, deltas, x = jax.device_put((state.values, state.deltas, state.x))
    psi_axis, psi_bnd = jax.device_put((float(psi_axis), float(psi_bnd)))

    n = len(state.vertex)
    batch_size = min(batch_size, n)
    for start in range(0, n, batch_size):
        # Pad the final tile with valid elements so it reuses the compiled executable.
        indices = np.minimum(start + np.arange(batch_size), n - 1)
        matrix, rhs = _jit_evaluate_batch(
            values, deltas, x, state.vertex[indices], state.size[indices], psi_axis, psi_bnd
        )
        count = min(n - start, batch_size)
        yield start, matrix[:count], rhs[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restart", type=Path)
    parser.add_argument("--psi-axis", type=float, required=True, help="Assembly-time axis flux")
    parser.add_argument("--psi-bnd", type=float, required=True, help="Assembly-time boundary flux")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--reference", type=Path, help="Directory with vertex.npy, ELM.npy and RHS.npy"
    )
    parser.add_argument(
        "--rtol", type=float, default=1e-12, help="Relative L2 limit for each reference array"
    )
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.rtol) or args.rtol < 0:
        parser.error("--rtol must be finite and non-negative")
    device = jax.devices()[0]
    if args.require_gpu and device.platform != "gpu":
        parser.error(f"Expected GPU execution, got {device}")
    state = load_restart(args.restart)
    n = len(state.vertex)
    print(f"{device.device_kind}, {n} elements, time {state.t_now:g}, batch {args.batch_size}")
    references = {}
    if args.reference:
        np.testing.assert_array_equal(np.load(args.reference / "vertex.npy"), state.vertex + 1)
        for key, shape in (("ELM", (n, 288, 288)), ("RHS", (n, 288))):
            ref = np.load(args.reference / f"{key}.npy", mmap_mode="r")
            if ref.shape != shape or ref.dtype != np.float64:
                raise ValueError(f"Unexpected {key} layout or dtype")
            references[key] = ref

    maxima = {"ELM": 0.0, "RHS": 0.0}
    errors = {key: np.zeros(3) for key in references}
    for start, matrix, rhs in replay(state, args.psi_axis, args.psi_bnd, args.batch_size):
        for key, output in (("ELM", matrix), ("RHS", rhs)):
            result = np.asarray(output)
            if result.dtype != np.float64 or not np.isfinite(result).all():
                raise ValueError(f"Invalid {key} in batch at element {start + 1}")
            maxima[key] = max(maxima[key], np.abs(result).max())
            if key in references:
                ref = references[key][start : start + len(result)]
                if not np.isfinite(ref).all():
                    raise ValueError(f"Invalid reference {key}")
                diff = result - ref
                stats = errors[key]
                stats[0] = max(stats[0], np.abs(diff).max())
                stats[1] += np.sum(diff**2)
                stats[2] += np.sum(ref**2)
    failures = []
    for key, peak in maxima.items():
        print(f"{key} peak {peak:.8e}")
        if key in errors:
            absolute, squared, scale = errors[key]
            if scale == 0:
                raise ValueError(f"Reference {key} has zero norm")
            relative = np.sqrt(squared / scale)
            print(f"{key} max_abs={absolute:.8e} relative_l2={relative:.8e}")
            if not np.isfinite(relative) or relative > args.rtol:
                failures.append(key)
    if failures:
        raise SystemExit(f"Relative L2 tolerance {args.rtol:g} failed for {', '.join(failures)}")


if __name__ == "__main__":
    main()
