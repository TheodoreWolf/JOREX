"""Test a bounded Schwarz preconditioner on a generated Model 710 mesh."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from jorex import (
    ModeFamilies,
    SolverSession,
    advance,
    initial_state,
    load_namelist,
    rectangular_mesh,
    solve_equilibrium,
)
from jorex.solvers.device_assembly import DeviceBSR
from jorex.solvers.dissection import dissect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=64, help="Elements along each coordinate")
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=48)
    parser.add_argument("--n-tor", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.cells < 2 or args.steps < 1:
        parser.error("Expected at least two cells and one step")

    root = Path(__file__).resolve().parents[1]
    template = root / "tests/data/trajectories/polar_710/startup.input"
    params = load_namelist(template, 710, n_tor=args.n_tor).physics
    physics = replace(params, linear_run=False, fix_axis_nodes=False, heat=1e-4, heat_center=0.5)
    mesh = rectangular_mesh(args.cells + 1, args.cells + 1, 9.0, 11.0, -1.0, 1.0)
    eq = solve_equilibrium(mesh, physics.profile)
    state = initial_state(
        eq,
        model=710,
        tstep=args.dt,
        n_tor=args.n_tor,
        n_plane=max(1, 2 * (args.n_tor - 1)),
        amplitudes=1e-6,
    )
    print(f"{len(state.vertex)} elements, {state.values.size} unknowns on {jax.devices()[0]}")
    session = SolverSession(iter_precon=100)
    groups = ModeFamilies.default(state.n_tor).with_subdomains(args.size, args.overlap)
    for i in range(args.steps):
        start = perf_counter()
        state, result = advance(
            state,
            physics=physics,
            mode_families=groups,
            solver_session=session,
            gmres_restart=40,
            gmres_rtol=1e-11,
            max_iter=200,
            check_linear_residual=True,
        )
        elapsed = perf_counter() - start
        print(
            f"Step {i + 1}, {elapsed:.2f} s, {session.factorizations} total factorizations, "
            f"{result.iterations} iterations, relative residual {result.linear_residual.relative:.3e}, "
            f"increment norm {np.linalg.norm(result.increment):.6e}"
        )

    # Use the same BSR pattern without allocating the numerical dissection factors.
    width = state.n_tor * state.layout.n_fields
    pattern = DeviceBSR(np.empty((0, width, width)), session._col, session._ptr)
    plan = session._partitioned[2]
    print(f"{len(plan.entries)} subdomains, maximum local width {plan.entries.shape[-1]}")
    block_bytes = 8 * sum((len(g) * state.layout.n_fields) ** 2 for g in groups.slots)
    stored = sum(a.nbytes for a in jax.tree.leaves(session._factors.batches))
    assert stored == plan.factor_blocks * block_bytes
    print(f"Cached restricted inverses {stored / 2**20:.2f} MiB")
    tree = dissect(pattern, 40)
    print(f"Symbolic dissection estimate {tree.factor_blocks * block_bytes / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
