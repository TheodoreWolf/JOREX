"""Regression checks for the JOREX package-layering DAG and top-level exports."""

import ast
import collections
from pathlib import Path

import jorex
from jorex.core import sampling
from jorex.diagnostics import field_lines

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "jorex"

LAYERS = {
    "core": 0,
    "physics": 1,
    "models": 2,
    "solvers": 3,
    "diagnostics": 4,
    "io": 5,
    "setup": 6,
    "stepping": 7,
}


def _imported_subpackages(path: Path, rel: Path):
    """Yield (lineno, dst_layer, statement) for every intra-jorex import in path."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pkg_parts = list(rel.parts[:-1])
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            stmt = ast.unparse(node)
            if node.level > 0:
                up = node.level - 1
                if up > len(pkg_parts):
                    continue
                base = pkg_parts[: len(pkg_parts) - up]
                if node.module:
                    target = base + node.module.split(".")
                    if target:
                        yield node.lineno, target[0], stmt
                elif base:
                    yield node.lineno, base[0], stmt
                else:
                    for alias in node.names:
                        yield node.lineno, alias.name, stmt
            elif node.module == "jorex":
                for alias in node.names:
                    yield node.lineno, alias.name, stmt
            elif node.module and node.module.startswith("jorex."):
                yield node.lineno, node.module.split(".")[1], stmt
        elif isinstance(node, ast.Import):
            stmt = ast.unparse(node)
            for alias in node.names:
                if alias.name == "jorex":
                    yield node.lineno, "jorex", stmt
                elif alias.name.startswith("jorex."):
                    yield node.lineno, alias.name.split(".")[1], stmt


def _subpackage_graph():
    graph = {layer: set() for layer in LAYERS}
    violations = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT)
        if len(rel.parts) < 2 or rel.parts[0] not in LAYERS:
            continue
        src = rel.parts[0]
        for lineno, dst, stmt in _imported_subpackages(path, rel):
            if dst == "jorex":
                violations.append(f"{rel}:{lineno} ({src} -> root jorex): {stmt}")
                continue
            if dst not in LAYERS:
                continue
            if dst != src:
                graph[src].add(dst)
            if LAYERS[dst] > LAYERS[src]:
                violations.append(f"{rel}:{lineno} ({src} -> {dst}): {stmt}")
    return graph, violations


def test_all_subpackages_registered_in_layer_dag():
    subpackages = {
        p.name
        for p in PACKAGE_ROOT.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "__init__.py").exists()
    }
    assert subpackages == set(LAYERS)


def test_zero_upward_imports_across_layers():
    _, violations = _subpackage_graph()
    assert not violations, "Upward or root-cycle imports found:\n" + "\n".join(violations)


def test_zero_circular_imports_between_subpackages():
    graph, _ = _subpackage_graph()
    # Kahn's topological sort detects any cycle in the directed subpackage graph.
    indegree = {layer: 0 for layer in LAYERS}
    for targets in graph.values():
        for dst in targets:
            indegree[dst] += 1
    queue = collections.deque(layer for layer, deg in indegree.items() if deg == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for dst in graph[node]:
            indegree[dst] -= 1
            if indegree[dst] == 0:
                queue.append(dst)
    assert visited == len(LAYERS), f"Circular subpackage dependency detected: {graph}"


def test_public_exports_and_sampling_reexports():
    expected = (
        "StepperHistory",
        "FactorCache",
        "RMPBasis",
        "Stabilization",
        "prepare_distributed_stepper",
        "ParticleTracker",
        "Actuators",
        "ActuatorSources",
        "Annuli",
        "Clouds",
        "CurrentState",
        "DeviceActuatorContext",
        "PelletBuffer",
        "prepare_device_actuators",
        "step_pellets",
        "gas_clouds",
        "eccd_annuli",
        "merge_clouds",
        "advance_actuators",
        "DeviceTargetHeatFlux",
        "DevicePointSample",
        "DeviceVolumeSummary",
        "prepare_modal_energies",
        "prepare_target_heat_flux",
        "prepare_point_probes",
        "prepare_volume_summary",
        "solve_diverted_equilibrium",
        "target_heat_flux",
        "sol_currents",
        "wall_forces",
        "synthetic_chord",
        "read_imas_profiles",
        "write_imas_profiles",
        "read_gvec",
        "HarmonicMesh",
        "Stellarator",
        "StellaratorPhysics",
        "NeutralParticles",
        "NeutralStep",
        "evolve_neutrals",
        "advance_kinetic_neutrals",
        "write_kinetic_checkpoint",
        "load_kinetic_checkpoint",
    )
    for name in expected:
        assert name in jorex.__all__
        assert hasattr(jorex, name)

    for helper in (
        "FieldSample",
        "_angles",
        "_cross",
        "_edge_adjacency",
        "_edge_param",
        "_flux_range",
        "_geometry",
        "_locate",
        "_neighbours",
        "_place_on_edge",
        "_sample",
        "_validate",
    ):
        assert getattr(field_lines, helper) is getattr(sampling, helper)
