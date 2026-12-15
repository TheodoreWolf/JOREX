"""JOREK element calculations and differentiable MHD timestepping in JAX."""

from jax import config as _config

# The reference stores both coefficients and intermediate results in binary64.
_config.update("jax_enable_x64", True)

from .bootstrap import Bootstrap, BootstrapSurfaces, bootstrap_surfaces
from .checkpoint import compare_step, write_checkpoint
from .device_equilibrium import EquilibriumSolution
from .diagnostics import harmonic_energies, modal_energies
from .eqdsk import GEQDSK, read_eqdsk
from .equilibrium import fixed_boundary_fluxes
from .field_lines import FieldLines, FieldSample, sample_fields, trace_field_lines
from .initialization import (
    Equilibrium,
    flux_aligned_mesh,
    initial_state,
    initialize_from_namelist,
    prepare_equilibrium,
    solve_equilibrium,
)
from .integrals import volume_integrals
from .kink import CircularProfile
from .layout import FieldLayout
from .loops import while_loop_bounded, whilei_loop
from .magnetic import magnetic_comparison
from .mesh import CubicMesh, GridSpacing, polar_mesh, rectangular_mesh, square_polar_mesh
from .model199 import ParallelFlow, ReducedMHD
from .model710 import FullMHD
from .modular import FullTransport, ModularTransport
from .namelist import RunConfiguration, TimeBlock, load_namelist, read_profile_files
from .neutrals import FluidNeutrals, NeutralRates, neutral_rates
from .newton import NewtonOptions
from .output import JorekHistory
from .positivity import PositiveBounds, PositivityError, positive_bounds
from .profiles import (
    Diffusivity,
    EquilibriumProfiles,
    FluxProfile,
    Neoclassical,
    NumericalProfile,
    read_profile,
)
from .radial import ModeFamilies
from .restart import Restart, load_restart
from .rmp import RMP, boundary_nodes
from .solver import (
    NewtonHistory,
    Solve,
    SolverSession,
    solve_linear_device,
    solve_linear_device_with_info,
)
from .surfaces import FluxSurfaces, flux_surfaces
from .timestep import (
    AdaptiveTime,
    DeviceStepper,
    StepRejected,
    advance,
    advance_adaptive,
    prepare_stepper,
)
from .trajectory import TrajectoryComparison, compare_physics, compare_trajectory
from .two_temperature import SpeciesHeat, TwoTemperature, electron_ion_exchange
from .vtk import write_field_lines, write_vtk

__all__ = [
    "GEQDSK",
    "RMP",
    "AdaptiveTime",
    "Bootstrap",
    "BootstrapSurfaces",
    "CircularProfile",
    "CubicMesh",
    "DeviceStepper",
    "Diffusivity",
    "Equilibrium",
    "EquilibriumProfiles",
    "EquilibriumSolution",
    "FieldLayout",
    "FieldLines",
    "FieldSample",
    "FluidNeutrals",
    "FluxProfile",
    "FluxSurfaces",
    "FullMHD",
    "FullTransport",
    "GridSpacing",
    "JorekHistory",
    "ModeFamilies",
    "ModularTransport",
    "Neoclassical",
    "NeutralRates",
    "NewtonHistory",
    "NewtonOptions",
    "NumericalProfile",
    "ParallelFlow",
    "PositiveBounds",
    "PositivityError",
    "ReducedMHD",
    "Restart",
    "RunConfiguration",
    "Solve",
    "SolverSession",
    "SpeciesHeat",
    "StepRejected",
    "TimeBlock",
    "TrajectoryComparison",
    "TwoTemperature",
    "advance",
    "advance_adaptive",
    "bootstrap_surfaces",
    "boundary_nodes",
    "compare_physics",
    "compare_step",
    "compare_trajectory",
    "electron_ion_exchange",
    "fixed_boundary_fluxes",
    "flux_aligned_mesh",
    "flux_surfaces",
    "harmonic_energies",
    "initial_state",
    "initialize_from_namelist",
    "load_namelist",
    "load_restart",
    "magnetic_comparison",
    "modal_energies",
    "neutral_rates",
    "polar_mesh",
    "positive_bounds",
    "prepare_equilibrium",
    "prepare_stepper",
    "read_eqdsk",
    "read_profile",
    "read_profile_files",
    "rectangular_mesh",
    "sample_fields",
    "solve_equilibrium",
    "solve_linear_device",
    "solve_linear_device_with_info",
    "square_polar_mesh",
    "trace_field_lines",
    "volume_integrals",
    "while_loop_bounded",
    "whilei_loop",
    "write_checkpoint",
    "write_field_lines",
    "write_vtk",
]
