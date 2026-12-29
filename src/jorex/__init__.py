"""JOREK element calculations and differentiable MHD timestepping in JAX."""

from jax import config as _config

# The reference stores both coefficients and intermediate results in binary64.
_config.update("jax_enable_x64", True)

from .core.flux import fixed_boundary_fluxes
from .core.fourier import Spectrum
from .core.geometry3d import HarmonicMesh
from .core.layout import FieldLayout
from .core.mesh import (
    BoundaryRegion,
    CellRegion,
    CubicMesh,
    GridSpacing,
    polar_mesh,
    rectangular_mesh,
    square_polar_mesh,
)
from .core.restart import Restart, load_restart
from .diagnostics.energies import harmonic_energies, modal_energies
from .diagnostics.field_lines import FieldLines, FieldSample, sample_fields, trace_field_lines
from .diagnostics.integrals import volume_integrals
from .diagnostics.magnetic import magnetic_comparison
from .diagnostics.sol import sol_currents
from .diagnostics.surfaces import FluxSurfaces, flux_surfaces
from .diagnostics.synthetic import ChordSignal, synthetic_chord, thomson_profiles
from .diagnostics.targets import strike_points, target_heat_flux
from .diagnostics.trajectory import TrajectoryComparison, compare_physics, compare_trajectory
from .diagnostics.wall import wall_forces
from .io.checkpoint import compare_step, write_checkpoint
from .io.gvec import GvecEquilibrium, read_gvec
from .io.imas import (
    ProfileUnits,
    plasma_profiles_ids,
    profiles_from_ids,
    read_imas_profiles,
    synthetic_ids,
    write_imas_profiles,
)
from .io.output import JorekHistory
from .io.vtk import write_field_lines, write_vtk
from .models.model183 import StellaratorPhysics
from .models.model199 import ParallelFlow, ReducedMHD
from .models.model710 import FullMHD
from .models.reference.kink import CircularProfile
from .physics.adas import ChargeExchangeRate, CoronalRadiation, read_adas, read_ccd
from .physics.bootstrap import Bootstrap, BootstrapSurfaces, bootstrap_surfaces
from .physics.charge_exchange import ChargeExchangeFeedback, kinetic_charge_exchange
from .physics.cutoffs import HeatCutoffs, TransportCutoffs
from .physics.guiding_centers import GuidingCenters
from .physics.impurities import BackgroundImpurity
from .physics.impurity600 import Impurity600
from .physics.impurity750 import Impurity750
from .physics.kinetic_neutrals import NeutralParticles, NeutralStep, evolve_neutrals
from .physics.kinetic_runaways import RunawayParticles
from .physics.modular import FullTransport, ModularTransport
from .physics.neutrals import FluidNeutrals, NeutralRates, neutral_rates
from .physics.profiles import (
    Diffusivity,
    EquilibriumProfiles,
    FluxProfile,
    Neoclassical,
    NumericalProfile,
    read_profile,
)
from .physics.rmp import RMP, boundary_nodes
from .physics.runaways import RunawayMoments
from .physics.sheath import Sheath
from .physics.stabilization import Stabilization
from .physics.two_temperature import SpeciesHeat, TwoTemperature, electron_ion_exchange
from .setup.device_equilibrium import EquilibriumSolution
from .setup.diverted import diverted_equilibrium
from .setup.eqdsk import GEQDSK, read_eqdsk
from .setup.initialization import (
    Equilibrium,
    flux_aligned_mesh,
    initial_state,
    initialize_from_namelist,
    prepare_equilibrium,
    solve_equilibrium,
)
from .setup.namelist import RunConfiguration, TimeBlock, load_namelist, read_profile_files
from .solvers.linear import (
    NewtonHistory,
    Solve,
    SolverSession,
    solve_linear_device,
    solve_linear_device_with_info,
)
from .solvers.newton import NewtonOptions
from .solvers.positivity import PositiveBounds, PositivityError, positive_bounds
from .solvers.radial import ModeFamilies
from .stepping.actuators import (
    ECCD,
    PID,
    Actuators,
    ActuatorStep,
    Gas,
    Pellet,
    Valve,
    Waveform,
    advance_actuators,
    prepare_actuators,
)
from .stepping.distributed import DistributedStepper, prepare_distributed_stepper
from .stepping.eccd import CurrentState
from .stepping.loops import while_loop_bounded, whilei_loop
from .stepping.neutrals import (
    advance_kinetic_neutrals,
    load_kinetic_checkpoint,
    write_kinetic_checkpoint,
)
from .stepping.particles import ParticleStep, ParticleTracker
from .stepping.runaways import RunawayStep, RunawayTracker
from .stepping.stellarator import Stellarator, StellaratorState
from .stepping.stepper import (
    AdaptiveTime,
    DeviceStepper,
    StepperHistory,
    StepRejected,
    prepare_stepper,
)
from .stepping.timestep import advance, advance_adaptive

__all__ = [
    "ECCD",
    "GEQDSK",
    "PID",
    "RMP",
    "ActuatorStep",
    "Actuators",
    "AdaptiveTime",
    "BackgroundImpurity",
    "Bootstrap",
    "BootstrapSurfaces",
    "BoundaryRegion",
    "CellRegion",
    "ChargeExchangeFeedback",
    "ChargeExchangeRate",
    "ChordSignal",
    "CircularProfile",
    "CoronalRadiation",
    "CubicMesh",
    "CurrentState",
    "DeviceStepper",
    "Diffusivity",
    "DistributedStepper",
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
    "Gas",
    "GridSpacing",
    "GuidingCenters",
    "GvecEquilibrium",
    "HarmonicMesh",
    "HeatCutoffs",
    "Impurity600",
    "Impurity750",
    "JorekHistory",
    "ModeFamilies",
    "ModularTransport",
    "Neoclassical",
    "NeutralParticles",
    "NeutralRates",
    "NeutralStep",
    "NewtonHistory",
    "NewtonOptions",
    "NumericalProfile",
    "ParallelFlow",
    "ParticleStep",
    "ParticleTracker",
    "Pellet",
    "PositiveBounds",
    "PositivityError",
    "ProfileUnits",
    "ReducedMHD",
    "Restart",
    "RunConfiguration",
    "RunawayMoments",
    "RunawayParticles",
    "RunawayStep",
    "RunawayTracker",
    "Sheath",
    "Solve",
    "SolverSession",
    "SpeciesHeat",
    "Spectrum",
    "Stabilization",
    "Stellarator",
    "StellaratorPhysics",
    "StellaratorState",
    "StepRejected",
    "StepperHistory",
    "TimeBlock",
    "TrajectoryComparison",
    "TransportCutoffs",
    "TwoTemperature",
    "Valve",
    "Waveform",
    "advance",
    "advance_actuators",
    "advance_adaptive",
    "advance_kinetic_neutrals",
    "bootstrap_surfaces",
    "boundary_nodes",
    "compare_physics",
    "compare_step",
    "compare_trajectory",
    "diverted_equilibrium",
    "electron_ion_exchange",
    "evolve_neutrals",
    "fixed_boundary_fluxes",
    "flux_aligned_mesh",
    "flux_surfaces",
    "harmonic_energies",
    "initial_state",
    "initialize_from_namelist",
    "kinetic_charge_exchange",
    "load_kinetic_checkpoint",
    "load_namelist",
    "load_restart",
    "magnetic_comparison",
    "modal_energies",
    "neutral_rates",
    "plasma_profiles_ids",
    "polar_mesh",
    "positive_bounds",
    "prepare_actuators",
    "prepare_distributed_stepper",
    "prepare_equilibrium",
    "prepare_stepper",
    "profiles_from_ids",
    "read_adas",
    "read_ccd",
    "read_eqdsk",
    "read_gvec",
    "read_imas_profiles",
    "read_profile",
    "read_profile_files",
    "rectangular_mesh",
    "sample_fields",
    "sol_currents",
    "solve_equilibrium",
    "solve_linear_device",
    "solve_linear_device_with_info",
    "square_polar_mesh",
    "strike_points",
    "synthetic_chord",
    "synthetic_ids",
    "target_heat_flux",
    "thomson_profiles",
    "trace_field_lines",
    "volume_integrals",
    "wall_forces",
    "while_loop_bounded",
    "whilei_loop",
    "write_checkpoint",
    "write_field_lines",
    "write_imas_profiles",
    "write_kinetic_checkpoint",
    "write_vtk",
]
