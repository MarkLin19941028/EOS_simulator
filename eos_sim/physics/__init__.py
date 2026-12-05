"""Continuum thin-film physics solvers and simulation runner."""

from eos_sim.physics.charging import ChargingKeyframe, ChargingModule, ChargingResult
from eos_sim.physics.etching import EtchingKeyframe, EtchingModule, EtchingResult
from eos_sim.physics.film_solver import ContinuumFilmSolver, FilmSolverState
from eos_sim.physics.pre import PREKeyframe, PREModule, PREResult
from eos_sim.physics.radial import (
    RadialProfile,
    WaferGrid,
    build_wafer_grid,
    compute_radial_profile,
)
from eos_sim.physics.runner import (
    CoupledPhysicsModule,
    FilmKeyframe,
    MassBalanceSummary,
    SimulationResult,
    TimeSeriesDiagnostics,
    compute_dry_out_front,
    run_simulation,
)

__all__ = [
    "ChargingKeyframe",
    "ChargingModule",
    "ChargingResult",
    "ContinuumFilmSolver",
    "CoupledPhysicsModule",
    "EtchingKeyframe",
    "EtchingModule",
    "EtchingResult",
    "FilmKeyframe",
    "FilmSolverState",
    "MassBalanceSummary",
    "PREKeyframe",
    "PREModule",
    "PREResult",
    "RadialProfile",
    "SimulationResult",
    "TimeSeriesDiagnostics",
    "WaferGrid",
    "build_wafer_grid",
    "compute_dry_out_front",
    "compute_radial_profile",
    "run_simulation",
]
