"""Top-level headless simulation entry point for the 2D continuum thin-film solver."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig, SimConfigSI
from eos_sim.core.kinematics import KinematicsState, build_kinematics_timeline
from eos_sim.core.models import FluidProperties, FluidPropertiesSI, MachineConfig, Recipe
from eos_sim.core.units import m3_to_ml, m_to_mm, m_to_um, um_to_m
from eos_sim.physics.film_solver import ContinuumFilmSolver, FilmSolverState
from eos_sim.physics.radial import (
    RadialProfile,
    WaferGrid,
    build_wafer_grid,
    compute_radial_profile,
)

_KINEMATIC_SUBSTEP_MAX_DT_S = 0.005
_MAX_KINEMATIC_SUBSTEPS = 12


class CoupledPhysicsModule(Protocol):
    """Protocol for downstream physics modules (Etching, PRE, Charging) in Issues 05-07."""

    name: str

    def on_step(
        self,
        dt_s: float,
        film_state: FilmSolverState,
        kin_state: KinematicsState,
        grid: WaferGrid,
        sim_config_si: SimConfigSI,
    ) -> None: ...

    def finalize(self, grid: WaferGrid, sim_config_si: SimConfigSI) -> Any: ...


@dataclass(frozen=True)
class MassBalanceSummary:
    """Global liquid volume accounting across the full simulation (mL)."""

    initial_volume_ml: float
    injected_volume_ml: float
    spun_off_volume_ml: float
    evaporated_volume_ml: float
    remaining_volume_ml: float
    relative_error: float


@dataclass(frozen=True)
class FilmKeyframe:
    """Lightweight snapshot for interactive Time Scrubber and streaming video frames."""

    time_s: float
    process_index: int
    active_arm_id: int
    rpm: float
    wafer_angle_rad: float
    nozzle_pos_chamber_mm: tuple[float, float] | None
    nozzle_pos_wafer_mm: tuple[float, float] | None
    film_thickness_um: NDArray[np.float32]
    wet_mask: NDArray[np.bool_]
    wet_coverage_pct: float
    dry_out_front_radius_mm: float


@dataclass(frozen=True)
class TimeSeriesDiagnostics:
    """Scalar time-series diagnostics recorded over the recipe duration."""

    time_s: NDArray[np.float64]
    rpm: NDArray[np.float64]
    wet_coverage_pct: NDArray[np.float64]
    dry_out_front_radius_mm: NDArray[np.float64]
    mean_thickness_um: NDArray[np.float64]
    dry_out_time_s: float | None
    dry_out_timestamp_s: float | None


@dataclass(frozen=True)
class SimulationResult:
    """Complete headless output from run_simulation."""

    recipe_name: str
    total_duration_s: float
    grid: WaferGrid
    final_film_thickness_um: NDArray[np.float64]
    final_wall_shear_pa: NDArray[np.float64]
    final_velocity_mag_m_s: NDArray[np.float64]
    final_chemical_freshness: NDArray[np.float64]
    final_wet_mask: NDArray[np.bool_]
    final_dry_out_front_mask: NDArray[np.bool_]
    final_wet_coverage_pct: float
    radial_film_thickness_um: RadialProfile
    radial_wall_shear_pa: RadialProfile
    radial_chemical_freshness: RadialProfile
    time_series: TimeSeriesDiagnostics
    keyframes: tuple[FilmKeyframe, ...]
    mass_balance: MassBalanceSummary
    substeps_taken: int
    module_outputs: dict[str, Any] = field(default_factory=dict)


class _DryOutTracker:
    """Sub-step-accurate tracker for Wet/Dry transitions and Dry-out Time."""

    def __init__(
        self,
        dry_out_threshold_pct: float,
        initial_wet_pct: float,
        initial_kin: KinematicsState,
    ) -> None:
        self.threshold = dry_out_threshold_pct
        self.was_wet = initial_wet_pct > dry_out_threshold_pct
        self.prev_flowing = initial_kin.flow_rate_m3_s > 0.0
        self.spin_dry_start_s: float | None = (
            0.0 if (self.was_wet and not self.prev_flowing and initial_kin.active_arm_id == 0) else None
        )
        self.dry_out_timestamp_s: float | None = None
        self.dry_out_time_s: float | None = None

    def update(self, t_s: float, kin_state: KinematicsState, wet_pct: float) -> None:
        is_flowing = kin_state.flow_rate_m3_s > 0.0
        is_wet = wet_pct > self.threshold

        if is_wet:
            self.was_wet = True
            self.dry_out_timestamp_s = None
            self.dry_out_time_s = None

        if self.prev_flowing and not is_flowing:
            self.spin_dry_start_s = t_s
            self.dry_out_timestamp_s = None
            self.dry_out_time_s = None
        elif not is_flowing and kin_state.active_arm_id == 0 and self.spin_dry_start_s is None and self.was_wet:
            self.spin_dry_start_s = t_s

        self.prev_flowing = is_flowing

        if self.was_wet and not is_flowing and not is_wet and self.dry_out_timestamp_s is None:
            self.dry_out_timestamp_s = t_s
            base_t = self.spin_dry_start_s if self.spin_dry_start_s is not None else 0.0
            self.dry_out_time_s = max(0.0, t_s - base_t)


def compute_dry_out_front(
    wet_mask: NDArray[np.bool_], grid: WaferGrid
) -> tuple[NDArray[np.bool_], float]:
    """Identify wet cells bordering dry wafer cells and compute mean front radius (mm)."""
    dry_wafer = grid.wafer_mask & (~wet_mask)
    if not np.any(wet_mask):
        return np.zeros_like(wet_mask), 0.0
    if not np.any(dry_wafer):
        return np.zeros_like(wet_mask), m_to_mm(grid.wafer_radius_m)

    adj_dry = np.zeros_like(wet_mask)
    adj_dry[:, :-1] |= dry_wafer[:, 1:]
    adj_dry[:, 1:] |= dry_wafer[:, :-1]
    adj_dry[:-1, :] |= dry_wafer[1:, :]
    adj_dry[1:, :] |= dry_wafer[:-1, :]

    front_mask = wet_mask & adj_dry
    if not np.any(front_mask):
        return front_mask, float(np.max(grid.r_m[wet_mask]) * m_to_mm(1.0))
    front_radius_mm = float(np.mean(grid.r_m[front_mask]) * m_to_mm(1.0))
    return front_mask, front_radius_mm


def _to_point_tuple(vec: NDArray[np.float64] | None) -> tuple[float, float] | None:
    if vec is None:
        return None
    return (float(vec[0]), float(vec[1]))


def _make_keyframe(
    kin_state: KinematicsState,
    film_state: FilmSolverState,
    front_radius_mm: float,
) -> FilmKeyframe:
    return FilmKeyframe(
        time_s=kin_state.time_s,
        process_index=kin_state.process_index,
        active_arm_id=kin_state.active_arm_id,
        rpm=kin_state.rpm,
        wafer_angle_rad=kin_state.wafer_angle_rad,
        nozzle_pos_chamber_mm=_to_point_tuple(kin_state.nozzle_pos_chamber_mm),
        nozzle_pos_wafer_mm=_to_point_tuple(kin_state.nozzle_pos_wafer_mm),
        film_thickness_um=(film_state.h_m * m_to_um(1.0)).astype(np.float32),
        wet_mask=film_state.wet_mask.copy(),
        wet_coverage_pct=film_state.wet_coverage_pct,
        dry_out_front_radius_mm=front_radius_mm,
    )


def _mean_wafer_thickness_um(film_state: FilmSolverState, grid: WaferGrid) -> float:
    if grid.n_wafer_cells == 0:
        return 0.0
    return float(np.mean(film_state.h_m[grid.wafer_mask]) * m_to_um(1.0))


def _fluid_cache_key(fluid: FluidProperties) -> tuple[Any, ...]:
    return (
        fluid.name,
        fluid.density_kg_m3,
        fluid.viscosity_mpa_s,
        fluid.surface_tension_mn_m,
        fluid.evaporation_rate_um_s,
        fluid.conductivity_s_m,
        fluid.relative_permittivity,
    )


def run_simulation(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    modules: Sequence[CoupledPhysicsModule] | None = None,
    *,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
    frame_callback: Callable[[FilmKeyframe], None] | None = None,
    record_keyframes: bool = True,
) -> SimulationResult:
    """Execute a full headless 2D continuum thin-film simulation for a Recipe."""
    machine = machine_config if machine_config is not None else MachineConfig.eos()
    cfg = sim_config if sim_config is not None else SimConfig()
    cfg_si = cfg.to_si()
    machine_si = machine.to_si()

    macro_dt = (1.0 / cfg.output_fps) if dt_macro_s is None else float(dt_macro_s)
    if macro_dt <= 0.0:
        raise ValueError(f"dt_macro_s must be > 0, got {macro_dt}")

    grid = build_wafer_grid(
        resolution=cfg_si.grid_resolution,
        wafer_radius_m=machine_si.wafer.radius_m,
    )
    timeline = build_kinematics_timeline(recipe, machine, cfg)
    solver = ContinuumFilmSolver(
        grid=grid,
        sim_config_si=cfg_si,
        initial_thickness_m=um_to_m(initial_film_thickness_um),
        initial_freshness=initial_freshness,
    )

    default_fluid_si = FluidProperties.diw().to_si()
    fluid_si_cache: dict[tuple[Any, ...], FluidPropertiesSI] = {}

    def get_fluid_si(kin_state: KinematicsState) -> FluidPropertiesSI:
        if kin_state.fluid is None:
            return default_fluid_si
        key = _fluid_cache_key(kin_state.fluid)
        cached = fluid_si_cache.get(key)
        if cached is None:
            cached = kin_state.fluid.to_si()
            fluid_si_cache[key] = cached
        return cached

    total_t = timeline.total_duration_s
    kin_0 = timeline.sample(0.0)
    solver.update_derived_fields(omega_rad_s=kin_0.omega_rad_s, fluid_si=get_fluid_si(kin_0))
    film_0 = solver.state()
    _, front_r_0 = compute_dry_out_front(film_0.wet_mask, grid)

    keyframes: list[FilmKeyframe] = []
    keyframe_interval = 1.0 / cfg.keyframe_fps
    next_keyframe_t = 0.0

    if record_keyframes or frame_callback is not None:
        kf_0 = _make_keyframe(kin_0, film_0, front_r_0)
        if record_keyframes:
            keyframes.append(kf_0)
            next_keyframe_t = keyframe_interval
        if frame_callback is not None:
            frame_callback(kf_0)

    ts_time: list[float] = [0.0]
    ts_rpm: list[float] = [kin_0.rpm]
    ts_wet_pct: list[float] = [film_0.wet_coverage_pct]
    ts_front_r: list[float] = [front_r_0]
    ts_mean_um: list[float] = [_mean_wafer_thickness_um(film_0, grid)]
    next_log_t = cfg.report_log_interval_s

    dry_tracker = _DryOutTracker(cfg.dry_out_threshold_pct, film_0.wet_coverage_pct, kin_0)

    t_cursor = 0.0
    while t_cursor < total_t - 1.0e-12:
        step_dt = min(macro_dt, total_t - t_cursor)
        n_kin_sub = max(
            1,
            min(_MAX_KINEMATIC_SUBSTEPS, math.ceil(step_dt / _KINEMATIC_SUBSTEP_MAX_DT_S)),
        )
        sub_dt = step_dt / float(n_kin_sub)
        sub_states = timeline.sample_substeps(t_cursor, step_dt, n_kin_sub)

        for idx_sub, st in enumerate(sub_states):
            fluid_si = get_fluid_si(st)
            solver.step(
                dt_s=sub_dt,
                omega_rad_s=st.omega_rad_s,
                fluid_si=fluid_si,
                flow_rate_m3_s=st.flow_rate_m3_s,
                nozzle_pos_wafer_m=st.nozzle_pos_wafer_m,
            )
            film_sub = solver.state()
            dry_tracker.update(t_cursor + (idx_sub + 1) * sub_dt, st, film_sub.wet_coverage_pct)
            if modules:
                for mod in modules:
                    mod.on_step(sub_dt, film_sub, st, grid, cfg_si)

        t_cursor += step_dt
        kin_cur = sub_states[-1]
        film_cur = solver.state()

        is_final_step = t_cursor >= total_t - 1.0e-12
        need_log = t_cursor + 1.0e-12 >= next_log_t or is_final_step
        need_kf = record_keyframes and (t_cursor + 1.0e-12 >= next_keyframe_t or is_final_step)

        if need_log or need_kf or frame_callback is not None:
            _, front_r_cur = compute_dry_out_front(film_cur.wet_mask, grid)
            if need_log:
                ts_time.append(t_cursor)
                ts_rpm.append(kin_cur.rpm)
                ts_wet_pct.append(film_cur.wet_coverage_pct)
                ts_front_r.append(front_r_cur)
                ts_mean_um.append(_mean_wafer_thickness_um(film_cur, grid))
                while next_log_t <= t_cursor + 1.0e-12:
                    next_log_t += cfg.report_log_interval_s

            if need_kf or frame_callback is not None:
                kf = _make_keyframe(kin_cur, film_cur, front_r_cur)
                if frame_callback is not None:
                    frame_callback(kf)
                if need_kf:
                    keyframes.append(kf)
                    while next_keyframe_t <= t_cursor + 1.0e-12:
                        next_keyframe_t += keyframe_interval

    final_state = solver.state()
    final_front_mask, _ = compute_dry_out_front(final_state.wet_mask, grid)
    final_h_um = final_state.h_m * m_to_um(1.0)
    final_vel_mag = np.hypot(final_state.ux_m_s, final_state.uy_m_s)

    radial_h = compute_radial_profile(
        final_h_um,
        grid,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    radial_tau = compute_radial_profile(
        final_state.tau_w_pa,
        grid,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    radial_c = compute_radial_profile(
        final_state.c,
        grid,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )

    total_in = solver.initial_volume_m3 + solver.injected_volume_m3
    expected_rem = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
    rel_err = (
        abs(expected_rem - solver.remaining_volume_m3) / total_in
        if total_in > 0.0
        else 0.0
    )
    mass_balance = MassBalanceSummary(
        initial_volume_ml=m3_to_ml(solver.initial_volume_m3),
        injected_volume_ml=m3_to_ml(solver.injected_volume_m3),
        spun_off_volume_ml=m3_to_ml(solver.spun_off_volume_m3),
        evaporated_volume_ml=m3_to_ml(solver.evaporated_volume_m3),
        remaining_volume_ml=m3_to_ml(solver.remaining_volume_m3),
        relative_error=rel_err,
    )

    module_outputs: dict[str, Any] = {}
    if modules:
        for mod in modules:
            module_outputs[mod.name] = mod.finalize(grid, cfg_si)

    return SimulationResult(
        recipe_name=recipe.name,
        total_duration_s=total_t,
        grid=grid,
        final_film_thickness_um=final_h_um.copy(),
        final_wall_shear_pa=final_state.tau_w_pa.copy(),
        final_velocity_mag_m_s=final_vel_mag,
        final_chemical_freshness=final_state.c.copy(),
        final_wet_mask=final_state.wet_mask.copy(),
        final_dry_out_front_mask=final_front_mask,
        final_wet_coverage_pct=final_state.wet_coverage_pct,
        radial_film_thickness_um=radial_h,
        radial_wall_shear_pa=radial_tau,
        radial_chemical_freshness=radial_c,
        time_series=TimeSeriesDiagnostics(
            time_s=np.asarray(ts_time, dtype=np.float64),
            rpm=np.asarray(ts_rpm, dtype=np.float64),
            wet_coverage_pct=np.asarray(ts_wet_pct, dtype=np.float64),
            dry_out_front_radius_mm=np.asarray(ts_front_r, dtype=np.float64),
            mean_thickness_um=np.asarray(ts_mean_um, dtype=np.float64),
            dry_out_time_s=dry_tracker.dry_out_time_s,
            dry_out_timestamp_s=dry_tracker.dry_out_timestamp_s,
        ),
        keyframes=tuple(keyframes),
        mass_balance=mass_balance,
        substeps_taken=solver.substeps_taken,
        module_outputs=module_outputs,
    )
