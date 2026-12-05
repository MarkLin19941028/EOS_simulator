"""Multi-core ProcessPool batch export engine and cancellable background job manager."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Literal, Sequence
import uuid

from eos_sim.core.config import SimConfig
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.core.recipe_io import load_legacy_recipe, load_recipe_json
from eos_sim.physics.charging import ChargingModule
from eos_sim.physics.etching import EtchingModule
from eos_sim.physics.pre import PREModule
from eos_sim.physics.runner import CoupledPhysicsModule, SimulationResult, run_simulation
from eos_sim.reporting.comparison import (
    PORComparisonReport,
    available_metrics_for_results,
    compare_simulation_results,
    validate_grid_alignment,
)
from eos_sim.reporting.export import (
    export_charging_radial_csv,
    export_comparison_radial_csv,
    export_comparison_summary_csv,
    export_defect_map_csv,
    export_etching_radial_csv,
    export_moving_pattern_csv,
    export_pre_radial_csv,
    export_radial_profile_csv,
    export_time_series_csv,
    render_charging_summary_png,
    render_etching_summary_png,
    render_film_summary_png,
    render_moving_pattern_png,
    render_pre_summary_png,
)
from eos_sim.reporting.video_stream import (
    StreamingChargingVideoWriter,
    StreamingEtchingVideoWriter,
    StreamingFilmVideoWriter,
    StreamingPREVideoWriter,
)

BatchRecipeStatus = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"]


class BatchJobStatus(str, Enum):
    """Lifecycle states of an asynchronous Batch Export job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class BatchRecipeInput:
    """Input specification for a single recipe in a batch export run."""

    name: str
    recipe: Recipe | None = None
    recipe_path: Path | None = None
    machine_config: MachineConfig | None = None
    sim_config: SimConfig | None = None

    def __post_init__(self) -> None:
        if self.recipe is None and self.recipe_path is None:
            raise ValueError(
                f"BatchRecipeInput {self.name!r} requires either recipe or recipe_path"
            )


@dataclass(frozen=True)
class BatchExportOptions:
    """Module selection, parallelism, and POR comparison options for batch export."""

    include_film: bool = True
    include_etching: bool = False
    include_pre: bool = False
    include_charging: bool = False
    include_moving_pattern: bool = False
    include_video: bool = False
    por_recipe_name: str | None = None
    generate_por_comparison: bool = True
    max_workers: int = 2
    video_frame_size: tuple[int, int] = (480, 480)
    video_vmax_um: float = 100.0
    dt_macro_s: float | None = None
    initial_film_thickness_um: float = 0.0
    initial_freshness: float = 0.0
    grid_resolution_override: int | None = None

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {self.max_workers}")


@dataclass(frozen=True)
class BatchRecipeOutcome:
    """Execution outcome and generated artifact paths for a single batch recipe."""

    recipe_name: str
    status: BatchRecipeStatus
    duration_s: float
    output_dir: Path | None
    output_files: dict[str, Path]
    error: str | None = None


@dataclass(frozen=True)
class BatchExportReport:
    """Complete summary of a multi-core batch export run."""

    output_dir: Path
    options: BatchExportOptions
    outcomes: tuple[BatchRecipeOutcome, ...]
    por_recipe_name: str | None
    comparison_reports: dict[str, PORComparisonReport]
    comparison_files: dict[str, Path]
    cancelled: bool
    total_duration_s: float

    @property
    def succeeded_count(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "COMPLETED")

    @property
    def failed_count(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "FAILED")

    @property
    def cancelled_count(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "CANCELLED")


@dataclass(frozen=True)
class BatchJobSnapshot:
    """Immutable status view safe to read across Streamlit reruns."""

    job_id: str
    status: BatchJobStatus
    completed_recipes: int
    total_recipes: int
    current_recipe: str | None
    recipe_statuses: dict[str, BatchRecipeStatus]
    error: str | None = None
    submitted_at: float = 0.0
    finished_at: float | None = None


@dataclass
class _BatchJobEntry:
    job_id: str
    total_recipes: int
    submitted_at: float
    cancel_event: threading.Event
    recipe_statuses: dict[str, BatchRecipeStatus]
    status: BatchJobStatus = BatchJobStatus.PENDING
    completed_recipes: int = 0
    current_recipe: str | None = None
    error: str | None = None
    finished_at: float | None = None
    report: BatchExportReport | None = None


def sanitize_output_name(name: str) -> str:
    """Convert an arbitrary recipe name into a filesystem-safe directory slug."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "recipe"


def load_recipe_bundle_from_path(
    filepath: str | Path,
) -> tuple[Recipe, MachineConfig, SimConfig]:
    """Load a v2 JSON or legacy v1 .txt/.csv recipe bundle from disk."""
    path = Path(filepath)
    if path.suffix.lower() == ".json":
        bundle = load_recipe_json(path)
    else:
        bundle = load_legacy_recipe(path)
    return bundle.recipe, bundle.machine_config, bundle.sim_config


def simulate_and_export_recipe(
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    recipe_output_dir: Path,
    options: BatchExportOptions,
) -> tuple[SimulationResult, dict[str, Path]]:
    """Simulate a single recipe and export all selected CSV, PNG, and streaming MP4 artifacts."""
    recipe_output_dir.mkdir(parents=True, exist_ok=True)
    effective_cfg = (
        replace(sim_config, grid_resolution=int(options.grid_resolution_override))
        if options.grid_resolution_override is not None
        else sim_config
    )
    output_files: dict[str, Path] = {}

    with ExitStack() as stack:
        film_writer: StreamingFilmVideoWriter | None = None
        if options.include_video and options.include_film:
            film_mp4 = recipe_output_dir / "film.mp4"
            film_writer = stack.enter_context(
                StreamingFilmVideoWriter(
                    film_mp4,
                    fps=effective_cfg.output_fps,
                    frame_size=options.video_frame_size,
                    wafer_radius_mm=machine_config.wafer.radius_mm,
                    vmax_um=options.video_vmax_um,
                )
            )
            output_files["film_mp4"] = film_mp4

        modules: list[CoupledPhysicsModule] = []
        module_specs: tuple[tuple[bool, str, Any, Any], ...] = (
            (options.include_etching, "etching", StreamingEtchingVideoWriter, EtchingModule),
            (options.include_pre, "pre", StreamingPREVideoWriter, PREModule),
            (options.include_charging, "charging", StreamingChargingVideoWriter, ChargingModule),
        )
        for enabled, mod_key, writer_cls, mod_cls in module_specs:
            if not enabled:
                continue
            writer = None
            if options.include_video:
                mp4_path = recipe_output_dir / f"{mod_key}.mp4"
                writer = stack.enter_context(
                    writer_cls(
                        mp4_path,
                        fps=effective_cfg.output_fps,
                        frame_size=options.video_frame_size,
                        wafer_radius_mm=machine_config.wafer.radius_mm,
                    )
                )
                output_files[f"{mod_key}_mp4"] = mp4_path
            modules.append(
                mod_cls(
                    record_keyframes=False,
                    frame_callback=writer.on_frame if writer is not None else None,
                    frame_callback_fps=effective_cfg.output_fps,
                )
            )

        sim_result = run_simulation(
            recipe,
            machine_config,
            effective_cfg,
            modules=modules or None,
            dt_macro_s=options.dt_macro_s,
            initial_film_thickness_um=options.initial_film_thickness_um,
            initial_freshness=options.initial_freshness,
            frame_callback=film_writer.on_frame if film_writer is not None else None,
            record_keyframes=False,
        )

    if options.include_film:
        output_files["film_radial_csv"] = export_radial_profile_csv(
            recipe_output_dir / "film_radial.csv", sim_result
        )
        output_files["film_timeseries_csv"] = export_time_series_csv(
            recipe_output_dir / "film_timeseries.csv", sim_result
        )
        output_files["film_summary_png"] = render_film_summary_png(
            recipe_output_dir / "film_summary.png", sim_result
        )

    if options.include_etching:
        output_files["etching_radial_csv"] = export_etching_radial_csv(
            recipe_output_dir / "etching_radial.csv", sim_result
        )
        output_files["etching_summary_png"] = render_etching_summary_png(
            recipe_output_dir / "etching_summary.png", sim_result
        )

    if options.include_pre:
        output_files["pre_radial_csv"] = export_pre_radial_csv(
            recipe_output_dir / "pre_radial.csv", sim_result
        )
        output_files["pre_defect_map_csv"] = export_defect_map_csv(
            recipe_output_dir / "pre_defect_map.csv", sim_result
        )
        output_files["pre_summary_png"] = render_pre_summary_png(
            recipe_output_dir / "pre_summary.png", sim_result
        )

    if options.include_charging:
        output_files["charging_radial_csv"] = export_charging_radial_csv(
            recipe_output_dir / "charging_radial.csv", sim_result
        )
        output_files["charging_summary_png"] = render_charging_summary_png(
            recipe_output_dir / "charging_summary.png", sim_result
        )

    if options.include_moving_pattern:
        output_files["moving_pattern_csv"] = export_moving_pattern_csv(
            recipe_output_dir / "moving_pattern.csv", recipe, machine_config, effective_cfg
        )
        output_files["moving_pattern_png"] = render_moving_pattern_png(
            recipe_output_dir / "moving_pattern.png", recipe, machine_config, effective_cfg
        )

    return sim_result, output_files


def _run_batch_recipe_worker(
    item: BatchRecipeInput,
    recipe_output_dir: Path,
    machine_override: MachineConfig | None,
    sim_config_override: SimConfig | None,
    options: BatchExportOptions,
) -> tuple[BatchRecipeOutcome, SimulationResult | None]:
    """Top-level picklable worker executing and isolating one batch recipe."""
    t0 = time.monotonic()
    try:
        if item.recipe is not None:
            recipe = item.recipe
            machine = item.machine_config or machine_override or MachineConfig.eos()
            sim_cfg = item.sim_config or sim_config_override or SimConfig()
        else:
            assert item.recipe_path is not None
            loaded_recipe, loaded_machine, loaded_cfg = load_recipe_bundle_from_path(
                item.recipe_path
            )
            recipe = loaded_recipe
            machine = item.machine_config or machine_override or loaded_machine
            sim_cfg = item.sim_config or sim_config_override or loaded_cfg

        if recipe.name != item.name:
            recipe = replace(recipe, name=item.name)

        sim_result, files = simulate_and_export_recipe(
            recipe=recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            recipe_output_dir=recipe_output_dir,
            options=options,
        )
        outcome = BatchRecipeOutcome(
            recipe_name=item.name,
            status="COMPLETED",
            duration_s=time.monotonic() - t0,
            output_dir=recipe_output_dir,
            output_files=files,
        )
        return outcome, sim_result
    except Exception as exc:
        outcome = BatchRecipeOutcome(
            recipe_name=item.name,
            status="FAILED",
            duration_s=time.monotonic() - t0,
            output_dir=None,
            output_files={},
            error=f"{type(exc).__name__}: {exc}",
        )
        return outcome, None


def _disambiguate(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _cancelled_outcome(name: str, reason: str) -> BatchRecipeOutcome:
    return BatchRecipeOutcome(
        recipe_name=name,
        status="CANCELLED",
        duration_s=0.0,
        output_dir=None,
        output_files={},
        error=reason,
    )


def _normalize_batch_inputs(
    recipes: Sequence[BatchRecipeInput | Recipe | Path | str],
) -> list[tuple[BatchRecipeInput, str]]:
    if not recipes:
        raise ValueError("Batch export requires at least one recipe")

    normalized: list[tuple[BatchRecipeInput, str]] = []
    used_names: set[str] = set()
    used_slugs: set[str] = set()

    for raw in recipes:
        if isinstance(raw, BatchRecipeInput):
            base_name = raw.name
            item = raw
        elif isinstance(raw, Recipe):
            base_name = raw.name or "recipe"
            item = BatchRecipeInput(name=base_name, recipe=raw)
        else:
            path = Path(raw)
            base_name = path.stem or "recipe"
            item = BatchRecipeInput(name=base_name, recipe_path=path)

        unique_name = _disambiguate(base_name, used_names)
        if unique_name != item.name:
            item = replace(item, name=unique_name)
        unique_slug = _disambiguate(sanitize_output_name(unique_name), used_slugs)
        normalized.append((item, unique_slug))

    return normalized


def _build_por_comparisons(
    succeeded_results: list[SimulationResult],
    output_dir: Path,
    por_recipe_name: str | None,
) -> tuple[str | None, dict[str, PORComparisonReport], dict[str, Path]]:
    if len(succeeded_results) < 2:
        return None, {}, {}

    names = [r.recipe_name for r in succeeded_results]
    if por_recipe_name is not None:
        if por_recipe_name not in names:
            return por_recipe_name, {}, {}
        chosen_por = por_recipe_name
    else:
        chosen_por = names[0]

    por_res = next(r for r in succeeded_results if r.recipe_name == chosen_por)

    aligned: list[SimulationResult] = [por_res]
    for res in succeeded_results:
        if res.recipe_name == chosen_por:
            continue
        try:
            validate_grid_alignment(por_res.grid, res.grid)
            aligned.append(res)
        except ValueError:
            continue

    if len(aligned) < 2:
        return chosen_por, {}, {}

    comp_dir = output_dir / "por_comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[str, PORComparisonReport] = {}
    comp_files: dict[str, Path] = {}

    for metric_key in available_metrics_for_results(aligned):
        report = compare_simulation_results(aligned, por_name=chosen_por, metric_key=metric_key)
        reports[metric_key] = report
        comp_files[f"{metric_key}_summary_csv"] = export_comparison_summary_csv(
            comp_dir / f"{metric_key}_comparison_summary.csv", report
        )
        comp_files[f"{metric_key}_radial_csv"] = export_comparison_radial_csv(
            comp_dir / f"{metric_key}_comparison_radial.csv", report
        )

    return chosen_por, reports, comp_files


def run_batch_export(
    recipes: Sequence[BatchRecipeInput | Recipe | Path | str],
    output_dir: str | Path,
    *,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    options: BatchExportOptions | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    outcome_callback: Callable[[int, int, BatchRecipeOutcome], None] | None = None,
) -> BatchExportReport:
    """Execute multi-recipe batch simulation and export across CPU cores with error isolation."""
    t_start = time.monotonic()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    opts = options if options is not None else BatchExportOptions()

    normalized = _normalize_batch_inputs(recipes)
    total = len(normalized)
    outcomes_by_idx: dict[int, BatchRecipeOutcome] = {}
    results_by_idx: dict[int, SimulationResult] = {}
    completed_count = 0
    was_cancelled = False

    def _emit_completion(idx_done: int, outcome: BatchRecipeOutcome, sim_res: SimulationResult | None) -> None:
        nonlocal completed_count
        outcomes_by_idx[idx_done] = outcome
        if sim_res is not None:
            results_by_idx[idx_done] = sim_res
        completed_count += 1
        if progress_callback is not None:
            progress_callback(completed_count, total, outcome.recipe_name)
        if outcome_callback is not None:
            outcome_callback(completed_count, total, outcome)

    if opts.max_workers == 1:
        for idx, (item, slug) in enumerate(normalized):
            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                outcomes_by_idx[idx] = _cancelled_outcome(item.name, "Cancelled before start")
                continue

            outcome, sim_res = _run_batch_recipe_worker(
                item,
                out_root / slug,
                machine_config,
                sim_config,
                opts,
            )
            _emit_completion(idx, outcome, sim_res)
    else:
        with ProcessPoolExecutor(max_workers=opts.max_workers) as pool:
            pending_idx = 0
            in_flight: dict[
                Future[tuple[BatchRecipeOutcome, SimulationResult | None]], int
            ] = {}

            def _submit_next() -> bool:
                nonlocal pending_idx
                if pending_idx >= total:
                    return False
                if cancel_event is not None and cancel_event.is_set():
                    return False
                idx_now = pending_idx
                pending_idx += 1
                item, slug = normalized[idx_now]
                fut = pool.submit(
                    _run_batch_recipe_worker,
                    item,
                    out_root / slug,
                    machine_config,
                    sim_config,
                    opts,
                )
                in_flight[fut] = idx_now
                return True

            while len(in_flight) < opts.max_workers and _submit_next():
                pass

            while in_flight:
                if cancel_event is not None and cancel_event.is_set():
                    was_cancelled = True
                    for fut in list(in_flight.keys()):
                        if fut.cancel():
                            idx_c = in_flight.pop(fut)
                            outcomes_by_idx[idx_c] = _cancelled_outcome(
                                normalized[idx_c][0].name, "Cancelled before execution"
                            )
                    if not in_flight:
                        break

                done, _ = wait(in_flight.keys(), timeout=0.1, return_when=FIRST_COMPLETED)
                for fut in done:
                    idx_done = in_flight.pop(fut)
                    item_done = normalized[idx_done][0]
                    try:
                        outcome, sim_res = fut.result()
                    except Exception as exc:
                        outcome = BatchRecipeOutcome(
                            recipe_name=item_done.name,
                            status="FAILED",
                            duration_s=0.0,
                            output_dir=None,
                            output_files={},
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        sim_res = None

                    _emit_completion(idx_done, outcome, sim_res)
                    if not (cancel_event is not None and cancel_event.is_set()):
                        _submit_next()

            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                while pending_idx < total:
                    outcomes_by_idx[pending_idx] = _cancelled_outcome(
                        normalized[pending_idx][0].name, "Cancelled before start"
                    )
                    pending_idx += 1

    ordered_outcomes = tuple(outcomes_by_idx[i] for i in range(total))
    succeeded_results = [results_by_idx[i] for i in sorted(results_by_idx)]

    por_name: str | None = None
    comp_reports: dict[str, PORComparisonReport] = {}
    comp_files: dict[str, Path] = {}
    if opts.generate_por_comparison and not was_cancelled:
        por_name, comp_reports, comp_files = _build_por_comparisons(
            succeeded_results, out_root, opts.por_recipe_name
        )

    return BatchExportReport(
        output_dir=out_root,
        options=opts,
        outcomes=ordered_outcomes,
        por_recipe_name=por_name,
        comparison_reports=comp_reports,
        comparison_files=comp_files,
        cancelled=was_cancelled,
        total_duration_s=time.monotonic() - t_start,
    )


class BatchJobManager:
    """Thread-backed async batch job manager allowing run_batch_export to spawn ProcessPool."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _BatchJobEntry] = {}

    def submit_batch(
        self,
        recipes: Sequence[BatchRecipeInput | Recipe | Path | str],
        output_dir: str | Path,
        *,
        machine_config: MachineConfig | None = None,
        sim_config: SimConfig | None = None,
        options: BatchExportOptions | None = None,
    ) -> str:
        """Launch run_batch_export asynchronously and return a job_id."""
        normalized = _normalize_batch_inputs(recipes)
        job_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        statuses: dict[str, BatchRecipeStatus] = {
            item.name: "PENDING" for item, _ in normalized
        }
        entry = _BatchJobEntry(
            job_id=job_id,
            total_recipes=len(normalized),
            submitted_at=time.monotonic(),
            cancel_event=cancel_event,
            recipe_statuses=statuses,
            status=BatchJobStatus.RUNNING,
        )
        with self._lock:
            self._jobs[job_id] = entry

        items_only = [item for item, _ in normalized]

        def _on_outcome(done: int, total: int, outcome: BatchRecipeOutcome) -> None:
            with self._lock:
                entry.completed_recipes = done
                entry.total_recipes = total
                entry.current_recipe = outcome.recipe_name
                entry.recipe_statuses[outcome.recipe_name] = outcome.status

        def _worker() -> None:
            try:
                report = run_batch_export(
                    items_only,
                    output_dir,
                    machine_config=machine_config,
                    sim_config=sim_config,
                    options=options,
                    cancel_event=cancel_event,
                    outcome_callback=_on_outcome,
                )
                with self._lock:
                    entry.report = report
                    entry.completed_recipes = report.succeeded_count + report.failed_count
                    for outcome in report.outcomes:
                        entry.recipe_statuses[outcome.recipe_name] = outcome.status
                    entry.status = (
                        BatchJobStatus.CANCELLED
                        if report.cancelled
                        else BatchJobStatus.COMPLETED
                    )
                    entry.finished_at = time.monotonic()
            except Exception as exc:
                with self._lock:
                    entry.error = f"{type(exc).__name__}: {exc}"
                    entry.status = BatchJobStatus.FAILED
                    entry.finished_at = time.monotonic()

        threading.Thread(target=_worker, daemon=True, name=f"batch-{job_id}").start()
        return job_id

    def cancel(self, job_id: str) -> bool:
        """Signal cancellation for an active batch export job."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                return False
            entry.cancel_event.set()
            return True

    def get_snapshot(self, job_id: str) -> BatchJobSnapshot:
        """Return an immutable status snapshot safe for Streamlit polling."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown batch job_id: {job_id!r}")
            return BatchJobSnapshot(
                job_id=entry.job_id,
                status=entry.status,
                completed_recipes=entry.completed_recipes,
                total_recipes=entry.total_recipes,
                current_recipe=entry.current_recipe,
                recipe_statuses=dict(entry.recipe_statuses),
                error=entry.error,
                submitted_at=entry.submitted_at,
                finished_at=entry.finished_at,
            )

    def get_report(self, job_id: str) -> BatchExportReport:
        """Return the BatchExportReport once finished or cancelled."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown batch job_id: {job_id!r}")
            if entry.report is None:
                raise RuntimeError(f"Batch job {job_id!r} has no report (status={entry.status})")
            return entry.report
