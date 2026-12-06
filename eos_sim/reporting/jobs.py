"""ProcessPool-backed background simulation job manager for non-blocking UIs."""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import tempfile
import threading
import time
import uuid

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import build_kinematics_timeline
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.physics.charging import ChargingModule
from eos_sim.physics.etching import EtchingModule
from eos_sim.physics.pre import PREModule
from eos_sim.physics.runner import CoupledPhysicsModule, FilmKeyframe, SimulationResult, run_simulation
from eos_sim.reporting.video_stream import (
    StreamingChargingVideoWriter,
    StreamingEtchingVideoWriter,
    StreamingFilmVideoWriter,
    StreamingPREVideoWriter,
)


class JobStatus(str, Enum):
    """Lifecycle states of a background simulation job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable status view safe to read across Streamlit reruns."""

    job_id: str
    recipe_name: str
    status: JobStatus
    submitted_at: float
    finished_at: float | None = None
    error: str | None = None
    video_path: Path | None = None
    etching_video_path: Path | None = None
    pre_video_path: Path | None = None
    charging_video_path: Path | None = None
    progress: float = 0.0


@dataclass
class _JobEntry:
    job_id: str
    recipe_name: str
    submitted_at: float
    future: Future[SimulationResult]
    video_path: Path | None
    etching_video_path: Path | None
    pre_video_path: Path | None
    charging_video_path: Path | None
    progress_path: Path | None
    status: JobStatus = JobStatus.PENDING
    finished_at: float | None = None
    error: str | None = None
    result: SimulationResult | None = None
    progress: float = 0.0


def _run_simulation_worker(
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    *,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
    output_video_path: str | None = None,
    video_frame_size: tuple[int, int] = (720, 720),
    video_vmax_um: float = 100.0,
    record_keyframes: bool = True,
    track_chemistry: bool = True,
    progress_file_path: str | None = None,
    enable_etching: bool = False,
    output_etching_video_path: str | None = None,
    etching_video_vmax: float | None = None,
    enable_pre: bool = False,
    output_pre_video_path: str | None = None,
    pre_video_vmax: float | None = None,
    enable_charging: bool = False,
    output_charging_video_path: str | None = None,
    charging_video_vmax_v: float | None = None,
) -> SimulationResult:
    """Top-level picklable worker executed inside ProcessPoolExecutor."""
    total_duration_s = max(
        1.0e-6, build_kinematics_timeline(recipe, machine_config, sim_config).total_duration_s
    )
    prog_path = Path(progress_file_path) if progress_file_path is not None else None
    last_prog_write = 0.0

    with ExitStack() as stack:
        film_writer: StreamingFilmVideoWriter | None = None
        if output_video_path is not None:
            film_writer = stack.enter_context(
                StreamingFilmVideoWriter(
                    output_video_path,
                    fps=sim_config.output_fps,
                    frame_size=video_frame_size,
                    wafer_radius_mm=machine_config.wafer.radius_mm,
                    vmax_um=video_vmax_um,
                )
            )

        etch_writer: StreamingEtchingVideoWriter | None = None
        if output_etching_video_path is not None:
            etch_writer = stack.enter_context(
                StreamingEtchingVideoWriter(
                    output_etching_video_path,
                    fps=sim_config.output_fps,
                    frame_size=video_frame_size,
                    wafer_radius_mm=machine_config.wafer.radius_mm,
                    vmax_etch=etching_video_vmax,
                )
            )

        pre_writer: StreamingPREVideoWriter | None = None
        if output_pre_video_path is not None:
            pre_writer = stack.enter_context(
                StreamingPREVideoWriter(
                    output_pre_video_path,
                    fps=sim_config.output_fps,
                    frame_size=video_frame_size,
                    wafer_radius_mm=machine_config.wafer.radius_mm,
                    vmax_dose=pre_video_vmax,
                )
            )

        charging_writer: StreamingChargingVideoWriter | None = None
        if output_charging_video_path is not None:
            charging_writer = stack.enter_context(
                StreamingChargingVideoWriter(
                    output_charging_video_path,
                    fps=sim_config.output_fps,
                    frame_size=video_frame_size,
                    wafer_radius_mm=machine_config.wafer.radius_mm,
                    vmax_abs_v=charging_video_vmax_v,
                )
            )

        modules: list[CoupledPhysicsModule] = []
        if enable_etching or etch_writer is not None:
            modules.append(
                EtchingModule(
                    record_keyframes=record_keyframes,
                    frame_callback=etch_writer.on_frame if etch_writer is not None else None,
                    frame_callback_fps=sim_config.output_fps,
                )
            )
        if enable_pre or pre_writer is not None:
            modules.append(
                PREModule(
                    record_keyframes=record_keyframes,
                    frame_callback=pre_writer.on_frame if pre_writer is not None else None,
                    frame_callback_fps=sim_config.output_fps,
                )
            )
        if enable_charging or charging_writer is not None:
            modules.append(
                ChargingModule(
                    record_keyframes=record_keyframes,
                    frame_callback=charging_writer.on_frame if charging_writer is not None else None,
                    frame_callback_fps=sim_config.output_fps,
                )
            )

        def _on_frame(kf: FilmKeyframe) -> None:
            nonlocal last_prog_write
            if film_writer is not None:
                film_writer.on_frame(kf)
            if prog_path is not None:
                now = time.monotonic()
                if now - last_prog_write >= 0.2 or kf.time_s >= total_duration_s - 1.0e-9:
                    frac = max(0.0, min(1.0, kf.time_s / total_duration_s))
                    prog_path.write_text(json.dumps({"progress": frac}), encoding="utf-8")
                    last_prog_write = now

        need_callback = (film_writer is not None) or (prog_path is not None)
        effective_track_chemistry = bool(
            track_chemistry or enable_etching or output_etching_video_path is not None
        )
        return run_simulation(
            recipe,
            machine_config,
            sim_config,
            modules=modules or None,
            dt_macro_s=dt_macro_s,
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            frame_callback=_on_frame if need_callback else None,
            record_keyframes=record_keyframes,
            track_chemistry=effective_track_chemistry,
        )


class BackgroundJobManager:
    """Manages non-blocking simulation jobs in a separate process pool."""

    def __init__(self, max_workers: int = 2) -> None:
        if max_workers <= 0:
            raise ValueError(f"max_workers must be > 0, got {max_workers}")
        self._executor = ProcessPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: dict[str, _JobEntry] = {}
        self._progress_dir = Path(tempfile.mkdtemp(prefix="eos_sim_jobs_"))

    def __enter__(self) -> BackgroundJobManager:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.shutdown(wait=True)

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the underlying worker process pool."""
        self._executor.shutdown(wait=wait)

    def submit_simulation(
        self,
        recipe: Recipe,
        machine_config: MachineConfig | None = None,
        sim_config: SimConfig | None = None,
        *,
        dt_macro_s: float | None = None,
        initial_film_thickness_um: float = 0.0,
        initial_freshness: float = 0.0,
        output_video_path: str | Path | None = None,
        video_frame_size: tuple[int, int] = (720, 720),
        video_vmax_um: float = 100.0,
        record_keyframes: bool = True,
        track_chemistry: bool = True,
        enable_etching: bool = False,
        output_etching_video_path: str | Path | None = None,
        etching_video_vmax: float | None = None,
        enable_pre: bool = False,
        output_pre_video_path: str | Path | None = None,
        pre_video_vmax: float | None = None,
        enable_charging: bool = False,
        output_charging_video_path: str | Path | None = None,
        charging_video_vmax_v: float | None = None,
    ) -> str:
        """Submit a simulation job to run asynchronously and return its job_id."""
        machine = machine_config if machine_config is not None else MachineConfig.eos()
        cfg = sim_config if sim_config is not None else SimConfig()
        vid_path = Path(output_video_path) if output_video_path is not None else None
        etch_vid_path = (
            Path(output_etching_video_path) if output_etching_video_path is not None else None
        )
        pre_vid_path = (
            Path(output_pre_video_path) if output_pre_video_path is not None else None
        )
        chg_vid_path = (
            Path(output_charging_video_path) if output_charging_video_path is not None else None
        )
        job_id = uuid.uuid4().hex[:12]
        progress_path = self._progress_dir / f"{job_id}.json"

        future = self._executor.submit(
            _run_simulation_worker,
            recipe,
            machine,
            cfg,
            dt_macro_s=dt_macro_s,
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            output_video_path=str(vid_path) if vid_path is not None else None,
            video_frame_size=video_frame_size,
            video_vmax_um=video_vmax_um,
            record_keyframes=record_keyframes,
            track_chemistry=track_chemistry,
            progress_file_path=str(progress_path),
            enable_etching=enable_etching,
            output_etching_video_path=str(etch_vid_path) if etch_vid_path is not None else None,
            etching_video_vmax=etching_video_vmax,
            enable_pre=enable_pre,
            output_pre_video_path=str(pre_vid_path) if pre_vid_path is not None else None,
            pre_video_vmax=pre_video_vmax,
            enable_charging=enable_charging,
            output_charging_video_path=str(chg_vid_path) if chg_vid_path is not None else None,
            charging_video_vmax_v=charging_video_vmax_v,
        )

        entry = _JobEntry(
            job_id=job_id,
            recipe_name=recipe.name,
            submitted_at=time.time(),
            future=future,
            video_path=vid_path,
            etching_video_path=etch_vid_path,
            pre_video_path=pre_vid_path,
            charging_video_path=chg_vid_path,
            progress_path=progress_path,
        )
        with self._lock:
            self._jobs[job_id] = entry
        return job_id

    def _read_progress(self, entry: _JobEntry) -> float:
        if entry.status == JobStatus.COMPLETED:
            return 1.0
        if entry.progress_path is not None and entry.progress_path.exists():
            try:
                data = json.loads(entry.progress_path.read_text(encoding="utf-8"))
                return float(data.get("progress", entry.progress))
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return entry.progress

    def _sync_entry(self, entry: _JobEntry) -> None:
        if entry.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            return
        if entry.future.cancelled():
            entry.status = JobStatus.CANCELLED
            entry.finished_at = time.time()
            return
        if entry.future.done():
            exc = entry.future.exception()
            if exc is not None:
                entry.status = JobStatus.FAILED
                entry.error = f"{type(exc).__name__}: {exc}"
            else:
                entry.result = entry.future.result()
                entry.status = JobStatus.COMPLETED
                entry.progress = 1.0
            entry.finished_at = time.time()
            return
        if entry.future.running():
            entry.status = JobStatus.RUNNING
        entry.progress = self._read_progress(entry)

    @staticmethod
    def _to_snapshot(entry: _JobEntry) -> JobSnapshot:
        return JobSnapshot(
            job_id=entry.job_id,
            recipe_name=entry.recipe_name,
            status=entry.status,
            submitted_at=entry.submitted_at,
            finished_at=entry.finished_at,
            error=entry.error,
            video_path=entry.video_path,
            etching_video_path=entry.etching_video_path,
            pre_video_path=entry.pre_video_path,
            charging_video_path=entry.charging_video_path,
            progress=entry.progress,
        )

    def get_status(self, job_id: str) -> JobSnapshot:
        """Return an immutable snapshot of the job's current status."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown job_id {job_id!r}")
            self._sync_entry(entry)
            return self._to_snapshot(entry)

    def get_result(self, job_id: str) -> SimulationResult | None:
        """Return the SimulationResult if completed, or None while still running/failed."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown job_id {job_id!r}")
            self._sync_entry(entry)
            return entry.result

    def cancel(self, job_id: str) -> bool:
        """Attempt to cancel a queued job before execution starts."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown job_id {job_id!r}")
            cancelled = entry.future.cancel()
            self._sync_entry(entry)
            return cancelled

    def list_jobs(self) -> list[JobSnapshot]:
        """Return snapshots of all submitted jobs ordered by submission time."""
        with self._lock:
            snaps: list[JobSnapshot] = []
            for entry in self._jobs.values():
                self._sync_entry(entry)
                snaps.append(self._to_snapshot(entry))
            return sorted(snaps, key=lambda s: s.submitted_at)
