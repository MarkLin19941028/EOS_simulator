"""Non-blocking background calibration job manager for Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Callable, Literal, Sequence
import uuid

from eos_sim.calibration.engine import run_calibration, run_sensitivity_analysis
from eos_sim.calibration.models import (
    CalibrationDatasetEntry,
    CalibrationResult,
    CalibrationTarget,
    NormalizationMode,
    SensitivityReport,
    TuningParameterSpec,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.models import MachineConfig

CalibrationJobKind = Literal["calibration", "sensitivity"]


class CalibrationJobStatus(str, Enum):
    """Lifecycle states of a background AutoTuner v2 job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class CalibrationJobSnapshot:
    """Immutable status view safe to read across Streamlit reruns."""

    job_id: str
    job_kind: CalibrationJobKind
    status: CalibrationJobStatus
    completed_trials: int
    total_trials: int
    best_loss: float | None = None
    error: str | None = None
    submitted_at: float = 0.0
    finished_at: float | None = None


@dataclass
class _CalibrationJobEntry:
    job_id: str
    job_kind: CalibrationJobKind
    total_trials: int
    submitted_at: float
    status: CalibrationJobStatus = CalibrationJobStatus.PENDING
    completed_trials: int = 0
    best_loss: float | None = None
    error: str | None = None
    finished_at: float | None = None
    calibration_result: CalibrationResult | None = None
    sensitivity_report: SensitivityReport | None = None


class CalibrationJobManager:
    """Thread-backed manager allowing run_calibration to spawn ProcessPoolExecutor cleanly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _CalibrationJobEntry] = {}

    def _launch_job(
        self,
        job_kind: CalibrationJobKind,
        total_trials: int,
        runner: Callable[[_CalibrationJobEntry], None],
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        entry = _CalibrationJobEntry(
            job_id=job_id,
            job_kind=job_kind,
            total_trials=total_trials,
            submitted_at=time.monotonic(),
            status=CalibrationJobStatus.RUNNING,
        )
        with self._lock:
            self._jobs[job_id] = entry

        def _worker() -> None:
            try:
                runner(entry)
                with self._lock:
                    entry.status = CalibrationJobStatus.COMPLETED
                    entry.finished_at = time.monotonic()
            except Exception as exc:
                with self._lock:
                    entry.error = f"{type(exc).__name__}: {exc}"
                    entry.status = CalibrationJobStatus.FAILED
                    entry.finished_at = time.monotonic()

        threading.Thread(target=_worker, daemon=True, name=f"{job_kind}-{job_id}").start()
        return job_id

    def submit_calibration(
        self,
        dataset: Sequence[CalibrationDatasetEntry],
        base_config: SimConfig,
        *,
        target: CalibrationTarget = "etching",
        parameters: Sequence[TuningParameterSpec] | None = None,
        normalization: NormalizationMode = "mean",
        edge_exclusion_mm: float | None = None,
        default_machine: MachineConfig | None = None,
        n_trials: int = 20,
        n_workers: int = 1,
        calibration_grid_resolution: int | None = None,
        dt_macro_s: float | None = None,
        initial_film_thickness_um: float = 0.0,
        seed: int = 42,
        pre_seed: int | None = None,
    ) -> str:
        """Start an asynchronous Optuna calibration job and return its job_id."""
        dataset_copy = list(dataset)
        params_copy = list(parameters) if parameters is not None else None

        def _run(entry: _CalibrationJobEntry) -> None:
            def _progress(done: int, total: int, best: float) -> None:
                with self._lock:
                    entry.completed_trials = done
                    entry.total_trials = total
                    entry.best_loss = best

            res = run_calibration(
                dataset_copy,
                base_config,
                target=target,
                parameters=params_copy,
                normalization=normalization,
                edge_exclusion_mm=edge_exclusion_mm,
                default_machine=default_machine,
                n_trials=n_trials,
                n_workers=n_workers,
                calibration_grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                seed=seed,
                pre_seed=pre_seed,
                progress_callback=_progress,
            )
            with self._lock:
                entry.calibration_result = res
                entry.completed_trials = res.n_trials_completed
                entry.best_loss = res.best_train_nrmse

        return self._launch_job("calibration", n_trials, _run)

    def submit_sensitivity(
        self,
        dataset: Sequence[CalibrationDatasetEntry],
        base_config: SimConfig,
        *,
        target: CalibrationTarget = "etching",
        parameters: Sequence[TuningParameterSpec] | None = None,
        normalization: NormalizationMode = "mean",
        edge_exclusion_mm: float | None = None,
        default_machine: MachineConfig | None = None,
        n_workers: int = 1,
        calibration_grid_resolution: int | None = None,
        dt_macro_s: float | None = None,
        initial_film_thickness_um: float = 0.0,
        pre_seed: int | None = None,
    ) -> str:
        """Start an asynchronous OAT sensitivity screening job."""
        dataset_copy = list(dataset)
        params_copy = list(parameters) if parameters is not None else None

        def _run(entry: _CalibrationJobEntry) -> None:
            report = run_sensitivity_analysis(
                dataset_copy,
                base_config,
                target=target,
                parameters=params_copy,
                normalization=normalization,
                edge_exclusion_mm=edge_exclusion_mm,
                default_machine=default_machine,
                n_workers=n_workers,
                calibration_grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                pre_seed=pre_seed,
            )
            with self._lock:
                entry.sensitivity_report = report
                entry.completed_trials = 1
                entry.best_loss = report.baseline_loss

        return self._launch_job("sensitivity", 1, _run)

    def get_snapshot(self, job_id: str) -> CalibrationJobSnapshot:
        """Return an immutable snapshot for a submitted calibration or sensitivity job."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown calibration job_id: {job_id!r}")
            return CalibrationJobSnapshot(
                job_id=entry.job_id,
                job_kind=entry.job_kind,
                status=entry.status,
                completed_trials=entry.completed_trials,
                total_trials=entry.total_trials,
                best_loss=entry.best_loss,
                error=entry.error,
                submitted_at=entry.submitted_at,
                finished_at=entry.finished_at,
            )

    def get_calibration_result(self, job_id: str) -> CalibrationResult:
        """Return the CalibrationResult of a completed calibration job."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown calibration job_id: {job_id!r}")
            if entry.calibration_result is None:
                raise RuntimeError(f"Job {job_id!r} has no calibration result (status={entry.status})")
            return entry.calibration_result

    def get_sensitivity_report(self, job_id: str) -> SensitivityReport:
        """Return the SensitivityReport of a completed sensitivity job."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown calibration job_id: {job_id!r}")
            if entry.sensitivity_report is None:
                raise RuntimeError(f"Job {job_id!r} has no sensitivity report (status={entry.status})")
            return entry.sensitivity_report
