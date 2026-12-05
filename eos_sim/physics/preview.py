"""Authoritative physics preview computation and multi-session background manager."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any, Callable

import numpy as np

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import (
    KinematicsState,
    build_kinematics_timeline,
    recommended_kinematic_substeps,
)
from eos_sim.core.models import FluidProperties, FluidPropertiesSI, MachineConfig, Recipe
from eos_sim.physics.film_solver import ContinuumFilmSolver
from eos_sim.physics.radial import build_wafer_grid


class PreviewJobState(str, Enum):
    """Lifecycle states for asynchronous preview film computation."""

    IDLE = "idle"
    RUNNING = "running"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class PreviewFilmData:
    """Encoded continuum thin-film keyframe bundle for live canvas preview."""

    gn: int
    times: tuple[float, ...]
    angs: tuple[float, ...]
    h_crit_um: float
    vmax_um: float
    frames_b64: str
    compute_ms: float
    substeps: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict consumed by the HTML5 Canvas payload."""
        return {
            "gn": self.gn,
            "times": list(self.times),
            "angs": list(self.angs),
            "h_crit_um": self.h_crit_um,
            "vmax_um": self.vmax_um,
            "frames_b64": self.frames_b64,
            "compute_ms": self.compute_ms,
            "substeps": self.substeps,
        }


@dataclass(frozen=True)
class PreviewJobStatus:
    """Typed status snapshot returned by ``LivePreviewFilmManager.status``."""

    state: PreviewJobState
    progress: float
    data: PreviewFilmData | None = None
    error: str | None = None


@dataclass(frozen=True)
class _PendingPreviewJob:
    session_id: str
    key: str
    recipe: Recipe
    machine: MachineConfig
    sim_config: SimConfig
    preview_grid_resolution: int


def _compute_preview_film_data(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    preview_grid_resolution: int = 56,
    film_fps: float = 30.0,
    max_film_frames: int = 450,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> PreviewFilmData | None:
    """Run authoritative ContinuumFilmSolver at preview resolution and encode uint8 keyframes."""
    t_start = time.perf_counter()
    gn = max(24, min(int(preview_grid_resolution), int(sim_config.grid_resolution)))
    machine_si = machine.to_si()
    cfg_si = sim_config.to_si()
    grid = build_wafer_grid(resolution=gn, wafer_radius_m=machine_si.wafer.radius_m)
    timeline = build_kinematics_timeline(recipe, machine, sim_config)
    solver = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si)

    default_fluid_si = FluidProperties.diw().to_si()
    fluid_cache: dict[tuple[Any, ...], FluidPropertiesSI] = {}

    def get_fluid_si(kin_state: KinematicsState) -> FluidPropertiesSI:
        if kin_state.fluid is None:
            return default_fluid_si
        key = kin_state.fluid.cache_key()
        cached = fluid_cache.get(key)
        if cached is None:
            cached = kin_state.fluid.to_si()
            fluid_cache[key] = cached
        return cached

    total_dur = max(0.0, float(timeline.total_duration_s))
    if total_dur <= 0.0:
        film_times = [0.0]
    else:
        dt_kf = max(
            1.0 / max(1.0, float(film_fps)),
            total_dur / max(1, int(max_film_frames) - 1),
        )
        film_times = []
        t_cur = 0.0
        while t_cur < total_dur - 1e-9:
            film_times.append(t_cur)
            t_cur += dt_kf
        film_times.append(total_dur)

    film_angles: list[float] = [float(timeline.sample(film_times[0]).wafer_angle_rad)]
    # Flip vertically so row 0 is +Y (top) matching HTML5 Canvas ImageData coordinates.
    raw_frames: list[np.ndarray] = [(solver.h[::-1, :] * 1.0e6).astype(np.float32)]
    total_segs = max(1, len(film_times) - 1)
    prog_stride = max(1, total_segs // 20)
    for k in range(1, len(film_times)):
        if cancel_event is not None and cancel_event.is_set():
            return None
        t_prev = film_times[k - 1]
        t_next = film_times[k]
        dt_seg = t_next - t_prev
        if dt_seg > 1e-12:
            n_kin = recommended_kinematic_substeps(
                timeline,
                t_prev,
                dt_seg,
                max_dt_s=0.02,
                sigma_m=cfg_si.nozzle_impact_radius_m,
                max_dtheta_rad=0.08,
                max_substeps=512,
            )
            sub_dt = dt_seg / float(n_kin)
            for st in timeline.sample_substeps(t_prev, dt_seg, n_kin):
                if cancel_event is not None and cancel_event.is_set():
                    return None
                solver.step(
                    dt_s=sub_dt,
                    omega_rad_s=st.omega_rad_s,
                    fluid_si=get_fluid_si(st),
                    flow_rate_m3_s=st.flow_rate_m3_s,
                    nozzle_pos_wafer_m=st.nozzle_pos_wafer_m,
                    track_chemistry=False,
                    update_derived=False,
                )
        raw_frames.append((solver.h[::-1, :] * 1.0e6).astype(np.float32))
        film_angles.append(float(timeline.sample(t_next).wafer_angle_rad))
        if progress_callback is not None and (k % prog_stride == 0 or k == total_segs):
            progress_callback(float(k) / float(total_segs))

    if cancel_event is not None and cancel_event.is_set():
        return None

    flipped_mask = grid.wafer_mask[::-1, :]
    h_crit_um = float(sim_config.critical_dewetting_thickness_um)
    wet_chunks = [arr[flipped_mask & (arr >= h_crit_um)] for arr in raw_frames]
    non_empty = [chunk for chunk in wet_chunks if chunk.size > 0]
    if non_empty:
        all_wet = np.concatenate(non_empty)
        vmax_um = max(h_crit_um + 1.0, float(np.percentile(all_wet, 98)))
    else:
        vmax_um = max(10.0, h_crit_um + 1.0)

    q_buf = np.zeros((len(raw_frames), gn, gn), dtype=np.uint8)
    inv_span = 254.0 / max(1e-9, vmax_um - h_crit_um)
    for k, arr in enumerate(raw_frames):
        wet = flipped_mask & (arr >= h_crit_um)
        if np.any(wet):
            scaled = np.clip((arr[wet] - h_crit_um) * inv_span, 0.0, 254.0)
            q_buf[k][wet] = np.rint(1.0 + scaled).astype(np.uint8)

    frames_b64 = base64.b64encode(q_buf.tobytes()).decode("ascii")
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return PreviewFilmData(
        gn=gn,
        times=tuple(round(float(t), 4) for t in film_times),
        angs=tuple(round(float(a), 4) for a in film_angles),
        h_crit_um=round(h_crit_um, 4),
        vmax_um=round(vmax_um, 3),
        frames_b64=frames_b64,
        compute_ms=round(elapsed_ms, 1),
        substeps=int(solver.substeps_taken),
    )


def compute_live_preview_film(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    preview_grid_resolution: int = 56,
    film_fps: float = 30.0,
    max_film_frames: int = 450,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, Any] | None:
    """Compute preview film keyframes and return a JSON-serializable dict (or None if cancelled)."""
    data = _compute_preview_film_data(
        recipe,
        machine,
        sim_config,
        preview_grid_resolution=preview_grid_resolution,
        film_fps=film_fps,
        max_film_frames=max_film_frames,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )
    return data.to_dict() if data is not None else None


class LivePreviewFilmManager:
    """Daemon-thread manager for multi-session cancellable background preview computation."""

    def __init__(self, max_cache_entries: int = 16) -> None:
        self._max_cache = max(1, int(max_cache_entries))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._cache: OrderedDict[str, PreviewFilmData] = OrderedDict()
        self._pending_by_session: OrderedDict[str, _PendingPreviewJob] = OrderedDict()
        self._active_session_id: str | None = None
        self._active_key: str | None = None
        self._active_progress: float = 0.0
        self._active_cancel: threading.Event | None = None
        self._errors: dict[str, str] = {}
        self._worker = threading.Thread(
            target=self._run_loop, name="LivePreviewFilmWorker", daemon=True
        )
        self._worker.start()

    def get_cached(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            cached = self._cache.get(key)
            return cached.to_dict() if cached is not None else None

    def submit(
        self,
        key: str,
        recipe: Recipe,
        machine: MachineConfig,
        sim_config: SimConfig,
        *,
        session_id: str = "default",
        force: bool = False,
        preview_grid_resolution: int = 56,
    ) -> None:
        rec_copy = Recipe.from_dict(recipe.to_dict())
        mach_copy = MachineConfig.from_dict(machine.to_dict())
        cfg_copy = SimConfig.from_dict(sim_config.to_dict())
        with self._cond:
            if not force:
                if key in self._cache:
                    return
                if self._active_key == key or any(
                    job.key == key for job in self._pending_by_session.values()
                ):
                    return
            else:
                self._cache.pop(key, None)
            self._errors.pop(key, None)
            if self._active_session_id == session_id and self._active_cancel is not None:
                self._active_cancel.set()
            self._pending_by_session[session_id] = _PendingPreviewJob(
                session_id=session_id,
                key=key,
                recipe=rec_copy,
                machine=mach_copy,
                sim_config=cfg_copy,
                preview_grid_resolution=int(preview_grid_resolution),
            )
            self._pending_by_session.move_to_end(session_id)
            self._cond.notify()

    def status(self, key: str, *, session_id: str = "default") -> PreviewJobStatus:
        del session_id
        with self._lock:
            if key in self._cache:
                return PreviewJobStatus(
                    state=PreviewJobState.READY,
                    progress=1.0,
                    data=self._cache[key],
                )
            if self._active_key == key:
                return PreviewJobStatus(
                    state=PreviewJobState.RUNNING,
                    progress=self._active_progress,
                )
            if any(job.key == key for job in self._pending_by_session.values()):
                return PreviewJobStatus(state=PreviewJobState.RUNNING, progress=0.0)
            if key in self._errors:
                return PreviewJobStatus(
                    state=PreviewJobState.ERROR,
                    progress=0.0,
                    error=self._errors[key],
                )
            return PreviewJobStatus(state=PreviewJobState.IDLE, progress=0.0)

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending_by_session:
                    self._cond.wait()
                sid, job = self._pending_by_session.popitem(last=False)
                cancel_ev = threading.Event()
                self._active_session_id = sid
                self._active_key = job.key
                self._active_progress = 0.0
                self._active_cancel = cancel_ev

            def on_prog(
                p: float, _key: str = job.key, _ev: threading.Event = cancel_ev
            ) -> None:
                with self._lock:
                    if self._active_key == _key and not _ev.is_set():
                        self._active_progress = max(0.0, min(1.0, float(p)))

            res: PreviewFilmData | None = None
            err_msg: str | None = None
            try:
                res = _compute_preview_film_data(
                    job.recipe,
                    job.machine,
                    job.sim_config,
                    preview_grid_resolution=job.preview_grid_resolution,
                    cancel_event=cancel_ev,
                    progress_callback=on_prog,
                )
            except Exception as exc:
                err_msg = str(exc)

            with self._lock:
                if not cancel_ev.is_set():
                    if err_msg is not None:
                        self._errors[job.key] = err_msg
                    elif res is not None:
                        self._cache[job.key] = res
                        self._cache.move_to_end(job.key)
                        while len(self._cache) > self._max_cache:
                            self._cache.popitem(last=False)
                self._active_session_id = None
                self._active_key = None
                self._active_progress = 0.0
                self._active_cancel = None
