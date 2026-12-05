"""Constant-memory streaming MP4 video export using OpenCV VideoWriter."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.physics.runner import CoupledPhysicsModule, FilmKeyframe, SimulationResult, run_simulation

# 5-stop Viridis-like RGB keyframes mapped to BGR for OpenCV
_VIRIDIS_STOPS_RGB = np.array(
    [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ],
    dtype=np.float64,
)


def _build_viridis_bgr_lut() -> NDArray[np.uint8]:
    x_stops = np.linspace(0.0, 255.0, len(_VIRIDIS_STOPS_RGB))
    x_out = np.arange(256, dtype=np.float64)
    r = np.interp(x_out, x_stops, _VIRIDIS_STOPS_RGB[:, 0])
    g = np.interp(x_out, x_stops, _VIRIDIS_STOPS_RGB[:, 1])
    b = np.interp(x_out, x_stops, _VIRIDIS_STOPS_RGB[:, 2])
    return np.stack([b, g, r], axis=1).astype(np.uint8)


_VIRIDIS_BGR_LUT = _build_viridis_bgr_lut()
_BG_COLOR_BGR = (24, 28, 36)
_DRY_COLOR_BGR = (48, 52, 60)


class StreamingFilmVideoWriter:
    """Streams FilmKeyframe snapshots directly to MP4 without buffering frame history."""

    def __init__(
        self,
        filepath: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (720, 720),
        wafer_radius_mm: float = 150.0,
        vmax_um: float = 100.0,
    ) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if frame_size[0] <= 0 or frame_size[1] <= 0:
            raise ValueError(f"frame_size dimensions must be > 0, got {frame_size}")

        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.width, self.height = int(frame_size[0]), int(frame_size[1])
        self.wafer_radius_mm = float(wafer_radius_mm)
        self.vmax_um = max(1.0e-3, float(vmax_um))
        self.frames_written = 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        self._writer = cv2.VideoWriter(
            str(self.filepath),
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open cv2.VideoWriter for {self.filepath}")

        self._canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._margin = max(36, int(0.08 * min(self.width, self.height)))
        self._plot_size = min(self.width, self.height) - 2 * self._margin
        self._x0 = (self.width - self._plot_size) // 2
        self._y0 = (self.height - self._plot_size) // 2
        self._wafer_mask_px: NDArray[np.bool_] | None = None
        self._wafer_mask_grid_n: int | None = None

    def __enter__(self) -> StreamingFilmVideoWriter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()

    def _ensure_wafer_mask_px(self, grid_n: int) -> NDArray[np.bool_]:
        if self._wafer_mask_px is not None and self._wafer_mask_grid_n == grid_n:
            return self._wafer_mask_px
        coords = -self.wafer_radius_mm + (np.arange(grid_n) + 0.5) * (
            2.0 * self.wafer_radius_mm / grid_n
        )
        xg, yg = np.meshgrid(coords, coords, indexing="xy")
        mask_grid = ((xg * xg + yg * yg) <= (self.wafer_radius_mm ** 2)).astype(np.uint8)
        resized = cv2.resize(
            np.flipud(mask_grid),
            (self._plot_size, self._plot_size),
            interpolation=cv2.INTER_NEAREST,
        )
        self._wafer_mask_px = resized > 0
        self._wafer_mask_grid_n = grid_n
        return self._wafer_mask_px

    def _mm_to_px(self, x_mm: float, y_mm: float) -> tuple[int, int]:
        scale = self._plot_size / (2.0 * self.wafer_radius_mm)
        px = int(round(self._x0 + (x_mm + self.wafer_radius_mm) * scale))
        py = int(round(self._y0 + (self.wafer_radius_mm - y_mm) * scale))
        return px, py

    def on_frame(self, keyframe: FilmKeyframe) -> None:
        """Render one FilmKeyframe into the reusable BGR canvas and write it to disk."""
        self._canvas[:, :] = _BG_COLOR_BGR
        h_um = np.flipud(keyframe.film_thickness_um)
        wet = np.flipud(keyframe.wet_mask.astype(np.uint8))

        norm = np.clip(h_um / self.vmax_um, 0.0, 1.0)
        indices = (norm * 255.0).astype(np.uint8)
        rgb_small = _VIRIDIS_BGR_LUT[indices]

        tile = cv2.resize(
            rgb_small,
            (self._plot_size, self._plot_size),
            interpolation=cv2.INTER_NEAREST,
        )
        wet_px = (
            cv2.resize(
                wet,
                (self._plot_size, self._plot_size),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        wafer_px = self._ensure_wafer_mask_px(keyframe.film_thickness_um.shape[0])

        tile[~wafer_px] = _BG_COLOR_BGR
        tile[wafer_px & (~wet_px)] = _DRY_COLOR_BGR

        # Highlight Dry-out Front boundary in red
        dry_px = (wafer_px & (~wet_px)).astype(np.uint8)
        dilated_dry = cv2.dilate(dry_px, np.ones((3, 3), dtype=np.uint8)) > 0
        front_px = wet_px & dilated_dry
        tile[front_px] = (40, 40, 235)

        self._canvas[
            self._y0 : self._y0 + self._plot_size,
            self._x0 : self._x0 + self._plot_size,
        ] = tile

        cx, cy = self._mm_to_px(0.0, 0.0)
        cv2.circle(
            self._canvas,
            (cx, cy),
            max(1, self._plot_size // 2),
            (180, 190, 205),
            1,
            cv2.LINE_AA,
        )

        if keyframe.nozzle_pos_wafer_mm is not None:
            nx, ny = self._mm_to_px(*keyframe.nozzle_pos_wafer_mm)
            cv2.circle(self._canvas, (nx, ny), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(self._canvas, (nx, ny), 6, (0, 140, 255), 2, cv2.LINE_AA)

        hud = (
            f"t={keyframe.time_s:5.2f}s | {keyframe.rpm:5.0f} RPM | "
            f"Wet={keyframe.wet_coverage_pct:5.1f}% | Front={keyframe.dry_out_front_radius_mm:5.1f}mm"
        )
        cv2.putText(
            self._canvas,
            hud,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        self._writer.write(self._canvas)
        self.frames_written += 1


def export_simulation_video(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    modules: Sequence[CoupledPhysicsModule] | None = None,
    *,
    frame_size: tuple[int, int] = (720, 720),
    vmax_um: float = 100.0,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
) -> tuple[SimulationResult, Path]:
    """Run simulation while streaming each frame directly to MP4 (constant memory)."""
    machine = machine_config if machine_config is not None else MachineConfig.eos()
    cfg = sim_config if sim_config is not None else SimConfig()
    out_path = Path(filepath)

    with StreamingFilmVideoWriter(
        out_path,
        fps=cfg.output_fps,
        frame_size=frame_size,
        wafer_radius_mm=machine.wafer.radius_mm,
        vmax_um=vmax_um,
    ) as writer:
        result = run_simulation(
            recipe,
            machine,
            cfg,
            modules=modules,
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            frame_callback=writer.on_frame,
            record_keyframes=False,
        )

    return result, out_path


def write_keyframes_to_mp4(
    filepath: str | Path,
    keyframes: Iterable[FilmKeyframe],
    *,
    wafer_radius_mm: float = 150.0,
    fps: float = 10.0,
    frame_size: tuple[int, int] = (720, 720),
    vmax_um: float = 100.0,
) -> Path:
    """Write an existing sequence of FilmKeyframes to an MP4 file."""
    out_path = Path(filepath)
    with StreamingFilmVideoWriter(
        out_path,
        fps=fps,
        frame_size=frame_size,
        wafer_radius_mm=wafer_radius_mm,
        vmax_um=vmax_um,
    ) as writer:
        for kf in keyframes:
            writer.on_frame(kf)
    return out_path
