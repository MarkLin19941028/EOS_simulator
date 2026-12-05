"""Tests for headless CSV, OO Matplotlib PNG, and streaming MP4 video export."""

from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

import cv2
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.core.units import m_to_mm
from eos_sim.physics.runner import SimulationResult, run_simulation
from eos_sim.reporting.export import (
    export_radial_profile_csv,
    export_time_series_csv,
    render_film_summary_png,
)
from eos_sim.reporting.video_stream import (
    StreamingFilmVideoWriter,
    export_simulation_video,
    write_keyframes_to_mp4,
)


def _sample_recipe() -> Recipe:
    return Recipe(
        name="export_test",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1000.0,
                total_duration_s=0.4,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-40.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                fluid=FluidProperties.diw(),
            ),
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                total_duration_s=0.4,
                spin_params=SpinParams(mode="Simple", rpm=1000.0),
                steps=[],
                fluid=FluidProperties.ipa(),
            ),
        ],
    )


@pytest.fixture(scope="module")
def sample_result() -> SimulationResult:
    cfg = SimConfig(grid_resolution=48, output_fps=15.0, keyframe_fps=10.0)
    return run_simulation(
        _sample_recipe(),
        MachineConfig.eos(),
        cfg,
        initial_film_thickness_um=15.0,
    )


class TestCsvAndOOPngExports:
    def test_radial_and_timeseries_csv_exports(
        self, tmp_path: Path, sample_result: SimulationResult
    ) -> None:
        rad_csv = export_radial_profile_csv(tmp_path / "radial.csv", sample_result)
        assert rad_csv.exists()
        with rad_csv.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == [
            "radius_mm",
            "film_thickness_mean_um",
            "film_thickness_std_um",
            "wall_shear_mean_pa",
            "chemical_freshness_mean",
            "cell_count",
        ]
        assert len(rows) == 1 + len(sample_result.radial_film_thickness_um.r_centers_mm)

        ts_csv = export_time_series_csv(tmp_path / "timeseries.csv", sample_result)
        assert ts_csv.exists()
        with ts_csv.open("r", encoding="utf-8-sig", newline="") as f:
            ts_rows = list(csv.reader(f))
        assert ts_rows[0] == [
            "time_s",
            "rpm",
            "wet_coverage_pct",
            "dry_out_front_radius_mm",
            "mean_thickness_um",
        ]
        assert len(ts_rows) == 1 + len(sample_result.time_series.time_s)

    def test_oo_png_render_without_pyplot_pollution(
        self, tmp_path: Path, sample_result: SimulationResult
    ) -> None:
        png_path = render_film_summary_png(tmp_path / "summary.png", sample_result)
        assert png_path.exists()
        raw = png_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        # Subprocess check: importing and calling render_film_summary_png never imports pyplot
        code = "\n".join(
            [
                "import sys, tempfile",
                "from pathlib import Path",
                "from eos_sim.core.config import SimConfig",
                "from eos_sim.core.models import MachineConfig, Process, Recipe, SpinParams, FluidProperties",
                "from eos_sim.physics.runner import run_simulation",
                "from eos_sim.reporting.export import render_film_summary_png",
                "r = Recipe(processes=[Process(arm_id=0, flow_rate_ml_min=0.0, total_duration_s=0.1, spin_params=SpinParams(rpm=300.0), fluid=FluidProperties.diw())])",
                "res = run_simulation(r, MachineConfig.eos(), SimConfig(grid_resolution=32, output_fps=10.0), initial_film_thickness_um=10.0)",
                "with tempfile.TemporaryDirectory() as d:",
                "    render_film_summary_png(Path(d) / 'out.png', res)",
                "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot was imported!'",
                "assert 'tkinter' not in sys.modules",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr or proc.stdout


class TestStreamingVideoExport:
    def test_export_simulation_video_streams_without_buffering_keyframes(
        self, tmp_path: Path
    ) -> None:
        cfg = SimConfig(grid_resolution=48, output_fps=15.0, keyframe_fps=10.0)
        mp4_path = tmp_path / "streamed.mp4"
        res, out_path = export_simulation_video(
            mp4_path,
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            frame_size=(480, 480),
            initial_film_thickness_um=15.0,
        )
        assert out_path == mp4_path
        assert mp4_path.exists() and mp4_path.stat().st_size > 0
        # Keyframes were NOT buffered in memory during streaming export
        assert len(res.keyframes) == 0

        cap = cv2.VideoCapture(str(mp4_path))
        try:
            assert cap.isOpened()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            assert frame_count >= 5
            assert (width, height) == (480, 480)
        finally:
            cap.release()

    def test_write_keyframes_to_mp4(
        self, tmp_path: Path, sample_result: SimulationResult
    ) -> None:
        out_path = write_keyframes_to_mp4(
            tmp_path / "from_keyframes.mp4",
            sample_result.keyframes,
            wafer_radius_mm=m_to_mm(sample_result.grid.wafer_radius_m),
            fps=10.0,
            frame_size=(360, 360),
        )
        assert out_path.exists() and out_path.stat().st_size > 0
        cap = cv2.VideoCapture(str(out_path))
        try:
            assert cap.isOpened()
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(sample_result.keyframes)
        finally:
            cap.release()
