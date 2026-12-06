"""Multi-page Streamlit UI for Recipe Editor and Film / Spin-Dry Explorer."""

from __future__ import annotations

import base64
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Literal
import uuid
import zipfile

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from eos_sim.calibration import (
    CORE_PARAMETERS_BY_TARGET,
    CalibrationDatasetEntry,
    CalibrationJobManager,
    CalibrationJobStatus,
    CalibrationResult,
    CalibrationTarget,
    DatasetSplit,
    NormalizationMode,
    SensitivityReport,
    TuningParameterSpec,
    build_synthetic_dataset_entry,
    parse_experimental_curve_csv,
    should_use_log_scale,
)
from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.core.recipe_io import (
    LoadedRecipeBundle,
    format_legacy_recipe_text,
    load_legacy_recipe,
    load_recipe_json,
    parse_legacy_recipe_text,
    serialize_recipe_json,
)
from eos_sim.physics.charging import ChargingResult
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.pre import PREResult
from eos_sim.physics.preview import LivePreviewFilmManager, PreviewJobState
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.batch import (
    BatchExportOptions,
    BatchExportReport,
    BatchJobManager,
    BatchJobStatus,
    BatchRecipeInput,
)
from eos_sim.reporting.comparison import (
    SUPPORTED_METRICS,
    available_metrics_for_results,
    compare_simulation_results,
    compute_uniformity_stats,
    validate_grid_alignment,
)
from eos_sim.reporting.export import (
    export_charging_radial_csv,
    export_comparison_radial_csv,
    export_comparison_summary_csv,
    export_defect_map_csv,
    export_etching_radial_csv,
    export_pre_radial_csv,
    export_radial_profile_csv,
    export_time_series_csv,
    render_charging_summary_png,
    render_etching_summary_png,
    render_film_summary_png,
    render_pre_summary_png,
)
from eos_sim.reporting.jobs import BackgroundJobManager, JobStatus
from eos_sim.reporting.live_export import (
    render_live_moving_pattern_png,
    render_live_preview_video_mp4,
)
from eos_sim.ui.live_preview import (
    build_live_preview_payload,
    compute_live_preview_film,
    render_live_preview_component,
)
from eos_sim.ui.process_strip import (
    apply_process_strip_action,
    render_process_strip,
)
from eos_sim.ui.sweep_steps_editor import (
    apply_sweep_steps_update,
    render_sweep_steps_editor,
)
from eos_sim.ui.plots import (
    build_calibration_fit_figure,
    build_calibration_history_figure,
    build_calibration_residual_figure,
    build_charging_evolution_figure,
    build_charging_heatmap_figure,
    build_diff_map_2d_figure,
    build_etching_evolution_figure,
    build_etching_heatmap_figure,
    build_film_heatmap_figure,
    build_multi_recipe_radial_figure,
    build_pre_defect_map_figure,
    build_pre_evolution_figure,
    build_radial_profile_figure,
    build_sensitivity_bar_figure,
    build_spin_dry_timeseries_figure,
)

_REPO_POR_PATH = Path(__file__).resolve().parents[2] / "POR.txt"


@st.cache_resource
def get_job_manager() -> BackgroundJobManager:
    """Persistent process-pool manager surviving Streamlit reruns."""
    return BackgroundJobManager(max_workers=2)


@st.cache_resource
def get_calibration_manager() -> CalibrationJobManager:
    """Persistent background calibration manager surviving Streamlit reruns."""
    return CalibrationJobManager()


@st.cache_resource
def get_batch_manager() -> BatchJobManager:
    """Persistent background batch export manager surviving Streamlit reruns."""
    return BatchJobManager()


@st.cache_resource
def get_live_preview_manager() -> LivePreviewFilmManager:
    """Persistent daemon-thread background film preview manager."""
    return LivePreviewFilmManager()


def _sanitize_filename(name: str) -> str:
    from eos_sim.reporting.batch import sanitize_output_name

    return sanitize_output_name(name)


def _consume_component_nonce(session_key: str, payload: dict[str, Any]) -> bool:
    """Return True once per unique component trigger nonce and record it in session state."""
    nonce = payload.get("nonce")
    if nonce is not None and nonce == st.session_state.get(session_key):
        return False
    st.session_state[session_key] = nonce
    return True


def _default_bundle() -> tuple[Recipe, MachineConfig, SimConfig]:
    if _REPO_POR_PATH.exists():
        bundle = load_legacy_recipe(_REPO_POR_PATH)
        return bundle.recipe, bundle.machine_config, bundle.sim_config
    default_recipe = Recipe(
        name="Default_Rinse",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=5.0,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-80.0, speed=20.0), Step(pos=10.0, speed=20.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )
    return default_recipe, MachineConfig.eos(), SimConfig()


def _set_active_bundle(recipe: Recipe, machine: MachineConfig, cfg: SimConfig) -> None:
    st.session_state.recipe = recipe
    st.session_state.machine_config = machine
    st.session_state.sim_config = cfg
    st.session_state.selected_process_idx = 0
    st.session_state.recipe_editor_rev = int(st.session_state.get("recipe_editor_rev", 0)) + 1


def _init_session_state() -> None:
    if "recipe_editor_rev" not in st.session_state:
        st.session_state.recipe_editor_rev = 0
    if "recipe" not in st.session_state:
        _set_active_bundle(*_default_bundle())
    # Temporarily force dry wafer start (0.0 um) across all pages/sessions.
    st.session_state.initial_film_um = 0.0
    if "active_job_id" not in st.session_state:
        st.session_state.active_job_id = None
    if "last_job_error" not in st.session_state:
        st.session_state.last_job_error = None
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "latest_video_path" not in st.session_state:
        st.session_state.latest_video_path = None
    if "exported_result_key" not in st.session_state:
        st.session_state.exported_result_key = None
    if "exported_files" not in st.session_state:
        st.session_state.exported_files = {}
    if "export_dir" not in st.session_state:
        st.session_state.export_dir = Path(tempfile.mkdtemp(prefix="eos_sim_ui_"))
    if "simulation_library" not in st.session_state:
        st.session_state.simulation_library = {}
    if "por_recipe_name" not in st.session_state:
        st.session_state.por_recipe_name = None
    if "comparison_pending_jobs" not in st.session_state:
        st.session_state.comparison_pending_jobs = {}
    if "comparison_job_errors" not in st.session_state:
        st.session_state.comparison_job_errors = []
    if "etching_job_id" not in st.session_state:
        st.session_state.etching_job_id = None
    if "etching_job_error" not in st.session_state:
        st.session_state.etching_job_error = None
    if "latest_etching_result" not in st.session_state:
        st.session_state.latest_etching_result = None
    if "latest_etching_video_path" not in st.session_state:
        st.session_state.latest_etching_video_path = None
    if "etching_exported_key" not in st.session_state:
        st.session_state.etching_exported_key = None
    if "etching_exported_files" not in st.session_state:
        st.session_state.etching_exported_files = {}
    if "pre_job_id" not in st.session_state:
        st.session_state.pre_job_id = None
    if "pre_job_error" not in st.session_state:
        st.session_state.pre_job_error = None
    if "latest_pre_result" not in st.session_state:
        st.session_state.latest_pre_result = None
    if "latest_pre_video_path" not in st.session_state:
        st.session_state.latest_pre_video_path = None
    if "pre_exported_key" not in st.session_state:
        st.session_state.pre_exported_key = None
    if "pre_exported_files" not in st.session_state:
        st.session_state.pre_exported_files = {}
    if "charging_job_id" not in st.session_state:
        st.session_state.charging_job_id = None
    if "charging_job_error" not in st.session_state:
        st.session_state.charging_job_error = None
    if "latest_charging_result" not in st.session_state:
        st.session_state.latest_charging_result = None
    if "latest_charging_video_path" not in st.session_state:
        st.session_state.latest_charging_video_path = None
    if "charging_exported_key" not in st.session_state:
        st.session_state.charging_exported_key = None
    if "charging_exported_files" not in st.session_state:
        st.session_state.charging_exported_files = {}
    if "cal_dataset" not in st.session_state:
        st.session_state.cal_dataset = []
    if "cal_job_id" not in st.session_state:
        st.session_state.cal_job_id = None
    if "cal_result" not in st.session_state:
        st.session_state.cal_result = None
    if "cal_sensitivity_report" not in st.session_state:
        st.session_state.cal_sensitivity_report = None
    if "cal_error" not in st.session_state:
        st.session_state.cal_error = None
    if "batch_queue" not in st.session_state:
        st.session_state.batch_queue = []
    if "batch_job_id" not in st.session_state:
        st.session_state.batch_job_id = None
    if "batch_report" not in st.session_state:
        st.session_state.batch_report = None
    if "batch_error" not in st.session_state:
        st.session_state.batch_error = None
    if "mp_preview_key" not in st.session_state:
        st.session_state.mp_preview_key = None
    if "mp_preview_files" not in st.session_state:
        st.session_state.mp_preview_files = {}
    if "live_preview_auto_update" not in st.session_state:
        st.session_state.live_preview_auto_update = True
    if "live_preview_session_id" not in st.session_state:
        st.session_state.live_preview_session_id = uuid.uuid4().hex
    if "last_live_preview_nonce" not in st.session_state:
        st.session_state.last_live_preview_nonce = None
    if "live_preview_show_film" not in st.session_state:
        st.session_state.live_preview_show_film = True
    if "live_preview_speed" not in st.session_state:
        st.session_state.live_preview_speed = 1.0
    if "live_preview_pending_download" not in st.session_state:
        st.session_state.live_preview_pending_download = None
    if "selected_process_idx" not in st.session_state:
        st.session_state.selected_process_idx = 0
    if "last_process_strip_nonce" not in st.session_state:
        st.session_state.last_process_strip_nonce = None
    if "last_sweep_steps_nonce" not in st.session_state:
        st.session_state.last_sweep_steps_nonce = None


def _register_library_result(res: SimulationResult) -> str:
    """Store a SimulationResult in the comparison library, disambiguating duplicate names."""
    library: dict[str, SimulationResult] = st.session_state.simulation_library
    base_name = res.recipe_name or "recipe"
    unique_name = base_name
    suffix = 2
    while unique_name in library:
        unique_name = f"{base_name} ({suffix})"
        suffix += 1
    stored = res if unique_name == res.recipe_name else replace(res, recipe_name=unique_name)
    library[unique_name] = stored
    if st.session_state.por_recipe_name is None:
        st.session_state.por_recipe_name = unique_name
    return unique_name


def _parse_uploaded_recipe_bytes(
    filename: str, raw_bytes: bytes, tmp_dir: Path
) -> LoadedRecipeBundle:
    """Parse an uploaded v2 JSON or legacy .txt/.csv recipe into a LoadedRecipeBundle."""
    if filename.lower().endswith(".json"):
        tmp_json = tmp_dir / f"uploaded_{_sanitize_filename(filename)}.json"
        tmp_json.write_bytes(raw_bytes)
        return load_recipe_json(tmp_json)
    raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
    fmt_fallback: Literal["txt", "csv"] = "csv" if filename.lower().endswith(".csv") else "txt"
    return parse_legacy_recipe_text(
        raw_text,
        format_hint="auto",
        name=Path(filename).stem,
        fallback_fmt=fmt_fallback,
    )


def _sync_fluid_widget_keys(idx: int, fluid: FluidProperties, rev: int) -> None:
    """Sync Streamlit widget keys when applying a FluidProperties preset."""
    st.session_state[f"fvisc_{rev}_{idx}"] = float(fluid.viscosity_mpa_s)
    st.session_state[f"fst_{rev}_{idx}"] = float(fluid.surface_tension_mn_m)
    st.session_state[f"fevap_{rev}_{idx}"] = float(fluid.evaporation_rate_um_s)
    st.session_state[f"fdens_{rev}_{idx}"] = float(fluid.density_kg_m3)
    st.session_state[f"fcond_{rev}_{idx}"] = float(fluid.conductivity_s_m)
    st.session_state[f"feps_{rev}_{idx}"] = float(fluid.relative_permittivity)


def _prompt_save_file_path(
    default_name: str,
    *,
    prompt: str,
    default_ext: str,
) -> tuple[Literal["selected", "canceled", "unavailable"], Path | None]:
    """Open an OS-native Save As dialog and return (status, chosen_path)."""
    ext = default_ext if default_ext.startswith(".") else f".{default_ext}"

    def _normalize_path(raw_path: str) -> Path:
        chosen = Path(raw_path.strip())
        if chosen.suffix.lower() != ext.lower():
            chosen = Path(f"{chosen}{ext}")
        return chosen

    if sys.platform == "darwin":
        script = (
            "on run argv\n"
            "    set promptText to item 1 of argv\n"
            "    set defaultName to item 2 of argv\n"
            "    activate\n"
            "    set chosenFile to choose file name with prompt promptText default name defaultName\n"
            "    return POSIX path of chosenFile\n"
            "end run"
        )
        try:
            proc = subprocess.run(
                ["osascript", "-e", script, "--", prompt, default_name],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return "unavailable", None

        if proc.returncode == 0 and proc.stdout.strip():
            return "selected", _normalize_path(proc.stdout)
        err_lower = (proc.stderr or "").lower()
        if "user canceled" in err_lower or "-128" in err_lower:
            return "canceled", None
        return "unavailable", None

    tk_code = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        "p = filedialog.asksaveasfilename(\n"
        "    title=sys.argv[1],\n"
        "    initialfile=sys.argv[2],\n"
        "    defaultextension=sys.argv[3],\n"
        ")\n"
        "root.destroy()\n"
        "print(p or '')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", tk_code, prompt, default_name, ext],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return "unavailable", None

    if proc.returncode != 0:
        return "unavailable", None
    if proc.stdout.strip():
        return "selected", _normalize_path(proc.stdout)
    return "canceled", None


def _render_live_preview_section(
    recipe: Recipe,
    machine: MachineConfig,
    cfg: SimConfig,
) -> None:
    """Render 60 FPS HTML5 live recipe simulation & Moving Pattern preview with exports."""
    st.divider()
    st.markdown(
        """
        <style>
        .st-key-btn_refresh_live_preview button {
            background-color: #175d73 !important;
            border-color: #4ce8ff !important;
            color: #ffffff !important;
        }
        .st-key-btn_refresh_live_preview button:hover {
            background-color: #1e7894 !important;
            border-color: #4ce8ff !important;
            color: #ffffff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    preview_key = json.dumps(
        {"recipe": recipe.to_dict(), "machine": machine.to_dict(), "cfg": cfg.to_dict()},
        sort_keys=True,
    )

    h_title, h_btn, h_auto, h_status = st.columns(
        [2.3, 0.95, 0.95, 1.8], vertical_alignment="center"
    )
    with h_title:
        st.subheader("Live Recipe Simulation & Moving Pattern")
    with h_btn:
        refresh_clicked = st.button(
            "Refresh Preview", key="btn_refresh_live_preview", type="primary"
        )
    with h_auto:
        auto_update = st.checkbox(
            "Auto Film",
            value=bool(st.session_state.live_preview_auto_update),
            key="chk_auto_live_film",
            help="Automatically recompute 2D continuum liquid film in the background when parameters change.",
        )
        st.session_state.live_preview_auto_update = bool(auto_update)

    mgr = get_live_preview_manager()
    session_id = str(st.session_state.live_preview_session_id)
    if refresh_clicked:
        mgr.submit(preview_key, recipe, machine, cfg, session_id=session_id, force=True)
    elif auto_update and mgr.get_cached(preview_key) is None:
        mgr.submit(preview_key, recipe, machine, cfg, session_id=session_id, force=False)

    cached_film = mgr.get_cached(preview_key)

    @st.fragment(run_every="0.5s")
    def _poll_live_preview_film() -> None:
        st_info = mgr.status(preview_key, session_id=session_id)
        if st_info.state == PreviewJobState.RUNNING:
            st.progress(
                max(0.0, min(1.0, st_info.progress)),
                text=f"Computing film {int(st_info.progress * 100)}%...",
            )
        elif st_info.state == PreviewJobState.READY and st_info.data is not None:
            st.rerun()
        elif st_info.state == PreviewJobState.ERROR:
            st.warning(f"Film preview error: {st_info.error}")
        else:
            st.caption('Click "Refresh Preview" to compute liquid film')

    with h_status:
        if cached_film is not None:
            st.caption(
                f"Continuum Film ({cached_film['gn']}x{cached_film['gn']} TVD) · "
                f"{cached_film['compute_ms']:.0f} ms · max {cached_film['vmax_um']:.1f} µm"
            )
        elif auto_update or refresh_clicked:
            _poll_live_preview_film()
        else:
            st_info = mgr.status(preview_key, session_id=session_id)
            if st_info.state == PreviewJobState.RUNNING:
                _poll_live_preview_film()
            elif st_info.state == PreviewJobState.ERROR:
                st.warning(f"Film preview error: {st_info.error}")
            else:
                st.caption('Click "Refresh Preview" to compute liquid film')

    try:
        payload = build_live_preview_payload(
            recipe,
            machine,
            cfg,
            include_film=False,
            film_data=cached_film,
        )
    except Exception as exc:
        st.warning(f"Unable to build live preview: {exc}")
        return

    pending_dl = st.session_state.live_preview_pending_download
    if pending_dl is not None:
        st.session_state.live_preview_pending_download = None

    preview_action = render_live_preview_component(
        payload,
        initial_show_film=bool(st.session_state.live_preview_show_film),
        initial_speed=float(st.session_state.live_preview_speed),
        pending_download=pending_dl,
        key="live_preview_widget",
    )

    if isinstance(preview_action, dict) and _consume_component_nonce(
        "last_live_preview_nonce", preview_action
    ):
        show_film = bool(preview_action.get("show_film", True))
        speed = float(preview_action.get("speed", 1.0))
        st.session_state.live_preview_show_film = show_film
        st.session_state.live_preview_speed = speed
        out_dir: Path = st.session_state.export_dir
        safe_name = _sanitize_filename(recipe.name)
        act_type = preview_action.get("type")

        if act_type in ("generate_video", "generate_pattern_png"):
            is_video = act_type == "generate_video"
            if is_video:
                speed_tag = f"{speed:g}".replace(".", "p")
                film_tag = "film" if show_film else "nofilm"
                default_name = f"{safe_name}_live_preview_{film_tag}_{speed_tag}x.mp4"
                dialog_prompt = "Save Live Preview Video (.mp4)"
                default_ext = ".mp4"
                mime = "video/mp4"
            else:
                default_name = f"{safe_name}_moving_pattern.png"
                dialog_prompt = "Save Moving Pattern (.png)"
                default_ext = ".png"
                mime = "image/png"

            save_status, target_path = _prompt_save_file_path(
                default_name,
                prompt=dialog_prompt,
                default_ext=default_ext,
            )
            if save_status == "canceled":
                st.rerun()
            else:
                render_target = (
                    target_path
                    if (save_status == "selected" and target_path is not None)
                    else (out_dir / default_name)
                )
                if is_video:
                    export_payload = payload
                    if show_film and export_payload.get("film") is None:
                        with st.spinner("Computing liquid film & rendering video (.mp4)..."):
                            film_dict = compute_live_preview_film(recipe, machine, cfg)
                        export_payload = {**payload, "film": film_dict}
                    with st.spinner("Generating live preview video (.mp4)..."):
                        render_live_preview_video_mp4(
                            render_target,
                            export_payload,
                            show_film=show_film,
                            playback_speed=speed,
                        )
                else:
                    with st.spinner("Generating moving pattern (.png)..."):
                        render_live_moving_pattern_png(render_target, payload)

                if not (save_status == "selected" and target_path is not None):
                    st.session_state.live_preview_pending_download = {
                        "filename": default_name,
                        "mime": mime,
                        "data_b64": base64.b64encode(render_target.read_bytes()).decode("ascii"),
                        "nonce": uuid.uuid4().hex,
                    }
                st.rerun()


def _render_process_controls(idx: int, proc: Process, *, compact: bool, rev: int) -> None:
    """Render process kinematics, spin, and fluid property controls."""
    if compact:
        p_c1, p_c2 = st.columns(2)
        p_c3, p_c4 = st.columns(2)
    else:
        p_c1, p_c2, p_c3, p_c4 = st.columns(4)

    with p_c1:
        proc.arm_id = st.selectbox(
            "Dispense Arm",
            options=[0, 1, 2, 3],
            index=[0, 1, 2, 3].index(proc.arm_id),
            format_func=lambda a: "None (Dry Spin)" if a == 0 else f"Arm {a}",
            key=f"arm_{rev}_{idx}",
        )
    with p_c2:
        proc.flow_rate_ml_min = float(
            st.number_input(
                "Flow Rate (mL/min)",
                min_value=0.0,
                max_value=5000.0,
                value=float(proc.flow_rate_ml_min if proc.arm_id != 0 else 0.0),
                disabled=(proc.arm_id == 0),
                key=f"flow_{rev}_{idx}",
            )
        )
    with p_c3:
        proc.total_duration_s = float(
            st.number_input(
                "Duration (s)",
                min_value=0.1,
                max_value=300.0,
                value=float(proc.total_duration_s),
                key=f"dur_{rev}_{idx}",
            )
        )
    with p_c4:
        proc.start_from_center = st.checkbox(
            "Start from Center",
            value=proc.start_from_center,
            disabled=(proc.arm_id == 0),
            key=f"sfc_{rev}_{idx}",
        )

    s_c1, s_c2, s_c3 = st.columns(3)
    with s_c1:
        spin_mode = st.selectbox(
            "Spin Mode",
            options=["Simple", "Speed Ramp"],
            index=0 if proc.spin_params.mode == "Simple" else 1,
            key=f"spin_mode_{rev}_{idx}",
        )
    if spin_mode == "Simple":
        with s_c2:
            rpm_val = float(
                st.number_input(
                    "RPM",
                    min_value=0.0,
                    max_value=4000.0,
                    value=float(proc.spin_params.rpm),
                    key=f"rpm_{rev}_{idx}",
                )
            )
        proc.spin_params = SpinParams(mode="Simple", rpm=rpm_val)
    else:
        with s_c2:
            sr_val = float(
                st.number_input(
                    "Start RPM",
                    min_value=0.0,
                    max_value=4000.0,
                    value=float(proc.spin_params.start_rpm),
                    key=f"srpm_{rev}_{idx}",
                )
            )
        with s_c3:
            er_val = float(
                st.number_input(
                    "End RPM",
                    min_value=0.0,
                    max_value=4000.0,
                    value=float(proc.spin_params.end_rpm),
                    key=f"erpm_{rev}_{idx}",
                )
            )
        proc.spin_params = SpinParams(mode="Speed Ramp", start_rpm=sr_val, end_rpm=er_val)

    st.markdown("**Process FluidProperties**")
    if compact:
        p_sel, p_btn = st.columns([1.4, 1.0])
    else:
        p_sel, p_btn, _ = st.columns([1.2, 1.0, 2.8])
    with p_sel:
        preset_choice = st.selectbox(
            "Fluid Preset",
            options=["DIW", "IPA", "DHF"],
            key=f"fpreset_{rev}_{idx}",
        )
    with p_btn:
        st.write("")
        if st.button("Apply Fluid Preset", key=f"fapply_{rev}_{idx}"):
            if preset_choice == "DIW":
                proc.fluid = FluidProperties.diw()
            elif preset_choice == "IPA":
                proc.fluid = FluidProperties.ipa()
            else:
                proc.fluid = FluidProperties.dhf()
            _sync_fluid_widget_keys(idx, proc.fluid, rev)
            st.rerun()

    if compact:
        f_c1, f_c2, f_c3 = st.columns(3)
        f_c4, f_c5, f_c6 = st.columns(3)
    else:
        f_c1, f_c2, f_c3, f_c4, f_c5, f_c6 = st.columns(6)

    with f_c1:
        proc.fluid.viscosity_mpa_s = float(
            st.number_input(
                "Viscosity (mPa*s)",
                min_value=0.1,
                max_value=50.0,
                value=float(proc.fluid.viscosity_mpa_s),
                key=f"fvisc_{rev}_{idx}",
            )
        )
    with f_c2:
        proc.fluid.surface_tension_mn_m = float(
            st.number_input(
                "Surface Tension (mN/m)",
                min_value=1.0,
                max_value=120.0,
                value=float(proc.fluid.surface_tension_mn_m),
                key=f"fst_{rev}_{idx}",
            )
        )
    with f_c3:
        proc.fluid.evaporation_rate_um_s = float(
            st.number_input(
                "Evap Rate (um/s)",
                min_value=0.0,
                max_value=100.0,
                value=float(proc.fluid.evaporation_rate_um_s),
                key=f"fevap_{rev}_{idx}",
            )
        )
    with f_c4:
        proc.fluid.density_kg_m3 = float(
            st.number_input(
                "Density (kg/m3)",
                min_value=100.0,
                max_value=3000.0,
                value=float(proc.fluid.density_kg_m3),
                key=f"fdens_{rev}_{idx}",
            )
        )
    with f_c5:
        proc.fluid.conductivity_s_m = float(
            st.number_input(
                "Conductivity (S/m)",
                min_value=0.0,
                max_value=10.0,
                value=float(proc.fluid.conductivity_s_m),
                format="%.2e",
                key=f"fcond_{rev}_{idx}",
            )
        )
    with f_c6:
        proc.fluid.relative_permittivity = float(
            st.number_input(
                "Rel. Permittivity",
                min_value=1.0,
                max_value=200.0,
                value=float(proc.fluid.relative_permittivity),
                key=f"feps_{rev}_{idx}",
            )
        )


def _render_recipe_editor_page() -> None:
    st.header("Recipe & Machine Editor")

    with st.expander("Import / Export Recipe (v2 JSON / Legacy .txt / .csv)", expanded=False):
        col_import, col_export = st.columns([1.6, 1.4])
        with col_import:
            uploaded = st.file_uploader("Upload Recipe File", type=["txt", "csv", "json"])
            b_imp, b_por = st.columns(2)
            with b_imp:
                if uploaded is not None and st.button("Apply Uploaded Recipe"):
                    bundle = _parse_uploaded_recipe_bytes(
                        uploaded.name, uploaded.getvalue(), st.session_state.export_dir
                    )
                    _set_active_bundle(bundle.recipe, bundle.machine_config, bundle.sim_config)
                    st.success(f"Imported {uploaded.name}")
                    st.rerun()
            with b_por:
                if _REPO_POR_PATH.exists() and st.button("Reset to POR.txt"):
                    bundle = load_legacy_recipe(_REPO_POR_PATH)
                    _set_active_bundle(bundle.recipe, bundle.machine_config, bundle.sim_config)
                    st.success("Loaded POR.txt")
                    st.rerun()
        with col_export:
            st.markdown("**Export Recipe**")
            export_slot = st.container()

    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config
    rev = int(st.session_state.get("recipe_editor_rev", 0))

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.expander("Tool / MachineConfig", expanded=False):
            preset_options = ["EOS (250 mm/s)", "DNS (366 mm/s)", "Custom"]
            current_idx = (
                0 if abs(machine.max_nozzle_speed_mms - 250.0) < 0.5 else
                1 if abs(machine.max_nozzle_speed_mms - 366.0) < 0.5 else 2
            )
            choice = st.selectbox(
                "Machine Preset",
                preset_options,
                index=current_idx,
                key=f"machine_preset_{rev}",
            )
            if choice.startswith("EOS"):
                machine = MachineConfig.eos()
            elif choice.startswith("DNS"):
                machine = MachineConfig.dns()
            else:
                custom_spd = st.number_input(
                    "Max Nozzle Speed (mm/s)",
                    min_value=10.0,
                    max_value=1000.0,
                    value=float(machine.max_nozzle_speed_mms),
                    key=f"custom_nozzle_spd_{rev}",
                )
                machine = machine.with_max_nozzle_speed(custom_spd, name="Custom")
            st.session_state.machine_config = machine

    with col2:
        with st.expander("Global Recipe Settings", expanded=False):
            recipe.name = st.text_input("Recipe Name", value=recipe.name, key=f"recipe_name_{rev}")
            spin_dir_choice = st.selectbox(
                "Spin Direction",
                options=["ccw", "cw"],
                index=0 if recipe.spin_dir == "ccw" else 1,
                key=f"spin_dir_{rev}",
            )
            recipe.spin_dir = "ccw" if spin_dir_choice == "ccw" else "cw"
            # Temporarily force dry wafer start (0.0 um) for all simulations.
            # Re-enable Initial Film Thickness (um) when needed for:
            # 1) Standalone Dry Spin testing without running upstream dispense steps
            # 2) Wet-in / mid-process sub-recipes (wafer enters already wet)
            # 3) Spin-dry physics calibration against known initial liquid volume
            st.session_state.initial_film_um = 0.0
            # st.session_state.initial_film_um = st.number_input(
            #     "Initial Film Thickness (um)",
            #     min_value=0.0,
            #     max_value=500.0,
            #     value=float(st.session_state.initial_film_um),
            #     step=1.0,
            #     key=f"init_film_um_{rev}",
            # )

    with col3:
        with st.expander("Solver & Physics Settings", expanded=False):
            cfg.grid_resolution = st.number_input(
                "Grid Resolution (N x N)",
                min_value=30,
                max_value=300,
                value=cfg.grid_resolution,
                step=10,
                key=f"grid_res_{rev}",
            )
            cfg.critical_dewetting_thickness_um = float(
                st.number_input(
                    "Critical Dewetting h_crit (um)",
                    min_value=0.05,
                    max_value=50.0,
                    value=float(cfg.critical_dewetting_thickness_um),
                    step=0.5,
                    key=f"h_crit_{rev}",
                )
            )
            cfg.edge_exclusion_mm = float(
                st.number_input(
                    "Edge Exclusion (mm)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(cfg.edge_exclusion_mm),
                    step=0.5,
                    key=f"edge_excl_{rev}",
                )
            )
            cfg.keyframe_fps = float(
                st.number_input(
                    "Keyframe FPS (Time Scrubber)",
                    min_value=1.0,
                    max_value=30.0,
                    value=float(cfg.keyframe_fps),
                    step=1.0,
                    key=f"keyframe_fps_{rev}",
                )
            )
            st.session_state.sim_config = cfg

    live_preview_slot = st.container()

    st.divider()
    st.subheader(f"Processes ({len(recipe.processes)})")
    process_strip_slot = st.container()

    selected_idx = (
        0
        if not recipe.processes
        else max(0, min(int(st.session_state.get("selected_process_idx", 0)), len(recipe.processes) - 1))
    )
    st.session_state.selected_process_idx = selected_idx

    if recipe.processes:
        proc = recipe.processes[selected_idx]
        arm_txt = "Dry Spin" if proc.arm_id == 0 else f"Arm {proc.arm_id}"
        with st.container(border=True):
            st.markdown(
                f"**Process {selected_idx + 1} Details** — {arm_txt} · {proc.fluid.name} · {proc.total_duration_s:.1f}s"
            )
            prev_arm_id = proc.arm_id
            if proc.arm_id != 0:
                left_col, right_col = st.columns([1.25, 1.0], gap="medium")
                with left_col:
                    _render_process_controls(selected_idx, proc, compact=True, rev=rev)
                if proc.arm_id == 0:
                    st.rerun()
                with right_col:
                    st.markdown("**Nozzle Sweep Steps (Arc % in [-100, 100], Speed % in [0, 100])**")
                    sweep_update = render_sweep_steps_editor(
                        proc.steps,
                        selected_idx,
                        key=f"sweep_ed_{rev}_{selected_idx}",
                    )
                    if isinstance(sweep_update, dict) and _consume_component_nonce(
                        "last_sweep_steps_nonce", sweep_update
                    ):
                        if apply_sweep_steps_update(proc, sweep_update):
                            st.rerun()
            else:
                _render_process_controls(selected_idx, proc, compact=False, rev=rev)
                if prev_arm_id == 0 and proc.arm_id != 0:
                    if not proc.steps:
                        proc.steps = [Step(pos=0.0, speed=0.0)]
                    st.rerun()

    with process_strip_slot:
        strip_action = render_process_strip(recipe.processes, selected_idx)
        if isinstance(strip_action, dict) and _consume_component_nonce(
            "last_process_strip_nonce", strip_action
        ):
            new_sel, mutated = apply_process_strip_action(
                recipe.processes, selected_idx, strip_action
            )
            st.session_state.selected_process_idx = new_sel
            if mutated:
                st.session_state.recipe_editor_rev = (
                    int(st.session_state.get("recipe_editor_rev", 0)) + 1
                )
            st.rerun()

    with export_slot:
        safe_recipe_name = _sanitize_filename(recipe.name)
        st.download_button(
            "Export Recipe (v2 JSON)",
            data=serialize_recipe_json(recipe, machine_config=machine, sim_config=cfg).encode("utf-8"),
            file_name=f"{safe_recipe_name}.json",
            mime="application/json",
            key="btn_export_recipe_json",
            width="stretch",
        )
        st.download_button(
            "Export Legacy Recipe (.txt)",
            data=format_legacy_recipe_text(recipe, machine_config=machine, sim_config=cfg).encode("utf-8"),
            file_name=f"{safe_recipe_name}.txt",
            mime="text/plain",
            key="btn_export_recipe_txt",
            width="stretch",
        )
        st.caption(
            "v2 JSON preserves per-process fluids and full solver config; .txt exports legacy POR.txt format."
        )

    with live_preview_slot:
        _render_live_preview_section(recipe, machine, cfg)


def _ensure_cached_exports(result: SimulationResult, out_dir: Path) -> dict[str, Path]:
    """Generate CSV and OO PNG artifacts once per SimulationResult rather than every slider drag."""
    res_key = id(result)
    if st.session_state.exported_result_key == res_key and st.session_state.exported_files:
        return dict(st.session_state.exported_files)
    files = {
        "radial_csv": export_radial_profile_csv(out_dir / "radial_profile.csv", result),
        "ts_csv": export_time_series_csv(out_dir / "time_series.csv", result),
        "summary_png": render_film_summary_png(out_dir / "film_summary.png", result),
    }
    st.session_state.exported_result_key = res_key
    st.session_state.exported_files = files
    return files


def _render_film_explorer_page() -> None:
    st.header("Film & Spin-Dry Explorer")
    mgr = get_job_manager()
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config

    active_id: str | None = st.session_state.active_job_id
    active_snap = mgr.get_status(active_id) if active_id is not None else None
    is_running = active_snap is not None and active_snap.status in (
        JobStatus.PENDING,
        JobStatus.RUNNING,
    )

    c_stream, c_run, c_stat = st.columns([1.2, 1.3, 2.5])
    with c_stream:
        stream_mp4 = st.checkbox("Stream MP4 during run", value=True)
    with c_run:
        if st.button("Run Simulation (Background)", type="primary", disabled=is_running):
            out_dir: Path = st.session_state.export_dir
            safe_name = _sanitize_filename(recipe.name)
            mp4_target = out_dir / f"{safe_name}_stream.mp4" if stream_mp4 else None
            st.session_state.last_job_error = None
            job_id = mgr.submit_simulation(
                recipe,
                machine,
                cfg,
                initial_film_thickness_um=float(st.session_state.initial_film_um),
                output_video_path=mp4_target,
                track_chemistry=False,
            )
            st.session_state.active_job_id = job_id
            st.rerun()

    @st.fragment(run_every="1s")
    def _poll_job_status() -> None:
        jid: str | None = st.session_state.active_job_id
        if jid is None:
            return
        snap = mgr.get_status(jid)
        if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
            st.progress(snap.progress, text=f"Job `{jid}` ({snap.recipe_name}): {snap.status.value}")
        elif snap.status == JobStatus.COMPLETED:
            res = mgr.get_result(jid)
            if res is not None and st.session_state.latest_result is not res:
                st.session_state.latest_result = res
                st.session_state.latest_video_path = snap.video_path
                st.session_state.exported_result_key = None
                st.session_state.active_job_id = None
                _register_library_result(res)
                st.rerun()
        elif snap.status == JobStatus.FAILED:
            st.session_state.last_job_error = f"Simulation job `{jid}` failed: {snap.error}"
            st.session_state.active_job_id = None
            st.rerun()

    with c_stat:
        _poll_job_status()

    if st.session_state.last_job_error:
        st.error(st.session_state.last_job_error)

    result: SimulationResult | None = st.session_state.latest_result
    if result is None:
        st.info("Configure your recipe and click **Run Simulation (Background)** to explore results.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Final Wet Coverage", f"{result.final_wet_coverage_pct:.1f}%")
    dry_str = (
        f"{result.time_series.dry_out_time_s:.2f} s"
        if result.time_series.dry_out_time_s is not None
        else "Not Dry"
    )
    k2.metric("Dry-out Time", dry_str)
    k3.metric("Mean Film Thickness", f"{result.time_series.mean_thickness_um[-1]:.2f} um")
    k4.metric("Mass Balance Error", f"{result.mass_balance.relative_error:.2e}")

    st.subheader("Interactive Time Scrubber & 2D Film Heatmap")
    if result.keyframes:
        max_idx = len(result.keyframes) - 1
        if max_idx > 0:
            kf_idx = st.slider(
                "Time Scrubber (Keyframe Index)",
                min_value=0,
                max_value=max_idx,
                value=max_idx,
            )
        else:
            kf_idx = 0
        kf = result.keyframes[kf_idx]
        trail = [
            k.nozzle_pos_wafer_mm
            for k in result.keyframes[: kf_idx + 1]
            if k.nozzle_pos_wafer_mm is not None
        ]
        vmax_global = max(
            1.0, float(max(np.max(k.film_thickness_um) for k in result.keyframes))
        )
        st.plotly_chart(
            build_film_heatmap_figure(kf, result.grid, vmax_um=vmax_global, nozzle_trail_wafer_mm=trail),
            use_container_width=True,
        )

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            build_radial_profile_figure(result.radial_film_thickness_um),
            use_container_width=True,
        )
    with p2:
        st.plotly_chart(
            build_spin_dry_timeseries_figure(result.time_series),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Exports (CSV / OO PNG / Streaming MP4)")
    out_dir = st.session_state.export_dir
    files = _ensure_cached_exports(result, out_dir)
    safe_res_name = _sanitize_filename(result.recipe_name)

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.download_button(
            "Download Radial CSV",
            data=files["radial_csv"].read_bytes(),
            file_name=f"{safe_res_name}_radial.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "Download Time-Series CSV",
            data=files["ts_csv"].read_bytes(),
            file_name=f"{safe_res_name}_timeseries.csv",
            mime="text/csv",
        )
    with e3:
        st.download_button(
            "Download Summary PNG",
            data=files["summary_png"].read_bytes(),
            file_name=f"{safe_res_name}_summary.png",
            mime="image/png",
        )
    with e4:
        vid_path: Path | None = st.session_state.latest_video_path
        if vid_path is not None and vid_path.exists():
            st.download_button(
                "Download MP4 Video",
                data=vid_path.read_bytes(),
                file_name=vid_path.name,
                mime="video/mp4",
            )
        elif st.button("Stream MP4 Now (Background)", disabled=is_running):
            mp4_target = out_dir / f"{safe_res_name}_stream.mp4"
            st.session_state.last_job_error = None
            job_id = mgr.submit_simulation(
                recipe,
                machine,
                cfg,
                initial_film_thickness_um=float(st.session_state.initial_film_um),
                output_video_path=mp4_target,
                track_chemistry=False,
            )
            st.session_state.active_job_id = job_id
            st.rerun()

    if st.session_state.latest_video_path is not None and Path(st.session_state.latest_video_path).exists():
        st.video(str(st.session_state.latest_video_path))


def _ensure_cached_etching_exports(result: SimulationResult, out_dir: Path) -> dict[str, Path]:
    """Generate Etching CSV and OO PNG artifacts once per SimulationResult."""
    res_key = id(result)
    if st.session_state.etching_exported_key == res_key and st.session_state.etching_exported_files:
        return dict(st.session_state.etching_exported_files)
    files = {
        "etch_csv": export_etching_radial_csv(out_dir / "etching_radial.csv", result),
        "etch_png": render_etching_summary_png(out_dir / "etching_summary.png", result),
    }
    st.session_state.etching_exported_key = res_key
    st.session_state.etching_exported_files = files
    return files


def _submit_etching_job(
    mgr: BackgroundJobManager,
    recipe: Recipe,
    machine: MachineConfig,
    cfg: SimConfig,
    mp4_target: Path | None,
) -> None:
    """Submit a background Etching simulation job and trigger rerun."""
    st.session_state.etching_job_error = None
    job_id = mgr.submit_simulation(
        recipe,
        machine,
        cfg,
        initial_film_thickness_um=float(st.session_state.initial_film_um),
        enable_etching=True,
        output_etching_video_path=mp4_target,
    )
    st.session_state.etching_job_id = job_id
    st.rerun()


def _render_etching_explorer_page() -> None:
    st.header("Etching Amount Explorer")
    mgr = get_job_manager()
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config

    with st.expander("Etching Core Physical Parameters (5 Master Controls)", expanded=True):
        ec1, ec2, ec3, ec4, ec5 = st.columns(5)
        with ec1:
            cfg.etching_global_scale = float(
                st.number_input(
                    "Global Scale",
                    min_value=1.0e-4,
                    max_value=100.0,
                    value=float(cfg.etching_global_scale),
                    format="%.4g",
                    key="etch_global_scale",
                )
            )
        with ec2:
            cfg.etching_tau_s = float(
                st.number_input(
                    "Chem Aging Tau (s)",
                    min_value=1.0e-3,
                    max_value=50.0,
                    value=float(cfg.etching_tau_s),
                    format="%.4g",
                    key="etch_tau_s",
                )
            )
        with ec3:
            cfg.etching_saturation_thickness_um = float(
                st.number_input(
                    "Saturation h (um)",
                    min_value=0.1,
                    max_value=1000.0,
                    value=float(cfg.etching_saturation_thickness_um),
                    format="%.4g",
                    key="etch_sat_h",
                )
            )
        with ec4:
            cfg.etching_shear_coeff = float(
                st.number_input(
                    "Shear Coeff (1/Pa)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.etching_shear_coeff),
                    format="%.4g",
                    key="etch_shear_coeff",
                )
            )
        with ec5:
            cfg.etching_impingement_bonus = float(
                st.number_input(
                    "Impingement Bonus",
                    min_value=1.0,
                    max_value=50.0,
                    value=float(cfg.etching_impingement_bonus),
                    format="%.4g",
                    key="etch_imp_bonus",
                )
            )
        st.session_state.sim_config = cfg

    active_id: str | None = st.session_state.etching_job_id
    active_snap = mgr.get_status(active_id) if active_id is not None else None
    is_running = active_snap is not None and active_snap.status in (
        JobStatus.PENDING,
        JobStatus.RUNNING,
    )

    c_stream, c_run, c_stat = st.columns([1.2, 1.4, 2.4])
    with c_stream:
        stream_mp4 = st.checkbox("Stream Etching MP4", value=True, key="etch_stream_mp4")
    with c_run:
        if st.button("Run Etching Simulation", type="primary", disabled=is_running):
            out_dir: Path = st.session_state.export_dir
            safe_name = _sanitize_filename(recipe.name)
            mp4_target = out_dir / f"{safe_name}_etching.mp4" if stream_mp4 else None
            _submit_etching_job(mgr, recipe, machine, cfg, mp4_target)

    @st.fragment(run_every="1s")
    def _poll_etching_job() -> None:
        jid: str | None = st.session_state.etching_job_id
        if jid is None:
            return
        snap = mgr.get_status(jid)
        if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
            st.progress(snap.progress, text=f"Etching Job `{jid}` ({snap.recipe_name}): {snap.status.value}")
        elif snap.status == JobStatus.COMPLETED:
            res = mgr.get_result(jid)
            if res is not None and st.session_state.latest_etching_result is not res:
                st.session_state.latest_etching_result = res
                st.session_state.latest_etching_video_path = snap.etching_video_path
                st.session_state.etching_exported_key = None
                st.session_state.etching_job_id = None
                _register_library_result(res)
                st.rerun()
        elif snap.status in (JobStatus.FAILED, JobStatus.CANCELLED):
            st.session_state.etching_job_error = f"Etching job `{jid}` failed: {snap.error}"
            st.session_state.etching_job_id = None
            st.rerun()

    with c_stat:
        _poll_etching_job()

    if st.session_state.etching_job_error:
        st.error(st.session_state.etching_job_error)

    result: SimulationResult | None = st.session_state.latest_etching_result
    etch_res = result.module_outputs.get("etching") if result is not None else None
    if result is None or not isinstance(etch_res, EtchingResult):
        st.info("Configure your recipe & Etching parameters and click **Run Etching Simulation**.")
        return

    stats = compute_uniformity_stats(
        etch_res.final_etch_amount,
        result.grid,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean Etching (Valid)", f"{stats.mean:.4g} a.u.")
    k2.metric("Max Etching (Valid)", f"{stats.max_val:.4g} a.u.")
    k3.metric("Non-Uniformity (NU%)", "N/A" if np.isnan(stats.nu_pct) else f"{stats.nu_pct:.2f}%")
    k4.metric(
        "3-Sigma (%)",
        "N/A" if np.isnan(stats.three_sigma_pct) else f"{stats.three_sigma_pct:.2f}%",
    )

    st.subheader("Interactive Time Scrubber & 2D Etching Amount")
    if etch_res.keyframes:
        max_idx = len(etch_res.keyframes) - 1
        kf_idx = (
            st.slider(
                "Etching Time Scrubber (Keyframe Index)",
                min_value=0,
                max_value=max_idx,
                value=max_idx,
                key="etch_kf_slider",
            )
            if max_idx > 0
            else 0
        )
        kf = etch_res.keyframes[kf_idx]
        vmax_global = max(
            1.0e-6, float(max(np.max(k.etch_amount) for k in etch_res.keyframes))
        )
        fig_2d = build_etching_heatmap_figure(
            kf.etch_amount,
            result.grid,
            title=(
                f"2D Etching Amount — t = {kf.time_s:.2f} s | "
                f"{kf.rpm:.0f} RPM | Mean {kf.mean_etch_amount:.4g}"
            ),
            vmax=vmax_global,
            nozzle_pos_wafer_mm=kf.nozzle_pos_wafer_mm,
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    else:
        fig_2d = build_etching_heatmap_figure(
            etch_res.final_etch_amount,
            result.grid,
            title=f"2D Etching Amount — {result.recipe_name}",
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    st.plotly_chart(fig_2d, use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            build_radial_profile_figure(
                etch_res.radial_etch_amount,
                title="1D Radial Etching Amount Profile",
                y_label="Etching Amount (a.u.)",
            ),
            use_container_width=True,
        )
    with p2:
        st.plotly_chart(
            build_etching_evolution_figure(etch_res),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Etching Exports (CSV / OO PNG / Streaming MP4)")
    out_dir = st.session_state.export_dir
    files = _ensure_cached_etching_exports(result, out_dir)
    safe_res_name = _sanitize_filename(result.recipe_name)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Etching Radial CSV",
            data=files["etch_csv"].read_bytes(),
            file_name=f"{safe_res_name}_etching_radial.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "Download Etching Summary PNG",
            data=files["etch_png"].read_bytes(),
            file_name=f"{safe_res_name}_etching_summary.png",
            mime="image/png",
        )
    with e3:
        vid_path: Path | None = st.session_state.latest_etching_video_path
        if vid_path is not None and vid_path.exists():
            st.download_button(
                "Download Etching MP4",
                data=vid_path.read_bytes(),
                file_name=vid_path.name,
                mime="video/mp4",
            )
        elif st.button("Stream Etching MP4 Now", disabled=is_running):
            mp4_target = out_dir / f"{safe_res_name}_etching.mp4"
            _submit_etching_job(mgr, recipe, machine, cfg, mp4_target)

    if (
        st.session_state.latest_etching_video_path is not None
        and Path(st.session_state.latest_etching_video_path).exists()
    ):
        st.video(str(st.session_state.latest_etching_video_path))


def _ensure_cached_pre_exports(result: SimulationResult, out_dir: Path) -> dict[str, Path]:
    """Generate PRE CSV, Defect Map CSV, and OO PNG artifacts once per result."""
    res_key = id(result)
    if st.session_state.pre_exported_key == res_key and st.session_state.pre_exported_files:
        return dict(st.session_state.pre_exported_files)
    files = {
        "pre_radial_csv": export_pre_radial_csv(out_dir / "pre_radial.csv", result),
        "defect_csv": export_defect_map_csv(out_dir / "defect_map.csv", result),
        "pre_png": render_pre_summary_png(out_dir / "pre_summary.png", result),
    }
    st.session_state.pre_exported_key = res_key
    st.session_state.pre_exported_files = files
    return files


def _submit_pre_job(
    mgr: BackgroundJobManager,
    recipe: Recipe,
    machine: MachineConfig,
    cfg: SimConfig,
    mp4_target: Path | None,
) -> None:
    """Submit a background PRE simulation job and trigger rerun."""
    st.session_state.pre_job_error = None
    job_id = mgr.submit_simulation(
        recipe,
        machine,
        cfg,
        initial_film_thickness_um=float(st.session_state.initial_film_um),
        enable_pre=True,
        output_pre_video_path=mp4_target,
    )
    st.session_state.pre_job_id = job_id
    st.rerun()


def _render_pre_explorer_page() -> None:
    st.header("PRE & Reproducible Defect Map Explorer")
    mgr = get_job_manager()
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config

    with st.expander("PRE & Defect Map Parameters", expanded=True):
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            cfg.pre_alpha = float(
                st.number_input(
                    "Alpha (Shear)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.pre_alpha),
                    format="%.4g",
                    key="pre_ui_alpha",
                )
            )
            cfg.pre_beta = float(
                st.number_input(
                    "Beta (Impact)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(cfg.pre_beta),
                    format="%.4g",
                    key="pre_ui_beta",
                )
            )
        with pc2:
            cfg.pre_defect_cali = float(
                st.number_input(
                    "Defect Map Cali",
                    min_value=0.01,
                    max_value=10000.0,
                    value=float(cfg.pre_defect_cali),
                    format="%.4g",
                    key="pre_ui_cali",
                )
            )
            cfg.pre_trans_sensitivity = float(
                st.number_input(
                    "Transport Sensitivity",
                    min_value=0.0,
                    max_value=1000.0,
                    value=float(cfg.pre_trans_sensitivity),
                    format="%.4g",
                    key="pre_ui_trans",
                )
            )
        with pc3:
            cfg.pre_redep_coeff = float(
                st.number_input(
                    "Re-deposition Coeff (1/s)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.pre_redep_coeff),
                    format="%.4g",
                    key="pre_ui_redep",
                )
            )
        with pc4:
            cfg.pre_defect_count = st.number_input(
                "Initial Defect Count",
                min_value=10,
                max_value=100000,
                value=cfg.pre_defect_count,
                step=500,
                key="pre_ui_count",
            )
            cfg.pre_seed = st.number_input(
                "Fixed Random Seed",
                min_value=0,
                max_value=2_000_000_000,
                value=cfg.pre_seed,
                step=1,
                key="pre_ui_seed",
            )
        st.session_state.sim_config = cfg

    active_id: str | None = st.session_state.pre_job_id
    active_snap = mgr.get_status(active_id) if active_id is not None else None
    is_running = active_snap is not None and active_snap.status in (
        JobStatus.PENDING,
        JobStatus.RUNNING,
    )

    c_stream, c_run, c_stat = st.columns([1.2, 1.4, 2.4])
    with c_stream:
        stream_mp4 = st.checkbox("Stream PRE MP4", value=True, key="pre_stream_mp4")
    with c_run:
        if st.button("Run PRE Simulation", type="primary", disabled=is_running):
            out_dir: Path = st.session_state.export_dir
            safe_name = _sanitize_filename(recipe.name)
            mp4_target = out_dir / f"{safe_name}_pre.mp4" if stream_mp4 else None
            _submit_pre_job(mgr, recipe, machine, cfg, mp4_target)

    @st.fragment(run_every="1s")
    def _poll_pre_job() -> None:
        jid: str | None = st.session_state.pre_job_id
        if jid is None:
            return
        snap = mgr.get_status(jid)
        if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
            st.progress(snap.progress, text=f"PRE Job `{jid}` ({snap.recipe_name}): {snap.status.value}")
        elif snap.status == JobStatus.COMPLETED:
            res = mgr.get_result(jid)
            if res is not None and st.session_state.latest_pre_result is not res:
                st.session_state.latest_pre_result = res
                st.session_state.latest_pre_video_path = snap.pre_video_path
                st.session_state.pre_exported_key = None
                st.session_state.pre_job_id = None
                _register_library_result(res)
                st.rerun()
        elif snap.status in (JobStatus.FAILED, JobStatus.CANCELLED):
            st.session_state.pre_job_error = f"PRE job `{jid}` failed: {snap.error}"
            st.session_state.pre_job_id = None
            st.rerun()

    with c_stat:
        _poll_pre_job()

    if st.session_state.pre_job_error:
        st.error(st.session_state.pre_job_error)

    result: SimulationResult | None = st.session_state.latest_pre_result
    pre_res = result.module_outputs.get("pre") if result is not None else None
    if result is None or not isinstance(pre_res, PREResult):
        st.info("Configure your recipe & PRE parameters and click **Run PRE Simulation**.")
        return

    dose_stats = compute_uniformity_stats(
        pre_res.final_cleaning_dose,
        result.grid,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Overall PRE (%)", f"{pre_res.overall_pre_pct:.2f}%")
    k2.metric(
        "Remaining Defects",
        f"{pre_res.remaining_defect_count} / {pre_res.initial_defect_count}",
    )
    k3.metric("Seed", f"{pre_res.seed}")
    k4.metric(
        "Cleaning Dose NU%",
        "N/A" if np.isnan(dose_stats.nu_pct) else f"{dose_stats.nu_pct:.2f}%",
    )

    st.subheader("Interactive Time Scrubber & 2D Cleaning Dose / Defect Map")
    if pre_res.keyframes:
        max_idx = len(pre_res.keyframes) - 1
        kf_idx = (
            st.slider(
                "PRE Time Scrubber (Keyframe Index)",
                min_value=0,
                max_value=max_idx,
                value=max_idx,
                key="pre_kf_slider",
            )
            if max_idx > 0
            else 0
        )
        kf = pre_res.keyframes[kf_idx]
        vmax_dose = max(
            1.0e-6, float(max(np.max(k.cleaning_dose) for k in pre_res.keyframes))
        )
        fig_2d = build_pre_defect_map_figure(
            kf.cleaning_dose,
            kf.defect_x_mm,
            kf.defect_y_mm,
            kf.defect_state,
            result.grid,
            title=(
                f"2D Cleaning Dose & Defect Map — t = {kf.time_s:.2f} s | "
                f"{kf.rpm:.0f} RPM | PRE {kf.pre_pct:.1f}%"
            ),
            vmax_dose=vmax_dose,
            nozzle_pos_wafer_mm=kf.nozzle_pos_wafer_mm,
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    else:
        fig_2d = build_pre_defect_map_figure(
            pre_res.final_cleaning_dose,
            pre_res.final_defect_x_mm,
            pre_res.final_defect_y_mm,
            pre_res.final_defect_state,
            result.grid,
            title=f"2D Cleaning Dose & Defect Map — {result.recipe_name}",
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    st.plotly_chart(fig_2d, use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            build_radial_profile_figure(
                pre_res.radial_cleaning_dose,
                title="1D Radial Cleaning Dose Profile",
                y_label="Cleaning Dose (a.u.)",
            ),
            use_container_width=True,
        )
    with p2:
        st.plotly_chart(
            build_pre_evolution_figure(pre_res),
            use_container_width=True,
        )

    st.divider()
    st.subheader("PRE Exports (CSV / OO PNG / Streaming MP4)")
    out_dir = st.session_state.export_dir
    files = _ensure_cached_pre_exports(result, out_dir)
    safe_res_name = _sanitize_filename(result.recipe_name)

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.download_button(
            "Download Dose Radial CSV",
            data=files["pre_radial_csv"].read_bytes(),
            file_name=f"{safe_res_name}_pre_radial.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "Download Defect Map CSV",
            data=files["defect_csv"].read_bytes(),
            file_name=f"{safe_res_name}_defect_map.csv",
            mime="text/csv",
        )
    with e3:
        st.download_button(
            "Download PRE Summary PNG",
            data=files["pre_png"].read_bytes(),
            file_name=f"{safe_res_name}_pre_summary.png",
            mime="image/png",
        )
    with e4:
        vid_path: Path | None = st.session_state.latest_pre_video_path
        if vid_path is not None and vid_path.exists():
            st.download_button(
                "Download PRE MP4",
                data=vid_path.read_bytes(),
                file_name=vid_path.name,
                mime="video/mp4",
            )
        elif st.button("Stream PRE MP4 Now", disabled=is_running):
            mp4_target = out_dir / f"{safe_res_name}_pre.mp4"
            _submit_pre_job(mgr, recipe, machine, cfg, mp4_target)

    if (
        st.session_state.latest_pre_video_path is not None
        and Path(st.session_state.latest_pre_video_path).exists()
    ):
        st.video(str(st.session_state.latest_pre_video_path))


def _ensure_cached_charging_exports(result: SimulationResult, out_dir: Path) -> dict[str, Path]:
    """Generate Charging CSV and OO PNG artifacts once per SimulationResult."""
    res_key = id(result)
    if st.session_state.charging_exported_key == res_key and st.session_state.charging_exported_files:
        return dict(st.session_state.charging_exported_files)
    files = {
        "chg_csv": export_charging_radial_csv(out_dir / "charging_radial.csv", result),
        "chg_png": render_charging_summary_png(out_dir / "charging_summary.png", result),
    }
    st.session_state.charging_exported_key = res_key
    st.session_state.charging_exported_files = files
    return files


def _submit_charging_job(
    mgr: BackgroundJobManager,
    recipe: Recipe,
    machine: MachineConfig,
    cfg: SimConfig,
    mp4_target: Path | None,
) -> None:
    """Submit a background Charging (KPFM) simulation job and trigger rerun."""
    st.session_state.charging_job_error = None
    job_id = mgr.submit_simulation(
        recipe,
        machine,
        cfg,
        initial_film_thickness_um=float(st.session_state.initial_film_um),
        enable_charging=True,
        output_charging_video_path=mp4_target,
    )
    st.session_state.charging_job_id = job_id
    st.rerun()


def _render_charging_explorer_page() -> None:
    st.header("Charging (KPFM Surface Potential) Explorer")
    mgr = get_job_manager()
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config

    with st.expander("Charging (KPFM) SI Parameters", expanded=True):
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            cfg.charging_efficiency = float(
                st.number_input(
                    "Charging Efficiency (C/(m^3*Pa))",
                    min_value=-1.0,
                    max_value=1.0,
                    value=float(cfg.charging_efficiency),
                    format="%.3e",
                    key="chg_ui_eff",
                )
            )
            cfg.charging_rpm_factor = float(
                st.number_input(
                    "RPM Scaling Factor",
                    min_value=0.0,
                    max_value=50.0,
                    value=float(cfg.charging_rpm_factor),
                    format="%.4g",
                    key="chg_ui_rpm_fac",
                )
            )
        with cc2:
            cfg.surface_diffusion_coeff = float(
                st.number_input(
                    "Surface Diffusion Coeff",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg.surface_diffusion_coeff),
                    format="%.4g",
                    key="chg_ui_diff",
                )
            )
            cfg.charging_base_spin_decay_per_s = float(
                st.number_input(
                    "Liquid Spin Decay (1/s)",
                    min_value=1.0e-3,
                    max_value=10.0,
                    value=float(cfg.charging_base_spin_decay_per_s),
                    format="%.4g",
                    key="chg_ui_spin_dec",
                )
            )
        with cc3:
            cfg.kpfm_capacitance = float(
                st.number_input(
                    "KPFM Equiv. Capacitance (F/m^2)",
                    min_value=1.0e-12,
                    max_value=1.0e-8,
                    value=float(cfg.kpfm_capacitance),
                    format="%.3e",
                    key="chg_ui_cap",
                )
            )
            cfg.charging_spray_radius_mm = float(
                st.number_input(
                    "Spray Impact Radius (mm)",
                    min_value=0.5,
                    max_value=10.0,
                    value=float(cfg.charging_spray_radius_mm),
                    format="%.3g",
                    key="chg_ui_spray_r",
                )
            )
        st.session_state.sim_config = cfg

    active_id: str | None = st.session_state.charging_job_id
    active_snap = mgr.get_status(active_id) if active_id is not None else None
    is_running = active_snap is not None and active_snap.status in (
        JobStatus.PENDING,
        JobStatus.RUNNING,
    )

    c_stream, c_run, c_stat = st.columns([1.2, 1.4, 2.4])
    with c_stream:
        stream_mp4 = st.checkbox("Stream Charging MP4", value=True, key="chg_stream_mp4")
    with c_run:
        if st.button("Run Charging Simulation", type="primary", disabled=is_running):
            out_dir: Path = st.session_state.export_dir
            safe_name = _sanitize_filename(recipe.name)
            mp4_target = out_dir / f"{safe_name}_charging.mp4" if stream_mp4 else None
            _submit_charging_job(mgr, recipe, machine, cfg, mp4_target)

    @st.fragment(run_every="1s")
    def _poll_charging_job() -> None:
        jid: str | None = st.session_state.charging_job_id
        if jid is None:
            return
        snap = mgr.get_status(jid)
        if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
            st.progress(
                snap.progress, text=f"Charging Job `{jid}` ({snap.recipe_name}): {snap.status.value}"
            )
        elif snap.status == JobStatus.COMPLETED:
            res = mgr.get_result(jid)
            if res is not None and st.session_state.latest_charging_result is not res:
                st.session_state.latest_charging_result = res
                st.session_state.latest_charging_video_path = snap.charging_video_path
                st.session_state.charging_exported_key = None
                st.session_state.charging_job_id = None
                _register_library_result(res)
                st.rerun()
        elif snap.status in (JobStatus.FAILED, JobStatus.CANCELLED):
            st.session_state.charging_job_error = f"Charging job `{jid}` failed: {snap.error}"
            st.session_state.charging_job_id = None
            st.rerun()

    with c_stat:
        _poll_charging_job()

    if st.session_state.charging_job_error:
        st.error(st.session_state.charging_job_error)

    result: SimulationResult | None = st.session_state.latest_charging_result
    chg_res = result.module_outputs.get("charging") if result is not None else None
    if result is None or not isinstance(chg_res, ChargingResult):
        st.info("Configure your recipe & Charging parameters and click **Run Charging Simulation**.")
        return

    stats = compute_uniformity_stats(
        chg_res.final_surface_potential_v,
        result.grid,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean Potential (Valid)", f"{stats.mean:+.3g} V")
    k2.metric("Min Potential (Valid)", f"{stats.min_val:+.3g} V")
    k3.metric("Max Potential (Valid)", f"{stats.max_val:+.3g} V")
    k4.metric("Max |Potential|", f"{chg_res.max_abs_potential_v:.3g} V")

    st.subheader("Interactive Time Scrubber & 2D Surface Potential (KPFM)")
    if chg_res.keyframes:
        max_idx = len(chg_res.keyframes) - 1
        kf_idx = (
            st.slider(
                "Charging Time Scrubber (Keyframe Index)",
                min_value=0,
                max_value=max_idx,
                value=max_idx,
                key="chg_kf_slider",
            )
            if max_idx > 0
            else 0
        )
        kf = chg_res.keyframes[kf_idx]
        vmax_global = max(
            1.0e-3, float(max(k.max_abs_potential_v for k in chg_res.keyframes))
        )
        fig_2d = build_charging_heatmap_figure(
            kf.surface_potential_v,
            result.grid,
            title=(
                f"2D Surface Potential (KPFM) — t = {kf.time_s:.2f} s | "
                f"{kf.rpm:.0f} RPM | Mean {kf.mean_potential_v:+.3g} V"
            ),
            vmax_abs_v=vmax_global,
            nozzle_pos_wafer_mm=kf.nozzle_pos_wafer_mm,
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    else:
        fig_2d = build_charging_heatmap_figure(
            chg_res.final_surface_potential_v,
            result.grid,
            title=f"2D Surface Potential (KPFM) — {result.recipe_name}",
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    st.plotly_chart(fig_2d, use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            build_radial_profile_figure(
                chg_res.radial_surface_potential_v,
                title="1D Radial Surface Potential Profile",
                y_label="Surface Potential (V)",
                clamp_lower_zero=False,
            ),
            use_container_width=True,
        )
    with p2:
        st.plotly_chart(
            build_charging_evolution_figure(chg_res),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Charging Exports (CSV / OO PNG / Streaming MP4)")
    out_dir = st.session_state.export_dir
    files = _ensure_cached_charging_exports(result, out_dir)
    safe_res_name = _sanitize_filename(result.recipe_name)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Charging Radial CSV",
            data=files["chg_csv"].read_bytes(),
            file_name=f"{safe_res_name}_charging_radial.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "Download Charging Summary PNG",
            data=files["chg_png"].read_bytes(),
            file_name=f"{safe_res_name}_charging_summary.png",
            mime="image/png",
        )
    with e3:
        vid_path: Path | None = st.session_state.latest_charging_video_path
        if vid_path is not None and vid_path.exists():
            st.download_button(
                "Download Charging MP4",
                data=vid_path.read_bytes(),
                file_name=vid_path.name,
                mime="video/mp4",
            )
        elif st.button("Stream Charging MP4 Now", disabled=is_running):
            mp4_target = out_dir / f"{safe_res_name}_charging.mp4"
            _submit_charging_job(mgr, recipe, machine, cfg, mp4_target)

    if (
        st.session_state.latest_charging_video_path is not None
        and Path(st.session_state.latest_charging_video_path).exists()
    ):
        st.video(str(st.session_state.latest_charging_video_path))


def _format_pct_delta(val: float) -> str:
    if np.isnan(val):
        return "N/A"
    return f"{val:+.2f}%"


def _render_por_comparison_page() -> None:
    st.header("POR Relative Comparison & 2D Diff Dashboard")
    mgr = get_job_manager()
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config

    with st.expander("Run or Load Recipes into Comparison Library", expanded=True):
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            include_etching = st.checkbox(
                "Include Coupled Etching Module for runs",
                value=True,
                key="cmp_include_etching",
            )
        with m_col2:
            include_pre = st.checkbox(
                "Include Coupled PRE Module for runs",
                value=False,
                key="cmp_include_pre",
            )
        with m_col3:
            include_charging = st.checkbox(
                "Include Coupled Charging (KPFM) Module",
                value=False,
                key="cmp_include_charging",
            )
        c_cur, c_up = st.columns([1.2, 2.0])
        with c_cur:
            if st.button("Run Current Editor Recipe & Add", type="primary"):
                st.session_state.comparison_job_errors = []
                jid = mgr.submit_simulation(
                    recipe,
                    machine,
                    cfg,
                    initial_film_thickness_um=float(st.session_state.initial_film_um),
                    record_keyframes=False,
                    enable_etching=include_etching,
                    enable_pre=include_pre,
                    enable_charging=include_charging,
                )
                st.session_state.comparison_pending_jobs[jid] = recipe.name
                st.rerun()
        with c_up:
            uploaded_list = st.file_uploader(
                "Upload Candidate Recipes (.txt / .csv / .json) — uses active Tool & Grid",
                type=["txt", "csv", "json"],
                accept_multiple_files=True,
                key="cmp_multi_uploader",
            )
            if uploaded_list and st.button("Run Uploaded Recipes (Background)"):
                st.session_state.comparison_job_errors = []
                for uf in uploaded_list:
                    try:
                        bundle = _parse_uploaded_recipe_bytes(
                            uf.name, uf.getvalue(), st.session_state.export_dir
                        )
                        jid = mgr.submit_simulation(
                            bundle.recipe,
                            machine,
                            cfg,
                            initial_film_thickness_um=float(st.session_state.initial_film_um),
                            record_keyframes=False,
                            enable_etching=include_etching,
                            enable_pre=include_pre,
                            enable_charging=include_charging,
                        )
                        st.session_state.comparison_pending_jobs[jid] = bundle.recipe.name
                    except Exception as exc:  # noqa: BLE001
                        st.session_state.comparison_job_errors.append(
                            f"Failed to parse {uf.name}: {exc}"
                        )
                st.rerun()

    @st.fragment(run_every="1s")
    def _poll_comparison_jobs() -> None:
        pending: dict[str, str] = st.session_state.comparison_pending_jobs
        if not pending:
            return
        changed = False
        for jid, r_name in list(pending.items()):
            snap = mgr.get_status(jid)
            if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
                st.progress(
                    snap.progress,
                    text=f"Running `{r_name}` ({snap.status.value})",
                )
            elif snap.status == JobStatus.COMPLETED:
                res = mgr.get_result(jid)
                if res is not None:
                    _register_library_result(res)
                pending.pop(jid, None)
                changed = True
            elif snap.status in (JobStatus.FAILED, JobStatus.CANCELLED):
                st.session_state.comparison_job_errors.append(
                    f"Recipe `{r_name}` ({jid}) {snap.status.value}: {snap.error}"
                )
                pending.pop(jid, None)
                changed = True
        if changed:
            st.rerun()

    _poll_comparison_jobs()

    for err_msg in st.session_state.comparison_job_errors:
        st.error(err_msg)

    library: dict[str, SimulationResult] = st.session_state.simulation_library
    if not library:
        st.info(
            "No simulated recipes in library yet. Run the active editor recipe or upload "
            "candidate recipes above (or run one in **Film & Spin-Dry Explorer**)."
        )
        return

    lib_names = list(library.keys())
    c_lib1, c_lib2, c_lib3 = st.columns([2.2, 1.0, 0.8])
    with c_lib1:
        st.caption(f"Loaded recipes ({len(lib_names)}): " + ", ".join(lib_names))
    with c_lib2:
        rem_target = st.selectbox(
            "Remove Recipe",
            options=lib_names,
            label_visibility="collapsed",
            key="cmp_remove_select",
        )
    with c_lib3:
        if st.button("Remove", key="cmp_remove_btn"):
            library.pop(rem_target, None)
            if st.session_state.por_recipe_name == rem_target:
                st.session_state.por_recipe_name = next(iter(library), None)
            st.rerun()

    st.divider()
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.4, 0.8, 0.8])
    default_por_idx = (
        lib_names.index(st.session_state.por_recipe_name)
        if st.session_state.por_recipe_name in lib_names
        else 0
    )
    with ctrl1:
        por_name = st.selectbox("POR Baseline Recipe", options=lib_names, index=default_por_idx)
        st.session_state.por_recipe_name = por_name

    por_result = library[por_name]
    aligned_candidates: list[str] = []
    mismatched_names: list[str] = []
    for name, res in library.items():
        if name == por_name:
            continue
        try:
            validate_grid_alignment(por_result.grid, res.grid)
            aligned_candidates.append(name)
        except ValueError:
            mismatched_names.append(name)

    if mismatched_names:
        st.warning(
            "Excluded recipes with mismatched grid resolution or wafer radius relative to "
            f"POR `{por_name}`: {', '.join(mismatched_names)}"
        )

    selected_cands = st.multiselect(
        "Candidate Recipes to Compare",
        options=aligned_candidates,
        default=aligned_candidates,
    )

    results_for_report = [por_result] + [library[name] for name in selected_cands]
    metric_keys = available_metrics_for_results(results_for_report)

    with ctrl2:
        metric_key = st.selectbox(
            "Comparison Metric",
            options=metric_keys,
            format_func=lambda k: f"{SUPPORTED_METRICS[k].label} ({SUPPORTED_METRICS[k].unit})",
        )
    with ctrl3:
        ee_mm = float(
            st.number_input(
                "Edge Exclusion (mm)",
                min_value=0.0,
                max_value=50.0,
                value=float(cfg.edge_exclusion_mm),
                step=0.5,
                key="cmp_ee_mm",
            )
        )
    with ctrl4:
        interval_mm = float(
            st.number_input(
                "Radial Bin (mm)",
                min_value=0.5,
                max_value=25.0,
                value=float(cfg.report_interval_mm),
                step=0.5,
                key="cmp_interval_mm",
            )
        )

    report = compare_simulation_results(
        results_for_report,
        por_name=por_name,
        metric_key=metric_key,
        edge_exclusion_mm=ee_mm,
        interval_mm=interval_mm,
    )

    st.subheader("Uniformity & POR-Normalized Summary")
    summary_df = pd.DataFrame(report.summary_rows())
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if all("pre" in res.module_outputs for res in results_for_report):
        por_pre: PREResult = por_result.module_outputs["pre"]
        pre_rows: list[dict[str, object]] = []
        for res in results_for_report:
            p_out: PREResult = res.module_outputs["pre"]
            pre_rows.append(
                {
                    "recipe_name": res.recipe_name,
                    "is_por": res.recipe_name == por_name,
                    "overall_pre_pct": round(p_out.overall_pre_pct, 2),
                    "pre_delta_vs_por_pp": round(
                        p_out.overall_pre_pct - por_pre.overall_pre_pct, 2
                    ),
                    "remaining_defects": p_out.remaining_defect_count,
                    "removed_defects": p_out.removed_defect_count,
                    "seed": p_out.seed,
                }
            )
        st.subheader("PRE% & Defect Removal vs POR")
        st.dataframe(pd.DataFrame(pre_rows), use_container_width=True, hide_index=True)

    st.subheader("Multi-Recipe 1D Radial Comparison")
    rad_modes: dict[str, Literal["absolute", "normalized_to_por", "delta_pct", "diff"]] = {
        "Absolute Values": "absolute",
        "Normalized to POR (Ratio)": "normalized_to_por",
        "Relative Delta vs POR (%)": "delta_pct",
        "Difference (Candidate − POR)": "diff",
    }
    rad_mode_label = st.radio(
        "1D Curve Mode",
        options=list(rad_modes.keys()),
        horizontal=True,
    )
    rad_fig = build_multi_recipe_radial_figure(
        report,
        mode=rad_modes[rad_mode_label],
        selected_recipes=[por_name] + list(selected_cands),
    )
    st.plotly_chart(rad_fig, use_container_width=True)

    st.subheader("2D Spatial Diff Map (Candidate − POR)")
    diff_options = list(selected_cands) if selected_cands else [por_name]
    diff_target = st.selectbox("Select Recipe for 2D Diff Map", options=diff_options)
    diff_comp = report.get_candidate(diff_target)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Mean Δ vs POR", _format_pct_delta(diff_comp.mean_delta_pct))
    m2.metric("Center Δ%", _format_pct_delta(diff_comp.center_delta_pct))
    m3.metric("Middle Δ%", _format_pct_delta(diff_comp.middle_delta_pct))
    m4.metric("Edge Δ%", _format_pct_delta(diff_comp.edge_delta_pct))
    m5.metric(
        "Δ NU%",
        "N/A" if np.isnan(diff_comp.nu_pct_delta) else f"{diff_comp.nu_pct_delta:+.2f} pp",
    )
    m6.metric(
        "2D Diff RMSE",
        "N/A"
        if np.isnan(diff_comp.diff_rmse)
        else f"{diff_comp.diff_rmse:.3g} {report.metric_unit}",
    )

    st.plotly_chart(
        build_diff_map_2d_figure(report, diff_target),
        use_container_width=True,
    )

    st.divider()
    out_dir: Path = st.session_state.export_dir
    safe_por = _sanitize_filename(por_name)
    sum_csv = export_comparison_summary_csv(out_dir / f"{safe_por}_comparison_summary.csv", report)
    rad_csv = export_comparison_radial_csv(out_dir / f"{safe_por}_comparison_radial.csv", report)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Comparison Summary CSV",
            data=sum_csv.read_bytes(),
            file_name=sum_csv.name,
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "Download Radial Comparison CSV",
            data=rad_csv.read_bytes(),
            file_name=rad_csv.name,
            mime="text/csv",
        )


def _render_autotuner_page() -> None:
    st.header("AutoTuner v2 — DOE & Normalized Shape Calibration")
    st.caption(
        "Calibrate core physical parameters across multiple Train/Validation recipes using "
        "scale-invariant Normalized Shape Calibration, automatic log-scale search spaces, "
        "Edge Exclusion masking, and multi-worker Optuna."
    )

    cfg: SimConfig = st.session_state.sim_config
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    initial_film_um = float(st.session_state.initial_film_um)
    cal_mgr = get_calibration_manager()

    # 1. Calibration Settings Bar
    c1, c2, c3, c4 = st.columns(4)
    target_labels: dict[str, CalibrationTarget] = {
        "Etching Amount": "etching",
        "Particle Removal (PRE%)": "pre",
        "Charging (KPFM Potential)": "charging",
    }
    with c1:
        target_label = st.selectbox("Target Physics Module", options=list(target_labels.keys()), index=0)
        target = target_labels[target_label]
    with c2:
        norm_labels: dict[str, NormalizationMode] = {
            "Normalized Shape (Mean)": "mean",
            "Normalized Shape (Min-Max)": "minmax",
            "Absolute Values (None)": "none",
        }
        norm_label = st.selectbox("Curve Normalization", options=list(norm_labels.keys()), index=0)
        normalization = norm_labels[norm_label]
    with c3:
        edge_excl_mm = float(
            st.number_input(
                "Edge Exclusion (mm)",
                min_value=0.0,
                max_value=50.0,
                value=float(cfg.edge_exclusion_mm),
                step=0.5,
            )
        )
    with c4:
        cal_grid_res = st.number_input(
            "Calibration Grid Resolution",
            min_value=24,
            max_value=300,
            value=min(80, cfg.grid_resolution),
            step=10,
        )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        n_trials = st.number_input("Optuna Trials", min_value=2, max_value=500, value=20, step=5)
    with s2:
        n_workers = st.number_input("Parallel Workers (ProcessPool)", min_value=1, max_value=16, value=2, step=1)
    with s3:
        optuna_seed = st.number_input("Optuna Sampler Seed", min_value=0, max_value=100000, value=42, step=1)
    with s4:
        if target == "pre":
            fixed_pre_seed: int | None = st.number_input(
                "Fixed PRE Seed (Noise-Free)",
                min_value=0,
                max_value=2_000_000_000,
                value=cfg.pre_seed,
                step=1,
            )
        else:
            st.text_input("PRE Seed", value="N/A (Etching/Charging)", disabled=True)
            fixed_pre_seed = None

    st.divider()

    # 2. Multi-Recipe DOE Dataset Builder
    st.subheader("1. Multi-Recipe DOE Dataset (Train / Validation)")
    with st.expander("Add Experimental Radial Curve Entry", expanded=True):
        d1, d2, d3 = st.columns([1.4, 1.0, 1.0])
        with d1:
            entry_name = st.text_input(
                "Entry Name",
                value=f"{recipe.name}_{len(st.session_state.cal_dataset) + 1}",
                key="cal_entry_name",
            )
            exp_csv_file = st.file_uploader(
                "Experimental Radial CSV (radius_mm, value)",
                type=["csv", "txt"],
                key="cal_exp_csv",
            )
        with d2:
            split_choice: DatasetSplit = st.selectbox(  # type: ignore[assignment]
                "Split", options=["train", "validation"], index=0, key="cal_split"
            )
            entry_weight = float(
                st.number_input(
                    "Weight", min_value=0.1, max_value=100.0, value=1.0, step=0.5, key="cal_weight"
                )
            )
        with d3:
            rec_file = st.file_uploader(
                "Optional Recipe Override (.json/.txt/.csv)",
                type=["json", "txt", "csv"],
                key="cal_recipe_override",
            )

        b_add, b_demo = st.columns(2)
        with b_add:
            if st.button("Add Dataset Entry", type="primary"):
                if exp_csv_file is None:
                    st.error("Please upload an experimental radial CSV file (radius_mm, value).")
                else:
                    try:
                        r_arr, v_arr = parse_experimental_curve_csv(
                            exp_csv_file.getvalue().decode("utf-8-sig", errors="replace")
                        )
                        entry_recipe = recipe
                        entry_machine = machine
                        if rec_file is not None:
                            bundle = _parse_uploaded_recipe_bytes(
                                rec_file.name, rec_file.getvalue(), st.session_state.export_dir
                            )
                            entry_recipe = bundle.recipe
                            entry_machine = bundle.machine_config
                        st.session_state.cal_dataset.append(
                            CalibrationDatasetEntry(
                                name=entry_name.strip() or f"entry_{len(st.session_state.cal_dataset) + 1}",
                                recipe=entry_recipe,
                                exp_radius_mm=r_arr,
                                exp_values=v_arr,
                                split=split_choice,
                                weight=entry_weight,
                                machine_config=entry_machine,
                            )
                        )
                        st.success(f"Added `{entry_name}` ({len(r_arr)} pts, split={split_choice}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to parse entry: {exc}")
        with b_demo:
            if st.button("Add Synthetic Demo Entry (Active Recipe)"):
                demo_entry = build_synthetic_dataset_entry(
                    name=f"{recipe.name}_demo_{len(st.session_state.cal_dataset) + 1}",
                    target=target,
                    recipe=recipe,
                    machine_config=machine,
                    sim_config=cfg,
                    split=split_choice,
                    initial_film_thickness_um=initial_film_um,
                )
                st.session_state.cal_dataset.append(demo_entry)
                st.rerun()

    dataset: list[CalibrationDatasetEntry] = st.session_state.cal_dataset
    if dataset:
        ds_rows = [
            {
                "Name": e.name,
                "Recipe": e.recipe.name,
                "Split": e.split,
                "Weight": e.weight,
                "Points": e.exp_radius_mm.size,
                "Radius Range (mm)": f"{float(e.exp_radius_mm.min()):.1f} – {float(e.exp_radius_mm.max()):.1f}",
            }
            for e in dataset
        ]
        st.dataframe(pd.DataFrame(ds_rows), use_container_width=True, hide_index=True)
        rm1, rm2 = st.columns([2, 1])
        with rm1:
            rem_idx = st.selectbox(
                "Select Entry to Remove",
                options=list(range(len(dataset))),
                format_func=lambda i: f"{dataset[i].name} [{dataset[i].split}]",
                key="cal_remove_idx",
            )
        with rm2:
            b_rem, b_clr = st.columns(2)
            with b_rem:
                if st.button("Remove Entry"):
                    dataset.pop(rem_idx)
                    st.rerun()
            with b_clr:
                if st.button("Clear All"):
                    st.session_state.cal_dataset = []
                    st.rerun()
    else:
        st.info("No DOE dataset entries loaded yet. Add an experimental CSV or synthetic demo entry above.")

    st.divider()

    # 3. Core Physics Parameters & Bounds
    st.subheader("2. Core Shape Parameters & Search Space")
    candidate_names = list(CORE_PARAMETERS_BY_TARGET[target])
    selected_specs: list[TuningParameterSpec] = []
    for pname in candidate_names:
        meta = PARAMETER_REGISTRY[pname]
        default_enabled = not (
            normalization != "none"
            and pname in ("etching_global_scale", "kpfm_capacitance")
        )
        p1, p2, p3, p4 = st.columns([1.6, 1.0, 1.0, 0.9])
        with p1:
            enabled = st.checkbox(
                f"{meta.label} ({pname})",
                value=default_enabled,
                key=f"cal_en_{target}_{pname}",
                help=meta.description,
            )
        with p2:
            p_low = float(
                st.number_input(
                    "Low",
                    value=float(meta.bounds[0]),
                    format="%.6g",
                    key=f"cal_lo_{target}_{pname}",
                )
            )
        with p3:
            p_high = float(
                st.number_input(
                    "High",
                    value=float(meta.bounds[1]),
                    format="%.6g",
                    key=f"cal_hi_{target}_{pname}",
                )
            )
        auto_log = should_use_log_scale(p_low, p_high, meta_log_scale=meta.log_scale)
        with p4:
            st.caption(f"Scale: **{'log' if auto_log else 'linear'}** ({meta.unit})")
        if enabled and p_low < p_high:
            selected_specs.append(TuningParameterSpec(name=pname, low=p_low, high=p_high))

    # 4. Run OAT Sensitivity or Full Calibration
    has_train = any(e.split == "train" for e in dataset)
    act1, act2 = st.columns(2)
    active_job_id: str | None = st.session_state.cal_job_id
    is_running = False
    if active_job_id is not None:
        snap_now = cal_mgr.get_snapshot(active_job_id)
        is_running = snap_now.status in (CalibrationJobStatus.PENDING, CalibrationJobStatus.RUNNING)

    with act1:
        if st.button(
            "Run OAT Sensitivity Screening",
            disabled=(not has_train or not selected_specs or is_running),
        ):
            st.session_state.cal_error = None
            st.session_state.cal_job_id = cal_mgr.submit_sensitivity(
                dataset,
                cfg,
                target=target,
                parameters=selected_specs,
                normalization=normalization,
                edge_exclusion_mm=edge_excl_mm,
                default_machine=machine,
                n_workers=n_workers,
                calibration_grid_resolution=cal_grid_res,
                initial_film_thickness_um=initial_film_um,
                pre_seed=fixed_pre_seed,
            )
            st.rerun()

    with act2:
        if st.button(
            "Run DOE Calibration (Optuna)",
            type="primary",
            disabled=(not has_train or not selected_specs or is_running),
        ):
            st.session_state.cal_error = None
            st.session_state.cal_job_id = cal_mgr.submit_calibration(
                dataset,
                cfg,
                target=target,
                parameters=selected_specs,
                normalization=normalization,
                edge_exclusion_mm=edge_excl_mm,
                default_machine=machine,
                n_trials=n_trials,
                n_workers=n_workers,
                calibration_grid_resolution=cal_grid_res,
                initial_film_thickness_um=initial_film_um,
                seed=optuna_seed,
                pre_seed=fixed_pre_seed,
            )
            st.rerun()

    @st.fragment(run_every="1s")
    def _poll_calibration_job() -> None:
        jid: str | None = st.session_state.cal_job_id
        if jid is None:
            return
        snap = cal_mgr.get_snapshot(jid)
        if snap.status in (CalibrationJobStatus.PENDING, CalibrationJobStatus.RUNNING):
            frac = (
                snap.completed_trials / float(max(1, snap.total_trials))
                if snap.job_kind == "calibration"
                else 0.5
            )
            best_txt = f" | best NRMSE = {snap.best_loss:.4f}" if snap.best_loss is not None else ""
            st.progress(
                min(1.0, max(0.0, frac)),
                text=(
                    f"Running {snap.job_kind}: {snap.completed_trials}/{snap.total_trials}"
                    f"{best_txt}"
                ),
            )
        elif snap.status == CalibrationJobStatus.COMPLETED:
            if snap.job_kind == "calibration":
                st.session_state.cal_result = cal_mgr.get_calibration_result(jid)
            else:
                st.session_state.cal_sensitivity_report = cal_mgr.get_sensitivity_report(jid)
            st.session_state.cal_job_id = None
            st.rerun()
        elif snap.status == CalibrationJobStatus.FAILED:
            st.session_state.cal_error = snap.error
            st.session_state.cal_job_id = None
            st.rerun()

    _poll_calibration_job()

    if st.session_state.cal_error:
        st.error(f"Calibration failed: {st.session_state.cal_error}")

    # 5. OAT Sensitivity Results
    sens_report: SensitivityReport | None = st.session_state.cal_sensitivity_report
    if sens_report is not None:
        st.divider()
        st.subheader("OAT Parameter Sensitivity Screening")
        st.plotly_chart(build_sensitivity_bar_figure(sens_report), use_container_width=True)
        sens_rows = [
            {
                "Rank": item.rank,
                "Parameter": item.name,
                "Scale": "log" if item.use_log_scale else "linear",
                "Low Probe": item.low_value,
                "High Probe": item.high_value,
                "Max |ΔNRMSE|": item.delta_loss,
                "Profile Shift": item.profile_shift,
                "Sensitivity Score": item.sensitivity_score,
            }
            for item in sens_report.items
        ]
        st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)

    # 6. Calibration Results & One-Click Apply
    cal_result: CalibrationResult | None = st.session_state.cal_result
    if cal_result is not None:
        st.divider()
        st.subheader("3. Calibration Diagnostics & Best Parameters")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Baseline Train NRMSE", f"{cal_result.baseline_train_nrmse:.4f}")
        delta_train = cal_result.best_train_nrmse - cal_result.baseline_train_nrmse
        k2.metric(
            "Calibrated Train NRMSE",
            f"{cal_result.best_train_nrmse:.4f}",
            delta=f"{delta_train:+.4f}",
            delta_color="inverse",
        )
        if cal_result.best_val_nrmse is not None and cal_result.baseline_val_nrmse is not None:
            delta_val = cal_result.best_val_nrmse - cal_result.baseline_val_nrmse
            k3.metric(
                "Validation NRMSE",
                f"{cal_result.best_val_nrmse:.4f}",
                delta=f"{delta_val:+.4f}",
                delta_color="inverse",
            )
        else:
            k3.metric("Validation NRMSE", "N/A (No Val Split)")
        mean_r2 = float(np.mean([ev.r2 for ev in cal_result.train_evaluations]))
        k4.metric("Train Mean R²", f"{mean_r2:.4f}")

        if st.button("Apply Best Parameters to Active Config", type="primary"):
            st.session_state.sim_config = cal_result.apply_to_config(st.session_state.sim_config)
            st.success("Applied calibrated best parameters to active SimConfig!")

        param_rows = [
            {
                "Parameter": spec.name,
                "Label": spec.label,
                "Unit": spec.unit,
                "Sampling": "log=True" if spec.use_log_scale else "linear",
                "Baseline": cal_result.baseline_params[spec.name],
                "Calibrated": cal_result.best_params[spec.name],
                "Bounds": f"[{spec.low:.4g}, {spec.high:.4g}]",
            }
            for spec in cal_result.resolved_parameters
        ]
        st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)

        eval_rows = [
            {
                "Entry": ev.entry_name,
                "Split": ev.split,
                "Weight": ev.weight,
                "Valid Points": ev.r_mm.size,
                "Edge Excluded": ev.excluded_point_count,
                "NRMSE": ev.nrmse,
                "R²": ev.r2,
            }
            for ev in list(cal_result.train_evaluations) + list(cal_result.validation_evaluations)
        ]
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)

        t_fit, t_res, t_hist = st.tabs(
            ["Radial Fit (Exp vs Pred)", "Residual Diagnostics", "Optimization History"]
        )
        with t_fit:
            use_norm = (
                st.radio(
                    "Display Scale",
                    options=["Normalized Shape", "Raw Scale"],
                    horizontal=True,
                )
                == "Normalized Shape"
            )
            st.plotly_chart(
                build_calibration_fit_figure(cal_result, use_normalized=use_norm),
                use_container_width=True,
            )
        with t_res:
            st.plotly_chart(
                build_calibration_residual_figure(
                    cal_result, wafer_radius_mm=machine.wafer.radius_mm
                ),
                use_container_width=True,
            )
        with t_hist:
            st.plotly_chart(
                build_calibration_history_figure(cal_result),
                use_container_width=True,
            )


def _build_batch_zip_bytes(report: BatchExportReport) -> bytes:
    """Package all exported batch artifacts and POR comparison CSVs into an in-memory ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for outcome in report.outcomes:
            for path in outcome.output_files.values():
                if path.exists():
                    zf.write(path, arcname=f"{outcome.recipe_name}/{path.name}")
        for path in report.comparison_files.values():
            if path.exists():
                zf.write(path, arcname=f"por_comparison/{path.name}")
    buf.seek(0)
    return buf.getvalue()


def _render_batch_export_page() -> None:
    st.header("Multi-Core Batch Export Console")
    st.caption(
        "Execute multiple recipes in parallel via ProcessPoolExecutor with per-recipe error "
        "isolation, mid-run cancellation, streaming MP4 output, and automatic POR comparison."
    )

    cfg: SimConfig = st.session_state.sim_config
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    initial_film_um = float(st.session_state.initial_film_um)
    batch_mgr = get_batch_manager()
    queue: list[BatchRecipeInput] = st.session_state.batch_queue

    # 1. Queue Recipes
    st.subheader("1. Batch Recipe Queue")
    up_files = st.file_uploader(
        "Upload Recipe Files (.json, .txt, .csv)",
        type=["json", "txt", "csv"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("Add Uploaded Recipes", disabled=not up_files):
            tmp_in = st.session_state.export_dir / "batch_inputs"
            tmp_in.mkdir(parents=True, exist_ok=True)
            added = 0
            for uf in up_files or []:
                dst = tmp_in / f"{len(queue) + added + 1}_{_sanitize_filename(uf.name)}"
                dst.write_bytes(uf.getvalue())
                queue.append(BatchRecipeInput(name=Path(uf.name).stem, recipe_path=dst))
                added += 1
            st.success(f"Added {added} uploaded recipe(s) to queue.")
            st.rerun()
    with q2:
        if st.button("Add Active Editor Recipe"):
            queue.append(
                BatchRecipeInput(
                    name=recipe.name or f"active_{len(queue) + 1}",
                    recipe=recipe,
                    machine_config=machine,
                    sim_config=cfg,
                )
            )
            st.rerun()
    with q3:
        if _REPO_POR_PATH.exists() and st.button("Add POR.txt"):
            queue.append(BatchRecipeInput(name="POR", recipe_path=_REPO_POR_PATH))
            st.rerun()
    with q4:
        if st.button("Clear Queue", disabled=not queue):
            st.session_state.batch_queue = []
            st.rerun()

    if queue:
        q_rows = [
            {
                "#": idx + 1,
                "Recipe Name": item.name,
                "Source": item.recipe_path.name if item.recipe_path else "Active Editor",
            }
            for idx, item in enumerate(queue)
        ]
        st.dataframe(pd.DataFrame(q_rows), use_container_width=True, hide_index=True)
        rm1, rm2 = st.columns([2, 1])
        with rm1:
            rem_idx = st.selectbox(
                "Remove Queued Recipe",
                options=list(range(len(queue))),
                format_func=lambda i: f"#{i + 1}: {queue[i].name}",
                key="batch_rm_idx",
            )
        with rm2:
            if st.button("Remove Selected"):
                queue.pop(rem_idx)
                st.rerun()
    else:
        st.info("Queue is empty. Upload recipes or add the Active Editor Recipe / POR.txt above.")

    st.divider()

    # 2. Export Options & Parallelism
    st.subheader("2. Export Modules & Multi-Core Options")
    m1, m2, m3 = st.columns(3)
    with m1:
        inc_film = st.checkbox("Film & Spin-Dry (CSV + PNG)", value=True, key="batch_film")
        inc_etching = st.checkbox("Etching Amount (CSV + PNG)", value=True, key="batch_etch")
    with m2:
        inc_pre = st.checkbox("PRE & Defect Map (CSV + PNG)", value=False, key="batch_pre")
        inc_charging = st.checkbox("Charging (KPFM) (CSV + PNG)", value=False, key="batch_chg")
    with m3:
        inc_mp = st.checkbox("Moving Pattern (CSV + PNG)", value=True, key="batch_mp")
        inc_video = st.checkbox("Streaming MP4 Video", value=False, key="batch_vid")

    o1, o2, o3, o4 = st.columns(4)
    with o1:
        max_workers = st.number_input("Worker Processes", min_value=1, max_value=16, value=2, step=1)
    with o2:
        grid_override = st.number_input(
            "Grid Resolution",
            min_value=24,
            max_value=400,
            value=cfg.grid_resolution,
            step=10,
        )
    with o3:
        gen_por = st.checkbox("POR Comparison Summary", value=True, key="batch_por_cmp")
    with o4:
        por_options = [item.name for item in queue] if queue else ["POR"]
        por_choice = st.selectbox("POR Baseline Name", options=por_options, index=0, disabled=not gen_por)

    active_jid: str | None = st.session_state.batch_job_id
    is_running = False
    if active_jid is not None:
        snap_now = batch_mgr.get_snapshot(active_jid)
        is_running = snap_now.status in (BatchJobStatus.PENDING, BatchJobStatus.RUNNING)

    has_outputs = any([inc_film, inc_etching, inc_pre, inc_charging, inc_mp])
    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            "Start Batch Export",
            type="primary",
            disabled=(not queue or not has_outputs or is_running),
        ):
            st.session_state.batch_error = None
            batch_out_dir = Path(
                tempfile.mkdtemp(dir=st.session_state.export_dir, prefix="batch_run_")
            )
            opts = BatchExportOptions(
                include_film=inc_film,
                include_etching=inc_etching,
                include_pre=inc_pre,
                include_charging=inc_charging,
                include_moving_pattern=inc_mp,
                include_video=inc_video,
                por_recipe_name=por_choice if queue else None,
                generate_por_comparison=gen_por,
                max_workers=max_workers,
                initial_film_thickness_um=initial_film_um,
                grid_resolution_override=grid_override,
            )
            st.session_state.batch_job_id = batch_mgr.submit_batch(
                queue,
                batch_out_dir,
                machine_config=machine,
                sim_config=cfg,
                options=opts,
            )
            st.rerun()
    with b2:
        if st.button("Cancel Batch", disabled=(not is_running or active_jid is None)):
            if active_jid is not None:
                batch_mgr.cancel(active_jid)
            st.rerun()

    @st.fragment(run_every="1s")
    def _poll_batch_job() -> None:
        jid: str | None = st.session_state.batch_job_id
        if jid is None:
            return
        snap = batch_mgr.get_snapshot(jid)
        if snap.status in (BatchJobStatus.PENDING, BatchJobStatus.RUNNING):
            frac = snap.completed_recipes / float(max(1, snap.total_recipes))
            cur_txt = f" | last: `{snap.current_recipe}`" if snap.current_recipe else ""
            st.progress(
                min(1.0, max(0.0, frac)),
                text=f"Batch Export: {snap.completed_recipes}/{snap.total_recipes}{cur_txt}",
            )
            live_rows = [
                {"Recipe": r_name, "Status": r_status}
                for r_name, r_status in snap.recipe_statuses.items()
            ]
            st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)
        elif snap.status in (BatchJobStatus.COMPLETED, BatchJobStatus.CANCELLED):
            st.session_state.batch_report = batch_mgr.get_report(jid)
            st.session_state.batch_job_id = None
            st.rerun()
        elif snap.status == BatchJobStatus.FAILED:
            st.session_state.batch_error = snap.error
            st.session_state.batch_job_id = None
            st.rerun()

    _poll_batch_job()

    if st.session_state.batch_error:
        st.error(f"Batch export error: {st.session_state.batch_error}")

    # 3. Results & POR Summary
    report: BatchExportReport | None = st.session_state.batch_report
    if report is not None:
        st.divider()
        st.subheader("3. Batch Outcomes & POR Summary")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Completed", report.succeeded_count)
        k2.metric("Failed (Isolated)", report.failed_count)
        k3.metric("Cancelled", report.cancelled_count)
        k4.metric("Elapsed", f"{report.total_duration_s:.2f} s")

        if report.cancelled:
            st.warning("Batch export was cancelled before all recipes completed.")

        out_rows = [
            {
                "Recipe": o.recipe_name,
                "Status": o.status,
                "Duration (s)": round(o.duration_s, 3),
                "Generated Files": len(o.output_files),
                "Error": o.error or "",
            }
            for o in report.outcomes
        ]
        st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)

        if report.comparison_reports:
            st.subheader(f"POR Relative Comparison Summary (POR = {report.por_recipe_name})")
            metric_keys = list(report.comparison_reports.keys())
            sel_metric = st.selectbox("Summary Metric", options=metric_keys, key="batch_cmp_metric")
            cmp_rep = report.comparison_reports[sel_metric]
            cmp_rows = [
                {
                    "Recipe": c.recipe_name,
                    "POR": "Yes" if c.is_por else "No",
                    f"Mean ({cmp_rep.metric_unit})": c.stats.mean,
                    "NU%": c.stats.nu_pct,
                    "Mean Δ vs POR (%)": c.mean_delta_pct,
                    "2D Diff RMSE": c.diff_rmse,
                }
                for c in cmp_rep.candidates
            ]
            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

        zip_bytes = _build_batch_zip_bytes(report)
        st.download_button(
            "Download All Batch Outputs (.zip)",
            data=zip_bytes,
            file_name="eos_sim_batch_outputs.zip",
            mime="application/zip",
        )


def main() -> None:
    st.set_page_config(page_title="EOS Simulator v2", layout="wide")
    _init_session_state()

    st.sidebar.title("EOS Simulator v2")
    page = st.sidebar.radio(
        "Workspace",
        options=[
            "Recipe & Machine Editor",
            "Film & Spin-Dry Explorer",
            "Etching Amount Explorer",
            "PRE & Defect Map Explorer",
            "Charging (KPFM) Explorer",
            "POR Comparison & 2D Diff",
            "AutoTuner v2 (DOE Calibration)",
            "Batch Export Console",
        ],
        index=0,
    )

    if page == "Recipe & Machine Editor":
        _render_recipe_editor_page()
    elif page == "Film & Spin-Dry Explorer":
        _render_film_explorer_page()
    elif page == "Etching Amount Explorer":
        _render_etching_explorer_page()
    elif page == "PRE & Defect Map Explorer":
        _render_pre_explorer_page()
    elif page == "Charging (KPFM) Explorer":
        _render_charging_explorer_page()
    elif page == "POR Comparison & 2D Diff":
        _render_por_comparison_page()
    elif page == "AutoTuner v2 (DOE Calibration)":
        _render_autotuner_page()
    else:
        _render_batch_export_page()


if __name__ == "__main__":
    main()
