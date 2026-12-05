"""Headless reporting, streaming video export, and background job execution."""

from eos_sim.reporting.comparison import (
    SUPPORTED_METRICS,
    CandidateComparison,
    FieldUniformityStats,
    MetricSpec,
    PORComparisonReport,
    build_valid_wafer_mask,
    compare_fields_against_por,
    compare_simulation_results,
    compute_uniformity_stats,
    extract_result_field,
    validate_grid_alignment,
)
from eos_sim.reporting.export import (
    export_comparison_radial_csv,
    export_comparison_summary_csv,
    export_radial_profile_csv,
    export_time_series_csv,
    render_film_summary_png,
)
from eos_sim.reporting.jobs import BackgroundJobManager, JobSnapshot, JobStatus
from eos_sim.reporting.video_stream import (
    StreamingFilmVideoWriter,
    export_simulation_video,
    write_keyframes_to_mp4,
)

__all__ = [
    "BackgroundJobManager",
    "CandidateComparison",
    "FieldUniformityStats",
    "JobSnapshot",
    "JobStatus",
    "MetricSpec",
    "PORComparisonReport",
    "SUPPORTED_METRICS",
    "StreamingFilmVideoWriter",
    "build_valid_wafer_mask",
    "compare_fields_against_por",
    "compare_simulation_results",
    "compute_uniformity_stats",
    "export_comparison_radial_csv",
    "export_comparison_summary_csv",
    "export_radial_profile_csv",
    "export_simulation_video",
    "export_time_series_csv",
    "extract_result_field",
    "render_film_summary_png",
    "validate_grid_alignment",
    "write_keyframes_to_mp4",
]
