"""Headless CSV and pure OO Matplotlib PNG report exporters."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from eos_sim.core.units import m_to_mm
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.comparison import PORComparisonReport


def export_radial_profile_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write radially binned film, shear, and freshness statistics to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof_h = result.radial_film_thickness_um
    prof_tau = result.radial_wall_shear_pa
    prof_c = result.radial_chemical_freshness

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "radius_mm",
                "film_thickness_mean_um",
                "film_thickness_std_um",
                "wall_shear_mean_pa",
                "chemical_freshness_mean",
                "cell_count",
            ]
        )
        for idx, r_mm in enumerate(prof_h.r_centers_mm):
            writer.writerow(
                [
                    f"{float(r_mm):.4f}",
                    f"{float(prof_h.mean[idx]):.6g}",
                    f"{float(prof_h.std[idx]):.6g}",
                    f"{float(prof_tau.mean[idx]):.6g}",
                    f"{float(prof_c.mean[idx]):.6g}",
                    int(prof_h.counts[idx]),
                ]
            )
    return path


def export_time_series_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write transient RPM, wet coverage, dry-out front radius, and thickness to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    ts = result.time_series
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "rpm",
                "wet_coverage_pct",
                "dry_out_front_radius_mm",
                "mean_thickness_um",
            ]
        )
        for idx, t_s in enumerate(ts.time_s):
            writer.writerow(
                [
                    f"{float(t_s):.6f}",
                    f"{float(ts.rpm[idx]):.3f}",
                    f"{float(ts.wet_coverage_pct[idx]):.4f}",
                    f"{float(ts.dry_out_front_radius_mm[idx]):.4f}",
                    f"{float(ts.mean_thickness_um[idx]):.6g}",
                ]
            )
    return path


def render_film_summary_png(
    filepath: str | Path,
    result: SimulationResult,
    *,
    dpi: int = 150,
) -> Path:
    """Render a 4-panel summary chart using OO Matplotlib (Figure + FigureCanvasAgg)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.0, 9.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_mm = m_to_mm(result.grid.wafer_radius_m)
    extent = (-r_mm, r_mm, -r_mm, r_mm)

    # Panel 1: 2D Film Thickness + Dry-out Front
    ax1 = fig.add_subplot(2, 2, 1)
    h_masked = np.where(result.grid.wafer_mask, result.final_film_thickness_um, np.nan)
    im = ax1.imshow(h_masked, origin="lower", extent=extent, cmap="viridis", aspect="equal")
    fig.colorbar(im, ax=ax1, label="Film Thickness (um)")
    if np.any(result.final_dry_out_front_mask):
        wet_z = np.where(result.grid.wafer_mask, result.final_wet_mask.astype(np.float64), np.nan)
        ax1.contour(
            result.grid.x_1d_mm,
            result.grid.y_1d_mm,
            wet_z,
            levels=[0.5],
            colors="red",
            linewidths=1.2,
        )
    ax1.set_title(f"{result.recipe_name} — Final Film (Wet {result.final_wet_coverage_pct:.1f}%)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")

    # Panel 2: 1D Radial Film Thickness
    ax2 = fig.add_subplot(2, 2, 2)
    prof_h = result.radial_film_thickness_um
    valid = ~np.isnan(prof_h.mean)
    r_v = prof_h.r_centers_mm[valid]
    m_v = prof_h.mean[valid]
    s_v = prof_h.std[valid]
    ax2.plot(r_v, m_v, color="#1f77b4", linewidth=2.0, label="Mean")
    ax2.fill_between(r_v, np.maximum(0.0, m_v - s_v), m_v + s_v, alpha=0.2, color="#1f77b4")
    ax2.set_title("Radial Film Thickness Profile")
    ax2.set_xlabel("Radius (mm)")
    ax2.set_ylabel("Thickness (um)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Wet Coverage & Dry-out Front vs Time
    ax3 = fig.add_subplot(2, 2, 3)
    ts = result.time_series
    ax3.plot(ts.time_s, ts.wet_coverage_pct, color="#2ca02c", linewidth=2.0, label="Wet Coverage (%)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Wet Coverage (%)", color="#2ca02c")
    ax3.set_ylim(-2.0, 105.0)
    ax3.grid(True, alpha=0.3)
    ax3_r = ax3.twinx()
    ax3_r.plot(
        ts.time_s,
        ts.dry_out_front_radius_mm,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label="Front Radius (mm)",
    )
    ax3_r.set_ylabel("Dry-out Front Radius (mm)", color="#d62728")
    if ts.dry_out_timestamp_s is not None:
        ax3.axvline(ts.dry_out_timestamp_s, color="#555555", linestyle=":", linewidth=1.3)
    ax3.set_title(
        "Spin-Dry Kinetics"
        + (f" (Dry-out: {ts.dry_out_time_s:.2f}s)" if ts.dry_out_time_s is not None else "")
    )

    # Panel 4: Radial Wall Shear Stress
    ax4 = fig.add_subplot(2, 2, 4)
    prof_tau = result.radial_wall_shear_pa
    valid_t = ~np.isnan(prof_tau.mean)
    ax4.plot(prof_tau.r_centers_mm[valid_t], prof_tau.mean[valid_t], color="#9467bd", linewidth=2.0)
    ax4.set_title("Radial Wall Shear Stress")
    ax4.set_xlabel("Radius (mm)")
    ax4.set_ylabel("Wall Shear Stress (Pa)")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    canvas.print_png(str(path))
    return path


def export_comparison_summary_csv(
    filepath: str | Path, report: PORComparisonReport
) -> Path:
    """Write per-recipe uniformity and POR-relative comparison summary to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = report.summary_rows()
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def export_comparison_radial_csv(
    filepath: str | Path, report: PORComparisonReport
) -> Path:
    """Write radial profiles, POR-normalized ratios, and radial diffs to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    r_centers = report.por_radial_profile.r_centers_mm
    header: list[str] = ["radius_mm"]
    for comp in report.candidates:
        header.extend(
            [
                f"{comp.recipe_name}_mean",
                f"{comp.recipe_name}_norm_to_por",
                f"{comp.recipe_name}_diff",
            ]
        )

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, r_mm in enumerate(r_centers):
            row: list[str] = [f"{float(r_mm):.4f}"]
            for comp in report.candidates:
                row.extend(
                    [
                        f"{float(comp.radial_profile.mean[idx]):.6g}",
                        f"{float(comp.normalized_radial_to_por[idx]):.6g}",
                        f"{float(comp.diff_radial_profile.mean[idx]):.6g}",
                    ]
                )
            writer.writerow(row)
    return path


def _require_etching_result(result: SimulationResult) -> EtchingResult:
    etch_res = result.module_outputs.get("etching")
    if not isinstance(etch_res, EtchingResult):
        raise ValueError("SimulationResult does not contain an EtchingResult under 'etching'")
    return etch_res


def export_etching_radial_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write radially binned Etching Amount statistics to CSV."""
    etch_res = _require_etching_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof = etch_res.radial_etch_amount
    prof_c = result.radial_chemical_freshness
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "radius_mm",
                "etch_amount_mean",
                "etch_amount_std",
                "etch_amount_min",
                "etch_amount_max",
                "chemical_freshness_mean",
                "cell_count",
            ]
        )
        for idx, r_mm in enumerate(prof.r_centers_mm):
            writer.writerow(
                [
                    f"{float(r_mm):.4f}",
                    f"{float(prof.mean[idx]):.6g}",
                    f"{float(prof.std[idx]):.6g}",
                    f"{float(prof.min[idx]):.6g}",
                    f"{float(prof.max[idx]):.6g}",
                    f"{float(prof_c.mean[idx]):.6g}",
                    int(prof.counts[idx]),
                ]
            )
    return path


def render_etching_summary_png(
    filepath: str | Path,
    result: SimulationResult,
    *,
    dpi: int = 150,
) -> Path:
    """Render a 4-panel Etching Amount summary PNG using OO Matplotlib."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    etch_res = _require_etching_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.0, 9.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_mm = m_to_mm(result.grid.wafer_radius_m)
    extent = (-r_mm, r_mm, -r_mm, r_mm)

    ax1 = fig.add_subplot(2, 2, 1)
    e_masked = np.where(result.grid.wafer_mask, etch_res.final_etch_amount, np.nan)
    im = ax1.imshow(e_masked, origin="lower", extent=extent, cmap="plasma", aspect="equal")
    fig.colorbar(im, ax=ax1, label="Etching Amount (a.u.)")
    ax1.set_title(f"{result.recipe_name} — Etching Amount (Mean {etch_res.mean_etch_amount:.3g})")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")

    ax2 = fig.add_subplot(2, 2, 2)
    prof = etch_res.radial_etch_amount
    valid = ~np.isnan(prof.mean)
    r_v = prof.r_centers_mm[valid]
    m_v = prof.mean[valid]
    s_v = prof.std[valid]
    ax2.plot(r_v, m_v, color="#d97706", linewidth=2.0, label="Mean")
    ax2.fill_between(r_v, np.maximum(0.0, m_v - s_v), m_v + s_v, alpha=0.2, color="#d97706")
    ax2.set_title("Radial Etching Profile")
    ax2.set_xlabel("Radius (mm)")
    ax2.set_ylabel("Etching Amount (a.u.)")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(etch_res.time_s, etch_res.mean_etch_history, color="#2563eb", linewidth=2.0)
    ax3.set_title("Cumulative Mean Etching vs Time")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Mean Etching Amount (a.u.)")
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    prof_c = result.radial_chemical_freshness
    valid_c = ~np.isnan(prof_c.mean)
    ax4.plot(prof_c.r_centers_mm[valid_c], prof_c.mean[valid_c], color="#059669", linewidth=2.0)
    ax4.set_title("Final Radial Chemical Freshness")
    ax4.set_xlabel("Radius (mm)")
    ax4.set_ylabel("Chemical Freshness (-)")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    canvas.print_png(str(path))
    return path
