"""Interactive Plotly figure builders for Film Explorer and Spin-Dry diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import plotly.graph_objects as go  # type: ignore[import-untyped]

from eos_sim.core.units import m_to_mm
from eos_sim.physics.radial import RadialProfile, WaferGrid
from eos_sim.physics.runner import FilmKeyframe, TimeSeriesDiagnostics


def build_film_heatmap_figure(
    keyframe: FilmKeyframe,
    grid: WaferGrid,
    *,
    vmax_um: float | None = None,
    nozzle_trail_wafer_mm: Sequence[tuple[float, float]] | None = None,
) -> go.Figure:
    """Build an interactive 2D wafer film thickness heatmap with Dry-out Front & nozzle overlay."""
    z_masked = np.where(grid.wafer_mask, keyframe.film_thickness_um.astype(np.float64), np.nan)
    x_mm = grid.x_1d_mm
    y_mm = grid.y_1d_mm
    r_mm = m_to_mm(grid.wafer_radius_m)

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=x_mm,
            y=y_mm,
            z=z_masked,
            colorscale="Viridis",
            zmin=0.0,
            zmax=vmax_um,
            colorbar={"title": "Thickness (um)"},
            hovertemplate="x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>h: %{z:.2f} um<extra></extra>",
            name="Film Thickness",
        )
    )

    if 0.0 < keyframe.wet_coverage_pct < 100.0:
        wet_z = np.where(grid.wafer_mask, keyframe.wet_mask.astype(np.float64), np.nan)
        fig.add_trace(
            go.Contour(
                x=x_mm,
                y=y_mm,
                z=wet_z,
                contours={"start": 0.5, "end": 0.5, "size": 1.0, "coloring": "none"},
                line={"color": "#ff3b30", "width": 2.5},
                showscale=False,
                hoverinfo="skip",
                name="Dry-out Front",
            )
        )

    # Wafer perimeter circle
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    fig.add_trace(
        go.Scatter(
            x=r_mm * np.cos(theta),
            y=r_mm * np.sin(theta),
            mode="lines",
            line={"color": "rgba(220, 225, 235, 0.7)", "width": 1.5},
            hoverinfo="skip",
            name="Wafer Edge",
        )
    )

    if nozzle_trail_wafer_mm:
        tx = [pt[0] for pt in nozzle_trail_wafer_mm]
        ty = [pt[1] for pt in nozzle_trail_wafer_mm]
        fig.add_trace(
            go.Scatter(
                x=tx,
                y=ty,
                mode="lines",
                line={"color": "rgba(255, 165, 0, 0.6)", "width": 1.5, "dash": "dot"},
                name="Nozzle Trajectory",
            )
        )

    if keyframe.nozzle_pos_wafer_mm is not None:
        nx, ny = keyframe.nozzle_pos_wafer_mm
        fig.add_trace(
            go.Scatter(
                x=[nx],
                y=[ny],
                mode="markers",
                marker={"size": 11, "color": "#ff9500", "line": {"color": "#ffffff", "width": 2}},
                name="Active Nozzle",
                hovertemplate="Nozzle (wafer frame)<br>x: %{x:.1f} mm<br>y: %{y:.1f} mm<extra></extra>",
            )
        )

    fig.update_layout(
        title=(
            f"2D Liquid Film Thickness — t = {keyframe.time_s:.2f} s | "
            f"{keyframe.rpm:.0f} RPM | Wet {keyframe.wet_coverage_pct:.1f}%"
        ),
        xaxis={
            "title": "Wafer X (mm)",
            "range": [-r_mm * 1.05, r_mm * 1.05],
            "constrain": "domain",
        },
        yaxis={
            "title": "Wafer Y (mm)",
            "range": [-r_mm * 1.05, r_mm * 1.05],
            "scaleanchor": "x",
            "scaleratio": 1.0,
        },
        height=540,
        margin={"l": 50, "r": 30, "t": 55, "b": 50},
    )
    return fig


def build_radial_profile_figure(
    profile: RadialProfile,
    *,
    title: str = "1D Radial Film Thickness Profile",
    y_label: str = "Film Thickness (um)",
) -> go.Figure:
    """Build an interactive 1D radial profile plot with +/- 1 sigma shaded band."""
    valid = ~np.isnan(profile.mean)
    r_v = profile.r_centers_mm[valid]
    mean_v = profile.mean[valid]
    std_v = profile.std[valid]
    upper = mean_v + std_v
    lower = np.maximum(0.0, mean_v - std_v)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([r_v, r_v[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(31, 119, 180, 0.18)",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            name="±1 Std Dev",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=r_v,
            y=mean_v,
            mode="lines+markers",
            line={"color": "#1f77b4", "width": 2.5},
            marker={"size": 4},
            name="Radial Mean",
            hovertemplate="r: %{x:.1f} mm<br>mean: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Radius (mm)",
        yaxis_title=y_label,
        height=380,
        margin={"l": 50, "r": 25, "t": 45, "b": 45},
    )
    return fig


def build_spin_dry_timeseries_figure(ts: TimeSeriesDiagnostics) -> go.Figure:
    """Build an interactive time-series plot of Wet Coverage Ratio and Dry-out Front Radius."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.wet_coverage_pct,
            mode="lines",
            line={"color": "#2ca02c", "width": 2.5},
            name="Wet Coverage (%)",
            yaxis="y1",
            hovertemplate="t: %{x:.2f} s<br>Wet: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.dry_out_front_radius_mm,
            mode="lines",
            line={"color": "#d62728", "width": 2.0, "dash": "dash"},
            name="Dry-out Front Radius (mm)",
            yaxis="y2",
            hovertemplate="t: %{x:.2f} s<br>Front r: %{y:.1f} mm<extra></extra>",
        )
    )

    if ts.dry_out_timestamp_s is not None:
        fig.add_vline(
            x=ts.dry_out_timestamp_s,
            line_dash="dot",
            line_color="#666666",
            annotation_text=(
                f"Dry-out: {ts.dry_out_time_s:.2f}s"
                if ts.dry_out_time_s is not None
                else "Dry-out"
            ),
            annotation_position="top right",
        )

    r_max = (
        float(np.nanmax(ts.dry_out_front_radius_mm))
        if ts.dry_out_front_radius_mm.size > 0 and not np.all(np.isnan(ts.dry_out_front_radius_mm))
        else 150.0
    )
    yaxis2_max = max(10.0, r_max * 1.07)

    fig.update_layout(
        title="Spin-Dry Wet Coverage & Dry-out Front Evolution",
        xaxis_title="Time (s)",
        yaxis={"title": "Wet Coverage (%)", "range": [-2.0, 105.0]},
        yaxis2={
            "title": "Dry-out Front Radius (mm)",
            "overlaying": "y",
            "side": "right",
            "range": [0.0, yaxis2_max],
        },
        height=380,
        margin={"l": 50, "r": 55, "t": 45, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig
