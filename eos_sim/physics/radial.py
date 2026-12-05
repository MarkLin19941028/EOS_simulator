"""Cell-centered wafer grid construction and uniform radial profile binning."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.units import m_to_mm, mm_to_m


@dataclass(frozen=True)
class WaferGrid:
    """Uniform cell-centered Cartesian grid in the rotating wafer frame (SI meters)."""

    resolution: int
    dx_m: float
    cell_area_m2: float
    wafer_radius_m: float
    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    r_m: NDArray[np.float64]
    wafer_mask: NDArray[np.bool_]
    n_wafer_cells: int

    @property
    def x_1d_mm(self) -> NDArray[np.float64]:
        """1D cell-centered X coordinates along wafer width in mm."""
        return self.x_m[0, :] * m_to_mm(1.0)

    @property
    def y_1d_mm(self) -> NDArray[np.float64]:
        """1D cell-centered Y coordinates along wafer height in mm."""
        return self.y_m[:, 0] * m_to_mm(1.0)


@dataclass(frozen=True)
class RadialProfile:
    """Radially binned summary statistics (radii in engineering mm)."""

    r_centers_mm: NDArray[np.float64]
    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    min: NDArray[np.float64]
    max: NDArray[np.float64]
    counts: NDArray[np.int64]


def build_wafer_grid(resolution: int, wafer_radius_m: float = 0.15) -> WaferGrid:
    """Build a symmetric cell-centered Cartesian grid covering [-R, R]^2 in meters."""
    if resolution <= 0:
        raise ValueError(f"resolution must be > 0, got {resolution}")
    if wafer_radius_m <= 0.0:
        raise ValueError(f"wafer_radius_m must be > 0, got {wafer_radius_m}")

    dx_m = (2.0 * float(wafer_radius_m)) / float(resolution)
    coords_1d = -float(wafer_radius_m) + (np.arange(resolution, dtype=np.float64) + 0.5) * dx_m
    x_m, y_m = np.meshgrid(coords_1d, coords_1d, indexing="xy")
    r_m = np.hypot(x_m, y_m)
    wafer_mask = r_m <= float(wafer_radius_m)
    n_wafer_cells = int(np.count_nonzero(wafer_mask))

    return WaferGrid(
        resolution=int(resolution),
        dx_m=dx_m,
        cell_area_m2=dx_m * dx_m,
        wafer_radius_m=float(wafer_radius_m),
        x_m=x_m,
        y_m=y_m,
        r_m=r_m,
        wafer_mask=wafer_mask,
        n_wafer_cells=n_wafer_cells,
    )


def compute_radial_profile(
    field_2d: NDArray[np.float64],
    grid: WaferGrid,
    interval_mm: float = 2.0,
    edge_exclusion_mm: float = 0.0,
) -> RadialProfile:
    """Compute uniform radial-bin statistics of a 2D field inside the valid wafer radius."""
    if field_2d.shape != (grid.resolution, grid.resolution):
        raise ValueError(
            f"field_2d shape {field_2d.shape} does not match grid {(grid.resolution, grid.resolution)}"
        )
    if interval_mm <= 0.0:
        raise ValueError(f"interval_mm must be > 0, got {interval_mm}")
    if edge_exclusion_mm < 0.0:
        raise ValueError(f"edge_exclusion_mm must be >= 0, got {edge_exclusion_mm}")

    valid_radius_m = max(0.0, grid.wafer_radius_m - mm_to_m(edge_exclusion_mm))
    valid_radius_mm = m_to_mm(valid_radius_m)
    n_bins = max(1, int(math.ceil(valid_radius_mm / float(interval_mm) - 1e-9)))

    r_centers_mm = (np.arange(n_bins, dtype=np.float64) + 0.5) * float(interval_mm)
    means = np.full(n_bins, np.nan, dtype=np.float64)
    stds = np.full(n_bins, np.nan, dtype=np.float64)
    mins = np.full(n_bins, np.nan, dtype=np.float64)
    maxs = np.full(n_bins, np.nan, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    valid_mask = grid.wafer_mask & (grid.r_m <= valid_radius_m + 1e-12)
    r_valid_mm = grid.r_m[valid_mask] * m_to_mm(1.0)
    vals_valid = field_2d[valid_mask]

    bin_idx = np.floor(r_valid_mm / float(interval_mm)).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    for b in range(n_bins):
        mask_b = bin_idx == b
        cnt = int(np.count_nonzero(mask_b))
        counts[b] = cnt
        if cnt > 0:
            slice_b = vals_valid[mask_b]
            means[b] = float(np.mean(slice_b))
            stds[b] = float(np.std(slice_b))
            mins[b] = float(np.min(slice_b))
            maxs[b] = float(np.max(slice_b))

    return RadialProfile(
        r_centers_mm=r_centers_mm,
        mean=means,
        std=stds,
        min=mins,
        max=maxs,
        counts=counts,
    )
