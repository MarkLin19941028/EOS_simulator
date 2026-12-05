"""Tests for cell-centered wafer grid and uniform radial profile binning."""

from __future__ import annotations

import math
import numpy as np
import pytest

from eos_sim.core.units import m_to_mm
from eos_sim.physics.radial import (
    RadialProfile,
    WaferGrid,
    build_wafer_grid,
    compute_radial_profile,
)


class TestWaferGrid:
    def test_cell_centered_symmetry_and_area(self) -> None:
        grid = build_wafer_grid(resolution=100, wafer_radius_m=0.15)
        assert isinstance(grid, WaferGrid)
        assert grid.resolution == 100
        assert grid.dx_m == pytest.approx(0.30 / 100.0)
        assert grid.cell_area_m2 == pytest.approx(grid.dx_m ** 2)

        # Cell-centered symmetry around (0, 0)
        assert grid.x_m[0, 0] == pytest.approx(-grid.x_m[0, -1])
        assert grid.y_m[0, 0] == pytest.approx(-grid.y_m[-1, 0])
        assert np.array_equal(grid.wafer_mask, grid.wafer_mask[:, ::-1])
        assert np.array_equal(grid.wafer_mask, grid.wafer_mask[::-1, :])

        # Total wafer area within 1% of pi * R^2
        total_area = grid.n_wafer_cells * grid.cell_area_m2
        exact_area = math.pi * (0.15 ** 2)
        assert abs(total_area - exact_area) / exact_area < 0.01


class TestRadialProfile:
    def test_recovers_linear_radial_profile_without_offset_bias(self) -> None:
        grid = build_wafer_grid(resolution=120, wafer_radius_m=0.15)
        r_mm = grid.r_m * m_to_mm(1.0)
        field = 2.0 + 0.1 * r_mm

        profile = compute_radial_profile(field, grid, interval_mm=5.0, edge_exclusion_mm=0.0)
        assert isinstance(profile, RadialProfile)
        assert profile.r_centers_mm[0] == pytest.approx(2.5)
        assert profile.r_centers_mm[-1] == pytest.approx(147.5)
        assert len(profile.r_centers_mm) == 30

        # Non-empty bins match 2.0 + 0.1 * r_center within half-bin averaging tolerance
        valid = profile.counts > 0
        expected = 2.0 + 0.1 * profile.r_centers_mm[valid]
        assert np.allclose(profile.mean[valid], expected, atol=0.15)

    def test_edge_exclusion_masks_outer_margin(self) -> None:
        grid = build_wafer_grid(resolution=100, wafer_radius_m=0.15)
        field = np.ones((100, 100), dtype=np.float64)

        prof_full = compute_radial_profile(field, grid, interval_mm=3.0, edge_exclusion_mm=0.0)
        prof_excl = compute_radial_profile(field, grid, interval_mm=3.0, edge_exclusion_mm=3.0)

        assert prof_full.r_centers_mm[-1] == pytest.approx(148.5)
        assert prof_excl.r_centers_mm[-1] == pytest.approx(145.5)
        assert int(np.sum(prof_excl.counts)) < int(np.sum(prof_full.counts))
        assert np.all(prof_excl.r_centers_mm < 147.0)
