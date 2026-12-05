"""Tests for mass-conserving 2D continuum thin-film solver and Numba kernels."""

from __future__ import annotations

import math
import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties
from eos_sim.core.units import ml_per_min_to_m3_per_s, rpm_to_rad_per_s, um_to_m
from eos_sim.physics.film_solver import ContinuumFilmSolver, FilmSolverState
from eos_sim.physics.radial import build_wafer_grid


class TestMassConservationAndPhysicsInvariants:
    def test_exact_mass_conservation_with_dispense_spinoff_and_evaporation(self) -> None:
        grid = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=80, nozzle_impact_radius_mm=5.0)
        solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=1.0,
        )

        fluid = FluidProperties(
            name="VolatileRinse",
            density_kg_m3=998.0,
            viscosity_mpa_s=1.0,
            surface_tension_mn_m=72.8,
            evaporation_rate_um_s=5.0,
        ).to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(300.0, "ccw")
        nozzle_pos_m = np.array([0.02, 0.01], dtype=np.float64)

        for _ in range(20):
            solver.step(
                dt_s=0.05,
                omega_rad_s=omega,
                fluid_si=fluid,
                flow_rate_m3_s=q_m3_s,
                nozzle_pos_wafer_m=nozzle_pos_m,
            )

        state = solver.state()
        assert isinstance(state, FilmSolverState)
        total_in = solver.initial_volume_m3 + solver.injected_volume_m3
        expected_remaining = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
        rel_err = abs(expected_remaining - solver.remaining_volume_m3) / total_in
        assert rel_err < 1e-6
        assert solver.injected_volume_m3 == pytest.approx(q_m3_s * 1.0, rel=1e-9)
        assert solver.evaporated_volume_m3 > 0.0

    def test_analytical_emslie_bonner_peck_shear_and_velocity(self) -> None:
        grid = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=80, leveling_coeff=1.0)
        h0_m = um_to_m(50.0)
        solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=h0_m,
            initial_freshness=1.0,
        )

        fluid = FluidProperties.diw().to_si()
        omega = rpm_to_rad_per_s(300.0, "ccw")
        solver.update_derived_fields(omega_rad_s=omega, fluid_si=fluid)
        state = solver.state()

        # Interior cells away from boundary step at r = R
        interior = grid.wafer_mask & (grid.r_m > 0.02) & (grid.r_m < 0.13)
        expected_tau = fluid.density_kg_m3 * (omega ** 2) * grid.r_m[interior] * h0_m
        u_mag = np.hypot(state.ux_m_s[interior], state.uy_m_s[interior])
        expected_u = (
            fluid.density_kg_m3 * (omega ** 2) * grid.r_m[interior] * (h0_m ** 2)
        ) / (3.0 * fluid.viscosity_pa_s)

        assert np.allclose(state.tau_w_pa[interior], expected_tau, rtol=1e-4)
        assert np.allclose(u_mag, expected_u, rtol=1e-4)

    def test_chemical_freshness_aging_is_dt_invariant(self) -> None:
        grid = build_wafer_grid(resolution=40, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=40, etching_tau_s=0.3, leveling_coeff=0.0)
        fluid = FluidProperties.diw().to_si()

        solver_1step = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=1.0,
        )
        solver_1step.step(dt_s=0.3, omega_rad_s=0.0, fluid_si=fluid, flow_rate_m3_s=0.0)

        solver_10step = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=1.0,
        )
        for _ in range(10):
            solver_10step.step(dt_s=0.03, omega_rad_s=0.0, fluid_si=fluid, flow_rate_m3_s=0.0)

        expected_c = math.exp(-0.3 / 0.3)
        assert np.allclose(solver_1step.c[grid.wafer_mask], expected_c, atol=1e-9)
        assert np.allclose(solver_10step.c[grid.wafer_mask], expected_c, atol=1e-9)

    def test_zero_flow_safety_and_parallel_determinism(self) -> None:
        # Use resolution >= 120 to directly exercise the parallel prange CFL kernel
        grid = build_wafer_grid(resolution=120, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=120)
        fluid = FluidProperties.ipa().to_si()
        omega = rpm_to_rad_per_s(600.0, "cw")

        results = []
        for _ in range(2):
            solver = ContinuumFilmSolver(
                grid=grid,
                sim_config_si=cfg.to_si(),
                initial_thickness_m=um_to_m(15.0),
                initial_freshness=1.0,
            )
            for _ in range(5):
                solver.step(
                    dt_s=0.05,
                    omega_rad_s=omega,
                    fluid_si=fluid,
                    flow_rate_m3_s=0.0,
                    nozzle_pos_wafer_m=None,
                )
            st = solver.state()
            assert np.all(np.isfinite(st.h_m))
            assert np.all(st.h_m >= 0.0)
            assert np.all(np.isfinite(st.tau_w_pa))
            assert np.all(st.tau_w_pa >= 0.0)
            assert np.all((st.c >= 0.0) & (st.c <= 1.0))
            results.append((st.h_m.copy(), st.tau_w_pa.copy(), solver.spun_off_volume_m3))

        assert np.array_equal(results[0][0], results[1][0])
        assert np.array_equal(results[0][1], results[1][1])
        assert results[0][2] == results[1][2]
