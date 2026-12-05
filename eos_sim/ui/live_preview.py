"""HTML5 Canvas 60 FPS live recipe simulation & Moving Pattern preview."""

from __future__ import annotations

import json
from typing import Any

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import ArmState, build_kinematics_timeline
from eos_sim.core.models import MachineConfig, Recipe


def build_live_preview_payload(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    fps: float = 30.0,
    max_frames: int = 1800,
) -> dict[str, Any]:
    """Sample analytical kinematics timeline into a compact JSON-serializable payload."""
    timeline = build_kinematics_timeline(recipe, machine, sim_config)
    total_dur = max(0.0, float(timeline.total_duration_s))

    running_intervals: dict[int, tuple[float, float, float]] = {}
    for iv in timeline.intervals:
        if iv.state == ArmState.RUNNING_PROCESS:
            running_intervals[iv.process_index] = (iv.t_start_s, iv.t_end_s, iv.duration_s)

    if total_dur <= 0.0:
        times = [0.0]
    else:
        dt = max(1.0 / max(1.0, float(fps)), total_dur / max(1, int(max_frames)))
        times = []
        t_cur = 0.0
        while t_cur < total_dur - 1e-9:
            times.append(t_cur)
            t_cur += dt
        times.append(total_dur)

    f_t: list[float] = []
    f_proc: list[int] = []
    f_state: list[str] = []
    f_step: list[str] = []
    f_pt: list[float] = []
    f_pd: list[float] = []
    f_rpm: list[float] = []
    f_ang: list[float] = []
    f_arm: list[int] = []
    f_spray: list[int] = []
    f_flow: list[float] = []
    f_evap: list[float] = []
    f_cx: list[float | None] = []
    f_cy: list[float | None] = []
    f_wx: list[float | None] = []
    f_wy: list[float | None] = []

    for t in times:
        st = timeline.sample(t)
        proc_dur = (
            float(recipe.processes[st.process_index].total_duration_s)
            if 0 <= st.process_index < len(recipe.processes)
            else 0.0
        )
        if st.state == ArmState.RUNNING_PROCESS and st.process_index in running_intervals:
            t0, _, _ = running_intervals[st.process_index]
            proc_elapsed = max(0.0, min(proc_dur, t - t0))
        else:
            proc_elapsed = 0.0

        f_t.append(round(float(t), 3))
        f_proc.append(int(st.process_index) + 1)
        f_state.append(st.state.value)
        f_step.append(st.step_label or "")
        f_pt.append(round(float(proc_elapsed), 3))
        f_pd.append(round(float(proc_dur), 3))
        f_rpm.append(round(float(st.rpm), 2))
        f_ang.append(round(float(st.wafer_angle_rad), 4))
        f_arm.append(int(st.active_arm_id))
        f_spray.append(1 if st.is_spraying else 0)
        f_flow.append(round(float(st.flow_rate_ml_min), 1))
        f_evap.append(
            round(float(st.fluid.evaporation_rate_um_s), 3) if st.fluid is not None else 0.0
        )

        if st.nozzle_pos_chamber_mm is not None:
            f_cx.append(round(float(st.nozzle_pos_chamber_mm[0]), 2))
            f_cy.append(round(float(st.nozzle_pos_chamber_mm[1]), 2))
        else:
            f_cx.append(None)
            f_cy.append(None)

        if st.nozzle_pos_wafer_mm is not None:
            f_wx.append(round(float(st.nozzle_pos_wafer_mm[0]), 2))
            f_wy.append(round(float(st.nozzle_pos_wafer_mm[1]), 2))
        else:
            f_wx.append(None)
            f_wy.append(None)

    return {
        "recipe_name": recipe.name,
        "spin_dir": recipe.spin_dir,
        "total_duration_s": round(total_dur, 4),
        "wafer": {
            "radius_mm": float(machine.wafer.radius_mm),
            "notch_depth_mm": float(machine.wafer.notch_depth_mm),
            "notch_half_width_mm": float(machine.wafer.notch_half_width_mm),
        },
        "arms": [
            {
                "arm_id": arm.arm_id,
                "pivot_mm": [round(float(arm.pivot_mm[0]), 2), round(float(arm.pivot_mm[1]), 2)],
                "home_mm": [round(float(arm.home_mm[0]), 2), round(float(arm.home_mm[1]), 2)],
            }
            for _, arm in sorted(machine.arms.items())
        ],
        "frames": {
            "t": f_t,
            "proc": f_proc,
            "state": f_state,
            "step": f_step,
            "pt": f_pt,
            "pd": f_pd,
            "rpm": f_rpm,
            "ang": f_ang,
            "arm": f_arm,
            "spray": f_spray,
            "flow": f_flow,
            "evap": f_evap,
            "cx": f_cx,
            "cy": f_cy,
            "wx": f_wx,
            "wy": f_wy,
        },
    }


def render_live_preview_html(
    payload: dict[str, Any],
    *,
    canvas_height_px: int = 410,
) -> str:
    """Render a self-contained 60 FPS HTML5 Canvas widget for chamber simulation and Moving Pattern."""
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    n_frames = len(payload.get("frames", {}).get("t", []))
    max_idx = max(0, n_frames - 1)
    total_dur = float(payload.get("total_duration_s", 0.0))
    height_px = max(240, int(canvas_height_px))

    # Avoid double-brace escaping issues by substituting explicit placeholder tokens.
    template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: transparent;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden;
  }
  .wrap {
    display: flex;
    flex-direction: column;
    gap: 8px;
    width: 100%;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    background: #14171c;
    border: 1px solid #2a303a;
    border-radius: 8px;
  }
  .btn {
    background: #232832;
    color: #e6edf3;
    border: 1px solid #3a4250;
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    user-select: none;
  }
  .btn:hover { background: #2f3644; border-color: #4ce8ff; }
  .btn-primary {
    background: #175d73;
    border-color: #4ce8ff;
    color: #ffffff;
  }
  .btn-primary:hover { background: #1e7894; }
  .seg-group {
    display: inline-flex;
    align-items: center;
  }
  .seg-group .btn {
    border-radius: 0;
    margin-left: -1px;
  }
  .seg-group .btn:first-child {
    border-top-left-radius: 6px;
    border-bottom-left-radius: 6px;
    margin-left: 0;
  }
  .seg-group .btn:last-child {
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
  }
  .speed-lbl {
    min-width: 50px;
    text-align: center;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    color: #4ce8ff;
    font-weight: 600;
  }
  .scrubber-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    flex: 1 1 220px;
    min-width: 180px;
  }
  input[type="range"] {
    flex: 1;
    accent-color: #4ce8ff;
    cursor: pointer;
  }
  .time-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: #c5ced8;
    min-width: 108px;
    text-align: right;
  }
  .canvases {
    display: flex;
    gap: 12px;
    width: 100%;
  }
  .panel {
    flex: 1 1 0;
    min-width: 0;
    background: #050608;
    border: 1px solid #2a303a;
    border-radius: 8px;
    overflow: hidden;
    position: relative;
  }
  .panel-title {
    position: absolute;
    top: 7px;
    right: 10px;
    font-size: 11px;
    font-weight: 600;
    color: #9aa6b4;
    background: rgba(5, 6, 8, 0.72);
    padding: 2px 6px;
    border-radius: 4px;
    pointer-events: none;
  }
  canvas {
    display: block;
    width: 100%;
    height: __CANVAS_HEIGHT__px;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="toolbar">
    <button id="btnPlay" class="btn btn-primary" type="button">Play</button>
    <button id="btnReset" class="btn" type="button">Reset</button>
    <div class="seg-group" role="group" aria-label="Fluid Display Mode">
      <button id="btnModeSpray" class="btn btn-primary" type="button">Show Spray</button>
      <button id="btnModeFilm" class="btn" type="button">Show Thickness</button>
      <button id="btnModeOff" class="btn" type="button">Off</button>
    </div>
    <button id="btnSlower" class="btn" type="button">&lt;&lt;</button>
    <span id="speedLbl" class="speed-lbl">1x</span>
    <button id="btnFaster" class="btn" type="button">&gt;&gt;</button>
    <div class="scrubber-wrap">
      <input id="scrubber" type="range" min="0" max="__MAX_IDX__" value="0" step="1" />
      <span id="timeReadout" class="time-readout">0.00s / __TOTAL_DUR__s</span>
    </div>
  </div>
  <div class="canvases">
    <div class="panel">
      <div class="panel-title">Live Recipe Simulation (Lab Frame)</div>
      <canvas id="chamberCanvas"></canvas>
    </div>
    <div class="panel">
      <div class="panel-title">Live Moving Pattern (Wafer Frame)</div>
      <canvas id="patternCanvas"></canvas>
    </div>
  </div>
</div>

<script>
(function() {
  const DATA = __PAYLOAD_JSON__;
  const F = DATA.frames || {};
  const times = F.t || [0];
  const N = times.length;
  const totalDur = Math.max(0, Number(DATA.total_duration_s || 0));
  const wafer = DATA.wafer || { radius_mm: 150, notch_depth_mm: 15, notch_half_width_mm: 7.5 };
  const arms = DATA.arms || [];
  const spinSign = (DATA.spin_dir === "cw") ? -1 : 1;

  const SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0];
  let speedIdx = 2;
  let playing = false;
  let viewMode = "spray"; // "spray" | "thickness" | "off"
  let curTime = 0;
  let curIdx = 0;
  let lastRafTs = null;
  let particles = [];
  let sprayAcc = 0;

  const btnPlay = document.getElementById("btnPlay");
  const btnReset = document.getElementById("btnReset");
  const btnModeSpray = document.getElementById("btnModeSpray");
  const btnModeFilm = document.getElementById("btnModeFilm");
  const btnModeOff = document.getElementById("btnModeOff");
  const btnSlower = document.getElementById("btnSlower");
  const btnFaster = document.getElementById("btnFaster");
  const speedLbl = document.getElementById("speedLbl");
  const scrubber = document.getElementById("scrubber");
  const timeReadout = document.getElementById("timeReadout");
  const chamberCanvas = document.getElementById("chamberCanvas");
  const patternCanvas = document.getElementById("patternCanvas");
  const ctxC = chamberCanvas.getContext("2d");
  const ctxP = patternCanvas.getContext("2d");

  // 64x64 wafer-frame thin-film grid for fast real-time "Show Thickness" preview
  const GN = 64;
  const rWaferMm = Number(wafer.radius_mm || 150);
  const dxMm = (2 * rWaferMm) / GN;
  const filmH = new Float32Array(GN * GN);
  const filmTmp = new Float32Array(GN * GN);
  const filmMask = new Uint8Array(GN * GN);
  const filmR = new Float32Array(GN * GN);
  const filmUx = new Float32Array(GN * GN);
  const filmUy = new Float32Array(GN * GN);
  for (let j = 0; j < GN; j++) {
    const wy = rWaferMm - ((j + 0.5) / GN) * (2 * rWaferMm);
    for (let i = 0; i < GN; i++) {
      const wx = -rWaferMm + ((i + 0.5) / GN) * (2 * rWaferMm);
      const cell = j * GN + i;
      const r = Math.hypot(wx, wy);
      filmR[cell] = r;
      if (r <= rWaferMm) {
        filmMask[cell] = 1;
        if (r > 1e-3) {
          filmUx[cell] = wx / r;
          filmUy[cell] = wy / r;
        }
      }
    }
  }
  const filmCanvas = document.createElement("canvas");
  filmCanvas.width = GN;
  filmCanvas.height = GN;
  const filmCtx = filmCanvas.getContext("2d");
  const filmImg = filmCtx.createImageData(GN, GN);

  const VIRIDIS_STOPS = [
    [68, 1, 84],
    [72, 40, 120],
    [62, 74, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [109, 205, 89],
    [180, 222, 44],
    [253, 231, 37]
  ];
  const VIRIDIS_LUT = new Uint8Array(256 * 3);
  for (let k = 0; k < 256; k++) {
    const pos = (k / 255) * (VIRIDIS_STOPS.length - 1);
    const lo = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(pos));
    const f = pos - lo;
    const c0 = VIRIDIS_STOPS[lo];
    const c1 = VIRIDIS_STOPS[lo + 1];
    VIRIDIS_LUT[k * 3] = Math.round(c0[0] + (c1[0] - c0[0]) * f);
    VIRIDIS_LUT[k * 3 + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * f);
    VIRIDIS_LUT[k * 3 + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * f);
  }

  // Precompute angularly sub-stepped wafer-frame trajectory so high-RPM arcs stay smooth
  const patX = [];
  const patY = [];
  const patBreak = [];
  const framePatEnd = new Array(N).fill(0);
  for (let i = 0; i < N; i++) {
    const spr = Number(F.spray[i] || 0) === 1;
    const cx = F.cx[i];
    const cy = F.cy[i];
    if (spr && cx !== null && cy !== null) {
      const cont = (
        i > 0 &&
        Number(F.spray[i - 1] || 0) === 1 &&
        Number(F.proc[i] || 0) === Number(F.proc[i - 1] || 0) &&
        F.cx[i - 1] !== null &&
        F.cy[i - 1] !== null
      );
      if (cont) {
        const a0 = Number(F.ang[i - 1] || 0);
        const a1 = Number(F.ang[i] || 0);
        const cx0 = Number(F.cx[i - 1]);
        const cy0 = Number(F.cy[i - 1]);
        const cx1 = Number(cx);
        const cy1 = Number(cy);
        const dAng = Math.abs(a1 - a0);
        const subSteps = Math.max(1, Math.min(64, Math.ceil(dAng / 0.08)));
        for (let k = 1; k <= subSteps; k++) {
          const u = k / subSteps;
          const cxi = cx0 + (cx1 - cx0) * u;
          const cyi = cy0 + (cy1 - cy0) * u;
          const ai = a0 + (a1 - a0) * u;
          const cosA = Math.cos(ai);
          const sinA = Math.sin(ai);
          patX.push(cxi * cosA + cyi * sinA);
          patY.push(-cxi * sinA + cyi * cosA);
          patBreak.push(0);
        }
      } else {
        const a0 = Number(F.ang[i] || 0);
        const cx0 = Number(cx);
        const cy0 = Number(cy);
        const cosA = Math.cos(a0);
        const sinA = Math.sin(a0);
        patX.push(cx0 * cosA + cy0 * sinA);
        patY.push(-cx0 * sinA + cy0 * cosA);
        patBreak.push(1);
      }
    }
    framePatEnd[i] = patX.length;
  }

  function syncCanvasSize(canvas) {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.round(rect.width * dpr));
    const h = Math.max(100, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h, dpr };
  }

  function makeViewport(w, h, xmin, xmax, ymin, ymax, padPx) {
    const uw = Math.max(1, w - 2 * padPx);
    const uh = Math.max(1, h - 2 * padPx);
    const scale = Math.min(uw / (xmax - xmin), uh / (ymax - ymin));
    const cxWorld = 0.5 * (xmin + xmax);
    const cyWorld = 0.5 * (ymin + ymax);
    const cxPx = 0.5 * w;
    const cyPx = 0.5 * h;
    return {
      scale,
      toX(x) { return cxPx + (x - cxWorld) * scale; },
      toY(y) { return cyPx - (y - cyWorld) * scale; }
    };
  }

  function timeToIndex(t) {
    if (N <= 1) return 0;
    if (t <= times[0]) return 0;
    if (t >= times[N - 1]) return N - 1;
    let lo = 0, hi = N - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (times[mid] <= t) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function sampleAtTime(t) {
    if (N <= 0) {
      return {
        t: 0, proc: 1, state: "", step: "", pt: 0, pd: 0,
        rpm: 0, ang: 0, arm: 0, spray: 0, flow: 0, evap: 0,
        cx: null, cy: null, wx: null, wy: null
      };
    }
    const tClamped = Math.max(times[0], Math.min(times[N - 1], t));
    const i0 = timeToIndex(tClamped);
    const i1 = Math.min(N - 1, i0 + 1);
    const dtFrame = times[i1] - times[i0];
    const u = (i1 > i0 && dtFrame > 1e-9) ? Math.max(0, Math.min(1, (tClamped - times[i0]) / dtFrame)) : 0;
    const sameProc = (F.proc[i0] === F.proc[i1]);

    const ang0 = Number(F.ang[i0] || 0);
    const ang1 = Number(F.ang[i1] || 0);
    const ang = sameProc ? (ang0 + (ang1 - ang0) * u) : ang0;

    const rpm0 = Number(F.rpm[i0] || 0);
    const rpm1 = Number(F.rpm[i1] || 0);
    const rpm = sameProc ? (rpm0 + (rpm1 - rpm0) * u) : rpm0;

    const flow0 = Number((F.flow && F.flow[i0]) || 0);
    const flow1 = Number((F.flow && F.flow[i1]) || 0);
    const flow = sameProc ? (flow0 + (flow1 - flow0) * u) : flow0;

    const evap0 = Number((F.evap && F.evap[i0]) || 0);
    const evap1 = Number((F.evap && F.evap[i1]) || 0);
    const evap = sameProc ? (evap0 + (evap1 - evap0) * u) : evap0;

    const pt0 = Number(F.pt[i0] || 0);
    const pt1 = Number(F.pt[i1] || 0);
    const pt = (sameProc && F.state[i0] === F.state[i1]) ? (pt0 + (pt1 - pt0) * u) : pt0;

    let cx = F.cx[i0] !== null ? Number(F.cx[i0]) : null;
    let cy = F.cy[i0] !== null ? Number(F.cy[i0]) : null;
    if (
      sameProc &&
      F.arm[i0] === F.arm[i1] &&
      F.cx[i0] !== null && F.cy[i0] !== null &&
      F.cx[i1] !== null && F.cy[i1] !== null
    ) {
      cx = Number(F.cx[i0]) + (Number(F.cx[i1]) - Number(F.cx[i0])) * u;
      cy = Number(F.cy[i0]) + (Number(F.cy[i1]) - Number(F.cy[i0])) * u;
    }

    let wx = null;
    let wy = null;
    if (cx !== null && cy !== null) {
      const cA = Math.cos(ang);
      const sA = Math.sin(ang);
      wx = cx * cA + cy * sA;
      wy = -cx * sA + cy * cA;
    }

    return {
      t: tClamped,
      proc: Number(F.proc[i0] || 1),
      state: String(F.state[i0] || ""),
      step: String(F.step[i0] || ""),
      pt,
      pd: Number(F.pd[i0] || 0),
      rpm,
      ang,
      arm: Number(F.arm[i0] || 0),
      spray: Number(F.spray[i0] || 0),
      flow,
      evap,
      cx,
      cy,
      wx,
      wy
    };
  }

  function stepFilmSingle(dt, s) {
    if (dt <= 0) return;
    // Deposit Gaussian nozzle source in wafer frame
    if (s.spray === 1 && s.wx !== null && s.wy !== null) {
      const sigma = 1.55 * dxMm;
      const invTwoSig2 = 1.0 / (2.0 * sigma * sigma);
      const flowFactor = Math.max(0.25, (s.flow || 1000) / 1000.0);
      const amp = 140.0 * flowFactor * dt;
      const rCut = 3.0 * sigma;
      const iMin = Math.max(0, Math.floor((s.wx - rCut + rWaferMm) / dxMm));
      const iMax = Math.min(GN - 1, Math.ceil((s.wx + rCut + rWaferMm) / dxMm));
      const jMin = Math.max(0, Math.floor((rWaferMm - (s.wy + rCut)) / dxMm));
      const jMax = Math.min(GN - 1, Math.ceil((rWaferMm - (s.wy - rCut)) / dxMm));
      for (let j = jMin; j <= jMax; j++) {
        const wy = rWaferMm - ((j + 0.5) / GN) * (2 * rWaferMm);
        const dy = wy - s.wy;
        for (let i = iMin; i <= iMax; i++) {
          const cell = j * GN + i;
          if (!filmMask[cell]) continue;
          const wx = -rWaferMm + ((i + 0.5) / GN) * (2 * rWaferMm);
          const dx = wx - s.wx;
          const d2 = dx * dx + dy * dy;
          if (d2 <= rCut * rCut) {
            filmH[cell] += amp * Math.exp(-d2 * invTwoSig2);
          }
        }
      }
    }

    // Centrifugal radial advection + capillary smoothing + evaporation
    const omega = Math.abs(s.rpm) * 2 * Math.PI / 60;
    const spinScale = (omega * omega) * 0.00024 * (dt / dxMm) * 60;
    const evapLoss = Math.max(0, s.evap || 0) * dt;

    for (let j = 0; j < GN; j++) {
      for (let i = 0; i < GN; i++) {
        const cell = j * GN + i;
        if (!filmMask[cell]) {
          filmTmp[cell] = 0;
          continue;
        }
        const h = filmH[cell];
        const hL = (i > 0 && filmMask[cell - 1]) ? filmH[cell - 1] : 0;
        const hR = (i < GN - 1 && filmMask[cell + 1]) ? filmH[cell + 1] : 0;
        const hU = (j > 0 && filmMask[cell - GN]) ? filmH[cell - GN] : 0;
        const hD = (j < GN - 1 && filmMask[cell + GN]) ? filmH[cell + GN] : 0;

        // Smooth capillary diffusion
        let hNext = h + 0.06 * (hL + hR + hU + hD - 4 * h);

        // Outward centrifugal flux balance (bounded CFL <= 0.4)
        const rNorm = filmR[cell] / rWaferMm;
        const mob = (h * h) / (100.0 + h * h);
        const cOut = Math.min(0.4, spinScale * rNorm * mob);
        const ux = filmUx[cell];
        const uy = filmUy[cell];
        const outFrac = cOut * (Math.abs(ux) + Math.abs(uy));

        let inFlux = 0;
        if (ux >= 0 && i > 0 && filmMask[cell - 1]) {
          const cN = Math.min(0.4, spinScale * (filmR[cell - 1] / rWaferMm) * ((hL * hL) / (100.0 + hL * hL)));
          inFlux += cN * Math.max(0, filmUx[cell - 1]) * hL;
        } else if (ux < 0 && i < GN - 1 && filmMask[cell + 1]) {
          const cN = Math.min(0.4, spinScale * (filmR[cell + 1] / rWaferMm) * ((hR * hR) / (100.0 + hR * hR)));
          inFlux += cN * Math.max(0, -filmUx[cell + 1]) * hR;
        }
        // Note: row j decreases upward (wy increases upward), so uy > 0 flows toward j - 1
        if (uy >= 0 && j < GN - 1 && filmMask[cell + GN]) {
          const cN = Math.min(0.4, spinScale * (filmR[cell + GN] / rWaferMm) * ((hD * hD) / (100.0 + hD * hD)));
          inFlux += cN * Math.max(0, filmUy[cell + GN]) * hD;
        } else if (uy < 0 && j > 0 && filmMask[cell - GN]) {
          const cN = Math.min(0.4, spinScale * (filmR[cell - GN] / rWaferMm) * ((hU * hU) / (100.0 + hU * hU)));
          inFlux += cN * Math.max(0, -filmUy[cell - GN]) * hU;
        }

        hNext = hNext - Math.min(0.85, outFrac) * h + inFlux - evapLoss;
        filmTmp[cell] = hNext > 1e-4 ? Math.min(120.0, hNext) : 0;
      }
    }
    filmH.set(filmTmp);
  }

  function stepFilm(tPrev, tNow) {
    const dtTotal = Math.max(0, tNow - tPrev);
    if (dtTotal <= 0) return;
    const nSub = Math.min(8, Math.max(1, Math.ceil(dtTotal / 0.025)));
    const subDt = dtTotal / nSub;
    for (let k = 0; k < nSub; k++) {
      stepFilmSingle(subDt, sampleAtTime(tPrev + (k + 0.5) * subDt));
    }
  }

  function rebuildFilmToTime(tTarget) {
    filmH.fill(0);
    if (tTarget <= 0) return;
    const steps = Math.min(140, Math.max(1, Math.ceil(tTarget / 0.08)));
    const dtStep = tTarget / steps;
    for (let k = 0; k < steps; k++) {
      stepFilmSingle(dtStep, sampleAtTime((k + 0.5) * dtStep));
    }
  }

  function drawNotch(ctx, vp, radiusMm, depthMm, halfW, angleRad) {
    const c = Math.cos(angleRad);
    const s = Math.sin(angleRad);
    const pts = [
      [radiusMm, 0],
      [radiusMm - depthMm, halfW],
      [radiusMm - depthMm, -halfW]
    ];
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const xw = pts[i][0] * c - pts[i][1] * s;
      const yw = pts[i][0] * s + pts[i][1] * c;
      const px = vp.toX(xw);
      const py = vp.toY(yw);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = "#4ce8ff";
    ctx.lineWidth = Math.max(1.3, vp.scale * 1.4);
    ctx.stroke();
  }

  function drawChamberFrame(idx, tOverride) {
    const { w, h, dpr } = syncCanvasSize(chamberCanvas);
    ctxC.clearRect(0, 0, w, h);
    ctxC.fillStyle = "#050608";
    ctxC.fillRect(0, 0, w, h);

    const s = sampleAtTime(tOverride !== undefined ? tOverride : Number(times[idx] || 0));
    const vp = makeViewport(w, h, -350, 350, -280, 240, 14 * dpr);
    const rMm = Number(wafer.radius_mm || 150);
    const ang = s.ang;

    // Subtle coordinate grid / ticks
    ctxC.strokeStyle = "rgba(120, 135, 155, 0.16)";
    ctxC.lineWidth = 1;
    ctxC.fillStyle = "rgba(160, 175, 195, 0.45)";
    ctxC.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    for (let gx = -300; gx <= 300; gx += 100) {
      const px = vp.toX(gx);
      ctxC.beginPath();
      ctxC.moveTo(px, vp.toY(-270));
      ctxC.lineTo(px, vp.toY(230));
      ctxC.stroke();
      ctxC.fillText(String(gx), px - 10 * dpr, vp.toY(-275) + 9 * dpr);
    }
    for (let gy = -200; gy <= 200; gy += 100) {
      const py = vp.toY(gy);
      ctxC.beginPath();
      ctxC.moveTo(vp.toX(-340), py);
      ctxC.lineTo(vp.toX(340), py);
      ctxC.stroke();
      ctxC.fillText(String(gy), vp.toX(-345), py + 3 * dpr);
    }

    // Wafer disc
    const ox = vp.toX(0);
    const oy = vp.toY(0);
    const rPx = rMm * vp.scale;
    ctxC.beginPath();
    ctxC.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctxC.fillStyle = "#23252a";
    ctxC.fill();

    // Real-time 2D liquid film thickness overlay when viewMode === "thickness"
    if (viewMode === "thickness") {
      const pxData = filmImg.data;
      const vmax = 35.0;
      for (let cell = 0; cell < GN * GN; cell++) {
        const off = cell * 4;
        const val = filmH[cell];
        if (!filmMask[cell] || val < 0.15) {
          pxData[off + 3] = 0;
        } else {
          const lutIdx = Math.min(255, Math.max(0, Math.round((val / vmax) * 255))) * 3;
          pxData[off] = VIRIDIS_LUT[lutIdx];
          pxData[off + 1] = VIRIDIS_LUT[lutIdx + 1];
          pxData[off + 2] = VIRIDIS_LUT[lutIdx + 2];
          pxData[off + 3] = 232;
        }
      }
      filmCtx.putImageData(filmImg, 0, 0);
      ctxC.save();
      ctxC.beginPath();
      ctxC.arc(ox, oy, rPx, 0, 2 * Math.PI);
      ctxC.clip();
      ctxC.translate(ox, oy);
      ctxC.rotate(-ang);
      ctxC.imageSmoothingEnabled = true;
      ctxC.drawImage(filmCanvas, -rPx, -rPx, 2 * rPx, 2 * rPx);
      ctxC.restore();
    }

    ctxC.beginPath();
    ctxC.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctxC.strokeStyle = "#4ce8ff";
    ctxC.lineWidth = 2.0 * dpr;
    ctxC.stroke();

    // Wafer center dot
    ctxC.beginPath();
    ctxC.arc(ox, oy, 3.2 * dpr, 0, 2 * Math.PI);
    ctxC.fillStyle = "#4ce8ff";
    ctxC.fill();

    // Rotating Notch triangle
    drawNotch(
      ctxC,
      vp,
      rMm,
      Number(wafer.notch_depth_mm || 15),
      Number(wafer.notch_half_width_mm || 7.5),
      ang
    );

    // Smooth RPM-invariant spray droplets when viewMode === "spray"
    if (viewMode === "spray" && particles.length > 0) {
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const alpha = Math.max(0.08, Math.min(0.68, p.life));
        ctxC.beginPath();
        ctxC.arc(vp.toX(p.x), vp.toY(p.y), 3.4 * dpr, 0, 2 * Math.PI);
        ctxC.fillStyle = `rgba(120, 195, 255, ${alpha.toFixed(2)})`;
        ctxC.fill();
      }
    }

    // All 3 Dispense Arms
    const activeArm = s.arm;
    const isSpraying = (s.spray === 1);
    const cxVal = s.cx;
    const cyVal = s.cy;

    for (let i = 0; i < arms.length; i++) {
      const a = arms[i];
      const isAct = (a.arm_id === activeArm) && (cxVal !== null) && (cyVal !== null);
      const tipX = isAct ? Number(cxVal) : Number(a.home_mm[0]);
      const tipY = isAct ? Number(cyVal) : Number(a.home_mm[1]);

      ctxC.beginPath();
      ctxC.moveTo(vp.toX(a.pivot_mm[0]), vp.toY(a.pivot_mm[1]));
      ctxC.lineTo(vp.toX(tipX), vp.toY(tipY));
      ctxC.strokeStyle = isAct ? "#9499a3" : "#6c717a";
      ctxC.lineWidth = 4.6 * dpr;
      ctxC.lineCap = "round";
      ctxC.stroke();

      ctxC.beginPath();
      ctxC.arc(vp.toX(tipX), vp.toY(tipY), (isAct ? 7.5 : 6.0) * dpr, 0, 2 * Math.PI);
      if (isAct && isSpraying) {
        ctxC.fillStyle = "#ffe600";
      } else if (isAct) {
        ctxC.fillStyle = "#ffaa00";
      } else {
        ctxC.fillStyle = "#80848c";
      }
      ctxC.fill();
    }

    // 6-line v1-style monospace HUD
    const lines = [
      `Time: ${s.t.toFixed(2)}s`,
      `Process: ${s.proc}`,
      `State: ${s.state}`,
      `Step: ${s.step || "-"}`,
      `Process Time: ${s.pt.toFixed(2)}s / ${s.pd.toFixed(2)}s`,
      `RPM: ${Math.round(s.rpm)}`
    ];
    const fontSize = Math.round(12 * dpr);
    ctxC.font = `${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxC.fillStyle = "#eef4fa";
    for (let li = 0; li < lines.length; li++) {
      ctxC.fillText(lines[li], 12 * dpr, (20 + li * 16) * dpr);
    }
  }

  function drawTrajectory(ctx, vp, maxFrameIdx, strokeStyle, lineWidthPx) {
    const endPt = framePatEnd[maxFrameIdx] || 0;
    if (endPt <= 0) return;
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidthPx;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    ctx.beginPath();
    for (let p = 0; p < endPt; p++) {
      const px = vp.toX(patX[p]);
      const py = vp.toY(patY[p]);
      if (patBreak[p] === 1 || p === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }

  function drawPatternFrame(idx) {
    const { w, h, dpr } = syncCanvasSize(patternCanvas);
    ctxP.clearRect(0, 0, w, h);
    ctxP.fillStyle = "#050608";
    ctxP.fillRect(0, 0, w, h);

    const vp = makeViewport(w, h, -175, 175, -175, 175, 14 * dpr);
    const rMm = Number(wafer.radius_mm || 150);
    const ox = vp.toX(0);
    const oy = vp.toY(0);

    // Wafer disc
    ctxP.beginPath();
    ctxP.arc(ox, oy, rMm * vp.scale, 0, 2 * Math.PI);
    ctxP.fillStyle = "#23252a";
    ctxP.fill();
    ctxP.strokeStyle = "#4ce8ff";
    ctxP.lineWidth = 2.0 * dpr;
    ctxP.stroke();

    // Faint concentric rings at 50 mm and 100 mm
    const rings = [50, 100];
    ctxP.setLineDash([4 * dpr, 4 * dpr]);
    ctxP.strokeStyle = "rgba(150, 170, 190, 0.25)";
    ctxP.lineWidth = 1.0 * dpr;
    for (let ri = 0; ri < rings.length; ri++) {
      if (rings[ri] < rMm) {
        ctxP.beginPath();
        ctxP.arc(ox, oy, rings[ri] * vp.scale, 0, 2 * Math.PI);
        ctxP.stroke();
      }
    }
    ctxP.setLineDash([]);

    // Center dot & fixed notch at wafer angle 0
    ctxP.beginPath();
    ctxP.arc(ox, oy, 3.2 * dpr, 0, 2 * Math.PI);
    ctxP.fillStyle = "#4ce8ff";
    ctxP.fill();
    drawNotch(
      ctxP,
      vp,
      rMm,
      Number(wafer.notch_depth_mm || 15),
      Number(wafer.notch_half_width_mm || 7.5),
      0.0
    );

    // Live trajectory accumulated up to idx (no full-trajectory background underlay)
    if (N > 0) {
      drawTrajectory(ctxP, vp, idx, "#4ce8ff", 1.9 * dpr);
    }

    const wxVal = F.wx[idx];
    const wyVal = F.wy[idx];
    const isSpraying = Number(F.spray[idx] || 0) === 1;
    let rNozText = "N/A";
    if (wxVal !== null && wyVal !== null) {
      const wx = Number(wxVal);
      const wy = Number(wyVal);
      const rNoz = Math.hypot(wx, wy);
      rNozText = `${rNoz.toFixed(1)} mm`;
      ctxP.beginPath();
      ctxP.arc(vp.toX(wx), vp.toY(wy), 5.8 * dpr, 0, 2 * Math.PI);
      ctxP.fillStyle = isSpraying ? "#ffe600" : "#ffaa00";
      ctxP.fill();
      ctxP.strokeStyle = "#ffffff";
      ctxP.lineWidth = 1.3 * dpr;
      ctxP.stroke();
    }

    const fontSize = Math.round(12 * dpr);
    ctxP.font = `${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxP.fillStyle = "#eef4fa";
    ctxP.fillText("Moving Pattern (Wafer Frame)", 12 * dpr, 20 * dpr);
    ctxP.fillText(`r = ${rNozText}`, 12 * dpr, 36 * dpr);
  }

  function updateUI(idx, tOverride) {
    curIdx = Math.max(0, Math.min(N - 1, idx));
    scrubber.value = String(curIdx);
    const tVal = (tOverride !== undefined) ? tOverride : Number(times[curIdx] || 0);
    timeReadout.textContent = `${tVal.toFixed(2)}s / ${totalDur.toFixed(2)}s`;
    drawChamberFrame(curIdx, tVal);
    drawPatternFrame(curIdx);
  }

  function advectParticle(p, dt, omegaEff, vRad) {
    if (dt <= 0) return;
    const nSub = Math.max(1, Math.min(12, Math.ceil(Math.abs(omegaEff) * dt / 0.12)));
    const subDt = dt / nSub;
    const dTheta = omegaEff * subDt;
    const cT = Math.cos(dTheta);
    const sT = Math.sin(dTheta);
    for (let k = 0; k < nSub; k++) {
      const xr = p.x * cT - p.y * sT;
      const yr = p.x * sT + p.y * cT;
      const r = Math.hypot(xr, yr);
      if (r > 0.2) {
        p.x = xr + (xr / r) * vRad * subDt;
        p.y = yr + (yr / r) * vRad * subDt;
      } else {
        p.x = xr + Math.cos(p.a0) * vRad * subDt;
        p.y = yr + Math.sin(p.a0) * vRad * subDt;
      }
    }
    p.life -= dt * 0.85;
  }

  function stepParticles(tPrev, tNow) {
    if (viewMode !== "spray") {
      particles = [];
      sprayAcc = 0;
      return;
    }
    const dtSim = Math.max(0, tNow - tPrev);
    if (dtSim <= 0) return;

    const rLimit = Number(wafer.radius_mm || 150) * 1.08;
    const sMid = sampleAtTime(0.5 * (tPrev + tNow));
    const omegaMid = spinSign * sMid.rpm * 2 * Math.PI / 60 * 0.45;
    const vRadMid = 48 + 0.14 * Math.abs(sMid.rpm);

    // Advance existing particles smoothly across dtSim
    const next = [];
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      advectParticle(p, dtSim, omegaMid, vRadMid);
      if (p.life > 0.05 && Math.hypot(p.x, p.y) <= rLimit && next.length < 320) {
        next.push(p);
      }
    }

    // Spawn new particles evenly across [tPrev, tNow] so spacing stays natural at any RPM
    if (sMid.spray === 1 && sMid.cx !== null && sMid.cy !== null) {
      const rate = 65.0 + 0.06 * Math.abs(sMid.rpm);
      sprayAcc += dtSim * rate;
      const toSpawn = Math.floor(sprayAcc);
      sprayAcc -= toSpawn;
      for (let k = 0; k < toSpawn; k++) {
        const u = (k + 0.5) / Math.max(1, toSpawn);
        const tSpawn = tPrev + u * dtSim;
        const remDt = (1.0 - u) * dtSim;
        const sp = sampleAtTime(tSpawn);
        if (sp.spray === 1 && sp.cx !== null && sp.cy !== null) {
          const p = {
            x: sp.cx + (Math.random() - 0.5) * 1.4,
            y: sp.cy + (Math.random() - 0.5) * 1.4,
            a0: Math.random() * 2 * Math.PI,
            life: 0.78
          };
          const omSp = spinSign * sp.rpm * 2 * Math.PI / 60 * 0.45;
          const vrSp = 48 + 0.14 * Math.abs(sp.rpm);
          advectParticle(p, remDt, omSp, vrSp);
          if (p.life > 0.05 && Math.hypot(p.x, p.y) <= rLimit && next.length < 320) {
            next.push(p);
          }
        }
      }
    }
    particles = next;
  }

  function setViewMode(mode) {
    viewMode = mode;
    btnModeSpray.classList.toggle("btn-primary", mode === "spray");
    btnModeFilm.classList.toggle("btn-primary", mode === "thickness");
    btnModeOff.classList.toggle("btn-primary", mode === "off");
    if (mode !== "spray") {
      particles = [];
      sprayAcc = 0;
    }
    if (mode === "thickness") {
      rebuildFilmToTime(curTime);
    }
    updateUI(curIdx, curTime);
  }

  function tick(ts) {
    if (!playing) {
      lastRafTs = null;
      return;
    }
    if (lastRafTs === null) lastRafTs = ts;
    const dtReal = Math.min(0.1, Math.max(0, (ts - lastRafTs) / 1000));
    lastRafTs = ts;

    const dtSim = dtReal * SPEEDS[speedIdx];
    const prevTime = curTime;
    curTime = Math.min(totalDur, curTime + dtSim);

    if (viewMode === "spray") {
      stepParticles(prevTime, curTime);
    } else if (viewMode === "thickness") {
      stepFilm(prevTime, curTime);
    }

    const idx = timeToIndex(curTime);
    updateUI(idx, curTime);

    if (curTime >= totalDur) {
      playing = false;
      btnPlay.textContent = "Play";
      lastRafTs = null;
      return;
    }
    requestAnimationFrame(tick);
  }

  btnPlay.addEventListener("click", function() {
    if (N <= 1 || totalDur <= 0) return;
    if (playing) {
      playing = false;
      btnPlay.textContent = "Play";
    } else {
      if (curTime >= totalDur - 1e-4) {
        curTime = 0;
        particles = [];
        sprayAcc = 0;
        filmH.fill(0);
      }
      playing = true;
      btnPlay.textContent = "Pause";
      lastRafTs = null;
      requestAnimationFrame(tick);
    }
  });

  btnReset.addEventListener("click", function() {
    playing = false;
    btnPlay.textContent = "Play";
    curTime = 0;
    particles = [];
    sprayAcc = 0;
    filmH.fill(0);
    updateUI(0, 0);
  });

  btnModeSpray.addEventListener("click", function() { setViewMode("spray"); });
  btnModeFilm.addEventListener("click", function() { setViewMode("thickness"); });
  btnModeOff.addEventListener("click", function() { setViewMode("off"); });

  btnSlower.addEventListener("click", function() {
    speedIdx = Math.max(0, speedIdx - 1);
    speedLbl.textContent = `${SPEEDS[speedIdx]}x`;
  });

  btnFaster.addEventListener("click", function() {
    speedIdx = Math.min(SPEEDS.length - 1, speedIdx + 1);
    speedLbl.textContent = `${SPEEDS[speedIdx]}x`;
  });

  scrubber.addEventListener("input", function() {
    playing = false;
    btnPlay.textContent = "Play";
    const idx = Math.max(0, Math.min(N - 1, Number(scrubber.value || 0)));
    curTime = Number(times[idx] || 0);
    particles = [];
    sprayAcc = 0;
    if (viewMode === "thickness") {
      rebuildFilmToTime(curTime);
    }
    updateUI(idx, curTime);
  });

  window.addEventListener("resize", function() {
    updateUI(curIdx, curTime);
  });

  updateUI(0, 0);
})();
</script>
</body>
</html>
"""

    return (
        template.replace("__CANVAS_HEIGHT__", str(height_px))
        .replace("__MAX_IDX__", str(max_idx))
        .replace("__TOTAL_DUR__", f"{total_dur:.2f}")
        .replace("__PAYLOAD_JSON__", payload_json)
    )
