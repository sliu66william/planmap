/* Interactive 2D Floorplan & Posterior Explorer Studio for PlanMap */
(function () {
  const SCENES = window.PLANMAP_SCENES || {};
  const sceneKeys = Object.keys(SCENES);
  if (!sceneKeys.length) return;

  const canvas = document.getElementById("fp-canvas");
  const panel = document.getElementById("fp-canvas-panel");
  const ctx = canvas.getContext("2d");

  let curKey = sceneKeys[0];
  let curStage = "full";
  let showHeat = true;
  let showApertures = false;
  let showGT = true;
  let darkBg = false;
  let trajStep = 99;
  let playTimer = null;

  // Pan & zoom state in normalized canvas space
  let zoom = 1.0;
  let panX = 0;
  let panY = 0;
  let dragging = false;
  let lastX = 0;
  let lastY = 0;

  const elDataset = document.getElementById("scene-dataset-label");
  const elChallenge = document.getElementById("scene-challenge-text");
  const elBadge = document.getElementById("scene-vlm-badge");
  const elPhoto = document.getElementById("query-photo-img");
  const elPhotoTag = document.getElementById("query-photo-tag");
  const elSensorBox = document.getElementById("sensor-readout-body");
  const elSensorTitle = document.getElementById("sensor-readout-title");
  const elStageBar = document.getElementById("stage-selector-group");
  const elMethodPill = document.getElementById("canvas-method-pill");
  const elErrPill = document.getElementById("canvas-err-pill");
  const elStatChip = document.getElementById("canvas-stat-chip");
  const elScrubber = document.getElementById("traj-scrubber");
  const elStepSlider = document.getElementById("traj-step-slider");
  const elStepLabel = document.getElementById("traj-step-label");
  const elPlayBtn = document.getElementById("traj-play-btn");

  function buildSceneTabs() {
    const bar = document.getElementById("scene-selector-bar");
    bar.innerHTML = "";
    sceneKeys.forEach((k) => {
      const s = SCENES[k];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "scene-tab" + (k === curKey ? " active" : "");
      btn.dataset.scene = k;
      btn.innerHTML = `
        <img src="${s.thumb_b64}" alt="${s.title}" />
        <div>
          <div class="scene-tab-title">${s.title}</div>
          <div class="scene-tab-sub">${s.subtitle}</div>
        </div>
      `;
      btn.addEventListener("click", () => selectScene(k));
      bar.appendChild(btn);
    });
  }

  function buildStagePills(scene) {
    elStageBar.innerHTML = "";
    let opts = [];
    if (scene.kind === "s3d") {
      opts = [
        ["geom", "1. Geom + 3DNorm"],
        ["ray9", "2. + 5 Sector Apertures"],
        ["vlm", "3. + Compiled Zones"],
        ["full", "4. PlanMap (Ours)"],
      ];
      if (!scene.stages[curStage]) curStage = "full";
    } else if (scene.kind === "palms") {
      opts = [
        ["l1", "1. L1 Baseline"],
        ["ours", "2. PlanMap (Ours)"],
      ];
      if (!scene.stages[curStage]) curStage = "ours";
    } else if (scene.kind === "lamar") {
      opts = [
        ["all", "Rigid Apt vs. PlanMap"],
        ["ours_only", "PlanMap Dynamic Only"],
      ];
      if (curStage !== "all" && curStage !== "ours_only") curStage = "all";
    } else {
      opts = [
        ["both", "Baseline vs. Elastic Sim(2)"],
        ["ours_only", "Elastic PlanMap Only"],
      ];
      curStage = "both";
    }
    opts.forEach(([id, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tool-chip" + (id === curStage ? " active" : "");
      b.textContent = label;
      b.addEventListener("click", () => {
        curStage = id;
        elStageBar.querySelectorAll(".tool-chip").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        updateOverlayText();
        draw();
      });
      elStageBar.appendChild(b);
    });
  }

  function renderSensorPanel(scene) {
    if (scene.kind === "s3d") {
      elSensorTitle.textContent = "Single Prefill VLM Sensor (0 generated tokens)";
      const v = scene.vlm || {};
      const rooms = Object.entries(v)
        .filter(([k]) => k.startsWith("room_"))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4);
      const aps = Object.entries(v)
        .filter(([k]) => !k.startsWith("room_"))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4);
      let html = "";
      rooms.forEach(([k, val], idx) => {
        const name = "Zone: " + k.replace("room_", "").replace(/^\w/, (c) => c.toUpperCase());
        const col = idx === 0 ? "#1D4ED8" : "#94A3B8";
        html += `<div class="bar-row"><span>${name}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round(val * 100)}%;background:${col}"></div></div><span class="bar-val">${val.toFixed(2)}</span></div>`;
      });
      html += `<div style="height:1px;background:rgba(95,78,65,0.12);margin:8px 0;"></div>`;
      aps.forEach(([k, val]) => {
        const isWin = k.startsWith("win_");
        const name = (isWin ? "Glass · " : "Door · ") + k.split("_")[1].replace(/^\w/, (c) => c.toUpperCase());
        const col = isWin ? "#0284C7" : "#D97706";
        html += `<div class="bar-row"><span>${name}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round(val * 100)}%;background:${col}"></div></div><span class="bar-val">${val.toFixed(2)}</span></div>`;
      });
      elSensorBox.innerHTML = html;
    } else if (scene.kind === "gibson") {
      elSensorTitle.textContent = "Elastic Sim(2) Submap Telemetry";
      const gt = scene.gt_xy[trajStep];
      const gm = scene.geom_xy[trajStep];
      const ou = scene.ours_xy[trajStep];
      const eG = Math.hypot(gm[0] - gt[0], gm[1] - gt[1]) * scene.res;
      const eO = Math.hypot(ou[0] - gt[0], ou[1] - gt[1]) * scene.res;
      elSensorBox.innerHTML = `
        <div class="bar-row"><span>Frame Step</span><div class="bar-track"><div class="bar-fill" style="width:${trajStep + 1}%;background:#5F4E41"></div></div><span class="bar-val">${trajStep + 1}/100</span></div>
        <div class="bar-row"><span>Baseline Err</span><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, eG * 10)}%;background:#DC2626"></div></div><span class="bar-val">${eG.toFixed(2)}m</span></div>
        <div class="bar-row"><span>Elastic Err</span><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, eO * 10)}%;background:#047857"></div></div><span class="bar-val">${eO.toFixed(2)}m</span></div>
        <div style="margin-top:10px;font-size:12.6px;color:rgba(25,25,25,0.70);line-height:1.5;">
          No Markov grid diffusion. Direct Sim(2) submap gather, open portal chord barrier, and elastic optimization reach <strong style="color:#047857">100.0% @ 0.5m (${scene.ours_err10.toFixed(2)} m RMSE)</strong> and <strong>89.2%</strong> on 73.4× unscaled PNG maps.
        </div>
      `;
    } else if (scene.kind === "lamar") {
      elSensorTitle.textContent = "Storefront Signage + Zones vs. Rigid Prompts";
      const vp = scene.vlm_preds || {};
      const rows = [
        ["OCR: Keller", 0.94, "#047857"],
        ["Portal · Ctr", vp.door_center || 0.97, "#1D4ED8"],
        ["Vista · Ctr", vp.vista_center || 0.85, "#0284C7"],
        ["Alley/Arcade", vp.zone_narrow_alley || 0.78, "#2563EB"],
        ["Apt: Bedroom", vp.apt_bedroom || 0.0, "#DC2626"],
        ["Apt: Kitchen", vp.apt_kitchen || 0.0, "#DC2626"],
      ];
      let html = "";
      rows.forEach(([nm, val, col]) => {
        html += `<div class="bar-row"><span>${nm}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round(val * 100)}%;background:${col}"></div></div><span class="bar-val">${val.toFixed(2)}</span></div>`;
      });
      html += `<div style="margin-top:9px;font-size:12.4px;color:rgba(25,25,25,0.72);line-height:1.48;">
        Hardcoded residential prompts score <strong>0.00</strong> (<strong style="color:#DC2626">${scene.err_v1_m.toFixed(1)} m</strong> err). Compiling <strong>271 storefront signage POIs</strong> (e.g. <em>Veltliner Keller, MaxMara, Celine</em>) locks within <strong style="color:#047857">${scene.err_v2_m.toFixed(2)} m</strong> (<strong>44.4% R@1m, 85.2% R@5m</strong>).
      </div>`;
      elSensorBox.innerHTML = html;
    } else {
      elSensorTitle.textContent = "3D Surface Normals + 5 Sector Glass Physics (0 Masks)";
      elSensorBox.innerHTML = `
        <div class="bar-row"><span>L1 Baseline</span><div class="bar-track"><div class="bar-fill" style="width:100%;background:#DC2626"></div></div><span class="bar-val">${scene.stages.l1.err_m.toFixed(1)}m</span></div>
        <div class="bar-row"><span>PlanMap</span><div class="bar-track"><div class="bar-fill" style="width:4%;background:#047857"></div></div><span class="bar-val">${scene.stages.ours.err_m.toFixed(2)}m</span></div>
        <div style="margin-top:10px;font-size:12.6px;color:rgba(25,25,25,0.72);line-height:1.52;">
          Analytical 3D surface normals (0.15 ms) and five sector VLM glass opacity prevent transparent curtain wall pass through errors with <strong>zero manual glass masks</strong>, recovering the true pose (<strong>${scene.stages.ours.err_m.toFixed(2)} m, ${scene.stages.ours.err_deg.toFixed(1)}°</strong>).
        </div>
      `;
    }
  }

  function updateOverlayText() {
    const scene = SCENES[curKey];
    if (scene.kind === "s3d") {
      const st = scene.stages[curStage];
      const names = { geom: "1. Geom + 3D Normal", ray9: "2. + 5 Sector Apertures (ψ)", vlm: "3. + Compiled Zones", full: "4. PlanMap (Ours)" };
      elMethodPill.textContent = names[curStage];
      const ok = st.err_m <= 1.0 && st.err_deg <= 30.0;
      elErrPill.className = "err-pill " + (ok ? "good" : "bad");
      elErrPill.textContent = `Err: ${st.err_m.toFixed(2)} m · ${st.err_deg.toFixed(1)}°`;
      elStatChip.textContent = ok ? "Exact room & heading lock on 2D blueprint" : "Trapped in geometrically similar twin room";
    } else if (scene.kind === "palms") {
      const st = scene.stages[curStage];
      elMethodPill.textContent = curStage === "l1" ? "Symmetric L1 Baseline" : "PlanMap (3D Normals + 5 Sector Glass)";
      const ok = st.err_m <= 1.0;
      elErrPill.className = "err-pill " + (ok ? "good" : "bad");
      elErrPill.textContent = `Err: ${st.err_m.toFixed(2)} m · ${st.err_deg.toFixed(1)}°`;
      elStatChip.textContent = ok ? "Localized inside 100 m campus floorplan (0 manual masks)" : "Corrupted by glass hallway pass through rays";
    } else if (scene.kind === "lamar") {
      elMethodPill.textContent = "LaMAR LIN · 271 Compiled Storefront Signage POIs";
      elErrPill.className = "err-pill good";
      elErrPill.textContent = `PlanMap: ${scene.err_v2_m.toFixed(2)} m (vs Rigid Apt ${scene.err_v1_m.toFixed(1)} m)`;
      elStatChip.textContent = "274 m × 166 m Zurich retail streets · R@1m 44.4% · R@5m 85.2% · Med 1.30 m";
    } else {
      const gt = scene.gt_xy[trajStep];
      const ou = scene.ours_xy[trajStep];
      const eO = Math.hypot(ou[0] - gt[0], ou[1] - gt[1]) * scene.res;
      elMethodPill.textContent = `Gibson(t) Elastic Sim(2) Submap · Step ${trajStep + 1}/100`;
      elErrPill.className = "err-pill " + (eO <= 1.0 ? "good" : "bad");
      elErrPill.textContent = `PlanMap: ${eO.toFixed(2)} m`;
      elStatChip.textContent = `Final 10 step RMSE: Baseline ${scene.geom_err10.toFixed(2)} m → Elastic PlanMap ${scene.ours_err10.toFixed(2)} m`;
    }
  }

  function selectScene(key) {
    stopPlay();
    curKey = key;
    zoom = 1.0;
    panX = 0;
    panY = 0;
    const scene = SCENES[key];
    document.querySelectorAll(".scene-tab").forEach((b) => b.classList.toggle("active", b.dataset.scene === key));
    elDataset.textContent = scene.dataset_label;
    elChallenge.textContent = scene.challenge;
    elBadge.textContent = scene.badge;
    elPhoto.src = scene.rgb_b64;
    elPhotoTag.textContent = scene.kind === "s3d" ? "Undefaced 80° Query RGB" : scene.kind === "gibson" ? "Final Frame (t = 100)" : scene.kind === "lamar" ? "iPhone Storefront Walk (T=75)" : "Real Smartphone Scan View";
    elScrubber.classList.toggle("visible", scene.kind === "gibson");
    trajStep = 99;
    elStepSlider.value = "99";
    elStepLabel.textContent = "Step 100 / 100";
    buildStagePills(scene);
    renderSensorPanel(scene);
    updateOverlayText();
    draw();
  }

  function heatColor(val, isGood) {
    if (val < 0.04) return null;
    const a = Math.min(0.88, Math.pow(val, 0.72) * 0.90);
    if (isGood) {
      const r = Math.round(180 * (1 - val) + 18 * val);
      const g = Math.round(220 * (1 - val) + 78 * val);
      const b = Math.round(255 * (1 - val) + 216 * val);
      return `rgba(${r},${g},${b},${a.toFixed(3)})`;
    } else {
      const r = Math.round(254 * (1 - val) + 210 * val);
      const g = Math.round(215 * (1 - val) + 38 * val);
      const b = Math.round(145 * (1 - val) + 38 * val);
      return `rgba(${r},${g},${b},${a.toFixed(3)})`;
    }
  }

  function draw() {
    const scene = SCENES[curKey];
    const rect = panel.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(320, Math.round(rect.width));
    const ch = Math.max(360, Math.round(rect.height));
    if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
      canvas.width = cw * dpr;
      canvas.height = ch * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    ctx.fillStyle = darkBg ? "#14161B" : "#FAF8F3";
    ctx.fillRect(0, 0, cw, ch);

    const pad = 42;
    const scaleBase = Math.min((cw - pad * 2) / scene.W, (ch - pad * 2) / scene.H);
    const sc = scaleBase * zoom;
    const ox = cw / 2 - (scene.W * sc) / 2 + panX;
    const oy = ch / 2 + (scene.H * sc) / 2 + panY;

    const toX = (gx) => ox + gx * sc;
    const toY = (gy) => oy - gy * sc;

    // 1. Floor occupancy / heatmap background
    if (scene.kind === "lamar") {
      const fgrid = scene.free_grid;
      const zgrid = scene.zone_grid;
      const gh = fgrid.length, gw = fgrid[0].length;
      const cellW = (scene.W / gw) * sc;
      const cellH = (scene.H / gh) * sc;
      const zCols = {
        0: darkBg ? "#1E293B" : "#EDF4FF",
        1: darkBg ? "#2E251A" : "#FFF6E6",
        2: darkBg ? "#162A22" : "#EAFBF1",
        3: darkBg ? "#26202B" : "#F6F0FA",
        4: darkBg ? "#2A2A1C" : "#FCFCEB",
        5: darkBg ? "#23252C" : "#F2F4F8",
      };
      for (let r = 0; r < gh; r++) {
        for (let c = 0; c < gw; c++) {
          const free = fgrid[r][c] > 0;
          if (!free) {
            ctx.fillStyle = darkBg ? "#111318" : "#ECE7DC";
          } else {
            const zv = zgrid[r][c];
            ctx.fillStyle = zCols[zv] !== undefined ? zCols[zv] : (darkBg ? "#222630" : "#FFFFFF");
          }
          ctx.fillRect(toX((c / gw) * scene.W), toY(((r + 1) / gh) * scene.H), cellW + 0.65, cellH + 0.65);
        }
      }
      // Crisp street boundary pixels
      ctx.fillStyle = darkBg ? "#CBD5E1" : "#27272A";
      for (let r = 1; r < gh - 1; r++) {
        for (let c = 1; c < gw - 1; c++) {
          if (fgrid[r][c] > 0 && (!fgrid[r - 1][c] || !fgrid[r + 1][c] || !fgrid[r][c - 1] || !fgrid[r][c + 1])) {
            ctx.fillRect(toX((c / gw) * scene.W), toY(((r + 1) / gh) * scene.H), Math.max(1.2, cellW), Math.max(1.2, cellH));
          }
        }
      }
      const drawPoly = (pts, col, lw, dash) => {
        if (!pts || !pts.length) return;
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash([7, 4]);
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const x = toX(p[0]), y = toY(p[1]);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      };
      // Compiled Storefront Signage POI pins on the 2D commercial directory map!
      if (scene.pois && scene.pois.length) {
        ctx.save();
        ctx.font = "600 10.5px Inter, system-ui, sans-serif";
        scene.pois.slice(0, 8).forEach(([px, py, label]) => {
          const sx = toX(px), sy = toY(py);
          ctx.fillStyle = "#B45309";
          ctx.fillRect(sx - 3.5, sy - 3.5, 7, 7);
          const tw = ctx.measureText(label).width;
          ctx.fillStyle = darkBg ? "rgba(30,27,20,0.88)" : "rgba(254,243,199,0.92)";
          ctx.fillRect(sx + 5, sy - 8, tw + 8, 15);
          ctx.fillStyle = darkBg ? "#FDE68A" : "#78350F";
          ctx.fillText(label, sx + 9, sy + 3);
        });
        ctx.restore();
      }
      if (showGT) drawPoly(scene.gt_xy, "#059669", 3.0, true);
      drawPoly(scene.traj_v2, "#1D4ED8", 2.8, false);
      const dot = (pt, col, r) => {
        const x = toX(pt[0]), y = toY(pt[1]);
        ctx.save();
        ctx.fillStyle = col;
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      };
      if (curStage === "all") {
        dot(scene.traj_g[scene.traj_g.length - 1], "#D97706", 7.0);
        dot(scene.traj_v1[scene.traj_v1.length - 1], "#DC2626", 7.5);
      }
      if (showGT) dot(scene.gt_xy[scene.gt_xy.length - 1], "#10B981", 8.0);
      dot(scene.traj_v2[scene.traj_v2.length - 1], "#1D4ED8", 7.0);
      return;
    }

    if (scene.kind === "gibson") {
      const grid = scene.occ_grid;
      const gh = grid.length, gw = grid[0].length;
      const cellW = (scene.W / gw) * sc;
      const cellH = (scene.H / gh) * sc;
      for (let r = 0; r < gh; r++) {
        for (let c = 0; c < gw; c++) {
          const free = grid[r][c] > 0.5;
          ctx.fillStyle = free ? (darkBg ? "#222630" : "#FFFFFF") : (darkBg ? "#121419" : "#EAE4D7");
          ctx.fillRect(toX((c / gw) * scene.W), toY(((r + 1) / gh) * scene.H), cellW + 0.6, cellH + 0.6);
        }
      }
      // Trajectories
      const drawPath = (pts, endIdx, color, lw, dashed) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dashed) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        const startI = Math.max(0, endIdx - 55);
        for (let i = startI; i <= endIdx; i++) {
          const x = toX(pts[i][0]), y = toY(pts[i][1]);
          if (i === startI) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();
      };
      if (showGT) drawPath(scene.gt_xy, trajStep, "#059669", 2.8, true);
      if (curStage === "both") drawPath(scene.geom_xy, trajStep, "#DC2626", 2.0, false);
      drawPath(scene.ours_xy, trajStep, "#2563EB", 2.6, false);

      const drawDot = (pt, col, r, star) => {
        const x = toX(pt[0]), y = toY(pt[1]);
        ctx.save();
        ctx.fillStyle = col;
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      };
      if (curStage === "both") drawDot(scene.geom_xy[trajStep], "#DC2626", 6, false);
      if (showGT) drawDot(scene.gt_xy[trajStep], "#10B981", 7, true);
      drawDot(scene.ours_xy[trajStep], "#1D4ED8", 6, false);
      return;
    }

    // S3D / PALMS+ heatmap
    const st = scene.stages[curStage];
    const isGood = st.err_m <= 1.0 && st.err_deg <= 30.0;
    if (showHeat && st.grid) {
      const grid = st.grid;
      const gh = grid.length, gw = grid[0].length;
      const cellW = (scene.W / gw) * sc;
      const cellH = (scene.H / gh) * sc;
      for (let r = 0; r < gh; r++) {
        for (let c = 0; c < gw; c++) {
          const col = heatColor(grid[r][c], isGood);
          if (col) {
            ctx.fillStyle = col;
            ctx.fillRect(toX((c / gw) * scene.W), toY(((r + 1) / gh) * scene.H), cellW + 0.8, cellH + 0.8);
          }
        }
      }
    }

    // 2. Vector walls, doors, windows
    const drawSegs = (segs, col, lw) => {
      if (!segs || !segs.length) return;
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i];
        ctx.moveTo(toX(s[0]), toY(s[1]));
        ctx.lineTo(toX(s[2]), toY(s[3]));
      }
      ctx.stroke();
    };
    drawSegs(scene.segs_wall, darkBg ? "#E4E4E7" : "#27272A", scene.kind === "palms" ? 1.2 : 2.1);
    if (showApertures && scene.kind === "s3d") {
      drawSegs(scene.segs_door, "#D97706", 3.6);
      drawSegs(scene.segs_win, "#0284C7", 3.6);
    }

    // 3. Poses (FOV cone + arrow)
    const drawPose = (pose, col, isGT) => {
      const x = toX(pose[0]), y = toY(pose[1]), th = pose[2];
      const rad = Math.max(24, Math.min(cw, ch) * 0.095);
      if (!isGT) {
        const fov = (80 * Math.PI) / 180;
        ctx.save();
        ctx.fillStyle = col + "36";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.arc(x, y, rad * 1.45, -th - fov / 2, -th + fov / 2);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
      const ex = x + Math.cos(th) * rad;
      const ey = y - Math.sin(th) * rad;
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(x, y, isGT ? 7.5 : 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    };

    if (showGT) drawPose(scene.gt, "#059669", true);
    drawPose(st.pose, isGood ? "#1D4ED8" : "#DC2626", false);
  }

  // Interactive controls
  function bindToggle(id, getter, setter) {
    const btn = document.getElementById(id);
    if (!btn) return;
    btn.addEventListener("click", () => {
      setter(!getter());
      btn.classList.toggle("soft-active", getter());
      if (id === "toggle-darkbg") panel.classList.toggle("dark-canvas", darkBg);
      draw();
    });
  }
  bindToggle("toggle-heat", () => showHeat, (v) => (showHeat = v));
  bindToggle("toggle-apertures", () => showApertures, (v) => (showApertures = v));
  bindToggle("toggle-gt", () => showGT, (v) => (showGT = v));
  bindToggle("toggle-darkbg", () => darkBg, (v) => (darkBg = v));

  document.getElementById("btn-reset-view").addEventListener("click", () => {
    zoom = 1.0;
    panX = 0;
    panY = 0;
    draw();
  });

  // Pan & zoom on canvas
  canvas.addEventListener("mousedown", (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => (dragging = false));
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    panX += e.clientX - lastX;
    panY += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    draw();
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    zoom = Math.max(0.65, Math.min(4.5, zoom * factor));
    draw();
  }, { passive: false });

  // Trajectory scrubber
  function stopPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      elPlayBtn.textContent = "▶ Replay";
    }
  }
  elStepSlider.addEventListener("input", () => {
    stopPlay();
    trajStep = parseInt(elStepSlider.value, 10);
    elStepLabel.textContent = `Step ${trajStep + 1} / 100`;
    renderSensorPanel(SCENES[curKey]);
    updateOverlayText();
    draw();
  });
  elPlayBtn.addEventListener("click", () => {
    if (playTimer) {
      stopPlay();
      return;
    }
    if (trajStep >= 99) trajStep = 0;
    elPlayBtn.textContent = "❚❚ Pause";
    playTimer = setInterval(() => {
      trajStep = (trajStep + 1) % 100;
      elStepSlider.value = String(trajStep);
      elStepLabel.textContent = `Step ${trajStep + 1} / 100`;
      renderSensorPanel(SCENES[curKey]);
      updateOverlayText();
      draw();
      if (trajStep === 99) stopPlay();
    }, 65);
  });

  window.addEventListener("resize", draw);

  buildSceneTabs();
  selectScene(sceneKeys[0]);
})();
