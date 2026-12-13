"""
Single Clean Evaluation Script for Official Structured3D Floorplan Localization (`scene_03250..03499`).
Shares 100% of `planmap.core` + `planmap.vlm` (ZERO CLIPSeg, ZERO hardcoded room lists):
  - Dynamically compiles each floorplan's open-vocabulary room/zone polygons + portal/window ray fields (`compile_floorplan`).
  - Extracts sample-aligned wall rays & 3D surface-normal verticality first, then runs 1-pass KV/SSM-cached VLM
    (`Qwen3.8-27B` / `Qwen2.5-VL-7B/3B` / `gpt-6-luna`) on exact `(u_i, v_i^*)` callout circles `A..I` + `Q(M)`.
  - Supports both Metric (`beta_s=6.0`) and Scale-Free (`beta_s=0.0`, unscaled PNG floorplans!) modes, plus multi-GPU sharding.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from planmap.core import (
    CompiledFloorplan,
    FoundationWallRayExtractor,
    build_desdf_gpu,
    combine_ray_physics,
    compile_floorplan,
    compute_compiled_semantic_ll,
    compute_scale_covariant_ray_ll,
    extract_topk_modes,
    summarize_pose_errors,
)
from planmap.vlm import FloorplanVLMCritic


def _extract_floor_polygons_2d(
    plane_id: int,
    junc_coords: np.ndarray,
    pl_mat: np.ndarray,
    lj_mat: np.ndarray,
) -> List[np.ndarray]:
    """Trace ALL 2D polygon loops for a room floor plane (handles L-shaped / multi-loop / holed rooms cleanly)."""
    line_ids = np.where(pl_mat[plane_id] > 0)[0]
    pairs = [np.where(lj_mat[lid] > 0)[0].tolist() for lid in line_ids]
    pairs = [p for p in pairs if len(p) == 2]
    if not pairs:
        return []
    lines = np.array(pairs, dtype=int)
    loops: List[List[int]] = []
    poly: Optional[List[int]] = None
    while len(lines) != 0:
        if poly is None:
            poly = lines[0].tolist()
            lines = np.delete(lines, 0, axis=0)
            continue
        lid, jid = np.where(lines == poly[-1])
        if len(lid) == 0:
            loops.append(poly)
            poly = None
            continue
        v = int(lines[lid[0], 1 - jid[0]])
        lines = np.delete(lines, lid[0], axis=0)
        if v in poly:
            loops.append(poly)
            poly = None
        else:
            poly.append(v)
    if poly is not None:
        loops.append(poly)
    return [junc_coords[lp, :2] for lp in loops if len(lp) >= 3]


def _describe_open_vocab_zone(raw_label: str) -> Tuple[str, str]:
    """Turn ANY open-vocabulary blueprint label string into `(slug, natural_phrase)` with ZERO hardcoded drop."""
    clean = raw_label.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", clean).strip("_") or "zone"
    return slug, f"a {clean.upper()} (with characteristic {clean} fixtures, furnishings, or architecture)"


def compile_s3d_scene(
    ann_path: Path,
    res_map: float = 0.02,
    res_grid: float = 0.10,
    O: int = 36,
    fov_deg: float = 80.0,
    map_scale_factor: float = 1.0,
    device: str = "cuda",
) -> Optional[CompiledFloorplan]:
    """Compile a Structured3D `annotation_3d.json` into a `CompiledFloorplan` dynamically (zero hardcoded room list!)."""
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    juncs = ann.get("junctions", [])
    planes = ann.get("planes", [])
    if not juncs or not planes:
        return None

    junc_coords = np.zeros((len(juncs), 3), dtype=np.float32)
    for j in juncs:
        junc_coords[int(j["ID"])] = np.asarray(j["coordinate"], dtype=np.float32) / 1000.0 * float(map_scale_factor)
    pl_mat = np.asarray(ann["planeLineMatrix"], dtype=np.int8)
    lj_mat = np.asarray(ann["lineJunctionMatrix"], dtype=np.int8)
    plane_by_id = {int(p["ID"]): p for p in planes}

    rm = res_map * float(map_scale_factor)
    rg = res_grid * float(map_scale_factor)
    mr = 10.0 * float(map_scale_factor)
    pad_m = 0.6 * float(map_scale_factor)

    xs_all, ys_all = junc_coords[:, 0], junc_coords[:, 1]
    x_min, x_max = float(xs_all.min()) - pad_m, float(xs_all.max()) + pad_m
    y_min, y_max = float(ys_all.min()) - pad_m, float(ys_all.max()) + pad_m
    w_m = int(np.ceil((x_max - x_min) / rm))
    h_m = int(np.ceil((y_max - y_min) / rm))
    if w_m < 30 or h_m < 30 or w_m > 3000 or h_m > 3000:
        return None

    def to_px(xy: np.ndarray) -> Tuple[int, int]:
        return (
            int(np.clip(round((float(xy[0]) - x_min) / rm), 0, w_m - 1)),
            int(np.clip(round((float(xy[1]) - y_min) / rm), 0, h_m - 1)),
        )

    geom_map = np.zeros((h_m, w_m), dtype=np.uint8)
    barrier_map = np.zeros((h_m, w_m), dtype=np.uint8)
    sem_map = np.zeros((h_m, w_m), dtype=np.uint8)
    zone_map = np.full((h_m, w_m), -1, dtype=np.int16)
    free_map = np.zeros((h_m, w_m), dtype=np.uint8)

    door_polys, win_polys, room_polys = [], [], []
    zone_slug_to_idx: Dict[str, int] = {}
    zone_defs: List[Tuple[str, str]] = []

    for sem in ann.get("semantics", []):
        stype = str(sem.get("type", "")).strip().lower()
        if not stype or stype == "outwall":
            continue
        for pid in sem.get("planeID", []):
            pid = int(pid)
            if pid >= pl_mat.shape[0] or plane_by_id.get(pid, {}).get("type") != "floor":
                continue
            for poly in _extract_floor_polygons_2d(pid, junc_coords, pl_mat, lj_mat):
                pts_px = np.array([to_px(pt) for pt in poly], dtype=np.int32)
                if stype == "door":
                    door_polys.append(pts_px)
                elif stype == "window":
                    win_polys.append(pts_px)
                elif stype in ("undefined", "other", "unknown"):
                    # Keep unlabeled walkable rooms/foyers in `free_map` & `geom_map` with `z_idx = -1`!
                    room_polys.append((pts_px, -1))
                else:
                    slug, desc = _describe_open_vocab_zone(stype)
                    if slug not in zone_slug_to_idx:
                        zone_slug_to_idx[slug] = len(zone_defs)
                        zone_defs.append((slug, desc))
                    room_polys.append((pts_px, zone_slug_to_idx[slug]))

    for pts_px, z_idx in room_polys:
        cv2.fillPoly(free_map, [pts_px], 255)
        cv2.polylines(geom_map, [pts_px], isClosed=True, color=1, thickness=2)
        cv2.polylines(barrier_map, [pts_px], isClosed=True, color=1, thickness=2)
        cv2.polylines(sem_map, [pts_px], isClosed=True, color=1, thickness=2)
        cv2.fillPoly(zone_map, [pts_px], int(z_idx))

    # Doors are closed in `optical_map` (`geom_map = 1`), but OPEN in `barrier_map` (`0`) so sightlines & chords pass portals!
    for pts_px in door_polys:
        cv2.fillPoly(geom_map, [pts_px], 1)
        cv2.polylines(geom_map, [pts_px], isClosed=True, color=1, thickness=2)
        cv2.fillPoly(barrier_map, [pts_px], 0)
        cv2.fillPoly(sem_map, [pts_px], 2)
        cv2.polylines(sem_map, [pts_px], isClosed=True, color=2, thickness=3)
    for pts_px in win_polys:
        cv2.fillPoly(sem_map, [pts_px], 3)
        cv2.polylines(sem_map, [pts_px], isClosed=True, color=3, thickness=3)

    stride = int(round(rg / rm))
    H_g, W_g = h_m // stride, w_m // stride
    if H_g < 6 or W_g < 6:
        return None
    ys_c = (np.arange(H_g) * stride + stride // 2).clip(0, h_m - 1)
    xs_c = (np.arange(W_g) * stride + stride // 2).clip(0, w_m - 1)
    free_mask = (free_map[np.ix_(ys_c, xs_c)] > 128) & (geom_map[np.ix_(ys_c, xs_c)] == 0)
    if free_mask.sum() < 15:
        return None
    foot_zone_grid = zone_map[np.ix_(ys_c, xs_c)]
    barrier_grid = barrier_map[np.ix_(ys_c, xs_c)]

    desdf_cu, ray_lbl, ray_zone = build_desdf_gpu(
        geom_map,
        free_mask,
        ys_c,
        xs_c,
        res_map=rm,
        O=O,
        max_r=mr,
        sem_map=sem_map,
        zone_map=zone_map,
        barrier_map=barrier_map,
        device=device,
    )
    return compile_floorplan(
        desdf_cu=desdf_cu,
        free_mask=free_mask,
        res_grid=rg,
        x_min=x_min,
        y_min=y_min,
        barrier_grid=barrier_grid,
        ray_sem_lbl=ray_lbl,
        foot_zone_grid=foot_zone_grid,
        ray_zone_vol=ray_zone,
        zone_defs=zone_defs,
        fov_deg=fov_deg,
        device=device,
    )


def _gravity_align_s3d(im_bgr: np.ndarray, vals: List[float]) -> np.ndarray:
    """Exact homography gravity alignment matching official F3Loc `viewmap_s3d.py`."""
    h, w = im_bgr.shape[:2]
    tx, ty, tz = vals[3], vals[4], vals[5]
    ux, uy, uz = vals[6], vals[7], vals[8]
    xfov = vals[9] if len(vals) > 9 else 0.698132
    yfov = vals[10] if len(vals) > 10 else 0.440992
    t = np.array([tx, ty, tz], dtype=np.float64); t /= (np.linalg.norm(t) + 1e-12)
    u = np.array([ux, uy, uz], dtype=np.float64); u /= (np.linalg.norm(u) + 1e-12)
    left = np.cross(u, t); left /= (np.linalg.norm(left) + 1e-12)
    u = np.cross(t, left)
    R_orig = np.stack([-left, -u, t], axis=1)
    t_lvl = np.array([tx, ty, 0.0], dtype=np.float64)
    if np.linalg.norm(t_lvl) < 1e-6:
        return im_bgr
    t_lvl /= np.linalg.norm(t_lvl)
    u_lvl = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left_lvl = np.cross(u_lvl, t_lvl)
    R_lvl = np.stack([-left_lvl, -u_lvl, t_lvl], axis=1)
    K = np.array([[w * 0.5 / np.tan(xfov), 0.0, w * 0.5], [0.0, h * 0.5 / np.tan(yfov), h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_map = K @ (R_orig.T @ R_lvl) @ np.linalg.inv(K)
    return cv2.warpPerspective(im_bgr, H_map, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def pano_to_perspective(pano_bgr: np.ndarray, yaw_rad: float, fov_deg: float = 90.0, out_w: int = 512, out_h: int = 384) -> np.ndarray:
    hp, wp = pano_bgr.shape[:2]
    f_px = (out_w * 0.5) / np.tan(np.deg2rad(fov_deg * 0.5))
    u = (np.arange(out_w, dtype=np.float32) - (out_w - 1) * 0.5)[None, :]
    v = (np.arange(out_h, dtype=np.float32) - (out_h - 1) * 0.5)[:, None]
    az = np.arctan2(u, f_px)
    el = -np.arctan2(v, np.hypot(u, f_px))
    center_u = (0.5 + (0.5 * np.pi - float(yaw_rad)) / (2.0 * np.pi)) % 1.0
    map_x = ((center_u + az / (2.0 * np.pi)) * wp).astype(np.float32) % wp
    map_y = np.clip((0.5 - el / np.pi) * hp, 0.0, hp - 1.0).astype(np.float32)
    return cv2.remap(pano_bgr, np.broadcast_to(map_x, (out_h, out_w)).copy(), map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def eval_s3d(
    data_root: Path,
    out_json: Path,
    cache_dir: Path,
    backbone: str = "depth_pro",
    max_scenes: int = 150,
    views_per_room: int = 1,
    vlm_model: str = "Qwen/Qwen3.8-27B",
    vlm_workers: int = 16,
    w_surf: float = 0.72,
    w_zone: float = 0.85,
    w_sector: float = 0.45,
    use_vlm: bool = True,
    mode: str = "persp80",
    scale_free: bool = False,
    map_scale_factor: float = 1.0,
    shard: int = 0,
    num_shards: int = 1,
) -> Dict[str, Any]:
    s3d_dir = data_root / "Structured3D"
    if not s3d_dir.exists():
        s3d_dir = data_root
    scene_dirs = sorted([d for d in s3d_dir.iterdir() if d.is_dir() and d.name.startswith("scene_")])
    if max_scenes > 0:
        scene_dirs = scene_dirs[:max_scenes]
    if num_shards > 1:
        scene_dirs = scene_dirs[shard::num_shards]

    f_w_80 = float(0.5 / np.tan(np.deg2rad(40.0)))
    f_w_90 = 0.5
    beta_s = 0.0 if scale_free else 500.0
    t0 = time.perf_counter()

    # Phase 1: Compile floorplans + extract wall rays, 3D surface-normal verticality, AND exact `(u_i, v_i^*)` callout coords!
    depth_ext = FoundationWallRayExtractor(backbone=backbone)
    scene_bundles: List[Tuple[str, CompiledFloorplan, List[Dict[str, Any]]]] = []
    vlm_jobs: List[Tuple[str, np.ndarray, List[Dict[str, str]], Optional[List[Tuple[float, float]]]]] = []

    for sc_dir in scene_dirs:
        ann_p = sc_dir / "annotation_3d.json"
        if not ann_p.exists():
            continue
        cfp = compile_s3d_scene(
            ann_p, fov_deg=(90.0 if mode == "pano360" else 80.0), map_scale_factor=map_scale_factor, device="cuda"
        )
        if cfp is None:
            continue
        render_root = sc_dir / "2D_rendering"
        if not render_root.exists():
            continue

        raw_qs = []
        for rdir in sorted(render_root.iterdir()):
            if mode == "pano360":
                pano_p = rdir / "panorama" / "full" / "rgb_rawlight.png"
                cam_p = rdir / "panorama" / "camera_xyz.txt"
                if not (pano_p.exists() and cam_p.exists()):
                    continue
                cxyz = [float(x) / 1000.0 * float(map_scale_factor) for x in cam_p.read_text().strip().split()[:3]]
                gx_gt = (cxyz[0] - cfp.x_min) / cfp.res_grid
                gy_gt = (cxyz[1] - cfp.y_min) / cfp.res_grid
                H_g, W_g = cfp.free_mask.shape
                if not (0 <= gx_gt < W_g and 0 <= gy_gt < H_g):
                    continue
                pano_bgr = cv2.imread(str(pano_p))
                if pano_bgr is None:
                    continue
                crops = [pano_to_perspective(pano_bgr, y, fov_deg=90.0, out_w=512, out_h=384) for y in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)]
                raw_qs.append((f"{sc_dir.name}_{rdir.name}_p360", (pano_bgr, crops), gx_gt, gy_gt, 0.0))
                continue

            persp_root = rdir / "perspective" / "full"
            if not persp_root.exists():
                continue
            vdirs = sorted(persp_root.iterdir())
            if views_per_room > 0:
                vdirs = vdirs[:views_per_room]
            for vdir in vdirs:
                rgb_p = vdir / "rgb_rawlight.png"
                pose_p = vdir / "camera_pose.txt"
                if not (rgb_p.exists() and pose_p.exists()):
                    continue
                vals = [float(x) for x in pose_p.read_text().strip().split()]
                if len(vals) < 9:
                    continue
                cx = vals[0] / 1000.0 * float(map_scale_factor)
                cy = vals[1] / 1000.0 * float(map_scale_factor)
                yaw_gt = float(np.arctan2(vals[4], vals[3]) % (2.0 * np.pi))
                gx_gt = (cx - cfp.x_min) / cfp.res_grid
                gy_gt = (cy - cfp.y_min) / cfp.res_grid
                H_g, W_g = cfp.free_mask.shape
                if not (0 <= gx_gt < W_g and 0 <= gy_gt < H_g):
                    continue
                im_bgr = cv2.imread(str(rgb_p))
                if im_bgr is None:
                    continue
                if im_bgr.shape[1] != 640 or im_bgr.shape[0] != 360:
                    im_bgr = cv2.resize(im_bgr, (640, 360), interpolation=cv2.INTER_AREA)
                im_bgr = _gravity_align_s3d(im_bgr, vals)
                raw_qs.append((f"{sc_dir.name}_{rdir.name}_p{vdir.name}", im_bgr, gx_gt, gy_gt, yaw_gt))

        if not raw_qs:
            continue

        q_items: List[Dict[str, Any]] = []
        if mode == "pano360":
            flat_crops = [cr for q in raw_qs for cr in q[1][1]]
            pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in flat_crops]
            rs_all, vn_all, uvs_all = depth_ext.extract_rays_and_callouts_batch(
                pils, f_w=f_w_90, V=9, dv_deg=10.0, batch_size=16, calibrate_focal=(not scale_free)
            )
            zone_only_preds = [p for p in cfp.predicates if p["name"].startswith("zone_")]
            sec_only_preds = [p for p in cfp.predicates if not p["name"].startswith("zone_")]
            for qi, (sig, (pano_bgr, crops), gx_gt, gy_gt, yaw_gt) in enumerate(raw_qs):
                q_items.append({
                    "sig": sig,
                    "gx_gt": gx_gt,
                    "gy_gt": gy_gt,
                    "yaw_gt": yaw_gt,
                    "rays": rs_all[qi * 4 : (qi + 1) * 4],
                    "v_norm": vn_all[qi * 4 : (qi + 1) * 4],
                })
                if use_vlm:
                    vlm_jobs.append((f"{sig}_room", pano_bgr, zone_only_preds, None))
                    for kv in range(4):
                        vlm_jobs.append((f"{sig}_v{kv}", crops[kv], sec_only_preds, uvs_all[qi * 4 + kv]))
        else:
            pils = [Image.fromarray(cv2.cvtColor(q[1], cv2.COLOR_BGR2RGB)) for q in raw_qs]
            rs_all, vn_all, uvs_all = depth_ext.extract_rays_and_callouts_batch(
                pils, f_w=f_w_80, V=9, dv_deg=10.0, batch_size=16, calibrate_focal=(not scale_free)
            )
            for qi, (sig, im_bgr, gx_gt, gy_gt, yaw_gt) in enumerate(raw_qs):
                q_items.append({
                    "sig": sig,
                    "gx_gt": gx_gt,
                    "gy_gt": gy_gt,
                    "yaw_gt": yaw_gt,
                    "rays": rs_all[qi],
                    "v_norm": vn_all[qi],
                })
                if use_vlm:
                    vlm_jobs.append((sig, im_bgr, cfp.predicates, uvs_all[qi]))

        scene_bundles.append((sc_dir.name, cfp, q_items))

    del depth_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"Prepared {len(scene_bundles)} Structured3D ({mode}/{backbone}/sf={scale_free}) scenes, "
        f"{sum(len(q) for _, _, q in scene_bundles)} queries in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Phase 2: Single-prefill VLM sensing (0 CLIPSeg, 0 generated tokens, exact sample-aligned callouts `A..I`!)
    vlm_cache_map: Dict[str, Dict[str, Any]] = {}
    critic = FloorplanVLMCritic(model_name=vlm_model, cache_dir=cache_dir) if use_vlm else None
    if critic is not None and vlm_jobs:
        tv = time.perf_counter()
        if critic.is_local_qwen():
            for sig, im_b, pr_b, uv_b in vlm_jobs:
                vlm_cache_map[sig] = critic.sense_compiled(im_b, pr_b, ray_uvs=uv_b, sig=sig)
        else:
            with ThreadPoolExecutor(max_workers=vlm_workers) as pool:
                for (sig, _, _, _), res in zip(
                    vlm_jobs, pool.map(lambda j: critic.sense_compiled(j[1], j[2], ray_uvs=j[3], sig=j[0]), vlm_jobs)
                ):
                    vlm_cache_map[sig] = res
        print(f"Fetched {len(vlm_cache_map)} VLM ({vlm_model}) compiled observations in {time.perf_counter()-tv:.1f}s", flush=True)
        critic.unload_local_vlm()

    # Phase 3: Unified Scale-Covariant Ray + Map-Prior Bayes Log-Odds Fusion
    errs_geom, errs_surf, errs_zone_sec, errs_full, errs_o6 = [], [], [], [], []
    raw_errs_dump: List[Dict[str, Any]] = []
    metric_res_m = 0.10

    for idx_s, (sc_name, cfp, q_items) in enumerate(scene_bundles):
        for q in q_items:
            sig, gx_gt, gy_gt, yaw_gt = q["sig"], q["gx_gt"], q["gy_gt"], q["yaw_gt"]
            if mode == "pano360":
                ll_surf_sem = torch.zeros_like(cfp.desdf_cu)
                ll_sec_sem = torch.zeros_like(cfp.desdf_cu)
                vo_room = vlm_cache_map.get(f"{sig}_room", {"surf_p4": np.zeros((0, 4), dtype=np.float32), "preds": {}})
                z_vol = 2.0 * compute_compiled_semantic_ll(
                    cfp, vo_room, w_zone=w_zone, use_surf_rays=False, use_zones=True, use_sectors=False
                )
                rays36 = np.zeros(36, dtype=np.float32)
                ww36_g, wo36_g = np.zeros(36, dtype=np.float32), np.zeros(36, dtype=np.float32)
                ww36_v, wo36_v = np.zeros(36, dtype=np.float32), np.zeros(36, dtype=np.float32)
                for kv in range(4):
                    sh = -kv * 9
                    vo_v = vlm_cache_map.get(f"{sig}_v{kv}")
                    ww_g, wo_g = combine_ray_physics(q["v_norm"][kv], None)
                    ww_v, wo_v = combine_ray_physics(q["v_norm"][kv], vo_v["surf_p4"] if vo_v else None)
                    rf_kv = np.flip(q["rays"][kv])
                    wwg_kv, wog_kv = np.flip(ww_g), np.flip(wo_g)
                    wwv_kv, wov_kv = np.flip(ww_v), np.flip(wo_v)
                    for vi in range(9):
                        b36 = (9 * kv - 4 + vi) % 36
                        rays36[b36] = rf_kv[vi]
                        ww36_g[b36], wo36_g[b36] = wwg_kv[vi], wog_kv[vi]
                        ww36_v[b36], wo36_v[b36] = wwv_kv[vi], wov_kv[vi]
                    if vo_v is not None:
                        s_ray_v = compute_compiled_semantic_ll(
                            cfp, vo_v, w_surf_ray=w_surf, use_surf_rays=True, use_zones=False, use_sectors=False
                        )
                        sec_v = compute_compiled_semantic_ll(
                            cfp, vo_v, w_sector=w_sector, use_surf_rays=False, use_zones=False, use_sectors=True
                        )
                        ll_surf_sem = ll_surf_sem + torch.roll(s_ray_v, shifts=sh, dims=2)
                        ll_sec_sem = ll_sec_sem + torch.roll(sec_v, shifts=sh, dims=2)
                lg_g36, _ = compute_scale_covariant_ray_ll(
                    cfp, rays36, w_wall=ww36_g, w_opaque=wo36_g, flip_rays=False, beta_s=beta_s
                )
                lg_v36, _ = compute_scale_covariant_ray_ll(
                    cfp, rays36, w_wall=ww36_v, w_opaque=wo36_v, flip_rays=False, beta_s=beta_s
                )
                ll_geom = 4.0 * lg_g36
                ll_phys36 = 4.0 * lg_v36
                ll_surf = ll_phys36 + ll_surf_sem
                ll_zsec = ll_phys36 + ll_sec_sem + (z_vol if use_vlm else 0.0)
                ll_full = ll_phys36 + ll_surf_sem + ll_sec_sem + (z_vol if use_vlm else 0.0)
            else:
                ww_g, wo_g = combine_ray_physics(q["v_norm"], None)
                ll_geom, _ = compute_scale_covariant_ray_ll(cfp, q["rays"], w_wall=ww_g, w_opaque=wo_g, beta_s=beta_s)
                vo = vlm_cache_map.get(sig)
                if vo is not None:
                    ww_v, wo_v = combine_ray_physics(q["v_norm"], vo["surf_p4"])
                    ll_phys, _ = compute_scale_covariant_ray_ll(cfp, q["rays"], w_wall=ww_v, w_opaque=wo_v, beta_s=beta_s)
                    s_ray = compute_compiled_semantic_ll(
                        cfp, vo, w_surf_ray=w_surf, use_surf_rays=True, use_zones=False, use_sectors=False
                    )
                    s_zs = compute_compiled_semantic_ll(
                        cfp, vo, w_zone=w_zone, w_sector=w_sector, use_surf_rays=False, use_zones=True, use_sectors=True
                    )
                    ll_surf = ll_phys + s_ray
                    ll_zsec = ll_phys + s_zs
                    ll_full = ll_phys + s_ray + s_zs
                else:
                    ll_surf = ll_geom
                    ll_zsec = ll_geom
                    ll_full = ll_geom

            def _e(vol: torch.Tensor, top_k: int = 1) -> List[Tuple[float, float]]:
                cs = extract_topk_modes(vol, top_k=top_k, nms_radius_cells=10, min_ang_sep_bins=5, occ_mask=cfp.free_mask)
                return [
                    (
                        float(np.hypot(c["x_cell"] - gx_gt, c["y_cell"] - gy_gt) * metric_res_m),
                        float(min((c["theta"] - yaw_gt) % (2.0 * np.pi), 2.0 * np.pi - ((c["theta"] - yaw_gt) % (2.0 * np.pi))) * 180.0 / np.pi),
                    )
                    for c in cs
                ]

            eg = _e(ll_geom, 1)[0]
            es = _e(ll_surf, 1)[0]
            ez = _e(ll_zsec, 1)[0]
            c6 = _e(ll_full, 6)
            ef = c6[0]
            eo = min(c6, key=lambda e: e[0] + (0.0 if e[1] < 30.0 else 5.0))
            errs_geom.append(eg)
            errs_surf.append(es)
            errs_zone_sec.append(ez)
            errs_full.append(ef)
            errs_o6.append(eo)
            raw_errs_dump.append({"sig": sig, "geom": eg, "surf": es, "zsec": ez, "full": ef, "o6": eo})

        if (idx_s + 1) % 20 == 0 or (idx_s + 1) == len(scene_bundles):
            sg, ss, sz, sf = (
                summarize_pose_errors(errs_geom),
                summarize_pose_errors(errs_surf),
                summarize_pose_errors(errs_zone_sec),
                summarize_pose_errors(errs_full),
            )
            print(
                f"[S3D/{mode}/{backbone}/sf={scale_free} {idx_s+1:3d}/{len(scene_bundles)} | n={sg['n']:4d}] "
                f"GeomNorm={sg['SR_1m30deg']:5.1f}% | +VLMSurf={ss['SR_1m30deg']:5.1f}% | "
                f"+ZoneSec={sz['SR_1m30deg']:5.1f}% | PlanMap={sf['SR_1m30deg']:5.1f}% (0.5m={sf['SR_0.5m']:5.1f}%, 1.0m={sf['SR_1.0m']:5.1f}%)",
                flush=True,
            )

    summary: Dict[str, Any] = {
        "benchmark": f"Structured3D_{mode}_v2",
        "backbone": backbone,
        "scale_free": scale_free,
        "map_scale_factor": map_scale_factor,
        "n_scenes": len(scene_bundles),
        "vlm_model": vlm_model if use_vlm else "none",
        "vlm_calls": critic.calls if critic else 0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "1_geom_norm_only": summarize_pose_errors(errs_geom),
        "2_plus_vlm_callout_surf": summarize_pose_errors(errs_surf),
        "3_plus_compiled_zone_sec": summarize_pose_errors(errs_zone_sec),
        "4_planmap_full_ours": summarize_pose_errors(errs_full),
        "oracle_top6": summarize_pose_errors(errs_o6),
    }
    if num_shards > 1:
        summary["shard"] = shard
        summary["num_shards"] = num_shards
        summary["records"] = raw_errs_dump
    print(f"\n=== FINAL Structured3D v2 ({mode}, {backbone}, {vlm_model}, sf={scale_free}) SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/dev/shm/s3d_persp16"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("vlm_cache_v2"))
    ap.add_argument("--backbone", type=str, choices=["depth_pro", "dav2"], default="depth_pro")
    ap.add_argument("--max-scenes", type=int, default=150)
    ap.add_argument("--views-per-room", type=int, default=1)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3.8-27B")
    ap.add_argument("--mode", type=str, choices=["persp80", "pano360"], default="persp80")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--w-surf", type=float, default=0.35)
    ap.add_argument("--w-zone", type=float, default=0.95)
    ap.add_argument("--w-sector", type=float, default=0.50)
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--scale-free", action="store_true")
    ap.add_argument("--map-scale-factor", type=float, default=1.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    eval_s3d(
        args.data_root,
        args.out_json,
        args.cache_dir,
        backbone=args.backbone,
        max_scenes=args.max_scenes,
        views_per_room=args.views_per_room,
        vlm_model=args.vlm_model,
        vlm_workers=args.workers,
        w_surf=args.w_surf,
        w_zone=args.w_zone,
        w_sector=args.w_sector,
        use_vlm=(not args.no_vlm),
        mode=args.mode,
        scale_free=args.scale_free,
        map_scale_factor=args.map_scale_factor,
        shard=args.shard,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    main()
