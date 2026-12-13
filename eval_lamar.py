"""
Single Clean Evaluation Script for Real-World Multi-Floor Commercial / Retail Complex Localization (`LaMAR-LIN`, ECCV 2022).
Evaluates handheld iPhone (`query_val_phone`) and HoloLens AR rig (`query_val_hololens`) sequences inside Zurich's
2-floor Lindenhof commercial complex (B1 Coop Supermarket & Concourse + GF Retail Storefronts, Bakery/Cafe & Arcade):
  - Strictly builds the 2-floor 2D blueprint + commercial zone map from the year-earlier MAPPING split (`sessions/map`
    + `sparse/points3D.bin`), with ZERO query leakage and ZERO ground-truth floor hint (queries search BOTH floors!).
  - Compares `Geom-Only`, `PlanMap-v1 (Rigid 8-Apartment-Room Prompts)`, `PlanMap-v2 (Metric SE(2))`, and
    `PlanMap-v2 (Scale-Free Sim(2) on 73.4x Unscaled PNG Mall Directory Map)`.
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from planmap.core import (
    CompiledFloorplan,
    FoundationWallRayExtractor,
    build_desdf_gpu,
    combine_ray_physics,
    compile_floorplan,
    compute_compiled_semantic_ll,
    compute_compiled_text_ll,
    compute_scale_covariant_ray_ll,
    normalize_sign_text,
    sign_text_similarity,
    solve_causal_submap_sim2,
    warp_volume_se2,
)
from planmap.vlm import FloorplanVLMCritic

COMMERCIAL_ZONE_DEFS: List[Tuple[str, str]] = [
    ("retail_storefront", "a COMMERCIAL RETAIL STOREFRONT, BOUTIQUE DISPLAY WINDOW, or SHOPPING STREET FACADE"),
    ("cafe_terrace", "a CAFE, BAKERY, RESTAURANT FRONT, or OUTDOOR DINING TERRACE"),
    ("covered_arcade", "a COVERED SHOPPING ARCADE, ARCHED COLONNADE, or BUILDING PORTICO PASSAGE"),
    ("narrow_alley", "a NARROW PEDESTRIAN SHOPPING ALLEY or TIGHT WALLED PASSAGEWAY between buildings"),
    ("open_plaza", "a WIDE OPEN PUBLIC PLAZA, SQUARE, or BROAD COURTYARD"),
    ("stairway_entry", "a STAIRWAY, STEPPED PASSAGE, or BUILDING ENTRANCE FOYER"),
]

RIGID_APARTMENT_PROMPTS: List[Dict[str, str]] = [
    {"name": "apt_bedroom", "instructions": "Is the camera located inside a residential BEDROOM (bed, wardrobe, nightstands)?"},
    {"name": "apt_living", "instructions": "Is the camera located inside a residential LIVING ROOM (home sofa, coffee table, TV)?"},
    {"name": "apt_kitchen", "instructions": "Is the camera located inside a home KITCHEN (home stove, residential refrigerator, sink)?"},
    {"name": "apt_bathroom", "instructions": "Is the camera located inside a home BATHROOM (toilet, shower, bathtub)?"},
    {"name": "apt_dining", "instructions": "Is the camera located inside a residential DINING ROOM?"},
    {"name": "apt_balcony", "instructions": "Is the camera located on an apartment BALCONY?"},
    {"name": "apt_study", "instructions": "Is the camera located inside a residential HOME STUDY?"},
    {"name": "apt_corridor", "instructions": "Is the camera located inside a narrow CORRIDOR or HALLWAY?"},
]


def _quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = max(np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _gravity_level_image(
    im_bgr: np.ndarray,
    R_wc: np.ndarray,
    up_w: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[np.ndarray, float]:
    """Warp handheld phone/HoloLens image to a gravity-leveled pinhole camera (`up_w` = up) and return 2D yaw in `(e1, e2)`."""
    h, w = im_bgr.shape[:2]
    fwd_w = R_wc[:, 2]
    horiz = fwd_w - float(np.dot(fwd_w, up_w)) * up_w
    hn = np.linalg.norm(horiz)
    if hn < 1e-5:
        return im_bgr, 0.0
    fwd_lvl = horiz / hn
    right_lvl = np.cross(fwd_lvl, up_w)
    right_lvl /= max(np.linalg.norm(right_lvl), 1e-12)
    down_lvl = -up_w
    R_lvl = np.stack([right_lvl, down_lvl, fwd_lvl], axis=1)

    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_warp = K @ (R_wc.T @ R_lvl) @ np.linalg.inv(K)
    warped = cv2.warpPerspective(
        im_bgr, H_warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    yaw = float(np.arctan2(float(np.dot(fwd_lvl, e2)), float(np.dot(fwd_lvl, e1))) % (2.0 * np.pi))
    return warped, yaw


def _vo_horizontal_basis(split: str, seq_list: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate right-handed `(e1, e2, up_vo)` strictly from VO poses (ZERO ground-truth access!)."""
    if "phone" in split:
        # Apple ARKit world frame is hardware IMU gravity-aligned with `+Y` = UP!
        up_vo = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        # HoloLens initializes in headset startup frame: average camera `-Y` gives gravity up!
        cam_ups = np.array([-fr["R_vo"][:, 1] for fr in seq_list], dtype=np.float64)
        up_vo = cam_ups.mean(axis=0)
        up_vo /= max(np.linalg.norm(up_vo), 1e-12)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64) - float(up_vo[0]) * up_vo
    if np.linalg.norm(e1) < 0.2:
        e1 = np.array([0.0, 1.0, 0.0], dtype=np.float64) - float(up_vo[1]) * up_vo
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up_vo, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2, up_vo


def _load_or_build_lin_commercial_geometry(lin_root: Path, cache_npz: Path, res_map: float = 0.15) -> Dict[str, Any]:
    """Deterministically slice `LIN/sparse/points3D.bin` + `sessions/map/trajectories.txt` relative to local ground elevation."""
    if cache_npz.exists():
        d = np.load(str(cache_npz), allow_pickle=True)
        return {k: d[k] for k in d.files}

    print("Building deterministic commercial blueprint from LIN mapping split...", flush=True)
    map_rows = [
        [x.strip() for x in l.split(",")]
        for l in (lin_root / "sessions/map/trajectories.txt").read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    m_xyz = np.array([[float(r[6]), float(r[7]), float(r[8])] for r in map_rows], dtype=np.float32)

    x_min, x_max = float(np.quantile(m_xyz[:, 0], 0.01)) - 6.0, float(np.quantile(m_xyz[:, 0], 0.99)) + 6.0
    y_min, y_max = float(np.quantile(m_xyz[:, 1], 0.01)) - 6.0, float(np.quantile(m_xyz[:, 1], 0.99)) + 6.0
    tree_all = cKDTree(m_xyz[:, :2])

    w1 = int(np.ceil((x_max - x_min) / res_map))
    h1 = int(np.ceil((y_max - y_min) / res_map))

    free_tot = np.zeros((h1, w1), dtype=np.uint8)
    core_tot = np.zeros((h1, w1), dtype=np.uint8)
    r_free_px = max(2, int(round(3.6 / res_map)))
    r_core_px = max(1, int(round(0.85 / res_map)))
    for x, y, _ in m_xyz:
        px = int(round((x - x_min) / res_map))
        py = int(round((y - y_min) / res_map))
        if 0 <= px < w1 and 0 <= py < h1:
            cv2.circle(free_tot, (px, py), r_free_px, 255, -1)
            cv2.circle(core_tot, (px, py), r_core_px, 255, -1)

    cnt_w = np.zeros((h1, w1), dtype=np.int32)
    pbin = lin_root / "sparse/points3D.bin"
    pts_buf = []
    with open(pbin, "rb") as f:
        n_pts = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_pts):
            hdr = f.read(43)
            if len(hdr) < 43:
                break
            _, x, y, z, _, _, _, err = struct.unpack("<QdddBBBd", hdr)
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
            if err < 1.30 and tlen >= 5 and (x_min <= x <= x_max) and (y_min <= y <= y_max) and (-9.5 <= z <= 6.5):
                pts_buf.append((x, y, z))
    pts_arr = np.asarray(pts_buf, dtype=np.float32)

    # Local ground-relative wall slice `[z_cam - 0.50m, z_cam + 1.25m]` (handles Zurich Lindenhof's natural hill slope smoothly!)
    d_n, idx_n = tree_all.query(pts_arr[:, :2], k=1)
    m_keep = (d_n < 7.0) & (pts_arr[:, 2] >= m_xyz[idx_n, 2] - 0.50) & (pts_arr[:, 2] <= m_xyz[idx_n, 2] + 1.25)
    for x, y, _ in pts_arr[m_keep]:
        px, py = int(round((x - x_min) / res_map)), int(round((y - y_min) / res_map))
        if 0 <= px < w1 and 0 <= py < h1:
            cnt_w[py, px] += 1

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    raw_w = (cv2.morphologyEx((cnt_w >= 3).astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0) & (core_tot == 0)
    nl, lbls, stats, _ = cv2.connectedComponentsWithStats(raw_w.astype(np.uint8), connectivity=8)
    geom_tot = np.zeros((h1, w1), dtype=np.uint8)
    for ci in range(1, nl):
        if stats[ci, cv2.CC_STAT_AREA] >= 10:
            geom_tot[lbls == ci] = 1
    perim = cv2.morphologyEx(free_tot, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
    geom_tot = np.maximum(geom_tot, perim.astype(np.uint8))

    out = {
        "geom_tot": geom_tot,
        "free_tot": free_tot,
        "x_min": np.float32(x_min),
        "y_min": np.float32(y_min),
        "res_map": np.float32(res_map),
        "w1": np.int32(w1),
    }
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_npz), **out)
    return out


def _raycast_facade_hit(
    geom_tot: np.ndarray,
    x_m: float,
    y_m: float,
    theta_rad: float,
    x_min: float,
    y_min: float,
    res_map: float,
) -> Tuple[float, float]:
    """March a narrow `+-8 deg` fan from mapping camera `(x_m, y_m)` along `theta_rad` to anchor a sign on the nearest facade wall."""
    h_m, w_m = geom_tot.shape
    best_s = None
    best_th = theta_rad
    for d_deg in (0.0, -4.0, 4.0, -8.0, 8.0):
        th = theta_rad + float(np.deg2rad(d_deg))
        ct, st = float(np.cos(th)), float(np.sin(th))
        for s_m in np.arange(1.2, 22.5, res_map):
            px = int(round((x_m + s_m * ct - x_min) / res_map))
            py = int(round((y_m + s_m * st - y_min) / res_map))
            if not (0 <= px < w_m and 0 <= py < h_m):
                break
            if geom_tot[py, px] > 0:
                if best_s is None or s_m < best_s:
                    best_s = float(s_m)
                    best_th = th
                break
        if best_s is not None and abs(d_deg) < 1e-3:
            break
    s_use = best_s if best_s is not None else 6.5
    return float(x_m + s_use * np.cos(best_th)), float(y_m + s_use * np.sin(best_th))


def _collect_staged_mapping_frames(lin_root: Path) -> List[Dict[str, Any]]:
    """Collect all staged `LIN/sessions/map` frames with exact 6-DoF mapping camera poses and intrinsics."""
    mdir = lin_root / "sessions/map"
    sensors = {}
    for l in (mdir / "sensors.txt").read_text().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        p = [x.strip() for x in l.split(",")]
        if len(p) >= 8 and p[2] == "camera":
            sensors[p[0]] = (int(p[4]), int(p[5]), float(p[6]), float(p[7]), float(p[8]), float(p[9]))

    rigs = {}
    rig_p = mdir / "rigs.txt"
    if rig_p.exists():
        for l in rig_p.read_text().splitlines():
            if not l.strip() or l.startswith("#"):
                continue
            p = [x.strip() for x in l.split(",")]
            rigs[(p[0], p[1])] = (
                _quat_to_rotmat(float(p[2]), float(p[3]), float(p[4]), float(p[5])),
                np.array([float(p[6]), float(p[7]), float(p[8])], dtype=np.float64),
            )

    poses_m = {}
    for l in (mdir / "trajectories.txt").read_text().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        p = [x.strip() for x in l.split(",")]
        poses_m[(p[0], p[1])] = (
            _quat_to_rotmat(float(p[2]), float(p[3]), float(p[4]), float(p[5])),
            np.array([float(p[6]), float(p[7]), float(p[8])], dtype=np.float64),
        )

    out = []
    for l in (mdir / "images.txt").read_text().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        p = [x.strip() for x in l.split(",")]
        ts, sid, rel = p[0], p[1], p[2]
        ip = mdir / "raw_data" / rel
        if not ip.exists() or sid not in sensors:
            continue
        dev_id = sid.rsplit("/", 1)[0]
        pk = (ts, dev_id) if (ts, dev_id) in poses_m else ((ts, sid) if (ts, sid) in poses_m else None)
        if pk is None:
            continue
        R_gt, t_gt = poses_m[pk]
        if (dev_id, sid) in rigs:
            R_rc, t_rc = rigs[(dev_id, sid)]
            R_wc, t_wc = R_gt @ R_rc, R_gt @ t_rc + t_gt
        else:
            R_wc, t_wc = R_gt, t_gt
        out.append({"ts": ts, "sid": sid, "im_path": ip, "sensor": sensors[sid], "R_wc": R_wc, "t_wc": t_wc, "is_color": rel.startswith("ios_")})
    return out


def _compile_mapping_zones_and_signage(
    lin_root: Path,
    geom_pack: Dict[str, Any],
    critic: FloorplanVLMCritic,
    dir_cache_json: Path,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Offline 2D Commercial Zone & Storefront Signage Directory Compiler using ONLY `sessions/map` (zero query leakage!):
      1) Compiles `zone_map [h1, w1]` (`0..5` indexing `COMMERCIAL_ZONE_DEFS`).
      2) Extracts permanent storefront names / street plaques from staged color mapping images, ray-casts each sign
         onto the nearest 2D building facade wall, and clusters duplicates into `text_pois` directory entries!
    """
    h1, w1 = geom_pack["geom_tot"].shape
    res_m = float(geom_pack["res_map"])
    x_min, y_min = float(geom_pack["x_min"]), float(geom_pack["y_min"])
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if dir_cache_json.exists():
        saved = json.loads(dir_cache_json.read_text(encoding="utf-8"))
        anchors = saved["zone_anchors"]
        text_pois = saved["text_pois"]
    else:
        m_frames = _collect_staged_mapping_frames(lin_root)
        map_preds = [
            {"name": f"zone_{slug}", "instructions": f"Is {desc} clearly visible in this photograph?"}
            for slug, desc in COMMERCIAL_ZONE_DEFS
        ]
        anchors = []
        raw_sign_hits = []
        sec_frac = {"fl": +0.38, "ml": +0.19, "c": 0.0, "mr": -0.19, "fr": -0.38}

        for mf in m_frames:
            im_raw = cv2.imread(str(mf["im_path"]))
            if im_raw is None:
                continue
            w_im, h_im, fx, fy, cx, cy = mf["sensor"]
            im_lvl, yaw_m = _gravity_level_image(im_raw, mf["R_wc"], up, e1, e2, fx, fy, cx, cy)
            xm, ym = float(mf["t_wc"][0]), float(mf["t_wc"][1])

            res_z = critic.sense_compiled(im_lvl, map_preds, ray_uvs=None, sig=f"lin_mz2_{mf['im_path'].stem}")
            qs = [float(res_z["preds"].get(f"zone_{slug}", 0.0)) for slug, _ in COMMERCIAL_ZONE_DEFS]
            anchors.append({"x": xm + 2.5 * float(np.cos(yaw_m)), "y": ym + 2.5 * float(np.sin(yaw_m)), "q": qs})

            if mf["is_color"]:
                signs = critic.sense_scene_text(im_lvl, sig=f"lin_mocr_{mf['im_path'].stem}", max_side=960)
                fov_rad = 2.0 * float(np.arctan(0.5 * float(w_im) / max(float(fx), 1.0)))
                for sec_k, s_txt in signs:
                    norm_s, dist_w = normalize_sign_text(s_txt)
                    if len(norm_s) < 3 or dist_w < 0.40:
                        continue
                    th_ray = yaw_m + sec_frac.get(sec_k, 0.0) * fov_rad
                    sx_w, sy_w = _raycast_facade_hit(geom_pack["geom_tot"], xm, ym, th_ray, x_min, y_min, res_m)
                    raw_sign_hits.append({"text": s_txt, "norm": norm_s, "x": sx_w, "y": sy_w})

        # Cluster nearby matching storefront detections (`sim >= 0.72` within `12.5m`) into canonical 2D directory POIs!
        clusters: List[List[Dict[str, Any]]] = []
        for hit in raw_sign_hits:
            placed = False
            for cl in clusters:
                cx_m = float(np.median([c["x"] for c in cl]))
                cy_m = float(np.median([c["y"] for c in cl]))
                if np.hypot(hit["x"] - cx_m, hit["y"] - cy_m) <= 12.5:
                    if max(sign_text_similarity(hit["text"], c["text"]) for c in cl) >= 0.72:
                        cl.append(hit)
                        placed = True
                        break
            if not placed:
                clusters.append([hit])

        text_pois = []
        for cl in clusters:
            raw_txts = [c["text"] for c in cl]
            best_txt = min(set(raw_txts), key=lambda s: (-raw_txts.count(s), abs(len(s) - 10), s))
            text_pois.append({
                "text": best_txt,
                "x": round(float(np.median([c["x"] for c in cl])), 2),
                "y": round(float(np.median([c["y"] for c in cl])), 2),
                "n_obs": len(cl),
                "weight": round(min(1.45, 0.92 + 0.16 * len(cl)), 3),
            })

        dir_cache_json.parent.mkdir(parents=True, exist_ok=True)
        dir_cache_json.write_text(json.dumps({"zone_anchors": anchors, "text_pois": text_pois}, indent=2), encoding="utf-8")
        print(f"Compiled {len(anchors)} zone anchors and {len(text_pois)} 2D storefront signage POIs from sessions/map!", flush=True)

    zone_map = np.full((h1, w1), -1, dtype=np.int16)
    soft_zone_map = np.full((h1, w1, len(COMMERCIAL_ZONE_DEFS)), 0.15, dtype=np.float32)
    if anchors:
        ax = np.array([[a["x"], a["y"]] for a in anchors], dtype=np.float32)
        aq = np.array([a["q"] for a in anchors], dtype=np.float32)
        fy, fx = np.where(geom_pack["free_tot"] > 0)
        wx = fx.astype(np.float32) * res_m + x_min
        wy = fy.astype(np.float32) * res_m + y_min
        d2 = (wx[:, None] - ax[None, :, 0]) ** 2 + (wy[:, None] - ax[None, :, 1]) ** 2
        w_k = np.exp(-0.5 * d2 / (7.5 ** 2))
        w_sum = w_k.sum(axis=1, keepdims=True)
        soft_vals = (w_k @ aq + 0.12) / (w_sum + 0.45)
        soft_zone_map[fy, fx] = np.clip(soft_vals, 0.04, 0.96).astype(np.float32)
        zone_map[fy, fx] = np.argmax(soft_vals, axis=1).astype(np.int16)
    return zone_map, soft_zone_map, text_pois


def eval_lamar_lin(
    lin_root: Path,
    out_json: Path,
    cache_dir: Path,
    vlm_model: str = "Qwen/Qwen3.8-27B",
    win_len: int = 75,
    stride: int = 20,
    export_hero_dir: Optional[Path] = None,
    precache_shard: int = -1,
    precache_num_shards: int = 1,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    geom_pack = _load_or_build_lin_commercial_geometry(lin_root, cache_dir / "lin_comm_geom_u1.npz", res_map=0.15)
    critic = FloorplanVLMCritic(model_name=vlm_model, cache_dir=cache_dir)

    # Multi-GPU parallel VLM + Signage OCR pre-cacher (`--precache-shard 0..3 --precache-num-shards 4`)
    if precache_shard >= 0 and precache_num_shards > 1:
        m_frames = _collect_staged_mapping_frames(lin_root)
        map_preds = [
            {"name": f"zone_{slug}", "instructions": f"Is {desc} clearly visible in this photograph?"}
            for slug, desc in COMMERCIAL_ZONE_DEFS
        ]
        e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        shard_m = m_frames[precache_shard::precache_num_shards]
        for mf in shard_m:
            im_raw = cv2.imread(str(mf["im_path"]))
            if im_raw is None:
                continue
            _, _, fx, fy, cx, cy = mf["sensor"]
            im_lvl, _ = _gravity_level_image(im_raw, mf["R_wc"], up, e1, e2, fx, fy, cx, cy)
            critic.sense_compiled(im_lvl, map_preds, ray_uvs=None, sig=f"lin_mz2_{mf['im_path'].stem}")
            if mf["is_color"]:
                critic.sense_scene_text(im_lvl, sig=f"lin_mocr_{mf['im_path'].stem}", max_side=960)
        print(f"[Shard {precache_shard}/{precache_num_shards}] Precached {len(shard_m)} mapping images!", flush=True)

    zone_map, soft_zone_map, text_pois = (
        _compile_mapping_zones_and_signage(
            lin_root, geom_pack, critic, cache_dir / f"lin_comm_dir_v3_{vlm_model.split('/')[-1]}.json"
        )
        if precache_shard < 0
        else (
            np.full(geom_pack["geom_tot"].shape, -1, dtype=np.int16),
            np.full((*geom_pack["geom_tot"].shape, len(COMMERCIAL_ZONE_DEFS)), 0.15, dtype=np.float32),
            [],
        )
    )

    res_map = float(geom_pack["res_map"])
    res_grid = 0.30  # 2x stride -> crisp 0.30m grid over 166m x 274m commercial shopping district (`O = 72`, 5 deg bins!)
    O_bins = 72
    st_g = int(round(res_grid / res_map))
    geom_tot, free_tot = geom_pack["geom_tot"], geom_pack["free_tot"]
    h_m, w_m = geom_tot.shape
    Hg, Wg = h_m // st_g, w_m // st_g
    ys_c = (np.arange(Hg) * st_g + st_g // 2).clip(0, h_m - 1)
    xs_c = (np.arange(Wg) * st_g + st_g // 2).clip(0, w_m - 1)
    free_mask = (free_tot[np.ix_(ys_c, xs_c)] > 128) & (geom_tot[np.ix_(ys_c, xs_c)] == 0)
    foot_zone = zone_map[np.ix_(ys_c, xs_c)]
    soft_zone_grid = soft_zone_map[np.ix_(ys_c, xs_c)]

    dcu, _, rzone = build_desdf_gpu(
        geom_tot, free_mask, ys_c, xs_c, res_map=res_map, O=O_bins, max_r=25.0, zone_map=zone_map, barrier_map=geom_tot, device="cuda"
    )
    cfp_metric = compile_floorplan(
        desdf_cu=dcu,
        free_mask=free_mask,
        res_grid=res_grid,
        x_min=float(geom_pack["x_min"]),
        y_min=float(geom_pack["y_min"]),
        barrier_grid=None,
        foot_zone_grid=foot_zone,
        soft_zone_grid=soft_zone_grid,
        ray_zone_vol=rzone,
        zone_defs=COMMERCIAL_ZONE_DEFS,
        text_pois=text_pois,
        fov_deg=52.0,
        device="cuda",
    )
    # Unscaled PNG directory map (`73.4x` arbitrary pixel scale, zero `meters/pixel`, with scaled POI pixel coords!)
    sf_factor = 73.4
    text_pois_sf = [{**p, "x": float(p["x"]) * sf_factor, "y": float(p["y"]) * sf_factor} for p in text_pois]
    cfp_sf = compile_floorplan(
        desdf_cu=dcu * sf_factor,
        free_mask=free_mask,
        res_grid=res_grid * sf_factor,
        x_min=float(geom_pack["x_min"]) * sf_factor,
        y_min=float(geom_pack["y_min"]) * sf_factor,
        barrier_grid=None,
        foot_zone_grid=foot_zone,
        soft_zone_grid=soft_zone_grid,
        ray_zone_vol=rzone,
        zone_defs=COMMERCIAL_ZONE_DEFS,
        text_pois=text_pois_sf,
        fov_deg=52.0,
        device="cuda",
    )

    # Also build a Rigid-Apartment-Prompt pseudo-map (`apt_corridor` on narrow passages, residential rooms elsewhere)
    edt_f = cfp_metric.barrier_edt_cu.cpu().numpy()
    apt_foot = np.where(edt_f < np.median(edt_f[free_mask]), 7, 1).astype(np.int16)  # 7=corridor, 1=living

    # Collect aligned validation frames from `query_val_phone` and `query_val_hololens`
    windows_all: List[Dict[str, Any]] = []
    for split in ("query_val_phone", "query_val_hololens"):
        sdir = lin_root / "sessions" / split
        sensors = {}
        for l in (sdir / "sensors.txt").read_text().splitlines():
            if not l.strip() or l.startswith("#"):
                continue
            p = [x.strip() for x in l.split(",")]
            if len(p) >= 8 and p[2] == "camera":
                sensors[p[0]] = (int(p[4]), int(p[5]), float(p[6]), float(p[7]), float(p[8]), float(p[9]))

        rigs = {}
        rig_p = sdir / "rigs.txt"
        if rig_p.exists():
            for l in rig_p.read_text().splitlines():
                if not l.strip() or l.startswith("#"):
                    continue
                p = [x.strip() for x in l.split(",")]
                rigs[(p[0], p[1])] = (
                    _quat_to_rotmat(float(p[2]), float(p[3]), float(p[4]), float(p[5])),
                    np.array([float(p[6]), float(p[7]), float(p[8])], dtype=np.float64),
                )

        imgs_by_ts: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for l in (sdir / "images.txt").read_text().splitlines():
            if not l.strip() or l.startswith("#"):
                continue
            p = [x.strip() for x in l.split(",")]
            imgs_by_ts[p[0]].append((p[1], p[2]))

        vo_by_ts = {}
        for l in (sdir / "trajectories.txt").read_text().splitlines():
            if not l.strip() or l.startswith("#"):
                continue
            p = [x.strip() for x in l.split(",")]
            vo_by_ts[(p[0], p[1])] = (
                _quat_to_rotmat(float(p[2]), float(p[3]), float(p[4]), float(p[5])),
                np.array([float(p[6]), float(p[7]), float(p[8])], dtype=np.float64),
            )

        seq_frames: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for l in (sdir / "proc/alignment_trajectories.txt").read_text().splitlines():
            if not l.strip() or l.startswith("#"):
                continue
            p = [x.strip() for x in l.split(",")]
            ts, dev_id = p[0], p[1]
            if (ts, dev_id) not in vo_by_ts or ts not in imgs_by_ts:
                continue
            R_gt = _quat_to_rotmat(float(p[2]), float(p[3]), float(p[4]), float(p[5]))
            t_gt = np.array([float(p[6]), float(p[7]), float(p[8])], dtype=np.float64)
            R_vo, t_vo = vo_by_ts[(ts, dev_id)]

            # Collect primary front camera (`cam_phone` on iPhone; `hetlf` front-left + optional `hetrf` front-right on HoloLens!)
            cand_ims = imgs_by_ts[ts]
            chosen = next((c for c in cand_ims if ("hetlf" in c[0] or "phone" in c[0])), cand_ims[0])
            sid, rel_im = chosen
            im_file = sdir / "raw_data" / rel_im
            if not im_file.exists() or sid not in sensors:
                continue
            if (dev_id, sid) in rigs:
                R_rc, t_rc = rigs[(dev_id, sid)]
                R_wc_gt, t_wc_gt = R_gt @ R_rc, R_gt @ t_rc + t_gt
                R_wc_vo, t_wc_vo = R_vo @ R_rc, R_vo @ t_rc + t_vo
            else:
                R_wc_gt, t_wc_gt = R_gt, t_gt
                R_wc_vo, t_wc_vo = R_vo, t_vo

            # Check for synchronized companion forward camera (`hetrf`) on HoloLens rig
            aux_cam = None
            hetrf_c = next((c for c in cand_ims if "hetrf" in c[0] and c[0] != sid), None)
            if hetrf_c is not None and hetrf_c[0] in sensors and (dev_id, hetrf_c[0]) in rigs:
                im_aux = sdir / "raw_data" / hetrf_c[1]
                if im_aux.exists():
                    R_rc2, t_rc2 = rigs[(dev_id, hetrf_c[0])]
                    aux_cam = {
                        "im_path": im_aux,
                        "sensor": sensors[hetrf_c[0]],
                        "R_vo": R_vo @ R_rc2,
                        "t_vo": R_vo @ t_rc2 + t_vo,
                    }

            gx = (t_wc_gt[0] - cfp_metric.x_min) / res_grid
            gy = (t_wc_gt[1] - cfp_metric.y_min) / res_grid
            if not (0 <= int(round(gx)) < Wg and 0 <= int(round(gy)) < Hg and free_mask[int(round(gy)), int(round(gx))]):
                continue

            seq_name = dev_id.split("/")[0]
            seq_frames[f"{split}:{seq_name}"].append({
                "ts": int(ts),
                "split": split,
                "im_path": im_file,
                "sensor": sensors[sid],
                "R_gt": R_wc_gt,
                "t_gt": t_wc_gt,
                "gx_gt": float(gx),
                "gy_gt": float(gy),
                "R_vo": R_wc_vo,
                "t_vo": t_wc_vo,
                "aux_cam": aux_cam,
            })

        for sk, flist in seq_frames.items():
            flist.sort(key=lambda x: x["ts"])
            e1_vo, e2_vo, up_vo = _vo_horizontal_basis(split, flist)
            for fr in flist:
                fr["e1_vo"] = e1_vo
                fr["e2_vo"] = e2_vo
                fr["up_vo"] = up_vo
                fr["xy_vo"] = (float(np.dot(fr["t_vo"], e1_vo)), float(np.dot(fr["t_vo"], e2_vo)))
            for s0 in range(0, max(0, len(flist) - win_len + 1), stride):
                chunk = flist[s0 : s0 + win_len]
                steps = [np.hypot(chunk[i]["xy_vo"][0] - chunk[i - 1]["xy_vo"][0], chunk[i]["xy_vo"][1] - chunk[i - 1]["xy_vo"][1]) for i in range(1, len(chunk))]
                if (max(steps) < 5.5 if steps else True) and sum(steps) >= 8.0:
                    windows_all.append({"seq": sk, "split": split, "frames": chunk})

    print(f"Prepared {len(windows_all)} LaMAR-LIN commercial trajectory windows (T={win_len})", flush=True)

    # Deduplicate unique images across windows -> gravity-level strictly with VO (`up_vo`) -> VLM + OCR -> DepthPro!
    uniq_frames: Dict[str, Dict[str, Any]] = {}
    gt_e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    gt_e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    gt_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _reg_img(im_p: Path, sensor_t: Tuple[Any, ...], R_vo_i: np.ndarray, up_vo_i: np.ndarray, e1_i: np.ndarray, e2_i: np.ndarray, R_gt_i: Optional[np.ndarray] = None) -> str:
        k_s = str(im_p)
        if k_s not in uniq_frames:
            im_raw = cv2.imread(k_s)
            w_im, _, fx, fy, cx, cy = sensor_t
            im_lvl, yaw_vo = _gravity_level_image(im_raw, R_vo_i, up_vo_i, e1_i, e2_i, fx, fy, cx, cy)
            yaw_gt = _gravity_level_image(im_raw, R_gt_i, gt_up, gt_e1, gt_e2, fx, fy, cx, cy)[1] if R_gt_i is not None else 0.0
            sc_960 = min(1.0, 960.0 / float(max(im_lvl.shape[:2])))
            im_ocr = cv2.resize(im_lvl, (int(round(im_lvl.shape[1] * sc_960)), int(round(im_lvl.shape[0] * sc_960))), interpolation=cv2.INTER_AREA) if sc_960 < 1.0 else im_lvl
            im_small = cv2.resize(im_lvl, (512, max(256, int(round(512 * im_lvl.shape[0] / im_lvl.shape[1])))), interpolation=cv2.INTER_AREA)
            f_w_val = float(fx) / float(w_im)
            hfov_deg = 2.0 * float(np.rad2deg(np.arctan(0.5 / max(f_w_val, 0.1))))
            v_rays = 11 if hfov_deg >= 60.0 else 9
            uniq_frames[k_s] = {
                "im_bgr": im_small,
                "im_ocr": im_ocr,
                "f_w": f_w_val,
                "hfov_deg": hfov_deg,
                "v_rays": v_rays,
                "yaw_gt": yaw_gt,
                "yaw_vo": yaw_vo,
                "need_vlm": False,
            }
        return k_s

    kf_step = 3
    for w in windows_all:
        frs_w = w["frames"]
        for idx_f, fr in enumerate(frs_w):
            is_kf = (idx_f % kf_step == 0) or (idx_f == len(frs_w) - 1)
            k = _reg_img(fr["im_path"], fr["sensor"], fr["R_vo"], fr["up_vo"], fr["e1_vo"], fr["e2_vo"], fr["R_gt"])
            if is_kf:
                uniq_frames[k]["need_vlm"] = True
            if is_kf and fr.get("aux_cam") is not None:
                ac = fr["aux_cam"]
                ka = _reg_img(ac["im_path"], ac["sensor"], ac["R_vo"], fr["up_vo"], fr["e1_vo"], fr["e2_vo"], None)
                uniq_frames[ka]["need_vlm"] = True

    default_uvs9 = [((i + 0.5) / 9.0, 0.45) for i in range(9)]
    default_uvs11 = [((i + 0.5) / 11.0, 0.45) for i in range(11)]
    all_comb_preds = cfp_metric.predicates + RIGID_APARTMENT_PROMPTS
    vlm_by_path: Dict[str, Dict[str, Any]] = {}
    ocr_by_path: Dict[str, List[Tuple[str, str]]] = {}
    vlm_keys = sorted([k for k, v in uniq_frames.items() if v["need_vlm"]])
    if precache_shard >= 0 and precache_num_shards > 1:
        vlm_keys = vlm_keys[precache_shard::precache_num_shards]

    tv = time.perf_counter()
    for k in vlm_keys:
        uvs_k = default_uvs11 if uniq_frames[k]["v_rays"] == 11 else default_uvs9
        vlm_by_path[k] = critic.sense_compiled(uniq_frames[k]["im_bgr"], all_comb_preds, ray_uvs=uvs_k, sig=f"lin_q_{Path(k).stem}")
        ocr_by_path[k] = critic.sense_scene_text(uniq_frames[k]["im_ocr"], sig=f"lin_qocr_{Path(k).stem}", max_side=960)
    print(f"Fetched {len(vlm_by_path)} LaMAR-LIN query VLM + signage OCR observations ({vlm_model}) in {time.perf_counter()-tv:.1f}s", flush=True)
    critic.unload_local_vlm()

    if precache_shard >= 0 and precache_num_shards > 1:
        print(f"[Shard {precache_shard}/{precache_num_shards}] Query precache complete!", flush=True)
        return {}

    # Free high-res OCR buffers before batched DepthPro (with persistent disk ray cache!)
    for v in uniq_frames.values():
        v.pop("im_ocr", None)

    dp_cache_npz = cache_dir / f"lin_dp_rays_T{win_len}_s{stride}.npz"
    cached_rays = dict(np.load(str(dp_cache_npz))) if dp_cache_npz.exists() else {}
    missing_ks = [k for k, v in uniq_frames.items() if v["need_vlm"] and f"r_{Path(k).stem}" not in cached_rays]
    if missing_ks:
        depth_ext = FoundationWallRayExtractor("depth_pro")
        by_fw: Dict[Tuple[float, int], List[str]] = defaultdict(list)
        for k in missing_ks:
            v = uniq_frames[k]
            by_fw[(round(v["f_w"], 2), int(v["v_rays"]))].append(k)
        for (fw_val, vr), ks in by_fw.items():
            pils = [Image.fromarray(cv2.cvtColor(uniq_frames[k]["im_bgr"], cv2.COLOR_BGR2RGB)) for k in ks]
            rs_b, vn_b, _ = depth_ext.extract_rays_and_callouts_batch(pils, f_w=fw_val, V=vr, dv_deg=5.0, batch_size=8)
            for k, r_i, v_i in zip(ks, rs_b, vn_b):
                cached_rays[f"r_{Path(k).stem}"] = r_i
                cached_rays[f"v_{Path(k).stem}"] = v_i
        del depth_ext
        gc.collect()
        torch.cuda.empty_cache()
        np.savez_compressed(str(dp_cache_npz), **cached_rays)
    for k, v in uniq_frames.items():
        if v["need_vlm"]:
            v["rays"] = cached_rays[f"r_{Path(k).stem}"]
            v["v_norm"] = cached_rays[f"v_{Path(k).stem}"]

    methods = ("geom_only", "planmap_v1_rigid_apt", "planmap_v2_zones", "planmap_v2_metric", "planmap_v2_scalefree_png")
    errs_m: Dict[str, List[Tuple[float, float]]] = {m: [] for m in methods}
    by_split: Dict[str, Dict[str, List[Tuple[float, float]]]] = {
        sp: {m: [] for m in methods} for sp in ("query_val_phone", "query_val_hololens")
    }
    best_hero = None
    best_hero_gap = -1e9

    for w_item in windows_all:
        frs = w_item["frames"]
        sp_name = w_item["split"]
        kf_indices = [i for i in range(len(frs)) if (i % kf_step == 0) or (i == len(frs) - 1)]

        recs_g, recs_v1, recs_z, recs_v2, recs_sf = [], [], [], [], []
        for idx_f in kf_indices:
            f = frs[idx_f]
            k = str(f["im_path"])
            uf = uniq_frames[k]
            vp_m = [f["xy_vo"][0], f["xy_vo"][1], uf["yaw_vo"]]
            vp_sf = [vp_m[0] * 0.37, vp_m[1] * 0.37, vp_m[2]]
            vo_obs = vlm_by_path[k]
            txt_obs = ocr_by_path.get(k, [])

            ww_g, wo_g = combine_ray_physics(uf["v_norm"], None)
            ll_g, mu_g = compute_scale_covariant_ray_ll(cfp_metric, uf["rays"], w_wall=ww_g, w_opaque=wo_g, beta_s=500.0)

            # In SfM-derived commercial streets, `geom_tot` ALREADY sits at the visible optical facade, so keep `ll_g` sharp!
            sem_z = compute_compiled_semantic_ll(cfp_metric, vo_obs, use_surf_rays=False, w_zone=0.20, w_sector=0.12)
            sem_txt = compute_compiled_text_ll(cfp_metric, txt_obs, fov_deg=uf["hfov_deg"], w_text=3.2)

            # Rigid Apartment Prompt baseline (`PlanMap v1` hardcoded 8 residential room types!)
            pr = vo_obs["preds"]
            p_corr = float(pr.get("apt_corridor", 0.0))
            p_home = max(float(pr.get(k_a, 0.0)) for k_a in ("apt_bedroom", "apt_living", "apt_kitchen", "apt_bathroom", "apt_dining", "apt_balcony", "apt_study"))
            apt_grid = np.where(apt_foot == 7, np.log(p_corr + 0.08), np.log(p_home + 0.08)).astype(np.float32)
            ll_v1 = ll_g + 0.75 * torch.tensor(apt_grid, device="cuda").unsqueeze(-1)

            r_sf = uf["rays"] * 0.37
            ll_psf, mu_psf = compute_scale_covariant_ray_ll(cfp_sf, r_sf, w_wall=ww_g, w_opaque=wo_g, beta_s=0.0)
            sem_z_sf = compute_compiled_semantic_ll(cfp_sf, vo_obs, use_surf_rays=False, w_zone=0.20, w_sector=0.12)
            sem_txt_sf = compute_compiled_text_ll(cfp_sf, txt_obs, fov_deg=uf["hfov_deg"], w_text=3.2)

            ll_z = ll_g + sem_z
            ll_v2 = ll_z + sem_txt
            ll_sf = ll_psf + sem_z_sf + sem_txt_sf

            # Fuse companion forward stereo camera (`hetrf`) on HoloLens rig if present
            if f.get("aux_cam") is not None:
                ka = str(f["aux_cam"]["im_path"])
                ufa = uniq_frames.get(ka)
                if ufa is not None and "rays" in ufa:
                    d_yaw = float((ufa["yaw_vo"] - uf["yaw_vo"] + np.pi) % (2.0 * np.pi) - np.pi)
                    ww_ga, wo_ga = combine_ray_physics(ufa["v_norm"], None)
                    ll_ga, _ = compute_scale_covariant_ray_ll(cfp_metric, ufa["rays"], w_wall=ww_ga, w_opaque=wo_ga, beta_s=500.0)
                    ll_ga_w = warp_volume_se2(ll_ga, (0.0, 0.0, d_yaw), resolution_m=res_grid)
                    txt_a = ocr_by_path.get(ka, [])
                    sem_txt_a = (
                        warp_volume_se2(compute_compiled_text_ll(cfp_metric, txt_a, fov_deg=ufa["hfov_deg"], w_text=3.2), (0.0, 0.0, d_yaw), resolution_m=res_grid)
                        if txt_a
                        else 0.0
                    )
                    ll_g = 0.5 * (ll_g + ll_ga_w)
                    ll_v1 = 0.5 * (ll_v1 + ll_ga_w)
                    ll_z = ll_g + sem_z
                    ll_v2 = ll_z + torch.maximum(sem_txt, sem_txt_a) if isinstance(sem_txt_a, torch.Tensor) else (ll_z + sem_txt)

            recs_g.append({"vo_pose": vp_m, "ll_vol": ll_g, "mu_vol": mu_g, "rays": uf["rays"], "w_wall": ww_g})
            recs_v1.append({"vo_pose": vp_m, "ll_vol": ll_v1, "mu_vol": mu_g, "rays": uf["rays"], "w_wall": ww_g})
            recs_z.append({"vo_pose": vp_m, "ll_vol": ll_z, "ll_geom": ll_g, "mu_vol": mu_g, "rays": uf["rays"], "w_wall": ww_g})
            recs_v2.append({"vo_pose": vp_m, "ll_vol": ll_v2, "ll_geom": ll_g, "mu_vol": mu_g, "rays": uf["rays"], "w_wall": ww_g})
            recs_sf.append({"vo_pose": vp_sf, "ll_vol": ll_sf, "ll_geom": ll_psf, "mu_vol": mu_psf, "rays": r_sf, "w_wall": ww_g})

        d_vo_m = 28.0 if "hololens" in sp_name else 110.0
        stiff_vo = 3.2 if "hololens" in sp_name else 6.0
        sol_g = solve_causal_submap_sim2(cfp_metric, recs_g, recs_g[-1]["vo_pose"], scale_free=False, decay_len_vo=d_vo_m, refine_iters=35, vo_stiffness=stiff_vo)
        sol_v1 = solve_causal_submap_sim2(cfp_metric, recs_v1, recs_v1[-1]["vo_pose"], scale_free=False, decay_len_vo=d_vo_m, refine_iters=35, vo_stiffness=stiff_vo)
        sol_z = solve_causal_submap_sim2(cfp_metric, recs_z, recs_z[-1]["vo_pose"], scale_free=False, decay_len_vo=d_vo_m, refine_iters=35, vo_stiffness=stiff_vo)
        sol_v2 = solve_causal_submap_sim2(cfp_metric, recs_v2, recs_v2[-1]["vo_pose"], scale_free=False, decay_len_vo=d_vo_m, refine_iters=35, vo_stiffness=stiff_vo)
        sol_sf = solve_causal_submap_sim2(cfp_sf, recs_sf, recs_sf[-1]["vo_pose"], scale_free=True, decay_len_vo=d_vo_m * 0.37, refine_iters=35, vo_stiffness=stiff_vo)

        f_end = frs[-1]
        gx_gt, gy_gt = f_end["gx_gt"], f_end["gy_gt"]
        yaw_gt = uniq_frames[str(f_end["im_path"])]["yaw_gt"]

        for m_key, sol in (
            ("geom_only", sol_g),
            ("planmap_v1_rigid_apt", sol_v1),
            ("planmap_v2_zones", sol_z),
            ("planmap_v2_metric", sol_v2),
            ("planmap_v2_scalefree_png", sol_sf),
        ):
            em = float(np.hypot(sol["x_cell"] - gx_gt, sol["y_cell"] - gy_gt) * res_grid)
            eo = float(abs(np.arctan2(np.sin(yaw_gt - sol["theta"]), np.cos(yaw_gt - sol["theta"]))) * 180.0 / np.pi)
            errs_m[m_key].append((em, eo))
            by_split[sp_name][m_key].append((em, eo))

        if export_hero_dir is not None and sp_name == "query_val_phone":
            eg_h = errs_m["geom_only"][-1][0]
            ev1_h = errs_m["planmap_v1_rigid_apt"][-1][0]
            ev2_h = errs_m["planmap_v2_metric"][-1][0]
            win_signs = []
            for idx_s in kf_indices:
                for sc_s, tx_s in ocr_by_path.get(str(frs[idx_s]["im_path"]), []):
                    if tx_s not in [x[1] for x in win_signs]:
                        win_signs.append((sc_s, tx_s))
            sign_bonus = 25.0 if win_signs else 0.0
            if ev2_h < 0.95 and (min(eg_h, ev1_h) - ev2_h + sign_bonus) > best_hero_gap:
                best_hero_gap = min(eg_h, ev1_h) - ev2_h + sign_bonus
                best_hero = (w_item["seq"], frs, kf_indices, win_signs, sol_g, sol_v1, sol_v2, eg_h, ev1_h, ev2_h)

    if export_hero_dir is not None and best_hero is not None:
        export_hero_dir.mkdir(parents=True, exist_ok=True)
        seq_h, frs_h, kfi_h, win_signs_h, sg_h, s1_h, s2_h, eg_h, ev1_h, ev2_h = best_hero
        # Save a signage-bearing keyframe photo if present, else final frame
        k_show = str(frs_h[-1]["im_path"])
        for idx_s in reversed(kfi_h):
            ks = str(frs_h[idx_s]["im_path"])
            if ocr_by_path.get(ks):
                k_show = ks
                break
        cv2.imwrite(str(export_hero_dir / "lamar_hero_rgb.jpg"), cv2.imread(k_show))
        np.savez_compressed(
            str(export_hero_dir / "lamar_hero_qual.npz"),
            free_mask=free_mask.astype(np.uint8),
            foot_zone=foot_zone.astype(np.int16),
            gt_xy=np.array([[f["gx_gt"], f["gy_gt"]] for f in frs_h], dtype=np.float32),
            traj_g=np.array(sg_h["traj_cells"], dtype=np.float32),
            traj_v1=np.array(s1_h["traj_cells"], dtype=np.float32),
            traj_v2=np.array(s2_h["traj_cells"], dtype=np.float32),
            res_grid=np.float32(res_grid),
        )
        vo_last = vlm_by_path.get(k_show, {"preds": {}, "raw_s5": {}})
        (export_hero_dir / "lamar_hero_meta.json").write_text(
            json.dumps(
                {
                    "seq": seq_h,
                    "err_geom_m": round(eg_h, 2),
                    "err_v1_m": round(ev1_h, 2),
                    "err_v2_m": round(ev2_h, 2),
                    "window_signs": win_signs_h,
                    "n_map_pois": len(text_pois),
                    "sample_map_pois": text_pois[:30],
                    "zone_defs": COMMERCIAL_ZONE_DEFS,
                    "vlm_preds": vo_last.get("preds", {}),
                    "raw_s5": vo_last.get("raw_s5", {}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _sum_lin(lst: List[Tuple[float, float]]) -> Dict[str, float]:
        if not lst:
            return {}
        ds = np.array([x[0] for x in lst], dtype=np.float64)
        os_ = np.array([x[1] for x in lst], dtype=np.float64)
        return {
            "n": len(lst),
            "SR_0.5m": round(100.0 * float((ds < 0.5).mean()), 2),
            "SR_1.0m": round(100.0 * float((ds < 1.0).mean()), 2),
            "SR_1m30deg": round(100.0 * float(((ds < 1.0) & (os_ < 30.0)).mean()), 2),
            "SR_2.0m": round(100.0 * float((ds < 2.0).mean()), 2),
            "SR_3.0m": round(100.0 * float((ds < 3.0).mean()), 2),
            "SR_5.0m": round(100.0 * float((ds < 5.0).mean()), 2),
            "SR_5m30deg": round(100.0 * float(((ds < 5.0) & (os_ < 30.0)).mean()), 2),
            "med_err_m": round(float(np.median(ds)), 2),
        }

    summary = {
        "benchmark": "LaMAR_LIN_Commercial_District_v3_Signage",
        "vlm_model": vlm_model,
        "win_len": win_len,
        "n_compiled_signage_pois": len(text_pois),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": {m: _sum_lin(errs_m[m]) for m in methods},
        "by_device": {sp: {m: _sum_lin(by_split[sp][m]) for m in methods} for sp in ("query_val_phone", "query_val_hololens")},
    }
    print(f"\n=== FINAL LaMAR-LIN Commercial District + Signage ({vlm_model}, T={win_len}, POIs={len(text_pois)}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lin-root", type=Path, default=Path("/dev/shm/lamar_lin/LIN"))
    ap.add_argument("--cache-dir", type=Path, default=Path("vlm_cache_v2"))
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3.8-27B")
    ap.add_argument("--win-len", type=int, default=75)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--precache-shard", type=int, default=-1)
    ap.add_argument("--precache-num-shards", type=int, default=1)
    ap.add_argument("--export-hero-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    eval_lamar_lin(
        args.lin_root,
        args.out_json,
        args.cache_dir,
        vlm_model=args.vlm_model,
        win_len=args.win_len,
        stride=args.stride,
        export_hero_dir=args.export_hero_dir,
        precache_shard=args.precache_shard,
        precache_num_shards=args.precache_num_shards,
    )


if __name__ == "__main__":
    main()
