"""
Single Clean Evaluation Script for Official UCSC PALMS+ Real-World Multi-Building Benchmark (WACV 2026).
Shares 100% of `planmap.core` + `planmap.vlm` (ZERO CLIPSeg, ZERO manual masks, ZERO dataset-specific likelihoods):
  - `compile_floorplan` builds 0.15m 72-orientation GPU DESDF + scale-invariant campus topology & vista fields.
  - Analytical 3D gravity-leveled surface-normal verticality + 4-cardinal-keyframe VLM callouts (`Qwen3.8-27B` / `7B`)
    separate solid walls (`w_wall`) from glass facades (`w_opaque`) and score topological/vista Bayes log-odds.
  - `compute_scale_covariant_ray_ll` evaluates BOTH Metric (`beta_s=6.0`) AND Scale-Free (`beta_s=0.0`, rescuing DAv2
    and unscaled PNG campus maps!).
"""

from __future__ import annotations

import argparse
import json
import time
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
    compute_symmetric_l1_ray_ll,
    extract_topk_modes,
    summarize_pose_errors,
)
from planmap.vlm import FloorplanVLMCritic

BUILDINGS = ("BE", "E2", "PS", "SVC")


def build_palms_compiled_floorplan(
    csv_path: Path,
    res_map: float = 0.05,
    res_grid: float = 0.15,
    O: int = 72,
    max_r: float = 25.0,
    map_scale_factor: float = 1.0,
    device: str = "cuda",
) -> CompiledFloorplan:
    """Compile a PALMS+ vector floorplan CSV `(x1, y1, x2, y2)` (optionally stretched by arbitrary `map_scale_factor`)."""
    segs = np.loadtxt(str(csv_path), delimiter=",", dtype=np.float32).reshape(-1, 4) * float(map_scale_factor)
    rm = res_map * float(map_scale_factor)
    rg = res_grid * float(map_scale_factor)
    mr = max_r * float(map_scale_factor)
    pad_m = 1.0 * float(map_scale_factor)

    xs = np.concatenate([segs[:, 0], segs[:, 2]])
    ys = np.concatenate([segs[:, 1], segs[:, 3]])
    x_min, x_max = float(xs.min()) - pad_m, float(xs.max()) + pad_m
    y_min, y_max = float(ys.min()) - pad_m, float(ys.max()) + pad_m
    w_m = int(np.ceil((x_max - x_min) / rm))
    h_m = int(np.ceil((y_max - y_min) / rm))

    wmap = np.zeros((h_m, w_m), dtype=np.uint8)
    pts_all = []
    for x1, y1, x2, y2 in segs:
        p1 = (int(round((x1 - x_min) / rm)), int(round((y1 - y_min) / rm)))
        p2 = (int(round((x2 - x_min) / rm)), int(round((y2 - y_min) / rm)))
        cv2.line(wmap, p1, p2, 1, thickness=2)
        pts_all.extend([p1, p2])

    hull = cv2.convexHull(np.array(pts_all, dtype=np.int32))
    hmask = np.zeros((h_m, w_m), dtype=np.uint8)
    cv2.fillConvexPoly(hmask, hull, 255)
    near = cv2.dilate((wmap > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (321, 321)))

    stride = int(round(rg / rm))
    Hg, Wg = h_m // stride, w_m // stride
    ys_c = (np.arange(Hg) * stride + stride // 2).clip(0, h_m - 1)
    xs_c = (np.arange(Wg) * stride + stride // 2).clip(0, w_m - 1)
    free_mask = (hmask[np.ix_(ys_c, xs_c)] > 128) & (near[np.ix_(ys_c, xs_c)] > 128) & (wmap[np.ix_(ys_c, xs_c)] == 0)

    dcu, _, _ = build_desdf_gpu(wmap, free_mask, ys_c, xs_c, res_map=rm, O=O, max_r=mr, device=device)
    hit_frac = (dcu < mr - 0.01 * mr).float().mean(dim=2).cpu().numpy()
    free_mask = free_mask & (hit_frac >= 0.30)
    b_grid = wmap[np.ix_(ys_c, xs_c)]
    return compile_floorplan(dcu, free_mask, res_grid=rg, x_min=x_min, y_min=y_min, barrier_grid=b_grid, fov_deg=70.0, device=device)


def _select_cardinal_keyframes(poses_44: List[np.ndarray], idxs: List[int], max_k: int = 4) -> List[int]:
    """Select up to `max_k` maximally yaw-separated keyframes among `idxs` for VLM sensing."""
    if len(idxs) <= max_k:
        return list(idxs)
    yaws = []
    for k in idxs:
        fw = -poses_44[k][:3, 2]
        yaws.append(float(np.arctan2(fw[0], -fw[2]) % (2.0 * np.pi)))
    chosen = [idxs[0]]
    chosen_y = [yaws[0]]
    while len(chosen) < max_k:
        best_i, best_d = -1, -1.0
        for ii, k in enumerate(idxs):
            if k in chosen:
                continue
            d_min = min(abs(np.arctan2(np.sin(yaws[ii] - cy), np.cos(yaws[ii] - cy))) for cy in chosen_y)
            if d_min > best_d:
                best_d, best_i = d_min, ii
        if best_i < 0:
            break
        chosen.append(idxs[best_i])
        chosen_y.append(yaws[best_i])
    return chosen


def _build_3d_radial_scan_v2(
    depth_maps: List[np.ndarray],
    norm_maps: List[np.ndarray],
    vlm_map: Dict[int, Dict[str, Any]],
    poses_44: List[np.ndarray],
    K_cam: np.ndarray,
    view_idxs: List[int],
    O: int = 72,
    max_r: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, Dict[str, Any]]]]:
    """
    Back-project selected views into a gravity-leveled 3D ARKit point cloud (ZERO CLIPSeg!):
      - Uses exact world-gravity 3D surface normal `|n_w[1]|` to reject floors/ceilings/furniture/pedestrians.
      - Projects keyframe VLM callout surface probabilities `surf_p4 [9, 4]` onto angular bins `(ww72, wo72)`.
    """
    fx_c, fy_c, cx_c, cy_c = K_cam[0, 0], K_cam[1, 1], K_cam[0, 2], K_cam[1, 2]
    bin_rs = [[] for _ in range(O)]
    bin_vn = [[] for _ in range(O)]
    bin_pg = [[] for _ in range(O)]
    bin_pd = [[] for _ in range(O)]
    bin_po = [[] for _ in range(O)]
    kf_yaws_vlm: List[Tuple[float, Dict[str, Any]]] = []

    for k_v in view_idxs:
        R, t = poses_44[k_v][:3, :3], poses_44[k_v][:3, 3]
        dm = depth_maps[k_v]
        nm = norm_maps[k_v]  # [H, W, 3] in OpenCV pinhole (x right, y down, z forward)
        H_im, W_im = dm.shape

        vs, us = np.arange(0, H_im, 4), np.arange(0, W_im, 4)
        uu, vv = np.meshgrid(us, vs)
        zz = dm[vv, uu].astype(np.float64)
        xc = (uu - cx_c) / fx_c * zz
        yc = -(vv - cy_c) / fy_c * zz
        zc = -zz
        pts_w = (R @ np.stack([xc.ravel(), yc.ravel(), zc.ravel()], axis=0)) + t[:, None]

        # Transform camera normals `(nx, -ny, -nz)` into ARKit world (`y` = gravity up!)
        nc_s = nm[vv, uu].reshape(-1, 3).astype(np.float64)
        nc_arkit = np.stack([nc_s[:, 0], -nc_s[:, 1], -nc_s[:, 2]], axis=0)
        nw_up = np.abs((R @ nc_arkit)[1])  # 0 for vertical walls/glass, 1 for horizontal floors/tables!
        v_vert = np.exp(-0.5 * (nw_up / 0.38) ** 2).astype(np.float32)

        # Interpolate VLM callout columns `[0..8]` across horizontal image coordinate `uu / W_im` if available
        vo = vlm_map.get(k_v)
        if vo is not None and len(vo.get("surf_p4", [])) > 0:
            sp4 = vo["surf_p4"]
            V_c = len(sp4)
            u_norm = (uu.ravel().astype(np.float32)) / max(W_im - 1, 1)
            xs_c = np.linspace(0.08, 0.92, V_c, dtype=np.float32)
            pd_p = np.interp(u_norm, xs_c, sp4[:, 1]).astype(np.float32)
            pg_p = np.interp(u_norm, xs_c, sp4[:, 2]).astype(np.float32)
            po_p = np.interp(u_norm, xs_c, sp4[:, 3]).astype(np.float32)
            fw = -R[:, 2]
            yaw_k = float((np.arctan2(-fw[2], fw[0]) - 0.5 * np.pi) % (2.0 * np.pi))
            kf_yaws_vlm.append((yaw_k, vo))
        else:
            pd_p = np.zeros_like(v_vert)
            pg_p = np.zeros_like(v_vert)
            po_p = np.zeros_like(v_vert)

        z_flat = zz.ravel()
        if max_r > 1e4:
            # Pure Scale-Free Mode: horizontal slab normalized by median depth `z_med` (zero meter constants, never hits ceiling!)
            pts_rel = R @ np.stack([xc.ravel(), yc.ravel(), zc.ravel()], axis=0)
            r_h = np.hypot(pts_rel[0], pts_rel[2])
            z_pos = z_flat[z_flat > 1e-4]
            z_med = float(np.median(z_pos)) if len(z_pos) > 0 else 1.0
            keep = (pts_rel[1] >= -0.08 * z_med) & (pts_rel[1] <= 0.30 * z_med) & (z_flat > 0.08 * z_med) & (z_flat < 8.0 * z_med)
            px_w, pz_w, rs = pts_rel[0, keep], pts_rel[2, keep], r_h[keep]
        else:
            keep = (pts_w[1] >= -0.25) & (pts_w[1] <= 0.75) & (z_flat > 0.25) & (z_flat < max_r)
            px_w, pz_w = pts_w[0, keep], pts_w[2, keep]
            rs = np.hypot(px_w, pz_w)
        angs = (np.arctan2(-pz_w, px_w) - 0.5 * np.pi) % (2.0 * np.pi)
        bins = np.floor(angs / (2.0 * np.pi) * O).astype(np.int32) % O
        vv_k, pd_k, pg_k, po_k = v_vert[keep], pd_p[keep], pg_p[keep], po_p[keep]
        for b_i in np.unique(bins):
            mb = bins == b_i
            bin_rs[b_i].append(rs[mb])
            bin_vn[b_i].append(vv_k[mb])
            bin_pd[b_i].append(pd_k[mb])
            bin_pg[b_i].append(pg_k[mb])
            bin_po[b_i].append(po_k[mb])

    r72 = np.zeros(O, dtype=np.float32)
    vn72 = np.zeros(O, dtype=np.float32)
    sp4_72 = np.zeros((O, 4), dtype=np.float32)
    vb = np.zeros(O, dtype=np.float32)
    for b_i in range(O):
        if bin_rs[b_i]:
            vb[b_i] = 1.0
            r72[b_i] = float(np.median(np.concatenate(bin_rs[b_i])))
            vn72[b_i] = float(np.mean(np.concatenate(bin_vn[b_i])))
            md = float(np.mean(np.concatenate(bin_pd[b_i])))
            mg = float(np.mean(np.concatenate(bin_pg[b_i])))
            mo = float(np.mean(np.concatenate(bin_po[b_i])))
            mw = max(0.05, 1.0 - md - mg - mo)
            sp4_72[b_i] = [mw, md, mg, mo]

    ww72, wo72 = combine_ray_physics(vn72, sp4_72 if kf_yaws_vlm else None)
    return r72, ww72, wo72, vb, kf_yaws_vlm


def eval_palms(
    data_root: Path,
    out_json: Path,
    cache_dir: Path,
    depth_source: str = "depth_pro",
    vlm_model: str = "Qwen/Qwen3.8-27B",
    use_vlm: bool = True,
    scale_free: bool = False,
    map_scale_factor: float = 1.0,
    res_grid: float = 0.15,
    max_r: float = 25.0,
) -> Dict[str, Any]:
    pano_root = data_root / "pano_samples" / "pano_samples"
    if not pano_root.exists():
        pano_root = data_root / "pano_samples"
    maps_root = data_root / "maps"

    O = 72
    beta_s = 0.0 if scale_free else 500.0
    t0 = time.perf_counter()

    # Step 1: Compile all 4 campus building floorplans & collect VLM keyframe jobs first (clean VRAM separation!)
    bldg_cfps: Dict[str, CompiledFloorplan] = {}
    session_bundles: List[Tuple[str, Path, List[int], List[Path], List[np.ndarray], np.ndarray, int]] = []
    vlm_jobs: List[Tuple[str, np.ndarray, List[Dict[str, str]], List[Tuple[float, float]]]] = []
    default_uvs = [((i + 0.5) / 9.0, 0.45) for i in range(9)]

    for bldg in BUILDINGS:
        csv_p = maps_root / f"{bldg}.csv"
        bdir = pano_root / bldg
        if not (csv_p.exists() and bdir.exists()):
            continue
        cfp = build_palms_compiled_floorplan(csv_p, res_grid=res_grid, O=O, max_r=max_r, map_scale_factor=map_scale_factor)
        bldg_cfps[bldg] = cfp
        for sp in sorted(bdir.glob("Session*")):
            meta = json.loads((sp / "metadata.json").read_text())
            mg_idx = int(meta.get("max_ground_idx", 0))
            K_cam = np.asarray(json.loads((sp / "cameraIntrinsics.json").read_text())["data"], dtype=np.float64)
            im_ps = sorted((sp / "images").glob("image_*.png"), key=lambda p: int(p.stem.split("_")[1]))
            fids = [int(p.stem.split("_")[1]) for p in im_ps]
            poses_44 = [
                np.asarray(json.loads((sp / "poses" / f"cameraPose_{fid}.json").read_text())["data"], dtype=np.float64)
                for fid in fids
            ]
            session_bundles.append((bldg, sp, fids, im_ps, poses_44, K_cam, mg_idx))
            if use_vlm:
                n_v = len(fids)
                mg_c = min(max(mg_idx, 0), n_v - 1)
                mg_p = min(max(mg_c, 1), max(1, n_v - 2)) if n_v >= 3 else 0
                part_idxs = [max(0, mg_p - 1), mg_p, min(n_v - 1, mg_p + 1)] if n_v >= 3 else list(range(n_v))
                kf_set = sorted(set([mg_c] + part_idxs + _select_cardinal_keyframes(poses_44, list(range(n_v)), max_k=4)))
                for kv in kf_set:
                    sig = f"palms_{bldg}_{sp.name}_f{fids[kv]}"
                    vlm_jobs.append((sig, cv2.imread(str(im_ps[kv])), cfp.predicates, default_uvs))

    vlm_res_by_sig: Dict[str, Dict[str, Any]] = {}
    critic = FloorplanVLMCritic(model_name=vlm_model, cache_dir=cache_dir) if use_vlm else None
    if critic is not None and vlm_jobs:
        tv = time.perf_counter()
        for sig, im_b, preds_b, uvs_b in vlm_jobs:
            vlm_res_by_sig[sig] = critic.sense_compiled(im_b, preds_b, ray_uvs=uvs_b, sig=sig)
        print(f"Fetched {len(vlm_res_by_sig)} PALMS+ keyframe VLM observations ({vlm_model}) in {time.perf_counter()-tv:.1f}s", flush=True)
        critic.unload_local_vlm()

    depth_ext: Optional[FoundationWallRayExtractor] = (
        FoundationWallRayExtractor(backbone=depth_source) if depth_source == "dav2" else None
    )

    results_by_task: Dict[str, Dict[str, List[Tuple[float, float]]]] = {
        task: {"base_l1": [], "geom_norm_only": [], "planmap_ours": [], "oracle_top6": []}
        for task in ("single", "partial", "full")
    }
    per_bldg: Dict[str, Dict[str, Any]] = {b: {"base_l1": [], "geom_norm_only": [], "planmap_ours": []} for b in BUILDINGS if b in bldg_cfps}
    gt_in_mask, gt_total = 0, 0

    for bldg, sp, fids, im_ps, poses_44, K_cam, mg_idx in session_bundles:
        cfp = bldg_cfps[bldg]
        fmask = cfp.free_mask
        gt_total += 1
        lbl = [float(x) for x in (sp / "label.txt").read_text().strip().split(",")]
        gt_x_m, gt_y_m, gt_th = lbl[0], lbl[1], lbl[2]
        gxi = int(np.clip(round((gt_x_m * map_scale_factor - cfp.x_min) / cfp.res_grid), 0, fmask.shape[1] - 1))
        gyi = int(np.clip(round((gt_y_m * map_scale_factor - cfp.y_min) / cfp.res_grid), 0, fmask.shape[0] - 1))
        if fmask[gyi, gxi]:
            gt_in_mask += 1

        pils = [Image.open(p).convert("RGB") for p in im_ps]
        f_w_cam = float(K_cam[0, 0]) / float(pils[0].width)
        if depth_source == "dav2":
            assert depth_ext is not None
            depth_maps, norm_maps = depth_ext.extract_depth_and_normals_batch(
                pils, f_w=f_w_cam, batch_size=16, calibrate_focal=(not scale_free)
            )
        else:
            depth_maps = [np.load(str(sp / "dp_depths" / f"depth_{fid}.npy")).astype(np.float32) for fid in fids]
            norm_maps = [
                FoundationWallRayExtractor.compute_unit_normals_gpu(
                    torch.tensor(dm, dtype=torch.float32, device="cuda"), f_w=f_w_cam
                ).cpu().numpy()
                for dm in depth_maps
            ]

        vlm_idx_map = {
            kv: vlm_res_by_sig[f"palms_{bldg}_{sp.name}_f{fids[kv]}"]
            for kv in range(len(fids))
            if f"palms_{bldg}_{sp.name}_f{fids[kv]}" in vlm_res_by_sig
        }

        n_v = len(fids)
        mg_c = min(max(mg_idx, 0), n_v - 1)
        mg_p = min(max(mg_c, 1), max(1, n_v - 2)) if n_v >= 3 else 0
        task_indices = {
            "single": [mg_c],
            "partial": [max(0, mg_p - 1), mg_p, min(n_v - 1, mg_p + 1)] if n_v >= 3 else list(range(n_v)),
            "full": list(range(n_v)),
        }

        for task, idxs in task_indices.items():
            r72, ww72, wo72, vb, kf_yaws_vlm = _build_3d_radial_scan_v2(
                depth_maps, norm_maps, vlm_idx_map, poses_44, K_cam, idxs, O=O, max_r=(max_r if not scale_free else 1e6)
            )
            r72_g, ww72_g, wo72_g, _, _ = _build_3d_radial_scan_v2(
                depth_maps, norm_maps, {}, poses_44, K_cam, idxs, O=O, max_r=(max_r if not scale_free else 1e6)
            )

            ll_l1 = compute_symmetric_l1_ray_ll(cfp, r72, valid_mask=vb, flip_rays=False, lambd=40.0 * map_scale_factor)
            ll_gn, _ = compute_scale_covariant_ray_ll(
                cfp, r72_g, w_wall=ww72_g, w_opaque=wo72_g, valid_mask=vb, flip_rays=False, beta_s=beta_s
            )
            ll_ours, _ = compute_scale_covariant_ray_ll(
                cfp, r72, w_wall=ww72, w_opaque=wo72, valid_mask=vb, flip_rays=False, beta_s=beta_s
            )

            if kf_yaws_vlm:
                sem_acc = torch.zeros_like(ll_ours)
                for yaw_k, vo_k in kf_yaws_vlm:
                    sv_k = compute_compiled_semantic_ll(cfp, vo_k, use_surf_rays=False, w_zone=0.18, w_sector=0.22)
                    sh = int(round(yaw_k / (2.0 * np.pi) * O)) % O
                    sem_acc = sem_acc + torch.roll(sv_k, shifts=sh, dims=2)
                ll_ours = ll_ours + (sem_acc / float(len(kf_yaws_vlm)))

            def _eval_vol(vol: torch.Tensor, top_k: int = 1) -> List[Tuple[float, float]]:
                cs = extract_topk_modes(vol, top_k=top_k, nms_radius_cells=8, min_ang_sep_bins=8, occ_mask=fmask)
                es = []
                for c in cs:
                    px_m = (c["x_cell"] * cfp.res_grid + cfp.x_min) / float(map_scale_factor)
                    py_m = (c["y_cell"] * cfp.res_grid + cfp.y_min) / float(map_scale_factor)
                    em = float(np.hypot(px_m - gt_x_m, py_m - gt_y_m))
                    eo = float(abs(np.arctan2(np.sin(gt_th - c["theta"]), np.cos(gt_th - c["theta"]))) * 180.0 / np.pi)
                    es.append((em, eo))
                return es

            eb = _eval_vol(ll_l1, 1)[0]
            egn = _eval_vol(ll_gn, 1)[0]
            eo6 = _eval_vol(ll_ours, 6)
            results_by_task[task]["base_l1"].append(eb)
            results_by_task[task]["geom_norm_only"].append(egn)
            results_by_task[task]["planmap_ours"].append(eo6[0])
            results_by_task[task]["oracle_top6"].append(min(eo6, key=lambda e: e[0] + (0.0 if e[1] <= 30.0 else 5.0)))
            if task == "full":
                per_bldg[bldg]["base_l1"].append(eb)
                per_bldg[bldg]["geom_norm_only"].append(egn)
                per_bldg[bldg]["planmap_ours"].append(eo6[0])

    per_bldg_sum: Dict[str, Any] = {}
    for bldg, d_b in per_bldg.items():
        sb, sn, so = summarize_pose_errors(d_b["base_l1"]), summarize_pose_errors(d_b["geom_norm_only"]), summarize_pose_errors(d_b["planmap_ours"])
        per_bldg_sum[bldg] = {"base_l1": sb, "geom_norm_only": sn, "planmap_ours": so}
        print(
            f"[PALMS+/{depth_source}/sf={scale_free}] {bldg:4s} (n={sb['n']:2d}) | "
            f"L1={sb['SR_1.0m']:5.1f}% | GeomNorm={sn['SR_1.0m']:5.1f}% | "
            f"PlanMap={so['SR_1.0m']:5.1f}% (1m30={so['SR_1m30deg']:5.1f}%, med={so['med_err_m']:5.2f}m)",
            flush=True,
        )

    summary = {
        "benchmark": "UCSC_PALMS_Plus_WACV2026_v2",
        "depth_source": depth_source,
        "vlm_model": vlm_model if use_vlm else "none",
        "scale_free": scale_free,
        "map_scale_factor": map_scale_factor,
        "gt_in_free_mask": f"{gt_in_mask}/{gt_total}",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "tasks": {t: {k: summarize_pose_errors(v) for k, v in d.items()} for t, d in results_by_task.items()},
        "per_building_full": per_bldg_sum,
    }
    print(f"\n=== FINAL UCSC PALMS+ ({depth_source}, scale_free={scale_free}, GT_in_mask={gt_in_mask}/{gt_total}) ===", flush=True)
    print(json.dumps(summary["tasks"], indent=2), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/dev/shm/palms_data"))
    ap.add_argument("--cache-dir", type=Path, default=Path("vlm_cache_v2"))
    ap.add_argument("--depth-source", type=str, choices=["depth_pro", "dav2"], default="depth_pro")
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3.8-27B")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--scale-free", action="store_true")
    ap.add_argument("--map-scale-factor", type=float, default=1.0)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    eval_palms(
        args.data_root,
        args.out_json,
        cache_dir=args.cache_dir,
        depth_source=args.depth_source,
        vlm_model=args.vlm_model,
        use_vlm=(not args.no_vlm),
        scale_free=args.scale_free,
        map_scale_factor=args.map_scale_factor,
    )


if __name__ == "__main__":
    main()
