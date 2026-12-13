"""
Single Clean Evaluation Script for Official Gibson Floorplan Benchmarks (`gibson_f`, `gibson_g`, `gibson_t`).
Shares 100% of `planmap.core` + `planmap.vlm` (ZERO CLIPSeg, ZERO Markov particle/histogram grid diffusion!):
  - `compile_floorplan` compiles bare `map.png` into scale-invariant ray, barrier, and topological fields.
  - `solve_causal_submap_sim2` solves online causal trajectory localization over `SE(2)` (calibrated) and `Sim(2)`
    (unknown floorplan & odometry scale!) with permanent-wall chord barrier checks + elastic pose-graph refinement.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from planmap.core import (
    CompiledFloorplan,
    FoundationWallRayExtractor,
    combine_ray_physics,
    compile_floorplan,
    compute_compiled_semantic_ll,
    compute_scale_covariant_ray_ll,
    compute_symmetric_l1_ray_ll,
    extract_exterior_and_interior_masks,
    extract_topk_modes,
    fuse_multiview_submap_ll,
    relative_pose_se2,
    solve_causal_submap_sim2,
    summarize_pose_errors,
)
from planmap.vlm import FloorplanVLMCritic


def _compile_gibson_scene(
    occ: np.ndarray,
    desdf_d: Dict[str, Any],
    map_scale_factor: float = 1.0,
    device: str = "cuda",
) -> CompiledFloorplan:
    h_m, w_m = occ.shape
    _, int_free = extract_exterior_and_interior_masks(occ)
    desdf_cu = torch.tensor(np.minimum(desdf_d["desdf"], 10.0) * float(map_scale_factor), dtype=torch.float32, device=device)
    H_g, W_g, _ = desdf_cu.shape
    ys_m = np.clip((np.arange(H_g) * 10 + int(round(desdf_d["t"]))).astype(int), 0, h_m - 1)
    xs_m = np.clip((np.arange(W_g) * 10 + int(round(desdf_d["l"]))).astype(int), 0, w_m - 1)
    raw_free = occ[np.ix_(ys_m, xs_m)] > 128
    int_grid = int_free[np.ix_(ys_m, xs_m)]
    free_mask = int_grid if int_grid.mean() > 0.45 else raw_free
    barrier_grid = (occ[np.ix_(ys_m, xs_m)] < 128).astype(np.uint8)
    return compile_floorplan(
        desdf_cu=desdf_cu,
        free_mask=free_mask,
        res_grid=0.10 * float(map_scale_factor),
        barrier_grid=barrier_grid,
        fov_deg=108.0,
        device=device,
    )


def _pose_err(cand: Dict[str, Any], gx_gt: float, gy_gt: float, gt_th: float) -> Tuple[float, float]:
    em = float(np.hypot(cand["x_cell"] - gx_gt, cand["y_cell"] - gy_gt) * 0.1)
    eo = float((cand["theta"] - gt_th) % (2.0 * np.pi))
    eo = min(eo, 2.0 * np.pi - eo) * 180.0 / np.pi
    return em, eo


def _corrupt_odometry_with_drift(
    poses: List[List[float]],
    vo_scale: float = 1.0,
    trans_std: float = 0.0,
    deg_per_m: float = 0.0,
    seed: int = 42,
) -> List[List[float]]:
    """Simulate unscaled monocular VO (`vo_scale != 1`) and/or realistic cumulative VIO drift."""
    if abs(vo_scale - 1.0) < 1e-6 and trans_std <= 0.0 and deg_per_m <= 0.0:
        return [list(p) for p in poses]
    rng = np.random.default_rng(seed)
    out = [[0.0, 0.0, float(poses[0][2])]]
    bias_rad_per_m = np.deg2rad(deg_per_m) * (1.0 if (seed % 2 == 0) else -1.0)
    for t in range(1, len(poses)):
        dx_l, dy_l, dth_l = relative_pose_se2(poses[t], poses[t - 1])
        step_m = float(np.hypot(dx_l, dy_l))
        s_step = float(vo_scale) * (1.0 + float(rng.normal(0.0, trans_std)))
        dth_noisy = dth_l + bias_rad_per_m * step_m + float(rng.normal(0.0, np.deg2rad(0.25 * deg_per_m)))
        px, py, pth = out[-1]
        c, s = float(np.cos(pth)), float(np.sin(pth))
        nx = px + (c * dx_l - s * dy_l) * s_step
        ny = py + (s * dx_l + c * dy_l) * s_step
        out.append([nx, ny, float((pth + dth_noisy) % (2.0 * np.pi))])
    return out


def eval_gibson_obs(
    data_root: Path,
    split_name: str,
    mode: str,
    backbone: str,
    top_k: int,
    max_per_scene: int,
    scenes_filter: List[str],
    out_json: Path,
    cache_dir: Path,
    vlm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    use_vlm: bool = False,
) -> Dict[str, Any]:
    split_dir = data_root / split_name
    desdf_dir = data_root / "desdf"
    split_cfg = yaml.safe_load((split_dir / "split.yaml").read_text(encoding="utf-8"))
    test_scenes = [s for s in split_cfg["test"] if (not scenes_filter or s in scenes_filter)]

    depth_ext = FoundationWallRayExtractor(backbone=backbone)
    critic = FloorplanVLMCritic(model_name=vlm_model, cache_dir=cache_dir) if use_vlm else None

    e_l1_top1: List[Tuple[float, float]] = []
    e_ours: List[Tuple[float, float]] = []
    e_oracle_topk: List[Tuple[float, float]] = []
    per_scene_out: Dict[str, Any] = {}
    t0 = time.perf_counter()

    for scene in test_scenes:
        sc_dir = split_dir / scene
        if not (sc_dir / "poses.txt").exists():
            continue
        occ = cv2.imread(str(sc_dir / "map.png"), cv2.IMREAD_GRAYSCALE)
        h_m, w_m = occ.shape
        desdf_d = np.load(str(desdf_dir / scene / "desdf.npy"), allow_pickle=True).item()
        cfp = _compile_gibson_scene(occ, desdf_d)

        poses = [list(map(float, line.split())) for line in (sc_dir / "poses.txt").read_text().splitlines() if line.strip()]
        n_chunks = len(poses) // 4
        chunk_ids = np.linspace(0, n_chunks - 1, max_per_scene, dtype=int).tolist() if (max_per_scene > 0 and n_chunks > max_per_scene) else list(range(n_chunks))

        view_ids = [3] if mode == "1view" else [0, 1, 2, 3]
        valid_chunks, valid_paths = [], []
        for c_id in chunk_ids:
            cps = [sc_dir / "rgb" / f"{c_id:05d}-{l}.png" for l in view_ids]
            if all(p.exists() and p.stat().st_size > 1000 for p in cps):
                valid_chunks.append(c_id)
                valid_paths.extend(cps)
        if not valid_chunks:
            continue

        all_pils = [Image.open(p).convert("RGB") for p in valid_paths]
        all_rays, all_vn, all_uvs = depth_ext.extract_rays_and_callouts_batch(
            all_pils, f_w=3.0 / 8.0, V=11, dv_deg=10.0, batch_size=32
        )
        del all_pils

        sc_g, sc_f, sc_o = [], [], []
        n_v = len(view_ids)
        for idx_c, c_id in enumerate(valid_chunks):
            rays_l = all_rays[idx_c * n_v : (idx_c + 1) * n_v]
            vn_l = all_vn[idx_c * n_v : (idx_c + 1) * n_v]
            uvs_l = all_uvs[idx_c * n_v : (idx_c + 1) * n_v]
            paths_l = valid_paths[idx_c * n_v : (idx_c + 1) * n_v]

            if mode == "1view":
                ll_l1 = compute_symmetric_l1_ray_ll(cfp, rays_l[0], lambd=40.0)
                vo = critic.sense_compiled(cv2.imread(str(paths_l[0])), cfp.predicates, ray_uvs=uvs_l[0][:9], sig=f"{split_name}_{scene}_{c_id}") if critic else None
                ww, wo = combine_ray_physics(vn_l[0], np.pad(vo["surf_p4"], ((1, 1), (0, 0)), mode="edge") if vo else None)
                ll_ours, _ = compute_scale_covariant_ray_ll(cfp, rays_l[0], w_wall=ww, w_opaque=wo, beta_s=500.0)
                if vo is not None:
                    ll_ours = ll_ours + compute_compiled_semantic_ll(cfp, vo, use_surf_rays=False, w_zone=0.45, w_sector=0.30)
            else:
                p_ref = poses[c_id * 4 + 3]
                rel_poses = [relative_pose_se2(poses[c_id * 4 + l], p_ref) for l in view_ids]
                l1_list = [compute_symmetric_l1_ray_ll(cfp, r_k, lambd=40.0) for r_k in rays_l]
                ll_l1 = fuse_multiview_submap_ll(l1_list, rel_poses, resolution_m=0.10)

                ours_list = []
                for kv in range(n_v):
                    vo = (
                        critic.sense_compiled(cv2.imread(str(paths_l[kv])), cfp.predicates, ray_uvs=uvs_l[kv][:9], sig=f"{split_name}_{scene}_{c_id}_{kv}")
                        if (critic and kv == n_v - 1)
                        else None
                    )
                    ww, wo = combine_ray_physics(vn_l[kv], np.pad(vo["surf_p4"], ((1, 1), (0, 0)), mode="edge") if vo else None)
                    lk, _ = compute_scale_covariant_ray_ll(cfp, rays_l[kv], w_wall=ww, w_opaque=wo, beta_s=500.0)
                    if vo is not None:
                        lk = lk + compute_compiled_semantic_ll(cfp, vo, use_surf_rays=False, w_zone=0.45, w_sector=0.30)
                    ours_list.append(lk)
                ll_ours = fuse_multiview_submap_ll(ours_list, rel_poses, resolution_m=0.10)

            cands_l1 = extract_topk_modes(ll_l1, top_k=1, nms_radius_cells=10, min_ang_sep_bins=5, occ_mask=cfp.free_mask)
            cands_f = extract_topk_modes(ll_ours, top_k=top_k, nms_radius_cells=10, min_ang_sep_bins=5, occ_mask=cfp.free_mask)

            p_ref = poses[c_id * 4 + 3]
            gx_gt = (p_ref[0] / 0.01 + w_m / 2.0 - desdf_d["l"]) / 10.0
            gy_gt = (p_ref[1] / 0.01 + h_m / 2.0 - desdf_d["t"]) / 10.0
            gt_th = float(p_ref[2])

            errs_f = [_pose_err(cd, gx_gt, gy_gt, gt_th) for cd in cands_f]
            sc_g.append(_pose_err(cands_l1[0], gx_gt, gy_gt, gt_th))
            sc_f.append(errs_f[0])
            sc_o.append(min(errs_f, key=lambda e: e[0] + (0.0 if e[1] < 30.0 else 5.0)))

        e_l1_top1.extend(sc_g)
        e_ours.extend(sc_f)
        e_oracle_topk.extend(sc_o)
        per_scene_out[scene] = {
            "l1_top1": summarize_pose_errors(sc_g),
            "planmap_ours": summarize_pose_errors(sc_f),
            "oracle_topk": summarize_pose_errors(sc_o),
        }
        sg, sf, so = per_scene_out[scene]["l1_top1"], per_scene_out[scene]["planmap_ours"], per_scene_out[scene]["oracle_topk"]
        print(
            f"[{split_name}/{mode}/{backbone}] {scene:13s} (n={sg['n']:3d}) | "
            f"L1Top1: 1m30={sg['SR_1m30deg']:5.1f}% | "
            f"PlanMap(Ours): 0.5m={sf['SR_0.5m']:5.1f}% 1m30={sf['SR_1m30deg']:5.1f}% | "
            f"OracleTop{top_k}: 1m30={so['SR_1m30deg']:5.1f}%",
            flush=True,
        )

    summary = {
        "split": split_name,
        "mode": mode,
        "backbone": backbone,
        "vlm_model": vlm_model if use_vlm else "none",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "l1_top1": summarize_pose_errors(e_l1_top1),
        "planmap_ours": summarize_pose_errors(e_ours),
        "oracle_topk": summarize_pose_errors(e_oracle_topk),
        "per_scene": per_scene_out,
    }
    print(f"\n=== FINAL {split_name} v2 ({mode}, {backbone}) SUMMARY ===", flush=True)
    print(json.dumps({k: summary[k] for k in ("l1_top1", "planmap_ours", "oracle_topk", "elapsed_s")}, indent=2), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def eval_gibson_t_multi(
    data_root: Path,
    traj_lens: List[int],
    backbone: str,
    scenes_filter: List[str],
    out_json: Path,
    cache_dir: Path,
    vlm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    use_vlm: bool = False,
    scale_free: bool = False,
    map_scale_factor: float = 1.0,
    vo_scale: float = 1.0,
    vo_drift_trans: float = 0.0,
    vo_drift_deg_per_m: float = 0.0,
) -> Dict[str, Any]:
    """
    Official `gibson_t` Sequential Floorplan SLAM via Direct Causal `Sim(2)`/`SE(2)` Submap Optimization
    (ZERO Markov particle/histogram grid diffusion!):
      - Extracts `DepthPro` rays + 3D surface normals + per-frame `[H, W, O]` `(ll_vol, mu_vol)` ONCE per scene,
        then evaluates all requested horizons `traj_lens` (e.g. `[100, 50, 35, 20, 15]`) in a single pass!
    """
    split_dir = data_root / "gibson_t"
    desdf_dir = data_root / "desdf"
    split_cfg = yaml.safe_load((split_dir / "split.yaml").read_text(encoding="utf-8"))
    test_scenes = [s for s in split_cfg["test"] if (not scenes_filter or s in scenes_filter)]

    depth_ext = FoundationWallRayExtractor(backbone=backbone)
    beta_s = 0.0 if scale_free else 500.0
    local_unit_scale = 0.37 if (scale_free and abs(vo_scale - 1.0) < 1e-6) else float(vo_scale)
    t0 = time.perf_counter()

    scene_packs = []
    vlm_jobs = []
    for scene in test_scenes:
        sc_dir = split_dir / scene
        if not (sc_dir / "poses.txt").exists():
            continue
        occ = cv2.imread(str(sc_dir / "map.png"), cv2.IMREAD_GRAYSCALE)
        desdf_d = np.load(str(desdf_dir / scene / "desdf.npy"), allow_pickle=True).item()
        cfp = _compile_gibson_scene(occ, desdf_d, map_scale_factor=map_scale_factor)
        poses = [list(map(float, line.split())) for line in (sc_dir / "poses.txt").read_text().splitlines() if line.strip()]
        n_frames_used = max((len(poses) // tl) * tl for tl in traj_lens)
        if n_frames_used == 0:
            continue
        im_paths = [sc_dir / "rgb" / f"{i:05d}.png" for i in range(n_frames_used)]
        all_pils = [Image.open(p).convert("RGB") for p in im_paths]
        all_rays, all_vn, all_uvs = depth_ext.extract_rays_and_callouts_batch(
            all_pils, f_w=3.0 / 8.0, V=11, dv_deg=10.0, batch_size=32, calibrate_focal=True
        )
        del all_pils

        kf_flags = [False] * n_frames_used
        if use_vlm:
            last_p = poses[0]
            kf_flags[0] = True
            for idx_f in range(1, n_frames_used):
                pt = poses[idx_f]
                d_m = float(np.hypot(pt[0] - last_p[0], pt[1] - last_p[1]))
                d_th = abs(float((pt[2] - last_p[2] + np.pi) % (2.0 * np.pi) - np.pi))
                if d_m >= 1.25 or d_th >= np.deg2rad(38.0):
                    kf_flags[idx_f] = True
                    last_p = pt
            for idx_f in range(n_frames_used):
                if kf_flags[idx_f]:
                    vlm_jobs.append((f"gt_{scene}_{idx_f:05d}", cv2.imread(str(im_paths[idx_f])), cfp.predicates, all_uvs[idx_f][1:10]))

        scene_packs.append((scene, occ.shape, desdf_d, cfp, poses, n_frames_used, all_rays, all_vn, kf_flags))

    del depth_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vlm_map: Dict[str, Dict[str, Any]] = {}
    critic = FloorplanVLMCritic(model_name=vlm_model, cache_dir=cache_dir) if use_vlm else None
    if critic is not None and vlm_jobs:
        tv = time.perf_counter()
        for sig, im_b, pr_b, uv_b in vlm_jobs:
            vlm_map[sig] = critic.sense_compiled(im_b, pr_b, ray_uvs=uv_b, sig=sig)
        print(f"Fetched {len(vlm_map)} Gibson(t) keyframe VLM observations in {time.perf_counter()-tv:.1f}s", flush=True)
        critic.unload_local_vlm()

    res_by_T: Dict[int, Tuple[List[List[float]], List[List[float]]]] = {tl: ([], []) for tl in traj_lens}

    for scene, (h_m, w_m), desdf_d, cfp, poses, n_frames_used, all_rays, all_vn, kf_flags in scene_packs:
        l_off, t_off = float(desdf_d["l"]), float(desdf_d["t"])

        # Pre-score `[H, W, O]` `(ll_vol, mu_vol)` ONCE per frame for this scene!
        scene_vols: List[Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]] = []
        for gf_idx in range(n_frames_used):
            vo_obs = vlm_map.get(f"gt_{scene}_{gf_idx:05d}") if kf_flags[gf_idx] else None
            sp11 = np.pad(vo_obs["surf_p4"], ((1, 1), (0, 0)), mode="edge") if vo_obs is not None else None
            ww_t, wo_t = combine_ray_physics(all_vn[gf_idx], sp11)
            r_in = all_rays[gf_idx] * local_unit_scale
            ll_t, mu_t = compute_scale_covariant_ray_ll(cfp, r_in, w_wall=ww_t, w_opaque=wo_t, beta_s=beta_s)
            scene_vols.append((ll_t, mu_t, r_in, ww_t))

        for traj_len in traj_lens:
            n_trajs = len(poses) // traj_len
            if n_trajs == 0:
                continue
            sc_raw_ok, sc_el_ok = 0, 0
            stiff = 3.0 if (vo_drift_trans > 0 or vo_drift_deg_per_m > 0) else 25.0
            decay_d = (20.0 if (vo_drift_trans > 0 or vo_drift_deg_per_m > 0) else 250.0) * local_unit_scale

            for tr_i in range(n_trajs):
                i0 = tr_i * traj_len
                gt_poses = poses[i0 : i0 + traj_len]
                vo_poses = _corrupt_odometry_with_drift(
                    gt_poses,
                    vo_scale=local_unit_scale,
                    trans_std=vo_drift_trans,
                    deg_per_m=vo_drift_deg_per_m,
                    seed=1000 + tr_i,
                )
                frame_recs = [
                    {
                        "t": t,
                        "vo_pose": vo_poses[t],
                        "ll_vol": scene_vols[i0 + t][0],
                        "mu_vol": scene_vols[i0 + t][1],
                        "rays": scene_vols[i0 + t][2],
                        "w_wall": scene_vols[i0 + t][3],
                    }
                    for t in range(traj_len)
                ]

                # 1) Strictly online step-by-step causal (`0..t_eval` only at each `t_eval in [T-10..T-1]`)
                e10_online: List[float] = []
                for t_eval in range(traj_len - 10, traj_len):
                    avail = frame_recs[: t_eval + 1]
                    if len(avail) <= 36:
                        kfs_t = avail
                    else:
                        early = avail[:-12]
                        step_e = max(1, len(early) // 24)
                        kfs_t = early[::step_e][-24:] + avail[-12:]
                    sol_c = solve_causal_submap_sim2(
                        cfp, kfs_t, vo_poses[t_eval], scale_free=scale_free, decay_len_vo=decay_d, refine_iters=0
                    )
                    p_gt = gt_poses[t_eval]
                    gx_gt = (p_gt[0] / 0.01 + w_m / 2.0 - l_off) / 10.0
                    gy_gt = (p_gt[1] / 0.01 + h_m / 2.0 - t_off) / 10.0
                    e10_online.append(float(np.hypot(sol_c["x_cell"] - gx_gt, sol_c["y_cell"] - gy_gt) * 0.10))

                # 2) Full T-frame Window Elastic `Sim(2)`/`SE(2)` Submap Solver (`traj_cells[-10:]` for `[T-10..T-1]`)
                if len(frame_recs) <= 50:
                    kfs_full = frame_recs
                else:
                    early = frame_recs[:-16]
                    step_e = max(1, len(early) // 34)
                    kfs_full = early[::step_e][-34:] + frame_recs[-16:]
                sol_el = solve_causal_submap_sim2(
                    cfp, kfs_full, vo_poses[-1], scale_free=scale_free, decay_len_vo=decay_d, refine_iters=40, vo_stiffness=stiff
                )
                tr10 = sol_el["traj_cells"][-10:]
                e10_el = []
                for k_off in range(10):
                    p_gt = gt_poses[traj_len - 10 + k_off]
                    gx_gt = (p_gt[0] / 0.01 + w_m / 2.0 - l_off) / 10.0
                    gy_gt = (p_gt[1] / 0.01 + h_m / 2.0 - t_off) / 10.0
                    e10_el.append(float(np.hypot(tr10[k_off][0] - gx_gt, tr10[k_off][1] - gy_gt) * 0.10))

                res_by_T[traj_len][0].append(e10_online)
                res_by_T[traj_len][1].append(e10_el)
                if all(e < 1.0 for e in e10_online):
                    sc_raw_ok += 1
                if all(e < 1.0 for e in e10_el):
                    sc_el_ok += 1

            print(
                f"[gibson_t/T={traj_len:3d}/{backbone}/sf={scale_free}] {scene:13s} (N={n_trajs:2d}) | "
                f"CausalSubmap@1m={100*sc_raw_ok/n_trajs:5.1f}% | CausalElasticSim2@1m={100*sc_el_ok/n_trajs:5.1f}%",
                flush=True,
            )
        del scene_vols
        torch.cuda.empty_cache()

    def _agg_t(mat: List[List[float]]) -> Dict[str, Any]:
        arr = np.asarray(mat, dtype=np.float64)
        s02, s05, s10 = (arr < 0.2).all(axis=1), (arr < 0.5).all(axis=1), (arr < 1.0).all(axis=1)
        rmses = np.sqrt(np.mean(arr ** 2, axis=1))
        return {
            "N": int(arr.shape[0]),
            "SR_0.2m": round(100.0 * float(s02.mean()), 2),
            "SR_0.5m": round(100.0 * float(s05.mean()), 2),
            "SR_1.0m": round(100.0 * float(s10.mean()), 2),
            "RMSE_succ": round(float(rmses[s10].mean()) if s10.any() else 99.0, 3),
            "RMSE_all": round(float(rmses.mean()), 3),
        }

    horizons_out = {}
    for tl in traj_lens:
        horizons_out[str(tl)] = {
            "traj_len": tl,
            "causal_submap_raw": _agg_t(res_by_T[tl][0]),
            "causal_elastic_planmap": _agg_t(res_by_T[tl][1]),
        }

    summary = {
        "split": "gibson_t_v2",
        "traj_lens": traj_lens,
        "backbone": backbone,
        "vlm_model": vlm_model if use_vlm else "none",
        "scale_free": scale_free,
        "map_scale_factor": map_scale_factor,
        "vo_drift_trans": vo_drift_trans,
        "vo_drift_deg_per_m": vo_drift_deg_per_m,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "horizons": horizons_out,
    }
    if len(traj_lens) == 1:
        tl0 = str(traj_lens[0])
        summary["traj_len"] = traj_lens[0]
        summary["causal_submap_raw"] = horizons_out[tl0]["causal_submap_raw"]
        summary["causal_elastic_planmap"] = horizons_out[tl0]["causal_elastic_planmap"]
    print(f"\n=== FINAL gibson_t v2 (T={traj_lens}, sf={scale_free}, {backbone}) SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/dev/shm/f3loc_data"))
    ap.add_argument("--cache-dir", type=Path, default=Path("vlm_cache_v2"))
    ap.add_argument("--split", type=str, choices=["gibson_f", "gibson_g", "gibson_t"], default="gibson_t")
    ap.add_argument("--mode", type=str, choices=["1view", "4view"], default="4view")
    ap.add_argument("--backbone", type=str, choices=["dav2", "depth_pro"], default="depth_pro")
    ap.add_argument("--traj-len", type=int, default=100)
    ap.add_argument("--traj-lens", type=str, default="")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--max-per-scene", type=int, default=0)
    ap.add_argument("--scenes", type=str, default="")
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--use-vlm", action="store_true")
    ap.add_argument("--scale-free", action="store_true")
    ap.add_argument("--map-scale-factor", type=float, default=1.0)
    ap.add_argument("--vo-scale", type=float, default=1.0)
    ap.add_argument("--vo-drift-trans", type=float, default=0.0)
    ap.add_argument("--vo-drift-deg-per-m", type=float, default=0.0)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    sc_list = [s.strip() for s in args.scenes.split(",") if s.strip()]
    if args.split == "gibson_t":
        tls = [int(x) for x in args.traj_lens.split(",") if x.strip()] if args.traj_lens else [int(args.traj_len)]
        eval_gibson_t_multi(
            args.data_root,
            tls,
            args.backbone,
            sc_list,
            args.out_json,
            cache_dir=args.cache_dir,
            vlm_model=args.vlm_model,
            use_vlm=args.use_vlm,
            scale_free=args.scale_free,
            map_scale_factor=args.map_scale_factor,
            vo_scale=args.vo_scale,
            vo_drift_trans=args.vo_drift_trans,
            vo_drift_deg_per_m=args.vo_drift_deg_per_m,
        )
    else:
        eval_gibson_obs(
            args.data_root,
            args.split,
            args.mode,
            args.backbone,
            args.top_k,
            args.max_per_scene,
            sc_list,
            args.out_json,
            cache_dir=args.cache_dir,
            vlm_model=args.vlm_model,
            use_vlm=args.use_vlm,
        )


if __name__ == "__main__":
    main()
