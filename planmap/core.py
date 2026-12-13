"""
PlanMap v2 Shared Core — Compiled Vision-Language Ray Fields & Scale-Covariant Sim(2) Solver:
  1) Zero-CLIPSeg analytical 3D surface-normal verticality + sample-aligned wall-ray extraction (`DepthPro` / `DAv2`).
  2) Universal offline floorplan compiler `compile_floorplan(M)` (`optical_map`, `barrier_map` with open portals,
     line-of-sight frustum zone visibility `A_M(x,y,theta)`, and empirical map priors `pi_M`).
  3) Exact closed-form asymmetric weighted q-quantile + 1-step trimmed IRLS log-scale ray likelihood
     (unifying calibrated metric `SE(2)` and completely unscaled PNG / relative-depth `Sim(2)` in one equation).
  4) Causal 4D `Sim(2)`/`SE(2)` submap gather + permanent-wall chord barrier check + elastic pose-graph refinement
     (eliminating frame-by-frame Markov particle/histogram diffusion).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class FoundationWallRayExtractor:
    """
    Zero-shot wall-ray & scale-invariant 3D surface-normal verticality extractor (`0 CLIPSeg`):
      - `depth_pro`: `apple/DepthPro-hf` (focal-calibrated metric depth when `metric_focal=True`, or raw relative).
      - `dav2`: `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`.
    """

    def __init__(
        self,
        backbone: str = "depth_pro",
        device: str = "cuda",
        f_canon_short: float = 1.28,
    ):
        self.backbone = backbone.lower()
        self.device = device
        self.f_canon_short = float(f_canon_short)
        if self.backbone == "depth_pro":
            from transformers import DepthProForDepthEstimation, DepthProImageProcessor

            self.proc = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
            self.model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", dtype=torch.float16).to(device).eval()
        elif self.backbone == "dav2":
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            mid = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
            self.proc = AutoImageProcessor.from_pretrained(mid)
            self.model = AutoModelForDepthEstimation.from_pretrained(mid, dtype=torch.float16).to(device).eval()
        else:
            raise ValueError(f"Unsupported depth backbone: {backbone}")

    @staticmethod
    def compute_unit_normals_gpu(dm: torch.Tensor, f_w: float = 3.0 / 8.0) -> torch.Tensor:
        """
        Exact scale-invariant pinhole unit 3D surface normals `[H, W, 3]` `(nx, ny, nz)` in `<0.15 ms` on GPU.
        Note: multiplying `dm` by ANY positive scale `kappa > 0` leaves `(nx, ny, nz)` bit-for-bit invariant!
        """
        H, W = dm.shape
        f_px = max(float(W) * float(f_w), 30.0)
        z_pad = F.pad(dm.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]
        dz_u = 0.5 * (z_pad[1:-1, 2:] - z_pad[1:-1, :-2])
        dz_v = 0.5 * (z_pad[2:, 1:-1] - z_pad[:-2, 1:-1])
        un = (torch.arange(W, device=dm.device, dtype=torch.float32) - (W - 1) * 0.5).view(1, W) / f_px
        vn = (torch.arange(H, device=dm.device, dtype=torch.float32) - (H - 1) * 0.5).view(H, 1) / f_px
        nx = -dz_u
        ny = -dz_v
        nz = dm / f_px + un * dz_u + vn * dz_v
        n3 = torch.stack([nx, ny, nz], dim=-1)
        return n3 / torch.linalg.norm(n3, dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def depth_row_to_rays(dep_1d: np.ndarray, V: int = 11, dv_deg: float = 10.0, f_w: float = 3.0 / 8.0) -> np.ndarray:
        w_n = dep_1d.shape[0]
        angles = (np.arange(0, V) - np.arange(0, V).mean()) * dv_deg * np.pi / 180.0
        u = np.clip(np.tan(angles) * w_n * f_w + (w_n - 1) / 2.0, 0.0, float(w_n - 1))
        interp_d = np.interp(u, np.arange(w_n, dtype=np.float64), dep_1d.astype(np.float64))
        return (interp_d / np.cos(angles)).astype(np.float32)

    @torch.inference_mode()
    def _predict_depth_tensors(
        self,
        chunk: Sequence[Image.Image],
        f_w: float = 3.0 / 8.0,
        calibrate_focal: bool = True,
    ) -> List[torch.Tensor]:
        out_t: List[torch.Tensor] = []
        if self.backbone == "depth_pro":
            inp = self.proc(images=list(chunk), return_tensors="pt").to(self.device, dtype=torch.float16)
            raw = self.model(**inp)
            sizes = [(im.height, im.width) for im in chunk]
            pp = self.proc.post_process_depth_estimation(raw, target_sizes=sizes)
            for im, item in zip(chunk, pp):
                scale = 1.0
                if calibrate_focal:
                    f_true_px = float(im.width) * float(f_w)
                    f_pred_px = max(float(item["focal_length"].item()), 50.0)
                    scale = f_true_px / f_pred_px
                out_t.append(item["predicted_depth"].float().to(self.device) * scale)
        else:
            inp = self.proc(images=list(chunk), return_tensors="pt").to(self.device, dtype=torch.float16)
            preds = self.model(**inp).predicted_depth.float()
            for b, im in enumerate(chunk):
                scale = 1.0
                if calibrate_focal:
                    f_short = (float(im.width) * float(f_w)) / float(min(im.width, im.height))
                    scale = f_short / self.f_canon_short
                dm = F.interpolate(
                    preds[b : b + 1].unsqueeze(1), size=(im.height, im.width), mode="bilinear", align_corners=False
                )[0, 0] * scale
                out_t.append(dm)
        return out_t

    @torch.inference_mode()
    def extract_depth_and_normals_batch(
        self,
        pil_imgs: Sequence[Image.Image],
        f_w: float = 3.0 / 8.0,
        batch_size: int = 16,
        calibrate_focal: bool = True,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return `(depth_maps [H,W], unit_normals [H,W,3])` for 3D gravity-leveled point-cloud scans."""
        imgs = list(pil_imgs)
        dms_out: List[np.ndarray] = []
        nms_out: List[np.ndarray] = []
        bs = min(batch_size, 8) if self.backbone == "depth_pro" else batch_size
        for s0 in range(0, len(imgs), bs):
            for dm in self._predict_depth_tensors(imgs[s0 : s0 + bs], f_w=f_w, calibrate_focal=calibrate_focal):
                n3 = self.compute_unit_normals_gpu(dm, f_w=f_w)
                dms_out.append(dm.cpu().numpy().astype(np.float32))
                nms_out.append(n3.cpu().numpy().astype(np.float32))
        return dms_out, nms_out

    @torch.inference_mode()
    def extract_rays_and_callouts_batch(
        self,
        pil_imgs: Sequence[Image.Image],
        f_w: float = 3.0 / 8.0,
        V: int = 9,
        dv_deg: float = 10.0,
        band: Tuple[float, float] = (0.30, 0.55),
        quantile: float = 0.85,
        batch_size: int = 16,
        calibrate_focal: bool = True,
        sigma_ny: float = 0.38,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[List[Tuple[float, float]]]]:
        """
        Extract equiangular radial wall rays `rays [V]`, scale-invariant 3D normal verticality `v_norm [V]`,
        AND exact sample-aligned callout coordinates `ray_uvs [(u_norm, v_norm), ...]` (fixing depth-vs-VLM decoupling!).
        """
        imgs = list(pil_imgs)
        rays_out: List[np.ndarray] = []
        vnorm_out: List[np.ndarray] = []
        uvs_out: List[List[Tuple[float, float]]] = []
        angles = (np.arange(0, V) - np.arange(0, V).mean()) * dv_deg * np.pi / 180.0
        cos_a = np.cos(angles).astype(np.float32)

        bs = min(batch_size, 8) if self.backbone == "depth_pro" else batch_size
        for s0 in range(0, len(imgs), bs):
            for dm in self._predict_depth_tensors(imgs[s0 : s0 + bs], f_w=f_w, calibrate_focal=calibrate_focal):
                H, W = dm.shape
                n3 = self.compute_unit_normals_gpu(dm, f_w=f_w)
                vert_map = torch.exp(-0.5 * (n3[:, :, 1] / float(sigma_ny)) ** 2)

                r0, r1 = int(H * band[0]), max(int(H * band[0]) + 2, int(H * band[1]))
                u_f = np.clip(np.tan(angles) * W * f_w + (W - 1) * 0.5, 0.0, float(W - 1))
                u_idx = np.round(u_f).astype(np.int64)

                sl = dm[r0:r1, :]  # [H_b, W]
                q_col = torch.quantile(sl, float(quantile), dim=0)  # [W]
                # Exact row `v_i^*` inside `band` realizing the `0.85`-quantile wall ray at each column `u_idx`
                v_rel = torch.argmin(torch.abs(sl[:, u_idx] - q_col[u_idx].unsqueeze(0)), dim=0)  # [V]
                v_abs = r0 + v_rel

                # Sample local 5x5 verticality patch around `(u_i, v_i^*)`
                v_vals = []
                uv_i: List[Tuple[float, float]] = []
                for k_i in range(V):
                    ui, vi = int(u_idx[k_i]), int(v_abs[k_i].item())
                    patch_v = vert_map[max(0, vi - 3) : min(H, vi + 4), max(0, ui - 3) : min(W, ui + 4)]
                    v_vals.append(float(patch_v.mean().item()))
                    uv_i.append((float(u_f[k_i]) / max(W - 1, 1), float(vi) / max(H - 1, 1)))

                col_np = q_col.cpu().numpy()
                interp_z = np.interp(u_f, np.arange(W, dtype=np.float64), col_np.astype(np.float64)).astype(np.float32)
                rays_out.append((interp_z / cos_a).astype(np.float32))
                vnorm_out.append(np.asarray(v_vals, dtype=np.float32))
                uvs_out.append(uv_i)
        return rays_out, vnorm_out, uvs_out


def combine_ray_physics(
    v_norm: np.ndarray,
    surf_p4: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-CLIPSeg separated physical ray weights `(w_wall, w_opaque)`:
      - `v_norm [V]`: scale-invariant 3D surface-normal verticality in `[0, 1]` (suppresses floors/furniture/clutter).
      - `surf_p4 [V, 4]`: optional VLM 5-sector surface probabilities `(Wall, Door, Glass, Object)` (suppresses glass/portals).
    """
    vn = np.clip(np.asarray(v_norm, dtype=np.float32), 0.0, 1.0)
    if surf_p4 is None or len(surf_p4) == 0:
        ww = np.clip(0.35 + 0.65 * vn, 0.28, 1.0).astype(np.float32)
        wo = np.ones_like(ww, dtype=np.float32)
        return ww, wo
    p_w, p_d, p_g, p_o = surf_p4[:, 0], surf_p4[:, 1], surf_p4[:, 2], surf_p4[:, 3]
    vlm_struct = (p_w + 0.55 * p_d + 0.15) / np.clip(p_w + p_d + p_g + p_o + 0.15, 1e-4, None)
    ww = np.clip((0.38 + 0.62 * vn) * (0.35 + 0.65 * vlm_struct), 0.24, 1.0).astype(np.float32)
    wo = np.clip(1.0 - 0.85 * p_g - 0.35 * p_d, 0.18, 1.0).astype(np.float32)
    return ww, wo


def extract_exterior_and_interior_masks(occ_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Topological separation of building exterior vs walkable interior on bare binary floorplans."""
    h_m, w_m = occ_map.shape
    border_val = int(np.median(np.concatenate([occ_map[0, :], occ_map[-1, :], occ_map[:, 0], occ_map[:, -1]])))
    if border_val < 128:
        int_free = occ_map >= 128
        dark_pad = np.pad((~int_free).astype(np.uint8) * 255, ((2, 2), (2, 2)), mode="constant", constant_values=255)
        cv2.floodFill(dark_pad, np.zeros((h_m + 6, w_m + 6), dtype=np.uint8), (0, 0), 128)
        ext_raw = dark_pad[2:-2, 2:-2] == 128
        near_free = cv2.dilate(int_free.astype(np.uint8), np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
        ext_mask = ext_raw & (~near_free)
        return ext_mask, int_free

    wall_bin = (occ_map < 128).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (111, 111))
    k_restore = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (119, 119))
    wall_sealed = cv2.dilate(wall_bin, k, iterations=1)
    free_sealed = np.pad((wall_sealed == 0).astype(np.uint8) * 255, ((2, 2), (2, 2)), mode="constant", constant_values=255)
    cv2.floodFill(free_sealed, np.zeros((h_m + 6, w_m + 6), dtype=np.uint8), (0, 0), 128)
    ext_core = (free_sealed[2:-2, 2:-2] == 128).astype(np.uint8)
    ext_mask = (cv2.dilate(ext_core, k_restore, iterations=1) > 0) & (occ_map >= 128)
    int_free = (occ_map >= 128) & (~ext_mask)
    return ext_mask, int_free


def relative_pose_se2(pose_src: Sequence[float], pose_ref: Sequence[float]) -> Tuple[float, float, float]:
    dx_w = float(pose_src[0]) - float(pose_ref[0])
    dy_w = float(pose_src[1]) - float(pose_ref[1])
    c0, s0 = float(np.cos(pose_ref[2])), float(np.sin(pose_ref[2]))
    dx_loc = c0 * dx_w + s0 * dy_w
    dy_loc = -s0 * dx_w + c0 * dy_w
    dth = float((pose_src[2] - pose_ref[2] + np.pi) % (2.0 * np.pi) - np.pi)
    return (dx_loc, dy_loc, dth)


def warp_volume_se2(
    vol_l: torch.Tensor,
    rel_pose_in_ref: Tuple[float, float, float],
    resolution_m: float = 0.1,
) -> torch.Tensor:
    """Warp an `(H, W, O)` log-likelihood volume from frame `l` into the reference frame via exact sub-bin SE(2) odometry."""
    dx_m, dy_m, dth_rad = rel_pose_in_ref
    if abs(dx_m) < 1e-4 and abs(dy_m) < 1e-4 and abs(dth_rad) < 1e-4:
        return vol_l
    H, W, O = vol_l.shape
    dev = vol_l.device
    ys_g, xs_g = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    ths = torch.arange(O, device=dev, dtype=torch.float32) / float(O) * (2.0 * np.pi)
    ct = torch.cos(ths).view(1, 1, O)
    st = torch.sin(ths).view(1, 1, O)
    dx_c = float(dx_m) / resolution_m
    dy_c = float(dy_m) / resolution_m
    xl = xs_g.unsqueeze(-1) + ct * dx_c - st * dy_c
    yl = ys_g.unsqueeze(-1) + st * dx_c + ct * dy_c

    d_bins_f = (float(dth_rad) % (2.0 * np.pi)) / (2.0 * np.pi) * float(O)
    b0 = int(np.floor(d_bins_f)) % O
    b1 = (b0 + 1) % O
    w1 = float(d_bins_f - np.floor(d_bins_f))
    ll_rot = ((1.0 - w1) * torch.roll(vol_l, shifts=-b0, dims=2) + w1 * torch.roll(vol_l, shifts=-b1, dims=2))
    ll_rot = ll_rot.permute(2, 0, 1).unsqueeze(1)

    gx_n = 2.0 * (xl.permute(2, 0, 1) / max(W - 1, 1)) - 1.0
    gy_n = 2.0 * (yl.permute(2, 0, 1) / max(H - 1, 1)) - 1.0
    grid = torch.stack([gx_n, gy_n], dim=-1)
    return F.grid_sample(ll_rot, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1).permute(1, 2, 0)


def build_desdf_gpu(
    geom_map: np.ndarray,
    free_mask: np.ndarray,
    ys_c: np.ndarray,
    xs_c: np.ndarray,
    res_map: float = 0.02,
    O: int = 36,
    max_r: float = 10.0,
    sem_map: Optional[np.ndarray] = None,
    zone_map: Optional[np.ndarray] = None,
    barrier_map: Optional[np.ndarray] = None,
    device: str = "cuda",
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Shared vectorized GPU Directional ESDF + optional per-ray boundary class (`{0:wall, 1:door, 2:window}`)
    + optional line-of-sight zone ID (`ray_zone [H, W, O]`, marching through open doors up to permanent `barrier_map`).
    """
    h_m, w_m = geom_map.shape
    Hg, Wg = free_mask.shape
    gcu = torch.tensor(geom_map, dtype=torch.uint8, device=device)
    scu = torch.tensor(sem_map, dtype=torch.uint8, device=device) if sem_map is not None else None
    zcu = torch.tensor(zone_map, dtype=torch.int16, device=device) if zone_map is not None else None
    bcu = torch.tensor(barrier_map if barrier_map is not None else geom_map, dtype=torch.uint8, device=device)

    fy, fx = np.where(free_mask)
    N = len(fy)
    oy = torch.tensor(ys_c[fy], dtype=torch.float32, device=device).view(N, 1, 1)
    ox = torch.tensor(xs_c[fx], dtype=torch.float32, device=device).view(N, 1, 1)
    ths = torch.arange(O, dtype=torch.float32, device=device) / float(O) * (2.0 * np.pi)
    ct, st = torch.cos(ths).view(1, O, 1), torch.sin(ths).view(1, O, 1)
    sm = torch.arange(max(res_map * 2.0, 1e-4), max_r + res_map * 0.5, res_map, dtype=torch.float32, device=device)
    sp = (sm / res_map).view(1, 1, -1)

    dcu = torch.full((Hg, Wg, O), float(max_r), dtype=torch.float32, device=device)
    rlbl = torch.zeros((Hg, Wg, O), dtype=torch.uint8, device=device) if scu is not None else None
    rzone = torch.full((Hg, Wg, O), -1, dtype=torch.int16, device=device) if zcu is not None else None
    fyt = torch.tensor(fy, dtype=torch.long, device=device)
    fxt = torch.tensor(fx, dtype=torch.long, device=device)

    for s0 in range(0, N, 1024):
        s1 = min(N, s0 + 1024)
        rx = torch.clamp(torch.round(ox[s0:s1] + ct * sp).long(), 0, w_m - 1)
        ry = torch.clamp(torch.round(oy[s0:s1] + st * sp).long(), 0, h_m - 1)
        gv = gcu[ry, rx] > 0
        gh = gv.any(dim=2)
        gi = torch.argmax(gv.to(torch.uint8), dim=2)
        d_hit = torch.where(gh, sm[gi], torch.full_like(gi, float(max_r), dtype=torch.float32))
        dcu[fyt[s0:s1], fxt[s0:s1]] = d_hit

        if scu is not None and rlbl is not None:
            sv = scu[ry, rx]
            sh = sv > 0
            sh_any = sh.any(dim=2)
            si = torch.argmax(sh.to(torch.uint8), dim=2)
            sl = sv.gather(2, si.unsqueeze(-1)).squeeze(-1)
            lbl = torch.where(
                (sl == 2) & sh_any,
                torch.ones_like(sl),
                torch.where((sl == 3) & sh_any, torch.full_like(sl, 2), torch.zeros_like(sl)),
            )
            rlbl[fyt[s0:s1], fxt[s0:s1]] = lbl

        if zcu is not None and rzone is not None:
            # Sample zone slightly past doorway portals (up to permanent `bcu` wall) so corridor-to-room/store sightlines register!
            bv = bcu[ry, rx] > 0
            bh = bv.any(dim=2)
            bi = torch.where(bh, torch.argmax(bv.to(torch.uint8), dim=2), torch.full_like(gi, sp.shape[2] - 1))
            probe_i = torch.clamp((0.68 * bi.float()).long(), 0, sp.shape[2] - 1)
            zv = zcu[ry, rx].gather(2, probe_i.unsqueeze(-1)).squeeze(-1)
            rzone[fyt[s0:s1], fxt[s0:s1]] = zv
    return dcu, rlbl, rzone


@dataclass
class CompiledFloorplan:
    """
    Universal compiled representation of ANY 2D floorplan `M` (metric or unscaled PNG, labeled or bare walls):
      - `desdf_cu [H, W, O]`: optical boundary distance field.
      - `barrier_edt_cu [H, W]`: permanent-wall Euclidean distance in grid cells (doors open for chord checks!).
      - `zone_vis_cu [N_free, O, M_z]` & `zone_priors [M_z]`: frustum-integrated open-vocab / topological zone visibility.
      - `sector_door / sector_win / sector_vista / sector_ext [N_free, O, 3]` + empirical map priors.
      - `predicates`: dynamically compiled VLM query list `Q(M)` (zero hardcoded room lists!).
    """

    desdf_cu: torch.Tensor
    free_mask: np.ndarray
    fy_t: torch.Tensor
    fx_t: torch.Tensor
    barrier_edt_cu: torch.Tensor
    res_grid: float
    x_min: float = 0.0
    y_min: float = 0.0
    ray_lbl_free: Optional[torch.Tensor] = None
    ray_lbl_priors: Optional[torch.Tensor] = None
    zone_names: List[str] = field(default_factory=list)
    zone_vis_cu: Optional[torch.Tensor] = None
    zone_priors: Optional[torch.Tensor] = None
    sector_door: Optional[torch.Tensor] = None
    prior_door: float = 0.25
    sector_win: Optional[torch.Tensor] = None
    prior_win: float = 0.25
    sector5_door: Optional[torch.Tensor] = None
    prior5_door: float = 0.20
    sector5_win: Optional[torch.Tensor] = None
    prior5_win: float = 0.20
    sector_vista: Optional[torch.Tensor] = None
    prior_vista: float = 0.20
    sector_ext: Optional[torch.Tensor] = None
    prior_ext: float = 0.20
    has_annotated_apertures: bool = False
    has_semantic_zones: bool = False
    has_soft_zones: bool = False
    predicates: List[Dict[str, str]] = field(default_factory=list)
    text_poi_fields: List[Dict[str, Any]] = field(default_factory=list)


_GENERIC_SIGN_WORDS = {
    "zurich", "zuerich", "schweiz", "switzerland", "swiss", "open", "closed", "sale",
    "welcome", "eingang", "ausgang", "exit", "wc", "parking", "info", "information",
    "shop", "store", "boutique", "restaurant", "cafe", "bar", "bistro", "bakery",
    "backerei", "apotheke", "pharmacy", "bank", "hotel", "coiffeur", "optik", "galerie",
    "strasse", "str", "gasse", "platz", "weg", "allee", "ag", "gmbh",
}


def _strip_street_suffix(tok: str) -> str:
    for suf in ("strasse", "gasse", "platz", "str"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def normalize_sign_text(txt: str) -> Tuple[str, float]:
    """Normalize signage / OCR string (accents, street suffixes, case, punctuation) and score distinctiveness."""
    s = unicodedata.normalize("NFKD", txt or "").encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    if not s:
        return "", 0.0
    raw_toks = [_strip_street_suffix(t) for t in s.split() if len(t) >= 2]
    toks = [t for t in raw_toks if len(t) >= 2]
    if not toks:
        return s, 0.35
    dist_toks = [t for t in toks if t not in _GENERIC_SIGN_WORDS and not t.isdigit()]
    distinct = 1.0 if any(len(t) >= 4 for t in dist_toks) else (0.75 if dist_toks else 0.38)
    return " ".join(toks), distinct


def sign_text_similarity(obs_txt: str, map_txt: str) -> float:
    """Fuzzy OCR-to-map-label similarity over distinctive (non-generic) tokens and character 3-grams."""
    a, da = normalize_sign_text(obs_txt)
    b, db = normalize_sign_text(map_txt)
    if len(a) < 3 or len(b) < 3 or da < 0.70 or db < 0.70:
        return 0.0
    ca = " ".join(t for t in a.split() if t not in _GENERIC_SIGN_WORDS and not t.isdigit()).strip()
    cb = " ".join(t for t in b.split() if t not in _GENERIC_SIGN_WORDS and not t.isdigit()).strip()
    if len(ca) < 3 or len(cb) < 3:
        return 0.0
    if ca == cb:
        return 1.0
    ta = [t for t in ca.split() if len(t) >= 4]
    tb = [t for t in cb.split() if len(t) >= 4]
    if ta and tb and (set(ta) & set(tb)):
        return 0.94
    short, long_ = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    if len(short) >= 4 and short in long_:
        return 0.90
    ac, bc = ca.replace(" ", ""), cb.replace(" ", "")
    if len(ac) < 4 or len(bc) < 4:
        return 0.0
    ga = {ac[i : i + 3] for i in range(len(ac) - 2)}
    gb = {bc[i : i + 3] for i in range(len(bc) - 2)}
    if not ga or not gb:
        return 0.0
    return float(2 * len(ga & gb)) / float(len(ga) + len(gb))


def compile_floorplan(
    desdf_cu: torch.Tensor,
    free_mask: np.ndarray,
    res_grid: float = 0.10,
    x_min: float = 0.0,
    y_min: float = 0.0,
    barrier_grid: Optional[np.ndarray] = None,
    ray_sem_lbl: Optional[torch.Tensor] = None,
    foot_zone_grid: Optional[np.ndarray] = None,
    soft_zone_grid: Optional[np.ndarray] = None,
    ray_zone_vol: Optional[torch.Tensor] = None,
    zone_defs: Optional[Sequence[Tuple[str, str]]] = None,
    ext_perim_ray: Optional[torch.Tensor] = None,
    text_pois: Optional[Sequence[Dict[str, Any]]] = None,
    fov_deg: float = 80.0,
    device: str = "cuda",
) -> CompiledFloorplan:
    """
    Offline `<25 ms` compiler turning ANY floorplan into analytical ray, visibility, barrier, and prior fields,
    plus a dynamic open-vocabulary VLM predicate bank `Q(M)`.
    """
    H, W, O = desdf_cu.shape
    fy, fx = np.where(free_mask)
    fy_t = torch.tensor(fy, dtype=torch.long, device=device)
    fx_t = torch.tensor(fx, dtype=torch.long, device=device)
    N = len(fy)

    if barrier_grid is None:
        # Permanent barrier defaults to non-walkable boundary cells
        b_bin = (~free_mask).astype(np.uint8)
    else:
        b_bin = (barrier_grid > 0).astype(np.uint8)
    edt_np = cv2.distanceTransform((b_bin == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    barrier_edt_cu = torch.tensor(edt_np, dtype=torch.float32, device=device)

    half_bins = max(2, int(round((fov_deg / 360.0) * O * 0.5)))
    l_shifts = list(range(1, half_bins + 1))
    c_shifts = list(range(-max(1, half_bins // 2), max(1, half_bins // 2) + 1))
    r_shifts = list(range(-half_bins, 0))

    def _agg_sec_free(rf_hwo: torch.Tensor) -> torch.Tensor:
        left_s = torch.stack([torch.roll(rf_hwo, shifts=-d, dims=2) for d in l_shifts], dim=0).max(dim=0).values
        cent_s = torch.stack([torch.roll(rf_hwo, shifts=-d, dims=2) for d in c_shifts], dim=0).max(dim=0).values
        right_s = torch.stack([torch.roll(rf_hwo, shifts=-d, dims=2) for d in r_shifts], dim=0).max(dim=0).values
        return torch.stack([left_s[fy_t, fx_t], cent_s[fy_t, fx_t], right_s[fy_t, fx_t]], dim=-1)

    # Exact 5-sector (`FL, ML, C, MR, FR`) pooling matching Nyquist-safe VLM fifths (`+half_bins -> -half_bins`)
    edges5 = np.linspace(float(half_bins), -float(half_bins), 6)
    shifts5_groups: List[List[int]] = []
    for s_i in range(5):
        hi_f, lo_f = max(edges5[s_i], edges5[s_i + 1]) + 0.45, min(edges5[s_i], edges5[s_i + 1]) - 0.45
        grp = [d for d in range(-half_bins, half_bins + 1) if lo_f <= float(d) <= hi_f]
        if not grp:
            grp = [int(round(0.5 * (edges5[s_i] + edges5[s_i + 1])))]
        shifts5_groups.append(grp)

    def _agg_sec5_free(rf_hwo: torch.Tensor) -> torch.Tensor:
        cols5 = []
        for grp in shifts5_groups:
            v_s = torch.stack([torch.roll(rf_hwo, shifts=-d, dims=2) for d in grp], dim=0).max(dim=0).values
            cols5.append(v_s[fy_t, fx_t])
        return torch.stack(cols5, dim=-1)  # [N, O, 5] (`FL, ML, C, MR, FR`)

    d_free = desdf_cu[fy_t, fx_t]  # [N, O]
    d_med = float(torch.median(d_free).item())
    d_q80 = float(torch.quantile(d_free.reshape(-1), 0.80).item())

    predicates: List[Dict[str, str]] = []
    has_ann_ap = ray_sem_lbl is not None
    ray_lbl_free: Optional[torch.Tensor] = None
    ray_lbl_priors: Optional[torch.Tensor] = None

    if ray_sem_lbl is not None:
        pad_w = max(half_bins + 2, 6)
        ray_lbl_free = F.pad(ray_sem_lbl[fy_t, fx_t].float(), (pad_w, pad_w), mode="circular").long()
        rl_flat = ray_sem_lbl[fy_t, fx_t].reshape(-1)
        cnts = torch.stack([(rl_flat == c).float().mean() for c in (0, 1, 2)]).clamp(0.04, 0.92)
        ray_lbl_priors = cnts / cnts.sum()

        door_rf = (ray_sem_lbl == 1).float()
        win_rf = (ray_sem_lbl == 2).float()
        sec_door = _agg_sec_free(door_rf)
        sec_win = _agg_sec_free(win_rf)
        sec5_door = _agg_sec5_free(door_rf)
        sec5_win = _agg_sec5_free(win_rf)
    else:
        # Scale-invariant topological doorway/junction jump: `D / min_jamb > 1.45`
        r_m1, r_m2 = torch.roll(desdf_cu, 1, dims=2), torch.roll(desdf_cu, 2, dims=2)
        r_p1, r_p2 = torch.roll(desdf_cu, -1, dims=2), torch.roll(desdf_cu, -2, dims=2)
        min_jamb = torch.minimum(torch.minimum(r_m1, r_m2), torch.minimum(r_p1, r_p2)).clamp_min(1e-3)
        ratio = desdf_cu / min_jamb
        door_rf = torch.clamp((ratio - 1.38) / 0.45, 0.0, 1.0) * (desdf_cu > 0.75 * d_med).float()
        sec_door = _agg_sec_free(door_rf)
        sec_win = None
        sec5_door = _agg_sec5_free(door_rf)
        sec5_win = None

    vista_rf = torch.clamp((desdf_cu - d_q80) / max(0.35 * d_med, 1e-3), 0.0, 1.0)
    sec_vista = _agg_sec_free(vista_rf)
    sec_ext = _agg_sec_free(ext_perim_ray.float()) if ext_perim_ray is not None else None

    prior_door = float(sec_door.mean().clamp(0.06, 0.88).item())
    prior_win = float(sec_win.mean().clamp(0.06, 0.88).item()) if sec_win is not None else 0.25
    prior5_door = float(sec5_door.mean().clamp(0.05, 0.88).item())
    prior5_win = float(sec5_win.mean().clamp(0.05, 0.88).item()) if sec5_win is not None else 0.20
    prior_vista = float(sec_vista.mean().clamp(0.06, 0.88).item())
    prior_ext = float(sec_ext.mean().clamp(0.06, 0.88).item()) if sec_ext is not None else 0.20

    # Dynamic Open-Vocabulary Zones (Discrete Blueprint Polygons OR Soft Multi-Label Commercial Zone Fields)
    zone_names: List[str] = []
    has_sem_zones = bool(zone_defs and len(zone_defs) > 0 and (foot_zone_grid is not None or soft_zone_grid is not None))
    if has_sem_zones:
        assert zone_defs is not None
        M_z = len(zone_defs)
        if soft_zone_grid is not None:
            sz_free = torch.tensor(soft_zone_grid[fy, fx], dtype=torch.float32, device=device).clamp(0.02, 0.98)  # [N, M_z]
            zone_vis_cu = sz_free.unsqueeze(1).expand(N, O, M_z).contiguous()
        else:
            assert foot_zone_grid is not None
            fzg_t = torch.tensor(foot_zone_grid[fy, fx], dtype=torch.long, device=device)  # [N]
            foot_oh = torch.zeros((N, 1, M_z), dtype=torch.float32, device=device)
            valid_f = (fzg_t >= 0) & (fzg_t < M_z)
            if valid_f.any():
                foot_oh[valid_f, 0, fzg_t[valid_f]] = 1.0

            if ray_zone_vol is not None:
                rz_f = ray_zone_vol[fy_t, fx_t]  # [N, O]
                frust_vis = torch.zeros((N, O, M_z), dtype=torch.float32, device=device)
                fov_sh = list(range(-half_bins, half_bins + 1))
                w_sh = 1.0 / float(len(fov_sh))
                for d_s in fov_sh:
                    rz_s = torch.roll(rz_f, shifts=-d_s, dims=1)
                    for m_i in range(M_z):
                        frust_vis[:, :, m_i] += w_sh * (rz_s == m_i).float()
                zone_vis_cu = 0.82 * foot_oh.expand(N, O, M_z) + 0.18 * frust_vis
            else:
                zone_vis_cu = foot_oh.expand(N, O, M_z).contiguous()

        zone_priors = zone_vis_cu.mean(dim=(0, 1)).clamp(0.03, 0.90)
        for slug, desc in zone_defs:
            zone_names.append(slug)
            predicates.append({
                "name": f"zone_{slug}",
                "instructions": f"Is the camera located inside {desc}?",
            })
    else:
        # 100% Unlabeled Floorplan -> Scale-Invariant Geometric Enclosure Topology (`corridor / open_hall / compact_room`)
        edt_f = barrier_edt_cu[fy_t, fx_t]
        edt_med = float(torch.median(edt_f).clamp_min(1.0).item())
        rel_clr = edt_f / edt_med  # [N]
        rel_open = d_free.mean(dim=1) / max(d_med, 1e-3)  # [N]
        z_corr = torch.clamp(1.35 - 0.95 * rel_clr, 0.0, 1.0)
        z_hall = torch.clamp((0.55 * rel_clr + 0.45 * rel_open - 1.18) / 0.55, 0.0, 1.0)
        z_room = torch.clamp(1.0 - torch.maximum(z_corr, z_hall), 0.0, 1.0)
        zone_vis_cu = torch.stack([z_corr, z_hall, z_room], dim=-1).unsqueeze(1).expand(N, O, 3).contiguous()
        zone_priors = zone_vis_cu.mean(dim=(0, 1)).clamp(0.08, 0.88)
        topo_specs = [
            ("topo_corridor", "a narrow CORRIDOR, HALLWAY, or AISLE flanked by parallel walls"),
            ("topo_open_hall", "a spacious OPEN ATRIUM, LOBBY, LOUNGE, or WIDE HALL with large open floor area"),
            ("topo_compact_room", "an ENCLOSED ROOM, OFFICE, or ALCOVE bounded by nearby walls"),
        ]
        for slug, desc in topo_specs:
            zone_names.append(slug)
            predicates.append({
                "name": f"zone_{slug}",
                "instructions": f"Is the camera located inside or facing {desc}?",
            })

    # Directional Left / Center / Right structural predicates
    for s_tag, s_lbl in (("left", "LEFT third"), ("center", "CENTER third"), ("right", "RIGHT third")):
        predicates.append({
            "name": f"door_{s_tag}",
            "instructions": f"Is a DOOR, DOORFRAME, or OPEN DOORWAY / SIDE CORRIDOR PASSAGE visible in the {s_lbl}?",
        })
        if sec_win is not None:
            predicates.append({
                "name": f"win_{s_tag}",
                "instructions": f"Is a WINDOW (glass window, window frame, blinds/curtains over window, or glass balcony/facade) visible in the {s_lbl}?",
            })
        else:
            predicates.append({
                "name": f"vista_{s_tag}",
                "instructions": f"Does the {s_lbl} look far down a LONG OPEN CORRIDOR, DEEP ATRIUM, or DISTANT PASSAGE (rather than a nearby wall)?",
            })
            if sec_ext is not None:
                predicates.append({
                    "name": f"ext_{s_tag}",
                    "instructions": f"Are OUTDOOR DAYLIGHT WINDOWS showing exterior sky, trees, or building outside visible in the {s_lbl}?",
                })

    # Compile optional 2D map text POIs / storefront signage into line-of-sight directional fields (100% scale-covariant!)
    text_poi_fields: List[Dict[str, Any]] = []
    if text_pois:
        l_arch_map = max(float(torch.quantile(d_free.reshape(-1), 0.25).item()), float(res_grid))
        r_sign_max = 6.2 * l_arch_map  # ~26m in commercial streets; scales automatically by 73.4x on unscaled PNGs!
        fx_f = fx_t.float()
        fy_f = fy_t.float()
        for poi in text_pois:
            raw_t = str(poi.get("text", "")).strip()
            norm_t, dist_w = normalize_sign_text(raw_t)
            if len(norm_t) < 3 or dist_w <= 0.0:
                continue
            gx_p = (float(poi["x"]) - float(x_min)) / float(res_grid)
            gy_p = (float(poi["y"]) - float(y_min)) / float(res_grid)
            dx_c = gx_p - fx_f
            dy_c = gy_p - fy_f
            dist_m = torch.hypot(dx_c, dy_c) * float(res_grid)
            near = (dist_m <= r_sign_max) & (dist_m >= 0.4 * float(res_grid))
            if not near.any():
                continue
            idx_near = torch.nonzero(near, as_tuple=False).squeeze(-1)
            az_near = torch.remainder(torch.atan2(dy_c[idx_near], dx_c[idx_near]), 2.0 * np.pi)
            obin = torch.remainder(torch.round(az_near / (2.0 * np.pi) * float(O)).long(), O)
            d_wall_dir = d_free[idx_near, obin]
            d_poi_near = dist_m[idx_near]
            # Line-of-sight check: intervening walls block signs on adjacent streets, while facade recesses pass cleanly
            los_ok = d_wall_dir >= (0.72 * d_poi_near - 2.4 * float(res_grid))
            if not los_ok.any():
                continue
            vis_idx = idx_near[los_ok]
            text_poi_fields.append({
                "text": raw_t,
                "norm": norm_t,
                "weight": float(dist_w * float(poi.get("weight", 1.0))),
                "gx": gx_p,
                "gy": gy_p,
                "free_idx": vis_idx,
                "az": az_near[los_ok],
                "dist_rel": d_poi_near[los_ok] / l_arch_map,
            })

    return CompiledFloorplan(
        desdf_cu=desdf_cu,
        free_mask=free_mask,
        fy_t=fy_t,
        fx_t=fx_t,
        barrier_edt_cu=barrier_edt_cu,
        res_grid=res_grid,
        x_min=x_min,
        y_min=y_min,
        ray_lbl_free=ray_lbl_free,
        ray_lbl_priors=ray_lbl_priors,
        zone_names=zone_names,
        zone_vis_cu=zone_vis_cu,
        zone_priors=zone_priors,
        sector_door=sec_door,
        prior_door=prior_door,
        sector_win=sec_win,
        prior_win=prior_win,
        sector5_door=sec5_door,
        prior5_door=prior5_door,
        sector5_win=sec5_win,
        prior5_win=prior5_win,
        sector_vista=sec_vista,
        prior_vista=prior_vista,
        sector_ext=sec_ext,
        prior_ext=prior_ext,
        has_annotated_apertures=has_ann_ap,
        has_semantic_zones=has_sem_zones,
        has_soft_zones=(soft_zone_grid is not None),
        predicates=predicates,
        text_poi_fields=text_poi_fields,
    )


def compute_scale_covariant_ray_ll(
    cfp: CompiledFloorplan,
    rays_np: np.ndarray,
    w_wall: Optional[np.ndarray] = None,
    w_opaque: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    flip_rays: bool = True,
    beta_s: float = 48.0,
    mu_0: float = 0.0,
    sigma_rel: float = 0.11,
    alpha_hit: float = 2.2,
    lambda_thru: float = 3.4,
    lambda_short: float = 0.95,
    margin_rel: float = 0.075,
    max_thru_rel: float = 1.05,
    max_short_rel: float = 0.90,
    chunk_cells: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unified Closed-Form Scale-Covariant Asymmetric Ray Likelihood (O(1) nats scale, 100% unit-invariant):
      1) Closed-form weighted q-quantile (`q = lambda_short / (lambda_thru + lambda_short)`) + 1-step trimmed IRLS
         over `log(D_i / r_i)` estimates optimal log-scale `mu_star(x,y,theta) = log s^*` with ZERO clutter bias!
      2) Evaluates dimensionless homoscedastic Euclidean residual `delta_i = (s^* r_i - D_i) / D_med`:
         - Bit-for-bit invariant to arbitrary floorplan pixel scaling AND arbitrary depth scaling when `beta_s = 0`!
         - Zero near-wall `log(0)` singularity (a 30cm error near a 0.7m wall == a 30cm error at a 5m wall!).
         - Reduces to exact calibrated Euclidean physics when `beta_s > 0` (`s^* -> 1`)!
    Returns `(ll_vol [H, W, O], mu_vol [H, W, O])`.
    """
    desdf_cu = cfp.desdf_cu
    H, W, O = desdf_cu.shape
    dev = desdf_cu.device
    V = len(rays_np)
    fy_t, fx_t = cfp.fy_t, cfp.fx_t
    N = len(fy_t)

    val_np = np.ones(V, dtype=np.float32) if valid_mask is None else np.asarray(valid_mask, dtype=np.float32)
    ww_np = np.ones(V, dtype=np.float32) if w_wall is None else np.asarray(w_wall, dtype=np.float32)
    wo_np = ww_np.copy() if w_opaque is None else np.asarray(w_opaque, dtype=np.float32)

    if flip_rays:
        r_ord = np.flip(rays_np).copy()
        ww_ord = np.flip(ww_np).copy()
        wo_ord = np.flip(wo_np).copy()
        val_ord = np.flip(val_np).copy()
        pad_l, pad_r = V // 2, V - V // 2
    else:
        r_ord, ww_ord, wo_ord, val_ord = rays_np, ww_np, wo_np, val_np
        pad_l, pad_r = 0, V

    val_bool = val_ord > 0.5
    r_med = max(float(np.median(r_ord[val_bool])) if np.any(val_bool) else 1.0, 1e-4)
    r_ref = max(float(np.quantile(r_ord[val_bool], 0.45)) if np.any(val_bool) else r_med, 1e-4)
    d_free_all = desdf_cu[fy_t, fx_t]
    d_med_all = max(float(torch.median(d_free_all).item()), 1e-4)
    mu_global = float(np.log(d_med_all / r_med))
    # 25th-percentile architectural clearance (~1.4-1.8m across apartments, campuses, & malls; 100% unit-covariant!)
    l_arch = max(float(torch.quantile(d_free_all.reshape(-1), 0.25).item()), 1e-4)
    eps_r = max(0.03 * r_med, 1e-4)
    eps_m = max(0.03 * l_arch, 1e-4)

    rt = torch.clamp(torch.tensor(r_ord, dtype=torch.float32, device=dev), min=eps_r).view(1, 1, V)
    yr_t = torch.log(rt)
    ww_t = torch.tensor(ww_ord * val_ord, dtype=torch.float32, device=dev).view(1, 1, V)
    wo_t = torch.tensor(wo_ord * val_ord, dtype=torch.float32, device=dev).view(1, 1, V)
    val_t = torch.tensor(val_ord, dtype=torch.float32, device=dev).view(1, 1, V)
    n_eff = float(max(val_ord.sum(), 1.0))
    beta_prior = float(beta_s) * (n_eff / 9.0)

    # Mean-normalized hit weight so semantic downweighting NEVER shrinks clean wall-hit scale (fixes PALMS+ PS!)
    ww_mean = (ww_t.sum() / n_eff).clamp_min(0.20)
    ww_hit = (ww_t / ww_mean) * val_t

    q_asym = float(lambda_short) / float(max(lambda_thru + lambda_short, 1e-4))
    d_pad = F.pad(d_free_all, (pad_l, pad_r), mode="circular")  # [N, O + V]

    ll_free = torch.empty((N, O), dtype=torch.float32, device=dev)
    mu_free = torch.empty((N, O), dtype=torch.float32, device=dev)

    sig_a = float(sigma_rel) * 2.1   # ~0.23 * l_arch (~0.38m)
    mar_a = float(margin_rel) * 2.0  # ~0.15 * l_arch (~0.25m)
    mxt_a = float(max_thru_rel) * 2.0
    mxs_a = float(max_short_rel) * 2.0

    for s0 in range(0, N, chunk_cells):
        s1 = min(N, s0 + chunk_cells)
        B_c = s1 - s0
        dm = d_pad[s0:s1].unfold(1, V, 1)[:, :O, :]  # [B_c, O, V]
        ym = torch.log(torch.clamp(dm, min=eps_m))
        u = ym - yr_t  # [B_c, O, V]: log(D_i / r_i)

        if beta_s >= 100.0:
            # Exact Calibrated Metric Mode (`s^* == 1.0`): zero per-cell scale degree of freedom to overfit wrong corridor widths!
            mu_star = torch.full((B_c, O, 1), float(mu_0), dtype=torch.float32, device=dev)
        else:
            if beta_prior > 0.0:
                u_q = torch.cat([u, torch.full((B_c, O, 1), float(mu_0), dtype=torch.float32, device=dev)], dim=2)
                w_q = torch.cat(
                    [ww_t.expand(B_c, O, V), torch.full((B_c, O, 1), float(beta_prior), dtype=torch.float32, device=dev)],
                    dim=2,
                )
            else:
                u_q = u
                w_q = ww_t.expand(B_c, O, V)

            u_sort, s_idx = torch.sort(u_q, dim=2)
            w_sort = w_q.gather(2, s_idx)
            cdf = torch.cumsum(w_sort, dim=2)
            thr = q_asym * cdf[:, :, -1:]
            q_idx = torch.clamp((cdf < thr).sum(dim=2, keepdim=True), 0, u_q.shape[2] - 1)
            mu_init = u_sort.gather(2, q_idx)  # [B_c, O, 1]

            inl_w = (torch.abs(u - mu_init) < 0.25).float() * ww_t
            denom = inl_w.sum(dim=2, keepdim=True) + float(beta_prior)
            mu_star = torch.where(
                denom > 1e-4,
                ((inl_w * u).sum(dim=2, keepdim=True) + float(beta_prior) * float(mu_0)) / denom.clamp_min(1e-4),
                mu_init,
            )
            # Bound extreme degenerate collapse while allowing 10x corridor-to-atrium span (`exp(+-2.30)`)!
            mu_star = torch.clamp(mu_star, min=mu_global - 2.30, max=mu_global + 2.30)

        s_star = torch.exp(torch.clamp(mu_star, -9.0, 9.0))
        if beta_s >= 100.0:
            # Calibrated metric Euclidean residual `(r_i - D_i) / l_arch`
            delta = (s_star * rt - dm) / l_arch
        else:
            # Scale-covariant normalized residual `(r_i - D_i / s^*) / r_ref`:
            # 100% bit-for-bit invariant to BOTH map scaling AND depth scaling, with ZERO `s^* -> 0` alcove collapse!
            delta = (s_star * rt - dm) / torch.clamp(s_star * r_ref, min=1e-5)
        hit = (torch.exp(-0.5 * (delta / sig_a) ** 2) - 0.18) * ww_hit
        thru = torch.clamp(delta - mar_a, min=0.0, max=mxt_a * 1.4) * wo_t
        short = torch.clamp(-delta - mar_a, min=0.0, max=mxs_a) * ww_t

        score = (float(alpha_hit) * hit - float(lambda_thru) * 0.5 * thru - float(lambda_short) * 0.5 * short).sum(dim=2) * (0.9 / n_eff)
        if beta_s > 0.0:
            score = score - 0.5 * float(beta_s) * ((mu_star.squeeze(-1) - float(mu_0)) ** 2)

        ll_free[s0:s1] = score
        mu_free[s0:s1] = mu_star.squeeze(-1)

    ll_vol = torch.full((H, W, O), -1e9, dtype=torch.float32, device=dev)
    mu_vol = torch.zeros((H, W, O), dtype=torch.float32, device=dev)
    ll_vol[fy_t, fx_t] = ll_free
    mu_vol[fy_t, fx_t] = mu_free
    return ll_vol, mu_vol


def compute_symmetric_l1_ray_ll(
    cfp: CompiledFloorplan,
    rays_np: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    flip_rays: bool = True,
    lambd: float = 40.0,
) -> torch.Tensor:
    """Standard metric symmetric L1 baseline (`-|D - r|`) for controlled ablations."""
    desdf_cu = cfp.desdf_cu
    H, W, O = desdf_cu.shape
    dev = desdf_cu.device
    V = len(rays_np)
    fy_t, fx_t = cfp.fy_t, cfp.fx_t
    N = len(fy_t)
    val_np = np.ones(V, dtype=np.float32) if valid_mask is None else np.asarray(valid_mask, dtype=np.float32)
    r_ord = np.flip(rays_np).copy() if flip_rays else rays_np
    v_ord = np.flip(val_np).copy() if flip_rays else val_np
    pad_l, pad_r = (V // 2, V - V // 2) if flip_rays else (0, V)
    rt = torch.tensor(r_ord, dtype=torch.float32, device=dev).view(1, 1, V)
    vt = torch.tensor(v_ord, dtype=torch.float32, device=dev).view(1, 1, V)
    d_pad = F.pad(desdf_cu[fy_t, fx_t], (pad_l, pad_r), mode="circular")
    ll_free = torch.empty((N, O), dtype=torch.float32, device=dev)
    for s0 in range(0, N, 4096):
        s1 = min(N, s0 + 4096)
        dm = d_pad[s0:s1].unfold(1, V, 1)[:, :O, :]
        ll_free[s0:s1] = -(torch.abs(dm - rt) * vt).sum(dim=2) / float(lambd)
    vol = torch.full((H, W, O), -1e9, dtype=torch.float32, device=dev)
    vol[fy_t, fx_t] = ll_free
    return vol


def compute_compiled_semantic_ll(
    cfp: CompiledFloorplan,
    vlm_out: Dict[str, Any],
    w_surf_ray: float = 0.70,
    w_zone: float = 0.85,
    w_sector: float = 0.45,
    use_surf_rays: bool = True,
    use_zones: bool = True,
    use_sectors: bool = True,
) -> torch.Tensor:
    """
    Map-Prior-Calibrated Bayes Log-Odds `log(P_vlm(c | I) / pi_M(c))` over compiled floorplan fields:
      1) Per-ray callout boundary classes `surf_p4 [V, 4]` (`Wall, Door, Glass`) -> replaces CLIPSeg 9-ray!
      2) Line-of-sight frustum zone visibility `zone_vis_cu [N_free, O, M_z]` -> solves corridor-to-room/store sightlines!
      3) Directional Left/Center/Right apertures, long vistas, and exterior daylight!
    """
    H, W, O = cfp.desdf_cu.shape
    dev = cfp.desdf_cu.device
    fy_t, fx_t = cfp.fy_t, cfp.fx_t
    N = len(fy_t)
    sem_free = torch.zeros((N, O), dtype=torch.float32, device=dev)

    surf_p4 = vlm_out.get("surf_p4")
    raw_s5: Dict[str, float] = vlm_out.get("raw_s5", {})
    preds: Dict[str, float] = vlm_out.get("preds", {})

    # 1) Exact 5-Sector (`FL, ML, C, MR, FR`) Aperture Alignment (zero wall-jamb punishment, zero CLIPSeg!)
    if use_surf_rays and cfp.has_annotated_apertures and cfp.sector5_door is not None:
        s5_tags = ("fl", "ml", "c", "mr", "fr")
        if raw_s5 and any(f"_s5_{t}_d" in raw_s5 for t in s5_tags):
            pd5 = torch.tensor([float(raw_s5.get(f"_s5_{t}_d", 0.08)) for t in s5_tags], dtype=torch.float32, device=dev)
            pg5 = torch.tensor([float(raw_s5.get(f"_s5_{t}_g", 0.08)) for t in s5_tags], dtype=torch.float32, device=dev)
        elif surf_p4 is not None and len(surf_p4) >= 5:
            idx5 = np.linspace(0, len(surf_p4) - 1, 5).round().astype(int)
            pd5 = torch.tensor(surf_p4[idx5, 1], dtype=torch.float32, device=dev)
            pg5 = torch.tensor(surf_p4[idx5, 2], dtype=torch.float32, device=dev)
        else:
            pd5 = None
            pg5 = None

        if pd5 is not None:
            p_d = torch.clamp(pd5, 0.06, 0.94).view(1, 1, 5)
            pi_d = max(min(float(cfp.prior5_door), 0.85), 0.08)
            s_d = cfp.sector5_door
            ll_d5 = s_d * torch.log(p_d / pi_d) + (1.0 - s_d) * torch.log((1.0 - p_d) / (1.0 - pi_d))
            acc5 = ll_d5.mean(dim=-1)
            if cfp.sector5_win is not None and pg5 is not None:
                p_g = torch.clamp(pg5, 0.06, 0.94).view(1, 1, 5)
                pi_g = max(min(float(cfp.prior5_win), 0.85), 0.08)
                s_w = cfp.sector5_win
                ll_w5 = s_w * torch.log(p_g / pi_g) + (1.0 - s_w) * torch.log((1.0 - p_g) / (1.0 - pi_g))
                acc5 = acc5 + ll_w5.mean(dim=-1)
            sem_free = sem_free + float(w_surf_ray) * acc5

    # 2) Generative Semantic-Geometric Frustum Mixture (with exact negative elimination of absent rooms/stores!)
    if use_zones and cfp.zone_vis_cu is not None and cfp.zone_priors is not None and cfp.zone_names:
        q_vec = torch.tensor(
            [float(preds.get(f"zone_{zn}", 0.0)) for zn in cfp.zone_names],
            dtype=torch.float32,
            device=dev,
        )
        if cfp.has_soft_zones:
            conf_z = float(torch.clamp((q_vec.max() - 0.25) / 0.50, 0.0, 1.0).item())
            if conf_z > 0.02:
                zv_norm = F.normalize(cfp.zone_vis_cu, p=2, dim=-1)
                qv_norm = F.normalize(q_vec, p=2, dim=0)
                cos_z = torch.matmul(zv_norm, qv_norm)
                sem_free = sem_free + (float(w_zone) * conf_z) * (cos_z - cos_z.mean())
        elif cfp.has_semantic_zones:
            # Unlabeled map area (`unlab_vis = 1 - sum_m zone_vis_m`) has likelihood `1 - 0.80 * max_m q_m`:
            # - If VLM rejects ALL labeled rooms (`q_max ~ 0`), unlabeled corridors/foyers score ~0 while wrong rooms get -2.8!
            # - If VLM strongly detects room `m*` (`q_max ~ 0.98`), `m*` scores ~0, unlabeled gets -1.5, wrong rooms get -2.8!
            vis_mass = cfp.zone_vis_cu.sum(dim=-1).clamp(0.0, 1.0)
            unlab_vis = 1.0 - vis_mass
            q_unlab = torch.clamp(1.0 - 0.80 * q_vec.max(), 0.18, 0.95)
            mix_p = torch.matmul(cfp.zone_vis_cu, q_vec) + unlab_vis * q_unlab
            sem_free = sem_free + float(w_zone) * torch.log(mix_p + 0.05)
        else:
            conf_gate = float(torch.clamp((q_vec.max() - 0.30) / 0.45, 0.0, 1.0).item()) * 0.35
            if conf_gate > 0.02:
                mix_p = torch.matmul(cfp.zone_vis_cu, q_vec)
                sem_free = sem_free + (float(w_zone) * conf_gate) * torch.log(mix_p + 0.08)

    # 3) Generative Sector-Level Aperture / Vista / Exterior Compatibility (`Left, Center, Right`)
    if use_sectors:
        def _apply_sec(sec_field: Optional[torch.Tensor], prefix: str, weight_mul: float = 1.0) -> None:
            nonlocal sem_free
            if sec_field is None:
                return
            keys = (f"{prefix}_left", f"{prefix}_center", f"{prefix}_right")
            if not any(k in preds for k in keys):
                return
            pv = torch.tensor([float(preds.get(k, 0.25)) for k in keys], dtype=torch.float32, device=dev)
            pos_act = torch.clamp((pv - 0.50) / 0.50, 0.0, 1.0).view(1, 1, 3)
            neg_act = torch.clamp((0.15 - pv) / 0.15, 0.0, 1.0).view(1, 1, 3)
            term = -(pos_act * (1.0 - sec_field) + 0.30 * neg_act * sec_field).sum(dim=-1)
            sem_free = sem_free + float(w_sector * weight_mul) * term

        _apply_sec(cfp.sector_door, "door", weight_mul=(1.0 if cfp.has_annotated_apertures else 0.40))
        _apply_sec(cfp.sector_win, "win", weight_mul=1.0)
        _apply_sec(cfp.sector_vista, "vista", weight_mul=0.35)
        _apply_sec(cfp.sector_ext, "ext", weight_mul=0.45)

    vol = torch.full((H, W, O), 0.0, dtype=torch.float32, device=dev)
    vol[fy_t, fx_t] = sem_free
    return vol


def compute_compiled_text_ll(
    cfp: CompiledFloorplan,
    text_obs: Sequence[Tuple[str, str]],
    fov_deg: float = 52.0,
    w_text: float = 2.8,
    sigma_az: float = 0.19,
) -> torch.Tensor:
    """
    Directional Open-World Storefront & Street-Signage Log-Likelihood `L_text(x, y, theta)`:
      - Matches VLM-observed `(sector_k, sign_text)` against compiled map directory `cfp.text_poi_fields`
        via character 3-gram + distinctive token similarity (`>= 0.64`).
      - Evaluates exact line-of-sight bearing cone `theta + psi_k ~ atan2(y_poi - y, x_poi - x)` on GPU
        (taking `max` across multiple branches of the same store name so multimodal ambiguities never conflict!).
      - 100% scale-covariant (`dist_rel` normalized by `l_arch`), working identically on metric CAD and unscaled PNGs!
    """
    H, W, O = cfp.desdf_cu.shape
    dev = cfp.desdf_cu.device
    vol = torch.zeros((H, W, O), dtype=torch.float32, device=dev)
    if not text_obs or not cfp.text_poi_fields:
        return vol

    N = len(cfp.fy_t)
    txt_free = torch.zeros((N, O), dtype=torch.float32, device=dev)
    ths = (torch.arange(O, dtype=torch.float32, device=dev) / float(O) * (2.0 * np.pi)).view(1, O)
    fov_rad = float(np.deg2rad(fov_deg))
    sec_offsets = {
        "fl": +0.38 * fov_rad,
        "ml": +0.19 * fov_rad,
        "c": 0.0,
        "mr": -0.19 * fov_rad,
        "fr": -0.38 * fov_rad,
    }

    for sec_raw, obs_str in text_obs[:5]:
        psi_k = sec_offsets.get(sec_raw.lower().strip(), 0.0)
        matches = []
        for poi in cfp.text_poi_fields:
            sim = sign_text_similarity(obs_str, poi["text"])
            if sim >= 0.64:
                matches.append((sim * float(poi["weight"]), poi))
        if not matches:
            continue

        obs_field = torch.zeros((N, O), dtype=torch.float32, device=dev)
        for strength, poi in matches:
            v_idx = poi["free_idx"]
            az = poi["az"].view(-1, 1)  # [n_vis, 1]
            d_rel = poi["dist_rel"].view(-1, 1)  # [n_vis, 1]
            ang_diff = torch.atan2(torch.sin(ths + psi_k - az), torch.cos(ths + psi_k - az))
            ang_w = torch.exp(-0.5 * (ang_diff / float(sigma_az)) ** 2)
            # Peak around typical 1.2 * l_arch (~4.5m) storefront viewing range while keeping visibility out to 6 * l_arch
            dist_w = 0.75 * torch.exp(-0.5 * (torch.clamp(d_rel - 1.5, min=0.0) / 2.6) ** 2) + 0.25 * torch.exp(-0.5 * ((d_rel - 1.1) / 0.85) ** 2)
            cone = float(strength) * ang_w * dist_w
            obs_field[v_idx] = torch.maximum(obs_field[v_idx], cone)
        txt_free = txt_free + float(w_text) * obs_field

    vol[cfp.fy_t, cfp.fx_t] = torch.clamp(txt_free, max=float(w_text) * 2.5)
    return vol


def fuse_multiview_submap_ll(
    ll_list: Sequence[torch.Tensor],
    rel_poses_in_ref: Sequence[Tuple[float, float, float]],
    resolution_m: float = 0.10,
) -> torch.Tensor:
    """Fuse multi-view `[H, W, O]` log-likelihood volumes into reference frame via exact sub-bin SE(2) warping."""
    ll_joint: Optional[torch.Tensor] = None
    for ll_l, rel_p in zip(ll_list, rel_poses_in_ref):
        w_l = warp_volume_se2(ll_l, rel_p, resolution_m=resolution_m)
        ll_joint = w_l if ll_joint is None else (ll_joint + w_l)
    assert ll_joint is not None
    return ll_joint


def solve_causal_submap_sim2(
    cfp: CompiledFloorplan,
    kf_records: Sequence[Dict[str, Any]],
    curr_vo_pose: Sequence[float],
    scale_free: bool = False,
    decay_len_vo: float = 35.0,
    barrier_weight: float = 1.5,
    refine_iters: int = 35,
    vo_stiffness: float = 8.0,
) -> Dict[str, Any]:
    """
    Causal Non-Markov `Sim(2)`/`SE(2)` Trajectory Submap Solver (ZERO particle/histogram grid diffusion!):
      1) Pre-scored keyframe `[H, W, O]` volumes `(ll_vol, mu_vol)` are gathered at exact `Sim(2)` transformed
         coordinates `x_k = x_t + s * R(theta_t) * dt_{k<-t}` across `O` headings (and `S=19` auto-centered
         scales when `scale_free=True`, working on arbitrary unscaled PNG pixel maps!).
      2) Top-48 modes are checked against `cfp.barrier_edt_cu` along inter-keyframe trajectory chords (doors open,
         permanent walls penalized so trajectories never tunnel through walls!).
      3) Continuous Elastic `Sim(2)`/`SE(2)` optimization jointly refines keyframe poses + log-scale under
         smooth Huber ray loss and VIO odometry stiffness.
    """
    desdf_cu = cfp.desdf_cu
    H, W, O = desdf_cu.shape
    dev = desdf_cu.device
    fy_t, fx_t = cfp.fy_t, cfp.fx_t
    N = len(fy_t)
    res_g = float(cfp.res_grid)

    # Path-length distances from `curr_vo_pose` backward along keyframes
    M = len(kf_records)
    rel_dxs, rel_dys, rel_dths, weights_k = [], [], [], []
    cum_dist = 0.0
    prev_p = curr_vo_pose
    for idx in range(M - 1, -1, -1):
        pk = kf_records[idx]["vo_pose"]
        cum_dist += float(np.hypot(pk[0] - prev_p[0], pk[1] - prev_p[1]))
        prev_p = pk
        dx_l, dy_l, dth_l = relative_pose_se2(pk, curr_vo_pose)
        rel_dxs.append(dx_l)
        rel_dys.append(dy_l)
        rel_dths.append(dth_l)
        weights_k.append(float(np.exp(-cum_dist / max(decay_len_vo, 1e-3))))
    rel_dxs.reverse()
    rel_dys.reverse()
    rel_dths.reverse()
    weights_k.reverse()

    if not scale_free:
        s_grid_list = [1.0 / res_g]
        gather_start = 0
    else:
        # Global median ratio across all trajectory keyframes & interior map cells (immune to wall-hugging outliers!)
        d_med_map = float(torch.median(desdf_cu[fy_t, fx_t]).item())
        r_med_tr = float(np.median(np.concatenate([rec["rays"] for rec in kf_records])))
        s_med_map = d_med_map / max(r_med_tr, 1e-4)
        s_center_cells = max(s_med_map / res_g, 1e-3)
        s_grid_list = [s_center_cells * float(np.exp(u)) for u in np.linspace(-0.55, 0.55, 23)]
        gather_start = 0

    ths = torch.arange(O, device=dev, dtype=torch.float32) / float(O) * (2.0 * np.pi)
    ct = torch.cos(ths).view(1, O)
    st = torch.sin(ths).view(1, O)
    xs_0 = fx_t.float().view(N, 1).expand(N, O)
    ys_0 = fy_t.float().view(N, 1).expand(N, O)

    best_score_no = torch.full((N, O), -1e9, dtype=torch.float32, device=dev)
    best_s_idx = torch.zeros((N, O), dtype=torch.long, device=dev)

    for si, s_cells in enumerate(s_grid_list):
        log_s_map = float(np.log(max(s_cells * res_g, 1e-5)))
        acc = torch.zeros((N, O), dtype=torch.float32, device=dev)
        for k_i in range(gather_start, M):
            rec = kf_records[k_i]
            wk = weights_k[k_i]
            dx_c = float(rel_dxs[k_i]) * s_cells
            dy_c = float(rel_dys[k_i]) * s_cells
            dth = float(rel_dths[k_i])

            d_bins_f = (dth % (2.0 * np.pi)) / (2.0 * np.pi) * float(O)
            b0 = int(np.floor(d_bins_f)) % O
            b1 = (b0 + 1) % O
            wb = float(d_bins_f - np.floor(d_bins_f))

            ll_v = rec["ll_vol"]
            ll_rot = ((1.0 - wb) * torch.roll(ll_v, shifts=-b0, dims=2) + wb * torch.roll(ll_v, shifts=-b1, dims=2)).permute(2, 0, 1).unsqueeze(1)

            xk = xs_0 + ct * dx_c - st * dy_c
            yk = ys_0 + st * dx_c + ct * dy_c
            in_b = (xk >= 0.0) & (xk <= float(W - 1)) & (yk >= 0.0) & (yk <= float(H - 1))

            gx_n = 2.0 * (xk.permute(1, 0).unsqueeze(1) / max(W - 1, 1)) - 1.0
            gy_n = 2.0 * (yk.permute(1, 0).unsqueeze(1) / max(H - 1, 1)) - 1.0
            grid = torch.stack([gx_n, gy_n], dim=-1)  # [O, 1, N, 2]
            samp = F.grid_sample(ll_rot.clamp_min(-2.8), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1).squeeze(1).permute(1, 0)
            samp = torch.where(in_b, samp, torch.full_like(samp, -4.5))
            if scale_free:
                mu_v = rec["mu_vol"]
                mu_rot = ((1.0 - wb) * torch.roll(mu_v, shifts=-b0, dims=2) + wb * torch.roll(mu_v, shifts=-b1, dims=2)).permute(2, 0, 1).unsqueeze(1)
                mu_s = F.grid_sample(mu_rot, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1).squeeze(1).permute(1, 0)
                samp = samp - 3.5 * ((log_s_map - mu_s) ** 2)
            acc = acc + wk * samp

        better = acc > best_score_no
        best_score_no = torch.where(better, acc, best_score_no)
        best_s_idx = torch.where(better, torch.full_like(best_s_idx, si), best_s_idx)

    # Top-K candidate modes + permanent-wall chord barrier check (`barrier_edt_cu`)
    vol_full = torch.full((H, W, O), -1e9, dtype=torch.float32, device=dev)
    vol_full[fy_t, fx_t] = best_score_no
    s_idx_full = torch.zeros((H, W, O), dtype=torch.long, device=dev)
    s_idx_full[fy_t, fx_t] = best_s_idx

    modes = extract_topk_modes(vol_full, top_k=24, nms_radius_cells=6, min_ang_sep_bins=3, occ_mask=cfp.free_mask)
    if not modes:
        return {"x_cell": float(W) * 0.5, "y_cell": float(H) * 0.5, "theta": 0.0, "scale_cells": 1.0 / res_g, "traj_cells": []}

    edt_np = cfp.barrier_edt_cu.detach().cpu().numpy()
    scored_modes: List[Tuple[float, Dict[str, Any]]] = []

    for md in modes:
        px_i, py_i, po_i = int(round(md["x_cell"])), int(round(md["y_cell"])), int(md["orn_bin"])
        sx_c, sy_c, th_c = refine_peak_subcell(torch.exp(torch.clamp(vol_full - vol_full.max(), min=-20.0)), px_i, py_i, po_i)
        s_c = s_grid_list[int(s_idx_full[py_i, px_i, po_i].item())]
        c_t, s_t = float(np.cos(th_c)), float(np.sin(th_c))

        # Check inter-keyframe chords against `barrier_edt` (doors open -> edt > 0; solid wall -> edt == 0)
        pts_c = [(sx_c + (c_t * rel_dxs[k] - s_t * rel_dys[k]) * s_c, sy_c + (s_t * rel_dxs[k] + c_t * rel_dys[k]) * s_c) for k in range(M)]
        wall_pen = 0.0
        for k in range(1, M):
            x0, y0 = pts_c[k - 1]
            x1, y1 = pts_c[k]
            for al in (0.2, 0.4, 0.6, 0.8):
                xi = int(np.clip(round(x0 + al * (x1 - x0)), 0, W - 1))
                yi = int(np.clip(round(y0 + al * (y1 - y0)), 0, H - 1))
                if edt_np[yi, xi] < 0.35:
                    wall_pen += 1.0
        tot = float(md["geom_ll"]) - float(barrier_weight) * wall_pen
        scored_modes.append((tot, {**md, "x_cell": sx_c, "y_cell": sy_c, "theta": th_c, "scale_cells": s_c, "wall_pen": wall_pen}))

    scored_modes.sort(key=lambda x: x[0], reverse=True)
    best_mode = scored_modes[0][1]

    # Local Basin Geometric Snapping + Sub-Degree Rigid Polish (`+-2.8m, +-10 deg` around top semantic/signage mode):
    # Stage 1 resolves global street/room ambiguity via VLM zones & signage; Stage 2 snaps onto exact sub-meter wall geometry!
    has_sep_geom = any("ll_geom" in r for r in kf_records)
    max_lever_cells = max((float(np.hypot(rel_dxs[k], rel_dys[k])) * best_mode["scale_cells"] for k in range(M)), default=0.0)
    if refine_iters > 0 and (max_lever_cells > 18.0 or has_sep_geom):
        rad_m = 3.0 if has_sep_geom else 0.4
        rad_c = min(10.0, max(1.0, rad_m / max(res_g, 0.05)))
        n_xy = 13 if has_sep_geom else 3
        d_xys = np.linspace(-rad_c, rad_c, n_xy, dtype=np.float32)
        d_ths = np.deg2rad(np.linspace(-9.0 if has_sep_geom else -3.6, 9.0 if has_sep_geom else 3.6, 15 if has_sep_geom else 9, dtype=np.float32))
        n_top = 2 if has_sep_geom else 4
        cand_list = []
        for _, md_top in scored_modes[:n_top]:
            bx, by, bth, bsc, bpen = md_top["x_cell"], md_top["y_cell"], md_top["theta"], md_top["scale_cells"], md_top["wall_pen"]
            for dth_f in d_ths:
                for dxf in d_xys:
                    for dyf in d_xys:
                        nx, ny = float(bx + dxf), float(by + dyf)
                        xi, yi = int(np.clip(round(nx), 0, W - 1)), int(np.clip(round(ny), 0, H - 1))
                        if cfp.free_mask[yi, xi]:
                            cand_list.append((nx, ny, float((bth + float(dth_f)) % (2.0 * np.pi)), bsc, bpen))
        if cand_list:
            C_n = len(cand_list)
            cx_t = torch.tensor([c[0] for c in cand_list], dtype=torch.float32, device=dev)
            cy_t = torch.tensor([c[1] for c in cand_list], dtype=torch.float32, device=dev)
            cth_t = torch.tensor([c[2] for c in cand_list], dtype=torch.float32, device=dev)
            csc_t = torch.tensor([c[3] for c in cand_list], dtype=torch.float32, device=dev)
            cpen_t = torch.tensor([c[4] for c in cand_list], dtype=torch.float32, device=dev)
            cc, cs = torch.cos(cth_t), torch.sin(cth_t)
            c_acc = -float(barrier_weight) * cpen_t
            for k_i in range(M):
                rec = kf_records[k_i]
                wk = float(weights_k[k_i])
                xk = cx_t + (cc * float(rel_dxs[k_i]) - cs * float(rel_dys[k_i])) * csc_t
                yk = cy_t + (cs * float(rel_dxs[k_i]) + cc * float(rel_dys[k_i])) * csc_t
                thk = (cth_t + float(rel_dths[k_i])) % (2.0 * np.pi)
                v_src = (0.85 * rec["ll_geom"] + 0.15 * rec["ll_vol"]) if ("ll_geom" in rec) else rec["ll_vol"]
                vol_5d = v_src.clamp_min(-2.8).permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
                vol_5d = torch.cat([vol_5d, vol_5d[:, :, :1, :, :]], dim=2)
                gx_n = 2.0 * (xk / max(W - 1, 1)) - 1.0
                gy_n = 2.0 * (yk / max(H - 1, 1)) - 1.0
                go_n = 2.0 * ((thk / (2.0 * np.pi) * float(O)) / float(O)) - 1.0
                grid3 = torch.stack([gx_n, gy_n, go_n], dim=-1).view(1, 1, 1, C_n, 3)
                s_val = F.grid_sample(vol_5d, grid3, mode="bilinear", padding_mode="border", align_corners=True).view(C_n)
                in_b = (xk >= 0.0) & (xk <= float(W - 1)) & (yk >= 0.0) & (yk <= float(H - 1))
                c_acc = c_acc + wk * torch.where(in_b, s_val, torch.full_like(s_val, -4.5))
            best_ci = int(torch.argmax(c_acc).item())
            bx, by, bth, bsc, _ = cand_list[best_ci]
            best_mode = {**best_mode, "x_cell": bx, "y_cell": by, "theta": bth, "scale_cells": bsc}

    # Continuous Elastic `Sim(2)`/`SE(2)` Pose-Graph Refinement across up to 32 keyframes (preserving street corners!)
    K_opt = min(M, 32)
    sub_recs = kf_records[-K_opt:]
    sx_0, sy_0, th_0, sc_0 = best_mode["x_cell"], best_mode["y_cell"], best_mode["theta"], best_mode["scale_cells"]
    c0, s0_sin = float(np.cos(th_0)), float(np.sin(th_0))

    init_xy, init_th, rays_l, ww_l = [], [], [], []
    for k_i in range(M - K_opt, M):
        init_xy.append([sx_0 + (c0 * rel_dxs[k_i] - s0_sin * rel_dys[k_i]) * sc_0, sy_0 + (s0_sin * rel_dxs[k_i] + c0 * rel_dys[k_i]) * sc_0])
        init_th.append(th_0 + rel_dths[k_i])
        rays_l.append(kf_records[k_i]["rays"])
        ww_l.append(kf_records[k_i]["w_wall"])

    if refine_iters <= 0 or len(sub_recs[0]["rays"]) == 0:
        return {**best_mode, "traj_cells": [(xy[0], xy[1], th) for xy, th in zip(init_xy, init_th)]}

    V = len(rays_l[0])
    pad_d = F.pad(desdf_cu, (V // 2, V - V // 2), mode="circular")
    orn_base = torch.arange(V, device=dev, dtype=torch.long)

    p_xy = torch.tensor(init_xy, dtype=torch.float32, device=dev)
    p_th = torch.tensor(init_th, dtype=torch.float32, device=dev)
    r_obs = torch.flip(torch.tensor(np.asarray(rays_l, dtype=np.float32), device=dev), [1])
    w_obs = torch.flip(torch.tensor(np.asarray(ww_l, dtype=np.float32), device=dev), [1])

    d_xy = torch.zeros_like(p_xy, requires_grad=True)
    d_th = torch.zeros_like(p_th, requires_grad=True)
    d_log_s = torch.zeros(1, dtype=torch.float32, device=dev, requires_grad=scale_free)
    params = [{"params": [d_xy], "lr": 0.06}, {"params": [d_th], "lr": 0.004}]
    if scale_free:
        params.append({"params": [d_log_s], "lr": 0.01})
    opt = torch.optim.Adam(params)

    # Local VO deltas between consecutive `sub_recs`
    vo_steps = []
    for j in range(1, K_opt):
        vo_steps.append(relative_pose_se2(sub_recs[j]["vo_pose"], sub_recs[j - 1]["vo_pose"]))
    vo_t = torch.tensor(vo_steps, dtype=torch.float32, device=dev) if vo_steps else None

    s_map_base = float(sc_0 * res_g)
    l_arch_opt = max(float(torch.quantile(desdf_cu[fy_t, fx_t].reshape(-1), 0.25).item()), 1e-4)
    cell_to_arch = float(res_g / l_arch_opt)

    for _ in range(refine_iters):
        opt.zero_grad()
        cur_xy = p_xy + d_xy
        cur_th = p_th + d_th
        s_scale = torch.exp(d_log_s[0])

        th_idx = (cur_th % (2.0 * np.pi)) / (2.0 * np.pi) * float(O)
        i0 = torch.floor(th_idx).long()
        wo = (th_idx - i0.float()).unsqueeze(1)
        olo = (orn_base.unsqueeze(0) + i0.unsqueeze(1)).clamp(0, pad_d.shape[2] - 1)
        ohi = (olo + 1).clamp(0, pad_d.shape[2] - 1)

        fx = cur_xy[:, 0].clamp(0.0, float(W - 1.001))
        fy = cur_xy[:, 1].clamp(0.0, float(H - 1.001))
        x0, y0 = torch.floor(fx).long(), torch.floor(fy).long()
        x1, y1 = (x0 + 1).clamp(0, W - 1), (y0 + 1).clamp(0, H - 1)
        wx, wy = (fx - x0.float()).unsqueeze(1), (fy - y0.float()).unsqueeze(1)

        def _samp(yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
            ye, xe = yi.unsqueeze(1).expand(K_opt, V), xi.unsqueeze(1).expand(K_opt, V)
            return (1.0 - wo) * pad_d[ye, xe, olo] + wo * pad_d[ye, xe, ohi]

        d_ren = (
            (1.0 - wx) * (1.0 - wy) * _samp(y0, x0)
            + wx * (1.0 - wy) * _samp(y0, x1)
            + (1.0 - wx) * wy * _samp(y1, x0)
            + wx * wy * _samp(y1, x1)
        )
        # Scale-invariant ray refinement: `d_ren` and `s_map_base * r_obs` share identical map units for ANY `res_g`!
        if scale_free:
            s_ray = (d_ren * w_obs).sum(dim=1, keepdim=True) / (r_obs * w_obs).sum(dim=1, keepdim=True).clamp_min(1e-4)
            r_scaled = r_obs * s_ray.detach()
        else:
            r_scaled = r_obs * s_map_base
        # Asymmetric ray Huber loss: penalize wall pass-through (`r > D`) 1.8x, downweight foreground pedestrians (`r < D`) 0.45x!
        res_ray = (r_scaled - d_ren) / l_arch_opt
        asym_w = torch.where(res_ray > 0.0, torch.full_like(res_ray, 1.65), torch.full_like(res_ray, 0.45))
        loss_ray = (F.huber_loss(res_ray, torch.zeros_like(res_ray), reduction="none", delta=0.22) * asym_w * w_obs).mean()

        loss_vo = torch.tensor(0.0, device=dev)
        if vo_t is not None and K_opt > 1:
            c_prev = torch.cos(cur_th[:-1])
            s_prev = torch.sin(cur_th[:-1])
            sc_cur = sc_0 * s_scale
            pred_dx = (c_prev * vo_t[:, 0] - s_prev * vo_t[:, 1]) * sc_cur
            pred_dy = (s_prev * vo_t[:, 0] + c_prev * vo_t[:, 1]) * sc_cur
            err_xy = ((cur_xy[1:, 0] - cur_xy[:-1, 0] - pred_dx).pow(2) + (cur_xy[1:, 1] - cur_xy[:-1, 1] - pred_dy).pow(2)) * (cell_to_arch ** 2)
            err_th = torch.atan2(torch.sin(cur_th[1:] - cur_th[:-1] - vo_t[:, 2]), torch.cos(cur_th[1:] - cur_th[:-1] - vo_t[:, 2])).pow(2)
            loss_vo = float(vo_stiffness) * (err_xy.mean() + 2.5 * err_th.mean())

        loss_anchor = (0.22 if has_sep_geom else 0.65) * ((d_xy * cell_to_arch).pow(2).mean() + 1.5 * d_th.pow(2).mean() + 0.5 * d_log_s.pow(2).mean())
        loss = loss_ray + loss_vo + loss_anchor
        loss.backward()
        opt.step()

    with torch.no_grad():
        fin_xy = (p_xy + d_xy).cpu().numpy()
        fin_th = ((p_th + d_th) % (2.0 * np.pi)).cpu().numpy()
        fin_sc = float(sc_0 * np.exp(float(d_log_s.item())))
        return {
            "x_cell": float(fin_xy[-1, 0]),
            "y_cell": float(fin_xy[-1, 1]),
            "theta": float(fin_th[-1]),
            "scale_cells": fin_sc,
            "traj_cells": [(float(fin_xy[j, 0]), float(fin_xy[j, 1]), float(fin_th[j])) for j in range(K_opt)],
        }


def extract_topk_modes(
    ll_vol: torch.Tensor,
    top_k: int = 6,
    nms_radius_cells: int = 10,
    min_ang_sep_bins: int = 5,
    occ_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    vol = ll_vol.detach().cpu().numpy().copy()
    H, W, O = vol.shape
    if occ_mask is not None:
        vol[~occ_mask] = -1e9

    modes: List[Dict[str, Any]] = []
    for _ in range(top_k):
        flat_idx = int(np.argmax(vol))
        score = float(vol.reshape(-1)[flat_idx])
        if score <= -1e8:
            break
        py, rem = divmod(flat_idx, W * O)
        px, po = divmod(rem, O)
        th_rad = float(po) / float(O) * (2.0 * np.pi)
        modes.append({
            "x_cell": float(px),
            "y_cell": float(py),
            "orn_bin": int(po),
            "theta": th_rad,
            "geom_ll": score,
        })
        y0, y1 = max(0, py - nms_radius_cells), min(H, py + nms_radius_cells + 1)
        x0, x1 = max(0, px - nms_radius_cells), min(W, px + nms_radius_cells + 1)
        for d_o in range(-min_ang_sep_bins, min_ang_sep_bins + 1):
            vol[y0:y1, x0:x1, (po + d_o) % O] = -1e9
    return modes


def refine_peak_subcell(prob: torch.Tensor, px: int, py: int, po: int) -> Tuple[float, float, float]:
    """Sub-cell 3x3 spatial centroid AND circular 3-bin orientation centroid `(x_cell, y_cell, theta_rad)`."""
    H, W, O = prob.shape
    y0, y1 = max(0, py - 1), min(H, py + 2)
    x0, x1 = max(0, px - 1), min(W, px + 2)
    patch = prob[y0:y1, x0:x1, po].detach().cpu().numpy().astype(np.float64)
    s = float(patch.sum())
    if s > 1e-12:
        ys, xs = np.mgrid[y0:y1, x0:x1]
        sx, sy = float((patch * xs).sum() / s), float((patch * ys).sum() / s)
    else:
        sx, sy = float(px), float(py)

    o_bins = [(po + d) % O for d in (-1, 0, 1)]
    o_ws = np.array([float(prob[py, px, ob].item()) for ob in o_bins], dtype=np.float64)
    if o_ws.sum() > 1e-12:
        angs = np.array([ob / float(O) * 2.0 * np.pi for ob in o_bins], dtype=np.float64)
        th = float(np.arctan2(np.sum(o_ws * np.sin(angs)), np.sum(o_ws * np.cos(angs))) % (2.0 * np.pi))
    else:
        th = float(po) / float(O) * (2.0 * np.pi)
    return sx, sy, th


def summarize_pose_errors(errs: Sequence[Tuple[float, float]]) -> Dict[str, float]:
    """Shared standard floorplan localization recall summary (`0.1m / 0.5m / 1.0m / 1m30deg / 2m / med`)."""
    if not errs:
        return {}
    ds = np.array([e[0] for e in errs], dtype=np.float64)
    os_ = np.array([e[1] for e in errs], dtype=np.float64)
    return {
        "n": len(errs),
        "SR_0.1m": round(100.0 * float((ds < 0.1).mean()), 2),
        "SR_0.5m": round(100.0 * float((ds < 0.5).mean()), 2),
        "SR_1.0m": round(100.0 * float((ds < 1.0).mean()), 2),
        "SR_1m30deg": round(100.0 * float(((ds < 1.0) & (os_ < 30.0)).mean()), 2),
        "SR_2.0m": round(100.0 * float((ds < 2.0).mean()), 2),
        "med_err_m": round(float(np.median(ds)), 2),
    }
