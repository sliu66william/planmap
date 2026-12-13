"""Render all 5 publication-grade CVPR figures for PlanMap in minimalist REMAP / Kaiming He style.

Design rules:
- Pure white (#FFFFFF) canvas and map exteriors everywhere (zero beige/pastel boxes).
- Arial sans-serif typography, uniform font sizing, generous whitespace.
- Thin #CBD5E1 (0.75 pt) panel frames, borderless single-line legends, plain subcaptions below panels.
- Zero rounded pill stickers, zero rainbow turbo colormaps, zero benchmark tables inside pipeline diagrams.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, Wedge
import numpy as np

import os

# Register Arial fonts when available
for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fpath = Path(r"C:\Windows\Fonts") / fname
    if fpath.exists():
        fm.fontManager.addfont(str(fpath))

ROOT = Path(__file__).resolve().parents[1]
EXPORT_OLD = Path(os.environ.get("PLANMAP_FIG_EXPORT", str(ROOT / "results" / "fig_export")))
EXPORT_CLN = Path(os.environ.get("PLANMAP_FIG_EXPORT_CLEAN", str(ROOT / "results" / "fig_export_clean")))
RESULTS_V2 = ROOT / "results" / "v2"
PAPER_FIG = ROOT / "paper" / "fig"
DOCS_ASSET = ROOT / "docs" / "assets"
PAPER_FIG.mkdir(parents=True, exist_ok=True)
DOCS_ASSET.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 9.0,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.75,
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Disciplined 4-color scientific palette (matching REMAP)
COL_GT = "#059669"      # Emerald green
COL_FAIL = "#DC2626"    # Crimson red
COL_OURS = "#1D4ED8"    # Cobalt blue
COL_ACCENT = "#D97706"  # Warm amber (POI / aperture accent)
COL_WALL = "#1E293B"    # Architectural charcoal
COL_FLOOR = "#F5F7FA"   # Crisp cool interior tint
COL_FRAME = "#CBD5E1"   # Subtle cool border
COL_TEXT = "#111827"
COL_MUTED = "#64748B"

CMAP_OURS = LinearSegmentedColormap.from_list(
    "pm_cobalt",
    [(1.0, 1.0, 1.0, 0.0), (0.76, 0.87, 0.99, 0.42), (0.18, 0.44, 0.90, 0.78), (0.08, 0.22, 0.62, 0.94)],
)
CMAP_FAIL = LinearSegmentedColormap.from_list(
    "pm_coral",
    [(1.0, 1.0, 1.0, 0.0), (0.99, 0.85, 0.78, 0.38), (0.92, 0.34, 0.28, 0.72), (0.78, 0.12, 0.14, 0.90)],
)
CMAP_VNORM = LinearSegmentedColormap.from_list(
    "pm_slate_norm",
    [(0.96, 0.97, 0.98), (0.74, 0.83, 0.94), (0.24, 0.45, 0.76), (0.09, 0.20, 0.44)],
)

ROOM_LABELS = ["Bedroom", "Living", "Kitchen", "Bath", "Dining", "Balcony", "Study", "Corridor"]


def save_both(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    fig.savefig(str(PAPER_FIG / f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(str(DOCS_ASSET / f"{stem}.jpg"), dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor="white", pil_kwargs={"quality": 95})
    fig.savefig(str(PAPER_FIG / f"{stem}.jpg"), dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor="white", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {stem}.pdf & .jpg")


def frame_ax(ax: plt.Axes, color: str = COL_FRAME, lw: float = 0.75) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)


def style_scientific_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_edgecolor("#334155")
    ax.spines["bottom"].set_edgecolor("#334155")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors="#1E293B", labelsize=8.4, length=3.2, width=0.8)
    ax.grid(True, axis="y", linestyle="-", linewidth=0.55, color="#E5E7EB")
    ax.set_axisbelow(True)


def crop_portrait(img: np.ndarray, ratio_wh: float = 0.62) -> np.ndarray:
    """Center-crop an RGB image to exact width/height ratio without geometric stretching."""
    h, w = img.shape[:2]
    cur = w / float(h)
    if cur > ratio_wh:
        nw = max(16, int(round(h * ratio_wh)))
        x0 = (w - nw) // 2
        return img[:, x0:x0 + nw]
    nh = max(16, int(round(w / ratio_wh)))
    y0 = max(0, int((h - nh) * 0.35))
    return img[y0:y0 + nh, :]


def compute_surface_relief(dmap: np.ndarray, f_w: float = 0.60) -> np.ndarray:
    """Smooth architectural 3D surface verticality shaded gently by depth (zero moiré, zero turbo!)."""
    d_smooth = cv2.GaussianBlur(dmap.astype(np.float32), (7, 7), 1.45)
    h, w = d_smooth.shape
    fx = fy = f_w * w
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    P = np.stack([(uu - cx) / fx * d_smooth, (vv - cy) / fy * d_smooth, d_smooth], axis=-1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    ny = n[..., 1] / (np.linalg.norm(n, axis=-1) + 1e-8)
    v_vert = np.exp(-0.5 * (ny / 0.38) ** 2)
    d_norm = np.clip((d_smooth - 0.5) / 5.2, 0.0, 1.0)
    relief = v_vert * (0.62 + 0.38 * (1.0 - 0.38 * d_norm))
    return cv2.GaussianBlur(np.clip(relief, 0.0, 1.0).astype(np.float32), (3, 3), 0.7)


def draw_frustum_pose(ax: plt.Axes, x: float, y: float, th: float, color: str, scale: float, fov_deg: float = 76.0, is_gt: bool = False, z: int = 12) -> None:
    if is_gt:
        dx, dy = math.cos(th) * scale * 1.05, math.sin(th) * scale * 1.05
        ax.plot([x, x + dx], [y, y + dy], color=COL_GT, lw=1.8, zorder=z)
        ax.scatter([x], [y], s=52, facecolor=COL_GT, edgecolor="#FFFFFF", linewidth=1.1, zorder=z + 1)
    else:
        w = Wedge((x, y), scale * 1.65, math.degrees(th) - fov_deg * 0.5, math.degrees(th) + fov_deg * 0.5,
                  facecolor=color, alpha=0.18, edgecolor=color, lw=0.95, zorder=z - 1)
        ax.add_patch(w)
        dx, dy = math.cos(th) * scale * 1.05, math.sin(th) * scale * 1.05
        ax.plot([x, x + dx], [y, y + dy], color=color, lw=1.8, zorder=z)
        ax.scatter([x], [y], s=46, facecolor=color, edgecolor="#FFFFFF", linewidth=1.1, zorder=z + 1)


def render_s3d_blueprint(
    ax: plt.Axes,
    meta_p: Dict,
    cln_npz: np.lib.npyio.NpzFile,
    prob: Optional[np.ndarray],
    cmap,
    gt_pose: Sequence[float],
    ours_pose: Optional[Sequence[float]] = None,
    fail_pose: Optional[Sequence[float]] = None,
    corner_txt: str = "",
    corner_col: str = COL_TEXT,
    show_rooms: bool = True,
) -> None:
    H, W = meta_p["H"], meta_p["W"]
    free = cln_npz["free_mask"].astype(bool)
    room_grid = cln_npz["room_grid"]

    H2, W2 = H * 2, W * 2
    free_hi = cv2.resize(free.astype(np.uint8), (W2, H2), interpolation=cv2.INTER_NEAREST) > 0
    bg = np.ones((H2, W2, 3), dtype=np.float32)  # Pure white exterior!
    bg[free_hi] = [0.962, 0.972, 0.986]          # Subtle cool architectural interior

    room_hi = cv2.resize(room_grid.astype(np.int16) + 2, (W2, H2), interpolation=cv2.INTER_NEAREST)
    gx = np.abs(np.diff(room_hi, axis=1, prepend=room_hi[:, :1])) > 0
    gy = np.abs(np.diff(room_hi, axis=0, prepend=room_hi[:1, :])) > 0
    edge_free = cv2.morphologyEx(free_hi.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    wall_clean = edge_free | ((gx | gy) & free_hi)

    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], interpolation="nearest")
    if prob is not None:
        ax.imshow(prob, origin="lower", extent=[0, W, 0, H], cmap=cmap, vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=3)

    wall_rgba = np.zeros((H2, W2, 4), dtype=np.float32)
    wall_rgba[wall_clean] = [0.118, 0.161, 0.231, 0.95]
    ax.imshow(wall_rgba, origin="lower", extent=[0, W, 0, H], interpolation="nearest", zorder=5)

    ys, xs = np.where(free)
    pad_x = max(12, (xs.max() - xs.min()) * 0.13)
    pad_y = max(14, (ys.max() - ys.min()) * 0.16)
    x0, x1 = max(0, xs.min() - pad_x), min(W, xs.max() + pad_x)
    y0, y1 = max(0, ys.min() - pad_y), min(H, ys.max() + pad_y)
    span = max(x1 - x0, y1 - y0)
    x_mid, y_mid = 0.5 * (x0 + x1), 0.5 * (y0 + y1) - span * 0.02
    half = 0.56 * span

    if show_rooms:
        avoid = [gt_pose[:2]]
        if ours_pose is not None:
            avoid.append(ours_pose[:2])
        if fail_pose is not None:
            avoid.append(fail_pose[:2])
        for r_idx, r_name in enumerate(ROOM_LABELS):
            mask_r = (room_grid == r_idx).astype(np.uint8)
            if mask_r.sum() < 130:
                continue
            n_cc, _, stats, cents = cv2.connectedComponentsWithStats(mask_r)
            for ci in range(1, n_cc):
                if stats[ci, cv2.CC_STAT_AREA] < 130 or stats[ci, cv2.CC_STAT_WIDTH] < 20 or stats[ci, cv2.CC_STAT_HEIGHT] < 14:
                    continue
                cx, cy = cents[ci]
                if any(math.hypot(cx - ax_p[0], cy - ax_p[1]) < 16 for ax_p in avoid):
                    continue
                ax.text(cx, cy, r_name, fontsize=6.2, color="#64748B", ha="center", va="center", zorder=6)

    if fail_pose is not None:
        ax.plot([gt_pose[0], fail_pose[0]], [gt_pose[1], fail_pose[1]], color="#FB923C", lw=1.1, ls=":", zorder=8)
        draw_frustum_pose(ax, fail_pose[0], fail_pose[1], fail_pose[2], COL_FAIL, scale=span * 0.085, is_gt=False, z=10)
    draw_frustum_pose(ax, gt_pose[0], gt_pose[1], gt_pose[2], COL_GT, scale=span * 0.082, is_gt=True, z=12)
    if ours_pose is not None:
        draw_frustum_pose(ax, ours_pose[0], ours_pose[1], ours_pose[2], COL_OURS, scale=span * 0.085, is_gt=False, z=14)

    ax.set_xlim(x_mid - half, x_mid + half)
    ax.set_ylim(y_mid - half, y_mid + half)
    ax.set_aspect("equal", adjustable="box")
    frame_ax(ax)

    if corner_txt:
        ax.text(0.96, 0.05, corner_txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.2, fontweight="bold", color=corner_col,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="#FFFFFF", alpha=0.82, edgecolor="none"), zorder=18)


# =============================================================================
# FIGURE 1: SINGLE-SCENE STORY TEASER ON ZURICH SHOPPING DISTRICT (MODELED 1:1 ON REMAP FIG 1)
# =============================================================================
def draw_lamar_panel(
    ax: plt.Axes,
    bg_l: np.ndarray,
    gt_l: np.ndarray,
    pred_tr: np.ndarray,
    is_ours: bool,
    pois_xy: Sequence[Tuple[float, float, str]],
    cx_l: float,
    cy_l: float,
    half_l: float,
) -> None:
    Hr, Wr = bg_l.shape[:2]
    ax.imshow(bg_l, origin="lower", extent=[0, Wr, 0, Hr])

    for gy_p, gx_p, nm in pois_xy:
        if not (cx_l - half_l * 0.92 <= gy_p <= cx_l + half_l * 0.92 and cy_l - half_l * 0.92 <= gx_p <= cy_l + half_l * 0.92):
            continue
        ax.scatter([gy_p], [gx_p], s=14 if not is_ours else 20, marker="s",
                   color=COL_ACCENT, alpha=0.55 if not is_ours else 0.92, zorder=7)
        if is_ours and nm == "CELINE":
            ax.text(gy_p + 12, gx_p + 7, nm, fontsize=6.5, color="#92400E", fontweight="bold", clip_on=True,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", alpha=0.78, edgecolor="none"), zorder=13)

    ax.plot(gt_l[:, 1], gt_l[:, 0], color=COL_GT, lw=2.1, ls="--", zorder=9)
    if is_ours:
        ax.plot(pred_tr[:, 1], pred_tr[:, 0], color=COL_OURS, lw=2.3, zorder=11)
        ax.scatter([gt_l[-1, 1]], [gt_l[-1, 0]], s=54, facecolor=COL_GT, edgecolor="#FFFFFF", lw=1.0, zorder=12)
        ax.scatter([pred_tr[-1, 1]], [pred_tr[-1, 0]], s=52, facecolor=COL_OURS, edgecolor="#FFFFFF", lw=1.1, zorder=14)
    else:
        ax.plot(pred_tr[:, 1], pred_tr[:, 0], color=COL_FAIL, lw=2.0, alpha=0.92, zorder=10)
        ax.plot([gt_l[-1, 1], pred_tr[-1, 1]], [gt_l[-1, 0], pred_tr[-1, 0]], color="#F87171", lw=1.2, ls=":", zorder=8)
        ax.scatter([gt_l[-1, 1]], [gt_l[-1, 0]], s=52, facecolor=COL_GT, edgecolor="#FFFFFF", lw=1.0, zorder=11)
        ax.scatter([pred_tr[-1, 1]], [pred_tr[-1, 0]], s=54, marker="x", color=COL_FAIL, linewidths=2.0, zorder=13)

    ax.set_xlim(cx_l - half_l, cx_l + half_l)
    ax.set_ylim(cy_l - half_l, cy_l + half_l)
    ax.set_aspect("equal", adjustable="box")
    frame_ax(ax)


def make_fig1_teaser(meta: Dict) -> None:
    lamar_dir = RESULTS_V2 / "lamar_hero_v6"
    lamar_meta = json.loads((lamar_dir / "lamar_hero_meta.json").read_text(encoding="utf-8"))
    lamar_npz = np.load(str(lamar_dir / "lamar_hero_qual.npz"))
    lamar_rgb = cv2.cvtColor(cv2.imread(str(lamar_dir / "lamar_hero_rgb.jpg")), cv2.COLOR_BGR2RGB)
    dir_v3 = json.loads((RESULTS_V2 / "lin_comm_dir_v3_Qwen3.8-27B.json").read_text(encoding="utf-8"))

    fm_r = lamar_npz["free_mask"].astype(bool).T
    Hr, Wr = fm_r.shape
    bg_l = np.ones((Hr, Wr, 3), dtype=np.float32)
    bg_l[fm_r] = [0.958, 0.969, 0.985]
    edge_l = cv2.morphologyEx(fm_r.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    bg_l[edge_l] = [0.16, 0.20, 0.27]

    x_min_lin, y_min_lin, rg_lin = -88.8635, -116.3192, float(lamar_npz["res_grid"])
    pois_xy: List[Tuple[float, float, str]] = []
    seen_nm = set()
    for poi in sorted(dir_v3["text_pois"], key=lambda z: -z["n_obs"]):
        nm = poi["text"]
        if nm not in seen_nm and len(pois_xy) < 28:
            seen_nm.add(nm)
            gx_p = (poi["x"] - x_min_lin) / rg_lin
            gy_p = (poi["y"] - y_min_lin) / rg_lin
            pois_xy.append((gy_p, gx_p, nm))

    gt_l = lamar_npz["gt_xy"]
    tr_v1 = lamar_npz["traj_v1"]
    tr_gm = lamar_npz["traj_g"]
    tr_v2 = lamar_npz["traj_v2"]

    all_y = np.concatenate([gt_l[:, 1], tr_v1[:, 1], tr_gm[:, 1]])
    all_x = np.concatenate([gt_l[:, 0], tr_v1[:, 0], tr_gm[:, 0]])
    cx_l = 0.5 * (all_y.min() + all_y.max()) + 35
    cy_l = 0.5 * (all_x.min() + all_x.max()) - 25
    half_l = max(all_y.max() - all_y.min(), all_x.max() - all_x.min()) * 0.62

    fig = plt.figure(figsize=(14.2, 3.82))
    gs = GridSpec(1, 4, figure=fig, left=0.02, right=0.99, width_ratios=[0.94, 1.0, 1.0, 1.0], wspace=0.09, top=0.87, bottom=0.13)

    leg_items = [
        Line2D([0], [0], color=COL_GT, lw=2.1, ls="--", label="Ground truth"),
        Line2D([0], [0], color=COL_OURS, lw=2.3, label="PlanMap (Ours)"),
        Line2D([0], [0], color=COL_FAIL, lw=2.0, marker="x", markersize=6, label="Failed localization"),
        Line2D([0], [0], color="none", marker="s", markerfacecolor=COL_ACCENT, markersize=5.5, label="Compiled storefront POI"),
    ]
    fig.legend(handles=leg_items, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False,
               fontsize=9.0, handlelength=2.1, columnspacing=2.2)

    # --- (a) Handheld street view & compiled signage diagram ---
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[1.15, 0.92], hspace=0.10)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    h_im, w_im = lamar_rgb.shape[:2]
    crop_st = crop_portrait(lamar_rgb[int(h_im * 0.04):int(h_im * 0.56), :], ratio_wh=1.42)
    ax_a1.imshow(crop_st, aspect="equal")
    frame_ax(ax_a1)
    ax_a1.text(0.04, 0.91, "View: \"Veltliner Keller\"", transform=ax_a1.transAxes, va="top", fontsize=7.8,
               color="#FFFFFF", fontweight="bold",
               bbox=dict(boxstyle="square,pad=0.18", facecolor="#1F2937", alpha=0.78, edgecolor="none"))

    ax_a2 = fig.add_subplot(gs_a[1, 0])
    ax_a2.set_xlim(0, 10); ax_a2.set_ylim(0, 6.2)
    frame_ax(ax_a2)
    # Clean, airy schematic (matching REMAP Fig 1a bottom simplicity!)
    ax_a2.plot([1.8, 8.2], [4.9, 4.9], color=COL_WALL, lw=2.0)
    ax_a2.plot([1.8, 8.2], [1.3, 1.3], color=COL_WALL, lw=2.0)
    ax_a2.add_patch(Wedge((2.4, 3.1), 4.6, -18, 22, facecolor=COL_OURS, alpha=0.13, edgecolor=COL_OURS, lw=1.0, ls="--"))
    ax_a2.scatter([2.4], [3.1], s=42, color=COL_OURS, zorder=6)
    ax_a2.scatter([6.6], [4.9], s=34, marker="s", color=COL_ACCENT, zorder=7)
    ax_a2.text(6.6, 5.45, "\"Keller\" POI", ha="center", fontsize=7.6, color="#92400E", fontweight="bold")
    ax_a2.text(5.4, 2.85, "Alley vista", ha="center", fontsize=7.5, color=COL_OURS)
    ax_a2.text(9.5, 0.45, "271 signs", ha="right", fontsize=7.5, color=COL_MUTED)
    ax_a2.text(0.5, -0.34, "(a) Handheld view & compiled map", transform=ax_a2.transAxes, ha="center", fontsize=9.5, color=COL_TEXT)

    # --- (b) Closed-world apartment prompts (42.8 m error) ---
    ax_b = fig.add_subplot(gs[0, 1])
    draw_lamar_panel(ax_b, bg_l, gt_l, tr_v1, False, pois_xy, cx_l, cy_l, half_l)
    ax_b.text(0.5, -0.115, f"(b) Apartment prompts ({lamar_meta['err_v1_m']:.1f} m error)", transform=ax_b.transAxes, ha="center", fontsize=9.5, color=COL_TEXT)

    # --- (c) Pure wall geometry (28.9 m error) ---
    ax_c = fig.add_subplot(gs[0, 2])
    draw_lamar_panel(ax_c, bg_l, gt_l, tr_gm, False, pois_xy, cx_l, cy_l, half_l)
    ax_c.text(0.5, -0.115, f"(c) Geometry only ({lamar_meta['err_geom_m']:.1f} m error)", transform=ax_c.transAxes, ha="center", fontsize=9.5, color=COL_TEXT)

    # --- (d) PlanMap (Ours, 0.81 m error) ---
    ax_d = fig.add_subplot(gs[0, 3])
    draw_lamar_panel(ax_d, bg_l, gt_l, tr_v2, True, pois_xy, cx_l, cy_l, half_l)
    ax_d.text(0.5, -0.115, f"(d) PlanMap (Ours, {lamar_meta['err_v2_m']:.2f} m)", transform=ax_d.transAxes, ha="center", fontsize=9.5, fontweight="bold", color=COL_TEXT)

    save_both(fig, "fig1_teaser")


# =============================================================================
# FIGURE 2: AIRY BORDERLESS-SCHEMATIC 5-STAGE PIPELINE (MODELED 1:1 ON REMAP FIG 2)
# =============================================================================
def make_fig2_pipeline(meta: Dict) -> None:
    p0 = meta["s3d"][0]
    old_npz = np.load(str(EXPORT_OLD / "s3d_0.npz"))
    cln_npz = np.load(str(EXPORT_CLN / "s3d_0_clean.npz"))
    rgb = cv2.cvtColor(cv2.imread(str(EXPORT_OLD / "s3d_0_rgb.png")), cv2.COLOR_BGR2RGB)
    dmap = np.clip(cln_npz["dmap"], 0.4, 5.8)
    h_trim = int(rgb.shape[0] * 0.87)
    rgb = rgb[:h_trim]
    dmap = dmap[:h_trim]
    relief = compute_surface_relief(dmap)

    fig = plt.figure(figsize=(14.2, 3.20))
    gs = GridSpec(1, 5, figure=fig, left=0.01, right=0.99, width_ratios=[0.95, 1.02, 1.02, 1.02, 1.02], wspace=0.18, top=0.95, bottom=0.15)

    # --- (a) Input view & 2D map ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10); ax0.set_ylim(0, 10); ax0.axis("off")
    ax0_top = ax0.inset_axes([0.04, 0.52, 0.92, 0.44])
    ax0_top.imshow(rgb)
    frame_ax(ax0_top)
    ax0_bot = ax0.inset_axes([0.08, 0.06, 0.84, 0.40])
    free_m = cln_npz["free_mask"].astype(bool)
    ys, xs = np.where(free_m)
    crop_f = free_m[max(0, ys.min() - 4):min(free_m.shape[0], ys.max() + 4), max(0, xs.min() - 4):min(free_m.shape[1], xs.max() + 4)]
    fp_vis = np.ones((*crop_f.shape, 3), dtype=np.float32)
    fp_vis[crop_f] = [0.96, 0.97, 0.985]
    fp_edge = cv2.morphologyEx(crop_f.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
    fp_vis[fp_edge] = [0.14, 0.18, 0.26]
    ax0_bot.imshow(fp_vis, origin="lower")
    ax0_bot.axis("off")
    ax0.text(5.0, 0.15, "CAD or unscaled PNG", ha="center", fontsize=7.8, color="#475569")
    ax0.text(5.0, -0.85, "(a) Input & 2D map", ha="center", fontsize=9.4, color=COL_TEXT)

    # --- (b) 3D surface normals & quantile scale (floating on white!) ---
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1_top = ax1.inset_axes([0.04, 0.52, 0.92, 0.44])
    ax1_top.imshow(relief, cmap=CMAP_VNORM, vmin=0.0, vmax=1.0)
    frame_ax(ax1_top)
    ax1_top.text(0.05, 0.88, "3D normals", transform=ax1_top.transAxes, va="top", fontsize=7.6, fontweight="bold",
                 color="#FFFFFF", bbox=dict(boxstyle="square,pad=0.15", facecolor="#1E3A8A", alpha=0.82, edgecolor="none"))
    # Borderless geometric schematic floating on white (like REMAP Fig 2b bottom)
    ax1.plot([7.2, 7.2], [0.8, 2.5], color=COL_WALL, lw=2.2)
    ax1.plot([7.2, 7.2], [2.5, 4.1], color="#38BDF8", lw=2.2, ls="--")
    ax1.add_patch(Rectangle((4.6, 0.95), 0.65, 0.85, facecolor="#CBD5E1", edgecolor="#64748B", lw=0.8))
    cam_pt = (1.6, 2.35)
    ax1.scatter([cam_pt[0]], [cam_pt[1]], s=36, color=COL_OURS, zorder=6)
    ax1.plot([cam_pt[0], 4.6], [cam_pt[1], 1.4], color="#94A3B8", lw=1.2)
    ax1.plot([cam_pt[0], 7.2], [cam_pt[1], 2.05], color=COL_OURS, lw=1.6)
    ax1.plot([cam_pt[0], 8.9], [cam_pt[1], 3.55], color="#0284C7", lw=1.2, ls=":")
    ax1.text(5.0, 4.35, r"Quantile scale $\hat{s}^*$", ha="center", fontsize=8.0, color=COL_OURS, fontweight="bold")
    ax1.text(7.55, 3.15, "glass", fontsize=7.2, color="#0284C7")
    ax1.text(5.0, -0.85, "(b) Surface & scale physics", ha="center", fontsize=9.4, color=COL_TEXT)

    # --- (c) Floorplan compiler (clean light frame + airy schematic) ---
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
    ax2_top = ax2.inset_axes([0.04, 0.52, 0.92, 0.44])
    ax2_top.set_xlim(0, 10); ax2_top.set_ylim(0, 6.0)
    frame_ax(ax2_top)
    ax2_top.add_patch(Rectangle((1.0, 0.8), 8.0, 4.4, facecolor="#F8FAFC", edgecolor="none"))
    ax2_top.add_patch(Rectangle((4.8, 0.8), 4.2, 4.4, facecolor="#EFF6FF", edgecolor="none"))
    ax2_top.plot([1.0, 9.0, 9.0, 1.0, 1.0], [0.8, 0.8, 5.2, 5.2, 0.8], color=COL_WALL, lw=1.8)
    ax2_top.plot([4.8, 4.8], [0.8, 2.3], color=COL_WALL, lw=1.8)
    ax2_top.plot([4.8, 4.8], [3.8, 5.2], color=COL_WALL, lw=1.8)
    ax2_top.plot([4.8, 4.8], [2.3, 3.8], color=COL_ACCENT, lw=2.2, ls=":")
    ax2_top.add_patch(Wedge((2.4, 3.0), 5.0, -18, 20, facecolor=COL_OURS, alpha=0.14, edgecolor=COL_OURS, lw=1.0, ls="--"))
    ax2_top.scatter([2.4], [3.0], s=34, color=COL_OURS, zorder=6)
    ax2_top.scatter([7.4], [4.5], s=24, marker="s", color=COL_ACCENT, zorder=6)
    ax2_top.text(7.0, 2.5, "Zone", ha="center", fontsize=7.6, color=COL_OURS, fontweight="bold")
    # Floating bottom schematic: barrier & compiled queries
    ax2.text(5.0, 3.55, r"Compiled queries $\mathcal{Q}(\mathcal{M})$", ha="center", fontsize=8.0, color=COL_OURS, fontweight="bold")
    ax2.plot([2.2, 4.4], [1.9, 1.9], color=COL_WALL, lw=2.2)
    ax2.plot([5.6, 7.8], [1.9, 1.9], color=COL_WALL, lw=2.2)
    ax2.plot([4.4, 5.6], [1.9, 1.9], color=COL_ACCENT, lw=2.2, ls=":")
    ax2.annotate("", xy=(5.0, 2.95), xytext=(5.0, 0.85), arrowprops=dict(arrowstyle="-|>", color=COL_GT, lw=1.5))
    ax2.text(5.0, 0.20, "Open portal barrier", ha="center", fontsize=7.6, color="#475569")
    ax2.text(5.0, -0.85, "(c) Floorplan compiler", ha="center", fontsize=9.4, color=COL_TEXT)

    # --- (d) Single-prefill VLM sensor (clean 5 fifths + floating readout) ---
    ax3 = fig.add_subplot(gs[0, 3])
    ax3.set_xlim(0, 10); ax3.set_ylim(0, 10); ax3.axis("off")
    ax3_top = ax3.inset_axes([0.04, 0.52, 0.92, 0.44])
    ax3_top.imshow(rgb)
    w_im = rgb.shape[1]
    for si in range(1, 5):
        ax3_top.axvline(w_im * si / 5.0, color="#FFFFFF", lw=0.9, ls="--", alpha=0.85)
    ax3_top.text(0.05, 0.88, "1 VLM prefill", transform=ax3_top.transAxes, va="top", fontsize=7.6, fontweight="bold",
                 color="#FFFFFF", bbox=dict(boxstyle="square,pad=0.15", facecolor=COL_OURS, alpha=0.88, edgecolor="none"))
    frame_ax(ax3_top)
    # Floating clean bars on pure white (no enclosing box!)
    ax3.text(5.0, 3.85, "Yes / No logits (0 tokens)", ha="center", fontsize=7.9, color="#0F766E", fontweight="bold")
    for idx_b, (nm, val, bc) in enumerate([("Bedroom", 0.97, COL_OURS), ("Doorway", 0.88, COL_ACCENT)]):
        yy = 2.55 - idx_b * 1.25
        ax3.text(1.0, yy, nm, va="center", fontsize=7.6, color=COL_TEXT)
        ax3.add_patch(Rectangle((4.2, yy - 0.26), 4.8, 0.52, facecolor="#F1F5F9", edgecolor="none"))
        ax3.add_patch(Rectangle((4.2, yy - 0.26), 4.8 * val, 0.52, facecolor=bc, edgecolor="none"))
    ax3.text(5.0, -0.85, "(d) Cached VLM sensor", ha="center", fontsize=9.4, color=COL_TEXT)

    # --- (e) Sim(2) localization ---
    ax4 = fig.add_subplot(gs[0, 4])
    ax4.set_xlim(0, 10); ax4.set_ylim(0, 10); ax4.axis("off")
    ax4_in = ax4.inset_axes([0.04, 0.05, 0.92, 0.91])
    render_s3d_blueprint(
        ax4_in, p0, cln_npz, old_npz["prob_full"], CMAP_OURS,
        gt_pose=p0["gt"], ours_pose=p0["full"]["pose"], fail_pose=None,
        corner_txt="", corner_col=COL_OURS, show_rooms=False,
    )
    ax4.text(5.0, -0.85, r"(e) Pose & trajectory", ha="center", fontsize=9.4, fontweight="bold", color=COL_TEXT)

    stage_axes = [ax0, ax1, ax2, ax3, ax4]
    for idx_s in range(4):
        p_l = stage_axes[idx_s].get_position()
        p_r = stage_axes[idx_s + 1].get_position()
        xm = 0.5 * (p_l.x1 + p_r.x0)
        ym = 0.5 * (p_l.y0 + p_l.y1)
        fig.patches.append(FancyArrowPatch(
            (xm - 0.010, ym), (xm + 0.010, ym),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=11, lw=1.35, color="#334155",
        ))

    save_both(fig, "fig2_pipeline")


# =============================================================================
# FIGURE 3: 3x4 INDOOR LOCALIZATION GALLERY (MODELED ON REMAP FIG 3)
# =============================================================================
def make_fig3_s3d_gallery(meta: Dict) -> None:
    fig = plt.figure(figsize=(14.2, 6.55))
    gs = GridSpec(3, 4, figure=fig, width_ratios=[1.16, 1.16, 1.0, 1.0], wspace=0.08, hspace=0.10, top=0.93, bottom=0.08)

    col_titles = ["Input view", "3D surface verticality", "Geometry only", "PlanMap (Ours)"]
    row_names = ["Bedroom\n(03251)", "Corridor\n(03252)", "Bathroom\n(03250)"]
    pretty_rm = {"room_bedroom": "Bedroom", "room_corridor": "Corridor", "room_bathroom": "Bathroom"}

    for row in range(3):
        p = meta["s3d"][row]
        old_npz = np.load(str(EXPORT_OLD / f"s3d_{row}.npz"))
        cln_npz = np.load(str(EXPORT_CLN / f"s3d_{row}_clean.npz"))
        rgb = cv2.cvtColor(cv2.imread(str(EXPORT_OLD / f"s3d_{row}_rgb.png")), cv2.COLOR_BGR2RGB)
        dmap = np.clip(cln_npz["dmap"], 0.4, 6.0)
        ht = int(rgb.shape[0] * 0.87)
        rgb = rgb[:ht]
        dmap = dmap[:ht]
        relief = compute_surface_relief(dmap)

        top_rm = max([k for k in p["sd"] if k.startswith("room_")], key=lambda k: p["sd"][k])
        rm_name = pretty_rm.get(top_rm, top_rm.replace("room_", "").title())

        # Col 0: Input RGB + rotated left row label
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(rgb)
        frame_ax(ax0)
        ax0.set_ylabel(row_names[row], fontsize=9.0, color=COL_TEXT, labelpad=8)
        ax0.text(0.04, 0.91, rm_name, transform=ax0.transAxes, va="top",
                 fontsize=7.6, fontweight="bold", color="#FFFFFF",
                 bbox=dict(boxstyle="square,pad=0.16", facecolor="#111827", alpha=0.72, edgecolor="none"))
        if row == 0:
            ax0.set_title(col_titles[0], fontsize=9.8, fontweight="bold", color=COL_TEXT, pad=7)

        # Col 1: Clean Slate-Blue 3D Surface Verticality
        ax1 = fig.add_subplot(gs[row, 1])
        ax1.imshow(relief, cmap=CMAP_VNORM, vmin=0.0, vmax=1.0)
        frame_ax(ax1)
        if row == 0:
            ax1.set_title(col_titles[1], fontsize=9.8, fontweight="bold", color=COL_TEXT, pad=7)

        # Col 2: Geometry-only posterior (no interior room labels)
        ax2 = fig.add_subplot(gs[row, 2])
        render_s3d_blueprint(
            ax2, p, cln_npz, old_npz["prob_geom"], CMAP_FAIL,
            gt_pose=p["gt"], ours_pose=None, fail_pose=p["geom"]["pose"],
            corner_txt=f"{p['geom']['err_m']:.1f} m", corner_col=COL_FAIL, show_rooms=False,
        )
        if row == 0:
            ax2.set_title(col_titles[2], fontsize=9.8, fontweight="bold", color=COL_TEXT, pad=7)

        # Col 3: PlanMap posterior (no interior room labels)
        ax3 = fig.add_subplot(gs[row, 3])
        render_s3d_blueprint(
            ax3, p, cln_npz, old_npz["prob_full"], CMAP_OURS,
            gt_pose=p["gt"], ours_pose=p["full"]["pose"], fail_pose=None,
            corner_txt=f"{p['full']['err_m']:.2f} m", corner_col=COL_OURS, show_rooms=False,
        )
        if row == 0:
            ax3.set_title(col_titles[3], fontsize=9.8, fontweight="bold", color=COL_TEXT, pad=7)

    leg_items = [
        Line2D([0], [0], color=COL_GT, lw=2.0, marker="o", markersize=5, label="Ground truth"),
        Line2D([0], [0], color=COL_FAIL, lw=1.8, marker="o", markersize=5, label="Geometry only"),
        Line2D([0], [0], color=COL_OURS, lw=2.0, marker="o", markersize=5, label="PlanMap (Ours)"),
    ]
    fig.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False,
               fontsize=8.8, columnspacing=2.4)

    save_both(fig, "fig3_s3d_gallery")


# =============================================================================
# FIGURE 4: SYMMETRIC 3-DOMAIN GENERALIZATION (GIBSON | PALMS+ | LAMAR-LIN)
# =============================================================================
def draw_palms_block(fig: plt.Figure, sub_gs, pm: Dict, npz_p, rgb_p: np.ndarray, tag: str) -> None:
    gs_sub = sub_gs.subgridspec(1, 2, width_ratios=[0.64, 1.0], wspace=0.05)
    crop_im = crop_portrait(rgb_p, ratio_wh=0.64)

    ax_im = fig.add_subplot(gs_sub[0, 0])
    ax_im.imshow(crop_im, aspect="equal")
    frame_ax(ax_im)
    ax_im.text(0.05, 0.93, tag, transform=ax_im.transAxes, va="top", fontsize=7.3, color="#FFFFFF", fontweight="bold",
               bbox=dict(boxstyle="square,pad=0.15", facecolor="#1F2937", alpha=0.76, edgecolor="none"))

    ax_mp = fig.add_subplot(gs_sub[0, 1])
    Hp, Wp = pm["H"], pm["W"]
    free_p = npz_p["free_mask"].astype(bool)
    bg_p = np.ones((Hp, Wp, 3), dtype=np.float32)
    bg_p[free_p] = [0.962, 0.972, 0.986]
    ax_mp.imshow(bg_p, origin="lower", extent=[0, Wp, 0, Hp])
    ax_mp.imshow(npz_p["prob_ours"], origin="lower", extent=[0, Wp, 0, Hp], cmap=CMAP_OURS, vmin=0, vmax=1, interpolation="bilinear", zorder=3)
    for x1, y1, x2, y2 in pm["segs_wall"]:
        ax_mp.plot([x1, x2], [y1, y2], color=COL_WALL, lw=0.68, zorder=5)
    gt_p = pm["gt"]; pl1_p = pm["l1"]["pose"]; pou_p = pm["ours"]["pose"]
    ax_mp.plot([gt_p[0], pl1_p[0]], [gt_p[1], pl1_p[1]], color="#F87171", lw=1.15, ls=":", zorder=8)
    ax_mp.scatter([pl1_p[0]], [pl1_p[1]], s=50, marker="x", color=COL_FAIL, linewidths=1.9, zorder=11)
    ax_mp.scatter([gt_p[0]], [gt_p[1]], s=54, facecolor=COL_GT, edgecolor="#FFFFFF", lw=1.0, zorder=12)
    ax_mp.scatter([pou_p[0]], [pou_p[1]], s=48, facecolor=COL_OURS, edgecolor="#FFFFFF", lw=1.0, zorder=14)
    ys_s, xs_s = np.where(free_p)
    sp_s = max(xs_s.max() - xs_s.min(), ys_s.max() - ys_s.min()) * 0.56
    cx_s, cy_s = 0.5 * (xs_s.min() + xs_s.max()), 0.5 * (ys_s.min() + ys_s.max())
    ax_mp.set_xlim(cx_s - sp_s, cx_s + sp_s)
    ax_mp.set_ylim(cy_s - sp_s, cy_s + sp_s)
    ax_mp.set_aspect("equal", adjustable="box")
    frame_ax(ax_mp)


def make_fig4_gibson_palms(meta: Dict) -> None:
    palms_meta = json.loads((EXPORT_CLN / "palms_bright_meta.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.2, 3.65))
    gs = GridSpec(1, 3, figure=fig, left=0.01, right=0.99, width_ratios=[1.0, 1.0, 1.0], wspace=0.12, top=0.87, bottom=0.14)

    leg_items = [
        Line2D([0], [0], color=COL_GT, lw=2.0, ls="--", marker="o", markersize=5, label="Ground truth"),
        Line2D([0], [0], color=COL_OURS, lw=2.2, marker="o", markersize=5, label="PlanMap (Ours)"),
        Line2D([0], [0], color=COL_FAIL, lw=1.8, marker="x", markersize=6, label="Baseline failure"),
    ]
    fig.legend(handles=leg_items, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False,
               fontsize=8.9, columnspacing=2.4)

    # --- Block (a): Gibson Stokes sequential trajectory ---
    gs0 = gs[0, 0].subgridspec(1, 2, width_ratios=[0.64, 1.0], wspace=0.05)
    g = meta["gibson"][0]
    sc = g["scene"]
    npz_g = np.load(str(EXPORT_OLD / f"gibson_{sc}.npz"))
    rgb_g = cv2.cvtColor(cv2.imread(str(EXPORT_OLD / f"gibson_{sc}_rgb.png")), cv2.COLOR_BGR2RGB)
    crop_g = crop_portrait(rgb_g[:int(rgb_g.shape[0] * 0.90)], ratio_wh=0.64)

    ax0_im = fig.add_subplot(gs0[0, 0])
    ax0_im.imshow(crop_g, aspect="equal")
    frame_ax(ax0_im)
    ax0_im.text(0.05, 0.93, "Gibson stream", transform=ax0_im.transAxes, va="top", fontsize=7.3, color="#FFFFFF", fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", facecolor="#1F2937", alpha=0.76, edgecolor="none"))

    ax0_mp = fig.add_subplot(gs0[0, 1])
    occ = npz_g["occ_crop"]
    Ho, Wo = occ.shape
    bg_g = np.ones((Ho, Wo, 3), dtype=np.float32)
    bg_g[occ > 128] = [0.962, 0.972, 0.986]
    edge_g = cv2.morphologyEx((occ > 128).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    bg_g[edge_g] = [0.12, 0.16, 0.23]
    ax0_mp.imshow(bg_g, origin="lower", extent=[0, Wo, 0, Ho])
    gt_tr = np.array(g["gt_xy"]); gm_tr = np.array(g["geom_xy"]); ou_tr = np.array(g["ours_xy"])
    ax0_mp.plot(gt_tr[55:, 0], gt_tr[55:, 1], color=COL_GT, lw=2.0, ls="--", zorder=8)
    ax0_mp.plot(gm_tr[55:, 0], gm_tr[55:, 1], color=COL_FAIL, lw=1.7, alpha=0.88, zorder=7)
    ax0_mp.plot(ou_tr[55:, 0], ou_tr[55:, 1], color=COL_OURS, lw=2.2, zorder=9)
    ax0_mp.scatter([gm_tr[-1, 0]], [gm_tr[-1, 1]], s=48, marker="x", color=COL_FAIL, linewidths=1.9, zorder=11)
    ax0_mp.scatter([gt_tr[-1, 0]], [gt_tr[-1, 1]], s=50, facecolor=COL_GT, edgecolor="#FFFFFF", lw=1.0, zorder=12)
    ax0_mp.scatter([ou_tr[-1, 0]], [ou_tr[-1, 1]], s=46, facecolor=COL_OURS, edgecolor="#FFFFFF", lw=1.0, zorder=13)
    sp_g = max(Wo, Ho) * 0.50
    ax0_mp.set_xlim(Wo * 0.5 - sp_g, Wo * 0.5 + sp_g)
    ax0_mp.set_ylim(Ho * 0.5 - sp_g, Ho * 0.5 + sp_g)
    ax0_mp.set_aspect("equal", adjustable="box")
    frame_ax(ax0_mp)
    fig.text(0.172, 0.025, f"(a) Gibson Stokes (0.14 m vs. {g['geom_err10']:.1f} m)", ha="center", fontsize=9.3, color=COL_TEXT)

    # --- Block (b): UCSC PALMS+ BE 100 m Campus Building ---
    pm_be = palms_meta["BE"]
    npz_be = np.load(str(EXPORT_CLN / "palms_BE_bright.npz"))
    rgb_be = cv2.cvtColor(cv2.imread(str(EXPORT_CLN / "palms_BE_bright.png")), cv2.COLOR_BGR2RGB)
    draw_palms_block(fig, gs[0, 1], pm_be, npz_be, rgb_be, "Campus hall (BE)")
    fig.text(0.500, 0.025, f"(b) UCSC BE campus ({pm_be['ours']['err_m']:.2f} m vs. {pm_be['l1']['err_m']:.1f} m)", ha="center", fontsize=9.3, color=COL_TEXT)

    # --- Block (c): UCSC PALMS+ PS 100 m Glass Curtain-Wall Building ---
    pm_ps = palms_meta["PS"]
    npz_ps = np.load(str(EXPORT_CLN / "palms_PS_bright.npz"))
    rgb_ps = cv2.cvtColor(cv2.imread(str(EXPORT_CLN / "palms_PS_bright.png")), cv2.COLOR_BGR2RGB)
    draw_palms_block(fig, gs[0, 2], pm_ps, npz_ps, rgb_ps, "Glass corridor (PS)")
    fig.text(0.828, 0.025, f"(c) UCSC PS glass building ({pm_ps['ours']['err_m']:.2f} m vs. {pm_ps['l1']['err_m']:.1f} m)", ha="center", fontsize=9.3, fontweight="bold", color=COL_TEXT)

    save_both(fig, "fig4_gibson_palms")


# =============================================================================
# FIGURE 5: 3-PANEL SCIENTIFIC ANALYSIS (MODELED ON REMAP FIG 4)
# =============================================================================
def make_fig5_analysis() -> None:
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.2, 3.15), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(top=0.86, bottom=0.20)

    # --- (a) Open-source VLM scaling on Structured3D persp80 (n=1,002) ---
    style_scientific_ax(ax0)
    xs = [0, 1, 2, 3]
    xlbl = ["No VLM", "3B", "7B", "27B"]
    y_1m = [14.37, 31.74, 37.82, 41.32]
    y_1m30 = [13.17, 29.24, 34.93, 38.62]
    ax0.axhline(37.6, color="#94A3B8", ls="--", lw=1.2, label="UnLoc (sup., 37.6%)")
    ax0.axhline(25.8, color="#CBD5E1", ls=":", lw=1.2, label="F3Loc (sup., 25.8%)")
    ax0.plot(xs, y_1m, "o--", color="#60A5FA", markerfacecolor="#FFFFFF", markeredgewidth=1.6, lw=1.6, ms=5.8, label="PlanMap R@1.0m")
    ax0.plot(xs, y_1m30, "o-", color=COL_OURS, lw=2.2, ms=6.2, label="PlanMap 1m/30°")
    for x, y in zip(xs, y_1m30):
        ax0.annotate(f"{y:.1f}", xy=(x, y), xytext=(8 if x == 0 else 0, -13), textcoords="offset points",
                     ha="center", fontsize=7.8, fontweight="bold", color=COL_OURS)
    ax0.set_xticks(xs); ax0.set_xticklabels(xlbl)
    ax0.set_xlabel("Open source Qwen VLM scale", fontsize=8.8, color=COL_TEXT)
    ax0.set_ylabel("Single view recall (%)", fontsize=8.8, color=COL_TEXT)
    ax0.set_ylim(8, 46); ax0.set_yticks([10, 20, 30, 40])
    ax0.set_title("(a) VLM backbone scaling", fontsize=9.6, color=COL_TEXT, pad=8)
    ax0.legend(loc="lower right", frameon=False, fontsize=7.4, handlelength=1.8)

    # --- (b) Trajectory horizon & unknown-scale Sim(2) on Gibson ---
    style_scientific_ax(ax1)
    Ts = [15, 20, 35, 50, 100]
    ax1.plot(Ts, [38.43, 39.00, 58.56, 71.79, 91.89], "o--", color="#94A3B8", markerfacecolor="#FFFFFF", markeredgewidth=1.5, lw=1.6, ms=5.5, label="Rigid submap")
    ax1.plot([50, 100], [83.33, 89.19], "s--", color=COL_ACCENT, markerfacecolor="#FFFFFF", markeredgewidth=1.7, lw=1.8, ms=5.8, label="Unscaled PNG Sim(2)")
    ax1.plot(Ts, [61.19, 64.00, 75.68, 88.46, 100.00], "o-", color=COL_OURS, lw=2.2, ms=6.2, label="Elastic PlanMap (Ours)")
    ax1.annotate("100.0%", xy=(100, 100.0), xytext=(-18, 5), textcoords="offset points", fontsize=7.8, fontweight="bold", color=COL_OURS)
    ax1.annotate("89.2%", xy=(100, 89.19), xytext=(-18, -12), textcoords="offset points", fontsize=7.6, fontweight="bold", color=COL_ACCENT)
    ax1.set_xticks(Ts)
    ax1.set_xlabel("Trajectory horizon T (frames)", fontsize=8.8, color=COL_TEXT)
    ax1.set_ylabel("Success rate @ 1.0 m (%)", fontsize=8.8, color=COL_TEXT)
    ax1.set_ylim(32, 108); ax1.set_yticks([40, 60, 80, 100])
    ax1.set_title("(b) Horizon & unscaled convergence", fontsize=9.6, color=COL_TEXT, pad=8)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.4, handlelength=1.8)

    # --- (c) Accuracy vs. latency per query on 1xA100 (clean Pareto plot like REMAP Fig 4b!) ---
    style_scientific_ax(ax2)
    ax2.set_xscale("log")
    pts_c = [
        (0.249, 13.17, "No VLM", "#64748B", "o", False, (8, -2), "left"),
        (0.477, 29.24, "PlanMap (3B)", COL_OURS, "o", True, (8, -3), "left"),
        (0.525, 34.93, "PlanMap (7B)", COL_OURS, "o", True, (-7, 6), "right"),
        (1.005, 38.62, "PlanMap (27B)", COL_OURS, "o", True, (-7, 6), "right"),
        (4.497, 34.93, "7B naive (4.5s)", COL_FAIL, "s", False, (-4, -14), "center"),
        (9.342, 38.62, "27B naive (9.3s)", COL_FAIL, "s", False, (4, 8), "center"),
    ]
    ax2.annotate("", xy=(0.56, 34.93), xytext=(4.32, 34.93),
                 arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.1, ls="--"))
    ax2.annotate("", xy=(1.07, 38.62), xytext=(8.95, 38.62),
                 arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.1, ls="--"))
    ax2.text(1.65, 35.6, "15.4× faster", fontsize=7.2, color="#475569", ha="center")
    ax2.text(3.00, 39.5, "12.0× faster", fontsize=7.2, color="#475569", ha="center")

    for tx, ty, lbl, col, mk, filled, off, ha_v in pts_c:
        ax2.scatter([tx], [ty], s=52 if filled else 44, marker=mk,
                    facecolor=col if filled else "#FFFFFF", edgecolor=col, linewidths=1.7, zorder=6)
        ax2.annotate(lbl, xy=(tx, ty), xytext=off, textcoords="offset points",
                     ha=ha_v, fontsize=7.5, fontweight="bold" if filled else "normal", color=col)

    ax2.set_xlim(0.15, 22.0)
    ax2.set_xticks([0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10"])
    ax2.set_xlabel("End to end latency per query (s, log scale)", fontsize=8.8, color=COL_TEXT)
    ax2.set_ylabel("Recall @ 1m 30° (%)", fontsize=8.8, color=COL_TEXT)
    ax2.set_ylim(10, 45.0); ax2.set_yticks([15, 25, 35])
    ax2.set_title("(c) Accuracy vs. query latency", fontsize=9.6, color=COL_TEXT, pad=8)

    save_both(fig, "fig5_analysis")


# =============================================================================
# FIGURE 6: COMPILED VLM DIAGNOSTICS & PATCH GRANULARITY (MODELED ON REMAP FIG 5)
# =============================================================================
def make_fig6_vlm_diagnostics(meta: Dict) -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    from planmap.vlm import render_callout_banner

    p0 = meta["s3d"][0]
    old_npz = np.load(str(EXPORT_OLD / "s3d_0.npz"))
    cln_npz = np.load(str(EXPORT_CLN / "s3d_0_clean.npz"))
    rgb_bgr = cv2.imread(str(EXPORT_OLD / "s3d_0_rgb.png"))
    ht = int(rgb_bgr.shape[0] * 0.87)
    rgb_bgr = rgb_bgr[:ht]
    rgb_clean = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    # Render actual 9-ray overlay canvas to illustrate ViT 28x28 patch crowding & doorframe occlusion
    uvs_9 = [(u, 0.50) for u in np.linspace(0.08, 0.92, 9)]
    ban_bgr = render_callout_banner(rgb_bgr, ray_uvs=uvs_9, target_w=512)
    ban_rgb = cv2.cvtColor(ban_bgr, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(14.2, 3.82))
    gs = GridSpec(1, 3, figure=fig, left=0.01, right=0.99, width_ratios=[0.96, 1.06, 1.30], wspace=0.14, top=0.91, bottom=0.14)

    # --- (a) Visual input comparison: 9-ray overlay vs. undefaced 5 fifths ---
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a1.imshow(ban_rgb)
    # Show 28px ViT patch grid lines subtly along top of image
    for px in range(28, ban_rgb.shape[1], 28):
        ax_a1.axvline(px, color="#F87171", lw=0.45, alpha=0.42)
    frame_ax(ax_a1)
    ax_a1.text(0.03, 0.84, "9 ray overlay (1.2 patches/ray)", transform=ax_a1.transAxes, va="top",
               fontsize=7.3, fontweight="bold", color="#FFFFFF",
               bbox=dict(boxstyle="square,pad=0.14", facecolor=COL_FAIL, alpha=0.88, edgecolor="none"))

    ax_a2 = fig.add_subplot(gs_a[1, 0])
    im_512 = cv2.resize(rgb_clean, (512, int(round(512 * rgb_clean.shape[0] / rgb_clean.shape[1]))), interpolation=cv2.INTER_AREA)
    ax_a2.imshow(im_512)
    for si, nm_s in enumerate(("FL", "ML", "C", "MR", "FR")):
        if si > 0:
            ax_a2.axvline(512 * si / 5.0, color="#FFFFFF", lw=0.95, ls="--", alpha=0.88)
        ax_a2.text((si + 0.5) / 5.0, 0.08, nm_s, transform=ax_a2.transAxes, ha="center", va="bottom",
                   fontsize=7.3, fontweight="bold", color="#FFFFFF",
                   bbox=dict(boxstyle="square,pad=0.10", facecolor="#1E293B", alpha=0.72, edgecolor="none"))
    frame_ax(ax_a2)
    ax_a2.text(0.03, 0.90, "Clean 5 fifths (3.6 patches/fifth)", transform=ax_a2.transAxes, va="top",
               fontsize=7.3, fontweight="bold", color="#FFFFFF",
               bbox=dict(boxstyle="square,pad=0.14", facecolor=COL_OURS, alpha=0.88, edgecolor="none"))
    ax_a2.text(0.5, -0.25, "(a) ViT patch granularity on RGB input", transform=ax_a2.transAxes, ha="center", fontsize=9.4, color=COL_TEXT)

    # --- (b) Real compiled VLM Yes/No logit readouts across all 3 map tiers ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 10.0)
    ax_b.set_ylim(0, 10.2)
    frame_ax(ax_b)

    tiers = [
        ("Tier 1 · CAD blueprint (03251)", 8.85, [
            ("Bedroom", 1.00, COL_OURS),
            ("Door (C)", 0.91, COL_ACCENT),
            ("Kitchen", 0.00, "#94A3B8"),
        ]),
        ("Tier 2 · Glass campus (UCSC PS)", 5.50, [
            ("Corridor", 0.94, COL_OURS),
            ("Glass (C)", 0.91, "#0284C7"),
            ("Clutter", 0.08, "#94A3B8"),
        ]),
        ("Tier 3 · Street directory (Zurich)", 2.15, [
            ("Sign: Keller", 0.94, COL_GT),
            ("Alley zone", 0.78, COL_OURS),
            ("Apt: Bedroom", 0.00, COL_FAIL),
        ]),
    ]
    for title_t, y_top, rows_t in tiers:
        ax_b.text(0.45, y_top + 0.62, title_t, fontsize=7.8, fontweight="bold", color=COL_TEXT, va="center")
        for ri, (lbl_r, val_r, col_r) in enumerate(rows_t):
            yy = y_top - 0.12 - ri * 0.72
            ax_b.text(0.55, yy, lbl_r, fontsize=7.3, color="#334155", va="center")
            ax_b.add_patch(Rectangle((3.75, yy - 0.21), 4.75, 0.42, facecolor="#F1F5F9", edgecolor="none"))
            if val_r > 0.005:
                ax_b.add_patch(Rectangle((3.75, yy - 0.21), 4.75 * val_r, 0.42, facecolor=col_r, edgecolor="none"))
            ax_b.text(8.75, yy, f"{val_r:.2f}", fontsize=7.3, fontweight="bold",
                      color=col_r if val_r > 0.1 or col_r == COL_FAIL else "#64748B", va="center", ha="left")
        if y_top > 3.0:
            ax_b.plot([0.45, 9.55], [y_top - 2.02, y_top - 2.02], color="#E2E8F0", lw=0.7)

    ax_b.text(0.5, -0.115, "(b) Compiled query probabilities (0 tokens)", transform=ax_b.transAxes, ha="center", fontsize=9.4, color=COL_TEXT)

    # --- (c) Resulting 2D posterior: 9-ray overlay failure vs. clean 5-fifths + zone field ---
    gs_c = gs[0, 2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.06)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    render_s3d_blueprint(
        ax_c1, p0, cln_npz, old_npz["prob_9ray"], CMAP_FAIL,
        gt_pose=p0["gt"], ours_pose=None, fail_pose=p0["ray9"]["pose"],
        corner_txt=f"{p0['ray9']['err_m']:.1f} m", corner_col=COL_FAIL, show_rooms=False,
    )
    ax_c1.set_title("9 ray overlay (10.0% R@1m30°)", fontsize=8.4, color=COL_FAIL, fontweight="bold", pad=5)

    ax_c2 = fig.add_subplot(gs_c[0, 1])
    render_s3d_blueprint(
        ax_c2, p0, cln_npz, old_npz["prob_full"], CMAP_OURS,
        gt_pose=p0["gt"], ours_pose=p0["full"]["pose"], fail_pose=None,
        corner_txt=f"{p0['full']['err_m']:.2f} m", corner_col=COL_OURS, show_rooms=False,
    )
    ax_c2.set_title("Clean 5 fifths + zone (38.6%)", fontsize=8.4, color=COL_OURS, fontweight="bold", pad=5)
    fig.text(0.805, 0.052, "(c) Resulting posterior on scene 03251", ha="center", fontsize=9.4, fontweight="bold", color=COL_TEXT)

    save_both(fig, "fig6_vlm_diagnostics")


def main() -> None:
    meta = json.loads((EXPORT_OLD / "meta.json").read_text(encoding="utf-8"))
    make_fig1_teaser(meta)
    make_fig2_pipeline(meta)
    make_fig3_s3d_gallery(meta)
    make_fig4_gibson_palms(meta)
    make_fig5_analysis()
    make_fig6_vlm_diagnostics(meta)
    print("ALL 5 V3 MINIMALIST REMAP-STYLE FIGURES GENERATED!")


if __name__ == "__main__":
    main()
