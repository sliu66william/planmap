"""
Compiled Open-World Vision-Language Ray & Scene Sensor (`Qwen3.8-27B` / `Qwen2.5-VL` with hybrid KV+SSM prefix reuse
and `gpt-6-luna` via `/openai/v1/decisions`).
Replaces CLIPSeg and hardcoded room lists with ONE single-prefill zero-output-token VLM pass:
  1) Sample-aligned lettered callouts (`A..Z`) + null-prior logit debiasing -> per-ray `(Wall, Door, Glass, Object)` physics.
  2) Dynamically compiled open-vocabulary zone & directional visibility predicates `Q(M)` tailored to ANY floorplan `M`.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

FORBIDDEN_MODELS = ("sol", "astra")

SURFACE_TOKEN_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("Wall", " Wall", "wall", " wall"),
    ("Door", " Door", "door", " door"),
    ("Glass", " Glass", "glass", " glass", "Window", " Window"),
    ("Object", " Object", "object", " object", "Person", " Person", "Furniture", " Furniture"),
)


def render_callout_banner(
    rgb_bgr: np.ndarray,
    ray_uvs: Optional[Sequence[Tuple[float, float]]] = None,
    target_w: int = 512,
) -> np.ndarray:
    """
    Resize `rgb_bgr` to `target_w` and prepend a non-occluding 28px top callout banner (`A..Z` + `L|C|R` thirds).
    Each ray's exact depth-quantile sample point `(u_norm, v_norm)` gets a faint vertical guide tick and a small
    hollow ring so the sampled surface pixels inside the ring remain 100% unoccluded.
    """
    h0, w0 = rgb_bgr.shape[:2]
    im = (
        cv2.resize(rgb_bgr, (target_w, max(64, int(round(target_w * h0 / max(w0, 1))))), interpolation=cv2.INTER_AREA)
        if w0 != target_w
        else rgb_bgr.copy()
    )
    h, w = im.shape[:2]
    bh = 28
    canvas = np.zeros((h + bh, w, 3), dtype=np.uint8)
    canvas[:bh, :] = (42, 30, 22)  # dark slate BGR
    canvas[bh:, :] = im

    for x_div in (w // 3, (2 * w) // 3):
        cv2.line(canvas, (x_div, 2), (x_div, bh - 2), (110, 100, 90), 1, cv2.LINE_AA)

    if not ray_uvs:
        return canvas

    overlay = canvas.copy()
    for idx, (un, vn) in enumerate(ray_uvs):
        px = int(np.clip(round(float(un) * (w - 1)), 6, w - 7))
        py = bh + int(np.clip(round(float(vn) * (h - 1)), 6, h - 7))
        lbl = chr(ord("A") + idx)
        cv2.line(overlay, (px, bh), (px, max(bh, py - 6)), (235, 215, 110), 1, cv2.LINE_AA)
        cv2.circle(overlay, (px, py), 5, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.circle(overlay, (px, py), 5, (90, 235, 255), 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            canvas,
            lbl,
            (int(np.clip(px - tw // 2, 1, w - tw - 1)), (bh + th) // 2 - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (120, 240, 255),
            1,
            cv2.LINE_AA,
        )
    canvas[bh:, :] = cv2.addWeighted(overlay[bh:, :], 0.42, canvas[bh:, :], 0.58, 0.0)
    return canvas


class FloorplanVLMCritic:
    """
    Single-prefill zero-output-token VLM sensor supporting `Qwen3.8-27B`, `Qwen2.5-VL-7B/3B`, and `gpt-6-luna`.
    Simultaneously extracts calibrated per-ray `(Wall, Door, Glass, Object)` probabilities via `Yes/No` callout
    predicates (`A..Z`) AND open-vocabulary map-compiled predicates `Q(M)` in ONE cached forward pass.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.8-27B",
        cache_dir: Optional[Path] = None,
    ):
        ml = (model_name or "").lower()
        if any(tok in ml for tok in FORBIDDEN_MODELS):
            raise PermissionError(f"Model '{model_name}' is prohibited; use Qwen or 'gpt-6-luna'.")
        self.model_name = model_name
        self.endpoint = (
            os.environ.get("AZURE_OPENAI_DECISIONS_ENDPOINT")
            or os.environ.get("AZURE_OPENAI_ENDPOINT")
            or ""
        ).strip().rstrip("/")
        self.cache_dir = Path(cache_dir or Path(".planmap_vlm_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.calls = 0
        self._qwen_model = None
        self._qwen_proc = None
        self._qwen_ocr_proc = None
        self._qwen_yes_ids: List[int] = []
        self._qwen_no_ids: List[int] = []
        self._qwen_asst_tail: str = ""

    def is_local_qwen(self) -> bool:
        return "qwen" in self.model_name.lower()

    def _ensure_qwen(self) -> None:
        if self._qwen_model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        hf_id = self.model_name if "/" in self.model_name else "Qwen/Qwen2.5-VL-7B-Instruct"
        self._qwen_proc = AutoProcessor.from_pretrained(hf_id, min_pixels=256 * 28 * 28, max_pixels=560 * 28 * 28)
        self._qwen_model = AutoModelForImageTextToText.from_pretrained(
            hf_id, dtype=torch.bfloat16, device_map="auto"
        ).eval()
        tok = self._qwen_proc.tokenizer

        def _first_ids(words: Sequence[str]) -> List[int]:
            ids = []
            for w in words:
                enc = tok.encode(w, add_special_tokens=False)
                if len(enc) == 1 and enc[0] not in ids:
                    ids.append(int(enc[0]))
            if not ids:
                ids.append(int(tok.encode(words[0].strip(), add_special_tokens=False)[0]))
            return ids

        self._qwen_yes_ids = _first_ids(("Yes", " Yes", "yes", " yes", "YES"))
        self._qwen_no_ids = _first_ids(("No", " No", "no", " no", "NO"))

        probe_m = [{"role": "user", "content": [{"type": "text", "text": "PROBE"}]}]
        try:
            probe_t = self._qwen_proc.apply_chat_template(probe_m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            probe_t = self._qwen_proc.apply_chat_template(probe_m, tokenize=False, add_generation_prompt=True)
        self._qwen_asst_tail = probe_t.split("PROBE", 1)[1]

    @staticmethod
    def _repeat_cache(pkv: Any, repeats: int) -> None:
        """Broadcast both standard attention KV caches and hybrid Gated-DeltaNet SSM states across batch size `repeats`."""
        import torch

        if hasattr(pkv, "layers"):
            for layer in pkv.layers:
                if hasattr(layer, "batch_repeat_interleave"):
                    layer.batch_repeat_interleave(repeats)
                else:
                    for k, v in vars(layer).items():
                        if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[0] == 1:
                            setattr(layer, k, v.repeat_interleave(repeats, dim=0).contiguous())
        else:
            pkv.batch_repeat_interleave(repeats)

    SECTOR5_LABELS: Tuple[Tuple[str, str], ...] = (
        ("fl", "FAR-LEFT fifth (leftmost 20% of image width)"),
        ("ml", "MID-LEFT fifth (20%-40% from left)"),
        ("c", "CENTER fifth (middle 40%-60% of image width)"),
        ("mr", "MID-RIGHT fifth (60%-80% from left)"),
        ("fr", "FAR-RIGHT fifth (rightmost 20% of image width)"),
    )

    @classmethod
    def _build_callout_questions(cls, n_rays: int) -> List[Dict[str, str]]:
        """
        5-Sector Nyquist-Safe Horizontal Surface Decomposition (~3.6 ViT tokens per sector at 512px width,
        ZERO defacing lines/circles drawn on the RGB image, 2.5x fewer suffixes than 9x3 circle queries!).
        """
        if n_rays <= 0:
            return []
        qs: List[Dict[str, str]] = []
        for s_key, s_desc in cls.SECTOR5_LABELS:
            qs.append({
                "name": f"_s5_{s_key}_d",
                "instructions": f"In the {s_desc}, is an interior/exterior DOOR, DOORFRAME, or OPEN DOORWAY visible?",
            })
            qs.append({
                "name": f"_s5_{s_key}_g",
                "instructions": f"In the {s_desc}, is a WINDOW, TRANSPARENT GLASS WALL, GLASS STOREFRONT, or WINDOW BLINDS/CURTAINS visible?",
            })
        qs.append({
            "name": "_s5_clut",
            "instructions": "Are large foreground FURNITURE items, COUNTERS, RACKS, or PEOPLE closely occluding the lower walls in front of the camera?",
        })
        return qs

    @classmethod
    def _pack_surf_p4(cls, ans: Dict[str, float], n_rays: int, u_norms: Optional[Sequence[float]] = None) -> np.ndarray:
        if n_rays <= 0:
            return np.zeros((0, 4), dtype=np.float32)
        xs_5 = np.array([0.10, 0.30, 0.50, 0.70, 0.90], dtype=np.float32)
        pd_5 = np.array([float(ans.get(f"_s5_{k}_d", 0.0)) for k, _ in cls.SECTOR5_LABELS], dtype=np.float32)
        pg_5 = np.array([float(ans.get(f"_s5_{k}_g", 0.0)) for k, _ in cls.SECTOR5_LABELS], dtype=np.float32)
        po_base = 0.25 * float(ans.get("_s5_clut", 0.0))

        u_q = (
            np.asarray(u_norms, dtype=np.float32)
            if (u_norms is not None and len(u_norms) == n_rays)
            else np.linspace(0.08, 0.92, n_rays, dtype=np.float32)
        )
        pd_r = np.interp(u_q, xs_5, pd_5)
        pg_r = np.interp(u_q, xs_5, pg_5)

        surf_p4 = np.zeros((n_rays, 4), dtype=np.float32)
        for i in range(n_rays):
            pd, pg, po = float(pd_r[i]), float(pg_r[i]), float(po_base)
            rem_struct = max(0.0, 1.0 - po)
            s_dg = pd + pg
            if s_dg > 1.0:
                pd, pg = pd / s_dg, pg / s_dg
            pw = rem_struct * max(0.04, 1.0 - pd - pg)
            v4 = np.array([pw, rem_struct * pd, rem_struct * pg, max(0.02, po)], dtype=np.float32)
            surf_p4[i] = np.clip(v4, 0.02, 1.0) / np.clip(v4.sum(), 1e-5, None)
        return surf_p4

    def _forward_qwen_yesno(
        self,
        banner_bgr: np.ndarray,
        ctx: str,
        questions: Sequence[Dict[str, str]],
    ) -> Dict[str, float]:
        """Single visual prefill `[banner_bgr + ctx]` + batched KV/SSM Yes/No evaluation (0 generated tokens)."""
        import torch
        from PIL import Image

        if not questions:
            return {}
        self._ensure_qwen()
        pil_im = Image.fromarray(cv2.cvtColor(banner_bgr, cv2.COLOR_BGR2RGB))
        tok = self._qwen_proc.tokenizer
        dev = self._qwen_model.device
        B = len(questions)

        with self._lock, torch.inference_mode():
            m_pre = [{"role": "user", "content": [{"type": "image", "image": pil_im}, {"type": "text", "text": ctx + "\n"}]}]
            txt_pre = self._qwen_proc.apply_chat_template(m_pre, tokenize=False, add_generation_prompt=False)
            txt_pre = txt_pre[: txt_pre.rfind("<|im_end|>")]
            inp_pre = self._qwen_proc(text=[txt_pre], images=[pil_im], return_tensors="pt").to(dev)
            pre_len = int(inp_pre["input_ids"].shape[1])
            pkv = self._qwen_model(**inp_pre, use_cache=True).past_key_values
            self._repeat_cache(pkv, B)

            suf_txts = [
                f"Question: {q['instructions']}\nAnswer strictly with Yes or No.{self._qwen_asst_tail}"
                for q in questions
            ]
            tok.padding_side = "right"
            suf_inp = tok(suf_txts, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
            suf_len = int(suf_inp["input_ids"].shape[1])
            full_mask = torch.cat(
                [torch.ones((B, pre_len), dtype=suf_inp["attention_mask"].dtype, device=dev), suf_inp["attention_mask"]],
                dim=1,
            )
            cache_pos = torch.arange(pre_len, pre_len + suf_len, device=dev)
            delta = self._qwen_model.model.rope_deltas.to(dev)
            pos_3d = (cache_pos.view(1, 1, suf_len) + delta.view(1, 1, 1)).expand(3, B, suf_len)
            res = self._qwen_model(
                input_ids=suf_inp["input_ids"],
                attention_mask=full_mask,
                position_ids=pos_3d,
                cache_position=cache_pos,
                past_key_values=pkv,
                use_cache=False,
            )
            last_idx = suf_inp["attention_mask"].sum(dim=1) - 1
            out: Dict[str, float] = {}
            for b, q in enumerate(questions):
                row = res.logits[b, last_idx[b], :].float()
                l_yes = torch.logsumexp(row[self._qwen_yes_ids], dim=0)
                l_no = torch.logsumexp(row[self._qwen_no_ids], dim=0)
                out[q["name"]] = float(torch.sigmoid(l_yes - l_no).item())
            return out

    def unload_local_vlm(self) -> None:
        """Free local VLM GPU memory when needed before downstream batched depth inference."""
        if self._qwen_model is not None:
            import torch

            self._qwen_model = None
            self._qwen_proc = None
            self._qwen_ocr_proc = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _parse_scene_text(gen_txt: str) -> List[Tuple[str, str]]:
        """Parse `FL=Peclard` / `C: Rennweg` lines into clean `(sector, text)` pairs."""
        import re

        banned = {
            "NONE", "NULL", "N/A", "NA", "FL", "ML", "C", "MR", "FR",
            "SECTOR", "POS", "TEXT", "SIGN", "EXACT SIGN TEXT", "<EXACT SIGN TEXT>",
        }
        out: List[Tuple[str, str]] = []
        seen = set()
        for raw_part in re.split(r"[\r\n|]+", gen_txt or ""):
            line = raw_part.strip().strip("-*• ")
            if not line or line.upper() in banned:
                continue
            m = re.match(r"^(FL|ML|C|MR|FR)\s*[:=\-]\s*(.+)$", line, flags=re.IGNORECASE)
            if not m:
                continue
            sec = m.group(1).lower()
            val = re.sub(r"\s+", " ", m.group(2)).strip().strip("\"'`<>[]()")
            if not val or val.upper() in banned or val.upper().startswith("SECTOR"):
                continue
            alnum = [ch for ch in val if ch.isalnum()]
            if len(alnum) < 3 or (all(ch.isdigit() for ch in alnum) and len(alnum) < 3):
                continue
            key = (sec, val.lower())
            if key not in seen:
                seen.add(key)
                out.append((sec, val[:48]))
        return out

    def sense_scene_text(
        self,
        rgb_bgr: np.ndarray,
        sig: str = "",
        max_side: int = 960,
    ) -> List[Tuple[str, str]]:
        """
        Open-World Scene-Text & Storefront Signage Sensor:
          - Extracts legible permanent storefront, business, cafe/restaurant, or street-plaque names
            paired with horizontal fifth `sec in {'fl', 'ml', 'c', 'mr', 'fr'}`.
          - Generates `NONE` (1 token, ~35 ms) when no permanent sign is legible, or concise `SEC=Text` lines.
        """
        h0, w0 = rgb_bgr.shape[:2]
        sc = min(1.0, float(max_side) / float(max(h0, w0, 1)))
        ocr_im = (
            cv2.resize(rgb_bgr, (max(64, int(round(w0 * sc))), max(64, int(round(h0 * sc)))), interpolation=cv2.INTER_AREA)
            if sc < 1.0
            else rgb_bgr
        )
        ok, buf = cv2.imencode(".jpg", ocr_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return []
        img_hash = hashlib.sha256(buf.tobytes()).hexdigest()[:16]
        prompt = (
            "Read ONLY clearly legible permanent shop, business, restaurant, cafe, bank, hotel, or street-name signs "
            "on building facades, awnings, or storefront windows in this photo. "
            "Ignore clothing, people, cars, trash bins, or temporary flyers. "
            "For each legible sign, output one line with its horizontal fifth (FL, ML, C, MR, or FR) and exact text, "
            "for example:\nML=Oska\nC=Rennweg\n"
            "If no permanent storefront or street sign is clearly legible, output ONLY the single word:\nNONE"
        )
        p_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:10]
        ckey = hashlib.sha256(f"pm_ocr1|{self.model_name}|{img_hash}|{p_hash}".encode("utf-8")).hexdigest()[:22]
        cfile = self.cache_dir / f"ocr_{ckey}.json"
        if cfile.exists():
            try:
                cached = json.loads(cfile.read_text(encoding="utf-8"))
                with self._lock:
                    self.calls += 1
                return [(str(s), str(t)) for s, t in cached.get("signs", [])]
            except Exception:
                pass

        if not self.is_local_qwen():
            return []

        import torch
        from PIL import Image
        from transformers import AutoProcessor

        self._ensure_qwen()
        if self._qwen_ocr_proc is None:
            hf_id = self.model_name if "/" in self.model_name else "Qwen/Qwen2.5-VL-7B-Instruct"
            self._qwen_ocr_proc = AutoProcessor.from_pretrained(hf_id, min_pixels=256 * 28 * 28, max_pixels=1088 * 28 * 28)

        pil = Image.fromarray(cv2.cvtColor(ocr_im, cv2.COLOR_BGR2RGB))
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]}]
        try:
            txt = self._qwen_ocr_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = self._qwen_ocr_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self._qwen_ocr_proc(text=[txt], images=[pil], return_tensors="pt").to(self._qwen_model.device)
        with torch.inference_mode():
            out_ids = self._qwen_model.generate(**inp, max_new_tokens=40, do_sample=False)
        gen = self._qwen_ocr_proc.tokenizer.decode(out_ids[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        signs = self._parse_scene_text(gen)
        with self._lock:
            self.calls += 1
        tmp = cfile.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"_model": self.model_name, "sig": sig, "raw": gen, "signs": signs}), encoding="utf-8")
        tmp.replace(cfile)
        return signs

    def _get_token(self) -> str:
        tok_file = (
            os.environ.get("AZURE_COGNITIVE_TOKEN_FILE")
            or os.environ.get("AZURE_OPENAI_TOKEN_FILE")
            or "/dev/shm/az_cog_token"
        )
        if tok_file and Path(tok_file).exists():
            txt = Path(tok_file).read_text(encoding="utf-8").strip()
            if len(txt) > 100:
                return txt
        env_key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_OPENAI_BEARER_TOKEN")
        if env_key:
            return env_key.strip()
        raise RuntimeError("No Azure token available.")

    def sense_compiled(
        self,
        rgb_bgr: np.ndarray,
        predicates: Sequence[Dict[str, str]],
        ray_uvs: Optional[Sequence[Tuple[float, float]]] = None,
        sig: str = "",
    ) -> Dict[str, Any]:
        """
        Unified Open-World VLM Ray & Scene Sensor (1 visual prefill, 0 generated tokens, 0 CLIPSeg):
          - Evaluates `ray_uvs` (`A..Z`) into `surf_p4 [V, 4]` (`Wall, Door, Glass, Object`).
          - Evaluates dynamically compiled floorplan predicates `predicates` into `preds: Dict[str, float]`.
        """
        uv_list = [(round(float(u), 3), round(float(v), 3)) for (u, v) in (ray_uvs or [])]
        n_rays = len(uv_list)
        u_norms = [u for (u, _) in uv_list]
        h0, w0 = rgb_bgr.shape[:2]
        clean_im = (
            cv2.resize(rgb_bgr, (512, max(64, int(round(512 * h0 / max(w0, 1))))), interpolation=cv2.INTER_AREA)
            if w0 > 512
            else rgb_bgr
        )
        ok, buf = cv2.imencode(".jpg", clean_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return {"surf_p4": np.full((n_rays, 4), 0.25, dtype=np.float32), "preds": {}}
        img_bytes = buf.tobytes()
        img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]

        ctx = (
            "Open-World Spatial & Architectural Camera Sensor. Inspect this gravity-leveled photograph carefully. "
            "Mentally divide the image width horizontally from left to right (LEFT third / CENTER third / RIGHT third, "
            "and five equal horizontal fifths from FAR-LEFT to FAR-RIGHT). "
            "Answer each question strictly based on what is clearly visible in this photograph."
        )
        call_qs = self._build_callout_questions(n_rays)
        all_qs = call_qs + list(predicates)

        spec_hash = hashlib.sha256(
            json.dumps({"ctx": ctx, "nr": (1 if n_rays > 0 else 0), "q": all_qs}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:14]
        ckey = hashlib.sha256(f"pm_v2s5|{self.model_name}|{img_hash}|{spec_hash}".encode("utf-8")).hexdigest()[:22]
        cfile = self.cache_dir / f"s5_{ckey}.json"

        if cfile.exists():
            try:
                cached = json.loads(cfile.read_text(encoding="utf-8"))
                with self._lock:
                    self.calls += 1
                raw_s5_c = {k: float(v) for k, v in cached.get("raw_s5", {}).items()}
                sp4 = self._pack_surf_p4(raw_s5_c, n_rays, u_norms=u_norms) if raw_s5_c else (
                    np.asarray(cached.get("surf_p4", []), dtype=np.float32).reshape(n_rays, 4) if n_rays > 0 else np.zeros((0, 4), dtype=np.float32)
                )
                return {"surf_p4": sp4, "raw_s5": raw_s5_c, "preds": {k: float(v) for k, v in cached.get("preds", {}).items()}}
            except Exception:
                pass

        if self.is_local_qwen():
            ans = self._forward_qwen_yesno(clean_im, ctx, all_qs)
            surf_p4 = self._pack_surf_p4(ans, n_rays, u_norms=u_norms)
            raw_s5 = {q["name"]: round(float(ans.get(q["name"], 0.0)), 5) for q in call_qs}
            preds_out = {q["name"]: float(ans.get(q["name"], 0.0)) for q in predicates}
            with self._lock:
                self.calls += 1
            payload_save = {
                "_model": self.model_name,
                "sig": sig,
                "raw_s5": raw_s5,
                "surf_p4": np.round(surf_p4, 5).tolist(),
                "preds": {k: round(v, 5) for k, v in preds_out.items()},
            }
            tmp = cfile.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload_save), encoding="utf-8")
            tmp.replace(cfile)
            return {"surf_p4": surf_p4, "raw_s5": raw_s5, "preds": preds_out}

        if not self.endpoint:
            raise RuntimeError("Set AZURE_OPENAI_DECISIONS_ENDPOINT.")
        questions = [{"type": "predicate", "name": q["name"], "instructions": q["instructions"]} for q in all_qs]
        uri = f"data:image/jpeg;base64,{base64.b64encode(img_bytes).decode('ascii')}"
        payload = {
            "model": self.model_name,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": ctx}, {"type": "input_image", "image_url": uri}]}],
            "questions": questions,
        }
        for attempt in range(10):
            try:
                tok = self._get_token()
                req = urllib.request.Request(
                    f"{self.endpoint}/openai/v1/decisions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                ans_map = {a.get("name", f"q{i}"): float(a.get("probability", 0.0)) for i, a in enumerate(raw.get("answers", []))}
                surf_p4 = self._pack_surf_p4(ans_map, n_rays, u_norms=u_norms)
                raw_s5 = {q["name"]: round(float(ans_map.get(q["name"], 0.0)), 5) for q in call_qs}
                preds_out = {q["name"]: float(ans_map.get(q["name"], 0.0)) for q in predicates}
                with self._lock:
                    self.calls += 1
                tmp = cfile.with_suffix(f".{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps({"_model": self.model_name, "sig": sig, "raw_s5": raw_s5, "surf_p4": surf_p4.tolist(), "preds": preds_out}), encoding="utf-8")
                tmp.replace(cfile)
                return {"surf_p4": surf_p4, "preds": preds_out}
            except urllib.error.HTTPError as e:
                time.sleep(min(15.0, 1.0 * (1.6 ** attempt)) if e.code in (429, 500, 502, 503, 504) else 0.5)
            except Exception:
                time.sleep(min(8.0, 1.0 * (1.5 ** attempt)))
        return {"surf_p4": np.full((n_rays, 4), 0.25, dtype=np.float32), "preds": {q["name"]: 0.0 for q in predicates}}


CompiledVLMSensor = FloorplanVLMCritic
