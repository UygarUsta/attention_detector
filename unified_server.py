"""Unified Single-Backbone Server for Qwen3.5-2B:
  1. System-1 Multimodal Decision (v4: 24L Causal LoRA + Frozen lm_head, 624 options, --perms 1/2)
  2. Omni-Grounding (v8: L7/11/15/19 LoRA + DINOv3 + CenterNet + 2x Cascade RoIAlign)
  3. System-2 Classic VLM/LLM Chat (Native Qwen3.5-2B, both LoRAs bypassed, fast SDPA + KV-cache)

ALL THREE modes share ONE single `Qwen/Qwen3.5-2B` instance in GPU VRAM (~4.8 GB total) with
zero edits to any Omni-Grounding or Decision core files.

Launch:
  python unified_server.py --host 0.0.0.0 --port 8080
  # Open http://localhost:8080
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

if "HF_HOME" not in os.environ and Path("/mnt/d/huggingface_cache/hub").exists():
    os.environ["HF_HOME"] = "/mnt/d/huggingface_cache"

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn

from backbone import LoRALinear, Qwen35BackboneExtractor
from decision_head import Qwen35DecisionEngine
from head import AttentionCenterNetHead


BASE_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = BASE_DIR / "unified_ui.html"
DEFAULT_GROUNDING_CKPT = "runs/qwen35_centernet_v8_omni_gui_ocr/best_fp16.pt"
DEFAULT_DECISION_CKPT = "runs/qwen35_decision_v4/best.pt"


def array_to_colored_png_b64(
    arr_2d: np.ndarray,
    cmap_name: str,
    normalize_percentile: bool = False,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> str:
    a = arr_2d.astype(np.float32)
    if normalize_percentile:
        lo, hi = np.percentile(a, [5, 98])
        norm = np.clip((a - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    else:
        norm = np.clip((a - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0)
    cmap = cm.get_cmap(cmap_name)
    rgba = (cmap(norm) * 255.0).astype(np.uint8)
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class OverlayDecisionLoRA(nn.Module):
    """Non-destructive Decision LoRA wrapper that stacks cleanly over either `nn.Linear`
    or Grounding's `LoRALinear` on the exact same frozen Qwen3.5-2B backbone."""

    def __init__(
        self,
        wrapped_module: nn.Module,
        in_features: int,
        out_features: int,
        device: torch.device,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.base = wrapped_module
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.scale_mult: float = 1.0
        self.enabled: bool = False  # OFF unless System-1 Decision mode is active
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, int(in_features)), device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros((int(out_features), self.rank), device=device, dtype=torch.float32),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weights(self, a: torch.Tensor, b: torch.Tensor) -> None:
        self.lora_A.copy_(a.to(self.lora_A.device, dtype=self.lora_A.dtype))
        self.lora_B.copy_(b.to(self.lora_B.device, dtype=self.lora_B.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled or self.scale_mult == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * (self.scaling * self.scale_mult)
        return out + delta.to(out.dtype)


class UnifiedQwen35Engine:
    """Hosts Omni-Grounding v8, System-1 Decision v4, and System-2 Chat on ONE Qwen3.5-2B in VRAM."""

    def __init__(
        self,
        grounding_ckpt_rel: str = DEFAULT_GROUNDING_CKPT,
        decision_ckpt_rel: str = DEFAULT_DECISION_CKPT,
        device: str = "cuda",
    ) -> None:
        self.lock = threading.Lock()
        self.device = device
        t0 = time.time()

        # 1. Load Omni-Grounding v8 (loads Qwen3.5-2B ONCE + DINOv3 + Grounding LoRA + CenterNet Head)
        g_path = (BASE_DIR / grounding_ckpt_rel).resolve()
        if not g_path.exists():
            alt = (BASE_DIR / "runs/qwen35_centernet_v8_omni_gui_ocr/best.pt").resolve()
            if alt.exists():
                g_path = alt
                grounding_ckpt_rel = "runs/qwen35_centernet_v8_omni_gui_ocr/best.pt"
            else:
                raise FileNotFoundError(f"Grounding checkpoint not found: {g_path}")

        print(f"[Unified] Loading Omni-Grounding ({grounding_ckpt_rel}) + Qwen3.5-2B backbone...", flush=True)
        g_ckpt = torch.load(g_path, map_location=device, weights_only=False)
        gm = g_ckpt["model_config"]
        g_use_lora = bool(gm.get("use_lora", False))

        self.backbone = Qwen35BackboneExtractor(
            model_id=gm["model_id"],
            attn_layers=g_ckpt["attn_layers"],
            prompt_template=gm["prompt_template"],
            min_pixels=gm["min_pixels"],
            max_pixels=gm["max_pixels"],
            device=device,
            dtype=torch.bfloat16,
            use_lora=g_use_lora,
            lora_layers=gm.get("lora_layers", [7, 11, 15, 19]),
            lora_rank=gm.get("lora_rank", 16),
            lora_alpha=gm.get("lora_alpha", 32.0),
            lora_dropout=0.0,
            lora_targets=gm.get("lora_targets", ["q_proj", "k_proj", "v_proj"]),
            spatial_backbone=gm.get("spatial_backbone", None),
        )
        if g_use_lora and "lora_state_dict" in g_ckpt:
            self.backbone.load_lora_state_dict(g_ckpt["lora_state_dict"])
            self.backbone.set_lora_train(False)

        self.grounding_head = AttentionCenterNetHead(
            attn_channels=g_ckpt["attn_channels"],
            llm_dim=g_ckpt["llm_dim"],
            vit_dim=g_ckpt["vit_dim"],
            feature_mode=gm["feature_mode"],
            attn_proj_dim=gm["attn_proj_dim"],
            fpn_dim=gm["fpn_dim"],
            head_dim=gm["head_dim"],
            use_stride8=gm["use_stride8"],
            use_rgb_stem=gm.get("use_rgb_stem", False),
            use_presence_gate=gm.get("use_presence_gate", False),
            spatial_channels=g_ckpt.get("spatial_channels", None),
            box_mode=gm.get("box_mode", "centernet"),
            off_mode=gm.get("off_mode", "sigmoid"),
            use_roi_refiner=bool(gm.get("use_roi_refiner", False)),
            roi_output_size=int(gm.get("roi_output_size", 7)),
            roi_context_scale=float(gm.get("roi_context_scale", 1.25)),
            roi_score_alpha=float(gm.get("roi_score_alpha", 0.35)),
            roi_iters=int(gm.get("roi_iters", 1)),
        ).to(device).eval()
        self.grounding_head.load_state_dict(g_ckpt["head_state_dict"])
        self.roi_top_k = int(gm.get("roi_top_k", 48))

        # 2. Attach System-1 Decision v4 onto the EXACT SAME Qwen3.5-2B instance (0 MB duplicate model!)
        d_path = (BASE_DIR / decision_ckpt_rel).resolve()
        if not d_path.exists():
            raise FileNotFoundError(f"Decision checkpoint not found: {d_path}")

        print(f"[Unified] Attaching System-1 Decision ({decision_ckpt_rel}) onto shared backbone...", flush=True)
        d_ckpt = torch.load(d_path, map_location="cpu", weights_only=False)
        dm = d_ckpt.get("model_config", {})

        self.decision_engine = Qwen35DecisionEngine(
            model_id=dm.get("model_id", gm["model_id"]),
            device=device,
            dtype=torch.bfloat16,
            min_pixels=int(dm.get("min_pixels", 256 * 256)),
            max_pixels=589824,
            head_type=str(dm.get("head_type", "frozen_lm_head")),
            bidirectional_full_attn=bool(dm.get("bidirectional_full_attn", False)),
            head_width=int(dm.get("head_width", 256)),
            head_layers=int(dm.get("head_layers", 2)),
            head_dropout=0.0,
            use_lora=False,  # Overlay adapters are injected cleanly below
            shared_model=self.backbone.model,
            shared_processor=self.backbone.processor,
        )
        head_sd = d_ckpt.get("decision_head_state_dict") or d_ckpt.get("head")
        if head_sd is not None:
            self.decision_engine.head.load_state_dict(head_sd, strict=True)
        self.decision_engine.head.eval()

        # Inject Decision v4 LoRA overlays (OFF by default so Grounding/Chat stay untouched)
        self.decision_lora_modules: Dict[str, OverlayDecisionLoRA] = {}
        d_lora_sd = d_ckpt.get("decision_lora_state_dict") or d_ckpt.get("lora") or {}
        if d_lora_sd:
            d_rank = int(dm.get("lora_rank", 16))
            d_alpha = float(dm.get("lora_alpha", 32.0))
            lm = self.backbone.model.model.language_model
            for idx, layer in enumerate(lm.layers):
                for sub_name in ("self_attn", "linear_attn", "mlp"):
                    sub = getattr(layer, sub_name, None)
                    if sub is None:
                        continue
                    for attr_name, child in list(sub.named_children()):
                        key = f"L{idx}.{sub_name}.{attr_name}"
                        if f"{key}.lora_A" not in d_lora_sd:
                            continue
                        base_lin = child.base if isinstance(child, LoRALinear) else child
                        if not isinstance(base_lin, nn.Linear):
                            continue
                        overlay = OverlayDecisionLoRA(
                            wrapped_module=child,
                            in_features=base_lin.in_features,
                            out_features=base_lin.out_features,
                            device=base_lin.weight.device,
                            rank=d_rank,
                            alpha=d_alpha,
                        )
                        overlay.load_weights(d_lora_sd[f"{key}.lora_A"], d_lora_sd[f"{key}.lora_B"])
                        setattr(sub, attr_name, overlay)
                        self.decision_lora_modules[key] = overlay

        self.set_decision_lora(False)
        torch.cuda.empty_cache()

        vram_alloc = round(torch.cuda.memory_allocated() / 1e9, 2)
        vram_total = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        self.meta = {
            "status": "ok",
            "model_id": gm["model_id"],
            "grounding_ckpt": grounding_ckpt_rel,
            "decision_ckpt": decision_ckpt_rel,
            "decision_head_type": str(dm.get("head_type", "frozen_lm_head")),
            "decision_max_options": len(self.decision_engine.option_codes),
            "grounding_lora_mods": len(self.backbone.lora_modules),
            "decision_lora_mods": len(self.decision_lora_modules),
            "attn_layers": g_ckpt["attn_layers"],
            "load_sec": round(time.time() - t0, 2),
            "vram_allocated_gb": vram_alloc,
            "vram_total_gb": vram_total,
        }
        print(
            f"[Unified] READY in {self.meta['load_sec']}s | 1x Qwen3.5-2B | "
            f"Grounding LoRA={self.meta['grounding_lora_mods']} mods | "
            f"Decision LoRA={self.meta['decision_lora_mods']} mods | "
            f"VRAM={vram_alloc}/{vram_total} GB",
            flush=True,
        )

    def set_decision_lora(self, enabled: bool, scale_mult: float = 1.0) -> None:
        for m in self.decision_lora_modules.values():
            m.enabled = bool(enabled)
            m.scale_mult = float(scale_mult)

    def _vram_stats(self) -> Dict[str, float]:
        return {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        }

    def run_grounding(
        self,
        image: Image.Image,
        query: str,
        nms_iou: float = 0.65,
        max_pixels: Optional[int] = 589824,
    ) -> Dict[str, Any]:
        with self.lock:
            self.set_decision_lora(False)
            t0 = time.time()
            with torch.no_grad():
                feats = self.backbone.extract(image, query, enable_grad=False, max_pixels=max_pixels)
                preds = self.grounding_head(
                    attn_map=feats.attn_map,
                    llm_vis=feats.llm_vis,
                    vit_pre=feats.vit_pre,
                    query_emb=feats.query_emb,
                    attn_stats=feats.attn_stats,
                    rgb=feats.rgb,
                    spatial_feats=feats.spatial_feats,
                )
                boxes, scores = self.grounding_head.decode_and_refine(
                    preds,
                    query_emb=feats.query_emb,
                    score_thresh=0.05,
                    top_k=100,
                    nms_iou_thresh=nms_iou,
                    roi_top_k=self.roi_top_k,
                )
                presence_prob = (
                    float(torch.sigmoid(preds["presence_logit"]).item())
                    if "presence_logit" in preds
                    else None
                )
                hm_prob = torch.sigmoid(preds["hm_logits"].float())[0, 0].cpu().numpy()
                hm_max = float(hm_prob.max())
                attn_prior_prob = torch.sigmoid(preds["attn_prior"].float())[0, 0].cpu().numpy()

                am = feats.attn_map[0].cpu().numpy()
                per_layer_ch = self.backbone.num_heads * 2
                qwen_maps: Dict[str, str] = {
                    "mean": array_to_colored_png_b64(
                        feats.raw_attn_mean.cpu().numpy(),
                        cmap_name="jet",
                        normalize_percentile=True,
                    )
                }
                for i, lidx in enumerate(self.backbone.attn_layers):
                    layer_mean = am[i * per_layer_ch : (i + 1) * per_layer_ch].mean(axis=0)
                    qwen_maps[f"L{lidx}"] = array_to_colored_png_b64(
                        layer_mean,
                        cmap_name="jet",
                        normalize_percentile=True,
                    )

                center_hm_b64 = array_to_colored_png_b64(hm_prob, cmap_name="magma", vmin=0.0, vmax=1.0)
                attn_prior_b64 = array_to_colored_png_b64(attn_prior_prob, cmap_name="viridis", normalize_percentile=True)

            latency_ms = round((time.time() - t0) * 1000.0, 1)
            w, h = image.size
            detections = [
                {
                    "score": round(float(sc), 4),
                    "box_norm": [round(float(v), 5) for v in b],
                    "box_px": [round(b[0] * w, 1), round(b[1] * h, 1), round(b[2] * w, 1), round(b[3] * h, 1)],
                }
                for b, sc in zip(boxes.cpu().tolist(), scores.cpu().tolist())
            ]
            return {
                "mode": "grounding",
                "query": query,
                "image_size": [w, h],
                "grid_hw": [int(feats.grid_hw[0]), int(feats.grid_hw[1])],
                "hm_hw": [int(hm_prob.shape[0]), int(hm_prob.shape[1])],
                "presence_prob": round(presence_prob, 4) if presence_prob is not None else None,
                "hm_max": round(hm_max, 4),
                "latency_ms": latency_ms,
                "detections": detections,
                "qwen_maps": qwen_maps,
                "center_hm": center_hm_b64,
                "attn_prior": attn_prior_b64,
                "vram": self._vram_stats(),
            }

    def run_decision(
        self,
        question: str,
        choices: List[str],
        images: Optional[List[Image.Image]] = None,
        context: Optional[str] = None,
        perms: int = 2,
        max_pixels: int = 589824,
        escalate_entropy: float = 0.65,
        escalate_conf: float = 0.55,
    ) -> Dict[str, Any]:
        with self.lock:
            # Silence grounding hooks, disable Grounding LoRA, switch to fast SDPA, enable Decision v4 LoRA
            with self.backbone.chat_mode(disable_lora=True):
                self.set_decision_lora(True, scale_mult=1.0)
                try:
                    res = self.decision_engine.decide(
                        question=question,
                        choices=choices,
                        image=images if images else None,
                        context=context or None,
                        max_pixels=max_pixels,
                        max_context_tokens=6144,
                        escalate_entropy_thresh=escalate_entropy,
                        escalate_conf_thresh=escalate_conf,
                        perms=max(1, min(4, int(perms))),
                    )
                finally:
                    self.set_decision_lora(False)
            res["mode"] = "system1"
            res["perms"] = int(perms)
            res["num_images"] = len(images) if images else 0
            res["vram"] = self._vram_stats()
            return res

    def run_chat(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        max_pixels: Optional[int] = 589824,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            self.set_decision_lora(False)
            res = self.backbone.generate_chat(
                prompt=prompt,
                image=image,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                max_pixels=max_pixels,
                enable_thinking=enable_thinking,
                disable_lora=True,  # Native Qwen3.5-2B: BOTH Grounding & Decision LoRAs OFF
            )
            res["mode"] = "system2"
            res["vram"] = self._vram_stats()
            return res


def build_app(engine: UnifiedQwen35Engine) -> FastAPI:
    app = FastAPI(title="Qwen3.5-2B Unified Tri-Mode Studio (System-1 + System-2 + Omni-Grounding)")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not UI_HTML_PATH.exists():
            return HTMLResponse("<h3>unified_ui.html not found</h3>", status_code=404)
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        return {**engine.meta, "vram": engine._vram_stats()}

    @app.post("/api/ground")
    async def api_ground(
        image: UploadFile = File(...),
        query: str = Form(...),
        nms_iou: float = Form(0.65),
        max_pixels: int = Form(589824),
    ) -> Dict[str, Any]:
        q = query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Query cannot be empty.")
        raw = await image.read()
        try:
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
        return engine.run_grounding(
            image=pil,
            query=q,
            nms_iou=float(nms_iou),
            max_pixels=max(65536, min(1638400, int(max_pixels))),
        )

    @app.post("/api/decide")
    async def api_decide(
        question: str = Form(...),
        choices_json: str = Form(...),
        context: str = Form(""),
        perms: int = Form(2),
        max_pixels: int = Form(589824),
        escalate_entropy: float = Form(0.65),
        escalate_conf: float = Form(0.55),
        images: List[UploadFile] = File(default=[]),
    ) -> Dict[str, Any]:
        try:
            choices = json.loads(choices_json)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid choices_json: {e}")
        clean_choices = [str(c).strip() for c in choices if str(c).strip()]
        if len(clean_choices) < 2:
            raise HTTPException(status_code=400, detail="At least 2 choices required.")
        pil_images: List[Image.Image] = []
        for f in images or []:
            raw = await f.read()
            if raw:
                pil_images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        return engine.run_decision(
            question=question.strip(),
            choices=clean_choices,
            images=pil_images,
            context=context.strip() or None,
            perms=int(perms),
            max_pixels=max(65536, min(1638400, int(max_pixels))),
            escalate_entropy=float(escalate_entropy),
            escalate_conf=float(escalate_conf),
        )

    @app.post("/api/chat")
    async def api_chat(
        prompt: str = Form(...),
        history_json: str = Form("[]"),
        max_new_tokens: int = Form(384),
        temperature: float = Form(0.0),
        max_pixels: int = Form(589824),
        enable_thinking: bool = Form(False),
        image: Optional[UploadFile] = File(default=None),
    ) -> Dict[str, Any]:
        p = prompt.strip()
        if not p:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
        try:
            history = json.loads(history_json) if history_json else []
        except Exception:
            history = []
        pil: Optional[Image.Image] = None
        if image is not None:
            raw = await image.read()
            if raw:
                pil = Image.open(io.BytesIO(raw)).convert("RGB")
        return engine.run_chat(
            prompt=p,
            image=pil,
            history=history,
            max_new_tokens=max(16, min(1024, int(max_new_tokens))),
            temperature=max(0.0, min(1.5, float(temperature))),
            max_pixels=max(65536, min(1638400, int(max_pixels))),
            enable_thinking=bool(enable_thinking),
        )

    @app.post("/api/tri_pipeline")
    async def api_tri_pipeline(
        question: str = Form(...),
        choices_json: str = Form(...),
        context: str = Form(""),
        ground_query: str = Form(""),
        auto_ground_winner: bool = Form(True),
        auto_escalate_s2: bool = Form(True),
        force_s2: bool = Form(False),
        perms: int = Form(2),
        max_pixels: int = Form(589824),
        escalate_entropy: float = Form(0.65),
        escalate_conf: float = Form(0.55),
        image: Optional[UploadFile] = File(default=None),
    ) -> Dict[str, Any]:
        """Interactive Tri-Mode Pipeline: System-1 Decision -> Omni-Grounding -> System-2 Reasoning."""
        t_total = time.time()
        choices = [str(c).strip() for c in json.loads(choices_json) if str(c).strip()]
        if len(choices) < 2:
            raise HTTPException(status_code=400, detail="At least 2 choices required.")
        pil: Optional[Image.Image] = None
        if image is not None:
            raw = await image.read()
            if raw:
                pil = Image.open(io.BytesIO(raw)).convert("RGB")

        # Stage 1: System-1 Fast Decision
        s1 = engine.run_decision(
            question=question.strip(),
            choices=choices,
            images=[pil] if pil is not None else [],
            context=context.strip() or None,
            perms=int(perms),
            max_pixels=int(max_pixels),
            escalate_entropy=float(escalate_entropy),
            escalate_conf=float(escalate_conf),
        )

        # Stage 2: Optional Omni-Grounding (if image present and query provided or auto_ground_winner)
        g_res = None
        g_q = ground_query.strip()
        if not g_q and auto_ground_winner and pil is not None:
            winner = s1["choice"]
            if winner.lower() not in {"none", "no", "yes", "other", "unknown", "hiçbiri", "yok", "hayır", "evet"}:
                g_q = winner
        if pil is not None and g_q:
            g_res = engine.run_grounding(image=pil, query=g_q, nms_iou=0.65, max_pixels=int(max_pixels))

        # Stage 3: System-2 Deep Reasoning (if escalated or forced)
        s2 = None
        should_s2 = bool(force_s2 or (auto_escalate_s2 and s1["escalate_to_system2"]))
        if should_s2:
            top_str = ", ".join(f"{r['choice']} ({r['prob']*100:.1f}%)" for r in s1["ranked"][:4])
            g_note = ""
            if g_res is not None:
                n_det = sum(1 for d in g_res["detections"] if d["score"] >= 0.25)
                g_note = f"\nOmni-Grounding query '{g_q}': presence={g_res['presence_prob']}, detections(>=0.25)={n_det}."
            s2_prompt = (
                f"System-1 Decision Engine analyzed the input and returned: {top_str} "
                f"(confidence={s1['confidence']*100:.1f}%, entropy={s1['norm_entropy']:.2f}).{g_note}\n"
                f"Context: {context.strip() or 'N/A'}\n"
                f"Question: {question.strip()}\n"
                f"Please verify the answer carefully and give a clear, concise explanation."
            )
            s2 = engine.run_chat(
                prompt=s2_prompt,
                image=pil,
                history=[],
                max_new_tokens=320,
                temperature=0.0,
                max_pixels=int(max_pixels),
                enable_thinking=False,
            )

        return {
            "total_ms": round((time.time() - t_total) * 1000.0, 1),
            "system1": s1,
            "grounding": g_res,
            "system2": s2,
            "escalated": should_s2,
            "vram": engine._vram_stats(),
        }

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Unified Qwen3.5-2B Tri-Mode Studio (System-1 + System-2 + Omni-Grounding)")
    p.add_argument("--grounding-ckpt", type=str, default=DEFAULT_GROUNDING_CKPT)
    p.add_argument("--decision-ckpt", type=str, default=DEFAULT_DECISION_CKPT)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    engine = UnifiedQwen35Engine(
        grounding_ckpt_rel=args.grounding_ckpt,
        decision_ckpt_rel=args.decision_ckpt,
    )
    app = build_app(engine)
    print(f"Unified Tri-Mode Studio ready at http://localhost:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
