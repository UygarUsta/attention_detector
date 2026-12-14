from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

# Prefer D: HF cache if present and HF_HOME wasn't set by a non-interactive shell
if "HF_HOME" not in os.environ and Path("/mnt/d/huggingface_cache/hub").exists():
    os.environ["HF_HOME"] = "/mnt/d/huggingface_cache"

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
from pydantic import BaseModel
import torch

from backbone import Qwen35BackboneExtractor
from head import AttentionCenterNetHead
from losses import decode_centernet


BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
UI_HTML_PATH = BASE_DIR / "ui.html"

DEFAULT_CHECKPOINT = "runs/qwen35_centernet_v8_omni_gui_ocr/best_fp16.pt"

app = FastAPI(title="Qwen3.5 Attention-Guided CenterNet UI")


def discover_checkpoints() -> List[str]:
    ckpts: List[str] = []
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.glob("**/best*.pt")):
            ckpts.append(str(p.relative_to(BASE_DIR)).replace("\\", "/"))
    if DEFAULT_CHECKPOINT in ckpts:
        ckpts.remove(DEFAULT_CHECKPOINT)
        ckpts.insert(0, DEFAULT_CHECKPOINT)
    return ckpts


def array_to_colored_png_b64(
    arr_2d: np.ndarray,
    cmap_name: str,
    normalize_percentile: bool = False,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> str:
    """Convert a 2D float array to an RGBA PNG data URL using a matplotlib colormap."""
    a = arr_2d.astype(np.float32)
    if normalize_percentile:
        lo, hi = np.percentile(a, [5, 98])
        norm = np.clip((a - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    else:
        norm = np.clip((a - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0)

    cmap = cm.get_cmap(cmap_name)
    rgba = (cmap(norm) * 255.0).astype(np.uint8)  # (H, W, 4)
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ModelManager:
    """Keeps Qwen3.5-2B + CenterNet head loaded in GPU memory with thread-safe checkpoint switching."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current_ckpt: Optional[str] = None
        self.backbone: Optional[Qwen35BackboneExtractor] = None
        self.head: Optional[AttentionCenterNetHead] = None
        self.meta: Dict[str, Any] = {}

    def ensure_loaded(self, ckpt_rel: str) -> None:
        ckpt_path = (BASE_DIR / ckpt_rel).resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_rel}")

        if self.current_ckpt == ckpt_rel and self.backbone is not None and self.head is not None:
            return

        # Free previous model cleanly before loading new checkpoint configuration
        if self.backbone is not None:
            self.backbone.remove_hooks()
            del self.backbone
            self.backbone = None
        if self.head is not None:
            del self.head
            self.head = None
        torch.cuda.empty_cache()

        t0 = time.time()
        ckpt = torch.load(ckpt_path, map_location="cuda")
        mcfg = ckpt["model_config"]
        use_lora = bool(mcfg.get("use_lora", False))

        bb = Qwen35BackboneExtractor(
            model_id=mcfg["model_id"],
            attn_layers=ckpt["attn_layers"],
            prompt_template=mcfg["prompt_template"],
            min_pixels=mcfg["min_pixels"],
            max_pixels=mcfg["max_pixels"],
            device="cuda",
            dtype=torch.bfloat16,
            use_lora=use_lora,
            lora_layers=mcfg.get("lora_layers", [7, 11, 15, 19]),
            lora_rank=mcfg.get("lora_rank", 16),
            lora_alpha=mcfg.get("lora_alpha", 32.0),
            lora_dropout=0.0,
            lora_targets=mcfg.get("lora_targets", ["q_proj", "k_proj", "v_proj"]),
            spatial_backbone=mcfg.get("spatial_backbone", None),
        )
        if use_lora and "lora_state_dict" in ckpt:
            bb.load_lora_state_dict(ckpt["lora_state_dict"])
            bb.set_lora_train(False)

        hd = AttentionCenterNetHead(
            attn_channels=ckpt["attn_channels"],
            llm_dim=ckpt["llm_dim"],
            vit_dim=ckpt["vit_dim"],
            feature_mode=mcfg["feature_mode"],
            attn_proj_dim=mcfg["attn_proj_dim"],
            fpn_dim=mcfg["fpn_dim"],
            head_dim=mcfg["head_dim"],
            use_stride8=mcfg["use_stride8"],
            use_rgb_stem=mcfg.get("use_rgb_stem", False),
            use_presence_gate=mcfg.get("use_presence_gate", False),
            spatial_channels=ckpt.get("spatial_channels", None),
            box_mode=mcfg.get("box_mode", "centernet"),
            off_mode=mcfg.get("off_mode", "sigmoid"),
            use_roi_refiner=bool(mcfg.get("use_roi_refiner", False)),
            roi_output_size=int(mcfg.get("roi_output_size", 7)),
            roi_context_scale=float(mcfg.get("roi_context_scale", 1.25)),
            roi_score_alpha=float(mcfg.get("roi_score_alpha", 0.35)),
            roi_iters=int(mcfg.get("roi_iters", 1)),
        ).to("cuda").eval()
        hd.load_state_dict(ckpt["head_state_dict"])

        self.backbone = bb
        self.head = hd
        self.current_ckpt = ckpt_rel
        self.meta = {
            "checkpoint": ckpt_rel,
            "model_id": mcfg["model_id"],
            "feature_mode": mcfg["feature_mode"],
            "use_lora": use_lora,
            "lora_layers": mcfg.get("lora_layers", []) if use_lora else [],
            "use_roi_refiner": bool(mcfg.get("use_roi_refiner", False)),
            "roi_top_k": int(mcfg.get("roi_top_k", 48)),
            "attn_layers": ckpt["attn_layers"],
            "epoch": ckpt.get("epoch"),
            "val_metrics": ckpt.get("val_metrics", {}),
            "load_sec": round(time.time() - t0, 2),
        }
        print(f"[UI] Loaded {ckpt_rel} in {self.meta['load_sec']}s (use_lora={use_lora})", flush=True)

    def predict(
        self,
        image: Image.Image,
        query: str,
        ckpt_rel: str,
        nms_iou: float,
        max_pixels: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            self.ensure_loaded(ckpt_rel)
            assert self.backbone is not None and self.head is not None

            t0 = time.time()
            with torch.no_grad():
                feats = self.backbone.extract(image, query, enable_grad=False, max_pixels=max_pixels)
                preds = self.head(
                    attn_map=feats.attn_map,
                    llm_vis=feats.llm_vis,
                    vit_pre=feats.vit_pre,
                    query_emb=feats.query_emb,
                    attn_stats=feats.attn_stats,
                    rgb=feats.rgb,
                    spatial_feats=feats.spatial_feats,
                )
                # Decode with a low threshold (0.05) so the UI slider can filter detections instantaneously
                boxes, scores = self.head.decode_and_refine(
                    preds,
                    query_emb=feats.query_emb,
                    score_thresh=0.05,
                    top_k=100,
                    nms_iou_thresh=nms_iou,
                    roi_top_k=int(self.meta.get("roi_top_k", 48)),
                )

                presence_prob = (
                    float(torch.sigmoid(preds["presence_logit"]).item())
                    if "presence_logit" in preds
                    else None
                )
                hm_prob = torch.sigmoid(preds["hm_logits"].float())[0, 0].cpu().numpy()
                hm_max = float(hm_prob.max())
                attn_prior_prob = torch.sigmoid(preds["attn_prior"].float())[0, 0].cpu().numpy()

                # Per-layer Qwen3.5 full-attention maps (mean over 8 heads x 2 views per layer)
                am = feats.attn_map[0].cpu().numpy()  # (L * 2 * H, hp, wp)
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

                center_hm_b64 = array_to_colored_png_b64(
                    hm_prob,
                    cmap_name="magma",
                    normalize_percentile=False,
                    vmin=0.0,
                    vmax=1.0,
                )
                attn_prior_b64 = array_to_colored_png_b64(
                    attn_prior_prob,
                    cmap_name="viridis",
                    normalize_percentile=True,
                )

            latency_ms = round((time.time() - t0) * 1000.0, 1)
            w, h = image.size
            detections = []
            for b, sc in zip(boxes.cpu().tolist(), scores.cpu().tolist()):
                detections.append(
                    {
                        "score": round(float(sc), 4),
                        "box_norm": [round(float(v), 5) for v in b],
                        "box_px": [
                            round(b[0] * w, 1),
                            round(b[1] * h, 1),
                            round(b[2] * w, 1),
                            round(b[3] * h, 1),
                        ],
                    }
                )

            return {
                "query": query,
                "image_size": [w, h],
                "attn_grid": [feats.grid_hw[0], feats.grid_hw[1]],
                "hm_grid": [int(hm_prob.shape[0]), int(hm_prob.shape[1])],
                "latency_ms": latency_ms,
                "presence_prob": None if presence_prob is None else round(presence_prob, 4),
                "hm_max": round(hm_max, 4),
                "detections": detections,
                "qwen_attn_maps": qwen_maps,
                "attn_layers": self.backbone.attn_layers,
                "center_heatmap": center_hm_b64,
                "attn_prior_map": attn_prior_b64,
                "model_meta": self.meta,
            }

    def chat(
        self,
        prompt: str,
        image: Optional[Image.Image],
        history: List[Dict[str, str]],
        ckpt_rel: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        max_pixels: Optional[int] = None,
        enable_thinking: bool = False,
        disable_lora: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            self.ensure_loaded(ckpt_rel)
            assert self.backbone is not None
            return self.backbone.generate_chat(
                prompt=prompt,
                image=image,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                max_pixels=max_pixels,
                enable_thinking=enable_thinking,
                disable_lora=disable_lora,
            )


manager = ModelManager()


class PredictRequest(BaseModel):
    image_b64: str
    query: str
    checkpoint: Optional[str] = None
    nms_iou: float = 0.65
    max_pixels: Optional[int] = None


class ChatRequest(BaseModel):
    prompt: str
    image_b64: Optional[str] = None
    history: List[Dict[str, str]] = []
    checkpoint: Optional[str] = None
    max_new_tokens: int = 256
    temperature: float = 0.0
    max_pixels: Optional[int] = None
    enable_thinking: bool = False
    disable_lora: bool = True


@app.on_event("startup")
def _startup_preload() -> None:
    ckpts = discover_checkpoints()
    if ckpts:
        try:
            manager.ensure_loaded(ckpts[0])
        except Exception as exc:
            print(f"[UI] Startup preload skipped: {exc}", flush=True)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/checkpoints")
def list_checkpoints() -> Dict[str, Any]:
    ckpts = discover_checkpoints()
    return {
        "checkpoints": ckpts,
        "active": manager.current_ckpt or (ckpts[0] if ckpts else None),
        "meta": manager.meta,
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> Dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query boş olamaz.")

    ckpts = discover_checkpoints()
    ckpt_rel = req.checkpoint or (ckpts[0] if ckpts else DEFAULT_CHECKPOINT)

    raw = req.image_b64
    if "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(raw)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görüntü: {exc}") from exc

    try:
        return manager.predict(image, query, ckpt_rel, nms_iou=req.nms_iou, max_pixels=req.max_pixels)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tahmin hatası: {exc}") from exc


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> Dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Mesaj boş olamaz.")

    ckpts = discover_checkpoints()
    ckpt_rel = req.checkpoint or (ckpts[0] if ckpts else DEFAULT_CHECKPOINT)

    image: Optional[Image.Image] = None
    if req.image_b64:
        raw = req.image_b64
        if "," in raw:
            raw = raw.split(",", 1)[1]
        try:
            image = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Geçersiz görüntü: {exc}") from exc

    try:
        return manager.chat(
            prompt=prompt,
            image=image,
            history=req.history,
            ckpt_rel=ckpt_rel,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            max_pixels=req.max_pixels,
            enable_thinking=req.enable_thinking,
            disable_lora=req.disable_lora,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sohbet hatası: {exc}") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
