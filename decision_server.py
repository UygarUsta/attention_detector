"""Isolated Jev Decision Index Compatible HTTP Server for Qwen3.5-2B System-1 Decision Model.

Implements BOTH official `apolinario/decision-index` evaluation wire protocols without touching
any Omni-Grounding files:
  1. POST /v1/systemone  -> Jev Decision Index TEXT suite (37 public benchmarks, `choice` + `noul`)
     Example:
       decision-index pipeline --engine http \
         --option base_url=http://127.0.0.1:8001 --option model=qwen35-decision-v1 --out runs/jev_text

  2. POST /v1/decide     -> Jev Decision Index VISION suite (11 public benchmarks, 1-4 images/row)
     Example:
       decision-index vision pipeline --dir work/vision --engine decide \
         --option base_url=http://127.0.0.1:8001 --option model=qwen35-decision-v1 --out runs/jev_vision

  3. POST /v1/decisions  -> Alternate `protocol=decisions` endpoint for `HttpDecide`
  4. GET  /health        -> Readiness & checkpoint metadata

Start server:
  python decision_server.py --checkpoint runs/qwen35_decision_v1/best.pt --port 8001
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from decision_head import Qwen35DecisionEngine


def _stringify(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, (dict, list)):
        if not obj:
            return ""
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return str(obj).strip()


def _decode_image_ref(ref: str) -> Image.Image:
    s = str(ref).strip()
    if s.startswith("data:"):
        _, b64 = s.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    p = Path(s)
    if p.exists():
        return Image.open(p).convert("RGB")
    raw = base64.b64decode(s)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _parse_state_images_and_text(state: Any) -> Tuple[List[Image.Image], str]:
    """Extract optional images (`[{"image": data_url}, ...]`) and text context from Jev `state`."""
    images: List[Image.Image] = []
    text_parts: List[str] = []

    if isinstance(state, list):
        for item in state:
            if isinstance(item, dict) and "image" in item and item["image"]:
                images.append(_decode_image_ref(item["image"]))
                extra = {k: v for k, v in item.items() if k != "image" and v not in (None, "")}
                if extra:
                    text_parts.append(_stringify(extra))
            elif isinstance(item, dict) and item.get("type") == "image_url":
                url = item.get("image_url", {})
                u = url.get("url") if isinstance(url, dict) else url
                if u:
                    images.append(_decode_image_ref(u))
            else:
                s = _stringify(item)
                if s:
                    text_parts.append(s)
    elif isinstance(state, dict):
        if "image" in state and state["image"]:
            images.append(_decode_image_ref(state["image"]))
            extra = {k: v for k, v in state.items() if k != "image"}
            s = _stringify(extra)
            if s:
                text_parts.append(s)
        else:
            s = _stringify(state)
            if s:
                text_parts.append(s)
    else:
        s = _stringify(state)
        if s:
            text_parts.append(s)

    return images, "\n".join(text_parts).strip()


def _load_decision_engine(
    checkpoint_path: Optional[str],
    model_id: str,
    device: str,
    max_pixels: Optional[int],
    wise_ft_scale: float = 1.0,
) -> Tuple[Qwen35DecisionEngine, Dict[str, Any]]:
    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        mcfg = ckpt.get("model_config", {})
        engine = Qwen35DecisionEngine(
            model_id=mcfg.get("model_id", model_id),
            device=device,
            dtype=torch.bfloat16,
            min_pixels=int(mcfg.get("min_pixels", 256 * 256)),
            max_pixels=int(max_pixels or mcfg.get("max_pixels", 768 * 768)),
            head_type=str(mcfg.get("head_type", "role_mixer")),
            bidirectional_full_attn=bool(mcfg.get("bidirectional_full_attn", False)),
            head_width=int(mcfg.get("head_width", 256)),
            head_layers=int(mcfg.get("head_layers", 2)),
            head_dropout=0.0,
            use_lora=bool(mcfg.get("use_lora", False)),
            lora_scope=str(mcfg.get("lora_scope", "full_attn")),
            lora_start_layer=int(mcfg.get("lora_start_layer", 0)),
            lora_layers=tuple(mcfg.get("lora_layers", (7, 11, 15, 19, 23))),
            lora_rank=int(mcfg.get("lora_rank", 16)),
            lora_alpha=float(mcfg.get("lora_alpha", 32.0)),
            lora_dropout=0.0,
            lora_targets=tuple(mcfg.get("lora_targets", ("q_proj", "k_proj", "v_proj", "o_proj"))),
        )
        head_sd = ckpt.get("decision_head_state_dict") or ckpt.get("head")
        if head_sd is None:
            raise KeyError(f"Checkpoint {checkpoint_path} missing decision_head_state_dict")
        engine.head.load_state_dict(head_sd, strict=True)
        lora_sd = ckpt.get("decision_lora_state_dict") or ckpt.get("lora")
        if lora_sd:
            engine.load_lora_state_dict(lora_sd)
        if wise_ft_scale != 1.0:
            engine.set_lora_scale(wise_ft_scale)
        engine.head.eval()
        engine.set_lora_train(False)
        meta = {
            "checkpoint": str(checkpoint_path),
            "epoch": ckpt.get("epoch"),
            "global_step": ckpt.get("global_opt_step", ckpt.get("global_step")),
            "wise_ft_scale": float(wise_ft_scale),
            "model_config": mcfg,
        }
        return engine, meta

    engine = Qwen35DecisionEngine(
        model_id=model_id,
        device=device,
        dtype=torch.bfloat16,
        max_pixels=int(max_pixels or 768 * 768),
        head_dropout=0.0,
        use_lora=False,
    )
    engine.head.eval()
    return engine, {"checkpoint": None, "model_id": model_id}


def build_app(
    engine: Qwen35DecisionEngine,
    meta: Dict[str, Any],
    max_context_tokens: int = 8192,
    max_pixels: Optional[int] = None,
    perms: int = 1,
) -> FastAPI:
    app = FastAPI(title="Qwen3.5-2B System-1 Decision Server (Jev Decision Index Compatible)")
    lock = threading.Lock()

    def _safe_decide(
        question: str,
        choices: List[str],
        images: List[Image.Image],
        context_text: str,
        req_max_pixels: Optional[int] = None,
        escalate_entropy_thresh: float = 0.65,
        escalate_conf_thresh: float = 0.55,
    ) -> Dict[str, Any]:
        # Keep full per-image resolution for 1-4 images (BLINK/NLVR2); shrink only if >4 images or on CUDA OOM retry
        base_px = int(req_max_pixels or max_pixels or engine.max_pixels)
        eff_px = max(163840, (base_px * 4) // len(images)) if (images and len(images) > 4) else base_px
        eff_ctx = int(max_context_tokens)
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                with lock:
                    return engine.decide(
                        question=question,
                        choices=choices,
                        image=images if images else None,
                        context=context_text or None,
                        max_pixels=eff_px,
                        max_context_tokens=eff_ctx,
                        escalate_entropy_thresh=escalate_entropy_thresh,
                        escalate_conf_thresh=escalate_conf_thresh,
                        perms=int(perms),
                    )
            except torch.cuda.OutOfMemoryError as e:
                last_err = e
                torch.cuda.empty_cache()
                eff_px = max(100352, eff_px // 2)
                eff_ctx = max(1024, eff_ctx // 2)
        raise HTTPException(status_code=422, detail=f"maximum context length exceeded (CUDA OOM): {last_err}")

    def _run_question(
        q_spec: Dict[str, Any],
        context_text: str,
        images: List[Image.Image],
    ) -> Tuple[Dict[str, Any], int]:
        q_type = str(q_spec.get("type", "choice")).lower()
        instructions = _stringify(q_spec.get("instructions") or q_spec.get("question") or "")

        if q_type == "noul":
            # Yes / No probability primitive used in RAGTruth and PhishNChips.
            # When criteria carries explicit true/false descriptions, use them directly as candidate spans!
            criteria = q_spec.get("criteria")
            if isinstance(criteria, dict) and ("true" in criteria or "yes" in criteria):
                t_key = "true" if "true" in criteria else "yes"
                f_key = "false" if "false" in criteria else ("no" if "no" in criteria else None)
                t_desc = _stringify(criteria.get(t_key)) or "Yes, true"
                f_desc = _stringify(criteria.get(f_key)) if f_key else "No, false"
                choices = [t_desc, f_desc or "No, false"]
            else:
                choices = ["Yes", "No"]
            res = _safe_decide(
                question=instructions or "Does the statement hold?",
                choices=choices,
                images=images,
                context_text=context_text,
            )
            p_yes = float(res["probabilities"][0])
            return {"type": "noul", "noul": p_yes}, int(res["input_tokens"])

        if q_type != "choice":
            raise HTTPException(status_code=422, detail=f"Unsupported question type: {q_type}")

        criteria = q_spec.get("criteria")
        if not isinstance(criteria, dict) or len(criteria) < 2:
            raise HTTPException(status_code=422, detail="a choice needs at least two options")

        keys = list(criteria.keys())
        # Use clean natural-language description when present (avoid polluting spans with opaque hash keys like k_3eca5592)
        choice_texts = []
        for k in keys:
            desc = _stringify(criteria[k])
            if desc and desc != str(k):
                choice_texts.append(desc)
            else:
                choice_texts.append(str(k))
        res = _safe_decide(
            question=instructions or "Select the best option.",
            choices=choice_texts,
            images=images,
            context_text=context_text,
        )
        probs = res["probabilities"]
        best_idx = int(res["choice_index"])
        ans_obj = {
            "type": "choice",
            "choice": keys[best_idx],
            "probabilities": {k: float(probs[i]) for i, k in enumerate(keys)},
        }
        return ans_obj, int(res["input_tokens"])

    @app.get("/", response_class=HTMLResponse)
    def ui_page() -> HTMLResponse:
        ui_path = Path(__file__).resolve().parent / "decision_ui.html"
        if not ui_path.exists():
            return HTMLResponse("<h3>decision_ui.html not found</h3>", status_code=404)
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))

    @app.get("/api/checkpoints")
    def list_checkpoints() -> Dict[str, Any]:
        root = Path(__file__).resolve().parent / "runs"
        items: List[Dict[str, Any]] = []
        if root.exists():
            for run_dir in sorted(root.iterdir(), reverse=True):
                if not run_dir.is_dir() or "decision" not in run_dir.name.lower():
                    continue
                jev_vis = None
                jev_txt = None
                vp = run_dir / "jev_vision/vision-scores.json"
                tp = run_dir / "jev_text/scores.json"
                if vp.exists():
                    try:
                        jev_vis = round(float(json.loads(vp.read_text())["public_vision_index"]), 2)
                    except Exception:
                        pass
                if tp.exists():
                    try:
                        jev_txt = round(float(json.loads(tp.read_text())["decision_index"]), 2)
                    except Exception:
                        pass
                for fname in ("best.pt", "last.pt"):
                    fp = run_dir / fname
                    if fp.exists():
                        rel = f"runs/{run_dir.name}/{fname}"
                        items.append(
                            {
                                "path": rel,
                                "label": f"{run_dir.name}/{fname}",
                                "jev_vision": jev_vis,
                                "jev_text": jev_txt,
                                "size_mb": round(fp.stat().st_size / 1e6, 1),
                            }
                        )
        active = str(meta.get("checkpoint") or "")
        return {"active": active, "checkpoints": items}

    @app.post("/api/load_checkpoint")
    def load_checkpoint_endpoint(payload: Dict[str, Any]) -> Dict[str, Any]:
        req_path = str(payload.get("checkpoint") or "").strip()
        if not req_path:
            raise HTTPException(status_code=400, detail="checkpoint path required")
        base_dir = Path(__file__).resolve().parent
        fp = (base_dir / req_path).resolve()
        if not fp.exists() or not str(fp).startswith(str(base_dir.resolve())):
            raise HTTPException(status_code=404, detail=f"Checkpoint not found: {req_path}")
        with lock:
            ckpt = torch.load(fp, map_location="cpu", weights_only=False)
            head_sd = ckpt.get("decision_head_state_dict") or ckpt.get("head")
            if head_sd is None:
                raise HTTPException(status_code=400, detail="Missing decision_head_state_dict")
            engine.head.load_state_dict(head_sd, strict=True)
            lora_sd = ckpt.get("decision_lora_state_dict") or ckpt.get("lora")
            if lora_sd and engine.lora_modules:
                engine.load_lora_state_dict(lora_sd)
            engine.head.eval()
            engine.set_lora_train(False)
            meta["checkpoint"] = req_path
            meta["epoch"] = ckpt.get("epoch")
            meta["global_step"] = ckpt.get("global_opt_step", ckpt.get("global_step"))
            meta["model_config"] = ckpt.get("model_config", meta.get("model_config"))
        return {"status": "ok", "active": req_path, "epoch": meta.get("epoch")}

    @app.post("/api/ui_decide")
    async def ui_decide(
        question: str = Form(...),
        choices_json: str = Form(...),
        context: str = Form(""),
        max_pixels_val: int = Form(589824),
        escalate_entropy: float = Form(0.65),
        escalate_conf: float = Form(0.55),
        images: List[UploadFile] = File(default=[]),
    ) -> Dict[str, Any]:
        try:
            choices = json.loads(choices_json)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid choices_json: {e}")
        if not isinstance(choices, list):
            raise HTTPException(status_code=400, detail="choices must be a list")
        clean_choices = [str(c).strip() for c in choices if str(c).strip()]
        if len(clean_choices) < 2:
            raise HTTPException(status_code=400, detail="En az 2 şık girilmelidir.")

        pil_images: List[Image.Image] = []
        img_sizes: List[str] = []
        for uf in images[:4]:
            raw = await uf.read()
            if not raw:
                continue
            try:
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                pil_images.append(im)
                img_sizes.append(f"{im.width}×{im.height}")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Geçersiz görsel ({uf.filename}): {e}")

        res = _safe_decide(
            question=question.strip(),
            choices=clean_choices,
            images=pil_images,
            context_text=context.strip(),
            req_max_pixels=max(65536, min(1638400, int(max_pixels_val))),
            escalate_entropy_thresh=float(escalate_entropy),
            escalate_conf_thresh=float(escalate_conf),
        )
        res["checkpoint"] = meta.get("checkpoint")
        res["num_images"] = len(pil_images)
        res["image_sizes"] = img_sizes
        res["choices"] = clean_choices
        return res

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "endpoints": ["/v1/systemone", "/v1/decide", "/v1/decisions"],
            "max_context_tokens": max_context_tokens,
            "max_pixels": max_pixels or engine.max_pixels,
            **meta,
        }

    @app.post("/v1/systemone")
    def systemone(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Official Jev Decision Index Text endpoint (`decision-index pipeline --engine http`)."""
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise HTTPException(status_code=422, detail="questions must be a non-empty object")

        images, context_text = _parse_state_images_and_text(payload.get("state"))
        if payload.get("images"):
            for ref in payload["images"]:
                images.append(_decode_image_ref(ref))

        answers: Dict[str, Any] = {}
        total_tokens = 0
        for q_key, q_spec in questions.items():
            ans_obj, n_tok = _run_question(q_spec, context_text, images)
            answers[q_key] = ans_obj
            total_tokens += n_tok

        return {
            "model": payload.get("model") or "qwen35-decision-v1",
            "answers": answers,
            "usage": {"input_tokens": total_tokens},
        }

    @app.post("/v1/decisions")
    def decisions(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Alternate Jev Vision `protocol=decisions` endpoint."""
        return systemone(payload)

    @app.post("/v1/decide")
    def decide_endpoint(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Official Jev Decision Index Vision endpoint (`decision-index vision pipeline --engine decide`)."""
        options = payload.get("options")
        if not isinstance(options, list) or len(options) < 2:
            raise HTTPException(status_code=422, detail="a choice needs at least two options")

        images, context_text = _parse_state_images_and_text(payload.get("state"))
        question = _stringify(payload.get("question") or payload.get("instructions") or "Select the best option.")
        choice_texts = [_stringify(o) or f"option_{i + 1}" for i, o in enumerate(options)]

        res = _safe_decide(
            question=question,
            choices=choice_texts,
            images=images,
            context_text=context_text,
        )

        return {
            "choice_index": int(res["choice_index"]),
            "choice": str(res["choice"]),
            "probabilities": [float(p) for p in res["probabilities"]],
            "confidence": float(res["confidence"]),
            "norm_entropy": float(res["norm_entropy"]),
            "escalate_to_system2": bool(res["escalate_to_system2"]),
            "usage": {"prompt_tokens": int(res["input_tokens"])},
            "latency_ms": float(res["latency_ms"]),
        }

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Jev Decision Index Compatible HTTP Server (Text + Vision)")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to trained decision checkpoint (best.pt)")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-pixels", type=int, default=1280 * 1280, help="Matches Jev Vision image_cap_px=1,638,400")
    p.add_argument("--max-context-tokens", type=int, default=8192)
    p.add_argument("--wise-ft-scale", type=float, default=1.0, help="Runtime WiSE-FT LoRA scale (e.g. 0.7)")
    p.add_argument("--perms", type=int, default=1, help="Option-order permutation averaging count (e.g. 2 = identity + reversed)")
    args = p.parse_args()

    print(f"Loading Qwen3.5-2B System-1 Decision Engine (ckpt={args.checkpoint})...", flush=True)
    engine, meta = _load_decision_engine(
        checkpoint_path=args.checkpoint,
        model_id=args.model_id,
        device=args.device,
        max_pixels=args.max_pixels,
        wise_ft_scale=args.wise_ft_scale,
    )
    meta["perms"] = int(args.perms)
    app = build_app(
        engine=engine,
        meta=meta,
        max_context_tokens=args.max_context_tokens,
        max_pixels=args.max_pixels,
        perms=int(args.perms),
    )
    print(
        f"Server ready on http://{args.host}:{args.port} "
        f"(Text: /v1/systemone | Vision: /v1/decide | max_pixels={args.max_pixels} | perms={args.perms})",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
