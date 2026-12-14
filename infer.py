from __future__ import annotations

import argparse
from pathlib import Path
import time

from PIL import Image
import torch

from backbone import Qwen35BackboneExtractor
from head import AttentionCenterNetHead
from losses import decode_centernet
from viz import save_grounding_visualization


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run multi-object grounding inference with Qwen3.5 + CenterNet head")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained head checkpoint (best.pt)")
    p.add_argument("--image", type=str, required=True, help="Path to input image")
    p.add_argument("--query", type=str, required=True, help='Free-form object query (e.g., "person", "red car")')
    p.add_argument("--out", type=str, default="pred_vis.png", help="Output visualization path")
    p.add_argument("--score-thresh", type=float, default=0.25)
    p.add_argument("--nms-iou", type=float, default=0.65)
    p.add_argument("--top-k", type=int, default=100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cuda")
    mcfg = ckpt["model_config"]

    use_lora = bool(mcfg.get("use_lora", False))
    backbone = Qwen35BackboneExtractor(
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
        backbone.load_lora_state_dict(ckpt["lora_state_dict"])
        backbone.set_lora_train(False)
    head = AttentionCenterNetHead(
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
    head.load_state_dict(ckpt["head_state_dict"])

    img = Image.open(args.image).convert("RGB")
    t0 = time.time()
    with torch.no_grad():
        feats = backbone.extract(img, args.query, enable_grad=False)
        preds = head(
            attn_map=feats.attn_map,
            llm_vis=feats.llm_vis,
            vit_pre=feats.vit_pre,
            query_emb=feats.query_emb,
            attn_stats=feats.attn_stats,
            rgb=feats.rgb,
            spatial_feats=feats.spatial_feats,
        )
        boxes, scores = head.decode_and_refine(
            preds,
            query_emb=feats.query_emb,
            score_thresh=args.score_thresh,
            top_k=args.top_k,
            nms_iou_thresh=args.nms_iou,
            roi_top_k=int(mcfg.get("roi_top_k", 48)),
        )
    dt_ms = (time.time() - t0) * 1000.0

    w, h = img.size
    print(f'Query: "{args.query}" | Detections: {len(scores)} | Latency: {dt_ms:.1f} ms')
    for i, (b, sc) in enumerate(zip(boxes.cpu().tolist(), scores.cpu().tolist())):
        px = [round(b[0] * w, 1), round(b[1] * h, 1), round(b[2] * w, 1), round(b[3] * h, 1)]
        print(f"  [{i}] score={sc:.3f} xyxy_px={px}")

    save_grounding_visualization(
        image=img,
        query=args.query,
        raw_attn=feats.raw_attn_mean,
        pred_hm=preds["hm_logits"],
        pred_boxes=boxes,
        pred_scores=scores,
        gt_boxes=None,
        out_path=Path(args.out),
    )
    print(f"Saved visualization to {args.out}")
    backbone.remove_hooks()


if __name__ == "__main__":
    main()
