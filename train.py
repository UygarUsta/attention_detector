from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from backbone import Qwen35BackboneExtractor
from config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from dataset import (
    CocoGroundingDataset,
    CustomJsonlGroundingDataset,
    FunsdWordGroundingDataset,
    MixedGroundingDataset,
    MultiSourceGroundingDataset,
    RefCocoGroundingDataset,
    ScreenSpotDataset,
    WaveUiGroundingDataset,
    apply_grounding_augmentation,
    identity_collate,
)
from head import AttentionCenterNetHead
from losses import (
    CenterNetGroundingLoss,
    LtrbGroundingLoss,
    RoIRefinerLoss,
    decode_centernet,
    sample_jittered_gt_boxes,
)
from metrics import GroundingEvaluator
from viz import save_grounding_visualization, save_training_curves

DIVERSE_PROMPTS = [
    ("Locate all {query} in the image.", 0.40),
    ("Find all {query} in the image.", 0.15),
    ("Detect {query}.", 0.15),
    ("Point to {query}.", 0.15),
    ("{query}", 0.15),
]


def sample_prompt_template(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for tmpl, prob in DIVERSE_PROMPTS:
        acc += prob
        if r <= acc:
            return tmpl
    return DIVERSE_PROMPTS[0][0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Attention-Guided CenterNet Head on Frozen Qwen3.5 VLM")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    p.add_argument("--feature-mode", type=str, default="full", choices=["full", "attn_plus_vit", "attn_only"])
    p.add_argument("--attn-layers", type=int, nargs="+", default=None, help="Full-attention layer indices (default: all)")
    p.add_argument("--no-stride8", action="store_true", help="Predict at stride 16 instead of stride 8")
    p.add_argument("--no-rgb-stem", action="store_true", help="Disable lightweight RGB stride-8 stem")
    p.add_argument("--spatial-backbone", type=str, default=None, help="Optional frozen timm spatial backbone (e.g. convnext_tiny.dinov3_lvd1689m)")
    p.add_argument("--no-presence-gate", action="store_true", help="Disable global presence gate")
    p.add_argument("--box-mode", type=str, default="centernet", choices=["centernet", "ltrb"])
    p.add_argument("--off-mode", type=str, default="sigmoid", choices=["sigmoid", "wide"])
    p.add_argument("--use-roi-refiner", action="store_true", help="Enable Stage-2 RoIAlign (7x7) Box & IoU Refiner (v6-v7)")
    p.add_argument("--roi-context-scale", type=float, default=1.25)
    p.add_argument("--roi-score-alpha", type=float, default=0.35)
    p.add_argument("--roi-top-k", type=int, default=48)
    p.add_argument("--roi-iters", type=int, default=1, help="Stage-2 RoI refinement iterations (1=v6, 2=v7 Cascade)")
    p.add_argument("--prompt-diversity", action="store_true", help="Randomize prompt template phrasing during training")
    p.add_argument("--max-pixels", type=int, default=768 * 768)
    p.add_argument("--min-pixels", type=int, default=256 * 256)

    p.add_argument("--use-lora", action="store_true", help="Enable lightweight LoRA on selected full_attention layers")
    p.add_argument("--lora-layers", type=int, nargs="+", default=[7, 11, 15, 19])
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, nargs="+", default=["q_proj", "k_proj", "v_proj"])

    p.add_argument("--train-json", type=str, default="/mnt/d/Datasets/coco_instances_minitrain2017.json")
    p.add_argument("--train-img-dir", type=str, default="/mnt/d/Datasets/coco_mini_train/train_images")
    p.add_argument("--val-json", type=str, default="/mnt/d/Datasets/coco_instances_val2017.json")
    p.add_argument("--val-img-dir", type=str, default="/mnt/d/Datasets/coco_mini_train/val_images")
    p.add_argument("--max-train-samples", type=int, default=4000)
    p.add_argument("--max-val-samples", type=int, default=400)
    p.add_argument("--resample-each-epoch", action="store_true", help="Draw a fresh slice from the full ~70k COCO pool each epoch")
    p.add_argument("--refcoco-train", type=str, nargs="*", default=[], help="Optional RefCOCO/+/g train parquet paths")
    p.add_argument("--refcoco-val", type=str, nargs="*", default=[], help="Optional RefCOCO/+/g val parquet paths")
    p.add_argument("--refcoco-mix-prob", type=float, default=0.45, help="Fraction of training samples drawn from RefCOCO/+/g")
    p.add_argument("--max-refcoco-val", type=int, default=300)
    p.add_argument("--waveui-train", type=str, nargs="*", default=[], help="Optional Wave-UI train parquet paths/globs (v8)")
    p.add_argument("--waveui-weight", type=float, default=0.25, help="Sampling weight for Wave-UI in multi-source mix")
    p.add_argument("--funsd-train", type=str, nargs="*", default=[], help="Optional FUNSD word-OCR train parquet paths (v8)")
    p.add_argument("--funsd-weight", type=float, default=0.10, help="Sampling weight for FUNSD in multi-source mix")
    p.add_argument("--custom-train", type=str, nargs="*", default=[], help="Optional custom user-labeled JSONL files (v8)")
    p.add_argument("--custom-weight", type=float, default=0.10, help="Sampling weight for custom JSONL data")
    p.add_argument("--gui-val", type=str, nargs="*", default=[], help="Optional ScreenSpot parquet paths/globs for GUI eval (v8)")
    p.add_argument("--max-gui-val", type=int, default=300)
    p.add_argument("--funsd-val", type=str, nargs="*", default=[], help="Optional FUNSD test parquet paths for OCR eval (v8)")
    p.add_argument("--max-funsd-val", type=int, default=200)
    p.add_argument("--eval-only", action="store_true", help="Run evaluation on configured val sets and exit")
    p.add_argument("--neg-query-prob", type=float, default=0.25)
    p.add_argument("--neg-loss-norm", type=float, default=4.0)
    p.add_argument("--giou-weight", type=float, default=2.0)
    p.add_argument("--box-radius", type=int, default=0, help="Center neighborhood radius for multi-positive box loss (0=1x1, 1=3x3)")
    p.add_argument("--interior-box-frac", type=float, default=0.50, help="Adaptive interior fraction for box-mode=ltrb (v7)")
    p.add_argument("--interior-max-radius", type=int, default=3, help="Max cell radius for adaptive interior ltrb supervision (v7)")
    p.add_argument("--augment", action="store_true", help="Enable photometric/night jitter + direction-safe horizontal flip (v7)")
    p.add_argument("--freeze-stage1", action="store_true", help="Freeze Qwen LoRA + Stage-1 CenterNet head; train only Stage-2 RoI refiner")
    p.add_argument("--roi-loss-weight", type=float, default=1.0)
    p.add_argument("--roi-jitter-per-gt", type=int, default=3)
    p.add_argument("--holdout-categories", type=str, nargs="*", default=[])

    p.add_argument("--output-dir", type=str, default="runs/qwen35_centernet_v1")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--score-thresh", type=float, default=0.25)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=1000, help="Save resumable mid-epoch last.pt every N samples (0 disables)")
    p.add_argument("--vis-samples", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-head", type=str, default=None, help="Initialize head (+ optional LoRA) weights from a checkpoint (.pt) with fresh optimizer")
    p.add_argument("--init-lora", action="store_true", help="When --init-head is set, also load lora_state_dict from that checkpoint")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume training state")
    return p.parse_args()


def atomic_torch_save(obj: Dict[str, object], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


@torch.no_grad()
def evaluate(
    backbone: Qwen35BackboneExtractor,
    head: AttentionCenterNetHead,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    vis_dir: Path | None = None,
    vis_prefix: str = "val",
    vis_limit: int | None = None,
) -> Dict[str, float]:
    head.eval()
    backbone.set_lora_train(False)
    evaluator = GroundingEvaluator(eval_score_thresh=cfg.train.score_thresh)
    t0 = time.time()
    max_vis = cfg.train.vis_samples if vis_limit is None else vis_limit

    for idx, sample in enumerate(val_loader):
        feats = backbone.extract(sample["image"], sample["query"], enable_grad=False)
        preds = head(
            attn_map=feats.attn_map,
            llm_vis=feats.llm_vis,
            vit_pre=feats.vit_pre,
            query_emb=feats.query_emb,
            attn_stats=feats.attn_stats,
            rgb=feats.rgb,
            spatial_feats=feats.spatial_feats,
        )
        pred_boxes, pred_scores = head.decode_and_refine(
            preds,
            query_emb=feats.query_emb,
            score_thresh=0.05,  # Low threshold for full PR/AP curve; operating point evaluated at cfg.train.score_thresh
            top_k=cfg.train.top_k,
            nms_iou_thresh=cfg.train.nms_iou_thresh,
            roi_top_k=cfg.model.roi_top_k,
        )
        evaluator.add(
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            gt_boxes=sample["boxes"],
            is_negative=bool(sample.get("is_negative", False)),
        )

        if vis_dir is not None and idx < max_vis:
            keep = pred_scores >= cfg.train.score_thresh
            safe_q = "".join(c if c.isalnum() or c in "_-" else "_" for c in sample["query"])[:36]
            save_grounding_visualization(
                image=sample["image"],
                query=sample["query"],
                raw_attn=feats.raw_attn_mean,
                pred_hm=preds["hm_logits"],
                pred_boxes=pred_boxes[keep],
                pred_scores=pred_scores[keep],
                gt_boxes=sample["boxes"],
                out_path=vis_dir / f"{vis_prefix}_{idx:02d}_{safe_q}.png",
            )

    summary = evaluator.summarize()
    summary["eval_sec"] = time.time() - t0
    return summary


def summarize_layer_importance(
    backbone: Qwen35BackboneExtractor,
    head: AttentionCenterNetHead,
) -> Dict[str, float]:
    """Compute average learned attention selector weight per Qwen3.5 full-attention layer."""
    weights = head.attn_selector.channel_weights().detach().cpu().numpy()
    names = backbone.channel_names()
    by_layer: Dict[str, List[float]] = {}
    for name, w in zip(names, weights):
        layer_tag = name.split("_")[0]
        by_layer.setdefault(layer_tag, []).append(float(w))
    return {k: round(float(np.mean(v)), 4) for k, v in by_layer.items()}


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        model=ModelConfig(
            model_id=args.model_id,
            attn_layers=args.attn_layers,
            feature_mode=args.feature_mode,
            use_stride8=not args.no_stride8,
            use_rgb_stem=not args.no_rgb_stem,
            spatial_backbone=args.spatial_backbone,
            use_presence_gate=not args.no_presence_gate,
            box_mode=args.box_mode,
            off_mode=args.off_mode,
            use_roi_refiner=args.use_roi_refiner,
            roi_context_scale=args.roi_context_scale,
            roi_score_alpha=args.roi_score_alpha,
            roi_top_k=args.roi_top_k,
            roi_iters=args.roi_iters,
            prompt_diversity=args.prompt_diversity,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_lora=args.use_lora,
            lora_layers=list(args.lora_layers),
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_targets=list(args.lora_targets),
        ),
        data=DataConfig(
            train_json=args.train_json,
            train_img_dir=args.train_img_dir,
            val_json=args.val_json,
            val_img_dir=args.val_img_dir,
            max_train_samples=args.max_train_samples if args.max_train_samples > 0 else None,
            max_val_samples=args.max_val_samples if args.max_val_samples > 0 else None,
            resample_each_epoch=args.resample_each_epoch,
            refcoco_train_files=list(args.refcoco_train),
            refcoco_val_files=list(args.refcoco_val),
            refcoco_mix_prob=args.refcoco_mix_prob,
            waveui_train_files=list(args.waveui_train),
            waveui_weight=args.waveui_weight,
            funsd_train_files=list(args.funsd_train),
            funsd_weight=args.funsd_weight,
            custom_train_files=list(args.custom_train),
            custom_weight=args.custom_weight,
            gui_val_files=list(args.gui_val),
            funsd_val_files=list(args.funsd_val),
            neg_query_prob=args.neg_query_prob,
            holdout_categories=list(args.holdout_categories),
            augment=args.augment,
        ),
        train=TrainConfig(
            output_dir=args.output_dir,
            epochs=args.epochs,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            lora_lr=args.lora_lr,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            score_thresh=args.score_thresh,
            giou_weight=args.giou_weight,
            neg_loss_norm=args.neg_loss_norm,
            box_radius=args.box_radius,
            interior_box_frac=args.interior_box_frac,
            interior_max_radius=args.interior_max_radius,
            freeze_stage1=args.freeze_stage1,
            roi_loss_weight=args.roi_loss_weight,
            roi_jitter_per_gt=args.roi_jitter_per_gt,
            log_every=args.log_every,
            save_every=args.save_every,
            vis_samples=args.vis_samples,
            seed=args.seed,
        ),
    )

    set_seed(cfg.train.seed)
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    print(f"[Init] Loading backbone: {cfg.model.model_id} (use_lora={cfg.model.use_lora}) ...")
    backbone = Qwen35BackboneExtractor(
        model_id=cfg.model.model_id,
        attn_layers=cfg.model.attn_layers,
        prompt_template=cfg.model.prompt_template,
        min_pixels=cfg.model.min_pixels,
        max_pixels=cfg.model.max_pixels,
        device="cuda",
        dtype=torch.bfloat16,
        use_lora=cfg.model.use_lora,
        lora_layers=cfg.model.lora_layers,
        lora_rank=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=cfg.model.lora_dropout,
        lora_targets=cfg.model.lora_targets,
        spatial_backbone=cfg.model.spatial_backbone,
    )
    lora_params = backbone.lora_parameters()
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"[Init] Backbone ready | full_attn_layers={backbone.attn_layers} "
        f"| attn_channels={backbone.attn_channels} | llm_dim={backbone.llm_dim} | vit_dim={backbone.vit_dim} "
        f"| spatial_backbone={backbone.spatial_backbone_name} ({backbone.spatial_channels}) "
        f"| lora_layers={backbone.lora_layers} ({n_lora/1e6:.2f}M params) "
        f"| VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    head = AttentionCenterNetHead(
        attn_channels=backbone.attn_channels,
        llm_dim=backbone.llm_dim,
        vit_dim=backbone.vit_dim,
        feature_mode=cfg.model.feature_mode,
        attn_proj_dim=cfg.model.attn_proj_dim,
        fpn_dim=cfg.model.fpn_dim,
        head_dim=cfg.model.head_dim,
        use_stride8=cfg.model.use_stride8,
        use_rgb_stem=cfg.model.use_rgb_stem,
        use_presence_gate=cfg.model.use_presence_gate,
        spatial_channels=backbone.spatial_channels,
        box_mode=cfg.model.box_mode,
        off_mode=cfg.model.off_mode,
        use_roi_refiner=cfg.model.use_roi_refiner,
        roi_output_size=cfg.model.roi_output_size,
        roi_context_scale=cfg.model.roi_context_scale,
        roi_score_alpha=cfg.model.roi_score_alpha,
        roi_iters=cfg.model.roi_iters,
    ).to("cuda")

    if cfg.train.freeze_stage1:
        if not cfg.model.use_roi_refiner:
            raise ValueError("--freeze-stage1 requires --use-roi-refiner.")
        head.set_stage1_frozen(True)
        for p in lora_params:
            p.requires_grad = False
        lora_params = []
        n_lora = 0

    head_params = [p for p in head.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in head_params)
    print(
        f"[Init] CenterNet Head ({cfg.model.feature_mode}, stride8={cfg.model.use_stride8}, "
        f"rgb_stem={head.use_rgb_stem}, spatial_adapter={head.spatial_adapter is not None}, "
        f"presence_gate={head.use_presence_gate}, box_mode={head.box_mode}, off_mode={head.off_mode}, "
        f"roi_refiner={head.use_roi_refiner}x{head.roi_iters}, augment={cfg.data.augment}, "
        f"freeze_stage1={cfg.train.freeze_stage1}) "
        f"trainable params: {n_params/1e6:.2f}M (+ {n_lora/1e6:.2f}M LoRA = {(n_params+n_lora)/1e6:.2f}M total)"
    )

    if cfg.model.box_mode == "ltrb":
        criterion: torch.nn.Module = LtrbGroundingLoss(
            hm_weight=cfg.train.hm_weight,
            ltrb_weight=cfg.train.wh_weight,
            giou_weight=cfg.train.giou_weight,
            neg_loss_norm=cfg.train.neg_loss_norm,
            interior_frac=cfg.train.interior_box_frac,
            max_radius=cfg.train.interior_max_radius,
        )
    else:
        criterion = CenterNetGroundingLoss(
            hm_weight=cfg.train.hm_weight,
            wh_weight=cfg.train.wh_weight,
            off_weight=cfg.train.off_weight,
            giou_weight=cfg.train.giou_weight,
            neg_loss_norm=cfg.train.neg_loss_norm,
            box_radius=cfg.train.box_radius,
        )
    roi_criterion = RoIRefinerLoss() if cfg.model.use_roi_refiner else None
    param_groups = [{"params": head_params, "lr": cfg.train.lr, "base_lr": cfg.train.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": cfg.train.lora_lr, "base_lr": cfg.train.lora_lr})
    all_trainable_params = head_params + lora_params
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.train.weight_decay)

    start_epoch = 0
    resume_step = 0
    resumed_global_opt_step: int | None = None
    resumed_global_sample: int | None = None
    best_ap50 = -1.0
    if args.init_head and args.resume:
        raise ValueError("Specify either --init-head or --resume, not both.")
    if args.init_head:
        init_ckpt = torch.load(args.init_head, map_location="cuda")
        missing, unexpected = head.load_state_dict(init_ckpt["head_state_dict"], strict=False)
        prev_off_mode = init_ckpt.get("model_config", {}).get("off_mode", "sigmoid")
        if (
            cfg.model.box_mode == "centernet"
            and head.off_head is not None
            and prev_off_mode == "sigmoid"
            and cfg.model.off_mode == "wide"
        ):
            # Smoothly rescale sigmoid offset logits to wide (-1, 2) range so Step-0 centers match
            with torch.no_grad():
                head.off_head[-1].weight.div_(3.0)
                if head.off_head[-1].bias is not None:
                    head.off_head[-1].bias.div_(3.0)
            print("[Init] Adapted off_head final conv weights from sigmoid -> wide (1/3 scale)")
        lora_loaded = False
        if args.init_lora and cfg.model.use_lora and "lora_state_dict" in init_ckpt:
            backbone.load_lora_state_dict(init_ckpt["lora_state_dict"])
            lora_loaded = True
        print(
            f"[Init] Initialized weights from {args.init_head} "
            f"(head missing={len(missing)}, unexpected={len(unexpected)}, lora_loaded={lora_loaded})"
        )
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cuda")
        head.load_state_dict(ckpt["head_state_dict"])
        if cfg.model.use_lora and "lora_state_dict" in ckpt:
            backbone.load_lora_state_dict(ckpt["lora_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        resume_step = int(ckpt.get("resume_step", 0))
        if "global_opt_step" in ckpt:
            resumed_global_opt_step = int(ckpt["global_opt_step"])
        if "global_sample" in ckpt:
            resumed_global_sample = int(ckpt["global_sample"])
        best_ap50 = float(ckpt.get("best_ap50", -1.0))
        print(
            f"[Init] Resumed from {args.resume} "
            f"(epoch={start_epoch + 1 if resume_step > 0 else start_epoch}, "
            f"resume_step={resume_step}, opt_step={resumed_global_opt_step}, best_AP50={best_ap50:.4f})"
        )

    # Build RefCOCO/+/g val first so its image IDs are excluded from training (zero train/val leakage)
    ref_val_loader: DataLoader | None = None
    ref_val_img_ids: set[int] = set()
    if cfg.data.refcoco_val_files:
        ref_val_ds = RefCocoGroundingDataset(
            parquet_files=cfg.data.refcoco_val_files,
            img_dirs=[cfg.data.train_img_dir, cfg.data.val_img_dir],
            max_samples=args.max_refcoco_val if args.max_refcoco_val > 0 else None,
            neg_query_prob=0.10,
            min_box_area=cfg.data.min_box_area,
            seed=cfg.train.seed + 7,
            random_caption=False,
        )
        ref_val_img_ids = set(ref_val_ds.image_ids)
        ref_val_loader = DataLoader(
            ref_val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.train.num_workers,
            collate_fn=identity_collate,
        )
        print(f"[Data] RefCOCO Val pairs: {len(ref_val_ds)} (unique val imgs excluded from train: {len(ref_val_img_ids)})")

    gui_val_loader: DataLoader | None = None
    if cfg.data.gui_val_files:
        gui_val_ds = ScreenSpotDataset(
            parquet_files=cfg.data.gui_val_files,
            max_samples=args.max_gui_val if args.max_gui_val > 0 else None,
            seed=cfg.train.seed + 11,
        )
        gui_val_loader = DataLoader(
            gui_val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.train.num_workers,
            collate_fn=identity_collate,
        )
        print(f"[Data] ScreenSpot GUI Val pairs: {len(gui_val_ds)} (pool={len(gui_val_ds.all_samples)})")

    funsd_val_loader: DataLoader | None = None
    if cfg.data.funsd_val_files:
        funsd_val_ds = FunsdWordGroundingDataset(
            parquet_files=cfg.data.funsd_val_files,
            max_samples=args.max_funsd_val if args.max_funsd_val > 0 else None,
            neg_query_prob=0.10,
            min_box_area=5e-5,
            seed=cfg.train.seed + 13,
        )
        funsd_val_loader = DataLoader(
            funsd_val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.train.num_workers,
            collate_fn=identity_collate,
        )
        print(f"[Data] FUNSD OCR Val pairs: {len(funsd_val_ds)} (pool={len(funsd_val_ds.all_samples)})")

    val_ds = CocoGroundingDataset(
        ann_json=cfg.data.val_json,
        img_dir=cfg.data.val_img_dir,
        max_samples=cfg.data.max_val_samples,
        neg_query_prob=0.10,  # Evaluate false-positive suppression on 10% negative queries too
        holdout_categories=cfg.data.holdout_categories,
        ignore_crowd=cfg.data.ignore_crowd,
        min_box_area=cfg.data.min_box_area,
        seed=cfg.train.seed + 1,
    )
    print(f"[Data] COCO Val pairs: {len(val_ds)}")
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=identity_collate,
    )

    if args.eval_only:
        vis_dir = out_dir / "vis_eval" if cfg.train.vis_samples > 0 else None
        val_metrics = evaluate(backbone, head, val_loader, cfg, vis_dir=vis_dir, vis_prefix="coco")
        print(
            f"[Eval] COCO Val       | AP50={val_metrics['AP50']:.4f} | AP75={val_metrics['AP75']:.4f} | "
            f"mAP50:95={val_metrics['mAP50_95']:.4f} | P@50={val_metrics['prec50']:.3f} "
            f"R@50={val_metrics['rec50']:.3f} | negFP={val_metrics['neg_fp_rate']:.3f}",
            flush=True,
        )
        eval_out: Dict[str, object] = {"coco_val": val_metrics}
        if ref_val_loader is not None:
            rm = evaluate(backbone, head, ref_val_loader, cfg, vis_dir=vis_dir, vis_prefix="ref", vis_limit=4)
            print(
                f"[Eval] RefCOCO Val    | AP50={rm['AP50']:.4f} | AP75={rm['AP75']:.4f} | "
                f"mAP50:95={rm['mAP50_95']:.4f} | P@50={rm['prec50']:.3f} "
                f"R@50={rm['rec50']:.3f} | negFP={rm['neg_fp_rate']:.3f}",
                flush=True,
            )
            eval_out["ref_val"] = rm
        if gui_val_loader is not None:
            gm = evaluate(backbone, head, gui_val_loader, cfg, vis_dir=vis_dir, vis_prefix="gui", vis_limit=6)
            print(
                f"[Eval] ScreenSpot Val | AP50={gm['AP50']:.4f} | AP75={gm['AP75']:.4f} | "
                f"mAP50:95={gm['mAP50_95']:.4f} | P@50={gm['prec50']:.3f} R@50={gm['rec50']:.3f}",
                flush=True,
            )
            eval_out["gui_val"] = gm
        if funsd_val_loader is not None:
            fm = evaluate(backbone, head, funsd_val_loader, cfg, vis_dir=vis_dir, vis_prefix="funsd", vis_limit=4)
            print(
                f"[Eval] FUNSD OCR Val  | AP50={fm['AP50']:.4f} | AP75={fm['AP75']:.4f} | "
                f"mAP50:95={fm['mAP50_95']:.4f} | P@50={fm['prec50']:.3f} "
                f"R@50={fm['rec50']:.3f} | negFP={fm['neg_fp_rate']:.3f}",
                flush=True,
            )
            eval_out["funsd_val"] = fm
        with (out_dir / "eval_metrics.json").open("w", encoding="utf-8") as ef:
            json.dump(eval_out, ef, indent=2)
        backbone.remove_hooks()
        return

    has_extra_v8 = bool(cfg.data.waveui_train_files or cfg.data.funsd_train_files or cfg.data.custom_train_files)
    if has_extra_v8:
        w_ref = cfg.data.refcoco_mix_prob if cfg.data.refcoco_train_files else 0.0
        w_wave = cfg.data.waveui_weight if cfg.data.waveui_train_files else 0.0
        w_funsd = cfg.data.funsd_weight if cfg.data.funsd_train_files else 0.0
        w_cust = cfg.data.custom_weight if cfg.data.custom_train_files else 0.0
        w_coco = max(0.05, 1.0 - (w_ref + w_wave + w_funsd + w_cust))
        w_sum = w_coco + w_ref + w_wave + w_funsd + w_cust

        epoch_n = cfg.data.max_train_samples or 6000
        sources: List[tuple[str, torch.utils.data.Dataset, float]] = []

        coco_cap = max(1, int(round(epoch_n * (w_coco / w_sum))))
        coco_train_ds = CocoGroundingDataset(
            ann_json=cfg.data.train_json,
            img_dir=cfg.data.train_img_dir,
            max_samples=coco_cap,
            neg_query_prob=cfg.data.neg_query_prob,
            holdout_categories=cfg.data.holdout_categories,
            exclude_image_ids=ref_val_img_ids,
            ignore_crowd=cfg.data.ignore_crowd,
            min_box_area=cfg.data.min_box_area,
            seed=cfg.train.seed,
            resample_each_epoch=cfg.data.resample_each_epoch,
        )
        sources.append(("coco", coco_train_ds, w_coco / w_sum))

        if cfg.data.refcoco_train_files and w_ref > 0.0:
            ref_cap = max(1, int(round(epoch_n * (w_ref / w_sum))))
            ref_train_ds = RefCocoGroundingDataset(
                parquet_files=cfg.data.refcoco_train_files,
                img_dirs=[cfg.data.train_img_dir, cfg.data.val_img_dir],
                max_samples=ref_cap,
                neg_query_prob=min(0.15, cfg.data.neg_query_prob),
                exclude_image_ids=ref_val_img_ids,
                min_box_area=cfg.data.min_box_area,
                seed=cfg.train.seed + 3,
                resample_each_epoch=cfg.data.resample_each_epoch,
                random_caption=True,
            )
            sources.append(("refcoco", ref_train_ds, w_ref / w_sum))

        if cfg.data.waveui_train_files and w_wave > 0.0:
            wave_cap = max(1, int(round(epoch_n * (w_wave / w_sum))))
            wave_train_ds = WaveUiGroundingDataset(
                parquet_files=cfg.data.waveui_train_files,
                max_samples=wave_cap,
                neg_query_prob=0.10,
                exclude_sources=("screenspot",),
                min_box_area=5e-5,
                seed=cfg.train.seed + 17,
                resample_each_epoch=cfg.data.resample_each_epoch,
                random_query=True,
            )
            sources.append(("wave_ui", wave_train_ds, w_wave / w_sum))

        if cfg.data.funsd_train_files and w_funsd > 0.0:
            funsd_cap = max(1, int(round(epoch_n * (w_funsd / w_sum))))
            funsd_train_ds = FunsdWordGroundingDataset(
                parquet_files=cfg.data.funsd_train_files,
                max_samples=funsd_cap,
                neg_query_prob=0.10,
                min_box_area=5e-5,
                seed=cfg.train.seed + 19,
                resample_each_epoch=cfg.data.resample_each_epoch,
            )
            sources.append(("funsd", funsd_train_ds, w_funsd / w_sum))

        if cfg.data.custom_train_files and w_cust > 0.0:
            cust_cap = max(1, int(round(epoch_n * (w_cust / w_sum))))
            cust_train_ds = CustomJsonlGroundingDataset(
                jsonl_files=cfg.data.custom_train_files,
                max_samples=cust_cap,
                seed=cfg.train.seed + 23,
                resample_each_epoch=cfg.data.resample_each_epoch,
            )
            sources.append(("custom", cust_train_ds, w_cust / w_sum))

        train_ds = MultiSourceGroundingDataset(sources=sources, epoch_samples=epoch_n, seed=cfg.train.seed)
        src_desc = ", ".join(
            f"{n}={w:.0%} (pool={len(getattr(d, 'all_samples', d))})" for n, d, w in train_ds.sources
        )
        print(f"[Data] Multi-Source Train pairs/epoch: {len(train_ds)} | {src_desc}")
    else:
        coco_train_cap = cfg.data.max_train_samples
        if cfg.data.refcoco_train_files and cfg.data.max_train_samples is not None:
            coco_train_cap = max(1, int(round(cfg.data.max_train_samples * (1.0 - cfg.data.refcoco_mix_prob))))

        coco_train_ds = CocoGroundingDataset(
            ann_json=cfg.data.train_json,
            img_dir=cfg.data.train_img_dir,
            max_samples=coco_train_cap,
            neg_query_prob=cfg.data.neg_query_prob,
            holdout_categories=cfg.data.holdout_categories,
            exclude_image_ids=ref_val_img_ids,
            ignore_crowd=cfg.data.ignore_crowd,
            min_box_area=cfg.data.min_box_area,
            seed=cfg.train.seed,
            resample_each_epoch=cfg.data.resample_each_epoch,
        )

        if cfg.data.refcoco_train_files:
            ref_train_cap = None
            if cfg.data.max_train_samples is not None:
                ref_train_cap = max(1, int(round(cfg.data.max_train_samples * cfg.data.refcoco_mix_prob)))
            ref_train_ds = RefCocoGroundingDataset(
                parquet_files=cfg.data.refcoco_train_files,
                img_dirs=[cfg.data.train_img_dir, cfg.data.val_img_dir],
                max_samples=ref_train_cap,
                neg_query_prob=min(0.15, cfg.data.neg_query_prob),
                exclude_image_ids=ref_val_img_ids,
                min_box_area=cfg.data.min_box_area,
                seed=cfg.train.seed + 3,
                resample_each_epoch=cfg.data.resample_each_epoch,
                random_caption=True,
            )
            epoch_n = cfg.data.max_train_samples or (len(coco_train_ds) + len(ref_train_ds))
            train_ds = MixedGroundingDataset(
                coco_ds=coco_train_ds,
                refcoco_ds=ref_train_ds,
                refcoco_mix_prob=cfg.data.refcoco_mix_prob,
                epoch_samples=epoch_n,
                seed=cfg.train.seed,
            )
            print(
                f"[Data] Mixed Train pairs/epoch: {len(train_ds)} "
                f"(COCO pool={len(coco_train_ds.all_samples)}, RefCOCO pool={len(ref_train_ds.all_samples)}, "
                f"ref_prob={cfg.data.refcoco_mix_prob:.2f}, resample={cfg.data.resample_each_epoch})"
            )
        else:
            train_ds = coco_train_ds
            print(
                f"[Data] Train pairs/epoch: {len(train_ds)} (pool={len(train_ds.all_samples)}, "
                f"resample={cfg.data.resample_each_epoch})"
            )

    n_epoch_samples_default = len(train_ds)
    steps_per_epoch = max(1, math.ceil(n_epoch_samples_default / cfg.train.grad_accum_steps))
    total_opt_steps = steps_per_epoch * cfg.train.epochs
    global_opt_step = (
        resumed_global_opt_step
        if resumed_global_opt_step is not None
        else start_epoch * steps_per_epoch + resume_step // cfg.train.grad_accum_steps
    )
    global_sample = (
        resumed_global_sample
        if resumed_global_sample is not None
        else start_epoch * n_epoch_samples_default + resume_step
    )

    history: List[Dict[str, object]] = []
    step_logs: List[Dict[str, float]] = []
    metrics_path = out_dir / "metrics.json"
    step_log_path = out_dir / "train_steps.jsonl"

    if args.resume:
        if metrics_path.exists():
            try:
                loaded_hist = json.loads(metrics_path.read_text(encoding="utf-8"))
                history = [r for r in loaded_hist if int(r.get("epoch", 0)) <= start_epoch]
            except Exception as exc:
                print(f"[Resume] Warning: could not reload metrics.json ({exc})")
        if step_log_path.exists():
            try:
                kept_lines: List[str] = []
                for line in step_log_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if int(rec.get("global_sample", 0)) <= global_sample:
                        step_logs.append(rec)
                        kept_lines.append(json.dumps(rec))
                step_log_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
            except Exception as exc:
                print(f"[Resume] Warning: could not reload train_steps.jsonl ({exc})")
        print(
            f"[Resume] Restored {len(history)} completed epochs and {len(step_logs)} step logs "
            f"(up to global_sample={global_sample}, opt_step={global_opt_step}/{total_opt_steps})"
        )

    def build_ckpt(
        ckpt_epoch: int,
        ckpt_resume_step: int,
        ckpt_global_sample: int,
        val_metrics: Dict[str, float] | None = None,
        ref_val_metrics: Dict[str, float] | None = None,
        best_score: float | None = None,
        include_optimizer: bool = False,
    ) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "epoch": ckpt_epoch,
            "resume_step": ckpt_resume_step,
            "global_opt_step": global_opt_step,
            "global_sample": ckpt_global_sample,
            "head_state_dict": head.state_dict(),
            "model_config": asdict(cfg.model),
            "attn_layers": backbone.attn_layers,
            "attn_channels": backbone.attn_channels,
            "llm_dim": backbone.llm_dim,
            "vit_dim": backbone.vit_dim,
            "spatial_channels": backbone.spatial_channels,
            "best_ap50": best_ap50 if best_score is None else best_score,
        }
        if val_metrics is not None:
            payload["val_metrics"] = val_metrics
        if ref_val_metrics is not None:
            payload["ref_val_metrics"] = ref_val_metrics
        if cfg.model.use_lora:
            payload["lora_state_dict"] = backbone.lora_state_dict()
        if include_optimizer:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        return payload

    stop_state = {"requested": False, "sig_count": 0}

    def _handle_stop_signal(signum, _frame):
        stop_state["sig_count"] += 1
        if stop_state["sig_count"] == 1:
            stop_state["requested"] = True
            print(
                f"\n[Signal {signum}] Graceful stop requested — will finish current optimizer step, "
                f"save exact checkpoint to last.pt, and exit cleanly.",
                flush=True,
            )
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    stopped_early = False
    for epoch in range(start_epoch, cfg.train.epochs):
        train_ds.set_epoch(epoch)
        n_epoch_samples = len(train_ds)
        indices = list(range(n_epoch_samples))
        random.Random(cfg.train.seed + epoch * 7919).shuffle(indices)

        skip_steps = resume_step if epoch == start_epoch else 0
        if skip_steps >= n_epoch_samples:
            skip_steps = 0
        if skip_steps > 0:
            print(
                f"[Resume] Epoch {epoch+1}/{cfg.train.epochs}: skipping first {skip_steps}/{n_epoch_samples} "
                f"already-trained samples (remaining={n_epoch_samples - skip_steps})",
                flush=True,
            )

        train_loader = DataLoader(
            Subset(train_ds, indices[skip_steps:]),
            batch_size=1,
            shuffle=False,
            num_workers=cfg.train.num_workers,
            collate_fn=identity_collate,
        )

        stage1_grad = not cfg.train.freeze_stage1
        head.set_train_mode(stage1_frozen=cfg.train.freeze_stage1)
        backbone.set_lora_train(cfg.model.use_lora and stage1_grad)
        optimizer.zero_grad(set_to_none=True)

        running = {
            "loss": 0.0,
            "loss_hm": 0.0,
            "loss_wh": 0.0,
            "loss_off": 0.0,
            "loss_giou": 0.0,
            "loss_pres": 0.0,
            "loss_rbox": 0.0,
            "loss_riou": 0.0,
        }
        window_n = 0
        t_ep = time.time()
        t_win = time.time()
        next_save_step = (
            ((skip_steps // cfg.train.save_every) + 1) * cfg.train.save_every
            if cfg.train.save_every > 0
            else 0
        )

        for step_idx, sample in enumerate(train_loader, start=skip_steps + 1):
            img_in = sample["image"]
            boxes_in = sample["boxes"]
            if cfg.data.augment:
                # Never horizontally flip GUI or OCR text screenshots (would mirror text!)
                src_tag = str(sample.get("source", "coco"))
                allow_flip = src_tag not in {"wave_ui", "funsd", "screenspot"}
                img_in, boxes_in = apply_grounding_augmentation(
                    img_in,
                    boxes_in,
                    sample["query"],
                    random.Random(cfg.train.seed + 777 + epoch * 200003 + step_idx),
                    allow_hflip=allow_flip,
                )
            p_tmpl = (
                sample_prompt_template(random.Random(cfg.train.seed + 999 + epoch * 100003 + step_idx))
                if cfg.model.prompt_diversity
                else None
            )
            feats = backbone.extract(
                img_in,
                sample["query"],
                enable_grad=(cfg.model.use_lora and stage1_grad),
                prompt_template=p_tmpl,
            )
            with torch.set_grad_enabled(stage1_grad):
                preds = head(
                    attn_map=feats.attn_map,
                    llm_vis=feats.llm_vis,
                    vit_pre=feats.vit_pre,
                    query_emb=feats.query_emb,
                    attn_stats=feats.attn_stats,
                    rgb=feats.rgb,
                    spatial_feats=feats.spatial_feats,
                )
            zero_t = preds["hm_logits"].new_tensor(0.0)
            if stage1_grad:
                losses = criterion(preds, boxes_in)
            else:
                losses = {
                    "loss": zero_t,
                    "loss_hm": zero_t,
                    "loss_wh": zero_t,
                    "loss_off": zero_t,
                    "loss_giou": zero_t,
                    "loss_pres": zero_t,
                }
            losses["loss_rbox"] = zero_t
            losses["loss_riou"] = zero_t

            if cfg.model.use_roi_refiner and roi_criterion is not None:
                with torch.no_grad():
                    p_boxes, p_scores = head.decode_stage1(
                        preds,
                        score_thresh=0.03,
                        top_k=32,
                        nms_iou_thresh=0.80,
                    )
                    if p_boxes.shape[0] < 4:
                        p_boxes, p_scores = head.decode_stage1(
                            preds,
                            score_thresh=0.0,
                            top_k=4,
                            nms_iou_thresh=0.80,
                        )
                    gt_dev = boxes_in.to(preds["hm_logits"].device)
                    j_boxes, j_scores = sample_jittered_gt_boxes(
                        gt_dev, num_per_gt=cfg.train.roi_jitter_per_gt
                    )
                    if j_boxes.shape[0] > 0:
                        prop_boxes = torch.cat([p_boxes, j_boxes], dim=0)
                        prop_scores = torch.cat([p_scores, j_scores], dim=0)
                    else:
                        prop_boxes, prop_scores = p_boxes, p_scores

                refined = head.refine_proposals(
                    preds,
                    prop_boxes,
                    prop_scores,
                    query_emb=feats.query_emb,
                    detach_stage1=cfg.train.freeze_stage1,
                )
                roi_losses = roi_criterion(prop_boxes, refined, gt_dev)
                losses["loss_rbox"] = roi_losses["loss_roi_box"]
                losses["loss_riou"] = roi_losses["loss_roi_iou"]
                if stage1_grad:
                    losses["loss"] = losses["loss"] + cfg.train.roi_loss_weight * roi_losses["loss_roi"]
                else:
                    losses["loss"] = roi_losses["loss_roi"]

            if losses["loss"].requires_grad:
                scaled_loss = losses["loss"] / float(cfg.train.grad_accum_steps)
                scaled_loss.backward()

            for k in running:
                running[k] += float(losses[k].item())
            window_n += 1

            is_update = (step_idx % cfg.train.grad_accum_steps == 0) or (step_idx == n_epoch_samples)
            if is_update:
                for pg in optimizer.param_groups:
                    pg["lr"] = get_lr(global_opt_step, total_opt_steps, pg["base_lr"], cfg.train.warmup_steps)
                torch.nn.utils.clip_grad_norm_(all_trainable_params, cfg.train.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if step_idx % cfg.train.log_every == 0 or step_idx == n_epoch_samples or (stop_state["requested"] and is_update):
                dt = max(time.time() - t_win, 1e-6)
                ips = window_n / dt
                lr_now = optimizer.param_groups[0]["lr"]
                global_sample = epoch * n_epoch_samples + step_idx
                srec = {
                    "epoch": epoch + 1,
                    "step": step_idx,
                    "global_sample": global_sample,
                    "loss": round(running["loss"] / window_n, 4),
                    "loss_hm": round(running["loss_hm"] / window_n, 4),
                    "loss_wh": round(running["loss_wh"] / window_n, 4),
                    "loss_off": round(running["loss_off"] / window_n, 4),
                    "loss_giou": round(running["loss_giou"] / window_n, 4),
                    "loss_pres": round(running["loss_pres"] / window_n, 4),
                    "loss_rbox": round(running["loss_rbox"] / window_n, 4),
                    "loss_riou": round(running["loss_riou"] / window_n, 4),
                    "lr": lr_now,
                    "ips": round(ips, 2),
                }
                step_logs.append(srec)
                with step_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(srec) + "\n")
                if len(step_logs) % 4 == 0 or (stop_state["requested"] and is_update):
                    save_training_curves(step_logs, history, out_dir / "training_curves.png")
                if cfg.train.freeze_stage1:
                    detail = f"rbox={srec['loss_rbox']:.3f}, riou={srec['loss_riou']:.3f}"
                elif cfg.model.use_roi_refiner:
                    detail = (
                        f"hm={srec['loss_hm']:.3f}, wh={srec['loss_wh']:.3f}, off={srec['loss_off']:.3f}, "
                        f"giou={srec['loss_giou']:.3f}, pres={srec['loss_pres']:.3f}, "
                        f"rbox={srec['loss_rbox']:.3f}, riou={srec['loss_riou']:.3f}"
                    )
                else:
                    detail = (
                        f"hm={srec['loss_hm']:.3f}, wh={srec['loss_wh']:.3f}, "
                        f"off={srec['loss_off']:.3f}, giou={srec['loss_giou']:.3f}, pres={srec['loss_pres']:.3f}"
                    )
                print(
                    f"Epoch {epoch+1}/{cfg.train.epochs} [{step_idx}/{n_epoch_samples}] "
                    f"loss={srec['loss']:.4f} ({detail}) "
                    f"lr={lr_now:.2e} | {ips:.2f} img/s | peakVRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )
                for k in running:
                    running[k] = 0.0
                window_n = 0
                t_win = time.time()

            if is_update and stop_state["requested"]:
                cur_gs = epoch * n_epoch_samples + step_idx
                ckpt_mid = build_ckpt(
                    ckpt_epoch=epoch if step_idx < n_epoch_samples else epoch + 1,
                    ckpt_resume_step=step_idx if step_idx < n_epoch_samples else 0,
                    ckpt_global_sample=cur_gs,
                    include_optimizer=True,
                )
                atomic_torch_save(ckpt_mid, out_dir / "last.pt")
                print(
                    f"[GracefulStop] Saved exact checkpoint to {out_dir / 'last.pt'} "
                    f"(epoch={epoch+1}, step={step_idx}/{n_epoch_samples}, opt_step={global_opt_step}). Exiting.",
                    flush=True,
                )
                stopped_early = True
                break

            if (
                cfg.train.save_every > 0
                and is_update
                and step_idx < n_epoch_samples
                and step_idx >= next_save_step
            ):
                cur_gs = epoch * n_epoch_samples + step_idx
                ckpt_mid = build_ckpt(
                    ckpt_epoch=epoch,
                    ckpt_resume_step=step_idx,
                    ckpt_global_sample=cur_gs,
                    include_optimizer=True,
                )
                atomic_torch_save(ckpt_mid, out_dir / "last.pt")
                print(
                    f"    -> [Checkpoint] Saved mid-epoch last.pt at Epoch {epoch+1} "
                    f"step {step_idx}/{n_epoch_samples} (opt_step={global_opt_step})",
                    flush=True,
                )
                while next_save_step <= step_idx:
                    next_save_step += cfg.train.save_every

        if stopped_early:
            break
        resume_step = 0

        train_sec = time.time() - t_ep
        vis_ep_dir = out_dir / f"vis_epoch_{epoch+1:02d}"
        val_metrics = evaluate(
            backbone=backbone,
            head=head,
            val_loader=val_loader,
            cfg=cfg,
            vis_dir=vis_ep_dir,
            vis_prefix="val",
        )
        ref_val_metrics: Dict[str, float] | None = None
        if ref_val_loader is not None:
            ref_val_metrics = evaluate(
                backbone=backbone,
                head=head,
                val_loader=ref_val_loader,
                cfg=cfg,
                vis_dir=vis_ep_dir,
                vis_prefix="ref",
                vis_limit=4,
            )
        gui_val_metrics: Dict[str, float] | None = None
        if gui_val_loader is not None:
            gui_val_metrics = evaluate(
                backbone=backbone,
                head=head,
                val_loader=gui_val_loader,
                cfg=cfg,
                vis_dir=vis_ep_dir,
                vis_prefix="gui",
                vis_limit=4,
            )
        funsd_val_metrics: Dict[str, float] | None = None
        if funsd_val_loader is not None:
            funsd_val_metrics = evaluate(
                backbone=backbone,
                head=head,
                val_loader=funsd_val_loader,
                cfg=cfg,
                vis_dir=vis_ep_dir,
                vis_prefix="funsd",
                vis_limit=4,
            )
        layer_imp = summarize_layer_importance(backbone, head)
        print(
            f"=== Epoch {epoch+1} Done ({train_sec:.1f}s) | "
            f"COCO AP50={val_metrics['AP50']:.4f} | AP75={val_metrics['AP75']:.4f} | "
            f"mAP50:95={val_metrics['mAP50_95']:.4f} | "
            f"P@50={val_metrics['prec50']:.3f} R@50={val_metrics['rec50']:.3f} | "
            f"negFP={val_metrics['neg_fp_rate']:.3f} ===",
            flush=True,
        )
        if ref_val_metrics is not None:
            print(
                f"    RefCOCO Val    | AP50={ref_val_metrics['AP50']:.4f} | AP75={ref_val_metrics['AP75']:.4f} | "
                f"mAP50:95={ref_val_metrics['mAP50_95']:.4f} | "
                f"P@50={ref_val_metrics['prec50']:.3f} R@50={ref_val_metrics['rec50']:.3f} | "
                f"negFP={ref_val_metrics['neg_fp_rate']:.3f}",
                flush=True,
            )
        if gui_val_metrics is not None:
            print(
                f"    ScreenSpot Val | AP50={gui_val_metrics['AP50']:.4f} | AP75={gui_val_metrics['AP75']:.4f} | "
                f"mAP50:95={gui_val_metrics['mAP50_95']:.4f} | "
                f"P@50={gui_val_metrics['prec50']:.3f} R@50={gui_val_metrics['rec50']:.3f}",
                flush=True,
            )
        if funsd_val_metrics is not None:
            print(
                f"    FUNSD OCR Val  | AP50={funsd_val_metrics['AP50']:.4f} | AP75={funsd_val_metrics['AP75']:.4f} | "
                f"mAP50:95={funsd_val_metrics['mAP50_95']:.4f} | "
                f"P@50={funsd_val_metrics['prec50']:.3f} R@50={funsd_val_metrics['rec50']:.3f} | "
                f"negFP={funsd_val_metrics['neg_fp_rate']:.3f}",
                flush=True,
            )
        print(f"    Learned layer importance: {layer_imp}", flush=True)

        ep_record: Dict[str, object] = {
            "epoch": epoch + 1,
            "train_sec": round(train_sec, 1),
            "val": val_metrics,
            "layer_importance": layer_imp,
        }
        if ref_val_metrics is not None:
            ep_record["ref_val"] = ref_val_metrics
        if gui_val_metrics is not None:
            ep_record["gui_val"] = gui_val_metrics
        if funsd_val_metrics is not None:
            ep_record["funsd_val"] = funsd_val_metrics
        history.append(ep_record)
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        save_training_curves(step_logs, history, out_dir / "training_curves.png")

        score_parts = [val_metrics["AP50"]]
        if ref_val_metrics is not None:
            score_parts.append(ref_val_metrics["AP50"])
        if gui_val_metrics is not None:
            score_parts.append(gui_val_metrics["AP50"])
        if funsd_val_metrics is not None:
            score_parts.append(funsd_val_metrics["AP50"])
        score_for_best = float(sum(score_parts) / len(score_parts))
        end_gs = (epoch + 1) * n_epoch_samples
        ckpt_base = build_ckpt(
            ckpt_epoch=epoch + 1,
            ckpt_resume_step=0,
            ckpt_global_sample=end_gs,
            val_metrics=val_metrics,
            ref_val_metrics=ref_val_metrics,
            best_score=max(best_ap50, score_for_best),
            include_optimizer=False,
        )
        if score_for_best > best_ap50:
            best_ap50 = score_for_best
            atomic_torch_save(ckpt_base, out_dir / "best.pt")
            print(f"    -> Saved new best head checkpoint (score={best_ap50:.4f})", flush=True)

        ckpt_last = dict(ckpt_base)
        ckpt_last["optimizer_state_dict"] = optimizer.state_dict()
        atomic_torch_save(ckpt_last, out_dir / "last.pt")

    backbone.remove_hooks()
    if stopped_early:
        print(f"[Paused] Saved resumable state to {out_dir / 'last.pt'}. Resume with --resume {out_dir / 'last.pt'}")
    else:
        print(f"[Done] Best AP50={best_ap50:.4f} | Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
