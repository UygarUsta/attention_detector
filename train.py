from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from backbone import Qwen35BackboneExtractor
from config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from dataset import CocoGroundingDataset, identity_collate
from head import AttentionCenterNetHead
from losses import CenterNetGroundingLoss, decode_centernet
from metrics import GroundingEvaluator
from viz import save_grounding_visualization, save_training_curves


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
    p.add_argument("--neg-query-prob", type=float, default=0.25)
    p.add_argument("--neg-loss-norm", type=float, default=4.0)
    p.add_argument("--giou-weight", type=float, default=2.0)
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
    p.add_argument("--vis-samples", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-head", type=str, default=None, help="Initialize head (+ optional LoRA) weights from a checkpoint (.pt) with fresh optimizer")
    p.add_argument("--init-lora", action="store_true", help="When --init-head is set, also load lora_state_dict from that checkpoint")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume training state")
    return p.parse_args()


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
) -> Dict[str, float]:
    head.eval()
    backbone.set_lora_train(False)
    evaluator = GroundingEvaluator(eval_score_thresh=cfg.train.score_thresh)
    t0 = time.time()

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
        pred_boxes, pred_scores = decode_centernet(
            preds["hm_logits"],
            preds["wh"],
            preds["off"],
            score_thresh=0.05,  # Low threshold for full PR/AP curve; operating point evaluated at cfg.train.score_thresh
            top_k=cfg.train.top_k,
            nms_iou_thresh=cfg.train.nms_iou_thresh,
        )
        evaluator.add(
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            gt_boxes=sample["boxes"],
            is_negative=bool(sample.get("is_negative", False)),
        )

        if vis_dir is not None and idx < cfg.train.vis_samples:
            keep = pred_scores >= cfg.train.score_thresh
            safe_q = sample["query"].replace(" ", "_").replace("/", "_")
            save_grounding_visualization(
                image=sample["image"],
                query=sample["query"],
                raw_attn=feats.raw_attn_mean,
                pred_hm=preds["hm_logits"],
                pred_boxes=pred_boxes[keep],
                pred_scores=pred_scores[keep],
                gt_boxes=sample["boxes"],
                out_path=vis_dir / f"val_{idx:02d}_{safe_q}.png",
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
            neg_query_prob=args.neg_query_prob,
            holdout_categories=list(args.holdout_categories),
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
            log_every=args.log_every,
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
    ).to("cuda")

    head_params = [p for p in head.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in head_params)
    print(
        f"[Init] CenterNet Head ({cfg.model.feature_mode}, stride8={cfg.model.use_stride8}, "
        f"rgb_stem={head.use_rgb_stem}, spatial_adapter={head.spatial_adapter is not None}, "
        f"presence_gate={head.use_presence_gate}) "
        f"trainable params: {n_params/1e6:.2f}M (+ {n_lora/1e6:.2f}M LoRA = {(n_params+n_lora)/1e6:.2f}M total)"
    )

    criterion = CenterNetGroundingLoss(
        hm_weight=cfg.train.hm_weight,
        wh_weight=cfg.train.wh_weight,
        off_weight=cfg.train.off_weight,
        giou_weight=cfg.train.giou_weight,
        neg_loss_norm=cfg.train.neg_loss_norm,
    )
    param_groups = [{"params": head_params, "lr": cfg.train.lr, "base_lr": cfg.train.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": cfg.train.lora_lr, "base_lr": cfg.train.lora_lr})
    all_trainable_params = head_params + lora_params
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.train.weight_decay)

    start_epoch = 0
    best_ap50 = -1.0
    if args.init_head and args.resume:
        raise ValueError("Specify either --init-head or --resume, not both.")
    if args.init_head:
        init_ckpt = torch.load(args.init_head, map_location="cuda")
        missing, unexpected = head.load_state_dict(init_ckpt["head_state_dict"], strict=False)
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
        best_ap50 = float(ckpt.get("best_ap50", -1.0))
        print(f"[Init] Resumed from {args.resume} (epoch={start_epoch}, best_AP50={best_ap50:.4f})")

    train_ds = CocoGroundingDataset(
        ann_json=cfg.data.train_json,
        img_dir=cfg.data.train_img_dir,
        max_samples=cfg.data.max_train_samples,
        neg_query_prob=cfg.data.neg_query_prob,
        holdout_categories=cfg.data.holdout_categories,
        ignore_crowd=cfg.data.ignore_crowd,
        min_box_area=cfg.data.min_box_area,
        seed=cfg.train.seed,
        resample_each_epoch=cfg.data.resample_each_epoch,
    )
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
    print(
        f"[Data] Train pairs/epoch: {len(train_ds)} (pool={len(train_ds.all_samples)}, "
        f"resample={cfg.data.resample_each_epoch}) | Val pairs: {len(val_ds)}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=identity_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=identity_collate,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.train.grad_accum_steps))
    total_opt_steps = steps_per_epoch * cfg.train.epochs
    global_opt_step = start_epoch * steps_per_epoch

    history: List[Dict[str, object]] = []
    step_logs: List[Dict[str, float]] = []
    global_sample = start_epoch * len(train_loader)
    step_log_path = out_dir / "train_steps.jsonl"

    for epoch in range(start_epoch, cfg.train.epochs):
        train_ds.set_epoch(epoch)
        head.train()
        backbone.set_lora_train(True)
        optimizer.zero_grad(set_to_none=True)

        running = {"loss": 0.0, "loss_hm": 0.0, "loss_wh": 0.0, "loss_off": 0.0, "loss_giou": 0.0, "loss_pres": 0.0}
        window_n = 0
        t_ep = time.time()
        t_win = time.time()

        for step_idx, sample in enumerate(train_loader, start=1):
            feats = backbone.extract(sample["image"], sample["query"], enable_grad=cfg.model.use_lora)
            preds = head(
                attn_map=feats.attn_map,
                llm_vis=feats.llm_vis,
                vit_pre=feats.vit_pre,
                query_emb=feats.query_emb,
                attn_stats=feats.attn_stats,
                rgb=feats.rgb,
                spatial_feats=feats.spatial_feats,
            )
            losses = criterion(preds, sample["boxes"])
            scaled_loss = losses["loss"] / float(cfg.train.grad_accum_steps)
            scaled_loss.backward()

            for k in running:
                running[k] += float(losses[k].item())
            window_n += 1

            is_update = (step_idx % cfg.train.grad_accum_steps == 0) or (step_idx == len(train_loader))
            if is_update:
                for pg in optimizer.param_groups:
                    pg["lr"] = get_lr(global_opt_step, total_opt_steps, pg["base_lr"], cfg.train.warmup_steps)
                torch.nn.utils.clip_grad_norm_(all_trainable_params, cfg.train.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if step_idx % cfg.train.log_every == 0 or step_idx == len(train_loader):
                dt = max(time.time() - t_win, 1e-6)
                ips = window_n / dt
                lr_now = optimizer.param_groups[0]["lr"]
                global_sample += window_n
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
                    "lr": lr_now,
                    "ips": round(ips, 2),
                }
                step_logs.append(srec)
                with step_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(srec) + "\n")
                if len(step_logs) % 4 == 0:
                    save_training_curves(step_logs, history, out_dir / "training_curves.png")
                print(
                    f"Epoch {epoch+1}/{cfg.train.epochs} [{step_idx}/{len(train_loader)}] "
                    f"loss={srec['loss']:.4f} "
                    f"(hm={srec['loss_hm']:.3f}, wh={srec['loss_wh']:.3f}, "
                    f"off={srec['loss_off']:.3f}, giou={srec['loss_giou']:.3f}, pres={srec['loss_pres']:.3f}) "
                    f"lr={lr_now:.2e} | {ips:.2f} img/s | peakVRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )
                for k in running:
                    running[k] = 0.0
                window_n = 0
                t_win = time.time()

        train_sec = time.time() - t_ep
        val_metrics = evaluate(
            backbone=backbone,
            head=head,
            val_loader=val_loader,
            cfg=cfg,
            vis_dir=out_dir / f"vis_epoch_{epoch+1:02d}",
        )
        layer_imp = summarize_layer_importance(backbone, head)
        print(
            f"=== Epoch {epoch+1} Done ({train_sec:.1f}s) | "
            f"AP50={val_metrics['AP50']:.4f} | AP75={val_metrics['AP75']:.4f} | "
            f"mAP50:95={val_metrics['mAP50_95']:.4f} | "
            f"P@50={val_metrics['prec50']:.3f} R@50={val_metrics['rec50']:.3f} | "
            f"negFP={val_metrics['neg_fp_rate']:.3f} ===",
            flush=True,
        )
        print(f"    Learned layer importance: {layer_imp}", flush=True)

        ep_record = {
            "epoch": epoch + 1,
            "train_sec": round(train_sec, 1),
            "val": val_metrics,
            "layer_importance": layer_imp,
        }
        history.append(ep_record)
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        save_training_curves(step_logs, history, out_dir / "training_curves.png")

        # Save lightweight head (+ optional LoRA) checkpoint; frozen Qwen base weights stay on HF cache
        ckpt_base = {
            "epoch": epoch + 1,
            "head_state_dict": head.state_dict(),
            "model_config": asdict(cfg.model),
            "attn_layers": backbone.attn_layers,
            "attn_channels": backbone.attn_channels,
            "llm_dim": backbone.llm_dim,
            "vit_dim": backbone.vit_dim,
            "spatial_channels": backbone.spatial_channels,
            "val_metrics": val_metrics,
            "best_ap50": max(best_ap50, val_metrics["AP50"]),
        }
        if cfg.model.use_lora:
            ckpt_base["lora_state_dict"] = backbone.lora_state_dict()
        if val_metrics["AP50"] > best_ap50:
            best_ap50 = val_metrics["AP50"]
            torch.save(ckpt_base, out_dir / "best.pt")
            print(f"    -> Saved new best head checkpoint (AP50={best_ap50:.4f})", flush=True)

        ckpt_last = dict(ckpt_base)
        ckpt_last["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(ckpt_last, out_dir / "last.pt")

    backbone.remove_hooks()
    print(f"[Done] Best AP50={best_ap50:.4f} | Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
