from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch


def save_grounding_visualization(
    image: Image.Image,
    query: str,
    raw_attn: torch.Tensor,
    pred_hm: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: Optional[torch.Tensor],
    out_path: str | Path,
) -> None:
    """Save 3-panel visualization:
      Panel 1: Original image + GT (green) & Predicted (red) boxes
      Panel 2: Raw mean Qwen3.5 text-to-image attention map overlaid on image
      Panel 3: Predicted CenterNet center heatmap overlaid on image
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_np = np.asarray(image.convert("RGB"))
    h, w = img_np.shape[:2]

    raw_np = raw_attn.detach().cpu().float().numpy()
    lo, hi = np.percentile(raw_np, [5, 98])
    raw_np = np.clip((raw_np - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    hm_np = torch.sigmoid(pred_hm.detach().cpu().float())[0, 0].numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Boxes
    axes[0].imshow(img_np)
    axes[0].set_title(f'Query: "{query}" (GT=green, Pred=red)', fontsize=11)
    if gt_boxes is not None and gt_boxes.numel() > 0:
        for b in gt_boxes.detach().cpu().numpy():
            x1, y1, x2, y2 = b[0] * w, b[1] * h, b[2] * w, b[3] * h
            axes[0].add_patch(
                patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="lime", facecolor="none")
            )
    if pred_boxes.numel() > 0:
        pboxes = pred_boxes.detach().cpu().numpy()
        pscores = pred_scores.detach().cpu().numpy()
        for b, sc in zip(pboxes, pscores):
            x1, y1, x2, y2 = b[0] * w, b[1] * h, b[2] * w, b[3] * h
            axes[0].add_patch(
                patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="red", facecolor="none")
            )
            axes[0].text(
                x1,
                max(0.0, y1 - 3),
                f"{sc:.2f}",
                color="white",
                fontsize=8,
                bbox=dict(facecolor="red", alpha=0.75, pad=1, edgecolor="none"),
            )
    axes[0].axis("off")

    # Panel 2: Raw Qwen3.5 Attention Map
    axes[1].imshow(img_np)
    axes[1].imshow(raw_np, cmap="jet", alpha=0.50, extent=(0, w, h, 0), interpolation="bilinear")
    axes[1].set_title("Qwen3.5 Raw Mean Attention (Stride 32)", fontsize=11)
    axes[1].axis("off")

    # Panel 3: CenterNet Predicted Heatmap
    axes[2].imshow(img_np)
    axes[2].imshow(hm_np, cmap="magma", alpha=0.55, vmin=0.0, vmax=1.0, extent=(0, w, h, 0), interpolation="bilinear")
    axes[2].set_title(f"CenterNet Heatmap (max={hm_np.max():.2f})", fontsize=11)
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def save_training_curves(
    step_logs: list[dict],
    epoch_history: list[dict],
    out_path: str | Path,
) -> None:
    """Save a 2x2 summary dashboard PNG (losses, AP metrics, P/R/negFP, Qwen3.5 layer importance)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Training losses vs step
    ax = axes[0, 0]
    if step_logs:
        xs = [r["global_sample"] for r in step_logs]
        ax.plot(xs, [r["loss"] for r in step_logs], label="total", linewidth=2, color="black")
        ax.plot(xs, [r["loss_hm"] for r in step_logs], label="hm", alpha=0.85)
        ax.plot(xs, [r["loss_giou"] for r in step_logs], label="giou", alpha=0.85)
        ax.plot(xs, [r["loss_wh"] for r in step_logs], label="wh", alpha=0.75)
        ax.plot(xs, [r["loss_off"] for r in step_logs], label="off", alpha=0.75)
        if "loss_pres" in step_logs[0]:
            ax.plot(xs, [r.get("loss_pres", 0.0) for r in step_logs], label="pres", alpha=0.80, linestyle="--")
        ax.legend(fontsize=8)
    ax.set_title("Training Loss (per window)")
    ax.set_xlabel("Samples seen")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)

    # 2. Validation AP curves
    ax = axes[0, 1]
    if epoch_history:
        eps = [r["epoch"] for r in epoch_history]
        ax.plot(eps, [r["val"]["AP50"] for r in epoch_history], "o-", label="COCO AP50", linewidth=2)
        ax.plot(eps, [r["val"]["AP75"] for r in epoch_history], "s-", label="COCO AP75", linewidth=2)
        ax.plot(eps, [r["val"]["mAP50_95"] for r in epoch_history], "^-", label="COCO mAP50:95", linewidth=2)
        if "ref_val" in epoch_history[0]:
            ax.plot(eps, [r["ref_val"]["AP50"] for r in epoch_history], "o--", label="RefCOCO AP50", linewidth=2)
            ax.plot(eps, [r["ref_val"]["AP75"] for r in epoch_history], "s--", label="RefCOCO AP75", linewidth=2)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=8)
    ax.set_title("Validation Grounding AP")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AP")
    ax.grid(alpha=0.3)

    # 3. Precision / Recall / Negative FP rate
    ax = axes[1, 0]
    if epoch_history:
        eps = [r["epoch"] for r in epoch_history]
        ax.plot(eps, [r["val"]["prec50"] for r in epoch_history], "o-", label="Prec@50", linewidth=2)
        ax.plot(eps, [r["val"]["rec50"] for r in epoch_history], "s-", label="Rec@50", linewidth=2)
        ax.plot(eps, [r["val"]["neg_fp_rate"] for r in epoch_history], "x--", label="Neg-Query FP", linewidth=2)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=9)
    ax.set_title("Operating-Point Precision / Recall / Neg-FP")
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)

    # 4. Learned Qwen3.5 full-attention layer importance
    ax = axes[1, 1]
    if epoch_history and "layer_importance" in epoch_history[-1]:
        imp = epoch_history[-1]["layer_importance"]
        labels = list(imp.keys())
        vals = [imp[k] for k in labels]
        bars = ax.bar(labels, vals, color="steelblue")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0.0, max(1.3, max(vals) + 0.15))
    ax.set_title("Learned Qwen3.5 Full-Attention Layer Weight")
    ax.set_xlabel("Full-Attention Layer")
    ax.set_ylabel("Mean Gate Weight")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
