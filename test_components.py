from __future__ import annotations

import torch

from dataset import CocoGroundingDataset
from head import AttentionCenterNetHead
from losses import CenterNetGroundingLoss, decode_centernet
from metrics import GroundingEvaluator


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for mode in ("full", "attn_plus_vit", "attn_only"):
        head = AttentionCenterNetHead(
            attn_channels=96,
            llm_dim=2048,
            vit_dim=1024,
            feature_mode=mode,
            use_stride8=True,
            spatial_channels=(96, 192, 384) if mode != "attn_only" else None,
        ).to(device)
        n_params = sum(p.numel() for p in head.parameters())
        attn = torch.randn(1, 96, 12, 16, device=device)
        attn_stats = torch.randn(1, 192, device=device)
        llm = torch.randn(1, 2048, 12, 16, device=device)
        vit = torch.randn(1, 1024, 24, 32, device=device)
        rgb = torch.randn(1, 3, 384, 512, device=device)
        spatial_feats = (
            torch.randn(1, 96, 96, 128, device=device),
            torch.randn(1, 192, 48, 64, device=device),
            torch.randn(1, 384, 24, 32, device=device),
        )
        q = torch.randn(1, 2048, device=device)

        out = head(attn, llm, vit, q, attn_stats=attn_stats, rgb=rgb, spatial_feats=spatial_feats)
        assert out["hm_logits"].shape == (1, 1, 48, 64), out["hm_logits"].shape
        assert out["wh"].shape == (1, 2, 48, 64)
        assert out["off"].shape == (1, 2, 48, 64)

        crit = CenterNetGroundingLoss()
        gt = torch.tensor([[0.10, 0.20, 0.40, 0.60], [0.55, 0.45, 0.90, 0.88]], device=device)
        loss_pos = crit(out, gt)
        loss_pos["loss"].backward()

        with torch.no_grad():
            loss_neg = crit(out, torch.zeros((0, 4), device=device))
            boxes, scores = decode_centernet(out["hm_logits"], out["wh"], out["off"], score_thresh=0.01)

        print(
            f"[OK] mode={mode:13s} | params={n_params/1e6:.2f}M | "
            f"pos_loss={loss_pos['loss'].item():.3f} | neg_loss={loss_neg['loss'].item():.3f} | "
            f"decoded={boxes.shape[0]}"
        )

    # Evaluator sanity check (perfect match -> AP50=1.0)
    ev = GroundingEvaluator(eval_score_thresh=0.25)
    gt_b = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.8, 0.9]])
    ev.add(gt_b, torch.tensor([0.9, 0.8]), gt_b, is_negative=False)
    ev.add(torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0, 4)), is_negative=True)
    summary = ev.summarize()
    assert abs(summary["AP50"] - 1.0) < 1e-6 and abs(summary["mAP50_95"] - 1.0) < 1e-6, summary
    print(f"[OK] evaluator sanity: {summary}")

    # Dataset check
    ds = CocoGroundingDataset(
        "/mnt/d/Datasets/coco_instances_val2017.json",
        "/mnt/d/Datasets/coco_mini_train/val_images",
        max_samples=50,
        neg_query_prob=0.2,
    )
    item = ds[0]
    print(
        f"[OK] dataset len={len(ds)} | sample0: query={item['query']!r}, "
        f"img={item['image'].size}, boxes={tuple(item['boxes'].shape)}, neg={item['is_negative']}"
    )


if __name__ == "__main__":
    main()
