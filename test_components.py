from __future__ import annotations

import glob
import torch

from dataset import CocoGroundingDataset, MixedGroundingDataset, RefCocoGroundingDataset
from head import AttentionCenterNetHead
from losses import (
    CenterNetGroundingLoss,
    RoIRefinerLoss,
    build_centernet_targets,
    decode_centernet,
    sample_jittered_gt_boxes,
)
from metrics import GroundingEvaluator


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for mode in ("full", "attn_plus_vit", "attn_only"):
        for off_mode, box_radius in (("sigmoid", 0), ("wide", 1)):
            head = AttentionCenterNetHead(
                attn_channels=96,
                llm_dim=2048,
                vit_dim=1024,
                feature_mode=mode,
                use_stride8=True,
                spatial_channels=(96, 192, 384) if mode != "attn_only" else None,
                off_mode=off_mode,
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
            if off_mode == "wide":
                assert out["off"].min().item() > -1.0 and out["off"].max().item() < 2.0

            crit = CenterNetGroundingLoss(box_radius=box_radius, giou_weight=3.5)
            gt = torch.tensor([[0.10, 0.20, 0.40, 0.60], [0.55, 0.45, 0.90, 0.88]], device=device)
            loss_pos = crit(out, gt)
            loss_pos["loss"].backward()

            with torch.no_grad():
                loss_neg = crit(out, torch.zeros((0, 4), device=device))
                boxes, scores = decode_centernet(out["hm_logits"], out["wh"], out["off"], score_thresh=0.01)

            if off_mode == "wide":
                print(
                    f"[OK] mode={mode:13s} (wide+3x3) | params={n_params/1e6:.2f}M | "
                    f"pos_loss={loss_pos['loss'].item():.3f} | neg_loss={loss_neg['loss'].item():.3f} | "
                    f"decoded={boxes.shape[0]}"
                )

    # Verify exact 3x3 target count & closest-object non-collision
    t = build_centernet_targets(
        torch.tensor([[0.10, 0.20, 0.40, 0.60], [0.55, 0.45, 0.90, 0.88]]),
        grid_h=48,
        grid_w=64,
        device=torch.device("cpu"),
        box_radius=1,
    )
    assert t["gt_indices"].shape[0] == 18, f"Expected 2*9=18 non-overlapping 3x3 cells, got {t['gt_indices'].shape[0]}"
    assert t["gt_off"].min().item() >= -1.0 and t["gt_off"].max().item() <= 2.0
    print(f"[OK] 3x3 targets: cells={t['gt_indices'].shape[0]}, off_range=[{t['gt_off'].min():.2f}, {t['gt_off'].max():.2f}]")

    # Verify v6 Stage-2 RoIAlign Box + IoU Refiner (zero-init parity + freeze-stage1 grad flow + neg query)
    head_r = AttentionCenterNetHead(
        attn_channels=96,
        llm_dim=2048,
        vit_dim=1024,
        feature_mode="full",
        use_stride8=True,
        spatial_channels=(96, 192, 384),
        off_mode="wide",
        use_roi_refiner=True,
    ).to(device)
    head_r.set_stage1_frozen(True)
    head_r.set_train_mode(stage1_frozen=True)
    roi_params = [p for p in head_r.parameters() if p.requires_grad]
    n_roi = sum(p.numel() for p in roi_params)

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
    with torch.no_grad():
        out_r = head_r(attn, llm, vit, q, attn_stats=attn_stats, rgb=rgb, spatial_feats=spatial_feats)
    gt = torch.tensor([[0.10, 0.20, 0.40, 0.60], [0.55, 0.45, 0.90, 0.88]], device=device)
    j_boxes, j_scores = sample_jittered_gt_boxes(gt, num_per_gt=3)
    assert j_boxes.shape[0] > 0

    ref_out = head_r.refine_proposals(out_r, j_boxes, j_scores, query_emb=q, detach_stage1=True)
    # Zero-init delta_head -> Step-0 refined boxes must match input proposals identically
    max_diff = (ref_out["refined_boxes"] - j_boxes).abs().max().item()
    assert max_diff < 1e-4, f"Expected zero-init exact parity, got max_diff={max_diff}"

    roi_crit = RoIRefinerLoss()
    rloss_pos = roi_crit(j_boxes, ref_out, gt)
    rloss_pos["loss_roi"].backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in roi_params)
    assert has_grad, "RoIBoxRefiner received zero gradient!"

    with torch.no_grad():
        rloss_neg = roi_crit(j_boxes, ref_out, torch.zeros((0, 4), device=device))
        r_boxes, r_scores = head_r.decode_and_refine(out_r, query_emb=q, score_thresh=0.01)
    print(
        f"[OK] v6 RoIBoxRefiner | trainable={n_roi/1e6:.2f}M (stage1 frozen) | "
        f"zero_init_diff={max_diff:.6f} | pos_roi_loss={rloss_pos['loss_roi'].item():.3f} "
        f"(box={rloss_pos['loss_roi_box'].item():.3f}, iou={rloss_pos['loss_roi_iou'].item():.3f}) | "
        f"neg_roi_loss={rloss_neg['loss_roi'].item():.3f} | decoded={r_boxes.shape[0]}"
    )

    # Evaluator sanity check
    ev = GroundingEvaluator(eval_score_thresh=0.25)
    gt_b = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.8, 0.9]])
    ev.add(gt_b, torch.tensor([0.9, 0.8]), gt_b, is_negative=False)
    ev.add(torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0, 4)), is_negative=True)
    summary = ev.summarize()
    assert abs(summary["AP50"] - 1.0) < 1e-6 and abs(summary["mAP50_95"] - 1.0) < 1e-6, summary
    print(f"[OK] evaluator sanity: AP50={summary['AP50']:.2f}, mAP50_95={summary['mAP50_95']:.2f}")

    # Mixed COCO + RefCOCO/+/g dataset & leak-free verification
    ref_train_files = sorted(glob.glob("/mnt/d/Datasets/refcoco_annotations/*/data/train-*.parquet"))
    ref_val_files = sorted(glob.glob("/mnt/d/Datasets/refcoco_annotations/*/data/validation-*.parquet"))
    if ref_train_files and ref_val_files:
        ref_val = RefCocoGroundingDataset(
            parquet_files=ref_val_files,
            img_dirs=["/mnt/d/Datasets/coco_mini_train/train_images", "/mnt/d/Datasets/coco_mini_train/val_images"],
            max_samples=300,
            random_caption=False,
        )
        coco_tr = CocoGroundingDataset(
            "/mnt/d/Datasets/coco_instances_minitrain2017.json",
            "/mnt/d/Datasets/coco_mini_train/train_images",
            max_samples=4400,
            neg_query_prob=0.20,
            exclude_image_ids=ref_val.image_ids,
            resample_each_epoch=True,
        )
        ref_tr = RefCocoGroundingDataset(
            parquet_files=ref_train_files,
            img_dirs=["/mnt/d/Datasets/coco_mini_train/train_images", "/mnt/d/Datasets/coco_mini_train/val_images"],
            max_samples=3600,
            neg_query_prob=0.10,
            exclude_image_ids=ref_val.image_ids,
            resample_each_epoch=True,
            random_caption=True,
        )
        # Assert zero image_id leakage between train pools and RefCOCO val
        coco_tr_ids = set(coco_tr.images.keys())
        assert coco_tr_ids.isdisjoint(ref_val.image_ids), "Leakage in COCO train!"
        assert ref_tr.image_ids.isdisjoint(ref_val.image_ids), "Leakage in RefCOCO train!"

        mixed = MixedGroundingDataset(coco_tr, ref_tr, refcoco_mix_prob=0.45, epoch_samples=8000)
        ex_ref = ref_tr[0]
        ex_val = ref_val[0]
        print(
            f"[OK] Leak-free Mixed Dataset | COCO pool={len(coco_tr.all_samples)} | "
            f"RefCOCO/+/g train pool={len(ref_tr.all_samples)} ({len(ref_tr.image_ids)} imgs) | "
            f"RefCOCO/+/g val pool={len(ref_val.all_samples)} ({len(ref_val.image_ids)} imgs, eval={len(ref_val)}) | "
            f"mixed/epoch={len(mixed)}"
        )
        print(f"     Sample RefCOCO train query: {ex_ref['query']!r} | boxes={tuple(ex_ref['boxes'].shape)}")
        print(f"     Sample RefCOCO val   query: {ex_val['query']!r} | boxes={tuple(ex_val['boxes'].shape)}")


if __name__ == "__main__":
    main()
