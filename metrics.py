from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from torchvision.ops import box_iou


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO-style 101-point interpolated Average Precision."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in recall_thresholds:
        inds = np.where(mrec >= r)[0]
        ap += float(mpre[inds[0]]) if inds.size > 0 else 0.0
    return ap / 101.0


class GroundingEvaluator:
    """Computes AP@0.50, AP@0.75, mAP@[0.50:0.95], Precision/Recall@0.50, and false-positive rate on negative queries."""

    def __init__(self, eval_score_thresh: float = 0.25) -> None:
        self.eval_score_thresh = eval_score_thresh
        self.records: List[Dict[str, torch.Tensor | bool]] = []

    def add(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_boxes: torch.Tensor,
        is_negative: bool = False,
    ) -> None:
        self.records.append(
            {
                "pred_boxes": pred_boxes.detach().cpu().float(),
                "pred_scores": pred_scores.detach().cpu().float(),
                "gt_boxes": gt_boxes.detach().cpu().float(),
                "is_negative": is_negative,
            }
        )

    def _ap_at_iou(self, iou_thresh: float) -> Tuple[float, float, float]:
        all_scores: List[float] = []
        all_tp: List[int] = []
        total_gt = 0

        for rec in self.records:
            pboxes = rec["pred_boxes"]
            pscores = rec["pred_scores"]
            gboxes = rec["gt_boxes"]
            assert isinstance(pboxes, torch.Tensor) and isinstance(pscores, torch.Tensor) and isinstance(gboxes, torch.Tensor)
            total_gt += gboxes.shape[0]
            if pboxes.shape[0] == 0:
                continue

            order = torch.argsort(pscores, descending=True)
            pboxes = pboxes[order]
            pscores = pscores[order]

            matched = torch.zeros(gboxes.shape[0], dtype=torch.bool)
            if gboxes.shape[0] > 0:
                ious = box_iou(pboxes, gboxes)  # (P, G)
            else:
                ious = None

            for i in range(pboxes.shape[0]):
                all_scores.append(float(pscores[i].item()))
                if ious is None:
                    all_tp.append(0)
                    continue
                row = ious[i].clone()
                row[matched] = -1.0
                best_iou, best_j = row.max(dim=0)
                if float(best_iou.item()) >= iou_thresh:
                    matched[best_j] = True
                    all_tp.append(1)
                else:
                    all_tp.append(0)

        if total_gt == 0 or not all_scores:
            return 0.0, 0.0, 0.0

        scores_np = np.asarray(all_scores, dtype=np.float64)
        tp_np = np.asarray(all_tp, dtype=np.float64)
        order_np = np.argsort(-scores_np)
        scores_np = scores_np[order_np]
        tp_np = tp_np[order_np]

        tp_cum = np.cumsum(tp_np)
        fp_cum = np.cumsum(1.0 - tp_np)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        ap = compute_ap(recalls, precisions)

        # Operating-point precision / recall at eval_score_thresh
        keep = scores_np >= self.eval_score_thresh
        tp_op = float(tp_np[keep].sum())
        pred_op = int(keep.sum())
        prec_op = tp_op / max(pred_op, 1)
        rec_op = tp_op / float(total_gt)
        return ap, prec_op, rec_op

    def summarize(self) -> Dict[str, float]:
        iou_thresholds = [0.50 + 0.05 * k for k in range(10)]
        aps = {}
        prec50 = 0.0
        rec50 = 0.0
        for t in iou_thresholds:
            ap, p, r = self._ap_at_iou(t)
            aps[round(t, 2)] = ap
            if abs(t - 0.50) < 1e-6:
                prec50, rec50 = p, r

        neg_records = [r for r in self.records if r["is_negative"]]
        if neg_records:
            neg_fp_rate = sum(
                1 for r in neg_records if (r["pred_scores"] >= self.eval_score_thresh).any()
            ) / len(neg_records)
        else:
            neg_fp_rate = 0.0

        return {
            "mAP50_95": float(np.mean(list(aps.values()))),
            "AP50": float(aps[0.50]),
            "AP75": float(aps[0.75]),
            "prec50": float(prec50),
            "rec50": float(rec50),
            "neg_fp_rate": float(neg_fp_rate),
            "num_samples": float(len(self.records)),
        }
