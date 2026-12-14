from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, generalized_box_iou_loss, nms


def gaussian_radius(det_h: float, det_w: float, min_overlap: float = 0.7) -> float:
    """CornerNet / CenterNet adaptive Gaussian radius for a box of size (det_h, det_w) in grid units."""
    a1 = 1.0
    b1 = det_h + det_w
    c1 = det_w * det_h * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (det_h + det_w)
    c2 = (1.0 - min_overlap) * det_w * det_h
    sq2 = math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (det_h + det_w)
    c3 = (min_overlap - 1.0) * det_w * det_h
    sq3 = math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))
    r3 = (b3 + sq3) / (2.0 * a3)

    return max(0.0, min(r1, r2, r3))


def draw_gaussian(heatmap: torch.Tensor, cx: int, cy: int, radius: int) -> None:
    """In-place 2D Gaussian splat on heatmap (H, W) with max-merge."""
    h, w = heatmap.shape
    diameter = 2 * radius + 1
    sigma = max(diameter / 6.0, 0.5)

    ys = torch.arange(-radius, radius + 1, device=heatmap.device, dtype=heatmap.dtype)
    xs = torch.arange(-radius, radius + 1, device=heatmap.device, dtype=heatmap.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    g = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    g[g < 1e-4] = 0.0

    left = min(cx, radius)
    right = min(w - cx, radius + 1)
    top = min(cy, radius)
    bottom = min(h - cy, radius + 1)

    if left + right <= 0 or top + bottom <= 0:
        return

    masked_hm = heatmap[cy - top : cy + bottom, cx - left : cx + right]
    masked_g = g[radius - top : radius + bottom, radius - left : radius + right]
    torch.maximum(masked_hm, masked_g, out=masked_hm)


def build_centernet_targets(
    boxes_xyxy_norm: torch.Tensor,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    box_radius: int = 0,
) -> Dict[str, torch.Tensor]:
    """Build CenterNet ground-truth targets for a single image on a (grid_h, grid_w) grid.

    Args:
        boxes_xyxy_norm: (N, 4) normalized [x1, y1, x2, y2] in [0, 1].
        grid_h, grid_w: output heatmap grid height and width.
        box_radius: 0 -> supervise box regression only at exact center cell (cx_i, cy_i);
                    1 -> also supervise 3x3 Gaussian-weighted neighborhood cells (closest-object assigned).

    Returns dict with:
        hm: (1, grid_h, grid_w) target heatmap in [0, 1]
        gt_indices: (M, 2) integer (cy, cx) grid coords for positive regression cells
        gt_wh: (M, 2) normalized (w, h) in (0, 1]
        gt_off: (M, 2) offsets (dx, dy) from cell (cx, cy) to exact GT center (cx_f, cy_f)
        gt_boxes: (M, 4) normalized [x1, y1, x2, y2]
        gt_weights: (M,) regression sample weights (1.0 at center, 0.5 at 4-neighbors, 0.25 at diagonals)
    """
    hm = torch.zeros((1, grid_h, grid_w), dtype=torch.float32, device=device)

    if boxes_xyxy_norm.numel() == 0:
        return {
            "hm": hm,
            "gt_indices": torch.zeros((0, 2), dtype=torch.long, device=device),
            "gt_wh": torch.zeros((0, 2), dtype=torch.float32, device=device),
            "gt_off": torch.zeros((0, 2), dtype=torch.float32, device=device),
            "gt_boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            "gt_weights": torch.zeros((0,), dtype=torch.float32, device=device),
        }

    boxes = boxes_xyxy_norm.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    bw = (x2 - x1).clamp(min=1e-4)
    bh = (y2 - y1).clamp(min=1e-4)
    cx_norm = 0.5 * (x1 + x2)
    cy_norm = 0.5 * (y1 + y2)

    cx_f = (cx_norm * grid_w).clamp(0.0, grid_w - 1e-4)
    cy_f = (cy_norm * grid_h).clamp(0.0, grid_h - 1e-4)
    cx_i = cx_f.long().clamp(0, grid_w - 1)
    cy_i = cy_f.long().clamp(0, grid_h - 1)

    for k in range(boxes.shape[0]):
        det_w = float(bw[k].item() * grid_w)
        det_h = float(bh[k].item() * grid_h)
        r = max(1, int(round(gaussian_radius(det_h, det_w, min_overlap=0.7))))
        draw_gaussian(hm[0], int(cx_i[k].item()), int(cy_i[k].item()), r)

    if box_radius <= 0:
        dx = cx_f - cx_i.float()
        dy = cy_f - cy_i.float()
        return {
            "hm": hm,
            "gt_indices": torch.stack([cy_i, cx_i], dim=-1),
            "gt_wh": torch.stack([bw, bh], dim=-1),
            "gt_off": torch.stack([dx, dy], dim=-1),
            "gt_boxes": boxes,
            "gt_weights": torch.ones((boxes.shape[0],), dtype=torch.float32, device=device),
        }

    # Multi-positive 3x3 (or (2r+1)x(2r+1)) center neighborhood supervision with closest-object assignment
    cx_f_list = cx_f.tolist()
    cy_f_list = cy_f.tolist()
    cx_i_list = cx_i.tolist()
    cy_i_list = cy_i.tolist()
    bw_list = bw.tolist()
    bh_list = bh.tolist()
    n_obj = boxes.shape[0]

    idx_list: List[List[int]] = []
    wh_list: List[List[float]] = []
    off_list: List[List[float]] = []
    box_idx_list: List[int] = []
    w_list: List[float] = []

    for k in range(n_obj):
        det_w = bw_list[k] * grid_w
        det_h = bh_list[k] * grid_h
        # Keep 1x1 supervision for tiny <2-cell objects so dense small targets never blur together
        r_use = box_radius if min(det_w, det_h) >= 2.0 else 0
        cxi, cyi = cx_i_list[k], cy_i_list[k]
        cxf, cyf = cx_f_list[k], cy_f_list[k]

        for oy in range(-r_use, r_use + 1):
            ny = cyi + oy
            if ny < 0 or ny >= grid_h:
                continue
            for ox in range(-r_use, r_use + 1):
                nx = cxi + ox
                if nx < 0 or nx >= grid_w:
                    continue

                if (ox != 0 or oy != 0) and n_obj > 1:
                    # Skip neighbor cell if another object's center is strictly closer
                    px, py = nx + 0.5, ny + 0.5
                    d2_self = (px - cxf) ** 2 + (py - cyf) ** 2
                    closer_other = False
                    for j in range(n_obj):
                        if j == k:
                            continue
                        d2_other = (px - cx_f_list[j]) ** 2 + (py - cy_f_list[j]) ** 2
                        if d2_other < d2_self:
                            closer_other = True
                            break
                    if closer_other:
                        continue

                dx_c = max(-0.99, min(1.99, cxf - float(nx)))
                dy_c = max(-0.99, min(1.99, cyf - float(ny)))
                manhattan = abs(ox) + abs(oy)
                weight = 1.0 if manhattan == 0 else (0.5 if manhattan == 1 else 0.25)

                idx_list.append([ny, nx])
                wh_list.append([bw_list[k], bh_list[k]])
                off_list.append([dx_c, dy_c])
                box_idx_list.append(k)
                w_list.append(weight)

    return {
        "hm": hm,
        "gt_indices": torch.tensor(idx_list, dtype=torch.long, device=device),
        "gt_wh": torch.tensor(wh_list, dtype=torch.float32, device=device),
        "gt_off": torch.tensor(off_list, dtype=torch.float32, device=device),
        "gt_boxes": boxes[torch.tensor(box_idx_list, dtype=torch.long, device=device)],
        "gt_weights": torch.tensor(w_list, dtype=torch.float32, device=device),
    }


def centernet_focal_loss(
    pred_logits: torch.Tensor,
    target_hm: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    neg_loss_norm: float = 4.0,
) -> torch.Tensor:
    """Penalty-reduced focal loss from CornerNet / CenterNet.

    Operates directly on logits for numerical stability in mixed precision.
    Args:
        pred_logits: (B, 1, H, W)
        target_hm: (B, 1, H, W) in [0, 1]
    """
    pred = torch.sigmoid(pred_logits).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = target_hm.eq(1.0).float()
    neg_mask = target_hm.lt(1.0).float()
    neg_weights = torch.pow(1.0 - target_hm, beta)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, alpha) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, alpha) * neg_weights * neg_mask

    num_pos = pos_mask.sum()
    if num_pos > 0:
        return (pos_loss.sum() + neg_loss.sum()) / num_pos
    # Negative query (no objects present): divide by small fixed constant so false peaks get
    # crisp gradients comparable to positive samples instead of washing out with sqrt(H*W).
    return neg_loss.sum() / max(1.0, float(neg_loss_norm))


class CenterNetGroundingLoss(nn.Module):
    """Combined CenterNet Focal + WH L1 + Offset L1 + GIoU + auxiliary Presence BCE loss."""

    def __init__(
        self,
        hm_weight: float = 1.0,
        wh_weight: float = 2.0,
        off_weight: float = 1.0,
        giou_weight: float = 2.0,
        presence_weight: float = 0.5,
        neg_loss_norm: float = 4.0,
        box_radius: int = 0,
    ) -> None:
        super().__init__()
        self.hm_weight = hm_weight
        self.wh_weight = wh_weight
        self.off_weight = off_weight
        self.giou_weight = giou_weight
        self.presence_weight = presence_weight
        self.neg_loss_norm = neg_loss_norm
        self.box_radius = int(box_radius)

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        boxes_xyxy_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute loss for a single-image prediction dict (B=1)."""
        hm_logits = preds["hm_logits"].float()  # (1, 1, H, W)
        wh_pred = preds["wh"].float()           # (1, 2, H, W) normalized (w, h) in (0, 1)
        off_pred = preds["off"].float()         # (1, 2, H, W) offset (dx, dy)

        _, _, grid_h, grid_w = hm_logits.shape
        targets = build_centernet_targets(
            boxes_xyxy_norm, grid_h, grid_w, hm_logits.device, box_radius=self.box_radius
        )

        loss_hm = centernet_focal_loss(
            hm_logits,
            targets["hm"].unsqueeze(0),
            neg_loss_norm=self.neg_loss_norm,
        )

        gt_idx = targets["gt_indices"]  # (M, 2) -> (cy, cx)
        if gt_idx.shape[0] > 0:
            cy = gt_idx[:, 0]
            cx = gt_idx[:, 1]
            w = targets["gt_weights"]  # (M,)
            w_sum = w.sum().clamp(min=1e-6)

            pred_wh_pos = wh_pred[0, :, cy, cx].transpose(0, 1)    # (M, 2)
            pred_off_pos = off_pred[0, :, cy, cx].transpose(0, 1)  # (M, 2)

            loss_wh = (F.l1_loss(pred_wh_pos, targets["gt_wh"], reduction="none").mean(dim=-1) * w).sum() / w_sum
            loss_off = (F.l1_loss(pred_off_pos, targets["gt_off"], reduction="none").mean(dim=-1) * w).sum() / w_sum

            # Reconstruct normalized predicted xyxy boxes at positive cells for GIoU loss
            pred_cx = (cx.float() + pred_off_pos[:, 0]) / float(grid_w)
            pred_cy = (cy.float() + pred_off_pos[:, 1]) / float(grid_h)
            pred_w = pred_wh_pos[:, 0].clamp(min=1e-4)
            pred_h = pred_wh_pos[:, 1].clamp(min=1e-4)

            pred_boxes = torch.stack(
                [
                    (pred_cx - 0.5 * pred_w).clamp(0.0, 1.0),
                    (pred_cy - 0.5 * pred_h).clamp(0.0, 1.0),
                    (pred_cx + 0.5 * pred_w).clamp(0.0, 1.0),
                    (pred_cy + 0.5 * pred_h).clamp(0.0, 1.0),
                ],
                dim=-1,
            )
            pred_boxes_safe = torch.stack(
                [
                    torch.minimum(pred_boxes[:, 0], pred_boxes[:, 2] - 1e-4),
                    torch.minimum(pred_boxes[:, 1], pred_boxes[:, 3] - 1e-4),
                    torch.maximum(pred_boxes[:, 2], pred_boxes[:, 0] + 1e-4),
                    torch.maximum(pred_boxes[:, 3], pred_boxes[:, 1] + 1e-4),
                ],
                dim=-1,
            )
            giou_per = generalized_box_iou_loss(pred_boxes_safe, targets["gt_boxes"], reduction="none")
            loss_giou = (giou_per * w).sum() / w_sum
        else:
            zero = hm_logits.new_tensor(0.0)
            loss_wh = zero
            loss_off = zero
            loss_giou = zero

        if "presence_logit" in preds and self.presence_weight > 0.0:
            pres_target = hm_logits.new_full((1, 1), 1.0 if gt_idx.shape[0] > 0 else 0.0)
            loss_pres = F.binary_cross_entropy_with_logits(preds["presence_logit"].float(), pres_target)
        else:
            loss_pres = hm_logits.new_tensor(0.0)

        total = (
            self.hm_weight * loss_hm
            + self.wh_weight * loss_wh
            + self.off_weight * loss_off
            + self.giou_weight * loss_giou
            + self.presence_weight * loss_pres
        )
        return {
            "loss": total,
            "loss_hm": loss_hm.detach(),
            "loss_wh": loss_wh.detach(),
            "loss_off": loss_off.detach(),
            "loss_giou": loss_giou.detach(),
            "loss_pres": loss_pres.detach(),
        }


@torch.no_grad()
def decode_centernet(
    hm_logits: torch.Tensor,
    wh: torch.Tensor,
    off: torch.Tensor,
    score_thresh: float = 0.25,
    top_k: int = 100,
    nms_iou_thresh: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode multi-object bounding boxes from CenterNet outputs for a single image (B=1).

    Returns:
        boxes_xyxy_norm: (K, 4) normalized [x1, y1, x2, y2] in [0, 1]
        scores: (K,) confidence scores in [0, 1]
    """
    hm = torch.sigmoid(hm_logits.float())  # (1, 1, H, W)
    _, _, grid_h, grid_w = hm.shape

    # 3x3 local peak detection (CenterNet standard)
    hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    keep = (hmax == hm).float()
    peaks = (hm * keep)[0, 0]  # (H, W)

    flat = peaks.reshape(-1)
    k = min(top_k, flat.numel())
    scores, inds = torch.topk(flat, k)

    valid = scores >= score_thresh
    scores = scores[valid]
    inds = inds[valid]

    if scores.numel() == 0:
        empty_b = hm.new_zeros((0, 4))
        empty_s = hm.new_zeros((0,))
        return empty_b, empty_s

    cy = inds // grid_w
    cx = inds % grid_w

    pred_wh = wh[0, :, cy, cx].float().transpose(0, 1)    # (K, 2)
    pred_off = off[0, :, cy, cx].float().transpose(0, 1)  # (K, 2)

    cx_norm = (cx.float() + pred_off[:, 0]) / float(grid_w)
    cy_norm = (cy.float() + pred_off[:, 1]) / float(grid_h)
    bw = pred_wh[:, 0].clamp(1e-4, 1.0)
    bh = pred_wh[:, 1].clamp(1e-4, 1.0)

    boxes = torch.stack(
        [
            (cx_norm - 0.5 * bw).clamp(0.0, 1.0),
            (cy_norm - 0.5 * bh).clamp(0.0, 1.0),
            (cx_norm + 0.5 * bw).clamp(0.0, 1.0),
            (cy_norm + 0.5 * bh).clamp(0.0, 1.0),
        ],
        dim=-1,
    )

    if nms_iou_thresh is not None and 0.0 < nms_iou_thresh < 1.0 and boxes.shape[0] > 1:
        keep_idx = nms(boxes, scores, nms_iou_thresh)
        boxes = boxes[keep_idx]
        scores = scores[keep_idx]

    return boxes, scores


@torch.no_grad()
def sample_jittered_gt_boxes(
    gt_boxes: torch.Tensor,
    num_per_gt: int = 3,
    min_iou: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetically shifted/scaled proposals around GT boxes for Stage-2 RoI training.

    Teaches RoIBoxRefiner to recover from large off-center shifts (up to +-22% of box size)
    and loose/tight scale errors even when Stage-1 misses or is already close.
    """
    if gt_boxes.numel() == 0 or num_per_gt <= 0:
        return gt_boxes.new_zeros((0, 4)), gt_boxes.new_zeros((0,))

    device = gt_boxes.device
    gt = gt_boxes.float().clamp(0.0, 1.0)
    x1, y1, x2, y2 = gt.unbind(dim=-1)
    bw = (x2 - x1).clamp(min=1e-3)
    bh = (y2 - y1).clamp(min=1e-3)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    out_boxes: List[torch.Tensor] = []
    out_scores: List[torch.Tensor] = []
    n_gt = gt.shape[0]
    for _ in range(num_per_gt):
        dx = (torch.rand(n_gt, device=device) * 0.44 - 0.22) * bw
        dy = (torch.rand(n_gt, device=device) * 0.44 - 0.22) * bh
        sw = torch.rand(n_gt, device=device) * 0.55 + 0.75  # [0.75, 1.30]
        sh = torch.rand(n_gt, device=device) * 0.55 + 0.75  # [0.75, 1.30]

        ncx = cx + dx
        ncy = cy + dy
        nbw = (bw * sw).clamp(1e-3, 1.0)
        nbh = (bh * sh).clamp(1e-3, 1.0)

        px1 = (ncx - 0.5 * nbw).clamp(0.0, 1.0)
        py1 = (ncy - 0.5 * nbh).clamp(0.0, 1.0)
        px2 = (ncx + 0.5 * nbw).clamp(0.0, 1.0)
        py2 = (ncy + 0.5 * nbh).clamp(0.0, 1.0)
        px2 = torch.maximum(px2, (px1 + 1e-3).clamp(max=1.0))
        py2 = torch.maximum(py2, (py1 + 1e-3).clamp(max=1.0))
        px1 = torch.minimum(px1, (px2 - 1e-3).clamp(min=0.0))
        py1 = torch.minimum(py1, (py2 - 1e-3).clamp(min=0.0))

        cand = torch.stack([px1, py1, px2, py2], dim=-1)
        # Keep only valid proposals whose IoU with their source GT is >= min_iou
        ious = torch.diagonal(box_iou(cand, gt))
        keep = ious >= min_iou
        if keep.any():
            cand_k = cand[keep]
            # Realistic Stage-1 confidence score correlated loosely with IoU
            sc_k = (0.25 + 0.60 * torch.rand(cand_k.shape[0], device=device)).clamp(0.15, 0.90)
            out_boxes.append(cand_k)
            out_scores.append(sc_k)

    if not out_boxes:
        return gt.new_zeros((0, 4)), gt.new_zeros((0,))
    return torch.cat(out_boxes, dim=0), torch.cat(out_scores, dim=0)


class RoIRefinerLoss(nn.Module):
    """Loss for Stage-2 RoIBoxRefiner (single-pass v6 or progressive Cascade v7).

    In multi-iteration Cascade mode (`roi_iters >= 2`), each stage uses a progressively stricter
    positive IoU threshold (`0.35` -> `0.55` -> `0.65`) to force razor-sharp border snapping.
    """

    def __init__(
        self,
        pos_iou_thresh: float = 0.35,
        l1_weight: float = 2.0,
        giou_weight: float = 2.0,
        iou_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.pos_iou_thresh = float(pos_iou_thresh)
        self.l1_weight = float(l1_weight)
        self.giou_weight = float(giou_weight)
        self.iou_weight = float(iou_weight)

    def _stage_loss(
        self,
        in_boxes: torch.Tensor,
        refined_boxes: torch.Tensor,
        iou_logits: torch.Tensor,
        gt: torch.Tensor,
        pos_thresh: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = refined_boxes.new_tensor(0.0)
        if gt.shape[0] > 0:
            pre_iou_mat = box_iou(in_boxes.float(), gt)  # (N, G)
            best_pre_iou, best_gt_idx = pre_iou_mat.max(dim=1)
            pos_mask = best_pre_iou >= pos_thresh

            if pos_mask.any():
                pred_pos = refined_boxes[pos_mask]
                gt_pos = gt[best_gt_idx[pos_mask]]
                pred_pos_safe = torch.stack(
                    [
                        torch.minimum(pred_pos[:, 0], pred_pos[:, 2] - 1e-4),
                        torch.minimum(pred_pos[:, 1], pred_pos[:, 3] - 1e-4),
                        torch.maximum(pred_pos[:, 2], pred_pos[:, 0] + 1e-4),
                        torch.maximum(pred_pos[:, 3], pred_pos[:, 1] + 1e-4),
                    ],
                    dim=-1,
                )
                l1 = F.l1_loss(pred_pos_safe, gt_pos, reduction="mean")
                giou = generalized_box_iou_loss(pred_pos_safe, gt_pos, reduction="mean")
                loss_box = self.l1_weight * l1 + self.giou_weight * giou
            else:
                loss_box = zero

            # Calibrate IoU head against actual post-refinement IoU (detached) across all proposals
            with torch.no_grad():
                post_iou_mat = box_iou(refined_boxes.detach(), gt)
                target_iou = post_iou_mat.max(dim=1).values.clamp(0.0, 1.0)
        else:
            loss_box = zero
            target_iou = torch.zeros_like(iou_logits)

        loss_iou = F.binary_cross_entropy_with_logits(iou_logits, target_iou, reduction="mean")
        return loss_box, loss_iou

    def forward(
        self,
        proposals: torch.Tensor,
        refined: Dict[str, Any],
        gt_boxes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        refined_boxes = refined["refined_boxes"].float()
        device = refined_boxes.device
        zero = refined_boxes.new_tensor(0.0)

        if proposals.shape[0] == 0:
            return {"loss_roi": zero, "loss_roi_box": zero, "loss_roi_iou": zero}

        gt = gt_boxes.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        stages = refined.get("cascade_stages", None)
        if not stages:
            loss_box, loss_iou = self._stage_loss(
                proposals, refined_boxes, refined["iou_logits"].float(), gt, self.pos_iou_thresh
            )
            return {
                "loss_roi": loss_box + self.iou_weight * loss_iou,
                "loss_roi_box": loss_box.detach(),
                "loss_roi_iou": loss_iou.detach(),
            }

        # Multi-stage Cascade loss: progressive IoU thresholds (0.35 -> 0.55 -> 0.65)
        n_st = len(stages)
        total_box = zero
        total_iou = zero
        w_sum = 0.0
        for s_idx, st in enumerate(stages):
            thresh = self.pos_iou_thresh if s_idx == 0 else min(0.70, self.pos_iou_thresh + 0.20 * s_idx)
            sw = 1.0 if s_idx == n_st - 1 else 0.5
            sb, si = self._stage_loss(
                st["in_boxes"], st["refined_boxes"].float(), st["iou_logits"].float(), gt, thresh
            )
            total_box = total_box + sw * sb
            total_iou = total_iou + sw * si
            w_sum += sw

        loss_box = total_box / w_sum
        loss_iou = total_iou / w_sum
        return {
            "loss_roi": loss_box + self.iou_weight * loss_iou,
            "loss_roi_box": loss_box.detach(),
            "loss_roi_iou": loss_iou.detach(),
        }


def build_ltrb_targets(
    boxes_xyxy_norm: torch.Tensor,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    interior_frac: float = 0.50,
    max_radius: int = 3,
) -> Dict[str, torch.Tensor]:
    """Build FCOS-style 4-edge (l, t, r, b) targets with adaptive interior multi-positive assignment.

    Tiny objects / sub-parts (< 2 grid cells, e.g. distant headlights or logos) stay strict 1x1 so
    adjacent small parts never blur; larger objects receive adaptive interior supervision up to
    `(2*max_radius+1)x(2*max_radius+1)` weighted smoothly by distance to center.
    Overlapping cells are assigned to the smallest-area containing GT box (clean nested-object handling).
    """
    hm = torch.zeros((1, grid_h, grid_w), dtype=torch.float32, device=device)

    if boxes_xyxy_norm.numel() == 0:
        return {
            "hm": hm,
            "gt_indices": torch.zeros((0, 2), dtype=torch.long, device=device),
            "gt_ltrb": torch.zeros((0, 4), dtype=torch.float32, device=device),
            "gt_boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            "gt_weights": torch.zeros((0,), dtype=torch.float32, device=device),
        }

    boxes = boxes_xyxy_norm.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    bw = (x2 - x1).clamp(min=1e-4)
    bh = (y2 - y1).clamp(min=1e-4)
    cx_norm = 0.5 * (x1 + x2)
    cy_norm = 0.5 * (y1 + y2)

    cx_f = (cx_norm * grid_w).clamp(0.0, grid_w - 1e-4)
    cy_f = (cy_norm * grid_h).clamp(0.0, grid_h - 1e-4)
    cx_i = cx_f.long().clamp(0, grid_w - 1)
    cy_i = cy_f.long().clamp(0, grid_h - 1)

    for k in range(boxes.shape[0]):
        det_w = float(bw[k].item() * grid_w)
        det_h = float(bh[k].item() * grid_h)
        r = max(1, int(round(gaussian_radius(det_h, det_w, min_overlap=0.7))))
        draw_gaussian(hm[0], int(cx_i[k].item()), int(cy_i[k].item()), r)

    boxes_list = boxes.tolist()
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes_list]
    cx_i_list = cx_i.tolist()
    cy_i_list = cy_i.tolist()
    bw_list = bw.tolist()
    bh_list = bh.tolist()
    n_obj = boxes.shape[0]

    # Map (ny, nx) -> (area, k, l, t, r, b, weight) so overlapping interior cells pick smallest containing GT
    assigned: Dict[Tuple[int, int], Tuple[float, int, float, float, float, float, float]] = {}

    for k in range(n_obj):
        bx1, by1, bx2, by2 = boxes_list[k]
        det_w = bw_list[k] * grid_w
        det_h = bh_list[k] * grid_h
        cxi, cyi = cx_i_list[k], cy_i_list[k]

        if min(det_w, det_h) < 2.0 or max_radius <= 0:
            rx, ry = 0, 0
        else:
            rx = min(max_radius, max(1, int(round(0.5 * interior_frac * det_w))))
            ry = min(max_radius, max(1, int(round(0.5 * interior_frac * det_h))))

        for oy in range(-ry, ry + 1):
            ny = cyi + oy
            if ny < 0 or ny >= grid_h:
                continue
            py = (ny + 0.5) / float(grid_h)
            for ox in range(-rx, rx + 1):
                nx = cxi + ox
                if nx < 0 or nx >= grid_w:
                    continue
                px = (nx + 0.5) / float(grid_w)

                is_center = (ox == 0 and oy == 0)
                if not is_center:
                    if not (bx1 < px < bx2 and by1 < py < by2):
                        continue

                l_val = max(0.0, px - bx1)
                t_val = max(0.0, py - by1)
                r_val = max(0.0, bx2 - px)
                b_val = max(0.0, by2 - py)

                nx_d = (ox / float(max(1, rx))) if rx > 0 else 0.0
                ny_d = (oy / float(max(1, ry))) if ry > 0 else 0.0
                weight = 1.0 if is_center else math.exp(-0.5 * (nx_d * nx_d + ny_d * ny_d))

                key = (ny, nx)
                prev = assigned.get(key)
                if prev is None or areas[k] < prev[0]:
                    assigned[key] = (areas[k], k, l_val, t_val, r_val, b_val, weight)

    idx_list: List[List[int]] = []
    ltrb_list: List[List[float]] = []
    box_idx_list: List[int] = []
    w_list: List[float] = []
    for (ny, nx), (_, k, lv, tv, rv, bv, wt) in assigned.items():
        idx_list.append([ny, nx])
        ltrb_list.append([lv, tv, rv, bv])
        box_idx_list.append(k)
        w_list.append(wt)

    return {
        "hm": hm,
        "gt_indices": torch.tensor(idx_list, dtype=torch.long, device=device),
        "gt_ltrb": torch.tensor(ltrb_list, dtype=torch.float32, device=device),
        "gt_boxes": boxes[torch.tensor(box_idx_list, dtype=torch.long, device=device)],
        "gt_weights": torch.tensor(w_list, dtype=torch.float32, device=device),
    }


class LtrbGroundingLoss(nn.Module):
    """Stage-1 Focal + 4-edge LTRB L1 + GIoU + auxiliary Presence BCE loss (v7)."""

    def __init__(
        self,
        hm_weight: float = 1.0,
        ltrb_weight: float = 2.0,
        giou_weight: float = 3.5,
        presence_weight: float = 0.5,
        neg_loss_norm: float = 4.0,
        interior_frac: float = 0.50,
        max_radius: int = 3,
    ) -> None:
        super().__init__()
        self.hm_weight = float(hm_weight)
        self.ltrb_weight = float(ltrb_weight)
        self.giou_weight = float(giou_weight)
        self.presence_weight = float(presence_weight)
        self.neg_loss_norm = float(neg_loss_norm)
        self.interior_frac = float(interior_frac)
        self.max_radius = int(max_radius)

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        boxes_xyxy_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        hm_logits = preds["hm_logits"].float()  # (1, 1, H, W)
        ltrb_pred = preds["ltrb"].float()       # (1, 4, H, W) in (0, 1)

        _, _, grid_h, grid_w = hm_logits.shape
        targets = build_ltrb_targets(
            boxes_xyxy_norm,
            grid_h,
            grid_w,
            hm_logits.device,
            interior_frac=self.interior_frac,
            max_radius=self.max_radius,
        )

        loss_hm = centernet_focal_loss(
            hm_logits,
            targets["hm"].unsqueeze(0),
            neg_loss_norm=self.neg_loss_norm,
        )

        gt_idx = targets["gt_indices"]  # (M, 2) -> (cy, cx)
        zero = hm_logits.new_tensor(0.0)
        if gt_idx.shape[0] > 0:
            cy = gt_idx[:, 0]
            cx = gt_idx[:, 1]
            w = targets["gt_weights"]
            w_sum = w.sum().clamp(min=1e-6)

            pred_ltrb = ltrb_pred[0, :, cy, cx].transpose(0, 1)  # (M, 4)
            loss_ltrb = (F.l1_loss(pred_ltrb, targets["gt_ltrb"], reduction="none").mean(dim=-1) * w).sum() / w_sum

            px = (cx.float() + 0.5) / float(grid_w)
            py = (cy.float() + 0.5) / float(grid_h)
            x1 = (px - pred_ltrb[:, 0]).clamp(0.0, 1.0)
            y1 = (py - pred_ltrb[:, 1]).clamp(0.0, 1.0)
            x2 = (px + pred_ltrb[:, 2]).clamp(0.0, 1.0)
            y2 = (py + pred_ltrb[:, 3]).clamp(0.0, 1.0)
            pred_boxes_safe = torch.stack(
                [
                    torch.minimum(x1, x2 - 1e-4),
                    torch.minimum(y1, y2 - 1e-4),
                    torch.maximum(x2, x1 + 1e-4),
                    torch.maximum(y2, y1 + 1e-4),
                ],
                dim=-1,
            )
            giou_per = generalized_box_iou_loss(pred_boxes_safe, targets["gt_boxes"], reduction="none")
            loss_giou = (giou_per * w).sum() / w_sum
        else:
            loss_ltrb = zero
            loss_giou = zero

        if "presence_logit" in preds and self.presence_weight > 0.0:
            pres_target = hm_logits.new_full((1, 1), 1.0 if gt_idx.shape[0] > 0 else 0.0)
            loss_pres = F.binary_cross_entropy_with_logits(preds["presence_logit"].float(), pres_target)
        else:
            loss_pres = zero

        total = (
            self.hm_weight * loss_hm
            + self.ltrb_weight * loss_ltrb
            + self.giou_weight * loss_giou
            + self.presence_weight * loss_pres
        )
        return {
            "loss": total,
            "loss_hm": loss_hm.detach(),
            "loss_wh": loss_ltrb.detach(),  # logged in wh slot for unified training dashboard
            "loss_off": zero,
            "loss_giou": loss_giou.detach(),
            "loss_pres": loss_pres.detach(),
        }


@torch.no_grad()
def decode_ltrb(
    hm_logits: torch.Tensor,
    ltrb: torch.Tensor,
    score_thresh: float = 0.25,
    top_k: int = 100,
    nms_iou_thresh: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode multi-object bounding boxes from 4-edge LTRB predictions for a single image (B=1)."""
    hm = torch.sigmoid(hm_logits.float())  # (1, 1, H, W)
    _, _, grid_h, grid_w = hm.shape

    hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    keep = (hmax == hm).float()
    peaks = (hm * keep)[0, 0]  # (H, W)

    flat = peaks.reshape(-1)
    k = min(top_k, flat.numel())
    scores, inds = torch.topk(flat, k)

    valid = scores >= score_thresh
    scores = scores[valid]
    inds = inds[valid]

    if scores.numel() == 0:
        return hm.new_zeros((0, 4)), hm.new_zeros((0,))

    cy = inds // grid_w
    cx = inds % grid_w
    pred_ltrb = ltrb[0, :, cy, cx].float().transpose(0, 1)  # (K, 4)

    px = (cx.float() + 0.5) / float(grid_w)
    py = (cy.float() + 0.5) / float(grid_h)
    x1 = (px - pred_ltrb[:, 0]).clamp(0.0, 1.0)
    y1 = (py - pred_ltrb[:, 1]).clamp(0.0, 1.0)
    x2 = (px + pred_ltrb[:, 2]).clamp(0.0, 1.0)
    y2 = (py + pred_ltrb[:, 3]).clamp(0.0, 1.0)
    x2 = torch.maximum(x2, (x1 + 1e-4).clamp(max=1.0))
    y2 = torch.maximum(y2, (y1 + 1e-4).clamp(max=1.0))
    x1 = torch.minimum(x1, (x2 - 1e-4).clamp(min=0.0))
    y1 = torch.minimum(y1, (y2 - 1e-4).clamp(min=0.0))
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)

    if nms_iou_thresh is not None and 0.0 < nms_iou_thresh < 1.0 and boxes.shape[0] > 1:
        keep_idx = nms(boxes, scores, nms_iou_thresh)
        boxes = boxes[keep_idx]
        scores = scores[keep_idx]

    return boxes, scores
