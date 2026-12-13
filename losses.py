from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss, nms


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
