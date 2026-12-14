from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, roi_align


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 16,
    ) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FiLMResBlock(nn.Module):
    """Residual 2D Conv block optionally modulated by a text query embedding via FiLM."""

    def __init__(self, channels: int, query_dim: Optional[int] = None) -> None:
        super().__init__()
        self.conv1 = ConvGNAct(channels, channels, kernel_size=3)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(16, channels), channels),
        )
        self.act = nn.SiLU(inplace=True)
        if query_dim is not None:
            self.film = nn.Sequential(
                nn.Linear(query_dim, channels * 2),
                nn.SiLU(inplace=True),
                nn.Linear(channels * 2, channels * 2),
            )
            # Zero-init final FiLM projection so training starts as identity modulation
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        else:
            self.film = None

    def forward(self, x: torch.Tensor, query_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(x)
        h = self.conv2(h)
        if self.film is not None and query_emb is not None:
            gb = self.film(query_emb)  # (B, 2C)
            gamma, beta = gb.chunk(2, dim=-1)
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.act(x + h)


class RGBStride8Stem(nn.Module):
    """Lightweight RGB stem extracting stride-4 -> stride-8 edge/boundary features
    pixel-aligned with Qwen3.5's resized input image."""

    def __init__(self, out_ch: int = 128) -> None:
        super().__init__()
        self.s2 = ConvGNAct(3, 32, kernel_size=3, stride=2, groups=8)
        self.s4 = nn.Sequential(
            ConvGNAct(32, 64, kernel_size=3, stride=2, groups=8),
            ConvGNAct(64, 64, kernel_size=3, stride=1, groups=8),
        )
        self.s8 = nn.Sequential(
            ConvGNAct(64, out_ch, kernel_size=3, stride=2, groups=16),
            ConvGNAct(out_ch, out_ch, kernel_size=3, stride=1, groups=16),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x = self.s2(rgb)
        x = self.s4(x)
        x = self.s8(x)
        return x


class AttentionChannelSelector(nn.Module):
    """Learnable per-(layer, head, view) weighting + spatial projection for attention maps."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.channel_logits = nn.Parameter(torch.zeros(in_channels))
        self.proj = nn.Sequential(
            ConvGNAct(in_channels, out_channels, kernel_size=1),
            ConvGNAct(out_channels, out_channels, kernel_size=3),
        )
        self.prior_head = nn.Conv2d(out_channels, 1, kernel_size=1)
        nn.init.zeros_(self.prior_head.weight)
        nn.init.zeros_(self.prior_head.bias)

    def channel_weights(self) -> torch.Tensor:
        return torch.sigmoid(self.channel_logits) * 2.0

    def forward(self, attn_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.channel_weights()[None, :, None, None]
        weighted = attn_map * w
        feat = self.proj(weighted)
        prior = self.prior_head(feat)  # (B, 1, H_p, W_p)
        return feat, prior


class PresenceGate(nn.Module):
    """Predicts global object presence logit from pre-zscore attention stats + pooled P5 (+ query_emb).

    Applied via `F.logsigmoid(presence_logit)` onto `hm_logits`:
      - When object is present (logit >> 0): logsigmoid ~= 0 (zero suppression)
      - When object is absent  (logit << 0): logsigmoid << 0 (suppresses false peaks cleanly)
    """

    def __init__(self, attn_stat_dim: int, fpn_dim: int, query_dim: Optional[int] = None) -> None:
        super().__init__()
        in_dim = attn_stat_dim + fpn_dim * 2 + (query_dim or 0)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        # Initialize bias slightly positive (~0.73 prob) so positive training starts unobstructed
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, 1.0)

    def forward(
        self,
        p5: torch.Tensor,
        attn_stats: Optional[torch.Tensor],
        query_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        avg_p = F.adaptive_avg_pool2d(p5, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(p5, 1).flatten(1)
        parts = [avg_p, max_p]
        if attn_stats is not None:
            parts.append(attn_stats)
        if query_emb is not None:
            parts.append(query_emb)
        x = torch.cat(parts, dim=-1)
        return self.mlp(x)  # (B, 1)


class SpatialBackboneAdapter(nn.Module):
    """Zero-initialized residual adapter fusing frozen pretrained spatial features
    (stride-4, stride-8, stride-16 from e.g. DINOv3 ConvNeXt-Tiny) into P4 and P3.

    Zero-initializing the final 1x1 projections lets v4 initialize cleanly from a v3
    checkpoint without any Step-0 regression while immediately unlocking fine boundary cues.
    """

    def __init__(
        self,
        spatial_channels: Tuple[int, int, int],
        fpn_dim: int = 256,
        head_dim: int = 128,
    ) -> None:
        super().__init__()
        c4, c8, c16 = spatial_channels

        # Stride-16 -> P4 residual
        self.s16_proj = ConvGNAct(c16, fpn_dim, kernel_size=1)
        self.s16_out = nn.Conv2d(fpn_dim, fpn_dim, kernel_size=1)
        nn.init.zeros_(self.s16_out.weight)
        nn.init.zeros_(self.s16_out.bias)

        # Stride-4 (downsampled 2x with stride-2 conv preserving fine edges) + Stride-8 -> P3 residual
        self.s4_down = ConvGNAct(c4, head_dim // 2, kernel_size=3, stride=2, groups=8)
        self.s8_proj = ConvGNAct(c8, head_dim, kernel_size=1)
        self.s8_fuse = ConvGNAct(head_dim + head_dim // 2, head_dim, kernel_size=3)
        self.s8_out = nn.Conv2d(head_dim, head_dim, kernel_size=1)
        nn.init.zeros_(self.s8_out.weight)
        nn.init.zeros_(self.s8_out.bias)

    def forward_p4(self, s16: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        if s16.shape[-2:] != target_hw:
            s16 = F.interpolate(s16, size=target_hw, mode="bilinear", align_corners=False)
        return self.s16_out(self.s16_proj(s16))

    def forward_p3(
        self,
        s4: torch.Tensor,
        s8: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        f4 = self.s4_down(s4)
        if f4.shape[-2:] != target_hw:
            f4 = F.interpolate(f4, size=target_hw, mode="bilinear", align_corners=False)
        if s8.shape[-2:] != target_hw:
            s8 = F.interpolate(s8, size=target_hw, mode="bilinear", align_corners=False)
        f8 = self.s8_proj(s8)
        return self.s8_out(self.s8_fuse(torch.cat([f8, f4], dim=1)))


class RoIBoxRefiner(nn.Module):
    """Lightweight Stage-2 RoIAlign (7x7) Box & IoU Refiner on stride-4 DINOv3 + FPN P3 features.

    Supports single-pass (`roi_iters=1`, v6) or 2+ iteration Cascade refinement (`roi_iters=2`, v7):
      - Pass 1 crops `context_scale` (1.25x) context for coarse off-center recovery (+-50% delta).
      - Pass 2+ re-crops tighter (`1.12x`) border context for fine edge snapping (+-25% delta).
      - Zero-initialized box delta heads -> Step-0 boxes match Stage-1 identically.
      - IoU-aware quality head -> calibrates final confidence to actual refined box tightness.
    """

    def __init__(
        self,
        p3_dim: int = 128,
        s4_dim: Optional[int] = None,
        query_dim: Optional[int] = None,
        refine_dim: int = 128,
        roi_output_size: int = 7,
        context_scale: float = 1.25,
        score_alpha: float = 0.35,
        roi_iters: int = 1,
    ) -> None:
        super().__init__()
        self.s4_dim = s4_dim
        self.roi_output_size = int(roi_output_size)
        self.context_scale = float(context_scale)
        self.score_alpha = float(score_alpha)
        self.roi_iters = max(1, int(roi_iters))

        self.p3_proj = ConvGNAct(p3_dim, 96, kernel_size=1)
        fuse_in = 96 + 2  # p3_proj (96) + hm_prob (1) + attn_prior (1)
        if s4_dim is not None:
            self.s4_proj = ConvGNAct(s4_dim, 96, kernel_size=1)
            fuse_in += 96
        else:
            self.s4_proj = None

        self.p2_fuse = ConvGNAct(fuse_in, refine_dim, kernel_size=3)

        # Preserve 7x7 spatial layout so top/bottom/left/right cells correspond to the 4 edges
        self.roi_convs = nn.Sequential(
            ConvGNAct(refine_dim, refine_dim, kernel_size=3),
            ConvGNAct(refine_dim, refine_dim, kernel_size=3),
            ConvGNAct(refine_dim, 32, kernel_size=1, groups=8),
        )
        self.geom_proj = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(inplace=True),
        )
        flat_dim = 32 * self.roi_output_size * self.roi_output_size + 32
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        if query_dim is not None:
            self.query_film = nn.Sequential(
                nn.Linear(query_dim, 128),
                nn.SiLU(inplace=True),
                nn.Linear(128, 512),
            )
            nn.init.zeros_(self.query_film[-1].weight)
            nn.init.zeros_(self.query_film[-1].bias)
        else:
            self.query_film = None

        self.delta_head = nn.Linear(256, 4)
        # Zero-init so Step-0 refined boxes are bit-for-bit identical to Stage-1 boxes
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        self.iou_head = nn.Linear(256, 1)
        nn.init.zeros_(self.iou_head.weight)
        nn.init.zeros_(self.iou_head.bias)

        # Extra lightweight cascade refinement heads for iterations >= 2 (zero-init, v6-compatible)
        self.cascade_delta_heads = nn.ModuleList()
        self.cascade_iou_heads = nn.ModuleList()
        for _ in range(self.roi_iters - 1):
            dh = nn.Linear(256, 4)
            nn.init.zeros_(dh.weight)
            nn.init.zeros_(dh.bias)
            ih = nn.Linear(256, 1)
            nn.init.zeros_(ih.weight)
            nn.init.zeros_(ih.bias)
            self.cascade_delta_heads.append(dh)
            self.cascade_iou_heads.append(ih)

    def build_refine_map(
        self,
        p3_feat: torch.Tensor,
        hm_logits: torch.Tensor,
        attn_prior: torch.Tensor,
        spatial_s4: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if spatial_s4 is not None and self.s4_proj is not None:
            h4, w4 = spatial_s4.shape[-2:]
        else:
            h4, w4 = p3_feat.shape[-2] * 2, p3_feat.shape[-1] * 2

        p3_up = F.interpolate(self.p3_proj(p3_feat), size=(h4, w4), mode="bilinear", align_corners=False)
        hm_up = F.interpolate(torch.sigmoid(hm_logits.float()), size=(h4, w4), mode="bilinear", align_corners=False)
        pr_up = F.interpolate(attn_prior.float(), size=(h4, w4), mode="bilinear", align_corners=False)

        parts = [p3_up, hm_up, pr_up]
        if spatial_s4 is not None and self.s4_proj is not None:
            parts.insert(0, self.s4_proj(spatial_s4))
        return self.p2_fuse(torch.cat(parts, dim=1))

    def _refine_step(
        self,
        p2_map: torch.Tensor,
        boxes_xyxy_norm: torch.Tensor,
        stage1_scores: torch.Tensor,
        query_emb: Optional[torch.Tensor],
        stage_idx: int,
    ) -> Dict[str, torch.Tensor]:
        n = boxes_xyxy_norm.shape[0]
        _, _, h4, w4 = p2_map.shape
        boxes = boxes_xyxy_norm.float().clamp(0.0, 1.0)
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        bw = (x2 - x1).clamp(min=1e-3)
        bh = (y2 - y1).clamp(min=1e-3)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Pass 0 uses wider context (1.25x) for coarse snap; Pass 1+ zooms tighter (1.12x) for fine edge snapping
        ctx_scale = self.context_scale if stage_idx == 0 else min(self.context_scale, 1.12)
        delta_scale = 0.5 if stage_idx == 0 else 0.25

        half_w = 0.5 * bw * ctx_scale
        half_h = 0.5 * bh * ctx_scale
        rx1 = (cx - half_w).clamp(0.0, 1.0) * float(w4)
        ry1 = (cy - half_h).clamp(0.0, 1.0) * float(h4)
        rx2 = (cx + half_w).clamp(0.0, 1.0) * float(w4)
        ry2 = (cy + half_h).clamp(0.0, 1.0) * float(h4)
        rx2 = torch.maximum(rx2, rx1 + 1.0)
        ry2 = torch.maximum(ry2, ry1 + 1.0)

        batch_idx = torch.zeros((n, 1), dtype=p2_map.dtype, device=p2_map.device)
        rois = torch.cat([batch_idx, torch.stack([rx1, ry1, rx2, ry2], dim=-1).to(p2_map.dtype)], dim=-1)

        pooled = roi_align(
            p2_map,
            rois,
            output_size=(self.roi_output_size, self.roi_output_size),
            spatial_scale=1.0,
            sampling_ratio=2,
            aligned=True,
        )  # (N, C, S, S)

        spatial_vec = self.roi_convs(pooled).flatten(1)  # (N, 32*S*S)
        geom = torch.stack([cx, cy, bw, bh, stage1_scores.float().clamp(0.0, 1.0)], dim=-1)
        geom_vec = self.geom_proj(geom)

        vec = self.fc(torch.cat([spatial_vec, geom_vec], dim=-1))  # (N, 256)
        if self.query_film is not None and query_emb is not None:
            gb = self.query_film(query_emb.float())  # (1, 512)
            gamma, beta = gb.chunk(2, dim=-1)
            vec = vec * (1.0 + gamma) + beta

        d_head = self.delta_head if stage_idx == 0 else self.cascade_delta_heads[stage_idx - 1]
        i_head = self.iou_head if stage_idx == 0 else self.cascade_iou_heads[stage_idx - 1]

        deltas = delta_scale * torch.tanh(d_head(vec))  # (N, 4) -> (dx1, dy1, dx2, dy2)
        nx1 = (x1 + deltas[:, 0] * bw).clamp(0.0, 1.0)
        ny1 = (y1 + deltas[:, 1] * bh).clamp(0.0, 1.0)
        nx2 = (x2 + deltas[:, 2] * bw).clamp(0.0, 1.0)
        ny2 = (y2 + deltas[:, 3] * bh).clamp(0.0, 1.0)

        fx1 = torch.minimum(nx1, nx2)
        fx2 = torch.maximum(nx1, nx2)
        fy1 = torch.minimum(ny1, ny2)
        fy2 = torch.maximum(ny1, ny2)
        fx2 = torch.maximum(fx2, (fx1 + 1e-4).clamp(max=1.0))
        fy2 = torch.maximum(fy2, (fy1 + 1e-4).clamp(max=1.0))
        fx1 = torch.minimum(fx1, (fx2 - 1e-4).clamp(min=0.0))
        fy1 = torch.minimum(fy1, (fy2 - 1e-4).clamp(min=0.0))
        refined_boxes = torch.stack([fx1, fy1, fx2, fy2], dim=-1)

        iou_logits = i_head(vec).squeeze(-1)  # (N,)
        iou_pred = torch.sigmoid(iou_logits)
        s1 = stage1_scores.float().clamp(1e-6, 1.0)
        alpha = self.score_alpha
        refined_scores = (s1 ** (1.0 - alpha)) * (iou_pred.clamp(1e-6, 1.0) ** alpha)

        return {
            "in_boxes": boxes,
            "refined_boxes": refined_boxes,
            "iou_logits": iou_logits,
            "iou_pred": iou_pred,
            "refined_scores": refined_scores,
            "deltas": deltas,
        }

    def forward(
        self,
        p2_map: torch.Tensor,
        boxes_xyxy_norm: torch.Tensor,
        stage1_scores: torch.Tensor,
        query_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Refine N proposals for a single image (B=1), optionally across multiple Cascade iterations."""
        n = boxes_xyxy_norm.shape[0]
        if n == 0:
            empty_b = boxes_xyxy_norm.new_zeros((0, 4))
            empty_s = boxes_xyxy_norm.new_zeros((0,))
            return {
                "refined_boxes": empty_b,
                "iou_logits": empty_s,
                "iou_pred": empty_s,
                "refined_scores": empty_s,
                "deltas": empty_b,
                "cascade_stages": [],
            }

        stages: List[Dict[str, torch.Tensor]] = []
        cur_boxes = boxes_xyxy_norm
        for s_idx in range(self.roi_iters):
            st = self._refine_step(p2_map, cur_boxes, stage1_scores, query_emb, stage_idx=s_idx)
            stages.append(st)
            # Detach box coordinates between cascade iterations during training for clean per-stage stability
            cur_boxes = st["refined_boxes"].detach() if self.training else st["refined_boxes"]

        final = dict(stages[-1])
        final["cascade_stages"] = stages
        return final


class AttentionCenterNetHead(nn.Module):
    """Multi-object CenterNet + FPN grounding head driven by Qwen3.5 attention peaks & visual features.

    Supports 3 ablation modes:
      - "full": Attention maps + LLM visual hidden states (stride 32) + ViT pre-merge features (stride 16) + query FiLM
      - "attn_plus_vit": Attention maps (stride 32) + ViT pre-merge features (stride 16) + query FiLM
      - "attn_only": ONLY Qwen3.5 attention maps (pure attention-peak grounding baseline)

    Optional upgrades:
      - `use_rgb_stem`: fuses lightweight stride-8 RGB edge features into P3 (requires `use_stride8=True`)
      - `use_presence_gate`: uses pre-zscore attention stats + P5 + query_emb to suppress empty/negative queries
    """

    def __init__(
        self,
        attn_channels: int,
        llm_dim: int,
        vit_dim: int,
        feature_mode: str = "full",
        attn_proj_dim: int = 64,
        fpn_dim: int = 256,
        head_dim: int = 128,
        use_stride8: bool = True,
        use_rgb_stem: bool = True,
        use_presence_gate: bool = True,
        spatial_channels: Optional[Tuple[int, int, int]] = None,
        box_mode: str = "centernet",
        off_mode: str = "sigmoid",
        use_roi_refiner: bool = False,
        roi_output_size: int = 7,
        roi_context_scale: float = 1.25,
        roi_score_alpha: float = 0.35,
        roi_iters: int = 1,
    ) -> None:
        super().__init__()
        if feature_mode not in {"full", "attn_plus_vit", "attn_only"}:
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        if box_mode not in {"centernet", "ltrb"}:
            raise ValueError(f"Unknown box_mode: {box_mode}")
        if off_mode not in {"sigmoid", "wide"}:
            raise ValueError(f"Unknown off_mode: {off_mode}")

        self.feature_mode = feature_mode
        self.use_stride8 = use_stride8
        self.use_rgb_stem = bool(use_rgb_stem and use_stride8 and feature_mode != "attn_only")
        self.use_presence_gate = bool(use_presence_gate)
        self.spatial_channels = tuple(spatial_channels) if spatial_channels is not None else None
        self.box_mode = box_mode
        self.off_mode = off_mode
        self.use_roi_refiner = bool(use_roi_refiner)
        self.roi_iters = max(1, int(roi_iters))

        # 1. Attention selector & spatial encoder (stride 32)
        self.attn_selector = AttentionChannelSelector(attn_channels, attn_proj_dim)

        # 2. Stride-32 fusion (P5)
        if feature_mode == "full":
            self.llm_proj = ConvGNAct(llm_dim, fpn_dim - attn_proj_dim, kernel_size=1)
            p5_in = fpn_dim
        else:
            self.llm_proj = None
            p5_in = attn_proj_dim

        self.p5_fuse = ConvGNAct(p5_in, fpn_dim, kernel_size=3)
        q_dim = llm_dim if feature_mode != "attn_only" else None
        self.p5_block = FiLMResBlock(fpn_dim, query_dim=q_dim)

        # 3. Stride-16 FPN fusion (P4)
        if feature_mode in {"full", "attn_plus_vit"}:
            self.vit_proj = ConvGNAct(vit_dim, fpn_dim, kernel_size=1)
        else:
            self.vit_proj = None

        self.p4_block1 = FiLMResBlock(fpn_dim, query_dim=q_dim)
        self.p4_block2 = FiLMResBlock(fpn_dim, query_dim=q_dim)

        # 4. Stride-8 refinement (P3) + optional RGB edge stem
        if use_stride8:
            self.p3_up = ConvGNAct(fpn_dim, head_dim, kernel_size=3)
            self.rgb_stem = RGBStride8Stem(out_ch=head_dim) if self.use_rgb_stem else None
            self.p3_block = FiLMResBlock(head_dim, query_dim=q_dim)
            out_dim = head_dim
        else:
            self.p3_up = ConvGNAct(fpn_dim, head_dim, kernel_size=3)
            self.rgb_stem = None
            self.p3_block = None
            out_dim = head_dim

        # 4b. Optional pretrained spatial backbone adapter (DINOv3 stride 4/8/16)
        if self.spatial_channels is not None and feature_mode != "attn_only":
            self.spatial_adapter: Optional[SpatialBackboneAdapter] = SpatialBackboneAdapter(
                spatial_channels=self.spatial_channels,
                fpn_dim=fpn_dim,
                head_dim=head_dim,
            )
        else:
            self.spatial_adapter = None

        # 5. Optional global presence gate (using pre-zscore attention stats + P5 + query_emb)
        if self.use_presence_gate:
            self.presence_gate = PresenceGate(
                attn_stat_dim=attn_channels * 2,
                fpn_dim=fpn_dim,
                query_dim=q_dim,
            )
        else:
            self.presence_gate = None

        # 6. Dense Stage-1 prediction branches
        self.hm_head = nn.Sequential(
            ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
            nn.Conv2d(out_dim // 2, 1, kernel_size=1),
        )
        nn.init.constant_(self.hm_head[-1].bias, -2.19)

        if self.box_mode == "ltrb":
            # Independent 4-edge distance head (l, t, r, b) from any interior pixel (FCOS/YOLOv8 style, v7)
            self.ltrb_head: Optional[nn.Sequential] = nn.Sequential(
                ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
                nn.Conv2d(out_dim // 2, 4, kernel_size=1),
            )
            nn.init.constant_(self.ltrb_head[-1].bias, -2.0)
            self.wh_head: Optional[nn.Sequential] = None
            self.off_head: Optional[nn.Sequential] = None
        else:
            self.ltrb_head = None
            self.wh_head = nn.Sequential(
                ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
                nn.Conv2d(out_dim // 2, 2, kernel_size=1),
            )
            nn.init.constant_(self.wh_head[-1].bias, -1.5)

            self.off_head = nn.Sequential(
                ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
                nn.Conv2d(out_dim // 2, 2, kernel_size=1),
            )

        # 7. Optional Stage-2 RoIAlign (7x7) Box & IoU Refiner (v6-v7, supports Cascade roi_iters >= 2)
        if self.use_roi_refiner:
            s4_dim = self.spatial_channels[0] if self.spatial_channels is not None else None
            self.roi_refiner: Optional[RoIBoxRefiner] = RoIBoxRefiner(
                p3_dim=out_dim,
                s4_dim=s4_dim,
                query_dim=q_dim,
                refine_dim=head_dim,
                roi_output_size=roi_output_size,
                context_scale=roi_context_scale,
                score_alpha=roi_score_alpha,
                roi_iters=self.roi_iters,
            )
        else:
            self.roi_refiner = None

    def set_stage1_frozen(self, frozen: bool = True) -> None:
        """Freeze or unfreeze all Stage-1 CenterNet/FPN params while keeping roi_refiner trainable."""
        for name, param in self.named_parameters():
            if name.startswith("roi_refiner."):
                param.requires_grad = True
            else:
                param.requires_grad = not frozen

    def set_train_mode(self, stage1_frozen: bool = False) -> None:
        """Put trainable modules in train mode and frozen Stage-1 modules in eval mode."""
        if not stage1_frozen:
            self.train()
            return
        self.eval()
        if self.roi_refiner is not None:
            self.roi_refiner.train()

    def refine_proposals(
        self,
        preds: Dict[str, torch.Tensor],
        boxes_xyxy_norm: torch.Tensor,
        stage1_scores: torch.Tensor,
        query_emb: Optional[torch.Tensor] = None,
        detach_stage1: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run Stage-2 RoIAlign box & IoU refinement on candidate proposals."""
        assert self.roi_refiner is not None, "RoIBoxRefiner is not enabled on this head."
        p3_feat = preds["p3_feat"]
        hm_logits = preds["hm_logits"]
        attn_prior = preds["attn_prior"]
        spatial_s4 = preds.get("spatial_s4", None)
        q_cond = query_emb if self.feature_mode != "attn_only" else None
        if detach_stage1:
            p3_feat = p3_feat.detach()
            hm_logits = hm_logits.detach()
            attn_prior = attn_prior.detach()
            if spatial_s4 is not None:
                spatial_s4 = spatial_s4.detach()
            if q_cond is not None:
                q_cond = q_cond.detach()
        p2_map = self.roi_refiner.build_refine_map(
            p3_feat=p3_feat,
            hm_logits=hm_logits,
            attn_prior=attn_prior,
            spatial_s4=spatial_s4,
        )
        return self.roi_refiner(
            p2_map=p2_map,
            boxes_xyxy_norm=boxes_xyxy_norm,
            stage1_scores=stage1_scores,
            query_emb=q_cond,
        )

    @torch.no_grad()
    def decode_stage1(
        self,
        preds: Dict[str, torch.Tensor],
        score_thresh: float = 0.25,
        top_k: int = 100,
        nms_iou_thresh: float = 0.65,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode Stage-1 predictions for either CenterNet (wh+off) or FCOS-style (ltrb) heads."""
        from losses import decode_centernet, decode_ltrb

        if "ltrb" in preds:
            return decode_ltrb(
                preds["hm_logits"],
                preds["ltrb"],
                score_thresh=score_thresh,
                top_k=top_k,
                nms_iou_thresh=nms_iou_thresh,
            )
        return decode_centernet(
            preds["hm_logits"],
            preds["wh"],
            preds["off"],
            score_thresh=score_thresh,
            top_k=top_k,
            nms_iou_thresh=nms_iou_thresh,
        )

    @torch.no_grad()
    def decode_and_refine(
        self,
        preds: Dict[str, torch.Tensor],
        query_emb: Optional[torch.Tensor] = None,
        score_thresh: float = 0.25,
        top_k: int = 100,
        nms_iou_thresh: float = 0.65,
        roi_top_k: int = 48,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode Stage-1 peaks (CenterNet or LTRB) and optionally refine with Stage-2 Cascade RoIAlign."""
        if self.roi_refiner is None:
            return self.decode_stage1(
                preds,
                score_thresh=score_thresh,
                top_k=top_k,
                nms_iou_thresh=nms_iou_thresh,
            )

        # Stage 1: propose candidate boxes with loose pre-NMS threshold so close peaks compete after refinement
        pre_thresh = min(0.05, score_thresh)
        prop_boxes, prop_scores = self.decode_stage1(
            preds,
            score_thresh=pre_thresh,
            top_k=max(roi_top_k, top_k),
            nms_iou_thresh=0.85,
        )
        if prop_boxes.shape[0] > roi_top_k:
            prop_boxes = prop_boxes[:roi_top_k]
            prop_scores = prop_scores[:roi_top_k]
        if prop_boxes.shape[0] == 0:
            return prop_boxes, prop_scores

        ref = self.refine_proposals(preds, prop_boxes, prop_scores, query_emb=query_emb, detach_stage1=True)
        boxes = ref["refined_boxes"]
        scores = ref["refined_scores"]

        # Sort descending by calibrated score, apply final threshold & NMS
        order = torch.argsort(scores, descending=True)
        boxes = boxes[order]
        scores = scores[order]

        keep = scores >= score_thresh
        boxes = boxes[keep]
        scores = scores[keep]

        if nms_iou_thresh is not None and 0.0 < nms_iou_thresh < 1.0 and boxes.shape[0] > 1:
            keep_idx = nms(boxes, scores, nms_iou_thresh)
            boxes = boxes[keep_idx]
            scores = scores[keep_idx]
        if boxes.shape[0] > top_k:
            boxes = boxes[:top_k]
            scores = scores[:top_k]
        return boxes, scores

    def forward(
        self,
        attn_map: torch.Tensor,
        llm_vis: Optional[torch.Tensor] = None,
        vit_pre: Optional[torch.Tensor] = None,
        query_emb: Optional[torch.Tensor] = None,
        attn_stats: Optional[torch.Tensor] = None,
        rgb: Optional[torch.Tensor] = None,
        spatial_feats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        _, _, hp, wp = attn_map.shape
        attn_feat, attn_prior = self.attn_selector(attn_map)

        if self.feature_mode == "full":
            assert llm_vis is not None
            x = torch.cat([attn_feat, self.llm_proj(llm_vis)], dim=1)
        else:
            x = attn_feat

        q_cond = query_emb if self.feature_mode != "attn_only" else None
        p5 = self.p5_block(self.p5_fuse(x), q_cond)

        # Upsample to stride-16 (2*H_p, 2*W_p)
        h16, w16 = hp * 2, wp * 2
        p4 = F.interpolate(p5, size=(h16, w16), mode="bilinear", align_corners=False)
        if self.vit_proj is not None:
            assert vit_pre is not None
            if vit_pre.shape[-2:] != (h16, w16):
                vit_pre = F.interpolate(vit_pre, size=(h16, w16), mode="bilinear", align_corners=False)
            p4 = p4 + self.vit_proj(vit_pre)
        if self.spatial_adapter is not None and spatial_feats is not None:
            p4 = p4 + self.spatial_adapter.forward_p4(spatial_feats[2], (h16, w16))

        p4 = self.p4_block1(p4, q_cond)
        p4 = self.p4_block2(p4, q_cond)

        if self.use_stride8:
            h8, w8 = h16 * 2, w16 * 2
            feat = self.p3_up(F.interpolate(p4, size=(h8, w8), mode="bilinear", align_corners=False))
            if self.rgb_stem is not None and rgb is not None:
                rgb_feat = self.rgb_stem(rgb)
                if rgb_feat.shape[-2:] != (h8, w8):
                    rgb_feat = F.interpolate(rgb_feat, size=(h8, w8), mode="bilinear", align_corners=False)
                feat = feat + rgb_feat
            if self.spatial_adapter is not None and spatial_feats is not None:
                feat = feat + self.spatial_adapter.forward_p3(spatial_feats[0], spatial_feats[1], (h8, w8))
            feat = self.p3_block(feat, q_cond)
        else:
            feat = self.p3_up(p4)

        prior_up = F.interpolate(attn_prior, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        hm_logits = self.hm_head(feat) + prior_up

        presence_logit: Optional[torch.Tensor] = None
        if self.presence_gate is not None:
            presence_logit = self.presence_gate(p5, attn_stats, q_cond)  # (B, 1)
            # Log-odds presence suppression: ~0 when present, strongly negative when absent
            hm_logits = hm_logits + F.logsigmoid(presence_logit)[:, :, None, None]

        out: Dict[str, torch.Tensor] = {
            "hm_logits": hm_logits,
            "attn_prior": prior_up,
        }
        if self.box_mode == "ltrb":
            assert self.ltrb_head is not None
            out["ltrb"] = torch.sigmoid(self.ltrb_head(feat))
        else:
            assert self.wh_head is not None and self.off_head is not None
            wh = torch.sigmoid(self.wh_head(feat))
            off_raw = self.off_head(feat)
            if self.off_mode == "wide":
                # (-1, 2) range lets 3x3 neighbor cells point directly to the exact GT center
                off = 3.0 * torch.sigmoid(off_raw) - 1.0
            else:
                off = torch.sigmoid(off_raw)
            out["wh"] = wh
            out["off"] = off

        if presence_logit is not None:
            out["presence_logit"] = presence_logit
        if self.roi_refiner is not None:
            out["p3_feat"] = feat
            if spatial_feats is not None:
                out["spatial_s4"] = spatial_feats[0]
        return out
