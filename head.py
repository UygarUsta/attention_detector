from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        off_mode: str = "sigmoid",
    ) -> None:
        super().__init__()
        if feature_mode not in {"full", "attn_plus_vit", "attn_only"}:
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        if off_mode not in {"sigmoid", "wide"}:
            raise ValueError(f"Unknown off_mode: {off_mode}")

        self.feature_mode = feature_mode
        self.use_stride8 = use_stride8
        self.use_rgb_stem = bool(use_rgb_stem and use_stride8 and feature_mode != "attn_only")
        self.use_presence_gate = bool(use_presence_gate)
        self.spatial_channels = tuple(spatial_channels) if spatial_channels is not None else None
        self.off_mode = off_mode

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

        # 6. CenterNet prediction branches
        self.hm_head = nn.Sequential(
            ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
            nn.Conv2d(out_dim // 2, 1, kernel_size=1),
        )
        nn.init.constant_(self.hm_head[-1].bias, -2.19)

        self.wh_head = nn.Sequential(
            ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
            nn.Conv2d(out_dim // 2, 2, kernel_size=1),
        )
        nn.init.constant_(self.wh_head[-1].bias, -1.5)

        self.off_head = nn.Sequential(
            ConvGNAct(out_dim, out_dim // 2, kernel_size=3),
            nn.Conv2d(out_dim // 2, 2, kernel_size=1),
        )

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

        wh = torch.sigmoid(self.wh_head(feat))
        off_raw = self.off_head(feat)
        if self.off_mode == "wide":
            # (-1, 2) range lets 3x3 neighbor cells point directly to the exact GT center
            off = 3.0 * torch.sigmoid(off_raw) - 1.0
        else:
            off = torch.sigmoid(off_raw)

        out: Dict[str, torch.Tensor] = {
            "hm_logits": hm_logits,
            "wh": wh,
            "off": off,
            "attn_prior": prior_up,
        }
        if presence_logit is not None:
            out["presence_logit"] = presence_logit
        return out
