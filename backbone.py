from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

if "HF_HOME" not in os.environ and Path("/mnt/d/huggingface_cache/hub").exists():
    os.environ["HF_HOME"] = "/mnt/d/huggingface_cache"

import numpy as np
from PIL import Image
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


class LoRALinear(nn.Module):
    """Lightweight LoRA adapter wrapping a frozen nn.Linear layer.

    Base weights remain frozen (bf16); LoRA A/B weights are trained in float32 for
    numerical stability and cast cleanly to match the activation dtype on forward.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.enabled: bool = True

        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(self.drop(x).float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


@dataclass
class ExtractedFeatures:
    attn_map: torch.Tensor                  # (1, C_attn, H_p, W_p) float32 sink-resistant log-zscore attention
    attn_stats: torch.Tensor                # (1, C_attn * 2) float32 pre-zscore [vis_mass, peak_contrast] per channel
    llm_vis: torch.Tensor                   # (1, D_llm, H_p, W_p) float32
    vit_pre: torch.Tensor                   # (1, D_vit, 2*H_p, 2*W_p) float32
    rgb: torch.Tensor                       # (1, 3, H_q, W_q) float32 ImageNet-normalized RGB aligned to Qwen grid
    query_emb: torch.Tensor                 # (1, D_llm) float32
    grid_hw: Tuple[int, int]                # (H_p, W_p) at stride 32
    raw_attn_mean: torch.Tensor             # (H_p, W_p) float32 average attention heatmap for visualization
    spatial_feats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None  # (s4, s8, s16) from timm backbone


class Qwen35BackboneExtractor(nn.Module):
    """Frozen (or selectively LoRA-adapted) Qwen3.5 VLM extractor capturing:
      1. Text-to-image attention maps & pre-zscore stats from full_attention layers (stride 32)
      2. LLM visual hidden states (stride 32) + pooled text query embedding
      3. Pre-merge Vision Encoder spatial features (stride 16)
      4. Pixel-aligned RGB tensor matching Qwen's exact resized image resolution
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        attn_layers: Optional[List[int]] = None,
        prompt_template: str = "Locate all {query} in the image.",
        min_pixels: int = 256 * 256,
        max_pixels: int = 768 * 768,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        use_lora: bool = False,
        lora_layers: Sequence[int] = (7, 11, 15, 19),
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        lora_targets: Sequence[str] = ("q_proj", "k_proj", "v_proj"),
        spatial_backbone: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.prompt_template = prompt_template
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.device_str = device
        self.use_lora = bool(use_lora)

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation="eager",
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Keep vision encoder on fast SDPA while LLM full_attention stays eager to expose attn_weights
        if hasattr(self.model.model, "visual") and hasattr(self.model.model.visual, "config"):
            self.model.model.visual.config._attn_implementation = "sdpa"

        text_cfg = self.model.config.text_config
        vis_cfg = self.model.config.vision_config
        all_full = [i for i, lt in enumerate(text_cfg.layer_types) if lt == "full_attention"]
        if attn_layers is None:
            self.attn_layers = all_full
        else:
            invalid = [i for i in attn_layers if i not in all_full]
            if invalid:
                raise ValueError(f"Requested layers {invalid} are not full_attention layers (available: {all_full})")
            self.attn_layers = list(attn_layers)

        self.num_heads: int = int(text_cfg.num_attention_heads)
        self.llm_dim: int = int(text_cfg.hidden_size)
        self.vit_dim: int = int(vis_cfg.hidden_size)
        self.patch_size: int = int(vis_cfg.patch_size)
        self.spatial_merge_size: int = int(vis_cfg.spatial_merge_size)
        self.image_token_id: int = int(self.model.config.image_token_id)

        # ImageNet normalization constants for aligned RGB tensor
        self.register_buffer(
            "_rgb_mean",
            torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_rgb_std",
            torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1),
            persistent=False,
        )

        # 2 views per (layer, head): query-phrase mean attention + assistant-trigger token attention
        self.attn_channels: int = len(self.attn_layers) * self.num_heads * 2

        # Optional frozen pretrained timm spatial backbone (e.g. convnext_tiny.dinov3_lvd1689m)
        # producing stride-4, stride-8, and stride-16 dense features aligned with `rgb`.
        self.spatial_backbone_name: Optional[str] = spatial_backbone
        self.spatial_channels: Optional[Tuple[int, int, int]] = None
        if spatial_backbone:
            sb = timm.create_model(
                spatial_backbone,
                pretrained=True,
                features_only=True,
                out_indices=(0, 1, 2),
            ).to(device).eval()
            for p in sb.parameters():
                p.requires_grad_(False)
            self.spatial_encoder: Optional[nn.Module] = sb
            ch = sb.feature_info.channels()
            self.spatial_channels = (int(ch[0]), int(ch[1]), int(ch[2]))
        else:
            self.spatial_encoder = None

        # Optionally inject lightweight LoRA into selected full_attention layers
        self.lora_modules: Dict[str, LoRALinear] = {}
        self.lora_layers: List[int] = []
        if self.use_lora:
            invalid_lora = [i for i in lora_layers if i not in all_full]
            if invalid_lora:
                raise ValueError(
                    f"Requested lora_layers {invalid_lora} are not full_attention layers (available: {all_full})"
                )
            self.lora_layers = sorted(set(int(i) for i in lora_layers))
            self._inject_lora(
                layers=self.lora_layers,
                targets=list(lora_targets),
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )

        self._attn_cache: Dict[int, torch.Tensor] = {}
        self._vit_pre_cache: Optional[torch.Tensor] = None
        self._capture_enabled: bool = True
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _inject_lora(
        self,
        layers: Sequence[int],
        targets: Sequence[str],
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        lm = self.model.model.language_model
        for idx in layers:
            attn_mod = lm.layers[idx].self_attn
            for tname in targets:
                if not hasattr(attn_mod, tname):
                    raise AttributeError(f"Layer {idx} self_attn has no attribute {tname!r}")
                base_lin = getattr(attn_mod, tname)
                if not isinstance(base_lin, nn.Linear):
                    raise TypeError(f"Expected nn.Linear at layer {idx}.{tname}, got {type(base_lin)}")
                wrapped = LoRALinear(base_lin, rank=rank, alpha=alpha, dropout=dropout)
                setattr(attn_mod, tname, wrapped)
                self.lora_modules[f"L{idx}.{tname}"] = wrapped

    def lora_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for mod in self.lora_modules.values():
            params.append(mod.lora_A)
            params.append(mod.lora_B)
        return params

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        state: Dict[str, torch.Tensor] = {}
        for key, mod in self.lora_modules.items():
            state[f"{key}.lora_A"] = mod.lora_A.detach().cpu()
            state[f"{key}.lora_B"] = mod.lora_B.detach().cpu()
        return state

    def load_lora_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for key, mod in self.lora_modules.items():
                mod.lora_A.copy_(state[f"{key}.lora_A"].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(state[f"{key}.lora_B"].to(mod.lora_B.device, dtype=mod.lora_B.dtype))

    def set_lora_train(self, training: bool) -> None:
        for mod in self.lora_modules.values():
            mod.train(training)

    def _register_hooks(self) -> None:
        lm = self.model.model.language_model
        for idx in self.attn_layers:
            def _make_hook(layer_idx: int):
                def _hook(module, inp, out):
                    if not self._capture_enabled:
                        return
                    # Keep autograd graph intact when LoRA is training so GIoU/Focal gradients
                    # flow directly into q_proj/k_proj attention scores.
                    if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                        aw = out[1]
                        self._attn_cache[layer_idx] = aw if torch.is_grad_enabled() else aw.detach()
                return _hook
            self._hooks.append(lm.layers[idx].self_attn.register_forward_hook(_make_hook(idx)))

        def _vis_hook(module, inp, out):
            if not self._capture_enabled:
                return
            # Vision encoder stays frozen; always detach pre-merge stride-16 features.
            self._vit_pre_cache = out.last_hidden_state.detach()

        self._hooks.append(self.model.model.visual.register_forward_hook(_vis_hook))

    @contextmanager
    def chat_mode(self, disable_lora: bool = True):
        """Temporarily silence grounding hooks, bypass LoRA, and use fast SDPA for classic LLM/VLM generation."""
        prev_capture = self._capture_enabled
        prev_lora_states = {k: m.enabled for k, m in self.lora_modules.items()}
        text_cfg = getattr(self.model.config, "text_config", None)
        prev_attn_impl = getattr(text_cfg, "_attn_implementation", None) if text_cfg is not None else None
        try:
            self._capture_enabled = False
            self._attn_cache.clear()
            self._vit_pre_cache = None
            if disable_lora:
                for m in self.lora_modules.values():
                    m.enabled = False
            if text_cfg is not None and prev_attn_impl is not None:
                text_cfg._attn_implementation = "sdpa"
            yield
        finally:
            self._capture_enabled = prev_capture
            for k, en in prev_lora_states.items():
                self.lora_modules[k].enabled = en
            if text_cfg is not None and prev_attn_impl is not None:
                text_cfg._attn_implementation = prev_attn_impl

    @torch.no_grad()
    def generate_chat(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        max_pixels: Optional[int] = None,
        enable_thinking: bool = False,
        disable_lora: bool = True,
    ) -> Dict[str, Any]:
        """Run classic Qwen3.5-2B VLM/LLM generation reusing the exact same loaded weights (zero extra VRAM)."""
        t0 = time.time()
        messages: List[Dict[str, Any]] = []
        image_attached = False

        for turn in (history or []):
            role = str(turn.get("role", "user"))
            text = str(turn.get("content", "")).strip()
            if not text or role not in {"user", "assistant", "system"}:
                continue
            if role == "user" and image is not None and not image_attached:
                messages.append(
                    {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
                )
                image_attached = True
            else:
                messages.append({"role": role, "content": [{"type": "text", "text": text}]})

        if image is not None and not image_attached:
            messages.append(
                {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
            )
        else:
            messages.append({"role": "user", "content": [{"type": "text", "text": prompt}]})

        try:
            chat_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            chat_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        if image is not None:
            longest_edge = int(max_pixels) if max_pixels is not None else self.max_pixels
            shortest_edge = min(self.min_pixels, longest_edge)
            inputs = self.processor(
                text=[chat_text],
                images=[image],
                return_tensors="pt",
                size={"shortest_edge": shortest_edge, "longest_edge": longest_edge},
            )
        else:
            inputs = self.processor(text=[chat_text], return_tensors="pt")

        inputs = {k: v.to(self.device_str) if torch.is_tensor(v) else v for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max(1, min(1024, int(max_new_tokens))),
            "do_sample": bool(temperature > 0.0),
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9

        with self.chat_mode(disable_lora=disable_lora):
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0, prompt_len:]
        reply = self.processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        dt_ms = round((time.time() - t0) * 1000.0, 1)
        n_tok = int(new_ids.numel())
        tps = round(n_tok / max(dt_ms / 1000.0, 1e-6), 1)
        return {
            "reply": reply,
            "tokens": n_tok,
            "latency_ms": dt_ms,
            "tokens_per_sec": tps,
            "lora_disabled": bool(disable_lora),
            "with_image": image is not None,
        }

    def channel_names(self) -> List[str]:
        names: List[str] = []
        for idx in self.attn_layers:
            for view in ("phrase", "trigger"):
                for h in range(self.num_heads):
                    names.append(f"L{idx}_H{h}_{view}")
        return names

    def _find_query_token_indices(
        self,
        input_ids: torch.Tensor,
        vis_end_pos: int,
        query: str,
        prompt_template: Optional[str] = None,
    ) -> torch.Tensor:
        """Locate the token positions corresponding to `{query}` after the visual tokens."""
        seq_len = input_ids.shape[0]
        tok = self.processor.tokenizer
        tmpl = prompt_template or self.prompt_template

        if "{query}" in tmpl:
            prefix, _ = tmpl.split("{query}", 1)
        else:
            prefix = ""

        full_prompt = tmpl.format(query=query)
        full_ids = tok.encode(full_prompt, add_special_tokens=False)
        prefix_ids = tok.encode(prefix, add_special_tokens=False) if prefix else []
        prefix_query_ids = tok.encode(prefix + query, add_special_tokens=False)

        tail = input_ids[vis_end_pos:].tolist()
        start_rel = -1
        if full_ids:
            for pos in range(len(tail) - len(full_ids) + 1):
                if tail[pos : pos + len(full_ids)] == full_ids:
                    start_rel = pos
                    break

        if start_rel >= 0:
            q_start = vis_end_pos + start_rel + len(prefix_ids)
            q_end = vis_end_pos + start_rel + len(prefix_query_ids)
            if q_end > q_start and q_end <= seq_len:
                return torch.arange(q_start, q_end, device=input_ids.device, dtype=torch.long)

        query_only = tok.encode(query, add_special_tokens=False)
        if query_only:
            for pos in range(len(tail) - len(query_only) + 1):
                if tail[pos : pos + len(query_only)] == query_only:
                    return torch.arange(
                        vis_end_pos + pos,
                        vis_end_pos + pos + len(query_only),
                        device=input_ids.device,
                        dtype=torch.long,
                    )

        fallback_start = min(vis_end_pos + 1, seq_len - 1)
        fallback_end = max(fallback_start + 1, seq_len - 1)
        return torch.arange(fallback_start, fallback_end, device=input_ids.device, dtype=torch.long)

    def extract(
        self,
        image: Image.Image,
        query: str,
        enable_grad: bool = False,
        prompt_template: Optional[str] = None,
        max_pixels: Optional[int] = None,
    ) -> ExtractedFeatures:
        """Run Qwen3.5 forward and return spatial attention maps, features, stats, and aligned RGB.

        When `enable_grad=True` (and `self.use_lora=True`), autograd is enabled from the first
        LoRA layer onward while Vision Encoder + earlier frozen layers automatically build no graph.
        """
        grad_active = bool(enable_grad and self.use_lora)
        self._attn_cache.clear()
        self._vit_pre_cache = None

        tmpl = prompt_template or self.prompt_template
        prompt_text = tmpl.format(query=query)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        longest_edge = int(max_pixels) if max_pixels is not None else self.max_pixels
        shortest_edge = min(self.min_pixels, longest_edge)
        inputs = self.processor(
            text=[chat_text],
            images=[image],
            return_tensors="pt",
            size={"shortest_edge": shortest_edge, "longest_edge": longest_edge},
        )
        inputs = {k: v.to(self.device_str) if torch.is_tensor(v) else v for k, v in inputs.items()}

        with torch.set_grad_enabled(grad_active):
            out = self.model.model(**inputs, use_cache=False)

            input_ids = inputs["input_ids"][0]
            grid_thw = inputs["image_grid_thw"][0].tolist()
            _, h_v, w_v = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
            m = self.spatial_merge_size
            hp, wp = h_v // m, w_v // m
            n_vis = hp * wp

            vis_indices = (input_ids == self.image_token_id).nonzero(as_tuple=False).squeeze(-1)
            if vis_indices.numel() != n_vis:
                raise RuntimeError(
                    f"Expected {n_vis} visual tokens from grid_thw={grid_thw}, found {vis_indices.numel()}"
                )
            vis_end_pos = int(vis_indices[-1].item()) + 1
            phrase_indices = self._find_query_token_indices(input_ids, vis_end_pos, query, prompt_template=tmpl)

            # 1. Extract sink-resistant log-zscore attention maps + pre-zscore stats
            attn_chunks: List[torch.Tensor] = []
            stat_chunks: List[torch.Tensor] = []
            raw_vis_maps: List[torch.Tensor] = []
            for idx in self.attn_layers:
                aw = self._attn_cache[idx]  # (1, num_heads, S, S)
                a_phrase = aw[0, :, phrase_indices, :][:, :, vis_indices].float().mean(dim=1)
                a_trigger = aw[0, :, -1, :][:, vis_indices].float()

                for view in (a_phrase, a_trigger):
                    vis_mass = view.sum(dim=-1)
                    v_log = torch.log(view.clamp(min=1e-7))
                    mean = v_log.mean(dim=-1, keepdim=True)
                    std = v_log.std(dim=-1, keepdim=True).clamp(min=1e-4)
                    peak_contrast = ((v_log.max(dim=-1).values - mean.squeeze(-1)) / 10.0).clamp(0.0, 2.0)
                    stat_chunks.append(torch.stack([vis_mass, peak_contrast], dim=-1).reshape(-1))

                    v_z = ((v_log - mean) / std).clamp(-4.0, 4.0)
                    attn_chunks.append(v_z.reshape(self.num_heads, hp, wp))
                    raw_vis_maps.append(v_z.detach().reshape(self.num_heads, hp, wp))

            attn_map = torch.cat(attn_chunks, dim=0).unsqueeze(0)
            attn_stats = torch.cat(stat_chunks, dim=0).unsqueeze(0)
            raw_attn_mean = torch.stack(raw_vis_maps, dim=0).mean(dim=(0, 1))

            # 2. LLM stride-32 visual hidden states & pooled query embedding
            last_h = out.last_hidden_state[0].float()
            llm_vis = last_h[vis_indices].reshape(hp, wp, self.llm_dim).permute(2, 0, 1).unsqueeze(0)
            q_phrase = last_h[phrase_indices].mean(dim=0)
            q_trigger = last_h[-1]
            query_emb = (0.5 * (q_phrase + q_trigger)).unsqueeze(0)

        # 3. Vision Encoder pre-merge stride-16 spatial features (always frozen/no_grad)
        assert self._vit_pre_cache is not None
        vit_pre = (
            self._vit_pre_cache.float()
            .reshape(hp, wp, m, m, self.vit_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(h_v, w_v, self.vit_dim)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )

        # 4. Pixel-aligned RGB tensor at Qwen's exact resized resolution (h_v * patch_size, w_v * patch_size)
        h_q, w_q = h_v * self.patch_size, w_v * self.patch_size
        rgb_pil = image.convert("RGB").resize((w_q, h_q), Image.Resampling.BILINEAR)
        rgb_np = torch.from_numpy(np.array(rgb_pil, copy=True)).to(self.device_str)
        rgb = rgb_np.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        rgb = (rgb - self._rgb_mean) / self._rgb_std

        # 5. Optional frozen pretrained spatial backbone (stride 4, 8, 16)
        spatial_feats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if self.spatial_encoder is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s4, s8, s16 = self.spatial_encoder(rgb)
            spatial_feats = (s4.float(), s8.float(), s16.float())

        self._attn_cache.clear()
        self._vit_pre_cache = None

        return ExtractedFeatures(
            attn_map=attn_map,
            attn_stats=attn_stats,
            llm_vis=llm_vis,
            vit_pre=vit_pre,
            rgb=rgb,
            query_emb=query_emb,
            grid_hw=(hp, wp),
            raw_attn_mean=raw_attn_mean,
            spatial_feats=spatial_feats,
        )

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
