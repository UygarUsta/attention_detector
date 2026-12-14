from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import List, Optional


@dataclass
class ModelConfig:
    model_id: str = "Qwen/Qwen3.5-2B"
    # Which full_attention layer indices to extract attention maps from.
    # None -> automatically use all full_attention layers in the model (for Qwen3.5-2B: [3, 7, 11, 15, 19, 23]).
    attn_layers: Optional[List[int]] = None
    # Feature ablation mode:
    #   "full": attention maps + LLM visual hidden states + ViT pre-merge stride-16 features + query FiLM
    #   "attn_plus_vit": attention maps + ViT pre-merge stride-16 features + query FiLM
    #   "attn_only": ONLY attention maps (pure attention-peak baseline)
    feature_mode: str = "full"
    # Whether to upsample from stride-16 to stride-8 for final CenterNet grid
    use_stride8: bool = True
    # Fuse a lightweight RGB CNN stem (stride 8) aligned pixel-for-pixel with Qwen's resized image
    use_rgb_stem: bool = True
    # Optional frozen pretrained timm spatial backbone (e.g. "convnext_tiny.dinov3_lvd1689m")
    # extracting stride 4/8/16 boundary features aligned with Qwen's resized RGB input.
    spatial_backbone: Optional[str] = None
    # Use global presence gate (query_emb + pre-zscore attn stats + pooled P5) to suppress empty queries
    use_presence_gate: bool = True
    # Box parameterization mode:
    #   "centernet": (wh, off) center + size regression (v1-v6)
    #   "ltrb":      FCOS-style independent 4-edge distances (left, top, right, bottom) from interior pixels (v7)
    box_mode: str = "centernet"
    # Offset activation mode (used when box_mode == "centernet"):
    #   "sigmoid": (0, 1) classic single-cell center offset (v1-v4)
    #   "wide":    (-1, 2) widened offset supporting 3x3 multi-positive box regression (v5-v6)
    off_mode: str = "sigmoid"
    # Optional Stage-2 RoIAlign (7x7) Box + IoU Refiner on DINOv3 stride-4 + FPN P3 (v6-v7)
    use_roi_refiner: bool = False
    roi_output_size: int = 7
    roi_context_scale: float = 1.25
    roi_score_alpha: float = 0.35
    roi_top_k: int = 48
    roi_iters: int = 1
    # Head channel widths
    attn_proj_dim: int = 64
    fpn_dim: int = 256
    head_dim: int = 128
    # Prompt template used to query Qwen3.5 for multi-object grounding
    prompt_template: str = "Locate all {query} in the image."
    # Randomly vary prompt phrasing during training to improve free-form query robustness
    prompt_diversity: bool = False
    # Image pixel budget passed to Qwen3.5 processor (controls dynamic grid size & speed)
    min_pixels: int = 256 * 256
    max_pixels: int = 768 * 768
    # Optional lightweight LoRA on selected full_attention layers (q_proj, k_proj, v_proj)
    use_lora: bool = False
    lora_layers: List[int] = field(default_factory=lambda: [7, 11, 15, 19])
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_targets: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj"])


@dataclass
class DataConfig:
    train_json: str = "/mnt/d/Datasets/coco_instances_minitrain2017.json"
    train_img_dir: str = "/mnt/d/Datasets/coco_mini_train/train_images"
    val_json: str = "/mnt/d/Datasets/coco_instances_val2017.json"
    val_img_dir: str = "/mnt/d/Datasets/coco_mini_train/val_images"
    # Optional cap on number of (image, query) pairs per epoch for fast iteration (None = full dataset)
    max_train_samples: Optional[int] = 4000
    max_val_samples: Optional[int] = 500
    # Draw a fresh slice from the full ~70k COCO pool each epoch when max_train_samples < total
    resample_each_epoch: bool = False
    # Optional RefCOCO/RefCOCO+/RefCOCOg annotation parquet paths & mixing ratio
    refcoco_train_files: List[str] = field(default_factory=list)
    refcoco_val_files: List[str] = field(default_factory=list)
    refcoco_mix_prob: float = 0.45
    # Optional GUI & OCR grounding datasets (WaveUI, FUNSD, ScreenSpot, Custom JSONL — v8)
    waveui_train_files: List[str] = field(default_factory=list)
    waveui_weight: float = 0.25
    funsd_train_files: List[str] = field(default_factory=list)
    funsd_weight: float = 0.10
    custom_train_files: List[str] = field(default_factory=list)
    custom_weight: float = 0.10
    gui_val_files: List[str] = field(default_factory=list)
    funsd_val_files: List[str] = field(default_factory=list)
    # Probability of sampling a negative query (category absent from image -> empty GT heatmap)
    neg_query_prob: float = 0.25
    # Optional list of category names to hold out from training for zero-shot open-vocab testing
    holdout_categories: List[str] = field(default_factory=list)
    # Ignore crowd annotations
    ignore_crowd: bool = True
    # Minimum normalized box area to keep
    min_box_area: float = 1e-4
    # Training-time photometric/night jitter + direction-safe horizontal flip (v7)
    augment: bool = False


@dataclass
class TrainConfig:
    output_dir: str = "runs/qwen35_centernet_v1"
    epochs: int = 10
    # Gradient accumulation steps (batch_size=1 per forward cleanly supports dynamic resolutions)
    grad_accum_steps: int = 8
    lr: float = 3e-4
    lora_lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    max_grad_norm: float = 2.0
    # Loss weights
    hm_weight: float = 1.0
    wh_weight: float = 2.0
    off_weight: float = 1.0
    giou_weight: float = 2.0
    neg_loss_norm: float = 4.0
    # Center neighborhood radius for multi-positive box regression (0 = center cell only, 1 = 3x3)
    box_radius: int = 0
    # Adaptive interior supervision for box_mode="ltrb" (v7): central box fraction & max cell radius
    interior_box_frac: float = 0.50
    interior_max_radius: int = 3
    # Stage-2 RoI Refiner training controls (v6-v7)
    freeze_stage1: bool = False
    roi_loss_weight: float = 1.0
    roi_jitter_per_gt: int = 3
    # Inference / eval thresholds
    score_thresh: float = 0.25
    nms_iou_thresh: float = 0.65
    top_k: int = 100
    # Logging & checkpointing
    log_every: int = 25
    save_every: int = 1000
    vis_samples: int = 6
    seed: int = 42
    num_workers: int = 2


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            data=DataConfig(**raw.get("data", {})),
            train=TrainConfig(**raw.get("train", {})),
        )
