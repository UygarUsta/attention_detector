# Qwen3.5 Attention-Guided CenterNet Grounding

Single-pass **multi-object open-vocabulary visual grounding** built on top of **`Qwen/Qwen3.5-2B`** by pairing its internal full-attention maps & multi-scale visual features with a lightweight **CenterNet + FPN** bounding box head and an interactive **FastAPI web UI**.

---

## Key Ideas & Architectural Findings

1. **Hybrid Attention Backbone (`backbone.py`)**
   - `Qwen/Qwen3.5-2B` uses a 3:1 hybrid stack (`18 × Gated DeltaNet` linear attention + `6 × Full Gated Attention` at layers `[3, 7, 11, 15, 19, 23]`).
   - Hooks extract text-to-image softmax attention maps across all 6 full-attention layers (`6 layers × 8 heads × 2 views = 96 channels`: query-phrase mean attention + assistant-trigger token attention).
   - **Attention Sink Mitigation:** Raw Qwen3.5 attention maps exhibit strong 4-corner attention sinks. Applying per-head **log-space spatial z-score standardization** (`[-4, 4]`) rescues foreground object peaks, while preserving pre-zscore `[vis_mass, peak_contrast]` statistics (`192`-dim) for object-presence gating.
   - **Middle Layers > Last Layer:** Across all experiments, the learnable `AttentionChannelSelector` consistently ranked middle full-attention layers (`L11`, `L7`, `L15`) highest and the final layer (`L23`) lowest.
   - **Multi-Scale Feature Extraction:** Extracts stride-32 LLM visual hidden states (`2048`-dim), **stride-16 pre-merge ViT features** (`1024`-dim, unshuffled from Qwen's `2×2` block-major spatial merge layout), and a pixel-aligned RGB tensor matching Qwen's dynamic resized resolution.

2. **Attention-Guided CenterNet + FPN Head (`head.py`, `losses.py`)**
   - Learnable per-`(layer, head, view)` `AttentionChannelSelector` + spatial attention logit prior.
   - Multi-scale FPN fusing stride-32 (`attn + llm_vis`) → stride-16 (`vit_pre`) → stride-8 (`RGBStride8Stem` edge features) with FiLM text-query modulation.
   - Optional frozen pretrained **`timm` spatial backbone** (e.g. `convnext_tiny.dinov3_lvd1689m`, `118 MB` VRAM, `7.3 ms/img`) extracting pixel-aligned stride-4, stride-8, and stride-16 features fused into `P4` and `P3` via a zero-initialized residual `SpatialBackboneAdapter`.
   - Global **`PresenceGate`** (`attn_stats + pooled(P5) + query_emb`, trained with auxiliary BCE loss and applied via log-odds `logsigmoid`) to cleanly suppress false peaks on absent/negative queries.
   - Dense CenterNet outputs (`hm_logits`, normalized `wh`, sub-grid `off`) trained with **Penalty-Reduced Focal Loss + L1 + GIoU + Presence BCE Loss**.
   - **`v5` Box Tightening & Referring Grounding:** Supports `3×3` multi-positive center-neighborhood box regression (`--box-radius 1`) paired with widened offsets (`--off-mode wide`, `(-1, 2)` range), `--prompt-diversity`, leak-free **COCO + RefCOCO/RefCOCO+/RefCOCOg** mixed training (`MixedGroundingDataset`), and atomic mid-epoch checkpointing (`--save-every`) with deterministic `--resume` + graceful `SIGTERM` pause.
   - **`v6` Stage-2 `RoIAlign (7×7)` Box & IoU Refiner:** Lightweight (`1.29M` params) Stage-2 refiner fusing DINOv3 **stride-4** edges + FPN `P3` + `hm_prob` + `attn_prior` into a stride-4 map, cropping `1.25×` context-expanded `7×7` RoIs around Stage-1 proposals to predict zero-initialized per-edge deltas `(dx1, dy1, dx2, dy2)` and IoU-calibrated confidence scores (`s1^0.65 * iou_pred^0.35`). Supports fast `--freeze-stage1` Phase-1 training (`~4.4 img/s`, `4.79 GB` VRAM).
   - Optional lightweight **LoRA** (`LoRALinear`, `r=16`, `alpha=32`, `0.72M` params) on `q_proj, k_proj, v_proj` of `L7, L11, L15, L19` so CenterNet + GIoU gradients directly sharpen prefill attention peaks while keeping Vision Encoder + `L0–L6` frozen.
   - Supports 3 ablation modes (`--feature-mode`): `full`, `attn_plus_vit`, `attn_only`.

---

## Experimental Results (COCO Val2017, 300 Query Pairs, RTX 3060 12 GB)

| Run | Resolution | Train Data / Schedule | Backbone | AP50 | AP75 | mAP50:95 | Prec@50 | Rec@50 | Neg-FP | Peak VRAM |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_only` | `448px` | `2k × 5 ep` | Frozen | `0.0555` | `0.0115` | `0.0203` | `0.293` | `0.091` | `0.719` | `4.57 GB` |
| `v1 full` | `448px` | `2k × 5 ep` | Frozen | `0.0960` | `0.0115` | `0.0280` | `0.328` | `0.114` | `0.406` | `4.67 GB` |
| `v2` (`+RGB +PresGate`) | `512–768px` | `2k × 5 ep` | Frozen | `0.0835` | `0.0112` | `0.0249` | `0.287` | `0.107` | **`0.062`** | `4.85 GB` |
| `v3` (`+10k +LoRA`) | `512–768px` | `10k × 3 ep` | `L7/11/15/19` LoRA (`0.72M`) | `0.2953` | `0.0660` | `0.1125` | `0.470` | `0.361` | **`0.062`** | `6.43 GB` |
| `v4` (`+DINOv3 s4/8/16 +36k`) | `512–768px` | `6k × 6 ep` *(36k fresh)* | `L7/11/15/19` LoRA + frozen DINOv3 | `0.4270` | `0.1183` | `0.1755` | `0.507` | `0.489` | `0.094` | `6.54 GB` |
| `v5` (`+RefCOCO/+/g +3×3`) | `512–768px` | `6k × 6 ep` *(55% COCO + 45% RefCOCO)* | `L7/11/15/19` LoRA + frozen DINOv3 | `0.4532` | `0.1629` | `0.2051` | `0.513` | `0.502` | `0.094` | `6.57 GB` |
| **`v6` (`+Stage-2 RoIAlign s4`, P1)** | `512–768px` | `6k × 2 ep` *(Stage-1 frozen, 1.29M)* | Frozen `v5` + `RoIBoxRefiner` | **`0.4827`** | **`0.1914`** | **`0.2358`** | **`0.521`** | **`0.538`** | **`0.062`** | `4.79 GB` |

### Leak-Free RefCOCO / RefCOCO+ / RefCOCOg Val (300 Referring Expression Pairs)

| Run | AP50 | AP75 | mAP50:95 | Prec@50 | Rec@50 | Neg-FP |
|---|---:|---:|---:|---:|---:|---:|
| `v4` *(zero-shot COCO only)* | `0.5062` | `0.2322` | `0.2578` | `0.546` | `0.492` | **`0.065`** |
| **`v5` (`+RefCOCO/+/g +3×3`)** | **`0.8552`** | **`0.6840`** | **`0.5787`** | **`0.814`** | `0.841` | `0.100` |
| `v6` (`+Stage-2 RoIAlign s4`, P1) | `0.8544` | `0.6795` | `0.5723` | `0.795` | **`0.878`** | `0.100` |

- **Zero-Shot Open-Vocabulary Generalization (`v3`–`v6`):**
  Cleanly localizes unseen categories and brand/OCR queries such as `"helmet"`, `"safety vest"`, `"license plate"`, `"petrol ofisi logo"`, `"renault logo"`, `"pump nozzle"`, and `"cocomini text"` while suppressing absent zero-shot queries (`"beach ball"` on construction scene → `presence_prob = 0.002`, `0` detections). Adding the `1.29M`-param Stage-2 `RoIBoxRefiner` in `v6` Phase-1 (53 min, frozen Stage-1) further boosted multi-object COCO `AP50` to **`0.4827`** (+6.5%), `AP75` to **`0.1914`** (**+17.5%** over `v5`, **+61.8%** over `v4`), `mAP50:95` to **`0.2358`** (+15.0%), and cut `negFP` by **-33%** (`0.094 → 0.062`) with negligible latency overhead.

---

## Repository Layout

- `config.py` — Dataclass configs (`ModelConfig`, `DataConfig`, `TrainConfig`)
- `backbone.py` — `Qwen35BackboneExtractor` + `LoRALinear` + attention/ViT hooks
- `head.py` — `AttentionCenterNetHead`, `RGBStride8Stem`, `PresenceGate`, `AttentionChannelSelector`
- `losses.py` — Adaptive Gaussian heatmap targets, Focal + L1 + GIoU + Presence BCE loss, `decode_centernet`
- `dataset.py` — Multi-object COCO + leak-free RefCOCO/RefCOCO+/RefCOCOg (`MixedGroundingDataset`) with negative-query sampling & `--holdout-categories`
- `metrics.py` — `AP50`, `AP75`, `mAP50:95`, `Prec@50 / Rec@50`, `neg_fp_rate`
- `viz.py` — 3-panel prediction visualizations & 2×2 training curve dashboard (dual COCO + RefCOCO curves)
- `train.py` — Training & evaluation loop with atomic mid-epoch checkpointing (`--save-every`), deterministic `--resume`, and graceful `SIGTERM` pause
- `infer.py` — Single-image CLI inference
- `app.py` & `ui.html` — Interactive local web UI (drag-drop / `Ctrl+V` upload, live score slider, per-layer Qwen3.5 attention explorer, CenterNet heatmap)
- `test_components.py` — Component unit tests

---

## Quickstart

### 1. Component Unit Test
```bash
python test_components.py
```

### 2. Training (Frozen Baseline or LoRA)
Frozen head-only baseline:
```bash
python train.py \
  --feature-mode full \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --epochs 5 --max-train-samples 2000 --max-val-samples 300 \
  --output-dir runs/qwen35_centernet_v2
```

Stage 2 (`10k` pairs + LoRA on `L7, L11, L15, L19`):
```bash
python -u train.py \
  --feature-mode full \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 \
  --init-head runs/qwen35_centernet_v2/best.pt \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --max-train-samples 10000 --max-val-samples 300 \
  --epochs 3 --grad-accum 4 --lr 3e-4 --lora-lr 1e-4 \
  --output-dir runs/qwen35_centernet_v3_lora_10k
```

Stage 3 (`v4`: DINOv3 ConvNeXt-Tiny stride-4/8/16 + `v3` warm-start + 36k fresh COCO pairs + `giou_weight=3.0`):
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 \
  --init-head runs/qwen35_centernet_v3_lora_10k/best.pt --init-lora \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 --giou-weight 3.0 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 6 --grad-accum 4 --lr 2e-4 --lora-lr 5e-5 \
  --output-dir runs/qwen35_centernet_v4_dinov3_36k
```

Stage 4 (`v5`: COCO + RefCOCO/+/g mix + `3×3` multi-positive box regression + `--off-mode wide` + `--prompt-diversity` + mid-epoch `--save-every` / `--resume`):
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 \
  --init-head runs/qwen35_centernet_v4_dinov3_36k/best.pt --init-lora \
  --off-mode wide --box-radius 1 --giou-weight 3.5 --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --refcoco-train /path/to/refcoco_train.parquet /path/to/refcocoplus_train.parquet /path/to/refcocog_train.parquet \
  --refcoco-val /path/to/refcoco_val.parquet /path/to/refcocoplus_val.parquet /path/to/refcocog_val.parquet \
  --refcoco-mix-prob 0.45 --max-refcoco-val 300 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 6 --grad-accum 4 --warmup-steps 100 \
  --lr 1.5e-4 --lora-lr 4e-5 --save-every 1000 \
  --output-dir runs/qwen35_centernet_v5_refcoco_3x3
# Resume seamlessly after pause/stop by replacing --init-head --init-lora with:
#   --resume runs/qwen35_centernet_v5_refcoco_3x3/last.pt
```

Stage 5 (`v6` Phase-1: Stage-2 `RoIBoxRefiner` on DINOv3 stride-4 with Stage-1 frozen, ~4.4 img/s):
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.0 \
  --init-head runs/qwen35_centernet_v5_refcoco_3x3/best.pt --init-lora \
  --off-mode wide --box-radius 1 --use-roi-refiner --freeze-stage1 \
  --roi-context-scale 1.25 --roi-score-alpha 0.35 --roi-jitter-per-gt 3 --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 --neg-query-prob 0.20 \
  --refcoco-train /path/to/refcoco_train.parquet /path/to/refcocoplus_train.parquet /path/to/refcocog_train.parquet \
  --refcoco-val /path/to/refcoco_val.parquet /path/to/refcocoplus_val.parquet /path/to/refcocog_val.parquet \
  --refcoco-mix-prob 0.45 --max-refcoco-val 300 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 2 --grad-accum 4 --warmup-steps 100 --lr 5e-4 --save-every 1000 \
  --output-dir runs/qwen35_centernet_v6_roi_p1
```

### 3. CLI Inference
```bash
python infer.py \
  --checkpoint runs/qwen35_centernet_v3_lora_10k/best.pt \
  --image path/to/image.jpg \
  --query "helmet" \
  --score-thresh 0.25 \
  --out pred_vis.png
```

### 4. Interactive Web UI
```bash
uvicorn app:app --host 0.0.0.0 --port 7860
# Open http://localhost:7860 in your browser
```
