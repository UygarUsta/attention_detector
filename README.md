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
   - **`v7` FCOS-Style 4-Edge `(l, t, r, b)` + Adaptive Interior + 2× Cascade `RoIAlign` + Night/Flip Augmentation:**
     - Replaces symmetric `(wh, off)` with independent 4-edge distance regression (`--box-mode ltrb`) so off-center heatmap peaks never cause symmetric overshoot.
     - **Adaptive Interior Multi-Positive Supervision** (`--interior-box-frac 0.50 --interior-max-radius 3`): tiny objects/sub-parts (`<2` grid cells, e.g. headlights/logos) stay strict `1×1`, while large objects get up to `7×7` center-weighted interior supervision with smallest-area assignment for nested targets.
     - **2-Iteration Cascade `RoIBoxRefiner`** (`--roi-iters 2`): Pass 1 (`1.25×` context, `±50%` delta, `IoU ≥ 0.35`) snaps coarse offsets; Pass 2 (`1.12×` tight border context, `±25%` delta, `IoU ≥ 0.55`) snaps exact boundaries (`+1.3K` params, `~0 ms` measurable overhead).
     - **Realistic Night/Photometric + Direction-Safe Horizontal Flip Augmentation** (`--augment`): `50%` brightness/contrast/color/gamma jitter (`brightness 0.45–1.25`, `gamma 0.65–1.65`) for dark/CCTV robustness + `50%` horizontal flip automatically skipped on directional queries (`left/right/east/west`).
   - **`v8` Omni-Grounding (Natural Scenes + Web/Desktop/Mobile GUI + Document OCR + Custom JSONL):**
     - Multi-source training (`MultiSourceGroundingDataset`) mixing `35% COCO + 25% RefCOCO/+/g + 28% Wave-UI (62.5k leak-free UI+OCR, screenspot excluded) + 12% FUNSD (6.1k document word/phrase OCR)` + drop-in `--custom-train` JSONL support.
     - Automatically disables horizontal flip on GUI/OCR screenshots so text is never mirrored.
     - Live Web UI **Resolution Budget Selector** (`512×512`, `768×768`, `1024×1024`, `1280×1280` `max_pixels`, zero model reload) unlocks pinpoint localization of tiny `10px` multilingual desktop/ERP UI labels in `<1s`.
     - **Zero-Extra-VRAM Classic Qwen3.5-2B Chat (`backbone.chat_mode` / `generate_chat` / `POST /api/chat`):** Temporarily bypasses LoRA (`LoRALinear.enabled = False`), silences grounding hooks, and switches LLM attention to fast `sdpa` + KV-cache so the exact same loaded `Qwen/Qwen3.5-2B` instance in GPU memory handles native VLM/LLM conversation with **0 MB extra VRAM**.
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
| `v6` (`+Stage-2 RoIAlign s4`, P1) | `512–768px` | `6k × 2 ep` *(Stage-1 frozen, 1.29M)* | Frozen `v5` + `RoIBoxRefiner` | `0.4827` | `0.1914` | `0.2358` | `0.521` | **`0.538`** | **`0.062`** | `4.79 GB` |
| `v7` (`+LTRB +Cascade-2× +Aug`) | `512–768px` | `6k × 4 ep` *(55% COCO + 45% RefCOCO)* | `L7/11/15/19` LoRA + DINOv3 + Cascade RoI | **`0.4958`** | **`0.2658`** | **`0.2695`** | **`0.553`** | `0.535` | `0.094` | `6.70 GB` |
| **`v8` (`+WaveUI +FUNSD Omni`)** | `512–768px` | `6k × 4 ep` *(35% COCO + 25% Ref + 28% UI + 12% OCR)* | `L7/11/15/19` LoRA + DINOv3 + Cascade RoI | `0.4930` *(Ep3: **`0.5022`**)* | `0.2527` | `0.2655` | `0.544` | **`0.538`** | **`0.062`** | `7.53 GB` |

### Leak-Free RefCOCO / RefCOCO+ / RefCOCOg Val (300 Referring Expression Pairs)

| Run | AP50 | AP75 | mAP50:95 | Prec@50 | Rec@50 | Neg-FP |
|---|---:|---:|---:|---:|---:|---:|
| `v4` *(zero-shot COCO only)* | `0.5062` | `0.2322` | `0.2578` | `0.546` | `0.492` | **`0.065`** |
| `v5` (`+RefCOCO/+/g +3×3`) | `0.8552` | `0.6840` | `0.5787` | **`0.814`** | `0.841` | `0.100` |
| `v6` (`+Stage-2 RoIAlign s4`, P1) | `0.8544` | `0.6795` | `0.5723` | `0.795` | `0.878` | `0.100` |
| `v7` (`+LTRB +Cascade-2× +Aug`) | `0.8553` | **`0.7213`** | `0.6293` | `0.795` | `0.878` | `0.133` |
| **`v8` (`+WaveUI +FUNSD Omni`)** | **`0.8646`** | `0.7195` | **`0.6387`** | `0.799` | **`0.896`** | `0.167` |

### External GUI (`ScreenSpot`, 300 Pairs, Leak-Free) & Document OCR (`FUNSD Test`, 200 Pairs)

| Run | ScreenSpot `AP50` | ScreenSpot `AP75` | ScreenSpot `mAP50:95` | ScreenSpot `P@50 / R@50` | FUNSD `AP50` | FUNSD `AP75` | FUNSD `mAP50:95` | FUNSD `R@50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7` *(zero-shot GUI/OCR)* | **`0.2481`** | `0.0404` | `0.0874` | `0.278 / 0.367` | `0.0110` | `0.0099` | `0.0102` | `0.021` |
| **`v8` (`+WaveUI +FUNSD Omni`)** | `0.2372` | **`0.0626`** *(+55%)* | **`0.0981`** | **`0.334 / 0.393`** | **`0.6838`** *(62×!)* | **`0.3785`** *(38×!)* | **`0.3791`** | **`0.775`** |

- **Zero-Shot Open-Vocabulary, Multilingual UI/OCR & Night Generalization (`v3`–`v8`):**
  Cleanly localizes unseen categories, complex referring expressions, dark night CCTV scenes, and tiny multilingual enterprise desktop/web UI text (`"helmet"`, `"safety vest"`, `"license plate"`, `"petrol ofisi logo"`, `"renault logo"`, `"pump nozzle"`, `"google logo"`, `"search bar"`, `"person who is standing"`, and zero-shot Turkish ERP labels like `"Dosya Bilgileri"`, `"Hasar v2"`, `"SORUMLU :"` at `1280×1280` in `~0.8–0.9s`) while suppressing absent zero-shot queries (`"beach ball"` on construction scene → `presence_prob = 0.002`, `0` detections). **`v8`** achieved **62×** higher document OCR `AP50` (`0.0110 → 0.6838`), **+55%** tighter ScreenSpot `AP75`, and set new highs on RefCOCO (`AP50 = 0.8646`, `mAP50:95 = 0.6387`, `R@50 = 0.896`) while cutting COCO `negFP` by **-33%** (`0.094 → 0.062`).

---

## Repository Layout

- `config.py` — Dataclass configs (`ModelConfig`, `DataConfig`, `TrainConfig`)
- `backbone.py` — `Qwen35BackboneExtractor` + `LoRALinear` + attention/ViT hooks
- `head.py` — `AttentionCenterNetHead` (`centernet` & `ltrb` modes), `RoIBoxRefiner` (single-pass & 2× Cascade), `SpatialBackboneAdapter`, `RGBStride8Stem`, `PresenceGate`, `AttentionChannelSelector`
- `losses.py` — Adaptive Gaussian heatmap, CenterNet `(wh, off)` & FCOS-style `(l, t, r, b)` adaptive interior targets/losses, `RoIRefinerLoss` (Cascade), `decode_centernet`, `decode_ltrb`
- `dataset.py` — Multi-object COCO, leak-free RefCOCO/+/g, `WaveUiGroundingDataset` (lazy row-group cache, `screenspot`-excluded), `FunsdWordGroundingDataset`, `ScreenSpotDataset`, `CustomJsonlGroundingDataset`, `MultiSourceGroundingDataset`, and `apply_grounding_augmentation`
- `metrics.py` — `AP50`, `AP75`, `mAP50:95`, `Prec@50 / Rec@50`, `neg_fp_rate`
- `viz.py` — 3-panel prediction visualizations & 2×2 training curve dashboard (dual COCO + RefCOCO curves)
- `train.py` — Training & evaluation loop with atomic mid-epoch checkpointing (`--save-every`), deterministic `--resume`, `--eval-only`, and graceful `SIGTERM` pause
- `infer.py` — Single-image CLI inference
- `app.py` & `ui.html` — Interactive local web UI (drag-drop / `Ctrl+V` upload, live score slider, dynamic `512–1280px` resolution budget selector, per-layer Qwen3.5 attention explorer, CenterNet heatmap, and zero-extra-VRAM classic Qwen3.5-2B VLM/LLM chat panel)
- `test_components.py` — Component unit tests

---

## Pretrained Checkpoints

Download the trained **`v8` Omni-Grounding** head + LoRA checkpoint (`50.5 MB` fp32 — base `Qwen/Qwen3.5-2B` and `convnext_tiny.dinov3_lvd1689m` load automatically from HuggingFace) from GitHub Releases:

- **Release `v0.8.0`:** https://github.com/UygarUsta/attention_detector/releases/tag/v0.8.0

Place the downloaded checkpoint at `runs/qwen35_centernet_v8_omni_gui_ocr/best.pt` and launch the Web UI or CLI inference directly.

---

## Quickstart

### 1. Environment & Data Setup
Install dependencies (tested on Ubuntu/WSL2, Python 3.10, PyTorch 2.x CUDA, `transformers >= 5.x`, `timm >= 1.0`, `torchvision`, `pyarrow`, `fastapi`, `uvicorn`):
```bash
pip install -r requirements.txt
export HF_HOME=/path/to/huggingface_cache  # stores Qwen/Qwen3.5-2B (~4.5 GB) & DINOv3 (~115 MB)
```

Expected datasets:
- **COCO** (`instances_train2017.json` or `coco_instances_minitrain2017.json`, `instances_val2017.json`, plus train/val images) passed via `--train-json`, `--train-img-dir`, `--val-json`, `--val-img-dir`.
- **RefCOCO / RefCOCO+ / RefCOCOg annotations** (optional, ~105 MB total — reuses COCO train images with zero extra image download; all RefCOCO val `image_id`s are automatically excluded from both COCO and RefCOCO training pools for leak-free evaluation):
  ```bash
  python -c "
  from huggingface_hub import snapshot_download
  for name in ('refcoco', 'refcocoplus', 'refcocog'):
      snapshot_download(f'jxu124/{name}', repo_type='dataset',
                        allow_patterns=['data/train-*.parquet', 'data/validation-*.parquet'],
                        local_dir=f'./data/refcoco_annotations/{name}')
  "
  ```
- **GUI & Document OCR datasets (`v8` Omni-Grounding, optional — ~4.0 GB total):**
  - `agentsea/wave-ui` (`3.4 GB`, 56 train shards, Web/Desktop/Mobile UI + screen OCR; `source=='screenspot'` automatically excluded)
  - `nielsr/funsd-layoutlmv3` (`35 MB`, scanned document word/phrase boxes)
  - `rootsautomation/ScreenSpot` (`602 MB`, external leak-free GUI evaluation benchmark)
  ```bash
  python -c "
  from huggingface_hub import snapshot_download
  snapshot_download('nielsr/funsd-layoutlmv3', repo_type='dataset', allow_patterns=['*.parquet', '**/*.parquet'], local_dir='./data/funsd')
  snapshot_download('rootsautomation/ScreenSpot', repo_type='dataset', allow_patterns=['data/*.parquet'], local_dir='./data/screenspot')
  snapshot_download('agentsea/wave-ui', repo_type='dataset', allow_patterns=['data/*.parquet'], local_dir='./data/wave_ui')
  "
  ```
- **Custom User-Labeled Dataset (`--custom-train`):** Drop in any `.jsonl` file where each line is `{"image": "imgs/001.jpg", "query": "car headlight", "boxes": [[x1, y1, x2, y2], ...]}` (pixel or normalized `[0, 1]` coordinates auto-detected; `"boxes": []` acts as an explicit negative sample).

### 2. Component Unit Test
```bash
python test_components.py
```

### 3. Reproducing Training (Exact Commands Used)

#### Option A: Direct From-Scratch `v7` Training (Recommended for New Users)
If you want to train the best **`v7`** architecture (`ltrb` + adaptive interior + 2× Cascade `RoIAlign` + DINOv3 + LoRA + COCO/RefCOCO mix + night/flip augmentation) in a single run without stepping through `v2–v6`:
```bash
python -u train.py \
  --train-json /path/to/coco_instances_minitrain2017.json \
  --train-img-dir /path/to/coco/train2017 \
  --val-json /path/to/coco_instances_val2017.json \
  --val-img-dir /path/to/coco/val2017 \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --box-mode ltrb --interior-box-frac 0.50 --interior-max-radius 3 --giou-weight 3.5 \
  --use-roi-refiner --roi-iters 2 --roi-context-scale 1.25 --roi-score-alpha 0.35 --roi-top-k 48 \
  --roi-loss-weight 1.0 --roi-jitter-per-gt 3 \
  --augment --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --refcoco-train \
    ./data/refcoco_annotations/refcoco/data/train-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/train-*.parquet \
    ./data/refcoco_annotations/refcocog/data/train-*.parquet \
  --refcoco-val \
    ./data/refcoco_annotations/refcoco/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocog/data/validation-*.parquet \
  --refcoco-mix-prob 0.45 --max-refcoco-val 300 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 12 --grad-accum 4 --warmup-steps 100 \
  --lr 2.5e-4 --lora-lr 5e-5 --save-every 1000 \
  --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v7_scratch
```
*(You can pause at any time with `Ctrl+C`/`SIGTERM` and resume from the exact step by adding `--resume runs/qwen35_centernet_v7_scratch/last.pt`.)*

---

#### Option B: Exact Progressive Stage-by-Stage Curriculum (`v2` → `v7`, Used for Reported Benchmarks)

**Stage 1 (`v2` — Frozen backbone + RGBStride8Stem + PresenceGate):**
```bash
python -u train.py \
  --feature-mode full \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --max-train-samples 2000 --max-val-samples 300 \
  --epochs 5 --grad-accum 8 --warmup-steps 50 \
  --lr 3e-4 --log-every 25 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v2_highres_pres
```

**Stage 2 (`v3` — `10k` pairs + LoRA `r=16` on `L7, L11, L15, L19`):**
```bash
python -u train.py \
  --feature-mode full \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --init-head runs/qwen35_centernet_v2_highres_pres/best.pt \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --max-train-samples 10000 --max-val-samples 300 \
  --epochs 3 --grad-accum 4 --warmup-steps 100 \
  --lr 3e-4 --lora-lr 1e-4 --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v3_lora_10k
```

**Stage 3 (`v4` — Frozen DINOv3 ConvNeXt-Tiny stride-4/8/16 + `36k` fresh COCO pairs + `giou_weight=3.0`):**
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --init-head runs/qwen35_centernet_v3_lora_10k/best.pt --init-lora \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 --giou-weight 3.0 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 6 --grad-accum 4 --warmup-steps 100 \
  --lr 2e-4 --lora-lr 5e-5 --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v4_dinov3_36k
```

**Stage 4 (`v5` — 55% COCO + 45% RefCOCO/+/g + `3×3` multi-positive + `--off-mode wide` + `--prompt-diversity`):**
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --init-head runs/qwen35_centernet_v4_dinov3_36k/best.pt --init-lora \
  --off-mode wide --box-radius 1 --giou-weight 3.5 --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --refcoco-train \
    ./data/refcoco_annotations/refcoco/data/train-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/train-*.parquet \
    ./data/refcoco_annotations/refcocog/data/train-*.parquet \
  --refcoco-val \
    ./data/refcoco_annotations/refcoco/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocog/data/validation-*.parquet \
  --refcoco-mix-prob 0.45 --max-refcoco-val 300 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 6 --grad-accum 4 --warmup-steps 100 \
  --lr 1.5e-4 --lora-lr 4e-5 --save-every 1000 \
  --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v5_refcoco_3x3
```

**Stage 5 (`v6` Phase-1 — Stage-2 `RoIBoxRefiner` on DINOv3 stride-4 with Stage-1 frozen, ~4.4 img/s, 53 min):**
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.0 \
  --init-head runs/qwen35_centernet_v5_refcoco_3x3/best.pt --init-lora \
  --off-mode wide --box-radius 1 --use-roi-refiner --freeze-stage1 \
  --roi-context-scale 1.25 --roi-score-alpha 0.35 --roi-top-k 48 \
  --roi-jitter-per-gt 3 --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.20 --neg-loss-norm 4.0 \
  --refcoco-train \
    ./data/refcoco_annotations/refcoco/data/train-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/train-*.parquet \
    ./data/refcoco_annotations/refcocog/data/train-*.parquet \
  --refcoco-val \
    ./data/refcoco_annotations/refcoco/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocog/data/validation-*.parquet \
  --refcoco-mix-prob 0.45 --max-refcoco-val 300 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 2 --grad-accum 4 --warmup-steps 100 \
  --lr 5e-4 --save-every 1000 --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v6_roi_p1
```

**Stage 6 (`v7` — FCOS-style `--box-mode ltrb` + Adaptive Interior + 2× Cascade `RoIAlign` + Night/Flip `--augment`):**
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --init-head runs/qwen35_centernet_v6_roi_p1/best.pt --init-lora \
  --box-mode ltrb --interior-box-frac 0.50 --interior-max-radius 3 --giou-weight 3.5 \
  --use-roi-refiner --roi-iters 2 --roi-context-scale 1.25 --roi-score-alpha 0.35 --roi-top-k 48 \
  --roi-loss-weight 1.0 --roi-jitter-per-gt 3 \
  --augment --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --refcoco-train \
    ./data/refcoco_annotations/refcoco/data/train-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/train-*.parquet \
    ./data/refcoco_annotations/refcocog/data/train-*.parquet \
  --refcoco-val \
    ./data/refcoco_annotations/refcoco/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocog/data/validation-*.parquet \
  --refcoco-mix-prob 0.45 --max-refcoco-val 300 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 4 --grad-accum 4 --warmup-steps 100 \
  --lr 2e-4 --lora-lr 4e-5 --save-every 1000 \
  --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v7_ltrb_cascade
```

**Stage 7 (`v8` — Omni-Grounding: 35% COCO + 25% RefCOCO/+/g + 28% Wave-UI + 12% FUNSD, warm-started from `v7`):**
```bash
python -u train.py \
  --feature-mode full \
  --spatial-backbone convnext_tiny.dinov3_lvd1689m \
  --use-lora --lora-layers 7 11 15 19 --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --init-head runs/qwen35_centernet_v7_ltrb_cascade/best.pt --init-lora \
  --box-mode ltrb --interior-box-frac 0.50 --interior-max-radius 3 --giou-weight 3.5 \
  --use-roi-refiner --roi-iters 2 --roi-context-scale 1.25 --roi-score-alpha 0.35 --roi-top-k 48 \
  --roi-loss-weight 1.0 --roi-jitter-per-gt 3 \
  --augment --prompt-diversity \
  --min-pixels 262144 --max-pixels 589824 \
  --neg-query-prob 0.25 --neg-loss-norm 4.0 \
  --refcoco-train \
    ./data/refcoco_annotations/refcoco/data/train-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/train-*.parquet \
    ./data/refcoco_annotations/refcocog/data/train-*.parquet \
  --refcoco-val \
    ./data/refcoco_annotations/refcoco/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocoplus/data/validation-*.parquet \
    ./data/refcoco_annotations/refcocog/data/validation-*.parquet \
  --refcoco-mix-prob 0.25 --max-refcoco-val 300 \
  --waveui-train "./data/wave_ui/data/train-*.parquet" --waveui-weight 0.28 \
  --funsd-train "./data/funsd/funsd/train-*.parquet" --funsd-weight 0.12 \
  --gui-val "./data/screenspot/data/*.parquet" --max-gui-val 300 \
  --funsd-val "./data/funsd/funsd/test-*.parquet" --max-funsd-val 200 \
  --max-train-samples 6000 --resample-each-epoch --max-val-samples 300 \
  --epochs 4 --grad-accum 4 --warmup-steps 100 \
  --lr 1.2e-4 --lora-lr 3e-5 --save-every 1000 \
  --log-every 50 --vis-samples 6 --seed 42 \
  --output-dir runs/qwen35_centernet_v8_omni_gui_ocr
# Optional: append `--custom-train ./data/my_custom.jsonl --custom-weight 0.10` for custom labeled data
```

### 4. CLI Inference
```bash
python infer.py \
  --checkpoint runs/qwen35_centernet_v8_omni_gui_ocr/best.pt \
  --image path/to/image.jpg \
  --query "person who is standing" \
  --score-thresh 0.25 \
  --out pred_vis.png
```

### 5. Interactive Web UI
```bash
python -m uvicorn app:app --host 0.0.0.0 --port 7860
# Open http://localhost:7860 in your browser
```
