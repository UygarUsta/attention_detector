# Qwen3.5 Omni-Grounding & System-1 Multimodal Decision

Two **isolated, single-pass capabilities** built on a shared frozen **`Qwen/Qwen3.5-2B`** backbone:

1. **Omni-Grounding (`v8`):** Single-pass **multi-object open-vocabulary visual grounding** (natural scenes, referring expressions, Web/Desktop/Mobile GUI & Document OCR) pairing Qwen3.5 full-attention maps & multi-scale features with a **CenterNet + FPN + 2× Cascade RoIAlign** head + interactive FastAPI Web UI and zero-extra-VRAM VLM/LLM chat.
2. **System-1 Multimodal Decision Engine (`v4`):** Single-pass **calibrated typed decision making** (`choice` / `noul` / `score`, text + single/multi-image, up to **624 options**) using **24-layer causal LM LoRA** (`16.82M` params, Vision Tower & `lm_head` frozen) trained with **KL soft-target distillation + Brier calibration** (`Jev Decision Index 0.3/0.4`: Vision Public **`50.09` / `--perms 2` `54.61`**, `ECE 0.0358`; Text Public **`29.26` / `--perms 2` `33.52`**), plus a Jev-compatible HTTP server & interactive Web UI.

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

**Isolated System-1 Multimodal Decision Engine (zero modifications to Omni-Grounding files):**
- `decision_head.py` — `Qwen35DecisionEngine`, `FrozenLMReadoutHead` (`v4`, 624 single-token labels `A-Z, a-z, 0-9 + AA..ZZ`), `LMReadoutDecisionHead` (`v3`), `RoleMixerDecisionHead` (`v1–v2`), `DecisionLoRALinear` (with runtime WiSE-FT scaling & 24-layer `gradient_checkpointing`), and `--perms` option-order permutation averaging
- `decision_dataset.py` — Multi-source multimodal & text decision datasets (`JevDistillSoftDecisionDataset` with soft probability targets, `CauldronVisionDecisionDataset`, `AOkVqaDecisionDataset`, `ScienceQaDecisionDataset`, `WaveUiSetOfMarksDataset`, `ChartQaDecisionDataset`, `Ai2dDecisionDataset`, `ClincDecisionDataset`, `PopeDecisionDataset`, `CustomDecisionJsonlDataset`)
- `train_decision.py` — Decision training & validation pipeline (KL soft-target distillation + label-smoothed CE + Brier calibration, atomic mid-epoch checkpointing, `--resume`, graceful `SIGTERM`)
- `decision_server.py` & `decision_ui.html` — Official Jev Decision Index compatible FastAPI server (`POST /v1/systemone`, `POST /v1/decide`, `POST /v1/decisions`, `--perms`, `--wise-ft-scale`) + interactive multimodal Decision Web UI
- `infer_decision.py` & `test_decision.py` — CLI inference & isolated decision unit tests
- `unified_server.py` & `unified_ui.html` — Single-backbone **Unified Tri-Mode Studio** hosting System-1 Decision `v4` (`186` LoRA) + Omni-Grounding `v8` (`12` LoRA + DINOv3) + System-2 Native Chat (`0` LoRA) simultaneously on one `Qwen/Qwen3.5-2B` instance (`~4.6 GB` total VRAM)

---

## Pretrained Checkpoints

Download the trained checkpoints from GitHub Releases (base `Qwen/Qwen3.5-2B` and `convnext_tiny.dinov3_lvd1689m` load automatically from HuggingFace):

- **Omni-Grounding `v8` — Release `v0.8.0` (`50.5 MB`):** https://github.com/UygarUsta/attention_detector/releases/tag/v0.8.0
  Place at `runs/qwen35_centernet_v8_omni_gui_ocr/best.pt`.
- **System-1 Multimodal Decision `v4` — Release `v0.9.0` (`65 MB` LoRA adapter):** https://github.com/UygarUsta/attention_detector/releases/tag/v0.9.0
  Place at `runs/qwen35_decision_v4/best.pt`.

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

### 5. Interactive Web UI (Omni-Grounding + Chat)
```bash
python -m uvicorn app:app --host 0.0.0.0 --port 7860
# Open http://localhost:7860 in your browser
```

---

## System-1 Multimodal Decision Engine (`v1` → `v4`)

Built completely isolated from Omni-Grounding (`decision_*.py`, `train_decision.py`, `infer_decision.py`, `test_decision.py`), turning the exact same frozen **`Qwen/Qwen3.5-2B`** backbone into a single-pass calibrated System-1 decision judge over **text, single images, and multi-image inputs** (no autoregressive generation, no thinking tokens).

### Architecture Highlights (`v4`)
- **Zero-Drift Frozen `lm_head` Readout (`--head-type frozen_lm_head`):** Keeps Qwen3.5-2B's standard causal attention and reads option logits directly from the frozen `lm_head` across **624 single-token labels** (`A-Z, a-z, 0-9` first, then 562 single-token two-letter pairs `AA..ZZ`) with a single calibrated temperature scalar (`head = 1 param`). Preserves 100% of Qwen3.5-2B's pretrained zero-shot knowledge from Step 0.
- **24-Layer All-LM LoRA with Gradient Checkpointing (`16.82M` params, `186` modules):** Adapts all 24 language model layers (`self_attn`, `GatedDeltaNet` `linear_attn`, and `mlp`, `r=16, alpha=32`) while keeping the **Vision Tower and `lm_head` 100% frozen** — fully compatible with sharing one `Qwen/Qwen3.5-2B` VRAM instance alongside Omni-Grounding `v8` and System-2 Chat.
- **Soft-Target KL Distillation + Brier Calibration:** Trains on calibrated teacher probability distributions (`SargeDev/jev-distill-corpus-v3`: Jev 1.13 `yuri_v3` + `openjev_v2`) via exact KL divergence + `0.5 × Brier` loss alongside leak-free `tasksource`, high-`K` `CLINC` (`K ≤ 90`), and balanced Vision datasets (`the_cauldron`, `A-OKVQA`, `WaveUI-SoM`, `ChartQA`, `ScienceQA`, `AI2D`).
- **Test-Time Option-Order Averaging (`--perms 2`):** Averages probabilities over forward & reversed option orders at inference time to eliminate position bias (`+4.55` Vision / `+5.00` Text, `-41%` ECE with zero retraining).

### Official Jev Decision Index (`0.3` / `0.4`) Results

Evaluated using the official [`apolinario/decision-index`](https://github.com/apolinario/decision-index) kit on the **Full Public Vision Suite (`11/11` benchmarks, `12,210` rows)** and paired **Public Text Suite (`36/37` open benchmarks, `7,497` stratified requests across all 5 areas)**.

| Model | Jev Vision Public (`11/11`) | Vision `ECE` ↓ | Jev Text Public (`36/37`) | Text Raw | Training / Notes |
|---|---:|---:|---:|---:|---|
| `Qwen3.5-2B Base` *(stock)* | `43.52` | — | — | — | Reference base |
| `Decision v1` | `45.77` | `0.1252` | `15.96` | `35.08%` | `RoleMixer` + 5L LoRA · 3 ep |
| `Decision v2` | `47.22` | `0.0849` | `22.93` | `41.44%` | `RoleMixer` + WaveUI-SoM/Text · 6 ep |
| `Decision v3` | `45.89` | `0.0614` | `22.85` | `40.97%` | `LMReadout` + L12–23 Bidir · 1 ep |
| **`Decision v4` (`perms=1`, full)** | **`50.09`** | **`0.0532`** | **`29.26`** | **`46.94%`** | **24L Causal LoRA + Frozen `lm_head` + KL · 1 ep (20k)** |
| **`Decision v4` (`--perms 2`, paired*)** | **`54.61`** | **`0.0358`** | **`33.52`** | **`49.63%`** | **+4.55 Vision / +5.00 Text / -41% ECE** |
| `Intern-Decision-2B` *(leaderboard)* | `52.92` | — | `19.26` | — | Reference 2B |
| `vLLM-SR d3-nano (2B)` *(leaderboard)* | `59.15` | — | `42.22` | — | Reference 2B |
| `Valen-Decision 1.5 2B` *(2B leader)* | `70.81` | `0.0239` | `61.89` | `71.60%` | Full-FT 2B |

*\*`--perms 2` measured on exact paired stratified subsets (`880` Vision rows across all `11/11` benchmarks: `50.06 → 54.61`, `ECE 0.0611 → 0.0358`; `720` Text requests across all `36/37` benchmarks: `28.52 → 33.52`).*

#### `v4` Per-Benchmark Vision Breakdown (`11/11`, `12,210` rows, `perms=1`)
| Benchmark | Weight | `v2` | `v3` | **`v4` (`p=1`)** | `v4` Raw Acc | `perms=2` Δ *(paired)* |
|---|---:|---:|---:|---:|---:|---:|
| KIE (`CORD+FUNSD`) | `1.0` | `80.16` | `84.37` | **`85.37`** | `91.1%` | `+0.00` |
| InfographicVQA | `1.0` | `71.04` | `71.04` | **`72.13`** | `79.1%` | **`+5.00`** |
| CV-Bench | `1.0` | `67.78` | `62.60` | **`71.67`** | `82.8%` | **`+2.03`** |
| Winoground | `1.0` | `53.75` | `61.75` | **`62.50`** | `81.3%` | **`+15.00`** |
| CharXiv | `1.0` | `53.38` | `60.15` | **`60.40`** | `70.3%` | **`+5.00`** |
| RealWorldQA | `1.0` | `49.50` | `42.84` | **`49.23`** | `68.9%` | **`+4.02`** |
| BLINK *(multi-image)* | `1.0` | `44.91` | `27.99` | **`42.49`** | `62.9%` | `+0.00` |
| Mind2Web | `1.0` | `19.97` | `18.47` | **`24.22`** | `43.2%` | **`+13.33`** |
| MMMU-Pro vision | `0.25` | `9.37` | `11.89` | **`14.01`** | `25.0%` | `+0.00` |
| R-Bench-M | `0.5` | `11.93` | `16.44` | `13.37` | `27.8%` | `+0.00` |
| Moderation (`Hateful Memes`) | `1.0` | `11.62` | `7.01` | `10.14` | `55.1%` | `+0.00` |

#### `v4` Text Area Breakdown (`36/37` Benchmarks, `7,497` Requests)
| Area | `v1` | `v2` | `v3` | **`v4` (`p=1`)** | `perms=2` Δ *(paired)* |
|---|---:|---:|---:|---:|---:|
| Tools & Automation | `28.69` | `40.91` | `38.81` | **`48.66`** | **`+5.66`** |
| Retrieval & Classification | `16.57` | `26.33` | `23.11` | **`34.41`** | `-3.36` |
| Language Understanding | `14.40` | `22.17` | `22.98` | **`30.04`** | `+0.37` |
| Arts & Human Taste | `11.14` | `11.57` | `19.35` | `16.92` | **`+23.33`** |
| Knowledge & Reasoning | `9.90` | `12.74` | `12.56` | **`15.55`** | `-0.98` |

### Reproducing `Decision v4` Training (Exact Command Used)
```bash
python -u train_decision.py \
  --model-id Qwen/Qwen3.5-2B \
  --head-type frozen_lm_head \
  --gradient-checkpointing \
  --use-lora --lora-scope all_lm --lora-start-layer 0 \
  --lora-rank 16 --lora-alpha 32.0 --lora-dropout 0.05 \
  --min-pixels 65536 --max-pixels 262144 --train-max-context-tokens 1280 \
  --jev-distill-train /path/to/jev_distill_train_60k.jsonl --jev-distill-weight 0.30 \
  --custom-train /path/to/v3_text_train.jsonl --custom-weight 0.15 \
  --clinc-train "/path/to/clinc_oos/plus/train-*.parquet" --clinc-weight 0.07 --clinc-max-k 90 \
  --cauldron-train "/path/to/cauldron/*/*.parquet" --cauldron-weight 0.16 \
  --aokvqa-train "/path/to/aokvqa/data/train-*.parquet" --aokvqa-weight 0.10 \
  --waveui-som-train "/path/to/wave_ui/data/train-*.parquet" --waveui-som-weight 0.08 \
  --chartqa-train "/path/to/chartqa/data/train-*.parquet" --chartqa-weight 0.06 \
  --scienceqa-train "/path/to/scienceqa/data/train-*.parquet" --scienceqa-weight 0.04 \
  --ai2d-train "/path/to/ai2d/data/*.parquet" --ai2d-weight 0.04 \
  --max-train-samples 20000 --epochs 1 --grad-accum 16 \
  --lr 1e-4 --lora-lr 5e-5 --weight-decay 0.02 \
  --label-smoothing 0.05 --brier-weight 0.5 --warmup-steps 80 \
  --save-every 1000 --log-every 100 --seed 2028 \
  --output-dir runs/qwen35_decision_v4
```
*Attribution: `v4` soft-target distillation uses [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3) (Apache-2.0 / CC0) and [`tasksource/tasksource-jev-typed-decisions`](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions); prompt & label design inspired by [`leinenterprises/jev-vision-27b`](https://huggingface.co/leinenterprises/jev-vision-27b).*

### Running the Decision Web UI & Jev-Compatible Server
```bash
python decision_server.py \
  --checkpoint runs/qwen35_decision_v4/best.pt \
  --host 0.0.0.0 --port 8001 \
  --max-pixels 589824 --max-context-tokens 6144 \
  --perms 2
# Web UI: http://localhost:8001
# Jev Decision Index Text API:   POST http://127.0.0.1:8001/v1/systemone
# Jev Decision Index Vision API: POST http://127.0.0.1:8001/v1/decide
```

### Decision CLI Inference
```bash
python infer_decision.py \
  --checkpoint runs/qwen35_decision_v4/best.pt \
  --image path/to/image.jpg \
  --question "Which safety gear is missing?" \
  --choices "Helmet" "Safety vest" "Gloves" "None"
```

---

## Unified Tri-Mode Studio (System-1 + System-2 + Omni-Grounding on One Backbone)

Run all three capabilities simultaneously on **one single `Qwen/Qwen3.5-2B` instance in GPU VRAM (`~4.61 GB` total)** with non-destructive dual-LoRA hot-swapping (`0.0000` cross-mode drift):

```bash
python unified_server.py \
  --grounding-ckpt runs/qwen35_centernet_v8_omni_gui_ocr/best_fp16.pt \
  --decision-ckpt runs/qwen35_decision_v4/best.pt \
  --host 0.0.0.0 --port 8080
# Open http://localhost:8080
```

- **⚡ System-1 Decision (`v4`):** `186` Decision LoRA modules active, Grounding LoRA & hooks off, fast SDPA + `--perms 2` toggle + 1-click System-2 escalation & winner grounding.
- **🎯 Omni-Grounding (`v8`):** `12` Grounding LoRA modules + DINOv3 + CenterNet + 2× Cascade RoIAlign active, Decision LoRA off, 3-panel visualization (Boxes, per-layer Qwen3.5 Attention, CenterNet Heatmap).
- **💬 System-2 Chat (`Qwen3.5-2B`):** Both LoRAs bypassed, fast SDPA + KV-cache native VLM/LLM multi-turn chat.
- **🚀 Tri-Mode Pipeline:** One-click chained execution (`System-1 Decision → Omni-Grounding → System-2 Verification`).
