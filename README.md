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
   - Global **`PresenceGate`** (`attn_stats + pooled(P5) + query_emb`, trained with auxiliary BCE loss and applied via log-odds `logsigmoid`) to cleanly suppress false peaks on absent/negative queries.
   - Dense CenterNet outputs (`hm_logits`, normalized `wh`, sub-grid `off`) trained with **Penalty-Reduced Focal Loss + L1 + GIoU + Presence BCE Loss**.
   - Optional lightweight **LoRA** (`LoRALinear`, `r=16`, `alpha=32`, `0.72M` params) on `q_proj, k_proj, v_proj` of `L7, L11, L15, L19` so CenterNet + GIoU gradients directly sharpen prefill attention peaks while keeping Vision Encoder + `L0–L6` frozen.
   - Supports 3 ablation modes (`--feature-mode`): `full`, `attn_plus_vit`, `attn_only`.

---

## Experimental Results (COCO Val2017, 300 Query Pairs, RTX 3060 12 GB)

| Run | Resolution | Train Data / Schedule | Backbone | AP50 | AP75 | mAP50:95 | Prec@50 | Rec@50 | Neg-FP | Peak VRAM |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_only` | `448px` | `2k × 5 ep` | Frozen | `0.0555` | `0.0115` | `0.0203` | `0.293` | `0.091` | `0.719` | `4.57 GB` |
| `v1 full` | `448px` | `2k × 5 ep` | Frozen | `0.0960` | `0.0115` | `0.0280` | `0.328` | `0.114` | `0.406` | `4.67 GB` |
| `v2` (`+RGB +PresGate`) | `512–768px` | `2k × 5 ep` | Frozen | `0.0835` | `0.0112` | `0.0249` | `0.287` | `0.107` | **`0.062`** | `4.85 GB` |
| **`v3` (`+10k +LoRA`)** | `512–768px` | `10k × 3 ep` | `L7/11/15/19` LoRA (`0.72M`) | **`0.2953`** | **`0.0660`** | **`0.1125`** | **`0.470`** | **`0.361`** | **`0.062`** | `6.43 GB` |

- **Zero-Shot Open-Vocabulary Generalization (`v3`, trained only on COCO 80 classes):**
  Cleanly localizes unseen categories and brand/OCR queries such as `"helmet"`, `"safety vest"`, `"license plate"`, `"petrol ofisi logo"`, `"renault logo"`, and `"pump nozzle"` while suppressing absent zero-shot queries (`"beach ball"` on construction scene → `presence_prob = 0.002`, `0` detections).

---

## Repository Layout

- `config.py` — Dataclass configs (`ModelConfig`, `DataConfig`, `TrainConfig`)
- `backbone.py` — `Qwen35BackboneExtractor` + `LoRALinear` + attention/ViT hooks
- `head.py` — `AttentionCenterNetHead`, `RGBStride8Stem`, `PresenceGate`, `AttentionChannelSelector`
- `losses.py` — Adaptive Gaussian heatmap targets, Focal + L1 + GIoU + Presence BCE loss, `decode_centernet`
- `dataset.py` — Multi-object COCO grounding dataset with negative-query sampling & `--holdout-categories`
- `metrics.py` — `AP50`, `AP75`, `mAP50:95`, `Prec@50 / Rec@50`, `neg_fp_rate`
- `viz.py` — 3-panel prediction visualizations & 2×2 training curve dashboard
- `train.py` — Training & evaluation loop (head-only or head + LoRA checkpoints)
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
