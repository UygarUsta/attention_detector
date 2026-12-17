from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from decision_dataset import (
    Ai2dDecisionDataset,
    AOkVqaDecisionDataset,
    CauldronVisionDecisionDataset,
    ChartQaDecisionDataset,
    ClincDecisionDataset,
    CocoScreeningDecisionDataset,
    CustomDecisionJsonlDataset,
    JevDistillSoftDecisionDataset,
    MultiSourceDecisionDataset,
    PopeDecisionDataset,
    ScienceQaDecisionDataset,
    WaveUiActionDecisionDataset,
    WaveUiSetOfMarksDataset,
    decision_identity_collate,
)
from decision_head import Qwen35DecisionEngine


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: Dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def compute_ece(confidences: List[float], corrects: List[float], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(corrects, dtype=np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (mask.mean()) * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)


def _summarize_bucket(records: List[Tuple[float, float, float, float]]) -> Optional[Dict[str, float]]:
    if not records:
        return None
    confs = [r[0] for r in records]
    corrs = [r[1] for r in records]
    nlls = [r[2] for r in records]
    chances = [r[3] for r in records]
    acc = float(sum(corrs) / len(corrs))
    chance = float(sum(chances) / len(chances))
    # Jev Decision Index chance-corrected skill score: (acc - chance) / (1 - chance) * 100, clipped [0, 100]
    skill = max(0.0, min(1.0, (acc - chance) / max(1e-6, 1.0 - chance))) * 100.0
    return {
        "acc": round(acc, 4),
        "skill": round(skill, 2),
        "chance": round(chance, 4),
        "nll": round(float(sum(nlls) / len(nlls)), 4),
        "ece": round(compute_ece(confs, corrs, n_bins=10), 4),
        "n": int(len(records)),
    }


@torch.no_grad()
def evaluate_decision(
    engine: Qwen35DecisionEngine,
    loader: DataLoader,
) -> Tuple[Dict[str, Any], List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]]]:
    """Evaluate a decision loader and also return per-modality (vision vs text-only) raw records."""
    engine.head.eval()
    engine.set_lora_train(False)
    t0 = time.time()
    all_recs: List[Tuple[float, float, float, float]] = []
    vis_recs: List[Tuple[float, float, float, float]] = []
    txt_recs: List[Tuple[float, float, float, float]] = []

    for sample in loader:
        logits = engine.forward_logits(
            question=sample["question"],
            choices=sample["choices"],
            image=sample["image"],
            context=sample["context"],
            enable_backbone_grad=False,
        )
        ans = int(sample["answer"])
        k = max(2, len(sample["choices"]))
        log_p = F.log_softmax(logits.float(), dim=-1)
        probs = torch.exp(log_p)
        pred = int(torch.argmax(probs).item())
        conf = float(probs[pred].item())
        is_ok = 1.0 if pred == ans else 0.0
        nll = float(-log_p[ans].item())

        rec = (conf, is_ok, nll, 1.0 / float(k))
        all_recs.append(rec)
        if sample["image"] is not None:
            vis_recs.append(rec)
        else:
            txt_recs.append(rec)

    dt = time.time() - t0
    summary: Dict[str, Any] = _summarize_bucket(all_recs) or {"acc": 0.0, "skill": 0.0, "chance": 0.25, "nll": 0.0, "ece": 0.0, "n": 0}
    summary["eval_sec"] = round(dt, 1)
    summary["ms_row"] = round((dt * 1000.0) / max(1, len(all_recs)), 1)
    if vis_recs and txt_recs:
        summary["vision"] = _summarize_bucket(vis_recs)
        summary["text"] = _summarize_bucket(txt_recs)
    return summary, vis_recs, txt_recs


def run_all_evals(
    engine: Qwen35DecisionEngine,
    val_loaders: Dict[str, DataLoader],
    prefix: str = "    Val ",
) -> Tuple[Dict[str, Any], Optional[Dict[str, float]], Optional[Dict[str, float]], float]:
    val_res: Dict[str, Any] = {}
    all_vis: List[Tuple[float, float, float, float]] = []
    all_txt: List[Tuple[float, float, float, float]] = []
    vis_skills: List[float] = []
    txt_skills: List[float] = []
    accs: List[float] = []

    for name, vloader in val_loaders.items():
        m, v_recs, t_recs = evaluate_decision(engine, vloader)
        val_res[name] = m
        accs.append(float(m["acc"]))
        all_vis.extend(v_recs)
        all_txt.extend(t_recs)
        if "vision" in m and "text" in m:
            vis_skills.append(float(m["vision"]["skill"]))
            txt_skills.append(float(m["text"]["skill"]))
        elif v_recs and not t_recs:
            vis_skills.append(float(m["skill"]))
        elif t_recs and not v_recs:
            txt_skills.append(float(m["skill"]))

        extra = ""
        if "vision" in m and "text" in m:
            extra = (
                f" [vis={m['vision']['acc']:.3f}/sk={m['vision']['skill']:.1f} ({m['vision']['n']}), "
                f"txt={m['text']['acc']:.3f}/sk={m['text']['skill']:.1f} ({m['text']['n']})]"
            )
        print(
            f"{prefix}{name:10s} | acc={m['acc']:.4f} | skill={m['skill']:5.1f} | nll={m['nll']:.4f} "
            f"| ece={m['ece']:.4f} | {m['ms_row']:5.1f}ms | n={m['n']} ({m['eval_sec']}s){extra}",
            flush=True,
        )

    vis_sum = _summarize_bucket(all_vis)
    txt_sum = _summarize_bucket(all_txt)
    if vis_sum is not None and vis_skills:
        vis_sum["macro_skill"] = round(float(sum(vis_skills) / len(vis_skills)), 2)
    if txt_sum is not None and txt_skills:
        txt_sum["macro_skill"] = round(float(sum(txt_skills) / len(txt_skills)), 2)

    mean_acc = float(sum(accs) / len(accs)) if accs else 0.0
    if vis_sum is not None:
        print(
            f"{prefix}VISION ALL | acc={vis_sum['acc']:.4f} | skill={vis_sum.get('macro_skill', vis_sum['skill']):5.1f} "
            f"| nll={vis_sum['nll']:.4f} | ece={vis_sum['ece']:.4f} | n={vis_sum['n']}",
            flush=True,
        )
    if txt_sum is not None:
        print(
            f"{prefix}TEXT   ALL | acc={txt_sum['acc']:.4f} | skill={txt_sum.get('macro_skill', txt_sum['skill']):5.1f} "
            f"| nll={txt_sum['nll']:.4f} | ece={txt_sum['ece']:.4f} | n={txt_sum['n']}",
            flush=True,
        )
    return val_res, vis_sum, txt_sum, mean_acc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Isolated System-1 Multimodal Decision Model on Qwen/Qwen3.5-2B")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    p.add_argument("--min-pixels", type=int, default=256 * 256)
    p.add_argument("--max-pixels", type=int, default=512 * 512)
    p.add_argument("--head-type", type=str, default="role_mixer", choices=["role_mixer", "lm_readout", "frozen_lm_head"])
    p.add_argument("--bidirectional-full-attn", action="store_true", help="Non-causal full_attention layers for System-1 prefill")
    p.add_argument("--gradient-checkpointing", action="store_true", help="Enable LM gradient checkpointing so all 24 LM layers fit in 12 GB VRAM")
    p.add_argument("--head-width", type=int, default=256)
    p.add_argument("--head-layers", type=int, default=2)
    p.add_argument("--head-dropout", type=float, default=0.1)

    p.add_argument("--use-lora", action="store_true", help="Enable isolated Decision LoRA on Qwen LM layers")
    p.add_argument("--lora-scope", type=str, default="full_attn", choices=["full_attn", "all_lm"])
    p.add_argument("--lora-start-layer", type=int, default=0, help="Starting LM layer index for --lora-scope all_lm")
    p.add_argument("--lora-layers", type=int, nargs="+", default=[7, 11, 15, 19, 23])
    p.add_argument("--train-max-context-tokens", type=int, default=2048, help="Max text context tokens during training to prevent VRAM spill")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])

    # Training datasets & mix weights
    p.add_argument("--aokvqa-train", type=str, nargs="*", default=[])
    p.add_argument("--aokvqa-weight", type=float, default=0.30)
    p.add_argument("--scienceqa-train", type=str, nargs="*", default=[])
    p.add_argument("--scienceqa-weight", type=float, default=0.20)
    p.add_argument("--coco-screen-json", type=str, default=None)
    p.add_argument("--coco-screen-img-dir", type=str, default=None)
    p.add_argument("--coco-screen-weight", type=float, default=0.15)
    p.add_argument("--waveui-train", type=str, nargs="*", default=[])
    p.add_argument("--waveui-weight", type=float, default=0.20)
    p.add_argument("--waveui-som-train", type=str, nargs="*", default=[])
    p.add_argument("--waveui-som-weight", type=float, default=0.14)
    p.add_argument("--ai2d-train", type=str, nargs="*", default=[])
    p.add_argument("--ai2d-weight", type=float, default=0.08)
    p.add_argument("--chartqa-train", type=str, nargs="*", default=[])
    p.add_argument("--chartqa-weight", type=float, default=0.10)
    p.add_argument("--cauldron-train", type=str, nargs="*", default=[])
    p.add_argument("--cauldron-weight", type=float, default=0.22)
    p.add_argument("--clinc-train", type=str, nargs="*", default=[])
    p.add_argument("--clinc-weight", type=float, default=0.15)
    p.add_argument("--clinc-max-k", type=int, default=10)
    p.add_argument("--custom-train", type=str, nargs="*", default=[])
    p.add_argument("--custom-weight", type=float, default=0.15)
    p.add_argument("--jev-distill-train", type=str, nargs="*", default=[], help="Soft-target JSONL files (e.g. SargeDev/jev-distill-corpus-v3)")
    p.add_argument("--jev-distill-weight", type=float, default=0.30)

    # Validation datasets
    p.add_argument("--aokvqa-val", type=str, nargs="*", default=[])
    p.add_argument("--scienceqa-val", type=str, nargs="*", default=[])
    p.add_argument("--pope-val", type=str, nargs="*", default=[])
    p.add_argument("--clinc-val", type=str, nargs="*", default=[])
    p.add_argument("--waveui-val", type=str, nargs="*", default=[])
    p.add_argument("--waveui-som-val", type=str, nargs="*", default=[])
    p.add_argument("--custom-val", type=str, nargs="*", default=[])
    p.add_argument("--max-val-per-ds", type=int, default=300)

    # Schedule & checkpointing
    p.add_argument("--max-train-samples", type=int, default=8000)
    p.add_argument("--resample-each-epoch", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lora-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--brier-weight", type=float, default=0.0, help="Brier calibration loss weight (e.g. 0.5 for CoCo-style calibration)")
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--max-grad-norm", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-ckpt", type=str, default=None, help="Warm-start decision head (+ optional LoRA) weights")
    p.add_argument("--resume", type=str, default=None, help="Resume exact epoch/step/optimizer state from last.pt")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--output-dir", type=str, default="runs/qwen35_decision_v1")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_config = {
        "model_id": args.model_id,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "head_type": args.head_type,
        "bidirectional_full_attn": bool(args.bidirectional_full_attn),
        "head_width": args.head_width,
        "head_layers": args.head_layers,
        "use_lora": bool(args.use_lora),
        "lora_scope": args.lora_scope,
        "lora_start_layer": int(args.lora_start_layer),
        "lora_layers": list(args.lora_layers),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_targets": list(args.lora_targets),
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump({"model": model_config, "args": vars(args)}, f, indent=2)

    print(
        f"[Init] Loading Qwen3.5 Decision Engine ({args.model_id}, head={args.head_type}, "
        f"bidir={args.bidirectional_full_attn}, use_lora={args.use_lora}/{args.lora_scope}) ...",
        flush=True,
    )
    engine = Qwen35DecisionEngine(
        model_id=args.model_id,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        device="cuda",
        dtype=torch.bfloat16,
        use_lora=args.use_lora,
        lora_scope=args.lora_scope,
        lora_start_layer=args.lora_start_layer,
        lora_layers=args.lora_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets,
        head_type=args.head_type,
        bidirectional_full_attn=args.bidirectional_full_attn,
        gradient_checkpointing=args.gradient_checkpointing,
        head_width=args.head_width,
        head_layers=args.head_layers,
        head_dropout=args.head_dropout,
    )

    head_params = [p for p in engine.head.parameters() if p.requires_grad]
    lora_params = engine.lora_parameters()
    n_head = sum(p.numel() for p in head_params)
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"[Init] Decision Engine ready | head={n_head/1e6:.2f}M ({args.head_type}) "
        f"| lora={n_lora/1e6:.2f}M (scope={args.lora_scope}, mods={len(engine.lora_modules)}) "
        f"| bidir={args.bidirectional_full_attn} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    param_groups = [{"params": head_params, "lr": args.lr, "base_lr": args.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr})
    all_trainable = head_params + lora_params
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    start_epoch = 0
    resume_step = 0
    resumed_opt_step: Optional[int] = None
    resumed_global_sample: Optional[int] = None
    best_score = -1.0

    if args.init_ckpt and args.resume:
        raise ValueError("Specify either --init-ckpt or --resume, not both.")
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cuda")
        engine.head.load_state_dict(ck["decision_head_state_dict"], strict=False)
        if args.use_lora and "decision_lora_state_dict" in ck:
            engine.load_lora_state_dict(ck["decision_lora_state_dict"])
        print(f"[Init] Warm-started from {args.init_ckpt}", flush=True)
    if args.resume:
        ck = torch.load(args.resume, map_location="cuda")
        engine.head.load_state_dict(ck["decision_head_state_dict"])
        if args.use_lora and "decision_lora_state_dict" in ck:
            engine.load_lora_state_dict(ck["decision_lora_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        resume_step = int(ck.get("resume_step", 0))
        resumed_opt_step = ck.get("global_opt_step")
        resumed_global_sample = ck.get("global_sample")
        best_score = float(ck.get("best_score", -1.0))
        print(
            f"[Init] Resumed from {args.resume} "
            f"(epoch={start_epoch + 1 if resume_step > 0 else start_epoch}, resume_step={resume_step}, best={best_score:.4f})",
            flush=True,
        )

    # Build validation loaders
    val_loaders: Dict[str, DataLoader] = {}
    mv = args.max_val_per_ds if args.max_val_per_ds > 0 else None
    if args.aokvqa_val:
        ds = AOkVqaDecisionDataset(args.aokvqa_val, max_samples=mv, seed=args.seed + 11, shuffle_choices=False)
        val_loaders["aokvqa"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)
    if args.scienceqa_val:
        ds = ScienceQaDecisionDataset(args.scienceqa_val, max_samples=mv, seed=args.seed + 13, shuffle_choices=False)
        val_loaders["scienceqa"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)
    if args.pope_val:
        ds = PopeDecisionDataset(args.pope_val, max_samples=mv, seed=args.seed + 17, shuffle_choices=False)
        val_loaders["pope"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)
    if args.clinc_val:
        ds = ClincDecisionDataset(args.clinc_val, max_samples=mv, num_choices=6, seed=args.seed + 19, shuffle_choices=False)
        val_loaders["clinc"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)
    if args.waveui_val:
        ds = WaveUiActionDecisionDataset(args.waveui_val, max_samples=mv, num_choices=4, seed=args.seed + 23, shuffle_choices=False)
        val_loaders["waveui"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)
    if args.waveui_som_val:
        ds = WaveUiSetOfMarksDataset(args.waveui_som_val, max_samples=mv, seed=args.seed + 29)
        val_loaders["waveui_som"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)
    if args.custom_val:
        ds = CustomDecisionJsonlDataset(args.custom_val, max_samples=mv, seed=args.seed + 31, shuffle_choices=False)
        val_loaders["text_v2"] = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=decision_identity_collate)

    print("[Data] Val sets:", {k: len(v.dataset) for k, v in val_loaders.items()}, flush=True)

    if args.eval_only:
        res_all, vis_sum, txt_sum, mean_acc = run_all_evals(engine, val_loaders, prefix="[Eval] ")
        payload = {
            "mean_acc": round(mean_acc, 4),
            "vision_summary": vis_sum,
            "text_summary": txt_sum,
            "datasets": res_all,
        }
        with (out_dir / "eval_metrics.json").open("w", encoding="utf-8") as ef:
            json.dump(payload, ef, indent=2)
        return

    # Build multi-source training dataset
    sources: List[Tuple[str, torch.utils.data.Dataset, float]] = []
    ep_n = args.max_train_samples
    if args.aokvqa_train and args.aokvqa_weight > 0:
        sources.append(("aokvqa", AOkVqaDecisionDataset(args.aokvqa_train, max_samples=max(1, int(ep_n * args.aokvqa_weight)), seed=args.seed + 1, resample_each_epoch=args.resample_each_epoch), args.aokvqa_weight))
    if args.scienceqa_train and args.scienceqa_weight > 0:
        sources.append(("scienceqa", ScienceQaDecisionDataset(args.scienceqa_train, max_samples=max(1, int(ep_n * args.scienceqa_weight)), seed=args.seed + 2, resample_each_epoch=args.resample_each_epoch), args.scienceqa_weight))
    if args.coco_screen_json and args.coco_screen_img_dir and args.coco_screen_weight > 0:
        sources.append(("coco_screen", CocoScreeningDecisionDataset(args.coco_screen_json, args.coco_screen_img_dir, max_samples=max(1, int(ep_n * args.coco_screen_weight)), seed=args.seed + 3, resample_each_epoch=args.resample_each_epoch), args.coco_screen_weight))
    if args.waveui_train and args.waveui_weight > 0:
        sources.append(("waveui", WaveUiActionDecisionDataset(args.waveui_train, max_samples=max(1, int(ep_n * args.waveui_weight)), num_choices=8, seed=args.seed + 4, resample_each_epoch=args.resample_each_epoch), args.waveui_weight))
    if args.waveui_som_train and args.waveui_som_weight > 0:
        sources.append(("waveui_som", WaveUiSetOfMarksDataset(args.waveui_som_train, max_samples=max(1, int(ep_n * args.waveui_som_weight)), seed=args.seed + 7, resample_each_epoch=args.resample_each_epoch), args.waveui_som_weight))
    if args.ai2d_train and args.ai2d_weight > 0:
        sources.append(("ai2d", Ai2dDecisionDataset(args.ai2d_train, max_samples=max(1, int(ep_n * args.ai2d_weight)), seed=args.seed + 8, resample_each_epoch=args.resample_each_epoch), args.ai2d_weight))
    if args.chartqa_train and args.chartqa_weight > 0:
        sources.append(("chartqa", ChartQaDecisionDataset(args.chartqa_train, max_samples=max(1, int(ep_n * args.chartqa_weight)), seed=args.seed + 9, resample_each_epoch=args.resample_each_epoch), args.chartqa_weight))
    if args.cauldron_train and args.cauldron_weight > 0:
        sources.append(("cauldron", CauldronVisionDecisionDataset(args.cauldron_train, max_samples=max(1, int(ep_n * args.cauldron_weight)), seed=args.seed + 10, resample_each_epoch=args.resample_each_epoch), args.cauldron_weight))
    if args.clinc_train and args.clinc_weight > 0:
        sources.append(("clinc", ClincDecisionDataset(args.clinc_train, max_samples=max(1, int(ep_n * args.clinc_weight)), num_choices=args.clinc_max_k, seed=args.seed + 5, resample_each_epoch=args.resample_each_epoch), args.clinc_weight))
    if args.custom_train and args.custom_weight > 0:
        sources.append(("custom", CustomDecisionJsonlDataset(args.custom_train, max_samples=max(1, int(ep_n * args.custom_weight)), seed=args.seed + 6, resample_each_epoch=args.resample_each_epoch), args.custom_weight))
    if args.jev_distill_train and args.jev_distill_weight > 0:
        sources.append(("jev_distill", JevDistillSoftDecisionDataset(args.jev_distill_train, max_samples=max(1, int(ep_n * args.jev_distill_weight)), seed=args.seed + 11, resample_each_epoch=args.resample_each_epoch), args.jev_distill_weight))

    train_ds = MultiSourceDecisionDataset(sources=sources, epoch_samples=ep_n, seed=args.seed)
    w_tot = sum(w for _, _, w in train_ds.sources)
    desc = ", ".join(f"{n}={w/w_tot:.0%} (pool={len(getattr(d, 'all_samples', d))})" for n, d, w in train_ds.sources)
    print(f"[Data] Multi-Source Decision Train/epoch: {len(train_ds)} | {desc}", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.grad_accum))
    total_opt_steps = steps_per_epoch * args.epochs
    global_opt_step = int(resumed_opt_step) if resumed_opt_step is not None else (start_epoch * steps_per_epoch + resume_step // args.grad_accum)
    global_sample = int(resumed_global_sample) if resumed_global_sample is not None else (start_epoch * len(train_ds) + resume_step)

    history: List[Dict[str, Any]] = []
    metrics_path = out_dir / "metrics.json"
    step_log_path = out_dir / "train_steps.jsonl"
    if args.resume and metrics_path.exists():
        try:
            history = [r for r in json.loads(metrics_path.read_text(encoding="utf-8")) if int(r.get("epoch", 0)) <= start_epoch]
        except Exception:
            pass

    def build_ckpt(ep_val: int, r_step: int, gs: int, val_res: Optional[Dict[str, Any]] = None, bscore: Optional[float] = None, inc_opt: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "epoch": ep_val,
            "resume_step": r_step,
            "global_opt_step": global_opt_step,
            "global_sample": gs,
            "decision_head_state_dict": engine.head.state_dict(),
            "head_config": engine.head.config_dict(),
            "model_config": model_config,
            "best_score": best_score if bscore is None else bscore,
        }
        if args.use_lora:
            payload["decision_lora_state_dict"] = engine.lora_state_dict()
        if val_res is not None:
            payload["val_metrics"] = val_res
        if inc_opt:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        return payload

    stop_state = {"requested": False, "sig_count": 0}

    def _on_sig(signum, _frame):
        stop_state["sig_count"] += 1
        if stop_state["sig_count"] == 1:
            stop_state["requested"] = True
            print(f"\n[Signal {signum}] Graceful stop requested — saving exact checkpoint after current optimizer step.", flush=True)
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        n_ep = len(train_ds)
        indices = list(range(n_ep))
        random.Random(args.seed + epoch * 7919).shuffle(indices)
        skip = resume_step if epoch == start_epoch else 0
        if skip >= n_ep:
            skip = 0
        if skip > 0:
            print(f"[Resume] Epoch {epoch+1}/{args.epochs}: skipping first {skip}/{n_ep} samples", flush=True)

        loader = DataLoader(
            Subset(train_ds, indices[skip:]),
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=decision_identity_collate,
        )

        engine.head.train()
        engine.set_lora_train(args.use_lora)
        optimizer.zero_grad(set_to_none=True)

        run_loss = 0.0
        run_acc = 0.0
        win_n = 0
        t_ep = time.time()
        t_win = time.time()
        next_save = ((skip // args.save_every) + 1) * args.save_every if args.save_every > 0 else 0

        oom_skips = 0
        nan_skips = 0
        for step_idx, sample in enumerate(loader, start=skip + 1):
            try:
                logits = engine.forward_logits(
                    question=sample["question"],
                    choices=sample["choices"],
                    image=sample["image"],
                    context=sample["context"],
                    enable_backbone_grad=args.use_lora,
                    max_context_tokens=args.train_max_context_tokens,
                )
                if sample.get("soft_target") is not None:
                    soft_t = torch.tensor(sample["soft_target"], dtype=torch.float32, device=logits.device).clamp(min=1e-6)
                    soft_t = soft_t / soft_t.sum()
                    log_p = F.log_softmax(logits.float(), dim=-1)
                    ce_loss = -(soft_t * (log_p - torch.log(soft_t))).sum()
                    if args.brier_weight > 0.0:
                        probs_b = F.softmax(logits.float(), dim=-1)
                        brier = ((probs_b - soft_t) ** 2).sum()
                        loss = ce_loss + float(args.brier_weight) * brier
                    else:
                        loss = ce_loss
                else:
                    target = torch.tensor([int(sample["answer"])], dtype=torch.long, device=logits.device)
                    ce_loss = F.cross_entropy(logits.unsqueeze(0), target, label_smoothing=args.label_smoothing)
                    if args.brier_weight > 0.0:
                        probs_b = F.softmax(logits.float(), dim=-1)
                        one_hot = F.one_hot(target.squeeze(0), num_classes=logits.shape[0]).float()
                        brier = ((probs_b - one_hot) ** 2).sum()
                        loss = ce_loss + float(args.brier_weight) * brier
                    else:
                        loss = ce_loss
                if not torch.isfinite(loss):
                    nan_skips += 1
                    print(f"[Warn] Non-finite loss at ep={epoch+1} step={step_idx} (skip #{nan_skips})", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    continue
                (loss / float(args.grad_accum)).backward()
            except torch.cuda.OutOfMemoryError:
                oom_skips += 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(
                    f"[Warn] CUDA OOM at ep={epoch+1} step={step_idx} "
                    f"(source={sample.get('source')}, K={len(sample.get('choices', []))}, skip #{oom_skips})",
                    flush=True,
                )
                if oom_skips >= 25:
                    raise RuntimeError("Too many CUDA OOMs in a single epoch (>=25); aborting.")
                continue

            pred = int(torch.argmax(logits.detach()).item())
            run_loss += float(loss.item())
            run_acc += 1.0 if pred == int(sample["answer"]) else 0.0
            win_n += 1

            is_update = (step_idx % args.grad_accum == 0) or (step_idx == n_ep)
            if is_update and win_n > 0:
                for pg in optimizer.param_groups:
                    pg["lr"] = get_lr(global_opt_step, total_opt_steps, pg["base_lr"], args.warmup_steps)
                torch.nn.utils.clip_grad_norm_(all_trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if (step_idx % args.log_every == 0 or step_idx == n_ep or (stop_state["requested"] and is_update)) and win_n > 0:
                dt = max(time.time() - t_win, 1e-6)
                ips = win_n / dt
                lr_now = optimizer.param_groups[0]["lr"]
                global_sample = epoch * n_ep + step_idx
                temp_now = float(engine.head.temperature().item())
                srec = {
                    "epoch": epoch + 1,
                    "step": step_idx,
                    "global_sample": global_sample,
                    "loss": round(run_loss / win_n, 4),
                    "acc": round(run_acc / win_n, 4),
                    "temp": round(temp_now, 3),
                    "lr": lr_now,
                    "ips": round(ips, 2),
                }
                with step_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(srec) + "\n")
                print(
                    f"Epoch {epoch+1}/{args.epochs} [{step_idx}/{n_ep}] "
                    f"loss={srec['loss']:.4f} | acc={srec['acc']:.3f} | T={temp_now:.2f} | "
                    f"lr={lr_now:.2e} | {ips:.2f} ex/s | peakVRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )
                run_loss = 0.0
                run_acc = 0.0
                win_n = 0
                t_win = time.time()

            if is_update and stop_state["requested"]:
                cur_gs = epoch * n_ep + step_idx
                atomic_torch_save(
                    build_ckpt(epoch if step_idx < n_ep else epoch + 1, step_idx if step_idx < n_ep else 0, cur_gs, inc_opt=True),
                    out_dir / "last.pt",
                )
                print(f"[GracefulStop] Saved exact checkpoint at Epoch {epoch+1} step {step_idx}/{n_ep}", flush=True)
                stopped_early = True
                break

            if args.save_every > 0 and is_update and step_idx < n_ep and step_idx >= next_save:
                cur_gs = epoch * n_ep + step_idx
                atomic_torch_save(build_ckpt(epoch, step_idx, cur_gs, inc_opt=True), out_dir / "last.pt")
                print(f"    -> [Checkpoint] Saved mid-epoch last.pt at Epoch {epoch+1} step {step_idx}/{n_ep}", flush=True)
                while next_save <= step_idx:
                    next_save += args.save_every

        if stopped_early:
            break
        resume_step = 0
        train_sec = time.time() - t_ep

        val_res, vis_sum, txt_sum, mean_acc = run_all_evals(engine, val_loaders, prefix="    Val ")
        v_str = f"{vis_sum['acc']:.4f}" if vis_sum else "N/A"
        t_str = f"{txt_sum['acc']:.4f}" if txt_sum else "N/A"
        print(
            f"=== Epoch {epoch+1} Done ({train_sec:.1f}s) | Mean Acc={mean_acc:.4f} "
            f"| Vision Acc={v_str} | Text Acc={t_str} | T={engine.head.temperature().item():.3f} ===",
            flush=True,
        )

        history.append(
            {
                "epoch": epoch + 1,
                "train_sec": round(train_sec, 1),
                "mean_acc": round(mean_acc, 4),
                "vision_summary": vis_sum,
                "text_summary": txt_sum,
                "val": val_res,
            }
        )
        with metrics_path.open("w", encoding="utf-8") as mf:
            json.dump(history, mf, indent=2)

        end_gs = (epoch + 1) * n_ep
        ckpt_base = build_ckpt(epoch + 1, 0, end_gs, val_res=val_res, bscore=max(best_score, mean_acc), inc_opt=False)
        if mean_acc > best_score:
            best_score = mean_acc
            atomic_torch_save(ckpt_base, out_dir / "best.pt")
            print(f"    -> Saved new best decision checkpoint (mean_acc={best_score:.4f})", flush=True)
        ckpt_last = dict(ckpt_base)
        ckpt_last["optimizer_state_dict"] = optimizer.state_dict()
        atomic_torch_save(ckpt_last, out_dir / "last.pt")

    print(f"[Done] Best Mean Val Acc={best_score:.4f} | Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
