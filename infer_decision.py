from __future__ import annotations

import argparse
import json
from typing import Optional

from PIL import Image
import torch

from decision_head import Qwen35DecisionEngine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-pass System-1 Multimodal Decision Inference (Qwen3.5-2B)")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained decision checkpoint (.pt)")
    p.add_argument("--image", type=str, default=None, help="Optional input image path (omit for text-only decision)")
    p.add_argument("--context", type=str, default=None, help="Optional text context")
    p.add_argument("--question", type=str, required=True, help="Decision question / prompt")
    p.add_argument("--choices", type=str, nargs="+", required=True, help='Candidate choices (e.g. "Yes" "No" "Uncertain")')
    p.add_argument("--max-pixels", type=int, default=None, help="Optional max_pixels override")
    p.add_argument("--escalate-entropy", type=float, default=0.65)
    p.add_argument("--escalate-conf", type=float, default=0.55)
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cuda")
    mcfg = ckpt["model_config"]

    engine = Qwen35DecisionEngine(
        model_id=mcfg["model_id"],
        min_pixels=mcfg.get("min_pixels", 256 * 256),
        max_pixels=mcfg.get("max_pixels", 512 * 512),
        device="cuda",
        dtype=torch.bfloat16,
        use_lora=bool(mcfg.get("use_lora", False)),
        lora_layers=mcfg.get("lora_layers", [7, 11, 15, 19, 23]),
        lora_rank=int(mcfg.get("lora_rank", 16)),
        lora_alpha=float(mcfg.get("lora_alpha", 32.0)),
        lora_dropout=0.0,
        lora_targets=mcfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        head_width=int(mcfg.get("head_width", 256)),
        head_layers=int(mcfg.get("head_layers", 2)),
        head_dropout=0.0,
    ).eval()
    engine.head.load_state_dict(ckpt["decision_head_state_dict"])
    if mcfg.get("use_lora", False) and "decision_lora_state_dict" in ckpt:
        engine.load_lora_state_dict(ckpt["decision_lora_state_dict"])
        engine.set_lora_train(False)

    img: Optional[Image.Image] = Image.open(args.image).convert("RGB") if args.image else None
    res = engine.decide(
        question=args.question,
        choices=args.choices,
        image=img,
        context=args.context,
        max_pixels=args.max_pixels,
        escalate_entropy_thresh=args.escalate_entropy,
        escalate_conf_thresh=args.escalate_conf,
    )

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print(
        f'Decision: [{res["choice_index"] + 1}] "{res["choice"]}" '
        f'| conf={res["confidence"]:.3f} | norm_entropy={res["norm_entropy"]:.3f} '
        f'| escalate_s2={res["escalate_to_system2"]} | latency={res["latency_ms"]} ms'
    )
    for r in res["ranked"]:
        print(f'  [{r["index"] + 1}] {r["prob"]:6.2%}  {r["choice"]}')


if __name__ == "__main__":
    main()
