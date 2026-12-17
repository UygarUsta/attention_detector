from __future__ import annotations

import glob
import torch
import torch.nn.functional as F

from decision_dataset import (
    AOkVqaDecisionDataset,
    ClincDecisionDataset,
    CocoScreeningDecisionDataset,
    MultiSourceDecisionDataset,
    PopeDecisionDataset,
    ScienceQaDecisionDataset,
    WaveUiActionDecisionDataset,
)
from decision_head import CompiledDecisionSpans, RoleMixerDecisionHead, pool_role_features


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Verify RoleMixerDecisionHead permutation invariance & arbitrary choice count K
    head = RoleMixerDecisionHead(hidden_size=2048, width=256, num_layers=2, dropout=0.0).to(device).eval()
    n_params = sum(p.numel() for p in head.parameters())
    hidden = torch.randn(1, 64, 2048, device=device)
    spans_a = CompiledDecisionSpans(
        context_span=(0, 20),
        instruction_span=(20, 32),
        candidate_spans=[(33, 38), (39, 45), (46, 52), (53, 60)],
        decision_pos=63,
    )
    feats_a = pool_role_features(hidden, spans_a)
    logits_a = head(feats_a)
    assert logits_a.shape == (4,)

    # Permute candidate rows -> logits must permute identically (strict order invariance)
    perm = [2, 0, 3, 1]
    spans_b = CompiledDecisionSpans(
        context_span=spans_a.context_span,
        instruction_span=spans_a.instruction_span,
        candidate_spans=[spans_a.candidate_spans[i] for i in perm],
        decision_pos=spans_a.decision_pos,
    )
    logits_b = head(pool_role_features(hidden, spans_b))
    diff = (logits_b - logits_a[perm]).abs().max().item()
    assert diff < 1e-5, f"Expected permutation invariance, got diff={diff}"

    # Verify gradient flow on arbitrary K=7 choices
    head.train()
    feats_7 = torch.randn(7, 4, 2048, device=device)
    l7 = head(feats_7)
    loss = F.cross_entropy(l7.unsqueeze(0), torch.tensor([3], device=device))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in head.parameters())
    print(f"[OK] RoleMixerDecisionHead | params={n_params/1e6:.2f}M | perm_diff={diff:.7f} | K=7 loss={loss.item():.3f}")

    # 2. Verify all downloaded decision datasets on disk
    aok_tr = sorted(glob.glob("/mnt/d/Datasets/decision/aokvqa/data/train-*.parquet"))
    aok_va = sorted(glob.glob("/mnt/d/Datasets/decision/aokvqa/data/validation-*.parquet"))
    sqa_tr = sorted(glob.glob("/mnt/d/Datasets/decision/scienceqa/data/train-*.parquet"))
    pope_adv = sorted(glob.glob("/mnt/d/Datasets/decision/pope/Full/adversarial-*.parquet"))
    clinc_tr = sorted(glob.glob("/mnt/d/Datasets/decision/clinc_oos/plus/train-*.parquet"))
    wave_tr = sorted(glob.glob("/mnt/d/Datasets/wave_ui/data/train-*.parquet"))

    if aok_tr and sqa_tr and pope_adv and clinc_tr and wave_tr:
        d_aok = AOkVqaDecisionDataset(aok_tr, max_samples=500)
        d_sqa = ScienceQaDecisionDataset(sqa_tr, max_samples=500)
        d_pope = PopeDecisionDataset(pope_adv, max_samples=300)
        d_clinc = ClincDecisionDataset(clinc_tr, max_samples=500)
        d_wave = WaveUiActionDecisionDataset(wave_tr[:4], max_samples=500)
        d_coco = CocoScreeningDecisionDataset(
            "/mnt/d/Datasets/coco_instances_minitrain2017.json",
            "/mnt/d/Datasets/coco_mini_train/train_images",
            max_samples=500,
        )

        ms = MultiSourceDecisionDataset(
            [("aok", d_aok, 0.30), ("sqa", d_sqa, 0.20), ("coco", d_coco, 0.15), ("wave", d_wave, 0.20), ("clinc", d_clinc, 0.15)],
            epoch_samples=100,
        )
        assert len(ms) == 100
        for tag, ds in [("A-OKVQA", d_aok), ("ScienceQA", d_sqa), ("POPE-Adv", d_pope), ("CLINC", d_clinc), ("WaveUI", d_wave), ("COCO-Scr", d_coco)]:
            ex = ds[0]
            assert 0 <= ex["answer"] < len(ex["choices"])
            im_info = ex["image"].size if ex["image"] is not None else "text-only"
            print(
                f"[OK] {tag:9s} | pool={len(ds.all_samples):5d} | img={str(im_info):12s} | "
                f"K={len(ex['choices'])} | ans={ex['answer']} | Q={ex['question'][:55]!r}"
            )


if __name__ == "__main__":
    main()
