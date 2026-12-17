from __future__ import annotations

from collections import OrderedDict, defaultdict
import glob
import io
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset


def _expand_patterns(paths: Sequence[str]) -> List[str]:
    out: List[str] = []
    for p in paths:
        if any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p, recursive=True)))
        elif os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True)))
        else:
            out.append(p)
    return out


def _shuffle_choices(
    choices: Sequence[str],
    answer: int,
    rng: random.Random,
    do_shuffle: bool,
) -> Tuple[List[str], int]:
    ch_list = [str(c).strip() for c in choices]
    if not do_shuffle or len(ch_list) <= 1:
        return ch_list, int(answer)
    order = list(range(len(ch_list)))
    rng.shuffle(order)
    new_choices = [ch_list[i] for i in order]
    new_ans = order.index(int(answer))
    return new_choices, new_ans


class _LazyParquetImageMixin:
    def _init_rg_cache(self, max_rg_cache: int = 4) -> None:
        self._max_rg_cache = max(1, int(max_rg_cache))
        self._rg_cache: "OrderedDict[Tuple[int, int], List[Optional[bytes]]]" = OrderedDict()

    def _load_img(self, parquet_files: Sequence[str], f_idx: int, rg_idx: int, r_idx: int) -> Optional[Image.Image]:
        import pyarrow.parquet as pq

        key = (f_idx, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is None:
            pf = pq.ParquetFile(parquet_files[f_idx])
            col = pf.read_row_group(rg_idx, columns=["image"])["image"].to_pylist()
            cached = [(it["bytes"] if isinstance(it, dict) and it.get("bytes") else None) for it in col]
            self._rg_cache[key] = cached
            if len(self._rg_cache) > self._max_rg_cache:
                self._rg_cache.popitem(last=False)
        else:
            self._rg_cache.move_to_end(key)

        raw = cached[r_idx]
        if raw is None:
            return None
        return Image.open(io.BytesIO(raw)).convert("RGB")


class AOkVqaDecisionDataset(_LazyParquetImageMixin, Dataset):
    """4-choice visual commonsense reasoning from `HuggingFaceM4/A-OKVQA` parquets."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)
        self._init_rg_cache(4)

        samples: List[Dict[str, Any]] = []
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["question", "choices", "correct_choice_idx"])
                qs = tbl["question"].to_pylist()
                chs = tbl["choices"].to_pylist()
                anss = tbl["correct_choice_idx"].to_pylist()
                for r_idx, (q, ch, ans) in enumerate(zip(qs, chs, anss)):
                    if ans is None or not q or not ch or len(ch) < 2:
                        continue
                    ans_i = int(ans)
                    if not (0 <= ans_i < len(ch)):
                        continue
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "question": str(q).strip(),
                            "choices": [str(c).strip() for c in ch],
                            "answer": ans_i,
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 101)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 101 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        choices, ans = _shuffle_choices(rec["choices"], rec["answer"], self._rng, self.shuffle_choices)
        return {
            "image": img,
            "context": None,
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "aokvqa",
        }


class ScienceQaDecisionDataset(_LazyParquetImageMixin, Dataset):
    """Multimodal + text multiple-choice reasoning from `derek-thomas/ScienceQA` parquets."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        only_with_image: bool = False,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)
        self._init_rg_cache(3)

        samples: List[Dict[str, Any]] = []
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                cols = ["question", "choices", "answer", "hint"]
                if only_with_image:
                    cols.append("image")
                tbl = pf.read_row_group(rg_idx, columns=cols)
                qs = tbl["question"].to_pylist()
                chs = tbl["choices"].to_pylist()
                anss = tbl["answer"].to_pylist()
                hints = tbl["hint"].to_pylist()
                imgs = tbl["image"].to_pylist() if only_with_image else [True] * tbl.num_rows
                for r_idx, (q, ch, ans, hnt, im_flag) in enumerate(zip(qs, chs, anss, hints, imgs)):
                    if only_with_image and not (isinstance(im_flag, dict) and im_flag.get("bytes")):
                        continue
                    if ans is None or not q or not ch or len(ch) < 2:
                        continue
                    ans_i = int(ans)
                    if not (0 <= ans_i < len(ch)):
                        continue
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "context": str(hnt or "").strip()[:300] or None,
                            "question": str(q).strip()[:350],
                            "choices": [str(c).strip() for c in ch],
                            "answer": ans_i,
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 211)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 211 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        choices, ans = _shuffle_choices(rec["choices"], rec["answer"], self._rng, self.shuffle_choices)
        return {
            "image": img,
            "context": rec["context"],
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "scienceqa",
        }


class PopeDecisionDataset(_LazyParquetImageMixin, Dataset):
    """Visual Yes/No object verification benchmark from `lmms-lab/POPE` parquets."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        shuffle_choices: bool = False,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.shuffle_choices = bool(shuffle_choices)
        self._init_rg_cache(3)

        samples: List[Dict[str, Any]] = []
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["question", "answer"])
                for r_idx, (q, ans) in enumerate(zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist())):
                    a = str(ans or "").strip().lower()
                    if a not in {"yes", "no"}:
                        continue
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "question": str(q).strip(),
                            "choices": ["Yes", "No"],
                            "answer": 0 if a == "yes" else 1,
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 307)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        choices, ans = _shuffle_choices(rec["choices"], rec["answer"], self._rng, self.shuffle_choices)
        return {
            "image": img,
            "context": None,
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "pope",
        }


class ClincDecisionDataset(Dataset):
    """Text intent routing & out-of-scope abstention from `clinc/clinc_oos` parquets.

    For each user utterance, constructs a dynamic 6-choice routing menu (true intent + 4 random
    distractor intents + explicit 'out of scope / none of the above' option when not already included).
    """

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        num_choices: int = 6,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.num_choices = max(3, int(num_choices))
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)

        intent_names: List[str] = []
        samples: List[Dict[str, Any]] = []
        for pf_path in self.parquet_files:
            pf = pq.ParquetFile(pf_path)
            if not intent_names and pf.schema_arrow.metadata and b"huggingface" in pf.schema_arrow.metadata:
                meta = json.loads(pf.schema_arrow.metadata[b"huggingface"].decode())
                intent_names = meta.get("info", {}).get("features", {}).get("intent", {}).get("names", [])
            tbl = pf.read(columns=["text", "intent"])
            for txt, iid in zip(tbl["text"].to_pylist(), tbl["intent"].to_pylist()):
                t = str(txt or "").strip()
                if not t or iid is None:
                    continue
                samples.append({"text": t, "intent_id": int(iid)})

        if not intent_names:
            max_id = max((s["intent_id"] for s in samples), default=0)
            intent_names = [f"intent_{i}" for i in range(max_id + 1)]

        self.intent_labels = [
            ("out of scope / none of the above" if nm == "oos" else nm.replace("_", " "))
            for nm in intent_names
        ]
        self.oos_id = intent_names.index("oos") if "oos" in intent_names else -1
        self._in_scope_ids = [i for i in range(len(self.intent_labels)) if i != self.oos_id]

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 401)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 401 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        rng = self._rng if self.shuffle_choices else random.Random(self._base_seed + idx * 31)
        true_id = rec["intent_id"]

        chosen_ids = [true_id]
        if self.oos_id >= 0 and true_id != self.oos_id:
            chosen_ids.append(self.oos_id)
        pool = [i for i in self._in_scope_ids if i not in chosen_ids]
        target_k = rng.randint(4, max(4, self.num_choices)) if self.shuffle_choices else self.num_choices
        if self.shuffle_choices and self.num_choices >= 20:
            # Spread across both small-K and high-K menus (up to 151) so frozen_lm_head masters 62 1-char + 2-char labels
            buckets = [k for k in (4, 8, 16, 32, 60, 90, 120, 151) if k <= self.num_choices]
            target_k = rng.choice(buckets) if buckets else target_k
        need = max(0, target_k - len(chosen_ids))
        chosen_ids.extend(rng.sample(pool, k=min(need, len(pool))))

        choices = [self.intent_labels[i] for i in chosen_ids]
        choices, ans = _shuffle_choices(choices, 0, rng, do_shuffle=True)
        return {
            "image": None,
            "context": f'User message: "{rec["text"]}"',
            "question": "Which intent best matches this user message?",
            "choices": choices,
            "answer": ans,
            "source": "clinc_oos",
        }


class WaveUiActionDecisionDataset(_LazyParquetImageMixin, Dataset):
    """Multimodal UI action/element selection built from already-downloaded `agentsea/wave-ui` parquets."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        num_choices: int = 4,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.num_choices = max(2, int(num_choices))
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)
        self._init_rg_cache(4)

        samples: List[Dict[str, Any]] = []
        all_actions: List[str] = []
        seen_actions = set()

        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in ("source", "name", "purpose", "OCR") if c in avail]
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=cols)
                n_rg = tbl.num_rows
                srcs = tbl["source"].to_pylist() if "source" in cols else [""] * n_rg
                names = tbl["name"].to_pylist() if "name" in cols else [None] * n_rg
                purps = tbl["purpose"].to_pylist() if "purpose" in cols else [None] * n_rg
                ocrs = tbl["OCR"].to_pylist() if "OCR" in cols else [None] * n_rg

                for r_idx in range(n_rg):
                    if str(srcs[r_idx] or "").lower() == "screenspot":
                        continue
                    nm = str(names[r_idx] or "").strip()
                    prp = str(purps[r_idx] or "").strip()
                    ocr = str(ocrs[r_idx] or "").strip()
                    label = nm if 3 <= len(nm) <= 55 else (ocr if 3 <= len(ocr) <= 45 else "")
                    if not label:
                        continue
                    if label.lower() not in seen_actions:
                        seen_actions.add(label.lower())
                        all_actions.append(label)
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "label": label,
                            "purpose": prp if 6 <= len(prp) <= 90 else "",
                        }
                    )

        self._all_actions = all_actions
        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 503)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 503 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        rng = self._rng if self.shuffle_choices else random.Random(self._base_seed + idx * 37)
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"])

        true_lbl = rec["label"]
        choices = [true_lbl]
        used = {true_lbl.lower()}
        target_k = rng.randint(2, max(2, self.num_choices)) if self.shuffle_choices else self.num_choices
        for _ in range(30):
            if len(choices) >= target_k:
                break
            cand = self._all_actions[rng.randrange(len(self._all_actions))]
            if cand.lower() not in used:
                used.add(cand.lower())
                choices.append(cand)

        if rec["purpose"]:
            q = f'Which UI element on this screen is used {rec["purpose"]}?'
        else:
            q = "Which of the following UI elements is visible on this screen?"

        choices, ans = _shuffle_choices(choices, 0, rng, do_shuffle=True)
        return {
            "image": img,
            "context": None,
            "question": q,
            "choices": choices,
            "answer": ans,
            "source": "wave_ui_decision",
        }


class CocoScreeningDecisionDataset(Dataset):
    """Balanced visual Yes/No verification & multi-choice object screening built from COCO train images.

    Trains calibrated visual screening (zero overlap with POPE adversarial COCO val2014 benchmark).
    """

    def __init__(
        self,
        ann_json: str,
        img_dir: str,
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)

        with open(ann_json, "r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        self.all_cat_names = sorted(cat_id_to_name.values())
        existing = set(os.listdir(img_dir))

        img_paths: Dict[int, str] = {}
        for im in coco["images"]:
            if im["file_name"] in existing:
                img_paths[im["id"]] = os.path.join(img_dir, im["file_name"])

        present: Dict[int, set[str]] = defaultdict(set)
        for ann in coco["annotations"]:
            iid = ann["image_id"]
            if iid in img_paths and ann["category_id"] in cat_id_to_name:
                present[iid].add(cat_id_to_name[ann["category_id"]])

        samples: List[Dict[str, Any]] = []
        for iid, cats in present.items():
            if not cats:
                continue
            samples.append({"path": img_paths[iid], "present": sorted(cats)})

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 601)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 601 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("RGB")
        present_set = set(rec["present"])
        absent_list = [c for c in self.all_cat_names if c not in present_set]

        # 60% binary Yes/No visual screening (directly aligns with POPE / CCTV alerts), 40% 4-choice screening
        if self._rng.random() < 0.60 or len(absent_list) < 3:
            is_yes = self._rng.random() < 0.50
            cat = self._rng.choice(rec["present"]) if is_yes else self._rng.choice(absent_list)
            choices, ans = _shuffle_choices(["Yes", "No"], 0 if is_yes else 1, self._rng, do_shuffle=True)
            return {
                "image": img,
                "context": None,
                "question": f"Is there a {cat} in the image?",
                "choices": choices,
                "answer": ans,
                "source": "coco_screen",
            }

        true_cat = self._rng.choice(rec["present"])
        distractors = self._rng.sample(absent_list, k=3)
        choices, ans = _shuffle_choices([true_cat] + distractors, 0, self._rng, do_shuffle=True)
        return {
            "image": img,
            "context": None,
            "question": "Which of the following objects is present in the image?",
            "choices": choices,
            "answer": ans,
            "source": "coco_screen",
        }


class CustomDecisionJsonlDataset(Dataset):
    """Drop-in user-labeled System-1 decision dataset from JSONL files.

    Each line:
      {"image": "optional/path.jpg", "context": "optional text", "question": "...", "choices": ["A", "B"], "answer": 0}
    """

    def __init__(
        self,
        jsonl_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)

        samples: List[Dict[str, Any]] = []
        for jf in _expand_patterns(jsonl_files):
            base_dir = os.path.dirname(os.path.abspath(jf))
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    img_p = rec.get("image")
                    if img_p:
                        if not os.path.isabs(img_p):
                            img_p = os.path.join(base_dir, img_p)
                        if not os.path.exists(img_p):
                            continue
                    ch = rec.get("choices", [])
                    ans = rec.get("answer")
                    if not ch or len(ch) < 2 or ans is None or not (0 <= int(ans) < len(ch)):
                        continue
                    samples.append(
                        {
                            "path": img_p,
                            "context": rec.get("context"),
                            "question": str(rec["question"]).strip(),
                            "choices": [str(c).strip() for c in ch],
                            "answer": int(ans),
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 701)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 701 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("RGB") if rec["path"] else None
        choices, ans = _shuffle_choices(rec["choices"], rec["answer"], self._rng, self.shuffle_choices)
        return {
            "image": img,
            "context": rec["context"],
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "custom_decision",
        }


class WaveUiSetOfMarksDataset(_LazyParquetImageMixin, Dataset):
    """Set-of-Marks (A/B/C/D drawn boxes on UI screenshots) built from Wave-UI train parquets.

    Teaches RoleMixerDecisionHead to map bare letter choices ["A", "B", "C", "D"] directly
    to visual boxes drawn on screenshots (zero overlap with Mind2Web; screenspot excluded).
    """

    COLORS = [(220, 38, 38), (37, 99, 235), (22, 163, 74), (217, 119, 6)]
    LETTERS = ["A", "B", "C", "D"]

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)
        self._init_rg_cache(4)

        samples: List[Dict[str, Any]] = []
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in ("source", "instruction", "bbox", "resolution", "name", "purpose") if c in avail]
            if "bbox" not in cols:
                continue
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=cols)
                n_rg = tbl.num_rows
                srcs = tbl["source"].to_pylist() if "source" in cols else [""] * n_rg
                insts = tbl["instruction"].to_pylist() if "instruction" in cols else [None] * n_rg
                bboxes = tbl["bbox"].to_pylist()
                ress = tbl["resolution"].to_pylist() if "resolution" in cols else [None] * n_rg
                names = tbl["name"].to_pylist() if "name" in cols else [None] * n_rg
                purps = tbl["purpose"].to_pylist() if "purpose" in cols else [None] * n_rg

                for r_idx in range(n_rg):
                    if str(srcs[r_idx] or "").lower() == "screenspot":
                        continue
                    bb = bboxes[r_idx]
                    if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                        continue
                    try:
                        x1, y1, x2, y2 = [float(v) for v in bb]
                    except Exception:
                        continue
                    if x2 <= x1 or y2 <= y1:
                        continue
                    inst = str(insts[r_idx] or "").strip()
                    nm = str(names[r_idx] or "").strip()
                    prp = str(purps[r_idx] or "").strip()
                    goal = inst if len(inst) >= 3 else (prp if len(prp) >= 4 else nm)
                    if not goal:
                        continue
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "bbox": (x1, y1, x2, y2),
                            "res": ress[r_idx],
                            "goal": goal[:120],
                            "name": nm[:60],
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 809)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 809 + epoch * 997)

    @staticmethod
    def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
        return inter / max(1.0, ua)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from PIL import ImageDraw, ImageFont

        rec = self.samples[idx]
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"]).copy()
        w, h = img.size
        x1, y1, x2, y2 = rec["bbox"]

        # Normalize / rescale bbox into actual PIL image pixel coordinates
        if max(x1, y1, x2, y2) <= 1.05:
            x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
        elif isinstance(rec["res"], (list, tuple)) and len(rec["res"]) == 2 and rec["res"][0] and rec["res"][1]:
            rw, rh = float(rec["res"][0]), float(rec["res"][1])
            if rw > 1 and rh > 1 and (abs(rw - w) > 2 or abs(rh - h) > 2):
                x1, y1, x2, y2 = x1 * (w / rw), y1 * (h / rh), x2 * (w / rw), y2 * (h / rh)

        x1 = max(2.0, min(w - 10.0, x1))
        y1 = max(2.0, min(h - 10.0, y1))
        x2 = max(x1 + 8.0, min(w - 2.0, x2))
        y2 = max(y1 + 8.0, min(h - 2.0, y2))
        gt_box = (x1, y1, x2, y2)

        rng = self._rng
        bw, bh = max(24.0, min(w * 0.45, x2 - x1)), max(18.0, min(h * 0.35, y2 - y1))
        boxes = [gt_box]
        for _ in range(48):
            if len(boxes) >= 4:
                break
            dw = bw * rng.uniform(0.7, 1.4)
            dh = bh * rng.uniform(0.7, 1.4)
            dw = max(20.0, min(w * 0.45, dw))
            dh = max(16.0, min(h * 0.35, dh))
            dx1 = rng.uniform(4.0, max(5.0, w - dw - 4.0))
            dy1 = rng.uniform(4.0, max(5.0, h - dh - 4.0))
            cand = (dx1, dy1, dx1 + dw, dy1 + dh)
            if all(self._iou(cand, prev) < 0.08 for prev in boxes):
                boxes.append(cand)
        while len(boxes) < 4:
            dx1 = rng.uniform(4.0, max(5.0, w - 44.0))
            dy1 = rng.uniform(4.0, max(5.0, h - 34.0))
            boxes.append((dx1, dy1, min(w - 2.0, dx1 + 40.0), min(h - 2.0, dy1 + 30.0)))

        order = list(range(4))
        rng.shuffle(order)
        ans = order.index(0)

        draw = ImageDraw.Draw(img)
        stroke = max(2, int(round(min(w, h) / 260.0)))
        badge = max(22, int(round(min(w, h) / 26.0)))
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(14, int(badge * 0.72)))
        except Exception:
            font = ImageFont.load_default()

        for slot_idx, orig_idx in enumerate(order):
            bx1, by1, bx2, by2 = boxes[orig_idx]
            col = self.COLORS[slot_idx]
            letter = self.LETTERS[slot_idx]
            draw.rectangle([bx1, by1, bx2, by2], outline=col, width=stroke)
            tx = max(0.0, min(w - badge, bx1))
            ty = max(0.0, by1 - badge) if by1 >= badge else min(h - badge, by1)
            draw.rectangle([tx, ty, tx + badge, ty + badge], fill=col)
            draw.text((tx + badge * 0.25, ty + badge * 0.12), letter, fill=(255, 255, 255), font=font)

        q = f"To complete the task '{rec['goal']}', which marked box (A, B, C, or D) should be selected?"
        return {
            "image": img,
            "context": None,
            "question": q,
            "choices": list(self.LETTERS),
            "answer": ans,
            "source": "waveui_som",
        }


class Ai2dDecisionDataset(_LazyParquetImageMixin, Dataset):
    """Diagram & science visual multiple-choice from `lmms-lab/ai2d` (incl. in-image letter options)."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)
        self._init_rg_cache(3)

        samples: List[Dict[str, Any]] = []
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["question", "options", "answer"])
                for r_idx, (q, opts, ans) in enumerate(
                    zip(tbl["question"].to_pylist(), tbl["options"].to_pylist(), tbl["answer"].to_pylist())
                ):
                    if not isinstance(opts, list) or len(opts) < 2:
                        continue
                    try:
                        ans_i = int(str(ans).strip())
                    except Exception:
                        continue
                    if not (0 <= ans_i < len(opts)):
                        continue
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "question": str(q or "").strip(),
                            "choices": [str(c).strip() for c in opts],
                            "answer": ans_i,
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 853)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 853 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        choices, ans = _shuffle_choices(rec["choices"], rec["answer"], self._rng, self.shuffle_choices)
        return {
            "image": img,
            "context": None,
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "ai2d",
        }


class ChartQaDecisionDataset(_LazyParquetImageMixin, Dataset):
    """Chart reading & numeric/categorical QA converted to 4-choice MC from `HuggingFaceM4/ChartQA` train."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)
        self._init_rg_cache(3)

        samples: List[Dict[str, Any]] = []
        text_answers: List[str] = []
        seen_txt = set()
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["query", "label"])
                for r_idx, (q, lbl) in enumerate(zip(tbl["query"].to_pylist(), tbl["label"].to_pylist())):
                    q_s = str(q or "").strip()
                    if isinstance(lbl, list):
                        a_s = str(lbl[0] if lbl else "").strip()
                    else:
                        a_s = str(lbl or "").strip()
                    if not q_s or not a_s or len(a_s) > 80:
                        continue
                    samples.append({"f_idx": f_idx, "rg_idx": rg_idx, "r_idx": r_idx, "question": q_s, "label": a_s})
                    al = a_s.lower()
                    if al not in {"yes", "no"} and al not in seen_txt:
                        try:
                            float(a_s.replace(",", "").replace("%", "").replace("$", ""))
                        except Exception:
                            seen_txt.add(al)
                            text_answers.append(a_s)

        self._text_pool = text_answers
        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 881)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 881 + epoch * 997)

    @staticmethod
    def _numeric_distractors(ans_str: str, rng: random.Random) -> Optional[List[str]]:
        import re

        m = re.match(r"^([^\d\-]*)(\-?\d[\d,]*(?:\.\d+)?)(.*)$", ans_str.strip())
        if not m:
            return None
        pre, num_s, suf = m.group(1), m.group(2), m.group(3)
        clean = num_s.replace(",", "")
        try:
            val = float(clean)
        except Exception:
            return None
        has_dot = "." in clean
        dec = len(clean.split(".")[1]) if has_dot else 0
        is_year = (not has_dot and not pre and not suf and 1900 <= val <= 2035)

        out: List[str] = []
        used = {ans_str.strip()}
        for _ in range(30):
            if len(out) >= 3:
                break
            if is_year:
                cand_v = int(val) + rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                cand_s = str(cand_v)
            else:
                if abs(val) < 1e-6:
                    cand_v = rng.choice([1, 2, 5, 10, 15, 25])
                else:
                    scale = rng.choice([0.5, 0.7, 0.85, 1.15, 1.35, 1.65, 2.0])
                    cand_v = val * scale
                    if abs(cand_v - val) < (0.1 if has_dot else 1.0):
                        cand_v = val + rng.choice([-3, -2, -1, 1, 2, 3, 5])
                if val >= 0 and cand_v < 0:
                    cand_v = abs(cand_v) + 1.0
                if has_dot:
                    cand_s = f"{pre}{cand_v:.{dec}f}{suf}"
                else:
                    cand_s = f"{pre}{int(round(cand_v))}{suf}"
            if cand_s not in used:
                used.add(cand_s)
                out.append(cand_s)
        return out if len(out) == 3 else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = self._load_img(self.parquet_files, rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        ans_s = rec["label"]
        al = ans_s.lower()
        rng = self._rng

        if al in {"yes", "no"}:
            choices, ans = _shuffle_choices(["Yes", "No"], 0 if al == "yes" else 1, rng, True)
        else:
            dists = self._numeric_distractors(ans_s, rng)
            if dists is None:
                dists = []
                tries = 0
                while len(dists) < 3 and tries < 30 and self._text_pool:
                    tries += 1
                    c = rng.choice(self._text_pool)
                    if c.lower() != al and c not in dists:
                        dists.append(c)
            if len(dists) < 3:
                dists = (dists + ["None of the above", "Cannot be determined", "Other"])[:3]
            choices, ans = _shuffle_choices([ans_s] + dists, 0, rng, True)

        return {
            "image": img,
            "context": None,
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "chartqa",
        }


class CauldronVisionDecisionDataset(Dataset):
    """Unified multi-image & single-image Vision Decision dataset from `HuggingFaceM4/the_cauldron` train shards.

    Handles:
      - Yes/No visual verification (VSR, NLVR2 2-image comparison, Hateful Memes train)
      - Native multiple choice (IconQA with `Choices: A. ... B. ...`)
      - Counting / Numeric / Document QA converted to 4-choice MC (TallyQA, DocVQA, TabMWP)
    """

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        max_per_subset: int = 3500,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        import re
        from pathlib import Path
        import pyarrow.parquet as pq

        self.parquet_files = _expand_patterns(parquet_files)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)
        self._rg_cache: Dict[Tuple[int, int], Any] = {}
        self._rg_order: List[Tuple[int, int]] = []
        self._max_rg = 3

        by_sub: Dict[str, List[Dict[str, Any]]] = {}
        text_pools: Dict[str, List[str]] = {}
        seen_txt: Dict[str, set] = {}

        mc_opt_pat = re.compile(r"^([A-F])\.\s*(.+)$")
        ans_letter_pat = re.compile(r"(?:Answer:\s*)?([A-F])\b")

        for f_idx, pf_path in enumerate(self.parquet_files):
            sub_name = Path(pf_path).parent.name.lower()
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["texts"])
                for r_idx, turns in enumerate(tbl["texts"].to_pylist()):
                    if not isinstance(turns, list) or not turns:
                        continue
                    # Take up to 2 turns per image so multi-turn docs/VSR stay diverse
                    for turn in turns[:2]:
                        u_txt = str(turn.get("user") or "").strip()
                        a_txt = str(turn.get("assistant") or "").strip()
                        if not u_txt or not a_txt:
                            continue
                        a_clean = a_txt.rstrip(".").strip()
                        al = a_clean.lower()

                        # Case 1: Native MC (e.g. IconQA)
                        if "Choices:" in u_txt and "\nA." in u_txt:
                            head_q, rest = u_txt.split("Choices:", 1)
                            q_clean = head_q.replace("Question:", "").strip()
                            opts: List[str] = []
                            letters: List[str] = []
                            for ln in rest.splitlines():
                                m = mc_opt_pat.match(ln.strip())
                                if m:
                                    letters.append(m.group(1))
                                    opts.append(m.group(2).strip())
                            am = ans_letter_pat.search(a_txt)
                            if len(opts) >= 2 and am and am.group(1) in letters:
                                by_sub.setdefault(sub_name, []).append(
                                    {
                                        "f_idx": f_idx,
                                        "rg_idx": rg_idx,
                                        "r_idx": r_idx,
                                        "kind": "mc",
                                        "question": q_clean,
                                        "choices": opts,
                                        "answer": letters.index(am.group(1)),
                                        "sub": sub_name,
                                    }
                                )
                            continue

                        # Case 2: Yes/No (VSR, NLVR2, Hateful Memes)
                        if al in {"yes", "no", "true", "false"}:
                            q_clean = re.sub(r"\n?Answer yes or no\.?", "", u_txt, flags=re.I).strip()
                            is_yes = al in {"yes", "true"}
                            by_sub.setdefault(sub_name, []).append(
                                {
                                    "f_idx": f_idx,
                                    "rg_idx": rg_idx,
                                    "r_idx": r_idx,
                                    "kind": "yesno",
                                    "question": q_clean,
                                    "choices": ["Yes", "No"],
                                    "answer": 0 if is_yes else 1,
                                    "sub": sub_name,
                                }
                            )
                            continue

                        # Case 3: Short answer / numeric (TallyQA, DocVQA, TabMWP short)
                        # For TabMWP reasoning chains, extract final answer after "The answer is ..."
                        if "The answer is " in a_txt:
                            a_clean = a_txt.split("The answer is ")[-1].rstrip(".").strip()
                        if 1 <= len(a_clean) <= 65 and "\n" not in a_clean:
                            q_clean = re.sub(
                                r"\n?(Offer a terse response|Give a very brief answer|Answer with a single word or phrase)\.?",
                                "",
                                u_txt,
                                flags=re.I,
                            ).strip()
                            by_sub.setdefault(sub_name, []).append(
                                {
                                    "f_idx": f_idx,
                                    "rg_idx": rg_idx,
                                    "r_idx": r_idx,
                                    "kind": "short",
                                    "question": q_clean,
                                    "label": a_clean,
                                    "sub": sub_name,
                                }
                            )
                            sp = seen_txt.setdefault(sub_name, set())
                            if a_clean.lower() not in sp:
                                sp.add(a_clean.lower())
                                text_pools.setdefault(sub_name, []).append(a_clean)

        self._text_pools = text_pools
        rng = random.Random(seed)
        balanced: List[Dict[str, Any]] = []
        for sub_name, items in sorted(by_sub.items()):
            rng.shuffle(items)
            balanced.extend(items[:max_per_subset])
        rng.shuffle(balanced)
        self.all_samples = balanced
        self.samples = balanced[:max_samples] if (max_samples is not None and max_samples < len(balanced)) else balanced
        self._rng = random.Random(seed + 919)

    def _load_images(self, f_idx: int, rg_idx: int, r_idx: int) -> List[Image.Image]:
        import pyarrow.parquet as pq

        key = (f_idx, rg_idx)
        if key not in self._rg_cache:
            pf = pq.ParquetFile(self.parquet_files[f_idx])
            col = pf.read_row_group(rg_idx, columns=["images"])["images"]
            self._rg_cache[key] = col
            self._rg_order.append(key)
            if len(self._rg_order) > self._max_rg:
                old = self._rg_order.pop(0)
                self._rg_cache.pop(old, None)
        cell = self._rg_cache[key][r_idx].as_py()
        imgs: List[Image.Image] = []
        if isinstance(cell, list):
            for entry in cell[:4]:
                raw = entry.get("bytes") if isinstance(entry, dict) else entry
                if raw is not None:
                    imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        return imgs

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 919 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        imgs = self._load_images(rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        img_out: Any = imgs if len(imgs) > 1 else (imgs[0] if imgs else None)
        rng = self._rng

        if rec["kind"] in ("mc", "yesno"):
            choices, ans = _shuffle_choices(rec["choices"], rec["answer"], rng, True)
        else:
            ans_s = rec["label"]
            dists = ChartQaDecisionDataset._numeric_distractors(ans_s, rng)
            if dists is None:
                pool = self._text_pools.get(rec["sub"], [])
                dists = []
                tries = 0
                while len(dists) < 3 and tries < 30 and pool:
                    tries += 1
                    c = rng.choice(pool)
                    if c.lower() != ans_s.lower() and c not in dists:
                        dists.append(c)
            if len(dists) < 3:
                dists = (dists + ["None of the above", "Unknown", "Other"])[:3]
            choices, ans = _shuffle_choices([ans_s] + dists, 0, rng, True)

        return {
            "image": img_out,
            "context": None,
            "question": rec["question"],
            "choices": choices,
            "answer": ans,
            "source": "cauldron_" + rec["sub"],
        }


class JevDistillSoftDecisionDataset(Dataset):
    """Calibrated soft-target typed decisions from `SargeDev/jev-distill-corpus-v3` (choice / score / noul).

    Preserves exact teacher probability vectors (`soft_target`) for KL divergence distillation
    so Qwen3.5-2B learns Jev 1.13 calibration while keeping its pretrained reasoning intact.
    """

    def __init__(
        self,
        jsonl_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
        shuffle_choices: bool = True,
    ) -> None:
        super().__init__()
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self.shuffle_choices = bool(shuffle_choices)
        self._base_seed = int(seed)

        samples: List[Dict[str, Any]] = []
        for jf in _expand_patterns(jsonl_files):
            if not os.path.exists(jf):
                continue
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    opts = r.get("options")
                    tgt = r.get("target")
                    if not isinstance(opts, list) or not isinstance(tgt, list) or len(opts) < 2 or len(opts) != len(tgt):
                        continue
                    probs = [max(0.0, float(x)) for x in tgt]
                    s = sum(probs)
                    if s <= 0.0:
                        continue
                    probs = [p / s for p in probs]
                    samples.append(
                        {
                            "context": str(r.get("state") or "").strip() or None,
                            "question": str(r.get("question") or "").strip(),
                            "choices": [str(o).strip() for o in opts],
                            "soft_target": probs,
                            "kind": str(r.get("kind") or "choice").lower(),
                            "source": "jev_distill_" + str(r.get("source") or "v3"),
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples
        self._rng = random.Random(seed + 971)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        self.samples = self.all_samples[start:end] if end <= total else (self.all_samples[start:] + self.all_samples[: end - total])
        self._rng = random.Random(self._base_seed + 971 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        choices = list(rec["choices"])
        probs = list(rec["soft_target"])
        # Shuffle unordered choice/noul options together with their soft probabilities; keep ordered score scales intact
        if self.shuffle_choices and rec["kind"] != "score" and len(choices) > 1:
            order = list(range(len(choices)))
            self._rng.shuffle(order)
            choices = [choices[i] for i in order]
            probs = [probs[i] for i in order]
        ans = max(range(len(probs)), key=lambda i: probs[i])
        return {
            "image": None,
            "context": rec["context"],
            "question": rec["question"],
            "choices": choices,
            "answer": int(ans),
            "soft_target": probs,
            "source": rec["source"],
        }


class MultiSourceDecisionDataset(Dataset):
    """Deterministically mixes N System-1 decision datasets per epoch."""

    def __init__(
        self,
        sources: Sequence[Tuple[str, Dataset, float]],
        epoch_samples: int = 8000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.sources = [(n, ds, float(w)) for n, ds, w in sources if len(ds) > 0 and w > 0.0]
        assert self.sources, "MultiSourceDecisionDataset requires at least one non-empty dataset."
        self.epoch_samples = int(epoch_samples)
        self._base_seed = int(seed)
        self._schedule: List[Tuple[int, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        for _, ds, _ in self.sources:
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

        w_tot = sum(w for _, _, w in self.sources)
        counts: List[int] = []
        rem = self.epoch_samples
        for i, (_, _, w) in enumerate(self.sources):
            if i == len(self.sources) - 1:
                c = max(0, rem)
            else:
                c = min(rem, max(1, int(round(self.epoch_samples * (w / w_tot)))))
            counts.append(c)
            rem -= c

        sched: List[Tuple[int, int]] = []
        for s_idx, ((_, ds, _), c) in enumerate(zip(self.sources, counts)):
            n_ds = len(ds)
            for k in range(c):
                sched.append((s_idx, k % n_ds))

        rng = random.Random(self._base_seed + epoch * 4099)
        rng.shuffle(sched)
        self._schedule = sched

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s_idx, sub_idx = self._schedule[idx]
        return self.sources[s_idx][1][sub_idx]


def decision_identity_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    assert len(batch) == 1
    return batch[0]
