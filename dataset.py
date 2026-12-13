from __future__ import annotations

from collections import defaultdict
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset


class CocoGroundingDataset(Dataset):
    """Multi-object open-vocabulary grounding dataset built from COCO detection annotations.

    Each item is an (image, query_category_name, boxes_xyxy_norm) tuple containing ALL
    instances of `query_category_name` in that image. During training, negative queries
    (categories absent from the image -> empty boxes) can also be sampled to suppress
    false-positive heatmap peaks.
    """

    def __init__(
        self,
        ann_json: str,
        img_dir: str,
        max_samples: Optional[int] = None,
        neg_query_prob: float = 0.0,
        holdout_categories: Sequence[str] = (),
        only_categories: Sequence[str] = (),
        ignore_crowd: bool = True,
        min_box_area: float = 1e-4,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        self.img_dir = img_dir
        self.neg_query_prob = float(neg_query_prob)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)

        with open(ann_json, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.cat_id_to_name: Dict[int, str] = {c["id"]: c["name"] for c in coco["categories"]}
        holdout_set = {c.lower() for c in holdout_categories}
        only_set = {c.lower() for c in only_categories}

        allowed_cat_ids = set()
        for cid, cname in self.cat_id_to_name.items():
            low = cname.lower()
            if only_set and low not in only_set:
                continue
            if low in holdout_set:
                continue
            allowed_cat_ids.add(cid)
        self.allowed_cat_ids = sorted(allowed_cat_ids)

        # Map image_id -> metadata (single os.listdir is ~50x faster than per-file stat over WSL /mnt/d)
        existing_files = set(os.listdir(img_dir))
        self.images: Dict[int, Dict[str, Any]] = {}
        for im in coco["images"]:
            fname = im["file_name"]
            if fname in existing_files:
                self.images[im["id"]] = {
                    "id": im["id"],
                    "file_name": fname,
                    "path": os.path.join(img_dir, fname),
                    "width": float(im["width"]),
                    "height": float(im["height"]),
                }

        # Group boxes by (image_id, category_id)
        grouped: Dict[Tuple[int, int], List[List[float]]] = defaultdict(list)
        img_present_cats: Dict[int, set[int]] = defaultdict(set)

        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            cid = ann["category_id"]
            if img_id not in self.images or cid not in allowed_cat_ids:
                continue
            if ignore_crowd and ann.get("iscrowd", 0):
                continue

            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue

            im_w = self.images[img_id]["width"]
            im_h = self.images[img_id]["height"]
            x1 = max(0.0, min(1.0, x / im_w))
            y1 = max(0.0, min(1.0, y / im_h))
            x2 = max(0.0, min(1.0, (x + w) / im_w))
            y2 = max(0.0, min(1.0, (y + h) / im_h))
            if (x2 - x1) * (y2 - y1) < min_box_area:
                continue

            grouped[(img_id, cid)].append([x1, y1, x2, y2])
            img_present_cats[img_id].add(cid)

        self.img_present_cats = img_present_cats
        samples: List[Dict[str, Any]] = []
        for (img_id, cid), boxes in grouped.items():
            samples.append(
                {
                    "image_id": img_id,
                    "category_id": cid,
                    "query": self.cat_id_to_name[cid],
                    "boxes": boxes,
                }
            )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        if max_samples is not None and max_samples < len(samples):
            self.samples = samples[:max_samples]
        else:
            self.samples = samples
        self._rng = random.Random(seed + 1337)

    def set_epoch(self, epoch: int) -> None:
        """Select a fresh non-overlapping slice from `all_samples` for this epoch."""
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        if end <= total:
            self.samples = self.all_samples[start:end]
        else:
            self.samples = self.all_samples[start:] + self.all_samples[: end - total]
        self._rng = random.Random(self._base_seed + 1337 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img_info = self.images[rec["image_id"]]
        img = Image.open(img_info["path"]).convert("RGB")

        # Optionally convert into a negative query (category absent from this image)
        if self.neg_query_prob > 0.0 and self._rng.random() < self.neg_query_prob:
            present = self.img_present_cats[rec["image_id"]]
            candidates = [c for c in self.allowed_cat_ids if c not in present]
            if candidates:
                neg_cid = self._rng.choice(candidates)
                return {
                    "image": img,
                    "image_id": rec["image_id"],
                    "category_id": neg_cid,
                    "query": self.cat_id_to_name[neg_cid],
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "is_negative": True,
                    "width": img.width,
                    "height": img.height,
                }

        boxes = torch.tensor(rec["boxes"], dtype=torch.float32)
        return {
            "image": img,
            "image_id": rec["image_id"],
            "category_id": rec["category_id"],
            "query": rec["query"],
            "boxes": boxes,
            "is_negative": False,
            "width": img.width,
            "height": img.height,
        }


def identity_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch size 1 pass-through collate for dynamic-resolution PIL images."""
    assert len(batch) == 1, "Dynamic-resolution VLM grounding uses batch_size=1 with grad accumulation."
    return batch[0]
