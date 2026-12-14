from __future__ import annotations

import ast
from collections import defaultdict
import json
import os
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

_DIRECTIONAL_QUERY_RE = re.compile(
    r"\b(left|right|west|east|clockwise|counterclockwise)\b",
    re.IGNORECASE,
)


def apply_grounding_augmentation(
    image: Image.Image,
    boxes: torch.Tensor,
    query: str,
    rng: random.Random,
    hflip_prob: float = 0.5,
    photometric_prob: float = 0.5,
) -> Tuple[Image.Image, torch.Tensor]:
    """Training-time augmentation for robust daytime + dark/night CCTV grounding (v7).

    - Direction-safe horizontal flip (automatically skipped if query mentions left/right/east/west).
    - Mild realistic photometric & dusk/night tone jitter (brightness 0.45-1.25, contrast 0.70-1.30,
      saturation 0.70-1.30, and occasional gamma curve 0.65-1.65) preserving bright small parts like headlights.
    """
    img = image
    out_boxes = boxes

    # 1. Direction-safe horizontal flip
    if hflip_prob > 0.0 and rng.random() < hflip_prob and not _DIRECTIONAL_QUERY_RE.search(query):
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if out_boxes.numel() > 0:
            out_boxes = out_boxes.clone()
            x1 = out_boxes[:, 0].clone()
            x2 = out_boxes[:, 2].clone()
            out_boxes[:, 0] = (1.0 - x2).clamp(0.0, 1.0)
            out_boxes[:, 2] = (1.0 - x1).clamp(0.0, 1.0)

    # 2. Realistic lighting / dusk-night photometric jitter
    if photometric_prob > 0.0 and rng.random() < photometric_prob:
        b_fac = rng.uniform(0.45, 1.25)
        c_fac = rng.uniform(0.70, 1.30)
        s_fac = rng.uniform(0.70, 1.30)
        img = ImageEnhance.Brightness(img).enhance(b_fac)
        img = ImageEnhance.Contrast(img).enhance(c_fac)
        img = ImageEnhance.Color(img).enhance(s_fac)
        if rng.random() < 0.40:
            gamma = rng.uniform(0.65, 1.65)
            lut = [int(round(((i / 255.0) ** gamma) * 255.0)) for i in range(256)]
            img = img.point(lut * 3)

    return img, out_boxes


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
        exclude_image_ids: Optional[Iterable[int]] = None,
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
        excluded_ids: Set[int] = set(int(i) for i in (exclude_image_ids or ()))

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
            if int(im["id"]) in excluded_ids:
                continue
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
                    "source": "coco",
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
            "source": "coco",
            "width": img.width,
            "height": img.height,
        }


class RefCocoGroundingDataset(Dataset):
    """Referring expression grounding dataset loading `jxu124/refcoco*` parquet annotations
    matched against local COCO image directories (zero extra image downloads).

    Supports RefCOCO, RefCOCO+, and RefCOCOg combined in a single dataset.
    """

    def __init__(
        self,
        parquet_files: Sequence[str],
        img_dirs: Sequence[str],
        max_samples: Optional[int] = None,
        neg_query_prob: float = 0.0,
        exclude_image_ids: Optional[Iterable[int]] = None,
        min_box_area: float = 1e-4,
        seed: int = 42,
        resample_each_epoch: bool = False,
        random_caption: bool = True,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.neg_query_prob = float(neg_query_prob)
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self.random_caption = bool(random_caption)
        self._base_seed = int(seed)
        excluded_ids: Set[int] = set(int(i) for i in (exclude_image_ids or ()))

        # Build image_id -> path lookup across all provided COCO image folders
        id_to_path: Dict[int, str] = {}
        for d in img_dirs:
            if not d or not os.path.isdir(d):
                continue
            for fname in os.listdir(d):
                if not fname.endswith(".jpg"):
                    continue
                stem = fname[:-4]
                if stem.isdigit():
                    iid = int(stem)
                    if iid not in id_to_path:
                        id_to_path[iid] = os.path.join(d, fname)

        samples: List[Dict[str, Any]] = []
        matched_img_ids: Set[int] = set()

        for pf in parquet_files:
            if not os.path.exists(pf):
                raise FileNotFoundError(f"RefCOCO parquet not found: {pf}")
            tbl = pq.read_table(pf, columns=["image_id", "bbox", "raw_image_info", "captions", "category_id"])
            img_ids = tbl["image_id"].to_pylist()
            bboxes = tbl["bbox"].to_pylist()
            raw_infos = tbl["raw_image_info"].to_pylist()
            captions_col = tbl["captions"].to_pylist()
            cat_ids = tbl["category_id"].to_pylist()

            for iid_raw, box, rinfo_s, caps_raw, cid in zip(img_ids, bboxes, raw_infos, captions_col, cat_ids):
                iid = int(iid_raw)
                if iid in excluded_ids or iid not in id_to_path:
                    continue
                if not box or len(box) != 4:
                    continue

                if isinstance(rinfo_s, str):
                    rinfo = json.loads(rinfo_s)
                else:
                    rinfo = rinfo_s
                im_w = float(rinfo["width"])
                im_h = float(rinfo["height"])
                if im_w <= 1.0 or im_h <= 1.0:
                    continue

                # jxu124/refcoco* stores `bbox` as [x1, y1, x2, y2] in pixels
                x1 = max(0.0, min(1.0, float(box[0]) / im_w))
                y1 = max(0.0, min(1.0, float(box[1]) / im_h))
                x2 = max(0.0, min(1.0, float(box[2]) / im_w))
                y2 = max(0.0, min(1.0, float(box[3]) / im_h))
                if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < min_box_area:
                    continue

                if isinstance(caps_raw, str):
                    try:
                        caps = ast.literal_eval(caps_raw)
                    except Exception:
                        caps = [caps_raw]
                else:
                    caps = list(caps_raw)
                caps = [str(c).strip() for c in caps if str(c).strip()]
                if not caps:
                    continue

                matched_img_ids.add(iid)
                samples.append(
                    {
                        "image_id": iid,
                        "path": id_to_path[iid],
                        "category_id": int(cid) if cid is not None else -1,
                        "captions": caps,
                        "boxes": [[x1, y1, x2, y2]],
                    }
                )

        self.image_ids: Set[int] = matched_img_ids
        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        if max_samples is not None and max_samples < len(samples):
            self.samples = samples[:max_samples]
        else:
            self.samples = samples
        self._rng = random.Random(seed + 2718)

    def set_epoch(self, epoch: int) -> None:
        if not self.resample_each_epoch or self.max_samples is None or self.max_samples >= len(self.all_samples):
            return
        total = len(self.all_samples)
        start = (epoch * self.max_samples) % total
        end = start + self.max_samples
        if end <= total:
            self.samples = self.all_samples[start:end]
        else:
            self.samples = self.all_samples[start:] + self.all_samples[: end - total]
        self._rng = random.Random(self._base_seed + 2718 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("RGB")

        # Optional cross-image negative referring expression (helps PresenceGate reject absent phrases)
        if self.neg_query_prob > 0.0 and len(self.all_samples) > 1 and self._rng.random() < self.neg_query_prob:
            for _ in range(5):
                other = self.all_samples[self._rng.randrange(len(self.all_samples))]
                if other["image_id"] != rec["image_id"] and other["category_id"] != rec["category_id"]:
                    neg_q = self._rng.choice(other["captions"])
                    return {
                        "image": img,
                        "image_id": rec["image_id"],
                        "category_id": -1,
                        "query": neg_q,
                        "boxes": torch.zeros((0, 4), dtype=torch.float32),
                        "is_negative": True,
                        "source": "refcoco",
                        "width": img.width,
                        "height": img.height,
                    }

        query = self._rng.choice(rec["captions"]) if self.random_caption else rec["captions"][0]
        boxes = torch.tensor(rec["boxes"], dtype=torch.float32)
        return {
            "image": img,
            "image_id": rec["image_id"],
            "category_id": rec["category_id"],
            "query": query,
            "boxes": boxes,
            "is_negative": False,
            "source": "refcoco",
            "width": img.width,
            "height": img.height,
        }


class MixedGroundingDataset(Dataset):
    """Mixes COCO multi-object pairs with RefCOCO/+/g referring expression pairs each epoch."""

    def __init__(
        self,
        coco_ds: CocoGroundingDataset,
        refcoco_ds: RefCocoGroundingDataset,
        refcoco_mix_prob: float = 0.45,
        epoch_samples: int = 8000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.coco_ds = coco_ds
        self.refcoco_ds = refcoco_ds
        self.refcoco_mix_prob = float(refcoco_mix_prob)
        self.epoch_samples = int(epoch_samples)
        self._base_seed = int(seed)
        self._schedule: List[Tuple[str, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.coco_ds.set_epoch(epoch)
        self.refcoco_ds.set_epoch(epoch)
        n_ref = int(round(self.epoch_samples * self.refcoco_mix_prob))
        n_coco = self.epoch_samples - n_ref

        rng = random.Random(self._base_seed + epoch * 4099)
        coco_indices = [i % len(self.coco_ds) for i in range(n_coco)]
        ref_indices = [i % len(self.refcoco_ds) for i in range(n_ref)]
        sched = [("coco", i) for i in coco_indices] + [("ref", i) for i in ref_indices]
        rng.shuffle(sched)
        self._schedule = sched

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        src, sub_idx = self._schedule[idx]
        if src == "coco":
            return self.coco_ds[sub_idx]
        return self.refcoco_ds[sub_idx]


def identity_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch size 1 pass-through collate for dynamic-resolution PIL images."""
    assert len(batch) == 1, "Dynamic-resolution VLM grounding uses batch_size=1 with grad accumulation."
    return batch[0]
