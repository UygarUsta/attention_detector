from __future__ import annotations

import ast
from collections import OrderedDict, defaultdict
import glob
import io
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
    allow_hflip: bool = True,
) -> Tuple[Image.Image, torch.Tensor]:
    """Training-time augmentation for robust daytime + dark/night CCTV + GUI/OCR grounding (v7-v8).

    - Direction-safe horizontal flip (automatically skipped if `allow_hflip=False` for GUI/OCR text
      screenshots, or if query mentions left/right/east/west).
    - Mild realistic photometric & dusk/night tone jitter (brightness 0.45-1.25, contrast 0.70-1.30,
      saturation 0.70-1.30, and occasional gamma curve 0.65-1.65) preserving bright small parts like headlights.
    """
    img = image
    out_boxes = boxes

    # 1. Direction-safe horizontal flip (never mirror GUI/OCR text!)
    if allow_hflip and hflip_prob > 0.0 and rng.random() < hflip_prob and not _DIRECTIONAL_QUERY_RE.search(query):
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


def _expand_file_patterns(paths: Sequence[str]) -> List[str]:
    out: List[str] = []
    for p in paths:
        if any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p)))
        elif os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, "*.parquet"))))
        else:
            out.append(p)
    return out


class WaveUiGroundingDataset(Dataset):
    """Memory-efficient loader for `agentsea/wave-ui` (Web + Desktop + Mobile GUI & screen OCR).

    Indexes lightweight metadata at init (<50 MB RAM across all 63k rows) and lazily reads image
    bytes via a tiny per-worker row-group LRU cache. Excludes `screenspot` source rows by default
    so external ScreenSpot evaluation remains 100% leak-free.
    """

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        neg_query_prob: float = 0.10,
        exclude_sources: Sequence[str] = ("screenspot",),
        min_box_area: float = 5e-5,
        seed: int = 42,
        resample_each_epoch: bool = False,
        random_query: bool = True,
        max_rg_cache: int = 4,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_file_patterns(parquet_files)
        self.max_samples = max_samples
        self.neg_query_prob = float(neg_query_prob)
        self.resample_each_epoch = bool(resample_each_epoch)
        self.random_query = bool(random_query)
        self._base_seed = int(seed)
        self._max_rg_cache = max(1, int(max_rg_cache))
        self._rg_cache: "OrderedDict[Tuple[int, int], List[bytes]]" = OrderedDict()

        excluded = {s.lower() for s in exclude_sources}
        meta_cols = ["bbox", "resolution", "source", "name", "OCR", "description", "purpose"]
        samples: List[Dict[str, Any]] = []

        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in meta_cols if c in avail]
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=cols)
                n_rg = tbl.num_rows
                bboxes = tbl["bbox"].to_pylist()
                resolutions = tbl["resolution"].to_pylist() if "resolution" in cols else [None] * n_rg
                sources = tbl["source"].to_pylist() if "source" in cols else [""] * n_rg
                names = tbl["name"].to_pylist() if "name" in cols else [None] * n_rg
                ocrs = tbl["OCR"].to_pylist() if "OCR" in cols else [None] * n_rg
                descs = tbl["description"].to_pylist() if "description" in cols else [None] * n_rg
                purps = tbl["purpose"].to_pylist() if "purpose" in cols else [None] * n_rg

                for r_idx in range(n_rg):
                    src = str(sources[r_idx] or "").lower()
                    if src in excluded:
                        continue
                    box = bboxes[r_idx]
                    res = resolutions[r_idx]
                    if not box or len(box) != 4 or not res or len(res) != 2:
                        continue
                    w, h = float(res[0]), float(res[1])
                    if w <= 1.0 or h <= 1.0:
                        continue

                    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
                        x1, y1, x2, y2 = x1 / w, y1 / h, x2 / w, y2 / h
                    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
                    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
                    if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < min_box_area:
                        continue

                    queries: List[str] = []
                    nm = str(names[r_idx] or "").strip()
                    if 2 <= len(nm) <= 80:
                        queries.append(nm)
                    ocr_s = str(ocrs[r_idx] or "").strip()
                    if 2 <= len(ocr_s) <= 60 and any(ch.isalnum() for ch in ocr_s):
                        queries.append(ocr_s)
                    desc_s = str(descs[r_idx] or "").strip()
                    if 4 <= len(desc_s) <= 100:
                        queries.append(desc_s)
                    purp_s = str(purps[r_idx] or "").strip()
                    if 4 <= len(purp_s) <= 80:
                        queries.append(purp_s)
                    if not queries:
                        continue

                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "queries": queries,
                            "box": [x1, y1, x2, y2],
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        if max_samples is not None and max_samples < len(samples):
            self.samples = samples[:max_samples]
        else:
            self.samples = samples
        self._rng = random.Random(seed + 5113)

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
        self._rng = random.Random(self._base_seed + 5113 + epoch * 997)

    def _load_image_bytes(self, f_idx: int, rg_idx: int, r_idx: int) -> bytes:
        import pyarrow.parquet as pq

        key = (f_idx, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is not None:
            self._rg_cache.move_to_end(key)
            return cached[r_idx]

        pf = pq.ParquetFile(self.parquet_files[f_idx])
        col = pf.read_row_group(rg_idx, columns=["image"])["image"].to_pylist()
        img_bytes_list = [item["bytes"] for item in col]
        self._rg_cache[key] = img_bytes_list
        if len(self._rg_cache) > self._max_rg_cache:
            self._rg_cache.popitem(last=False)
        return img_bytes_list[r_idx]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        raw = self._load_image_bytes(rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")

        if self.neg_query_prob > 0.0 and len(self.all_samples) > 1 and self._rng.random() < self.neg_query_prob:
            cur_q_low = {q.lower() for q in rec["queries"]}
            for _ in range(5):
                other = self.all_samples[self._rng.randrange(len(self.all_samples))]
                cand_q = other["queries"][0]
                if cand_q.lower() not in cur_q_low:
                    return {
                        "image": img,
                        "image_id": rec["f_idx"] * 100000 + rec["rg_idx"] * 1000 + rec["r_idx"],
                        "category_id": -1,
                        "query": cand_q,
                        "boxes": torch.zeros((0, 4), dtype=torch.float32),
                        "is_negative": True,
                        "source": "wave_ui",
                        "width": img.width,
                        "height": img.height,
                    }

        query = self._rng.choice(rec["queries"]) if self.random_query else rec["queries"][0]
        return {
            "image": img,
            "image_id": rec["f_idx"] * 100000 + rec["rg_idx"] * 1000 + rec["r_idx"],
            "category_id": 0,
            "query": query,
            "boxes": torch.tensor([rec["box"]], dtype=torch.float32),
            "is_negative": False,
            "source": "wave_ui",
            "width": img.width,
            "height": img.height,
        }


class FunsdWordGroundingDataset(Dataset):
    """Document word & phrase OCR grounding dataset from `nielsr/funsd-layoutlmv3` parquets.

    Groups consecutive tokens sharing identical LayoutLMv3 bboxes into exact word/phrase spans
    and merges duplicate texts on the same page into multi-object GT box sets.
    """

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        neg_query_prob: float = 0.10,
        min_box_area: float = 5e-5,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_file_patterns(parquet_files)
        self.max_samples = max_samples
        self.neg_query_prob = float(neg_query_prob)
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)

        self._page_bytes: List[bytes] = []
        samples: List[Dict[str, Any]] = []
        all_queries_set: Set[str] = set()

        for pf_path in self.parquet_files:
            tbl = pq.read_table(pf_path, columns=["tokens", "bboxes", "image"])
            tokens_col = tbl["tokens"].to_pylist()
            bboxes_col = tbl["bboxes"].to_pylist()
            images_col = tbl["image"].to_pylist()

            for tokens, bboxes, img_obj in zip(tokens_col, bboxes_col, images_col):
                page_idx = len(self._page_bytes)
                self._page_bytes.append(img_obj["bytes"])

                # Group consecutive tokens sharing the exact same LayoutLMv3 bbox into one phrase
                spans: List[Tuple[str, Tuple[int, int, int, int]]] = []
                cur_words: List[str] = []
                cur_box: Optional[Tuple[int, int, int, int]] = None
                for tok, bx in zip(tokens, bboxes):
                    if not bx or len(bx) != 4:
                        continue
                    bt = (int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))
                    if cur_box is not None and bt == cur_box:
                        cur_words.append(str(tok))
                    else:
                        if cur_box is not None and cur_words:
                            spans.append((" ".join(cur_words).strip(), cur_box))
                        cur_words = [str(tok)]
                        cur_box = bt
                if cur_box is not None and cur_words:
                    spans.append((" ".join(cur_words).strip(), cur_box))

                # Group identical normalized text spans on this page into multi-instance targets
                by_text: Dict[str, Tuple[str, List[List[float]]]] = {}
                for text, bt in spans:
                    alnum = sum(1 for ch in text if ch.isalnum())
                    if alnum < 2 or len(text) > 70:
                        continue
                    x1 = max(0.0, min(1.0, bt[0] / 1000.0))
                    y1 = max(0.0, min(1.0, bt[1] / 1000.0))
                    x2 = max(0.0, min(1.0, bt[2] / 1000.0))
                    y2 = max(0.0, min(1.0, bt[3] / 1000.0))
                    if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < min_box_area:
                        continue
                    key = text.lower()
                    if key not in by_text:
                        by_text[key] = (text, [[x1, y1, x2, y2]])
                    else:
                        by_text[key][1].append([x1, y1, x2, y2])

                page_keys = set(by_text.keys())
                for key, (orig_text, b_list) in by_text.items():
                    all_queries_set.add(orig_text)
                    samples.append(
                        {
                            "page_idx": page_idx,
                            "query": orig_text,
                            "boxes": b_list,
                            "page_keys": page_keys,
                        }
                    )

        self._all_queries = sorted(all_queries_set)
        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        if max_samples is not None and max_samples < len(samples):
            self.samples = samples[:max_samples]
        else:
            self.samples = samples
        self._rng = random.Random(seed + 6131)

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
        self._rng = random.Random(self._base_seed + 6131 + epoch * 997)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = Image.open(io.BytesIO(self._page_bytes[rec["page_idx"]])).convert("RGB")

        if self.neg_query_prob > 0.0 and len(self._all_queries) > 1 and self._rng.random() < self.neg_query_prob:
            for _ in range(5):
                neg_q = self._rng.choice(self._all_queries)
                if neg_q.lower() not in rec["page_keys"]:
                    return {
                        "image": img,
                        "image_id": rec["page_idx"],
                        "category_id": -1,
                        "query": neg_q,
                        "boxes": torch.zeros((0, 4), dtype=torch.float32),
                        "is_negative": True,
                        "source": "funsd",
                        "width": img.width,
                        "height": img.height,
                    }

        return {
            "image": img,
            "image_id": rec["page_idx"],
            "category_id": 0,
            "query": rec["query"],
            "boxes": torch.tensor(rec["boxes"], dtype=torch.float32),
            "is_negative": False,
            "source": "funsd",
            "width": img.width,
            "height": img.height,
        }


class ScreenSpotDataset(Dataset):
    """Evaluation loader for `rootsautomation/ScreenSpot` (Web + Desktop + Mobile GUI benchmark)."""

    def __init__(
        self,
        parquet_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        max_rg_cache: int = 3,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self.parquet_files = _expand_file_patterns(parquet_files)
        self._max_rg_cache = max(1, int(max_rg_cache))
        self._rg_cache: "OrderedDict[Tuple[int, int], List[bytes]]" = OrderedDict()

        samples: List[Dict[str, Any]] = []
        for f_idx, pf_path in enumerate(self.parquet_files):
            pf = pq.ParquetFile(pf_path)
            cols = [c for c in ("bbox", "instruction", "data_type", "data_source") if c in pf.schema_arrow.names]
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=cols)
                bboxes = tbl["bbox"].to_pylist()
                insts = tbl["instruction"].to_pylist()
                dtypes = tbl["data_type"].to_pylist() if "data_type" in cols else [""] * tbl.num_rows
                dsources = tbl["data_source"].to_pylist() if "data_source" in cols else [""] * tbl.num_rows

                for r_idx, (box, inst, dt, ds) in enumerate(zip(bboxes, insts, dtypes, dsources)):
                    q = str(inst or "").strip()
                    if not q or not box or len(box) != 4:
                        continue
                    x1 = max(0.0, min(1.0, float(box[0])))
                    y1 = max(0.0, min(1.0, float(box[1])))
                    x2 = max(0.0, min(1.0, float(box[2])))
                    y2 = max(0.0, min(1.0, float(box[3])))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    samples.append(
                        {
                            "f_idx": f_idx,
                            "rg_idx": rg_idx,
                            "r_idx": r_idx,
                            "query": q,
                            "box": [x1, y1, x2, y2],
                            "data_type": str(dt or ""),
                            "data_source": str(ds or ""),
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples

    def _load_image_bytes(self, f_idx: int, rg_idx: int, r_idx: int) -> bytes:
        import pyarrow.parquet as pq

        key = (f_idx, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is not None:
            self._rg_cache.move_to_end(key)
            return cached[r_idx]
        pf = pq.ParquetFile(self.parquet_files[f_idx])
        col = pf.read_row_group(rg_idx, columns=["image"])["image"].to_pylist()
        img_bytes_list = [item["bytes"] for item in col]
        self._rg_cache[key] = img_bytes_list
        if len(self._rg_cache) > self._max_rg_cache:
            self._rg_cache.popitem(last=False)
        return img_bytes_list[r_idx]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        raw = self._load_image_bytes(rec["f_idx"], rec["rg_idx"], rec["r_idx"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return {
            "image": img,
            "image_id": rec["f_idx"] * 10000 + rec["rg_idx"] * 200 + rec["r_idx"],
            "category_id": 0,
            "query": rec["query"],
            "boxes": torch.tensor([rec["box"]], dtype=torch.float32),
            "is_negative": False,
            "source": "screenspot",
            "data_type": rec["data_type"],
            "data_source": rec["data_source"],
            "width": img.width,
            "height": img.height,
        }


class CustomJsonlGroundingDataset(Dataset):
    """Drop-in custom user-labeled grounding dataset from JSONL files.

    Each JSONL line:
      {"image": "path/to/img.jpg", "query": "car headlight", "boxes": [[x1, y1, x2, y2], ...]}
    Automatically normalizes pixel boxes (> 1.5) using the image dimensions; empty `boxes: []`
    acts as an explicit negative sample.
    """

    def __init__(
        self,
        jsonl_files: Sequence[str],
        max_samples: Optional[int] = None,
        seed: int = 42,
        resample_each_epoch: bool = False,
    ) -> None:
        super().__init__()
        self.max_samples = max_samples
        self.resample_each_epoch = bool(resample_each_epoch)
        self._base_seed = int(seed)

        samples: List[Dict[str, Any]] = []
        for jf in _expand_file_patterns(jsonl_files):
            base_dir = os.path.dirname(os.path.abspath(jf))
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    img_path = rec["image"]
                    if not os.path.isabs(img_path):
                        img_path = os.path.join(base_dir, img_path)
                    if not os.path.exists(img_path):
                        continue
                    q = str(rec["query"]).strip()
                    if not q:
                        continue
                    samples.append(
                        {
                            "path": img_path,
                            "query": q,
                            "boxes": rec.get("boxes", []),
                            "source": str(rec.get("source", "custom")),
                        }
                    )

        rng = random.Random(seed)
        rng.shuffle(samples)
        self.all_samples = samples
        self.samples = samples[:max_samples] if (max_samples is not None and max_samples < len(samples)) else samples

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

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("RGB")
        w, h = float(img.width), float(img.height)
        norm_boxes: List[List[float]] = []
        for b in rec["boxes"]:
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
                x1, y1, x2, y2 = x1 / w, y1 / h, x2 / w, y2 / h
            x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
            x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
            if x2 > x1 and y2 > y1:
                norm_boxes.append([x1, y1, x2, y2])
        boxes_t = torch.tensor(norm_boxes, dtype=torch.float32) if norm_boxes else torch.zeros((0, 4), dtype=torch.float32)
        return {
            "image": img,
            "image_id": idx,
            "category_id": 0 if norm_boxes else -1,
            "query": rec["query"],
            "boxes": boxes_t,
            "is_negative": len(norm_boxes) == 0,
            "source": rec["source"],
            "width": img.width,
            "height": img.height,
        }


class MultiSourceGroundingDataset(Dataset):
    """Deterministically mixes N grounding datasets (COCO, RefCOCO, WaveUI, FUNSD, Custom) per epoch."""

    def __init__(
        self,
        sources: Sequence[Tuple[str, Dataset, float]],
        epoch_samples: int = 6000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.sources: List[Tuple[str, Dataset, float]] = [(n, ds, float(w)) for n, ds, w in sources if len(ds) > 0 and w > 0.0]
        assert self.sources, "MultiSourceGroundingDataset requires at least one non-empty dataset."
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
                c = max(1, int(round(self.epoch_samples * (w / w_tot))))
                c = min(c, rem)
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


def identity_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch size 1 pass-through collate for dynamic-resolution PIL images."""
    assert len(batch) == 1, "Dynamic-resolution VLM grounding uses batch_size=1 with grad accumulation."
    return batch[0]
