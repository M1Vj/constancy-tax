"""Ungated external 3D/2D/Illusion dataset loaders with Reviewer C P1-2 DA-2K point-pooling & fallback band.

Datasets (all live-verified ungated on 2026-12-04):
- nyu-visionx/CV-Bench (3D/Depth [bbox], 3D/Distance, 2D)
- Depth-Anything/DA-2K (point pairs [h, w], primary |y1 - y2| < 0.05H, auto fallback < 0.10H if < 150 pairs)
- BLINK-Benchmark/BLINK (Relative_Depth, Spatial_Relation)
- lmms-lab/HallusionBench (textbook optical illusions sanity benchmark)
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

from PIL import Image


@dataclass
class DepthPairSample:
    """One non-illusory 3D depth comparison sample with normalized regions A and B."""

    sample_id: str
    source: str
    image: Image.Image
    region_type: str  # "point" (DA-2K) or "bbox" (CV-Bench)
    region_A: Tuple[float, ...]  # (y_norm, x_norm) for point OR (x0, y0, x1, y1) for bbox
    region_B: Tuple[float, ...]
    y_A_farther: int  # 1 if A is farther than B, 0 if B is farther than A
    dy_norm: float
    metadata: Dict[str, Any]


@dataclass
class VQABenchmarkSample:
    """One real-world VQA benchmark item (BLINK Relative_Depth, CV-Bench-3D Distance, HallusionBench)."""

    sample_id: str
    source: str
    image: Image.Image
    prompt: str
    choice_tokens: Tuple[str, str]  # e.g. ("A", "B") or ("Yes", "No")
    gold_index: int  # 0 or 1
    metadata: Dict[str, Any]


def filter_da2k_annotations(
    annotations: Dict[str, List[Dict[str, Any]]],
    primary_dy_band: float = 0.05,
    fallback_dy_band: float = 0.10,
    min_pairs: int = 150,
    image_dims: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Filter DA-2K point pairs by vertical-coordinate match |y1 - y2| < band * H.

    Automatically widens from primary_dy_band (0.05) to fallback_dy_band (0.10) if fewer than
    min_pairs survive, per Reviewer C P1-2.
    """
    all_pairs: List[Dict[str, Any]] = []
    for rel_path, entries in sorted(annotations.items()):
        for idx, entry in enumerate(entries):
            p1 = entry.get("point1") or entry.get("closer_point")
            p2 = entry.get("point2") or entry.get("farther_point")
            if not p1 or not p2:
                continue
            # DA-2K JSON stores [row (h), col (w)] in pixels (or normalized)
            if image_dims and rel_path in image_dims:
                H, W = image_dims[rel_path]
            else:
                H = max(float(entry.get("height", 0)), float(p1[0]), float(p2[0]), 1.0)
                W = max(float(entry.get("width", 0)), float(p1[1]), float(p2[1]), 1.0)
            y1 = float(p1[0]) / H if float(p1[0]) > 1.0 else float(p1[0])
            x1 = float(p1[1]) / W if float(p1[1]) > 1.0 else float(p1[1])
            y2 = float(p2[0]) / H if float(p2[0]) > 1.0 else float(p2[0])
            x2 = float(p2[1]) / W if float(p2[1]) > 1.0 else float(p2[1])
            dy = abs(y1 - y2)
            # In DA-2K annotations, closer_point is closer -> farther_point is farther!
            # Randomize A/B assignment deterministically by idx parity so y_A_farther is 50/50 balanced
            if idx % 2 == 0:
                reg_A, reg_B, label = (y2, x2), (y1, x1), 1  # A = farther
            else:
                reg_A, reg_B, label = (y1, x1), (y2, x2), 0  # A = closer
            all_pairs.append(
                {
                    "sample_id": f"da2k_{Path(rel_path).stem}_{idx}",
                    "rel_path": rel_path,
                    "region_A": reg_A,
                    "region_B": reg_B,
                    "y_A_farther": label,
                    "dy_norm": dy,
                }
            )

    primary = [p for p in all_pairs if p["dy_norm"] < primary_dy_band]
    if len(primary) >= min_pairs:
        return primary, primary_dy_band
    fallback = [p for p in all_pairs if p["dy_norm"] < fallback_dy_band]
    if len(fallback) >= min_pairs:
        return fallback, fallback_dy_band
    # Last resort: sort by smallest dy_norm
    all_pairs.sort(key=lambda p: p["dy_norm"])
    return all_pairs[: max(min_pairs, len(fallback))], (
        all_pairs[min(len(all_pairs) - 1, max(min_pairs, len(fallback)) - 1)]["dy_norm"]
        if all_pairs
        else fallback_dy_band
    )


def load_da2k_pairs(
    max_pairs: int = 400,
    image_size: int = 448,
    primary_dy_band: float = 0.05,
    fallback_dy_band: float = 0.10,
    min_pairs: int = 150,
    cache_dir: Optional[str] = None,
) -> Tuple[List[DepthPairSample], Dict[str, Any]]:
    """Download and load Depth-Anything/DA-2K matched-y real 3D depth point pairs."""
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download(
        repo_id="Depth-Anything/DA-2K",
        filename="DA-2K.zip",
        repo_type="dataset",
        cache_dir=cache_dir,
    )
    samples: List[DepthPairSample] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        ann_name = next((n for n in names if n.endswith("annotations.json")), None)
        if ann_name is None:
            raise FileNotFoundError("annotations.json not found inside DA-2K.zip")
        annotations = json.loads(zf.read(ann_name).decode("utf-8"))
        prefix = str(Path(ann_name).parent)
        prefix = "" if prefix == "." else prefix + "/"

        # Inspect true image dimensions for exact dy normalization
        img_dims: Dict[str, Tuple[int, int]] = {}
        name_set = set(names)
        for rel_path in annotations:
            cand = rel_path if rel_path in name_set else (prefix + rel_path)
            if cand in name_set:
                with Image.open(io.BytesIO(zf.read(cand))) as im:
                    W, H = im.size
                    img_dims[rel_path] = (H, W)

        selected, used_band = filter_da2k_annotations(
            annotations,
            primary_dy_band=primary_dy_band,
            fallback_dy_band=fallback_dy_band,
            min_pairs=min_pairs,
            image_dims=img_dims,
        )
        for rec in selected[:max_pairs]:
            rel_path = rec["rel_path"]
            cand = rel_path if rel_path in name_set else (prefix + rel_path)
            if cand not in name_set:
                continue
            im = Image.open(io.BytesIO(zf.read(cand))).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
            samples.append(
                DepthPairSample(
                    sample_id=rec["sample_id"],
                    source="DA-2K",
                    image=im,
                    region_type="point",
                    region_A=rec["region_A"],
                    region_B=rec["region_B"],
                    y_A_farther=rec["y_A_farther"],
                    dy_norm=rec["dy_norm"],
                    metadata={"used_dy_band": used_band},
                )
            )
    return samples, {"total_selected": len(samples), "used_dy_band": used_band, "source": "Depth-Anything/DA-2K"}


def load_cvbench_3d_depth(
    max_samples: int = 300,
    image_size: int = 448,
) -> List[DepthPairSample]:
    """Load nyu-visionx/CV-Bench 3D Depth pairs with object bounding boxes."""
    from datasets import load_dataset

    ds = load_dataset("nyu-visionx/CV-Bench", "3D", split="test")
    out: List[DepthPairSample] = []
    for i, row in enumerate(ds):
        if len(out) >= max_samples:
            break
        if str(row.get("task", "")).lower() != "depth":
            continue
        im = row["image"].convert("RGB")
        W, H = im.size
        bboxes = row.get("bbox") or row.get("bboxes")
        ans = str(row.get("answer", "")).strip().upper()
        # CV-Bench Depth has two colored boxes (A=red/first, B=blue/second) asking which is closer
        if not bboxes or len(bboxes) < 2:
            continue
        b0, b1 = bboxes[0], bboxes[1]
        # Normalize bbox [x, y, w, h] or [x0, y0, x1, y1]
        def _norm_box(b: Sequence[float]) -> Tuple[float, float, float, float]:
            vals = [float(v) for v in b[:4]]
            if max(vals) <= 1.05:
                return (vals[0], vals[1], vals[2], vals[3])
            x0, y0, x2, y2 = vals
            if x2 <= x0 or y2 <= y0:
                x2 = x0 + x2
                y2 = y0 + y2
            return (x0 / W, y0 / H, x2 / W, y2 / H)

        box0 = _norm_box(b0)
        box1 = _norm_box(b1)
        # Answer "(A)" means box0 is closer -> box1 is farther (so if A=box0, y_A_farther=0)
        if "A" in ans:
            y_far = 0
        elif "B" in ans:
            y_far = 1
        else:
            continue
        dy = abs(0.5 * (box0[1] + box0[3]) - 0.5 * (box1[1] + box1[3]))
        out.append(
            DepthPairSample(
                sample_id=f"cvbench3d_{i}",
                source="CV-Bench-3D",
                image=im.resize((image_size, image_size), Image.BICUBIC),
                region_type="bbox",
                region_A=box0,
                region_B=box1,
                y_A_farther=y_far,
                dy_norm=dy,
                metadata={"task": "Depth", "raw_answer": ans},
            )
        )
    return out


def load_blink_task(
    subset: str = "Relative_Depth",
    max_samples: int = 124,
    image_size: int = 448,
) -> List[VQABenchmarkSample]:
    """Load BLINK-Benchmark/BLINK Relative_Depth or Spatial_Relation (val split)."""
    from datasets import load_dataset

    ds = load_dataset("BLINK-Benchmark/BLINK", subset, split="val")
    out: List[VQABenchmarkSample] = []
    for i, row in enumerate(ds):
        if len(out) >= max_samples:
            break
        im = row.get("image_1")
        if im is None:
            continue
        im = im.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
        prompt = str(row.get("prompt", "")).strip() + "\nAnswer with a single letter: A or B."
        ans = str(row.get("answer", "")).strip().upper()
        if "A" in ans:
            gold = 0
        elif "B" in ans:
            gold = 1
        else:
            continue
        out.append(
            VQABenchmarkSample(
                sample_id=f"blink_{subset}_{i}",
                source=f"BLINK/{subset}",
                image=im,
                prompt=prompt,
                choice_tokens=("A", "B"),
                gold_index=gold,
                metadata={"subset": subset},
            )
        )
    return out


def load_hallusionbench_subset(
    max_samples: int = 120,
    image_size: int = 448,
) -> List[VQABenchmarkSample]:
    """Load lmms-lab/HallusionBench visual illusion items for textbook-illusion sanity comparison."""
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/HallusionBench", split="image")
    out: List[VQABenchmarkSample] = []
    for i, row in enumerate(ds):
        if len(out) >= max_samples:
            break
        cat = str(row.get("subcategory", "")).lower()
        # Prioritize geometric/illusion subcategories first
        if "illusion" not in cat and len(out) >= max_samples // 2:
            continue
        im = row.get("image")
        if im is None:
            continue
        im = im.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
        q = str(row.get("question", "")).strip() + " Answer with a single word: Yes or No."
        gt = str(row.get("gt_answer", "")).strip()
        if gt in ("1", "Yes", "yes"):
            gold = 0
        elif gt in ("0", "No", "no"):
            gold = 1
        else:
            continue
        out.append(
            VQABenchmarkSample(
                sample_id=f"hallusion_{i}",
                source="HallusionBench",
                image=im,
                prompt=q,
                choice_tokens=("Yes", "No"),
                gold_index=gold,
                metadata={"subcategory": cat},
            )
        )
    return out
