"""Per-architecture exact coordinate-to-token index mapper (Reviewer C P1-2 Fix).

Maps 2D pixel masks, bounding boxes, and point coordinates to exact visual token indices
for BOTH:
- Post-merge LLM visual-prefix tokens (used for U_perp extraction, H1 clamping, H2 LLM masking)
- Pre-merge ViT patch tokens (used for H2 ViT bidirectional masking)

Explicitly handles every architecture quirk verified live on 2026-12-04:
1. Qwen2.5-VL (patch=14, merge=2): 448^2 -> ViT 32x32=1024, LLM 16x16=256 contiguous.
2. Qwen3-VL   (patch=16, merge=2): 448^2 -> ViT 28x28=784,  LLM 14x14=196 contiguous; min_layer=3 (post-DeepStack).
3. InternVL3  (patch=14, merge=2, crop_to_patches=False/max_patches=1): 448^2 -> ViT 32x32=1024 (+CLS), LLM 16x16=256.
4. Pixtral-12B (patch=16, merge=1): 448^2 -> ViT 28x28=784, LLM 28x29=812 with [IMG_BREAK]/[IMG_END] at col=28!
5. LLaVA-OneVision (patch=14, img=384 -> 27x27=729 base): handles BOTH AnyRes base+grid+image_newline
   (729 + 27*28 = 1485 visual tokens) AND base-only (729 visual tokens), verified dynamically against actual token count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class TokenPartitions:
    """Disjoint visual-token index sets (relative to visual-prefix start = 0)."""

    target_A: Tuple[int, ...]
    target_B: Tuple[int, ...]
    inducer: Tuple[int, ...]
    background: Tuple[int, ...]
    special_breaks: Tuple[int, ...]
    total_visual_tokens: int

    def verify_disjoint(self) -> None:
        sets = [
            set(self.target_A),
            set(self.target_B),
            set(self.inducer),
            set(self.background),
            set(self.special_breaks),
        ]
        seen: Set[int] = set()
        for s in sets:
            if seen & s:
                raise AssertionError(f"Overlapping token indices across partitions: {seen & s}")
            seen |= s
        if seen != set(range(self.total_visual_tokens)):
            missing = set(range(self.total_visual_tokens)) - seen
            extra = seen - set(range(self.total_visual_tokens))
            raise AssertionError(
                f"Partitions do not cover 0..{self.total_visual_tokens - 1}: missing={len(missing)}, extra={len(extra)}"
            )


class ArchitectureTokenMapper:
    """Exact coordinate-to-token mapper for all 4 VLM families."""

    def __init__(
        self,
        family: str,
        image_size: int = 448,
        patch_size: Optional[int] = None,
        merge_size: Optional[int] = None,
        llava_layout: str = "anyres_base_plus_grid",
    ) -> None:
        self.family = family
        self.image_size = int(image_size)
        self.llava_layout = llava_layout

        if family == "qwen2_5_vl":
            self.patch_size = patch_size or 14
            self.merge_size = merge_size or 2
            self.has_vit_cls = False
            self.min_intervention_layer = 0
        elif family == "qwen3_vl":
            self.patch_size = patch_size or 16
            self.merge_size = merge_size or 2
            self.has_vit_cls = False
            self.min_intervention_layer = 3  # Strictly post-DeepStack [8, 16, 24] -> layers {0, 1, 2}
        elif family == "internvl3":
            self.patch_size = patch_size or 14
            self.merge_size = merge_size or 2
            self.has_vit_cls = True  # InternViT prepends 1 CLS token before 32x32 patches
            self.min_intervention_layer = 0
        elif family == "pixtral":
            self.patch_size = patch_size or 16
            self.merge_size = merge_size or 1
            self.has_vit_cls = False
            self.min_intervention_layer = 0
        elif family == "llava_onevision":
            self.patch_size = patch_size or 14
            self.merge_size = merge_size or 1
            self.has_vit_cls = False  # SigLIP has no CLS token
            self.min_intervention_layer = 0
        else:
            raise ValueError(f"Unsupported architecture family: {family!r}")

        if family == "llava_onevision":
            # SigLIP-384 uses floor(384 / 14) = 27 patches per side
            self.vit_grid_h = self.image_size // self.patch_size
            self.vit_grid_w = self.image_size // self.patch_size
        else:
            if self.image_size % (self.patch_size * self.merge_size) != 0:
                raise ValueError(
                    f"image_size={self.image_size} must be divisible by patch*merge={self.patch_size * self.merge_size}"
                )
            self.vit_grid_h = self.image_size // self.patch_size
            self.vit_grid_w = self.image_size // self.patch_size

        self.llm_grid_h = self.vit_grid_h // self.merge_size
        self.llm_grid_w = self.vit_grid_w // self.merge_size

    @property
    def num_vit_tokens(self) -> int:
        return self.vit_grid_h * self.vit_grid_w + (1 if self.has_vit_cls else 0)

    @property
    def num_llm_visual_tokens(self) -> int:
        if self.family == "pixtral":
            # Each row has llm_grid_w image tokens + 1 [IMG_BREAK]/[IMG_END] token!
            return self.llm_grid_h * (self.llm_grid_w + 1)
        if self.family == "llava_onevision":
            base = self.llm_grid_h * self.llm_grid_w
            if self.llava_layout == "base_only":
                return base
            if self.llava_layout == "anyres_base_plus_grid":
                # Base 27x27 (729) + AnyRes grid 27x(27+1 image_newline) = 756 -> 1485
                return base + self.llm_grid_h * (self.llm_grid_w + 1)
            raise ValueError(f"Unknown llava_layout: {self.llava_layout!r}")
        return self.llm_grid_h * self.llm_grid_w

    def assert_matches_runtime_token_count(self, actual_count: int) -> None:
        """Fail closed if HuggingFace processor emits an unexpected visual token count."""
        if self.family == "llava_onevision":
            base = self.llm_grid_h * self.llm_grid_w
            anyres = base + self.llm_grid_h * (self.llm_grid_w + 1)
            if actual_count == base:
                self.llava_layout = "base_only"
                return
            if actual_count == anyres:
                self.llava_layout = "anyres_base_plus_grid"
                return
        if actual_count != self.num_llm_visual_tokens:
            raise AssertionError(
                f"Visual token count mismatch for {self.family} ({self.image_size}px): "
                f"mapper expects {self.num_llm_visual_tokens}, runtime processor emitted {actual_count}!"
            )

    def llm_grid_cell_to_token_indices(self, row: int, col: int) -> Tuple[int, ...]:
        """Return all LLM visual-prefix token indices corresponding to spatial cell (row, col)."""
        if not (0 <= row < self.llm_grid_h and 0 <= col < self.llm_grid_w):
            raise IndexError(f"Cell ({row}, {col}) out of bounds ({self.llm_grid_h}, {self.llm_grid_w})")
        if self.family == "pixtral":
            # Stride is W_p + 1 (29 for 448px); col == W_p is [IMG_BREAK] / [IMG_END]
            return (row * (self.llm_grid_w + 1) + col,)
        if self.family == "llava_onevision":
            base_idx = row * self.llm_grid_w + col
            if self.llava_layout == "base_only":
                return (base_idx,)
            base_total = self.llm_grid_h * self.llm_grid_w
            grid_idx = base_total + row * (self.llm_grid_w + 1) + col
            return (base_idx, grid_idx)
        return (row * self.llm_grid_w + col,)

    def special_break_indices(self) -> Tuple[int, ...]:
        """Return token indices of structural break/newline tokens (never target/inducer/bg)."""
        if self.family == "pixtral":
            stride = self.llm_grid_w + 1
            return tuple(r * stride + self.llm_grid_w for r in range(self.llm_grid_h))
        if self.family == "llava_onevision" and self.llava_layout == "anyres_base_plus_grid":
            base_total = self.llm_grid_h * self.llm_grid_w
            stride = self.llm_grid_w + 1
            return tuple(base_total + r * stride + self.llm_grid_w for r in range(self.llm_grid_h))
        return ()

    def vit_patch_to_token_index(self, row: int, col: int) -> int:
        """Map pre-merge ViT patch (row, col) to its ViT sequence index."""
        if not (0 <= row < self.vit_grid_h and 0 <= col < self.vit_grid_w):
            raise IndexError(f"ViT patch ({row}, {col}) out of bounds ({self.vit_grid_h}, {self.vit_grid_w})")
        offset = 1 if self.has_vit_cls else 0
        if self.family in ("qwen2_5_vl", "qwen3_vl"):
            # Qwen2.5-VL / Qwen3-VL pack ViT patches in 2x2 merge-block order:
            # (r // 2, c // 2, r % 2, c % 2)
            mr, mc = row // self.merge_size, col // self.merge_size
            lr, lc = row % self.merge_size, col % self.merge_size
            block_idx = mr * self.llm_grid_w + mc
            intra_idx = lr * self.merge_size + lc
            return offset + block_idx * (self.merge_size * self.merge_size) + intra_idx
        return offset + row * self.vit_grid_w + col

    def _downsample_mask_fractions(self, mask: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
        """Compute fraction of active pixels inside each (grid_h, grid_w) spatial cell."""
        H, W = mask.shape
        out = np.zeros((grid_h, grid_w), dtype=np.float32)
        y_edges = np.linspace(0, H, grid_h + 1, dtype=int)
        x_edges = np.linspace(0, W, grid_w + 1, dtype=int)
        for r in range(grid_h):
            y0, y1 = y_edges[r], y_edges[r + 1]
            for c in range(grid_w):
                x0, x1 = x_edges[c], x_edges[c + 1]
                cell = mask[y0:y1, x0:x1]
                out[r, c] = float(cell.mean()) if cell.size > 0 else 0.0
        return out

    def partition_llm_tokens(
        self,
        mask_A: np.ndarray,
        mask_B: np.ndarray,
        mask_inducer: np.ndarray,
        target_thresh: float = 0.08,
        inducer_thresh: float = 0.05,
    ) -> TokenPartitions:
        """Partition all LLM visual-prefix tokens into disjoint (A, B, Inducer, BG, Breaks)."""
        fA = self._downsample_mask_fractions(mask_A, self.llm_grid_h, self.llm_grid_w)
        fB = self._downsample_mask_fractions(mask_B, self.llm_grid_h, self.llm_grid_w)
        fI = self._downsample_mask_fractions(mask_inducer, self.llm_grid_h, self.llm_grid_w)

        tA: List[int] = []
        tB: List[int] = []
        tI: List[int] = []
        tBG: List[int] = []

        for r in range(self.llm_grid_h):
            for c in range(self.llm_grid_w):
                idxs = self.llm_grid_cell_to_token_indices(r, c)
                a_v, b_v, i_v = float(fA[r, c]), float(fB[r, c]), float(fI[r, c])
                if a_v >= target_thresh and a_v >= b_v:
                    tA.extend(idxs)
                elif b_v >= target_thresh:
                    tB.extend(idxs)
                elif i_v >= inducer_thresh:
                    tI.extend(idxs)
                else:
                    tBG.extend(idxs)

        # Fallback: guarantee non-empty target sets whenever pixel mask is non-empty
        if mask_A.any() and not tA:
            r, c = divmod(int(np.argmax(fA)), self.llm_grid_w)
            idxs = self.llm_grid_cell_to_token_indices(r, c)
            for idx in idxs:
                if idx in tB:
                    tB.remove(idx)
                if idx in tI:
                    tI.remove(idx)
                if idx in tBG:
                    tBG.remove(idx)
                tA.append(idx)
        if mask_B.any() and not tB:
            r, c = divmod(int(np.argmax(fB)), self.llm_grid_w)
            idxs = self.llm_grid_cell_to_token_indices(r, c)
            for idx in idxs:
                if idx in tI:
                    tI.remove(idx)
                if idx in tBG:
                    tBG.remove(idx)
                if idx not in tA:
                    tB.append(idx)

        parts = TokenPartitions(
            target_A=tuple(sorted(tA)),
            target_B=tuple(sorted(tB)),
            inducer=tuple(sorted(tI)),
            background=tuple(sorted(tBG)),
            special_breaks=self.special_break_indices(),
            total_visual_tokens=self.num_llm_visual_tokens,
        )
        parts.verify_disjoint()
        return parts

    def partition_vit_tokens(
        self,
        mask_A: np.ndarray,
        mask_B: np.ndarray,
        mask_inducer: np.ndarray,
        target_thresh: float = 0.10,
        inducer_thresh: float = 0.05,
    ) -> TokenPartitions:
        """Partition pre-merge ViT patch tokens into disjoint sets for H2 ViT bidirectional masking."""
        fA = self._downsample_mask_fractions(mask_A, self.vit_grid_h, self.vit_grid_w)
        fB = self._downsample_mask_fractions(mask_B, self.vit_grid_h, self.vit_grid_w)
        fI = self._downsample_mask_fractions(mask_inducer, self.vit_grid_h, self.vit_grid_w)

        tA: List[int] = []
        tB: List[int] = []
        tI: List[int] = []
        tBG: List[int] = []
        specials = (0,) if self.has_vit_cls else ()

        for r in range(self.vit_grid_h):
            for c in range(self.vit_grid_w):
                idx = self.vit_patch_to_token_index(r, c)
                a_v, b_v, i_v = float(fA[r, c]), float(fB[r, c]), float(fI[r, c])
                if a_v >= target_thresh and a_v >= b_v:
                    tA.append(idx)
                elif b_v >= target_thresh:
                    tB.append(idx)
                elif i_v >= inducer_thresh:
                    tI.append(idx)
                else:
                    tBG.append(idx)

        parts = TokenPartitions(
            target_A=tuple(sorted(tA)),
            target_B=tuple(sorted(tB)),
            inducer=tuple(sorted(tI)),
            background=tuple(sorted(tBG)),
            special_breaks=specials,
            total_visual_tokens=self.num_vit_tokens,
        )
        parts.verify_disjoint()
        return parts

    def map_point_neighborhood(
        self,
        y_norm: float,
        x_norm: float,
        radius_cells: int = 1,
    ) -> Tuple[int, ...]:
        """Map a normalized point (y_norm, x_norm) in [0, 1]^2 to a (2r+1)x(2r+1) LLM token neighborhood.

        Used for Depth-Anything/DA-2K point-pair pooling (default radius_cells=1 -> 3x3 patches).
        """
        cr = int(np.clip(round(y_norm * (self.llm_grid_h - 1)), 0, self.llm_grid_h - 1))
        cc = int(np.clip(round(x_norm * (self.llm_grid_w - 1)), 0, self.llm_grid_w - 1))
        idxs: List[int] = []
        for r in range(max(0, cr - radius_cells), min(self.llm_grid_h, cr + radius_cells + 1)):
            for c in range(max(0, cc - radius_cells), min(self.llm_grid_w, cc + radius_cells + 1)):
                idxs.extend(self.llm_grid_cell_to_token_indices(r, c))
        return tuple(sorted(set(idxs)))

    def map_bbox(self, x0_norm: float, y0_norm: float, x1_norm: float, y1_norm: float) -> Tuple[int, ...]:
        """Map a normalized bounding box [x0, y0, x1, y1] in [0, 1]^4 to LLM visual token indices.

        Used for nyu-visionx/CV-Bench 3D Depth object bounding boxes.
        """
        r0 = int(np.clip(np.floor(min(y0_norm, y1_norm) * self.llm_grid_h), 0, self.llm_grid_h - 1))
        r1 = int(np.clip(np.ceil(max(y0_norm, y1_norm) * self.llm_grid_h), r0 + 1, self.llm_grid_h))
        c0 = int(np.clip(np.floor(min(x0_norm, x1_norm) * self.llm_grid_w), 0, self.llm_grid_w - 1))
        c1 = int(np.clip(np.ceil(max(x0_norm, x1_norm) * self.llm_grid_w), c0 + 1, self.llm_grid_w))
        idxs: List[int] = []
        for r in range(r0, r1):
            for c in range(c0, c1):
                idxs.extend(self.llm_grid_cell_to_token_indices(r, c))
        return tuple(sorted(set(idxs)))
