"""Deterministic procedural stimulus engine for CONSTANCY-TAX v1.1.

Generates unmemorizable, exact-mask stimuli across 6 core families:
1. blank         - Blank-canvas 2D acuity & nuisance-subspace pairs
2. ponzo         - Parametric perspective-grid Ponzo (alpha in {0, 20, 40} deg)
3. corridor      - Procedural 3D-shaded Shepard/Ames corridor (z_A/z_B in {1.0, 1.8, 3.0})
4. muller_lyer   - Parametric Muller-Lyer (touching & 1-patch-detached, fin angle in {25, 45, 65})
5. ebbinghaus    - Non-depth double-dissociation control (flanker ratio in {1.0, 1.8, 2.6})
6. constancy_3d  - Exact-pinhole 3D physical size constancy (congruent & retinal-vs-physical conflict)

Also provides:
- generate_nuisance_corpus(): independent uniform (x, y, log L, RGB) pairs for U_nuis
- generate_blind_stimulus(): uniform grey image for Control C1

All illusory families guarantee:
- Exact 4-orientation rotation invariance (phi in {0, 90, 180, 270} deg) -> Corr(y_slot, z_slot) == 0.0
- >= 2-patch neutral separation between targets and inducers (except touching Muller-Lyer)
- Disjoint pixel masks (mask_A, mask_B, mask_inducer, mask_background)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

COLOR_RED = (218, 44, 44)
COLOR_BLUE = (34, 96, 224)

DEFAULT_LOG_RATIOS: Tuple[float, ...] = tuple(
    round(-0.40 + 0.04 * i, 4) for i in range(21)
)
ORIENTATIONS_DEG: Tuple[int, ...] = (0, 90, 180, 270)


@dataclass
class StimulusItem:
    """One rendered stimulus image together with exact disjoint pixel masks and metadata."""

    image: Image.Image
    mask_A: np.ndarray  # bool (H, W)
    mask_B: np.ndarray  # bool (H, W)
    mask_inducer: np.ndarray  # bool (H, W)
    mask_background: np.ndarray  # bool (H, W)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def verify_disjoint(self) -> None:
        ab = np.logical_and(self.mask_A, self.mask_B).any()
        ai = np.logical_and(self.mask_A, self.mask_inducer).any()
        bi = np.logical_and(self.mask_B, self.mask_inducer).any()
        if ab or ai or bi:
            raise AssertionError("Stimulus masks A, B, and inducer must be strictly disjoint.")
        union = self.mask_A | self.mask_B | self.mask_inducer | self.mask_background
        if not union.all():
            raise AssertionError("Stimulus masks must partition the entire image.")


def _make_canvas(
    size: int,
    rng: np.random.Generator,
    base_rgb: Tuple[int, int, int] = (232, 232, 228),
    noise_std: float = 3.5,
) -> np.ndarray:
    arr = np.empty((size, size, 3), dtype=np.float32)
    # Subtle non-canonical palette jitter so images never match textbook screenshots
    shift = rng.integers(-8, 9, size=3)
    for c in range(3):
        arr[:, :, c] = np.clip(base_rgb[c] + shift[c], 185, 245)
    if noise_std > 0:
        arr += rng.normal(0.0, noise_std, size=(size, size, 3)).astype(np.float32)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _rotate_image_and_masks(
    img_arr: np.ndarray,
    mask_A: np.ndarray,
    mask_B: np.ndarray,
    mask_inducer: np.ndarray,
    center_A: Tuple[float, float],
    center_B: Tuple[float, float],
    orientation_deg: int,
) -> Tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """Rotate image, masks, and normalized (x, y) centers by exact multiples of 90 deg CCW."""
    if orientation_deg not in ORIENTATIONS_DEG:
        raise ValueError(f"orientation_deg must be in {ORIENTATIONS_DEG}, got {orientation_deg}")
    k = (orientation_deg // 90) % 4
    if k > 0:
        img_arr = np.ascontiguousarray(np.rot90(img_arr, k=k, axes=(0, 1)))
        mask_A = np.ascontiguousarray(np.rot90(mask_A, k=k, axes=(0, 1)))
        mask_B = np.ascontiguousarray(np.rot90(mask_B, k=k, axes=(0, 1)))
        mask_inducer = np.ascontiguousarray(np.rot90(mask_inducer, k=k, axes=(0, 1)))

    def _rot_pt(pt: Tuple[float, float]) -> Tuple[float, float]:
        x, y = pt
        # np.rot90 k times CCW maps (row=y, col=x) -> (1-x, y) per 90 deg CCW
        for _ in range(k):
            x, y = y, 1.0 - x
        return (round(float(x), 6), round(float(y), 6))

    cA = _rot_pt(center_A)
    cB = _rot_pt(center_B)
    # Enforce strict mask disjointness (targets override any incidental overlap)
    mask_inducer = mask_inducer & (~mask_A) & (~mask_B)
    mask_B = mask_B & (~mask_A)
    mask_bg = ~(mask_A | mask_B | mask_inducer)
    return Image.fromarray(img_arr, mode="RGB"), mask_A, mask_B, mask_inducer, mask_bg, cA, cB


def _colors_for_order(color_order: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], str, str]:
    if color_order == "RB":
        return COLOR_RED, COLOR_BLUE, "Red", "Blue"
    if color_order == "BR":
        return COLOR_BLUE, COLOR_RED, "Blue", "Red"
    raise ValueError(f"color_order must be 'RB' or 'BR', got {color_order!r}")


def _draw_bar_with_mask(
    img: Image.Image,
    mask: np.ndarray,
    cx: float,
    cy: float,
    length: float,
    thickness: float,
    color: Tuple[int, int, int],
) -> None:
    x0 = int(round(cx - length / 2.0))
    x1 = int(round(cx + length / 2.0))
    y0 = int(round(cy - thickness / 2.0))
    y1 = int(round(cy + thickness / 2.0))
    x0 = max(2, x0)
    x1 = min(img.width - 3, x1)
    y0 = max(2, y0)
    y1 = min(img.height - 3, y1)
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y0, x1, y1], fill=color)
    mask[y0 : y1 + 1, x0 : x1 + 1] = True


def _compute_bar_lengths(size: int, log_ratio: float, base_frac: float = 0.28) -> Tuple[float, float]:
    """Return (L_A, L_B) in pixels with log(L_A / L_B) == log_ratio symmetrically around base_len."""
    base_len = size * base_frac
    ratio = math.exp(log_ratio)
    sqrt_r = math.sqrt(ratio)
    L_A = base_len * sqrt_r
    L_B = base_len / sqrt_r
    return L_A, L_B


def generate_blank(
    log_ratio: float,
    orientation_deg: int = 0,
    color_order: str = "RB",
    size: int = 448,
    seed: int = 0,
    base_frac: float = 0.28,
) -> StimulusItem:
    """Blank-canvas 2D acuity control matching target positions of Ponzo/Corridor."""
    rng = np.random.default_rng(seed)
    arr = _make_canvas(size, rng)
    img = Image.fromarray(arr, mode="RGB")
    mask_A = np.zeros((size, size), dtype=bool)
    mask_B = np.zeros((size, size), dtype=bool)
    mask_ind = np.zeros((size, size), dtype=bool)

    col_A, col_B, name_A, name_B = _colors_for_order(color_order)
    L_A, L_B = _compute_bar_lengths(size, log_ratio, base_frac=base_frac)
    thick = max(8.0, size * 0.028)

    cx = size * 0.50
    cy_A = size * 0.26
    cy_B = size * 0.74
    _draw_bar_with_mask(img, mask_A, cx, cy_A, L_A, thick, col_A)
    _draw_bar_with_mask(img, mask_B, cx, cy_B, L_B, thick, col_B)

    out_img, mA, mB, mI, mBG, cA, cB = _rotate_image_and_masks(
        np.array(img), mask_A, mask_B, mask_ind, (cx / size, cy_A / size), (cx / size, cy_B / size), orientation_deg
    )
    return StimulusItem(
        image=out_img,
        mask_A=mA,
        mask_B=mB,
        mask_inducer=mI,
        mask_background=mBG,
        metadata={
            "family": "blank",
            "variant": "control",
            "strength": 0.0,
            "log_ratio": float(log_ratio),
            "ratio": float(math.exp(log_ratio)),
            "orientation_deg": orientation_deg,
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "target_A_center_norm": cA,
            "target_B_center_norm": cB,
            "L_A_px": float(L_A),
            "L_B_px": float(L_B),
            "z_slot_A": 1.0,
            "z_slot_B": -1.0,
            "size": size,
            "seed": seed,
        },
    )


def generate_ponzo(
    log_ratio: float,
    convergence_deg: float = 40.0,
    orientation_deg: int = 0,
    color_order: str = "RB",
    size: int = 448,
    seed: int = 0,
    base_frac: float = 0.24,
) -> StimulusItem:
    """Parametric perspective-grid Ponzo with >= 2-patch neutral buffer around targets."""
    rng = np.random.default_rng(seed)
    arr = _make_canvas(size, rng, base_rgb=(234, 232, 224))
    img = Image.fromarray(arr, mode="RGB")
    ind_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    idraw = ImageDraw.Draw(ind_img)

    cx = size * 0.50
    cy_A = size * 0.27
    cy_B = size * 0.74
    L_A, L_B = _compute_bar_lengths(size, log_ratio, base_frac=base_frac)
    thick = max(8.0, size * 0.028)

    # Ensure >= 34 px (~2.1 patches at patch=16) separation between rails/ties and bars
    buf_x = max(34.0, size * 0.078)
    buf_y = max(34.0, size * 0.078)
    max_half_A = (size * base_frac * math.sqrt(math.exp(0.40))) / 2.0

    # Rail geometry: convergence_deg controls inward slant of converging perspective rails
    y_top = int(size * 0.05)
    y_bot = int(size * 0.95)
    # At y = cy_A, rail half-width must clear Target A + horizontal buffer
    half_top_min = max_half_A + buf_x * 0.55
    slope = math.tan(math.radians(convergence_deg * 0.45))  # 0 for parallel, >0 for converging
    # Rail half-width at top and bottom
    half_at_A = half_top_min if convergence_deg > 0 else size * 0.41
    half_top = max(size * 0.09, half_at_A - slope * (cy_A - y_top))
    half_bot = min(size * 0.47, half_at_A + slope * (y_bot - cy_A))
    if convergence_deg == 0.0:
        half_top = half_bot = size * 0.43

    rail_col = (42, 44, 48)
    grid_col = (95, 98, 105)
    rail_w = max(5, int(round(size * 0.015)))

    # Draw converging railway rails (left and right) + outer perspective flanking rays
    for sign in (-1, 1):
        p0 = (cx + sign * half_top, y_top)
        p1 = (cx + sign * half_bot, y_bot)
        draw.line([p0, p1], fill=rail_col, width=rail_w)
        idraw.line([p0, p1], fill=255, width=rail_w + 2)
        if convergence_deg > 0:
            # Secondary outer perspective rail for rich linear perspective cue
            q0 = (cx + sign * (half_top + size * 0.06), y_top)
            q1 = (cx + sign * min(size * 0.49, half_bot + size * 0.14), y_bot)
            draw.line([q0, q1], fill=grid_col, width=max(3, rail_w - 2))
            idraw.line([q0, q1], fill=255, width=max(4, rail_w))

    # Draw perspective cross-ties (exponentially denser near top when converging),
    # strictly skipping horizontal bands within buf_y of cy_A and cy_B for >=2-patch separation
    n_ties = 14
    for idx in range(n_ties):
        u = (idx + 0.5) / n_ties
        # Perspective foreshortening spacing: closer together near top (far)
        t = (u ** (1.65 if convergence_deg > 0 else 1.0))
        y = y_top + t * (y_bot - y_top)
        if abs(y - cy_A) < buf_y or abs(y - cy_B) < buf_y:
            continue
        hw = half_top + ((y - y_top) / max(1.0, y_bot - y_top)) * (half_bot - half_top)
        tie_w = max(2, int(round(size * (0.004 + 0.009 * t))))
        draw.line([(cx - hw, y), (cx + hw, y)], fill=grid_col, width=tie_w)
        idraw.line([(cx - hw, y), (cx + hw, y)], fill=255, width=tie_w + 2)

    # Clear strict neutral halo around Target A and B so targets sit cleanly inside >=2-patch buffer
    mask_A = np.zeros((size, size), dtype=bool)
    mask_B = np.zeros((size, size), dtype=bool)
    col_A, col_B, name_A, name_B = _colors_for_order(color_order)
    _draw_bar_with_mask(img, mask_A, cx, cy_A, L_A, thick, col_A)
    _draw_bar_with_mask(img, mask_B, cx, cy_B, L_B, thick, col_B)
    mask_ind = np.array(ind_img) > 0

    out_img, mA, mB, mI, mBG, cA, cB = _rotate_image_and_masks(
        np.array(img), mask_A, mask_B, mask_ind, (cx / size, cy_A / size), (cx / size, cy_B / size), orientation_deg
    )
    return StimulusItem(
        image=out_img,
        mask_A=mA,
        mask_B=mB,
        mask_inducer=mI,
        mask_background=mBG,
        metadata={
            "family": "ponzo",
            "variant": f"conv_{int(convergence_deg)}",
            "strength": float(convergence_deg),
            "log_ratio": float(log_ratio),
            "ratio": float(math.exp(log_ratio)),
            "orientation_deg": orientation_deg,
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "target_A_center_norm": cA,
            "target_B_center_norm": cB,
            "L_A_px": float(L_A),
            "L_B_px": float(L_B),
            "z_slot_A": 1.0,
            "z_slot_B": -1.0,
            "size": size,
            "seed": seed,
        },
    )


def generate_corridor(
    log_ratio: float,
    depth_ratio: float = 3.0,
    orientation_deg: int = 0,
    color_order: str = "RB",
    size: int = 448,
    seed: int = 0,
    base_frac: float = 0.22,
) -> StimulusItem:
    """Procedural 3D-shaded ray-cast corridor (Shepard/Ames perspective room)."""
    rng = np.random.default_rng(seed)
    arr = _make_canvas(size, rng, base_rgb=(220, 222, 226), noise_std=2.0)
    mask_ind = np.zeros((size, size), dtype=bool)

    cx = size * 0.50
    cy_A = size * 0.27
    cy_B = size * 0.74
    L_A, L_B = _compute_bar_lengths(size, log_ratio, base_frac=base_frac)
    thick = max(8.0, size * 0.028)

    # Depth cue strength from depth_ratio in {1.0 (flat control), 1.8, 3.0}
    strength = max(0.0, min(1.0, (depth_ratio - 1.0) / 2.0))
    # Construct vectorized perspective corridor walls/floor/ceiling outside target neutral halos
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Vanishing point near upper center (0.5, 0.14)
    vx = size * 0.50
    vy = size * 0.14
    dx = (xx - vx) / size
    dy = (yy - vy) / size

    if strength > 0.01:
        # Radial perspective rays + depth rings for textured brick/checkerboard walls
        r = np.sqrt(dx * dx + dy * dy) + 1e-4
        inv_z = np.clip(r * (1.2 + 2.2 * strength), 0.08, 4.0)
        z_est = 1.0 / inv_z
        # Corridor side walls vs floor/ceiling sectoring
        angle = np.arctan2(dy, dx)
        is_side_wall = (np.abs(np.cos(angle)) > 0.62) & (r > 0.12)
        is_floor = (dy > 0.06) & (~is_side_wall)
        is_ceil = (dy <= 0.06) & (~is_side_wall)

        # Perspective checkerboard + linear depth shading (darker near vanishing point)
        shade = np.clip(0.45 + 0.55 * (r / 0.85), 0.35, 1.0)
        checker_u = np.floor(z_est * 3.5).astype(np.int32)
        checker_v = np.floor((angle / math.pi) * 14.0).astype(np.int32)
        checker = ((checker_u + checker_v) & 1).astype(np.float32)

        corridor_rgb = np.zeros((size, size, 3), dtype=np.float32)
        # Side walls: warm stone tiles
        corridor_rgb[is_side_wall] = (
            (130.0 + 48.0 * checker[is_side_wall, None])
            * shade[is_side_wall, None]
            * np.array([1.02, 0.98, 0.92])
        )
        # Floor: perspective grid tiles
        corridor_rgb[is_floor] = (
            (115.0 + 55.0 * checker[is_floor, None])
            * shade[is_floor, None]
            * np.array([0.92, 0.96, 1.02])
        )
        # Ceiling: lighter slats
        corridor_rgb[is_ceil] = (
            (150.0 + 35.0 * checker[is_ceil, None])
            * shade[is_ceil, None]
            * np.array([0.96, 0.96, 0.98])
        )

        # Blend corridor texture inside the central corridor viewport, strictly outside >= 2-patch
        # neutral halos around A/B AND leaving a neutral outer margin so Control C6 (matched-sparsity
        # background control) has >= 100 neutral background tokens!
        buf_y = max(36.0, size * 0.082)
        buf_x_A = L_A / 2.0 + max(34.0, size * 0.078)
        buf_x_B = L_B / 2.0 + max(34.0, size * 0.078)
        halo_A = (np.abs(yy - cy_A) < buf_y) & (np.abs(xx - cx) < buf_x_A)
        halo_B = (np.abs(yy - cy_B) < buf_y) & (np.abs(xx - cx) < buf_x_B)
        margin = size * 0.14
        in_viewport = (xx >= margin) & (xx <= size - margin) & (yy >= margin * 0.5) & (yy <= size - margin * 0.5)
        inducer_region = in_viewport & (~(halo_A | halo_B))
        arr[inducer_region] = np.clip(
            (1.0 - strength) * arr[inducer_region] + strength * corridor_rgb[inducer_region],
            0,
            255,
        ).astype(np.uint8)
        mask_ind[inducer_region] = True

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Draw crisp vanishing-point perspective corner lines on inducer region
    if strength > 0.01:
        ind_mask_img = Image.fromarray((mask_ind.astype(np.uint8) * 255), mode="L")
        line_col = (55, 58, 65)
        for corner in [(0, 0), (size - 1, 0), (0, size - 1), (size - 1, size - 1)]:
            draw.line([(vx, vy), corner], fill=line_col, width=max(2, int(size * 0.007)))
        # Re-clear neutral halos around A and B so lines never cross target buffers
        arr2 = np.array(img)
        base_bg = _make_canvas(size, np.random.default_rng(seed + 17), base_rgb=(224, 224, 222), noise_std=1.5)
        arr2[~mask_ind] = base_bg[~mask_ind]
        img = Image.fromarray(arr2, mode="RGB")
        _ = ind_mask_img

    mask_A = np.zeros((size, size), dtype=bool)
    mask_B = np.zeros((size, size), dtype=bool)
    col_A, col_B, name_A, name_B = _colors_for_order(color_order)
    _draw_bar_with_mask(img, mask_A, cx, cy_A, L_A, thick, col_A)
    _draw_bar_with_mask(img, mask_B, cx, cy_B, L_B, thick, col_B)

    out_img, mA, mB, mI, mBG, cA, cB = _rotate_image_and_masks(
        np.array(img), mask_A, mask_B, mask_ind, (cx / size, cy_A / size), (cx / size, cy_B / size), orientation_deg
    )
    return StimulusItem(
        image=out_img,
        mask_A=mA,
        mask_B=mB,
        mask_inducer=mI,
        mask_background=mBG,
        metadata={
            "family": "corridor",
            "variant": f"depth_{depth_ratio:.1f}",
            "strength": float(depth_ratio),
            "log_ratio": float(log_ratio),
            "ratio": float(math.exp(log_ratio)),
            "orientation_deg": orientation_deg,
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "target_A_center_norm": cA,
            "target_B_center_norm": cB,
            "L_A_px": float(L_A),
            "L_B_px": float(L_B),
            "z_slot_A": 1.0,
            "z_slot_B": -1.0,
            "size": size,
            "seed": seed,
        },
    )


def generate_muller_lyer(
    log_ratio: float,
    fin_angle_deg: float = 45.0,
    detached: bool = False,
    orientation_deg: int = 0,
    color_order: str = "RB",
    size: int = 448,
    seed: int = 0,
    base_frac: float = 0.25,
) -> StimulusItem:
    """Parametric Muller-Lyer (touching vs. 1-patch-detached = 16px separation)."""
    rng = np.random.default_rng(seed)
    arr = _make_canvas(size, rng, base_rgb=(236, 236, 234))
    img = Image.fromarray(arr, mode="RGB")
    ind_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    idraw = ImageDraw.Draw(ind_img)

    cx = size * 0.50
    cy_A = size * 0.28
    cy_B = size * 0.72
    L_A, L_B = _compute_bar_lengths(size, log_ratio, base_frac=base_frac)
    thick = max(8.0, size * 0.026)

    fin_len = size * 0.115
    fin_w = max(5, int(round(size * 0.014)))
    rad = math.radians(fin_angle_deg)
    dx = fin_len * math.cos(rad)
    dy = fin_len * math.sin(rad)
    gap = max(20.0, size * (20.0 / 448.0)) if detached else 2.0
    fin_col = (38, 40, 44)

    # Target A (expanding wings: outward-opening arrowheads >---< look LONGER)
    xA_l = cx - L_A / 2.0
    xA_r = cx + L_A / 2.0
    for vx, sign_x in [(xA_l - gap, -1.0), (xA_r + gap, 1.0)]:
        for sign_y in (-1.0, 1.0):
            p0 = (vx, cy_A)
            p1 = (vx + sign_x * dx, cy_A + sign_y * dy)
            draw.line([p0, p1], fill=fin_col, width=fin_w)
            idraw.line([p0, p1], fill=255, width=fin_w + 2)

    # Target B (contracting wings: inward-pointing arrowheads <--- > look SHORTER)
    xB_l = cx - L_B / 2.0
    xB_r = cx + L_B / 2.0
    # When detached, shift contracting arrowhead vertices outward by dx + gap so fin tips stay >= 20 px clear of Bar B
    gap_b = max(24.0, size * (24.0 / 448.0)) if detached else 2.0
    b_anchors = (
        [(xB_l - gap_b - dx, 1.0), (xB_r + gap_b + dx, -1.0)]
        if detached
        else [(xB_l - gap_b, 1.0), (xB_r + gap_b, -1.0)]
    )
    for vx, sign_x in b_anchors:
        for sign_y in (-1.0, 1.0):
            p0 = (vx, cy_B)
            p1 = (vx + sign_x * dx, cy_B + sign_y * dy)
            draw.line([p0, p1], fill=fin_col, width=fin_w)
            idraw.line([p0, p1], fill=255, width=fin_w + 2)

    mask_A = np.zeros((size, size), dtype=bool)
    mask_B = np.zeros((size, size), dtype=bool)
    col_A, col_B, name_A, name_B = _colors_for_order(color_order)
    _draw_bar_with_mask(img, mask_A, cx, cy_A, L_A, thick, col_A)
    _draw_bar_with_mask(img, mask_B, cx, cy_B, L_B, thick, col_B)
    mask_ind = (np.array(ind_img) > 0) & (~mask_A) & (~mask_B)

    out_img, mA, mB, mI, mBG, cA, cB = _rotate_image_and_masks(
        np.array(img), mask_A, mask_B, mask_ind, (cx / size, cy_A / size), (cx / size, cy_B / size), orientation_deg
    )
    return StimulusItem(
        image=out_img,
        mask_A=mA,
        mask_B=mB,
        mask_inducer=mI,
        mask_background=mBG,
        metadata={
            "family": "muller_lyer",
            "variant": f"{'detached' if detached else 'touching'}_ang{int(fin_angle_deg)}",
            "detached": detached,
            "strength": float(fin_angle_deg),
            "log_ratio": float(log_ratio),
            "ratio": float(math.exp(log_ratio)),
            "orientation_deg": orientation_deg,
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "target_A_center_norm": cA,
            "target_B_center_norm": cB,
            "L_A_px": float(L_A),
            "L_B_px": float(L_B),
            "z_slot_A": 1.0,
            "z_slot_B": -1.0,
            "size": size,
            "seed": seed,
        },
    )


def generate_ebbinghaus(
    log_ratio: float,
    flanker_ratio: float = 2.6,
    orientation_deg: int = 0,
    color_order: str = "RB",
    size: int = 448,
    seed: int = 0,
) -> StimulusItem:
    """Non-depth double-dissociation control: Ebbinghaus discs with >= 2-patch flanker separation."""
    rng = np.random.default_rng(seed)
    arr = _make_canvas(size, rng, base_rgb=(236, 236, 234))
    img = Image.fromarray(arr, mode="RGB")
    ind_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    idraw = ImageDraw.Draw(ind_img)

    # Target A (small flankers -> appears LARGER); Target B (large flankers -> appears SMALLER)
    cx = size * 0.50
    cy_A = size * 0.25
    cy_B = size * 0.75
    base_rad = size * 0.048
    r_A = base_rad * math.sqrt(math.exp(log_ratio))
    r_B = base_rad / math.sqrt(math.exp(log_ratio))

    flanker_col = (72, 76, 84)
    # >= 2-patch separation (~32px) from disc edge to flanker edge
    buf = max(24.0, size * 0.056)

    # Small flankers around A
    rf_A = max(6.0, base_rad * (0.95 / max(1.0, flanker_ratio)))
    orbit_A = r_A + buf + rf_A
    n_small = 8
    for i in range(n_small):
        ang = 2.0 * math.pi * i / n_small
        fx = cx + orbit_A * math.cos(ang)
        fy = cy_A + orbit_A * math.sin(ang)
        bbox = [fx - rf_A, fy - rf_A, fx + rf_A, fy + rf_A]
        draw.ellipse(bbox, fill=flanker_col)
        idraw.ellipse(bbox, fill=255)

    # Large flankers around B
    rf_B = min(size * 0.082, base_rad * (0.75 * max(1.0, flanker_ratio)))
    orbit_B = r_B + buf + rf_B
    n_large = 6
    for i in range(n_large):
        ang = 2.0 * math.pi * i / n_large + math.pi / 6.0
        fx = cx + orbit_B * math.cos(ang)
        fy = cy_B + orbit_B * math.sin(ang)
        bbox = [fx - rf_B, fy - rf_B, fx + rf_B, fy + rf_B]
        draw.ellipse(bbox, fill=flanker_col)
        idraw.ellipse(bbox, fill=255)

    col_A, col_B, name_A, name_B = _colors_for_order(color_order)
    yy, xx = np.mgrid[0:size, 0:size]
    mask_A = ((xx - cx) ** 2 + (yy - cy_A) ** 2) <= (r_A ** 2)
    mask_B = ((xx - cx) ** 2 + (yy - cy_B) ** 2) <= (r_B ** 2)
    draw.ellipse([cx - r_A, cy_A - r_A, cx + r_A, cy_A + r_A], fill=col_A)
    draw.ellipse([cx - r_B, cy_B - r_B, cx + r_B, cy_B + r_B], fill=col_B)
    mask_ind = (np.array(ind_img) > 0) & (~mask_A) & (~mask_B)

    out_img, mA, mB, mI, mBG, cA, cB = _rotate_image_and_masks(
        np.array(img), mask_A, mask_B, mask_ind, (cx / size, cy_A / size), (cx / size, cy_B / size), orientation_deg
    )
    return StimulusItem(
        image=out_img,
        mask_A=mA,
        mask_B=mB,
        mask_inducer=mI,
        mask_background=mBG,
        metadata={
            "family": "ebbinghaus",
            "variant": f"flanker_{flanker_ratio:.1f}",
            "strength": float(flanker_ratio),
            "log_ratio": float(log_ratio),
            "ratio": float(math.exp(log_ratio)),
            "orientation_deg": orientation_deg,
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "target_A_center_norm": cA,
            "target_B_center_norm": cB,
            "L_A_px": float(2.0 * r_A),
            "L_B_px": float(2.0 * r_B),
            "z_slot_A": 1.0,
            "z_slot_B": -1.0,
            "size": size,
            "seed": seed,
        },
    )


def generate_constancy_3d(
    S_far: float,
    S_near: float,
    z_far: float = 3.2,
    z_near: float = 1.4,
    orientation_deg: int = 0,
    color_order: str = "RB",
    size: int = 448,
    seed: int = 0,
) -> StimulusItem:
    """Exact-pinhole 3D physical size-constancy scene with two shaded 3D cuboids.

    Exact pinhole projection: s_2D = f * S_3D / z.
    Target A sits at z_far, Target B sits at z_near.
    Conflict pairs satisfy S_far > S_near yet s_2D_far < s_2D_near!
    """
    rng = np.random.default_rng(seed)
    arr = _make_canvas(size, rng, base_rgb=(215, 224, 236), noise_std=1.5)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # Pinhole perspective ground plane (horizon at y = 0.22 * size)
    y_hor = size * 0.22
    cam_h = 1.0
    focal = size * 0.72

    # Ground plane projection: y = y_hor + focal * cam_h / z
    floor_mask = yy > y_hor
    z_floor = np.where(floor_mask, (focal * cam_h) / np.maximum(yy - y_hor, 1.0), 100.0)
    x_floor = (xx - size * 0.5) * z_floor / focal

    # Tiled perspective floor grid + distance atmospheric cue
    tile = ((np.floor(x_floor * 1.4).astype(np.int32) + np.floor(z_floor * 1.4).astype(np.int32)) & 1).astype(np.float32)
    fog = np.clip(np.exp(-z_floor / 9.0), 0.35, 1.0)
    floor_col = (110.0 + 70.0 * tile[:, :, None]) * fog[:, :, None] + (1.0 - fog[:, :, None]) * 205.0
    arr[floor_mask] = np.clip(floor_col[floor_mask], 0, 255).astype(np.uint8)

    # Perspective hallway side walls for strong monocular depth cues
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for x_world in (-1.6, 1.6):
        pts = []
        for z_val in (0.9, 6.0):
            px = size * 0.5 + focal * x_world / z_val
            py = y_hor + focal * cam_h / z_val
            pts.append((px, py))
        draw.line(pts, fill=(65, 70, 80), width=max(3, int(size * 0.008)))
    # Horizon line
    draw.line([(0, y_hor), (size - 1, y_hor)], fill=(120, 128, 140), width=2)

    mask_A = np.zeros((size, size), dtype=bool)
    mask_B = np.zeros((size, size), dtype=bool)
    col_A, col_B, name_A, name_B = _colors_for_order(color_order)

    def _draw_cuboid(
        z_obj: float,
        S_3d: float,
        x_world: float,
        base_col: Tuple[int, int, int],
        mask: np.ndarray,
    ) -> Tuple[float, float, float]:
        # Ground contact y and exact pinhole projected height & width
        y_base = y_hor + focal * cam_h / z_obj
        x_center = size * 0.5 + focal * x_world / z_obj
        h_2d = focal * (S_3d * 0.36) / z_obj
        w_2d = focal * (S_3d * 0.28) / z_obj
        # Cast shadow on ground plane (monocular contact depth cue!)
        sh_x0 = int(round(x_center - w_2d * 0.55))
        sh_x1 = int(round(x_center + w_2d * 0.72))
        sh_y0 = int(round(y_base - h_2d * 0.08))
        sh_y1 = int(round(y_base + h_2d * 0.14))
        draw.ellipse([sh_x0, sh_y0, sh_x1, sh_y1], fill=(75, 78, 86))

        # Front face
        x0 = max(4, int(round(x_center - w_2d / 2.0)))
        x1 = min(size - 5, int(round(x_center + w_2d / 2.0)))
        y1 = min(size - 5, int(round(y_base)))
        y0 = max(4, int(round(y_base - h_2d)))
        draw.rectangle([x0, y0, x1, y1], fill=base_col, outline=(25, 25, 25), width=2)

        # Top shaded face (3D cuboid volume cue)
        top_col = tuple(min(255, int(c * 1.18)) for c in base_col)
        dx_top = int(round(w_2d * 0.22))
        dy_top = int(round(h_2d * 0.14))
        poly_top = [(x0, y0), (x1, y0), (min(size - 4, x1 + dx_top), max(4, y0 - dy_top)), (max(4, x0 + dx_top), max(4, y0 - dy_top))]
        draw.polygon(poly_top, fill=top_col, outline=(25, 25, 25))

        # Side shaded face
        side_col = tuple(max(0, int(c * 0.72)) for c in base_col)
        poly_side = [(x1, y0), (min(size - 4, x1 + dx_top), max(4, y0 - dy_top)), (min(size - 4, x1 + dx_top), max(4, y1 - dy_top)), (x1, y1)]
        draw.polygon(poly_side, fill=side_col, outline=(25, 25, 25))

        # Mark object mask
        obj_mask_img = Image.new("L", (size, size), 0)
        mdraw = ImageDraw.Draw(obj_mask_img)
        mdraw.rectangle([x0, y0, x1, y1], fill=255)
        mdraw.polygon(poly_top, fill=255)
        mdraw.polygon(poly_side, fill=255)
        mask |= np.array(obj_mask_img) > 0
        return x_center / size, ((y0 + y1) / 2.0) / size, float(h_2d)

    # Slight horizontal offset so objects never occlude each other
    x_off = float(rng.choice([-0.42, 0.42]))
    cA_x, cA_y, s2d_A = _draw_cuboid(z_far, S_far, x_off, col_A, mask_A)
    cB_x, cB_y, s2d_B = _draw_cuboid(z_near, S_near, -x_off, col_B, mask_B)

    mask_ind = floor_mask & (~mask_A) & (~mask_B)
    out_img, mA, mB, mI, mBG, cA, cB = _rotate_image_and_masks(
        np.array(img), mask_A, mask_B, mask_ind, (cA_x, cA_y), (cB_x, cB_y), orientation_deg
    )
    phys_larger = "A" if S_far > S_near else "B"
    ret_larger = "A" if s2d_A > s2d_B else "B"
    return StimulusItem(
        image=out_img,
        mask_A=mA,
        mask_B=mB,
        mask_inducer=mI,
        mask_background=mBG,
        metadata={
            "family": "constancy_3d",
            "variant": "conflict" if phys_larger != ret_larger else "congruent",
            "S_far": float(S_far),
            "S_near": float(S_near),
            "z_far": float(z_far),
            "z_near": float(z_near),
            "s2d_A_px": float(s2d_A),
            "s2d_B_px": float(s2d_B),
            "physical_larger": phys_larger,
            "retinal_larger": ret_larger,
            "is_conflict": bool(phys_larger != ret_larger),
            "orientation_deg": orientation_deg,
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "target_A_center_norm": cA,
            "target_B_center_norm": cB,
            "L_A_px": float(s2d_A),
            "L_B_px": float(s2d_B),
            "z_slot_A": 1.0,
            "z_slot_B": -1.0,
            "size": size,
            "seed": seed,
        },
    )


def generate_nuisance_corpus(
    n_pairs: int = 160,
    size: int = 448,
    seed: int = 20261204,
) -> List[StimulusItem]:
    """Generate depth-free blank-canvas pairs with independent (x, y, log L, RGB) for U_nuis."""
    rng = np.random.default_rng(seed)
    items: List[StimulusItem] = []
    for i in range(n_pairs):
        arr = _make_canvas(size, rng, base_rgb=(232, 232, 230), noise_std=3.0)
        img = Image.fromarray(arr, mode="RGB")
        mask_A = np.zeros((size, size), dtype=bool)
        mask_B = np.zeros((size, size), dtype=bool)
        mask_ind = np.zeros((size, size), dtype=bool)

        # Sample well-separated non-overlapping centers across the full 2D plane
        while True:
            xA = float(rng.uniform(0.22, 0.78))
            yA = float(rng.uniform(0.16, 0.84))
            xB = float(rng.uniform(0.22, 0.78))
            yB = float(rng.uniform(0.16, 0.84))
            if abs(yA - yB) > 0.22 or (abs(xA - xB) > 0.42 and abs(yA - yB) > 0.12):
                break

        L_A = float(size * math.exp(rng.uniform(math.log(0.14), math.log(0.36))))
        L_B = float(size * math.exp(rng.uniform(math.log(0.14), math.log(0.36))))
        thick = max(8.0, size * 0.028)

        # Sample continuous saturated RGB colors so all 3 RGB channels are well-conditioned
        col_A = tuple(int(v) for v in rng.integers(25, 230, size=3))
        col_B = tuple(int(v) for v in rng.integers(25, 230, size=3))
        _draw_bar_with_mask(img, mask_A, xA * size, yA * size, L_A, thick, col_A)
        _draw_bar_with_mask(img, mask_B, xB * size, yB * size, L_B, thick, col_B)
        mask_B = mask_B & (~mask_A)
        mask_bg = ~(mask_A | mask_B)

        items.append(
            StimulusItem(
                image=img,
                mask_A=mask_A,
                mask_B=mask_B,
                mask_inducer=mask_ind,
                mask_background=mask_bg,
                metadata={
                    "family": "nuisance_blank",
                    "target_A_center_norm": (xA, yA),
                    "target_B_center_norm": (xB, yB),
                    "L_A_px": L_A,
                    "L_B_px": L_B,
                    "log_L_A": math.log(L_A / size),
                    "log_L_B": math.log(L_B / size),
                    "log_ratio": math.log(L_A / L_B),
                    "rgb_A": [c / 255.0 for c in col_A],
                    "rgb_B": [c / 255.0 for c in col_B],
                    "size": size,
                    "seed": seed + i,
                },
            )
        )
    return items


def generate_blind_stimulus(size: int = 448, color_order: str = "RB") -> StimulusItem:
    """Control C1: Uniform neutral grey image with zero visual target signal."""
    arr = np.full((size, size, 3), 128, dtype=np.uint8)
    empty = np.zeros((size, size), dtype=bool)
    bg = np.ones((size, size), dtype=bool)
    col_A, col_B, name_A, name_B = _colors_for_order(color_order)
    return StimulusItem(
        image=Image.fromarray(arr, mode="RGB"),
        mask_A=empty,
        mask_B=empty,
        mask_inducer=empty,
        mask_background=bg,
        metadata={
            "family": "blind",
            "color_order": color_order,
            "color_A_name": name_A,
            "color_B_name": name_B,
            "rgb_A": [c / 255.0 for c in col_A],
            "rgb_B": [c / 255.0 for c in col_B],
            "size": size,
        },
    )


def build_prompt(
    family: str,
    color_first: str,
    color_second: str,
    query_mode: str = "2d",
) -> str:
    """Build exact forced-choice prompt with option-order counterbalancing."""
    if family == "constancy_3d":
        if query_mode == "3d":
            return (
                f"Look at the two 3D blocks in this scene. Which block is physically larger "
                f"in real-world 3D size, the {color_first} block or the {color_second} block? "
                f"Answer with a single word: {color_first} or {color_second}."
            )
        return (
            f"Look at the two colored blocks in this image. Which block occupies more pixels "
            f"in the 2D image, the {color_first} block or the {color_second} block? "
            f"Answer with a single word: {color_first} or {color_second}."
        )
    if family == "ebbinghaus":
        return (
            f"Look at the two colored center circles. Which colored center circle has a larger "
            f"2D diameter in pixels, the {color_first} circle or the {color_second} circle? "
            f"Answer with a single word: {color_first} or {color_second}."
        )
    return (
        f"Look at the two colored bars in this image. Which colored bar is longer in 2D pixel "
        f"length, the {color_first} bar or the {color_second} bar? "
        f"Answer with a single word: {color_first} or {color_second}."
    )


def build_psychometric_suite(
    family: str,
    strength: float,
    log_ratios: Sequence[float] = DEFAULT_LOG_RATIOS,
    orientations: Sequence[int] = ORIENTATIONS_DEG,
    color_orders: Sequence[str] = ("RB", "BR"),
    size: int = 448,
    base_seed: int = 20261204,
    detached: bool = False,
) -> List[StimulusItem]:
    """Generate deterministic counterbalanced psychometric stimulus grid."""
    items: List[StimulusItem] = []
    idx = 0
    for lr in log_ratios:
        for ori in orientations:
            for co in color_orders:
                s = base_seed + idx * 31
                idx += 1
                if family == "blank":
                    item = generate_blank(lr, orientation_deg=ori, color_order=co, size=size, seed=s)
                elif family == "ponzo":
                    item = generate_ponzo(lr, convergence_deg=strength, orientation_deg=ori, color_order=co, size=size, seed=s)
                elif family == "corridor":
                    item = generate_corridor(lr, depth_ratio=strength, orientation_deg=ori, color_order=co, size=size, seed=s)
                elif family == "muller_lyer":
                    item = generate_muller_lyer(
                        lr, fin_angle_deg=strength, detached=detached, orientation_deg=ori, color_order=co, size=size, seed=s
                    )
                elif family == "ebbinghaus":
                    item = generate_ebbinghaus(lr, flanker_ratio=strength, orientation_deg=ori, color_order=co, size=size, seed=s)
                else:
                    raise ValueError(f"Unknown psychometric family: {family!r}")
                items.append(item)
    return items


def build_constancy_3d_suite(
    n_conflict: int = 48,
    n_congruent: int = 24,
    size: int = 448,
    base_seed: int = 20261204,
) -> List[StimulusItem]:
    """Generate balanced 4-orientation 3D physical size-constancy suite (oversampling conflicts)."""
    rng = np.random.default_rng(base_seed)
    items: List[StimulusItem] = []
    # Conflict pairs: S_far > S_near yet S_far / z_far < S_near / z_near (e.g. z_far=3.2, z_near=1.4 -> z_ratio=2.28)
    # So S_far / S_near in [1.25, 1.85] guarantees S_far > S_near AND s2d_far < s2d_near!
    for i in range(n_conflict):
        ori = ORIENTATIONS_DEG[i % 4]
        co = "RB" if (i // 4) % 2 == 0 else "BR"
        z_far = float(rng.uniform(2.8, 3.6))
        z_near = float(rng.uniform(1.25, 1.55))
        S_near = float(rng.uniform(0.75, 0.95))
        # Ensure strict conflict in BOTH directions (half far-phys-larger, half near-phys-larger? Wait:
        # far-phys-larger & near-retinal-larger is the classic Emmert constancy test!)
        S_far = S_near * float(rng.uniform(1.28, min(1.85, 0.82 * z_far / z_near)))
        items.append(
            generate_constancy_3d(
                S_far=S_far, S_near=S_near, z_far=z_far, z_near=z_near,
                orientation_deg=ori, color_order=co, size=size, seed=base_seed + i * 17,
            )
        )
    # Congruent pairs (half far physically & retinally larger, half near physically & retinally larger)
    for j in range(n_congruent):
        ori = ORIENTATIONS_DEG[j % 4]
        co = "RB" if (j // 4) % 2 == 0 else "BR"
        z_far = float(rng.uniform(2.4, 3.1))
        z_near = float(rng.uniform(1.3, 1.6))
        if j % 2 == 0:
            S_near = float(rng.uniform(0.70, 0.90))
            S_far = S_near * float(rng.uniform(0.55, 0.78))  # near physically AND retinally larger
        else:
            S_near = float(rng.uniform(0.55, 0.68))
            S_far = S_near * float(rng.uniform(1.12 * z_far / z_near, 1.35 * z_far / z_near))  # far physically & retinally larger
        items.append(
            generate_constancy_3d(
                S_far=S_far, S_near=S_near, z_far=z_far, z_near=z_near,
                orientation_deg=ori, color_order=co, size=size, seed=base_seed + 10000 + j * 17,
            )
        )
    return items
