"""Unit tests for Reviewer C P1-2: Per-Architecture Token Mappers & DA-2K Point Pooling / Fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from constancy_tax.datasets_ext import filter_da2k_annotations
from constancy_tax.stimuli import generate_ponzo
from constancy_tax.token_mapper import ArchitectureTokenMapper


def test_pixtral_row_break_stride_812_tokens() -> None:
    """Reviewer C P1-2: Pixtral-12B 448^2 must map to 28x29=812 tokens (NOT 784) with [IMG_BREAK] excluded."""
    mapper = ArchitectureTokenMapper(family="pixtral", image_size=448)
    assert mapper.vit_grid_h == 28 and mapper.vit_grid_w == 28
    assert mapper.num_vit_tokens == 784
    assert mapper.num_llm_visual_tokens == 28 * 29 == 812

    # Cell (row, col) must sit at row * 29 + col; column 28 is [IMG_BREAK]/[IMG_END]
    assert mapper.llm_grid_cell_to_token_indices(0, 0) == (0,)
    assert mapper.llm_grid_cell_to_token_indices(0, 27) == (27,)
    assert mapper.llm_grid_cell_to_token_indices(1, 0) == (29,)
    assert mapper.llm_grid_cell_to_token_indices(27, 27) == (27 * 29 + 27,)
    breaks = mapper.special_break_indices()
    assert len(breaks) == 28
    assert breaks[0] == 28 and breaks[-1] == 811

    stim = generate_ponzo(0.0, convergence_deg=40.0, size=448)
    parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
    assert parts.total_visual_tokens == 812
    assert set(parts.special_breaks) == set(breaks)
    # Break tokens must NEVER leak into target, inducer, or background masks!
    assert not (set(parts.special_breaks) & set(parts.target_A))
    assert not (set(parts.special_breaks) & set(parts.target_B))
    assert not (set(parts.special_breaks) & set(parts.inducer))
    assert not (set(parts.special_breaks) & set(parts.background))
    # Fail closed if runtime token count is naive 784!
    with pytest.raises(AssertionError):
        mapper.assert_matches_runtime_token_count(784)
    mapper.assert_matches_runtime_token_count(812)


def test_llava_onevision_anyres_and_base_layouts() -> None:
    """Reviewer C P1-2: LLaVA-OneVision 384^2 handles both AnyRes (1485) and base-only (729) layouts."""
    mapper = ArchitectureTokenMapper(family="llava_onevision", image_size=384, llava_layout="anyres_base_plus_grid")
    assert mapper.llm_grid_h == 27 and mapper.llm_grid_w == 27
    # 729 base + 27 * (27 + 1 image_newline) = 1485
    assert mapper.num_llm_visual_tokens == 1485
    # Cell (1, 2) maps to BOTH base (29) and grid (729 + 1*28 + 2 = 759)
    assert mapper.llm_grid_cell_to_token_indices(1, 2) == (29, 759)

    stim = generate_ponzo(0.0, convergence_deg=40.0, size=384)
    parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
    assert parts.total_visual_tokens == 1485
    assert len(parts.special_breaks) == 27  # 27 image_newline tokens
    assert len(parts.target_A) > 0 and len(parts.target_B) > 0

    # Dynamic runtime count auto-switches cleanly to base_only if 729 tokens emitted
    mapper.assert_matches_runtime_token_count(729)
    assert mapper.llava_layout == "base_only"
    assert mapper.num_llm_visual_tokens == 729
    with pytest.raises(AssertionError):
        mapper.assert_matches_runtime_token_count(999)


def test_qwen25_qwen3_and_internvl3_mappers_and_config_guardrails() -> None:
    """Verify Qwen2.5-VL, Qwen3-VL (post-DeepStack), and InternVL3 (crop_to_patches=False, max_patches=1)."""
    m_q25 = ArchitectureTokenMapper(family="qwen2_5_vl", image_size=448)
    assert m_q25.num_vit_tokens == 1024 and m_q25.num_llm_visual_tokens == 256
    # Qwen2.5-VL 2x2 merge-block ordering check: patches (0,0),(0,1),(1,0),(1,1) -> indices 0,1,2,3
    assert [m_q25.vit_patch_to_token_index(r, c) for r in (0, 1) for c in (0, 1)] == [0, 1, 2, 3]

    m_q3 = ArchitectureTokenMapper(family="qwen3_vl", image_size=448)
    assert m_q3.num_vit_tokens == 784 and m_q3.num_llm_visual_tokens == 196
    assert m_q3.min_intervention_layer == 3  # Strictly post-DeepStack!

    m_iv = ArchitectureTokenMapper(family="internvl3", image_size=448)
    assert m_iv.num_vit_tokens == 1025  # 1 CLS + 32x32 patches
    assert m_iv.num_llm_visual_tokens == 256
    stim = generate_ponzo(0.0, size=448)
    vparts = m_iv.partition_vit_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
    assert vparts.special_breaks == (0,)  # CLS token protected

    # Verify models.yaml enforces InternVL3 crop_to_patches=False / max_patches=1 (NOT max_num=1)
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "models.yaml").read_text())["models"]
    iv_proc = cfg["internvl3_8b"]["processor_kwargs"]
    assert iv_proc["crop_to_patches"] is False
    assert iv_proc["max_patches"] == 1
    assert "max_num" not in iv_proc
    assert cfg["qwen3_vl_8b"]["min_intervention_layer"] == 3
    assert cfg["qwen3_vl_8b"]["use_enable_thinking_kwarg"] is False
    assert cfg["qwen25_vl_32b"]["hf_transfer"] is True


def test_da2k_point_pooling_and_fallback_band() -> None:
    """Reviewer C P1-2: DA-2K 3x3 point pooling and automatic 0.05H -> 0.10H fallback band."""
    mapper = ArchitectureTokenMapper(family="qwen2_5_vl", image_size=448)
    pts_center = mapper.map_point_neighborhood(0.5, 0.5, radius_cells=1)
    assert len(pts_center) == 9  # exact 3x3 patch neighborhood
    pts_corner = mapper.map_point_neighborhood(0.0, 0.0, radius_cells=1)
    assert len(pts_corner) == 4  # clipped cleanly at boundary

    # Construct synthetic DA-2K annotations with only 50 pairs in <0.05H but 180 pairs in <0.10H
    anns = {}
    for i in range(200):
        dy_px = 10 if i < 50 else (35 if i < 180 else 120)
        anns[f"img_{i}.jpg"] = [{"point1": [200, 100], "point2": [200 + dy_px, 300], "height": 500, "width": 500}]
    selected, used_band = filter_da2k_annotations(anns, primary_dy_band=0.05, fallback_dy_band=0.10, min_pairs=150)
    assert used_band == 0.10
    assert len(selected) == 180
