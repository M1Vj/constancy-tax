"""Adversarial edge-case & T4 fp16 numerical-safety test suite for CONSTANCY-TAX v1.1.

Covers multi-architecture mapping, causal intervention invariance, and T4 fp16 precision & safety:
- Multi-resolution stimulus & mapper consistency (336/448/672 px Qwen2.5-VL; 384 px LLaVA-OV)
- fp16 hidden-state round-trip precision of Cached-Target Affine Clamp across lambda and |L*|
- Exact Pixtral [IMG_BREAK]/[IMG_END] exclusion across all 4 orientations and all illusion families
- LLaVA-OneVision AnyRes (1485) base+grid bijection and 27 image_newline isolation
- Naive cumulative multi-layer reflection cancellation vs. CachedTargetClampController exactness
- build_llm_4d_sdpa_mask in torch.float16 (T4 dtype) with block_answer_from_inducer=True
- datasets_ext.filter_da2k_annotations primary/fallback/last-resort/normalized/non-square edge cases
- Subspace nuisance QR r_nuis <= 9 rank-cap and collinearity stability
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from constancy_tax.datasets_ext import filter_da2k_annotations
from constancy_tax.interventions import (
    CachedTargetClampController,
    LayerDepthBasis,
    apply_cached_target_affine_clamp,
    apply_packed_cu_seqlens_vit_sdpa,
    build_llm_4d_sdpa_mask,
    build_vit_bidirectional_mask,
)
from constancy_tax.stimuli import (
    ORIENTATIONS_DEG,
    generate_blank,
    generate_constancy_3d,
    generate_corridor,
    generate_ebbinghaus,
    generate_muller_lyer,
    generate_ponzo,
)
from constancy_tax.subspace import fit_nuisance_basis, fit_orthogonal_depth_subspace
from constancy_tax.token_mapper import ArchitectureTokenMapper


# ---------------------------------------------------------------------------
# 1. Multi-resolution stimulus & mapper consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "size,expected_vit,expected_llm",
    [
        (336, 24 * 24, 12 * 12),
        (448, 32 * 32, 16 * 16),
        (672, 48 * 48, 24 * 24),
    ],
)
def test_multiresolution_qwen25_vl_stimuli_and_mapper_consistency(
    size: int,
    expected_vit: int,
    expected_llm: int,
) -> None:
    """Qwen2.5-VL at 336/448/672 px must yield consistent disjoint LLM & ViT partitions across all families."""
    mapper = ArchitectureTokenMapper(family="qwen2_5_vl", image_size=size)
    assert mapper.num_vit_tokens == expected_vit
    assert mapper.num_llm_visual_tokens == expected_llm
    mapper.assert_matches_runtime_token_count(expected_llm)
    with pytest.raises(AssertionError):
        mapper.assert_matches_runtime_token_count(expected_llm + 1)

    stimuli = [
        ("blank", generate_blank(0.0, orientation_deg=90, size=size)),
        ("ponzo", generate_ponzo(0.0, convergence_deg=40.0, orientation_deg=180, size=size)),
        ("corridor", generate_corridor(0.0, depth_ratio=3.0, orientation_deg=270, size=size)),
        ("muller_lyer_touch", generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=False, size=size)),
        ("muller_lyer_det", generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=True, size=size)),
        ("ebbinghaus", generate_ebbinghaus(0.0, flanker_ratio=2.6, size=size)),
        ("constancy_3d", generate_constancy_3d(S_far=1.3, S_near=0.85, size=size)),
    ]
    for fam, stim in stimuli:
        assert stim.image.size == (size, size), f"{fam} image size mismatch at {size}px"
        stim.verify_disjoint()

        llm_parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
        vit_parts = mapper.partition_vit_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
        assert llm_parts.total_visual_tokens == expected_llm
        assert vit_parts.total_visual_tokens == expected_vit
        assert len(llm_parts.target_A) > 0 and len(llm_parts.target_B) > 0, f"Empty LLM target on {fam}@{size}"
        assert len(vit_parts.target_A) > 0 and len(vit_parts.target_B) > 0, f"Empty ViT target on {fam}@{size}"
        if fam != "blank":
            assert len(llm_parts.inducer) > 0 and len(vit_parts.inducer) > 0, f"Empty inducer on {fam}@{size}"

        # 2x2 merge-block bijection check: every ViT patch maps uniquely into 0..expected_vit-1
        all_vit_idxs = [
            mapper.vit_patch_to_token_index(r, c)
            for r in range(mapper.vit_grid_h)
            for c in range(mapper.vit_grid_w)
        ]
        assert len(set(all_vit_idxs)) == expected_vit


def test_llava_ov_384px_multifamily_consistency() -> None:
    """LLaVA-OneVision at 384 px (27x27) must map all stimulus families cleanly in AnyRes (1485) & base (729)."""
    mapper_any = ArchitectureTokenMapper(family="llava_onevision", image_size=384, llava_layout="anyres_base_plus_grid")
    mapper_base = ArchitectureTokenMapper(family="llava_onevision", image_size=384, llava_layout="base_only")
    assert mapper_any.num_vit_tokens == 729
    assert mapper_any.num_llm_visual_tokens == 1485
    assert mapper_base.num_llm_visual_tokens == 729

    stimuli = [
        generate_blank(0.0, size=384),
        generate_ponzo(0.0, convergence_deg=40.0, size=384),
        generate_corridor(0.0, depth_ratio=3.0, size=384),
        generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=True, size=384),
        generate_ebbinghaus(0.0, flanker_ratio=2.6, size=384),
        generate_constancy_3d(S_far=1.3, S_near=0.85, size=384),
    ]
    for stim in stimuli:
        assert stim.image.size == (384, 384)
        stim.verify_disjoint()
        p_any = mapper_any.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
        p_base = mapper_base.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
        p_vit = mapper_any.partition_vit_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
        assert len(p_any.target_A) == 2 * len(p_base.target_A)
        assert len(p_any.target_B) == 2 * len(p_base.target_B)
        assert len(p_vit.target_A) > 0 and len(p_vit.target_B) > 0


# ---------------------------------------------------------------------------
# 2. fp16 hidden-state round-trip precision of Cached-Target Affine Clamp
# ---------------------------------------------------------------------------


class _FP16ResidualBlock(nn.Module):
    """Residual block operating in torch.float16 (T4 GPU dtype)."""

    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        W = (torch.randn(d, d, generator=g) * 0.025).to(torch.float16)
        self.proj = nn.Linear(d, d, bias=False, dtype=torch.float16)
        with torch.no_grad():
            self.proj.weight.copy_(W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(x)


class _FP16ResidualStack(nn.Module):
    def __init__(self, n_layers: int, d: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_FP16ResidualBlock(d, seed=500 + i) for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("window_len", [1, 2, 3, 4])
@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0, 1.5, 2.0])
def test_fp16_cached_target_affine_clamp_precision_and_stability(window_len: int, lam: float) -> None:
    """T4 fp16 round-trip: zero NaN/Inf, dtype preserved, and tight (1 - lam) * z_clean accuracy across all |L*|."""
    torch.manual_seed(2026)
    d, k, S = 64, 4, 12
    edit_idxs = [2, 3, 5, 7]
    stack = _FP16ResidualStack(n_layers=6, d=d)
    # Realistic LLM hidden-state scale (norm ~ 20-40) in float16
    x0 = (torch.randn(1, S, d) * 3.0).to(torch.float16)

    Q, _ = torch.linalg.qr(torch.randn(d, k))
    mu0 = torch.randn(d) * 0.5
    active_layers = list(range(1, 1 + window_len))
    layer_bases = {l: LayerDepthBasis(layer_idx=l, U=Q.clone(), mu0=mu0.clone()) for l in active_layers}

    ctrl = CachedTargetClampController(
        decoder_layers=stack.layers,
        layer_bases=layer_bases,
        edit_token_indices_per_batch=[edit_idxs],
        min_allowed_layer=0,
    )

    clean_states = {}
    handles = []
    for l in active_layers:
        handles.append(
            stack.layers[l].register_forward_hook(
                lambda _m, _i, o, li=l: clean_states.__setitem__(li, o.detach().clone())
            )
        )
    with ctrl.record_clean():
        out_clean = stack(x0)
    for h in handles:
        h.remove()

    clamped_states = {}
    with ctrl.apply_clamp(lam=lam):
        rhandles = []
        for l in active_layers:
            rhandles.append(
                stack.layers[l].register_forward_hook(
                    lambda _m, _i, o, li=l: clamped_states.__setitem__(li, o.detach().clone())
                )
            )
        out_clamped = stack(x0)
        for h in rhandles:
            h.remove()

    assert out_clean.dtype == torch.float16
    assert out_clamped.dtype == torch.float16
    assert torch.isfinite(out_clamped).all(), "NaN or Inf encountered in fp16 clamped forward pass"

    for l in active_layers:
        h_after = clamped_states[l]
        assert h_after.dtype == torch.float16
        assert torch.isfinite(h_after).all()

        z_clean = (clean_states[l][0, edit_idxs, :].float() - mu0) @ Q
        z_after = (h_after[0, edit_idxs, :].float() - mu0) @ Q
        expected_z = (1.0 - lam) * z_clean
        max_err = float((z_after - expected_z).abs().max().item())
        assert max_err < 2.5e-2, (
            f"fp16 clamp error too high at layer={l}, |L*|={window_len}, lam={lam}: max_err={max_err}"
        )

        # Unedited tokens at the first intervened layer must remain bit-exact in fp16
        if l == active_layers[0]:
            unedit = [i for i in range(S) if i not in edit_idxs]
            assert torch.equal(h_after[0, unedit, :], clean_states[l][0, unedit, :])


def test_fp16_direct_clamp_large_magnitude_no_overflow_and_norm_preservation() -> None:
    """Direct apply_cached_target_affine_clamp must upcast to fp32 so large LLM norms never overflow fp16."""
    torch.manual_seed(99)
    d, k = 128, 8
    Q, _ = torch.linalg.qr(torch.randn(d, k))
    mu0 = torch.randn(d) * 2.0
    # Large fp16 activations (elementwise ~ +/- 30 -> L2 norm ~ 340; squared norm ~ 115,000 > fp16 max 65504!)
    h_fp16 = (torch.randn(2, 10, d) * 30.0).to(torch.float16)
    idxs = [1, 4, 8]
    z_clean = (h_fp16[:, idxs, :].float() - mu0) @ Q

    for lam in (0.0, 0.5, 1.0, 1.5, 2.0):
        out = apply_cached_target_affine_clamp(h_fp16, Q, mu0, z_clean, lam=lam, token_indices=idxs)
        assert out.dtype == torch.float16
        assert torch.isfinite(out).all(), f"Overflow/NaN in fp16 clamp at lam={lam}"
        z_out = (out[:, idxs, :].float() - mu0) @ Q
        assert torch.allclose(z_out, (1.0 - lam) * z_clean, atol=0.15, rtol=1e-2)
        if lam == 2.0:
            n_before = torch.norm(h_fp16[:, idxs, :].float() - mu0, dim=-1)
            n_after = torch.norm(out[:, idxs, :].float() - mu0, dim=-1)
            assert torch.allclose(n_before, n_after, rtol=2e-3, atol=0.1)


# ---------------------------------------------------------------------------
# 3. Exact Pixtral [IMG_BREAK]/[IMG_END] exclusion across all 4 orientations & families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ORIENTATIONS_DEG)
@pytest.mark.parametrize(
    "family,kwargs",
    [
        ("ponzo", {"convergence_deg": 40.0}),
        ("corridor", {"depth_ratio": 3.0}),
        ("muller_lyer_touching", {"fin_angle_deg": 45.0, "detached": False}),
        ("muller_lyer_detached", {"fin_angle_deg": 45.0, "detached": True}),
        ("ebbinghaus", {"flanker_ratio": 2.6}),
    ],
)
def test_pixtral_img_break_end_exclusion_all_orientations_and_families(
    orientation: int,
    family: str,
    kwargs: dict,
) -> None:
    """Pixtral 448px (28x29=812) must isolate all 28 [IMG_BREAK]/[IMG_END] tokens across every orientation & family."""
    mapper = ArchitectureTokenMapper(family="pixtral", image_size=448)
    expected_breaks = tuple(r * 29 + 28 for r in range(28))
    assert mapper.special_break_indices() == expected_breaks

    for lr in (-0.40, 0.0, 0.40):
        if family == "ponzo":
            stim = generate_ponzo(lr, orientation_deg=orientation, size=448, **kwargs)
        elif family == "corridor":
            stim = generate_corridor(lr, orientation_deg=orientation, size=448, **kwargs)
        elif family.startswith("muller_lyer"):
            stim = generate_muller_lyer(lr, orientation_deg=orientation, size=448, **kwargs)
        elif family == "ebbinghaus":
            stim = generate_ebbinghaus(lr, orientation_deg=orientation, size=448, **kwargs)
        else:
            raise AssertionError(family)

        stim.verify_disjoint()
        parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
        assert parts.total_visual_tokens == 812
        assert parts.special_breaks == expected_breaks
        assert len(parts.target_A) > 0 and len(parts.target_B) > 0 and len(parts.inducer) > 0

        non_break_tokens = parts.target_A + parts.target_B + parts.inducer + parts.background
        assert len(non_break_tokens) == 784
        assert all(idx % 29 != 28 for idx in non_break_tokens), (
            f"[IMG_BREAK]/[IMG_END] leaked into semantic partition for {family} ori={orientation} lr={lr}"
        )

    # Boundary point pooling & full-image bbox must also strictly exclude break tokens
    edge_pts = mapper.map_point_neighborhood(1.0, 1.0, radius_cells=1)
    assert all(idx % 29 != 28 for idx in edge_pts)
    full_box = mapper.map_bbox(0.0, 0.0, 1.0, 1.0)
    assert len(full_box) == 784
    assert not (set(full_box) & set(expected_breaks))


# ---------------------------------------------------------------------------
# 4. LLaVA-OneVision AnyRes (1485) base-tile + grid-tile coordinate consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ORIENTATIONS_DEG)
@pytest.mark.parametrize("family", ["ponzo", "corridor", "muller_lyer", "ebbinghaus"])
def test_llava_onevision_anyres_1485_base_grid_bijection_and_newlines(
    orientation: int,
    family: str,
) -> None:
    """Every base target/inducer/bg token in LLaVA-OV AnyRes (1485) must have its exact grid partner, and all 27 image_newlines sit in special_breaks."""
    mapper = ArchitectureTokenMapper(family="llava_onevision", image_size=384, llava_layout="anyres_base_plus_grid")
    base_total = 27 * 27  # 729
    expected_newlines = tuple(base_total + r * 28 + 27 for r in range(27))
    assert len(expected_newlines) == 27
    assert expected_newlines[0] == 756 and expected_newlines[-1] == 1484

    if family == "ponzo":
        stim = generate_ponzo(0.0, convergence_deg=40.0, orientation_deg=orientation, size=384)
    elif family == "corridor":
        stim = generate_corridor(0.0, depth_ratio=3.0, orientation_deg=orientation, size=384)
    elif family == "muller_lyer":
        stim = generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=True, orientation_deg=orientation, size=384)
    else:
        stim = generate_ebbinghaus(0.0, flanker_ratio=2.6, orientation_deg=orientation, size=384)

    parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
    assert parts.total_visual_tokens == 1485
    assert parts.special_breaks == expected_newlines

    # Verify exact 1-to-1 coordinate bijection between base tile (0..728) and AnyRes grid tile (729..1484 minus 27 newlines)
    for name, idxs in (
        ("target_A", parts.target_A),
        ("target_B", parts.target_B),
        ("inducer", parts.inducer),
        ("background", parts.background),
    ):
        assert not (set(idxs) & set(expected_newlines)), f"image_newline leaked into {name}"
        base_tokens = [i for i in idxs if i < base_total]
        grid_tokens = [i for i in idxs if i >= base_total]
        assert len(base_tokens) == len(grid_tokens), f"Base/grid count mismatch in {name}"
        expected_grid = sorted(
            base_total + (b // 27) * 28 + (b % 27)
            for b in base_tokens
        )
        assert sorted(grid_tokens) == expected_grid, f"Grid token coordinate mismatch in {name}"

    # Verify point pooling and bbox mapping preserve base/grid pairing and exclude newlines
    pt_idxs = mapper.map_point_neighborhood(0.5, 1.0, radius_cells=1)
    assert not (set(pt_idxs) & set(expected_newlines))
    pt_base = [i for i in pt_idxs if i < base_total]
    pt_grid = [i for i in pt_idxs if i >= base_total]
    assert sorted(pt_grid) == sorted(base_total + (b // 27) * 28 + (b % 27) for b in pt_base)


# ---------------------------------------------------------------------------
# 5. Naive cumulative multi-layer reflection failure vs. CachedTargetClampController exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window_len", [2, 4])
def test_naive_cumulative_reflection_cancels_vs_cached_target_clamp_exactness(window_len: int) -> None:
    """Explicitly prove naive multi-layer (I - lam U U^T) cancels back to +z_clean at lam=2, |L*| in {2, 4}, whereas CachedTargetClampController yields exact -z_clean."""
    torch.manual_seed(1234)
    d, k, S = 32, 4, 8
    edit_idxs = [1, 2, 3]

    # Pure identity residual stack isolates exact multi-layer involution arithmetic (zero residual drift)
    class _IdentityStack(nn.Module):
        def __init__(self, n_layers: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    stack = _IdentityStack(n_layers=6)
    x0 = torch.randn(1, S, d)
    Q, _ = torch.linalg.qr(torch.randn(d, k))
    mu0 = torch.randn(d) * 0.3
    active_layers = list(range(1, 1 + window_len))
    z_clean = (x0[0, edit_idxs, :] - mu0) @ Q
    assert z_clean.norm().item() > 1.0

    # --- Naive cumulative reflection at lam=2.0: h' = mu0 + (I - lam U U^T)(h - mu0) at each l in L* ---
    naive_handles = []
    for l in active_layers:
        def _naive_hook(_m: nn.Module, _i: object, out: torch.Tensor) -> torch.Tensor:
            h_new = out.clone()
            sub = h_new[0, edit_idxs, :]
            h_new[0, edit_idxs, :] = sub - 2.0 * ((sub - mu0) @ Q) @ Q.T
            return h_new
        naive_handles.append(stack.layers[l].register_forward_hook(_naive_hook))
    try:
        out_naive_lam2 = stack(x0)
    finally:
        for h in naive_handles:
            h.remove()

    z_naive_lam2 = (out_naive_lam2[0, edit_idxs, :] - mu0) @ Q
    # Naive reflection on even |L*| (2 or 4) flips twice/four times -> cancels back to +z_clean!
    assert torch.allclose(z_naive_lam2, +z_clean, atol=1e-5)
    assert not torch.allclose(z_naive_lam2, -z_clean, atol=1e-1)

    # --- Naive cumulative scaling at lam=1.5: scales by (-0.5)^m -> WRONG sign & collapsed magnitude! ---
    naive_handles_15 = []
    for l in active_layers:
        def _naive_hook_15(_m: nn.Module, _i: object, out: torch.Tensor) -> torch.Tensor:
            h_new = out.clone()
            sub = h_new[0, edit_idxs, :]
            h_new[0, edit_idxs, :] = sub - 1.5 * ((sub - mu0) @ Q) @ Q.T
            return h_new
        naive_handles_15.append(stack.layers[l].register_forward_hook(_naive_hook_15))
    try:
        out_naive_lam15 = stack(x0)
    finally:
        for h in naive_handles_15:
            h.remove()
    z_naive_lam15 = (out_naive_lam15[0, edit_idxs, :] - mu0) @ Q
    assert torch.allclose(z_naive_lam15, ((-0.5) ** window_len) * z_clean, atol=1e-5)

    # --- CachedTargetClampController yields exact (1 - lam) * z_clean regardless of |L*|! ---
    layer_bases = {l: LayerDepthBasis(layer_idx=l, U=Q.clone(), mu0=mu0.clone()) for l in active_layers}
    ctrl = CachedTargetClampController(
        decoder_layers=stack.layers,
        layer_bases=layer_bases,
        edit_token_indices_per_batch=[edit_idxs],
        min_allowed_layer=0,
    )
    with ctrl.record_clean():
        _ = stack(x0)

    with ctrl.apply_clamp(lam=2.0):
        out_clamp_lam2 = stack(x0)
    z_clamp_lam2 = (out_clamp_lam2[0, edit_idxs, :] - mu0) @ Q
    assert torch.allclose(z_clamp_lam2, -z_clean, atol=1e-5)

    with ctrl.apply_clamp(lam=1.5):
        out_clamp_lam15 = stack(x0)
    z_clamp_lam15 = (out_clamp_lam15[0, edit_idxs, :] - mu0) @ Q
    assert torch.allclose(z_clamp_lam15, -0.5 * z_clean, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. build_llm_4d_sdpa_mask in torch.float16 (T4 dtype!) + block_answer_from_inducer=True
# ---------------------------------------------------------------------------


def test_llm_4d_sdpa_mask_fp16_exact_zeros_no_nan_and_block_answer_from_inducer() -> None:
    """T4 fp16 4D SDPA mask (-65504.0) must produce exact 0.0 blocked weights, zero NaNs, and block answer<-inducer."""
    stim = generate_ponzo(0.0, convergence_deg=40.0, orientation_deg=180, size=448)
    mapper = ArchitectureTokenMapper(family="qwen2_5_vl", image_size=448)
    parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)

    vis_offset = 6
    seq_len = vis_offset + parts.total_visual_tokens + 14
    ans_positions = [seq_len - 2, seq_len - 1]

    mask_no_ans, st_no_ans = build_llm_4d_sdpa_mask(
        seq_len=seq_len,
        visual_offset=vis_offset,
        partitions=parts,
        mode="inducer",
        block_answer_from_inducer=False,
        dtype=torch.float16,
    )
    mask_with_ans, st_with_ans = build_llm_4d_sdpa_mask(
        seq_len=seq_len,
        visual_offset=vis_offset,
        partitions=parts,
        mode="inducer",
        block_answer_from_inducer=True,
        answer_positions=ans_positions,
        dtype=torch.float16,
    )
    assert mask_with_ans.dtype == torch.float16
    assert float(mask_with_ans.min().item()) == torch.finfo(torch.float16).min  # -65504.0

    targets = [vis_offset + i for i in (parts.target_A + parts.target_B)]
    inducers = [vis_offset + j for j in parts.inducer]
    assert st_with_ans["blocked_edges"] == st_no_ans["blocked_edges"] + len(ans_positions) * len(inducers)

    # 1. Exact uniform-logit fp16 softmax: blocked edges == 0.0, self & target edges > 0.0
    scores_zero = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float16)
    attn_zero = F.softmax(scores_zero + mask_with_ans, dim=-1)[0, 0]
    assert torch.isfinite(attn_zero).all(), "NaN/Inf in fp16 softmax with 4D SDPA mask"
    for i in targets:
        for j in inducers:
            assert float(attn_zero[i, j].item()) == 0.0
        assert float(attn_zero[i, i].item()) > 0.0
        if i + 1 < seq_len:
            assert float(attn_zero[i, i + 1 :].sum().item()) == 0.0
    for a_i in ans_positions:
        for j in inducers:
            assert float(attn_zero[a_i, j].item()) == 0.0
        assert float(attn_zero[a_i, targets].sum().item()) > 0.0
        assert float(attn_zero[a_i, a_i].item()) > 0.0

    # 2. Extreme negative/positive fp16 logits (where score + (-65504) -> -inf): zero NaN/Inf, exact 0.0 blocked edges
    torch.manual_seed(77)
    scores_stress = (torch.randn(1, 1, seq_len, seq_len) * 8.0 - 20.0).to(torch.float16)
    attn_probs = F.softmax(scores_stress + mask_with_ans, dim=-1)[0, 0]
    assert torch.isfinite(attn_probs).all(), "NaN/Inf in stressed fp16 softmax with 4D SDPA mask"
    assert torch.allclose(attn_probs.sum(dim=-1).float(), torch.ones(seq_len), atol=1e-2)
    for i in targets + ans_positions:
        for j in inducers:
            assert float(attn_probs[i, j].item()) == 0.0
        if i + 1 < seq_len:
            assert float(attn_probs[i, i + 1 :].sum().item()) == 0.0

    # Full PyTorch SDPA forward in float16: huge perturbation to inducer V must leave targets & answer tokens invariant
    q = torch.randn(1, 4, seq_len, 32, dtype=torch.float16)
    k = torch.randn(1, 4, seq_len, 32, dtype=torch.float16)
    v_base = torch.randn(1, 4, seq_len, 32, dtype=torch.float16)
    v_pert = v_base.clone()
    ind_t = torch.as_tensor(inducers, dtype=torch.long)
    v_pert[:, :, ind_t, :] += torch.tensor(250.0, dtype=torch.float16)

    out1 = F.scaled_dot_product_attention(q, k, v_base, attn_mask=mask_with_ans, is_causal=False)
    out2 = F.scaled_dot_product_attention(q, k, v_pert, attn_mask=mask_with_ans, is_causal=False)
    assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
    tgt_and_ans = torch.as_tensor(targets + ans_positions, dtype=torch.long)
    assert torch.equal(out1[:, :, tgt_and_ans, :], out2[:, :, tgt_and_ans, :])

    # Also verify fp16 pre-merge ViT bidirectional mask & packed cu_seqlens SDPA
    vit_parts = mapper.partition_vit_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
    m_vit16, _ = build_vit_bidirectional_mask(vit_parts, mode="inducer", dtype=torch.float16)
    N_vit = vit_parts.total_visual_tokens
    qv = torch.randn(4, N_vit, 16, dtype=torch.float16)
    kv = torch.randn(4, N_vit, 16, dtype=torch.float16)
    vv1 = torch.randn(4, N_vit, 16, dtype=torch.float16)
    vv2 = vv1.clone()
    vv2[:, torch.as_tensor(list(vit_parts.inducer), dtype=torch.long), :] += torch.tensor(250.0, dtype=torch.float16)
    cu = torch.tensor([0, N_vit], dtype=torch.int32)
    vo1 = apply_packed_cu_seqlens_vit_sdpa(qv, kv, vv1, cu, m_vit16)
    vo2 = apply_packed_cu_seqlens_vit_sdpa(qv, kv, vv2, cu, m_vit16)
    assert vo1.dtype == torch.float16 and torch.isfinite(vo1).all()
    vtgt = torch.as_tensor(list(vit_parts.target_A) + list(vit_parts.target_B), dtype=torch.long)
    assert torch.equal(vo1[:, vtgt, :], vo2[:, vtgt, :])


# ---------------------------------------------------------------------------
# 7. datasets_ext.filter_da2k_annotations edge cases
# ---------------------------------------------------------------------------


def test_filter_da2k_primary_band_passes_at_threshold() -> None:
    """When >= 150 pairs fall inside primary < 0.05H, primary band is returned without widening."""
    anns = {}
    for i in range(210):
        # 160 pairs with dy = 15/500 = 0.03 (< 0.05); 50 pairs with dy = 40/500 = 0.08
        dy_px = 15 if i < 160 else 40
        anns[f"scene_{i:03d}.jpg"] = [
            {"point1": [200, 100], "point2": [200 + dy_px, 320], "height": 500, "width": 500}
        ]
    selected, used_band = filter_da2k_annotations(anns, primary_dy_band=0.05, fallback_dy_band=0.10, min_pairs=150)
    assert used_band == 0.05
    assert len(selected) == 160
    assert all(p["dy_norm"] < 0.05 for p in selected)


def test_filter_da2k_boundary_149_triggers_fallback_010() -> None:
    """Exactly 149 pairs (< min_pairs=150) in <0.05H must trigger automatic fallback to <0.10H."""
    anns = {}
    for i in range(200):
        dy_px = 10 if i < 149 else (35 if i < 185 else 150)
        anns[f"scene_{i:03d}.jpg"] = [
            {"point1": [220, 80], "point2": [220 + dy_px, 400], "height": 500, "width": 500}
        ]
    selected, used_band = filter_da2k_annotations(anns, primary_dy_band=0.05, fallback_dy_band=0.10, min_pairs=150)
    assert used_band == 0.10
    assert len(selected) == 185
    assert all(p["dy_norm"] < 0.10 for p in selected)


def test_filter_da2k_normalized_coords_image_dims_and_last_resort() -> None:
    """Verify normalized [0, 1] coords, non-square image_dims override, last-resort sorting, and empty safety."""
    # Case 1: Already-normalized [0, 1] coordinates without height/width metadata
    anns_norm = {
        f"norm_{i:03d}.jpg": [
            {"point1": [0.40, 0.20], "point2": [0.43, 0.75]},  # dy = 0.03 < 0.05
            {"point1": [0.50, 0.25], "point2": [0.52, 0.80]},  # dy = 0.02 < 0.05
        ]
        for i in range(80)  # 160 pairs total, 2 per image -> balanced parity!
    }
    sel_norm, band_norm = filter_da2k_annotations(anns_norm, primary_dy_band=0.05, fallback_dy_band=0.10, min_pairs=150)
    assert band_norm == 0.05
    assert len(sel_norm) == 160
    assert sum(p["y_A_farther"] for p in sel_norm) == 80
    for p in sel_norm:
        assert 0.0 <= p["region_A"][0] <= 1.0 and 0.0 <= p["region_A"][1] <= 1.0
        assert 0.0 <= p["region_B"][0] <= 1.0 and 0.0 <= p["region_B"][1] <= 1.0
        assert p["dy_norm"] < 0.05

    # Case 2: Non-square image_dims override (H=600, W=1200) + closer_point/farther_point alias keys
    anns_ns = {
        "wide.jpg": [
            {"closer_point": [300, 300], "farther_point": [318, 900]},  # dy = 18/600 = 0.03; x = 0.25, 0.75
        ]
    }
    sel_ns, band_ns = filter_da2k_annotations(
        anns_ns, primary_dy_band=0.05, fallback_dy_band=0.10, min_pairs=1, image_dims={"wide.jpg": (600, 1200)}
    )
    assert band_ns == 0.05
    assert len(sel_ns) == 1
    assert abs(sel_ns[0]["dy_norm"] - 0.03) < 1e-6
    assert abs(sel_ns[0]["region_A"][1] - 0.75) < 1e-6
    assert abs(sel_ns[0]["region_B"][1] - 0.25) < 1e-6

    # Case 3: Last-resort fallback when even < 0.10H has < min_pairs
    anns_sparse = {
        f"sp_{i:02d}.jpg": [{"point1": [0.20, 0.20], "point2": [0.20 + 0.02 * (i + 1), 0.70]}]
        for i in range(10)
    }
    sel_sp, band_sp = filter_da2k_annotations(anns_sparse, primary_dy_band=0.05, fallback_dy_band=0.10, min_pairs=8)
    assert len(sel_sp) == 8
    assert sel_sp == sorted(sel_sp, key=lambda r: r["dy_norm"])
    assert abs(band_sp - sel_sp[-1]["dy_norm"]) < 1e-9

    # Case 4: Empty & malformed entries fail gracefully without crashing
    sel_empty, band_empty = filter_da2k_annotations({"bad.jpg": [{"point1": [0.5, 0.5]}]}, min_pairs=150)
    assert sel_empty == []
    assert band_empty == 0.10


# ---------------------------------------------------------------------------
# 8. Subspace nuisance QR r_nuis <= 9 collinearity & orthogonality stress test
# ---------------------------------------------------------------------------


def test_subspace_nuisance_qr_rank_cap_under_collinear_and_full_rank_nuisances() -> None:
    """Nuisance QR must strictly satisfy r_nuis <= 9 and ||U_perp^T U_nuis||_F < 1e-6 even with distinct single/pair subspaces."""
    rng = np.random.default_rng(31415)
    N, d = 160, 48
    Q, _ = np.linalg.qr(rng.standard_normal((d, 12)))
    # Distinct single-object and pairwise nuisance directions + pure depth subspace
    W_pos_s, W_pos_p = Q[:, 0:2], Q[:, 2:4]
    W_sz_s, W_sz_p = Q[:, 4:5], Q[:, 5:6]
    W_col = Q[:, 6:9]
    W_depth = Q[:, 9:11]

    pos_A = rng.uniform(0.1, 0.9, (N, 2))
    pos_B = rng.uniform(0.1, 0.9, (N, 2))
    logL_A = rng.normal(0.0, 0.35, N)
    logL_B = rng.normal(0.0, 0.35, N)
    rgb_A = rng.uniform(0.0, 1.0, (N, 3))
    rgb_B = rng.uniform(0.0, 1.0, (N, 3))

    h_A = (
        pos_A @ W_pos_s.T
        + 0.5 * (pos_A - pos_B) @ W_pos_p.T
        + logL_A[:, None] @ W_sz_s.T
        + 0.5 * (logL_A - logL_B)[:, None] @ W_sz_p.T
        + rgb_A @ W_col.T
        + rng.normal(0, 0.02, (N, d))
    )
    h_B = (
        pos_B @ W_pos_s.T
        - 0.5 * (pos_A - pos_B) @ W_pos_p.T
        + logL_B[:, None] @ W_sz_s.T
        - 0.5 * (logL_A - logL_B)[:, None] @ W_sz_p.T
        + rgb_B @ W_col.T
        + rng.normal(0, 0.02, (N, d))
    )
    nuis = fit_nuisance_basis(h_A, h_B, pos_A, pos_B, logL_A, logL_B, rgb_A, rgb_B, max_nuisance_rank=9)
    assert 1 <= nuis.U_nuis.shape[1] <= 9
    assert np.linalg.norm(nuis.U_nuis.T @ nuis.U_nuis - np.eye(nuis.U_nuis.shape[1]), ord="fro") < 1e-10

    y_far = rng.integers(0, 2, N)
    sgn = 2.0 * y_far - 1.0
    z = np.column_stack([sgn * 1.4, sgn * 0.6]) + rng.normal(0, 0.2, (N, 2))
    hA_3d = z @ W_depth.T + pos_A @ W_pos_s.T + rng.normal(0, 0.05, (N, d))
    hB_3d = -z @ W_depth.T + pos_B @ W_pos_s.T + rng.normal(0, 0.05, (N, d))
    sub = fit_orthogonal_depth_subspace(hA_3d, hB_3d, y_far, nuis, layer=10, candidate_ranks=(1, 2, 4))
    assert sub.diagnostics["ortho_nuis_fro_err"] < 1e-6
    assert sub.diagnostics["orthonorm_fro_err"] < 1e-6
    assert sub.diagnostics["val_auc_selected"] > 0.95
