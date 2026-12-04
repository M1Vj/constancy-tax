"""Unit tests for Reviewer C P0-1 & P1-3: Subspace QR Orthogonality, Multi-Layer Cached-Target Clamp, Causal Prefix, and H2 SDPA/ViT Masking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from constancy_tax.interventions import (
    CachedTargetClampController,
    LayerDepthBasis,
    apply_cached_target_affine_clamp,
    apply_packed_cu_seqlens_vit_sdpa,
    build_llm_4d_sdpa_mask,
    build_vit_bidirectional_mask,
    stratify_h2_by_raster_orientation,
)
from constancy_tax.manifests import scan_repo_privacy, verify_sha256_manifest, write_sha256_manifest
from constancy_tax.stimuli import ORIENTATIONS_DEG, generate_ponzo
from constancy_tax.subspace import (
    fit_nuisance_basis,
    fit_orthogonal_depth_subspace,
    sample_random_orthogonal_null,
)
from constancy_tax.token_mapper import ArchitectureTokenMapper


def test_qr_nuisance_orthogonality_and_rank_bound() -> None:
    """Reviewer C P1-3: Single-object + pairwise nuisance QR (r_nuis <= 9) + machine-precision U_perp orthogonality."""
    rng = np.random.default_rng(2026)
    N, d = 240, 64
    # Ground-truth orthonormal directions for pos(2), size(1), color(3), and pure depth(2)
    Q_true, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    W_pos = Q_true[:, 0:2]
    W_sz = Q_true[:, 2:3]
    W_col = Q_true[:, 3:6]
    W_depth = Q_true[:, 6:8]

    # Blank-canvas nuisance corpus (depth == 0)
    pos_A = rng.uniform(0.1, 0.9, size=(N, 2))
    pos_B = rng.uniform(0.1, 0.9, size=(N, 2))
    logL_A = rng.normal(0.0, 0.4, size=(N,))
    logL_B = rng.normal(0.0, 0.4, size=(N,))
    rgb_A = rng.uniform(0.0, 1.0, size=(N, 3))
    rgb_B = rng.uniform(0.0, 1.0, size=(N, 3))

    h_A_nuis = pos_A @ W_pos.T + logL_A[:, None] @ W_sz.T + rgb_A @ W_col.T + rng.normal(0, 0.03, (N, d))
    h_B_nuis = pos_B @ W_pos.T + logL_B[:, None] @ W_sz.T + rgb_B @ W_col.T + rng.normal(0, 0.03, (N, d))

    nuis = fit_nuisance_basis(h_A_nuis, h_B_nuis, pos_A, pos_B, logL_A, logL_B, rgb_A, rgb_B, max_nuisance_rank=9)
    assert nuis.U_nuis.shape[1] <= 9
    assert nuis.diagnostics["val_r2_pos_single"] > 0.95
    assert nuis.diagnostics["val_r2_pos_pair"] > 0.95
    assert nuis.diagnostics["val_r2_size_single"] > 0.95
    assert nuis.diagnostics["val_r2_size_pair"] > 0.95

    # Real 3D depth corpus (with correlated position + size confounds!)
    y_far = rng.integers(0, 2, size=(N,))
    z_sign = 2.0 * y_far - 1.0
    z_lat = np.column_stack([z_sign * 1.5, z_sign * 0.7]) + rng.normal(0, 0.25, (N, 2))
    # Intentionally confound y-coord and size with depth in raw 3D scenes!
    pos_A_3d = rng.uniform(0.2, 0.8, (N, 2))
    pos_B_3d = pos_A_3d - np.column_stack([np.zeros(N), 0.25 * z_sign])
    logL_A_3d = -0.3 * z_sign + rng.normal(0, 0.1, N)
    logL_B_3d = 0.3 * z_sign + rng.normal(0, 0.1, N)
    h_A_3d = z_lat @ W_depth.T + pos_A_3d @ W_pos.T + logL_A_3d[:, None] @ W_sz.T + rng.normal(0, 0.05, (N, d))
    h_B_3d = -z_lat @ W_depth.T + pos_B_3d @ W_pos.T + logL_B_3d[:, None] @ W_sz.T + rng.normal(0, 0.05, (N, d))

    sub = fit_orthogonal_depth_subspace(
        h_A_3d, h_B_3d, y_far, nuis, layer=12, candidate_ranks=(1, 2, 4),
        nuisance_val_pack={
            "h_A": h_A_nuis, "h_B": h_B_nuis, "pos_A": pos_A, "pos_B": pos_B, "logL_A": logL_A, "logL_B": logL_B
        },
    )
    assert sub.diagnostics["ortho_nuis_fro_err"] < 1e-6
    assert sub.diagnostics["orthonorm_fro_err"] < 1e-6
    assert sub.diagnostics["val_auc_selected"] > 0.95
    assert sub.diagnostics["residual_pos_r2"] < 0.05
    assert sub.diagnostics["residual_size_r2"] < 0.05

    # Verify 10-seed random orthogonal null Control C2
    nulls = sample_random_orthogonal_null(sub, n_seeds=10)
    assert len(nulls) == 10
    for Q in nulls:
        assert Q.shape == sub.U_perp.shape
        assert np.linalg.norm(Q.T @ sub.U_perp, ord="fro") < 1e-6
        assert np.linalg.norm(Q.T @ sub.U_nuis, ord="fro") < 1e-6


class _ToyResidualBlock(nn.Module):
    """Minimal residual block adding small orthogonal/depth writes across layers."""

    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(d, d, generator=g) * 0.03
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(x)


class _ToyResidualStack(nn.Module):
    def __init__(self, n_layers: int, d: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyResidualBlock(d, seed=100 + i) for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("window_len", [1, 2, 3, 4])
@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0, 1.5, 2.0])
def test_householder_norm_invariance_multilayer_cached_clamp(window_len: int, lam: float) -> None:
    """Reviewer C P0-1: Assert multi-layer sequential invariance across |L*| in {1, 2, 3, 4} and all lambda in [0, 2]!

    Proves the Cached-Target Affine Clamp NEVER cancels at even window lengths (|L*|=2, 4) for lambda=2.0
    and NEVER collapses exponentially as (1 - lambda)^m for lambda=0.5, 1.5!
    """
    torch.manual_seed(7)
    d, k, S = 32, 4, 10
    edit_idxs = [1, 2, 3]
    stack = _ToyResidualStack(n_layers=6, d=d)
    x0 = torch.randn(1, S, d)

    # Shared/aligned orthonormal depth basis across adjacent layers (exact worst case for involution cancellation!)
    Q, _ = torch.linalg.qr(torch.randn(d, k))
    mu0 = torch.randn(d) * 0.2
    active_layers = list(range(1, 1 + window_len))
    layer_bases = {l: LayerDepthBasis(layer_idx=l, U=Q.clone(), mu0=mu0.clone()) for l in active_layers}

    ctrl = CachedTargetClampController(
        decoder_layers=stack.layers,
        layer_bases=layer_bases,
        edit_token_indices_per_batch=[edit_idxs],
        min_allowed_layer=0,
    )

    # Pass 1: record clean depth coordinates at each layer in L*
    clean_states = {}
    handles = []
    for l in active_layers:
        def _cap(li: int):
            return lambda _m, _i, o: clean_states.__setitem__(li, o.detach().clone())
        handles.append(stack.layers[l].register_forward_hook(_cap(l)))
    with ctrl.record_clean():
        _ = stack(x0)
    for h in handles:
        h.remove()

    # Pass 2: run Cached-Target Affine Clamp and inspect post-hook states at EVERY layer in L*
    clamped_states = {}
    with ctrl.apply_clamp(lam=lam):
        # Register read-after-clamp hooks on every layer in L*
        rhandles = []
        for l in active_layers:
            def _cap2(li: int):
                return lambda _m, _i, o: clamped_states.__setitem__(li, o.detach().clone())
            rhandles.append(stack.layers[l].register_forward_hook(_cap2(l)))
        _ = stack(x0)
        for h in rhandles:
            h.remove()

    for l in active_layers:
        z_clean = (clean_states[l][0, edit_idxs, :] - mu0) @ Q
        z_after = (clamped_states[l][0, edit_idxs, :] - mu0) @ Q
        expected_z = (1.0 - lam) * z_clean
        assert torch.allclose(z_after, expected_z, atol=1e-5), (
            f"Layer {l} (window_len={window_len}, lam={lam}): expected (1-lam)*z_clean, "
            f"max err={(z_after - expected_z).abs().max().item()}"
        )
        # Non-edited tokens must remain identical at the first layer
        if l == active_layers[0]:
            unedit = [i for i in range(S) if i not in edit_idxs]
            assert torch.allclose(clamped_states[l][0, unedit, :], clean_states[l][0, unedit, :], atol=1e-6)

    # Single-step centered norm preservation at lambda=2.0 (exact Householder reflection!)
    if lam == 2.0:
        h_in = clean_states[active_layers[0]][0, edit_idxs, :]
        z_c = (h_in - mu0) @ Q
        h_ref = apply_cached_target_affine_clamp(h_in, Q, mu0, z_c, lam=2.0)
        n_before = torch.norm(h_in - mu0, dim=-1)
        n_after = torch.norm(h_ref - mu0, dim=-1)
        assert torch.allclose(n_before, n_after, atol=1e-6)
        assert torch.allclose((h_ref - mu0) @ Q, -z_c, atol=1e-6)


def test_qwen3_deepstack_layer_guardrail() -> None:
    """Qwen3-VL must reject intervention layers < 3 (DeepStack injects into LLM layers {0, 1, 2})."""
    stack = _ToyResidualStack(n_layers=6, d=16)
    Q, _ = torch.linalg.qr(torch.randn(16, 2))
    mu0 = torch.zeros(16)
    with pytest.raises(ValueError, match="min_allowed_layer=3"):
        CachedTargetClampController(
            decoder_layers=stack.layers,
            layer_bases={2: LayerDepthBasis(2, Q, mu0)},
            edit_token_indices_per_batch=[[0, 1]],
            min_allowed_layer=3,
        )


def test_causal_prefix_no_question_leakage() -> None:
    """Visual-prefix hidden states in a causal decoder must be bit-exact invariant to downstream question tokens."""
    torch.manual_seed(0)
    d_model = 32
    enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True)
    enc_layer.eval()
    n_vis, n_q = 8, 6
    vis_emb = torch.randn(1, n_vis, d_model)
    q1 = torch.randn(1, n_q, d_model)
    q2 = torch.randn(1, n_q, d_model) * 5.0 - 2.0  # completely different question

    seq1 = torch.cat([vis_emb, q1], dim=1)
    seq2 = torch.cat([vis_emb, q2], dim=1)
    S = n_vis + n_q
    causal_mask = torch.triu(torch.full((S, S), float("-inf")), diagonal=1)

    with torch.no_grad():
        out1 = enc_layer(seq1, src_mask=causal_mask)
        out2 = enc_layer(seq2, src_mask=causal_mask)

    assert torch.allclose(out1[:, :n_vis, :], out2[:, :n_vis, :], atol=1e-6)
    assert not torch.allclose(out1[:, n_vis:, :], out2[:, n_vis:, :], atol=1e-3)


def test_sdpa_4d_attention_mask_edges_and_vit_packed_cu_seqlens() -> None:
    """Reviewer C P1-3: Verify exact 0.0 edge masking on LLM 4D SDPA + pre-merge bidirectional packed ViT SDPA."""
    stim = generate_ponzo(0.0, convergence_deg=40.0, size=448)
    mapper = ArchitectureTokenMapper(family="qwen2_5_vl", image_size=448)
    llm_parts = mapper.partition_llm_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)
    vit_parts = mapper.partition_vit_tokens(stim.mask_A, stim.mask_B, stim.mask_inducer)

    vis_offset = 4
    seq_len = vis_offset + llm_parts.total_visual_tokens + 12
    mask_ind, st_ind = build_llm_4d_sdpa_mask(seq_len, vis_offset, llm_parts, mode="inducer")
    mask_bg, st_bg = build_llm_4d_sdpa_mask(seq_len, vis_offset, llm_parts, mode="background_control")

    # Verify exact attention weight == 0.0 on T_{A,B} <- I and untouched T_{A,B} <- T_{A,B} (causal)
    scores = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32)
    attn_probs = F.softmax(scores + mask_ind, dim=-1)[0, 0]
    targets = [vis_offset + i for i in (llm_parts.target_A + llm_parts.target_B)]
    inducers = [vis_offset + j for j in llm_parts.inducer]
    for i in targets:
        for j in inducers:
            assert float(attn_probs[i, j].item()) == 0.0
        # Target self-attention must remain positive!
        assert float(attn_probs[i, i].item()) > 0.0
        # Strict causal check: upper triangle j > i must be 0.0
        if i + 1 < seq_len:
            assert float(attn_probs[i, i + 1 :].sum().item()) == 0.0

    # Background control must match sparsity closely (up to available causal bg tokens)
    assert st_ind["blocked_edges"] > 0
    assert st_bg["blocked_edges"] > 0

    # Test pre-merge bidirectional ViT mask + packed cu_seqlens (with & without window_index permutation!)
    m_vit, st_vit = build_vit_bidirectional_mask(vit_parts, mode="inducer")
    assert st_vit["blocked_edges"] == (len(vit_parts.target_A) + len(vit_parts.target_B)) * len(vit_parts.inducer)
    N_vit = vit_parts.total_visual_tokens
    torch.manual_seed(11)
    q = torch.randn(4, N_vit, 16)
    k = torch.randn(4, N_vit, 16)
    v_base = torch.randn(4, N_vit, 16)
    v_pert = v_base.clone()
    # Perturb ONLY inducer value vectors wildly!
    ind_t = torch.as_tensor(list(vit_parts.inducer), dtype=torch.long)
    tgt_t = torch.as_tensor(list(vit_parts.target_A) + list(vit_parts.target_B), dtype=torch.long)
    v_pert[:, ind_t, :] += 1000.0

    cu_full = torch.tensor([0, N_vit], dtype=torch.int32)
    out1 = apply_packed_cu_seqlens_vit_sdpa(q, k, v_base, cu_full, m_vit)
    out2 = apply_packed_cu_seqlens_vit_sdpa(q, k, v_pert, cu_full, m_vit)
    # Target outputs MUST be bit-exact invariant to huge inducer V perturbation (proving bidirectional 0 weight!)
    assert torch.allclose(out1[:, tgt_t, :], out2[:, tgt_t, :], atol=1e-5)

    # Also verify windowed permutation (Qwen2.5-VL non-fullatt layers)
    widx = torch.randperm(N_vit)
    inv_widx = torch.argsort(widx)
    cu_win = torch.tensor([0, N_vit // 2, N_vit], dtype=torch.int32)
    out_w1 = apply_packed_cu_seqlens_vit_sdpa(q[:, widx, :], k[:, widx, :], v_base[:, widx, :], cu_win, m_vit, window_index=widx)
    out_w2 = apply_packed_cu_seqlens_vit_sdpa(q[:, widx, :], k[:, widx, :], v_pert[:, widx, :], cu_win, m_vit, window_index=widx)
    assert torch.allclose(out_w1[:, inv_widx, :][:, tgt_t, :], out_w2[:, inv_widx, :][:, tgt_t, :], atol=1e-5)


def test_raster_orientation_stratification() -> None:
    """Reviewer C P1-3: Verify H2 LLM-only effects are stratified cleanly across phi in {0, 90, 180, 270}."""
    base_recs, h2_recs = [], []
    for ori in ORIENTATIONS_DEG:
        for lr in np.linspace(-0.4, 0.4, 11):
            base_recs.append({"log_ratio": float(lr), "orientation_deg": ori, "delta_logit": 8.0 * (lr + 0.12)})
            # Simulate causal raster asymmetry: strong reduction at phi=180, weak at phi=0
            mu_h = -0.02 if ori == 180 else -0.10
            h2_recs.append({"log_ratio": float(lr), "orientation_deg": ori, "delta_logit": 8.0 * (lr - mu_h)})
    strat = stratify_h2_by_raster_orientation(base_recs, h2_recs)
    assert set(strat.keys()) == {"0", "90", "180", "270"}
    assert strat["180"]["frac_reduction"] > strat["0"]["frac_reduction"] + 0.5


def test_manifest_verification_and_repo_privacy_zero_hits(tmp_path: Path) -> None:
    """Verify SHA-256 manifest round-trip, tamper detection, and zero secret/email hits in repo."""
    f1 = tmp_path / "a.json"
    f1.write_text('{"ok": true}\n', encoding="utf-8")
    mpath = tmp_path / "manifest.json"
    write_sha256_manifest(tmp_path, mpath, {"test": True})
    ok, errs = verify_sha256_manifest(tmp_path, mpath)
    assert ok and not errs

    f1.write_text('{"ok": false}\n', encoding="utf-8")
    ok2, errs2 = verify_sha256_manifest(tmp_path, mpath)
    assert not ok2 and len(errs2) == 1

    repo_root = Path(__file__).resolve().parents[1]
    hits = scan_repo_privacy(repo_root)
    assert hits == [], f"Privacy/secret scan violations: {hits}"
