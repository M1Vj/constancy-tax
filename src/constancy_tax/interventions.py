"""Causal Interventions for CONSTANCY-TAX v1.1 (Multi-Layer Cached-Target Clamp & Attention-Hull Masking).

1. H1 — Cached-Target Affine Clamp:
   Eliminates the multi-layer Householder involution cancellation bug where sequential
   application of (I - lambda U U^T) across m layers scaled the depth component by (1 - lambda)^m
   (canceling lambda=2 back to +1 on even m and collapsing lambda=0.5, 1.5 exponentially!).
   - Pass 1 (clean cache): records z_clean,i^(l) = (U_perp^(l))^T (h_clean,i^(l) - mu0^(l))
   - Pass 2 (clamp across l in L*):
       h_i'^(l) = h_i^(l) - U_perp^(l) (U_perp^(l))^T (h_i^(l) - mu0^(l))
                  + (1 - lambda) U_perp^(l) z_clean,i^(l)
   Guarantees exact idempotent projection (1 - lambda) z_clean^(l) at EVERY layer l in L*
   for ALL |L*| >= 1 and ALL lambda in [0, 2], with exact centered norm preservation at lambda=2!

2. H2 — 2D Attention-Hull Edge Masking:
   - Arm (a) LLM-only 4D float SDPA mask: blocks directed visual edges T_{A,B} <- I
     (and optional secondary arm t_ans <- I) while preserving strict causal text masking.
     Includes matched-sparsity background control T_{A,B} <- B_rand (Control C6) and
     explicit raster-orientation stratification (phi in {0, 90, 180, 270} deg).
   - Arm (b) ViT pre-merge bidirectional masking & Arm (c) ViT + LLM combined:
     Constructs exact pre-merge bidirectional additive mask M_vit in {0, -inf} for both
     packed cu_seqlens ViTs (Qwen2.5-VL / Qwen3-VL) and dense ViTs (InternVL3 / SigLIP / Pixtral).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .psychometrics import stratify_h2_by_raster_orientation
from .token_mapper import TokenPartitions


@dataclass
class LayerDepthBasis:
    """Torch tensors for one intervened LLM layer l."""

    layer_idx: int
    U: torch.Tensor  # (d, k) orthonormal basis (float32 or model dtype)
    mu0: torch.Tensor  # (d,) depth-neutral centroid


def apply_cached_target_affine_clamp(
    h: torch.Tensor,
    U: torch.Tensor,
    mu0: torch.Tensor,
    z_clean: torch.Tensor,
    lam: float,
    token_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Apply exact Cached-Target Affine Clamp to hidden state tensor h of shape (B, S, d) or (N, d).

    Formula on edited tokens i:
        h'_i = h_i - U (U^T (h_i - mu0)) + (1 - lam) U z_clean,i

    Note:
        - When h_i is clean (Pass 1 = Pass 2 input at first layer), h'_i == mu0 + (I - lam U U^T)(h_i - mu0).
        - Across multiple sequential layers l in L*, every layer's U_perp component is clamped directly
          to (1 - lam) z_clean^(l), preventing (1 - lam)^m ping-pong / even-layer cancellation!
    """
    orig_dtype = h.dtype
    h_f = h.float()
    U_f = U.to(device=h.device, dtype=torch.float32)
    mu0_f = mu0.to(device=h.device, dtype=torch.float32)
    z_f = z_clean.to(device=h.device, dtype=torch.float32)

    out = h_f.clone()
    if token_indices is None:
        centered = out - mu0_f
        proj_curr = (centered @ U_f) @ U_f.T
        proj_target = (1.0 - float(lam)) * (z_f @ U_f.T)
        out = out - proj_curr + proj_target
    else:
        idx = torch.as_tensor(token_indices, device=h.device, dtype=torch.long)
        if out.ndim == 3:
            sub = out[:, idx, :]  # (B, M, d)
            centered = sub - mu0_f
            proj_curr = (centered @ U_f) @ U_f.T
            proj_target = (1.0 - float(lam)) * (z_f @ U_f.T)
            out[:, idx, :] = sub - proj_curr + proj_target
        elif out.ndim == 2:
            sub = out[idx, :]  # (M, d)
            centered = sub - mu0_f
            proj_curr = (centered @ U_f) @ U_f.T
            proj_target = (1.0 - float(lam)) * (z_f @ U_f.T)
            out[idx, :] = sub - proj_curr + proj_target
        else:
            raise ValueError(f"Unsupported hidden state rank: {out.ndim}")
    return out.to(dtype=orig_dtype)


class CachedTargetClampController:
    """Two-pass PyTorch forward-hook controller implementing the Multi-Layer Cached-Target Affine Clamp.

    Usage:
        ctrl = CachedTargetClampController(decoder_layers, layer_bases, edit_token_indices)
        with ctrl.record_clean():
            _ = model(**inputs)
        with ctrl.apply_clamp(lam=2.0):
            out = model(**inputs)
    """

    def __init__(
        self,
        decoder_layers: Sequence[nn.Module],
        layer_bases: Mapping[int, LayerDepthBasis],
        edit_token_indices_per_batch: Sequence[Sequence[int]],
        min_allowed_layer: int = 0,
    ) -> None:
        for l_idx in layer_bases:
            if l_idx < min_allowed_layer:
                raise ValueError(
                    f"Layer {l_idx} violates min_allowed_layer={min_allowed_layer} "
                    f"(e.g., Qwen3-VL DeepStack injects into layers 0..2)."
                )
        self.decoder_layers = decoder_layers
        self.layer_bases = dict(layer_bases)
        self.edit_indices = [list(idxs) for idxs in edit_token_indices_per_batch]
        self.clean_z: Dict[int, List[torch.Tensor]] = {}

    @staticmethod
    def _unpack_layer_output(output: Any) -> Tuple[torch.Tensor, Callable[[torch.Tensor], Any]]:
        if isinstance(output, torch.Tensor):
            return output, lambda x: x
        if isinstance(output, tuple):
            return output[0], lambda x: (x,) + output[1:]
        raise TypeError(f"Unexpected decoder layer output type: {type(output)}")

    @contextmanager
    def record_clean(self) -> Iterator[None]:
        """Pass 1: record clean depth coordinates z_clean^(l) = U^(l)^T (h_clean^(l) - mu0^(l))."""
        self.clean_z.clear()
        handles = []

        def _make_hook(l_idx: int, basis: LayerDepthBasis):
            def _hook(_module: nn.Module, _inp: Any, output: Any) -> Any:
                h, _ = self._unpack_layer_output(output)
                U_f = basis.U.to(device=h.device, dtype=torch.float32)
                mu0_f = basis.mu0.to(device=h.device, dtype=torch.float32)
                batch_zs: List[torch.Tensor] = []
                for b, idxs in enumerate(self.edit_indices):
                    if not idxs:
                        batch_zs.append(torch.zeros((0, U_f.shape[1]), device=h.device, dtype=torch.float32))
                        continue
                    idx_t = torch.as_tensor(idxs, device=h.device, dtype=torch.long)
                    sub = h[b, idx_t, :].detach().float()
                    batch_zs.append((sub - mu0_f) @ U_f)
                self.clean_z[l_idx] = batch_zs
                return output

            return _hook

        for l_idx, basis in self.layer_bases.items():
            handles.append(self.decoder_layers[l_idx].register_forward_hook(_make_hook(l_idx, basis)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def apply_clamp(self, lam: float) -> Iterator[None]:
        """Pass 2: apply Cached-Target Affine Clamp across all l in L*."""
        if not self.clean_z:
            raise RuntimeError("Must run record_clean() before apply_clamp().")
        handles = []

        def _make_hook(l_idx: int, basis: LayerDepthBasis):
            def _hook(_module: nn.Module, _inp: Any, output: Any) -> Any:
                h, repack = self._unpack_layer_output(output)
                h_new = h.clone()
                for b, idxs in enumerate(self.edit_indices):
                    if not idxs:
                        continue
                    z_clean_b = self.clean_z[l_idx][b]
                    h_b = apply_cached_target_affine_clamp(
                        h_new[b],
                        basis.U,
                        basis.mu0,
                        z_clean_b,
                        lam=lam,
                        token_indices=idxs,
                    )
                    h_new[b] = h_b
                return repack(h_new)

            return _hook

        for l_idx, basis in self.layer_bases.items():
            handles.append(self.decoder_layers[l_idx].register_forward_hook(_make_hook(l_idx, basis)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()


def build_llm_4d_sdpa_mask(
    seq_len: int,
    visual_offset: int,
    partitions: TokenPartitions,
    mode: str = "inducer",
    block_answer_from_inducer: bool = False,
    answer_positions: Optional[Sequence[int]] = None,
    seed: int = 20261204,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Build exact 4D additive float mask M in {0, -inf}^{1, 1, S, S} for H2 LLM-only SDPA.

    Modes:
      - 'none': standard strict causal mask only
      - 'inducer': causal mask + block directed edges i in (T_A U T_B) <- j in I
      - 'background_control': causal mask + block exact matched count of edges from B_rand (Control C6)
    """
    neg_inf = torch.finfo(dtype).min
    # Base strict causal mask (upper triangle j > i is -inf)
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    triu = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
    mask[0, 0, triu] = neg_inf

    targets = [visual_offset + i for i in (partitions.target_A + partitions.target_B)]
    inducers = [visual_offset + j for j in partitions.inducer]
    bgs = [visual_offset + j for j in partitions.background]

    # Count how many causal (j < i) inducer edges exist so background control matches exact sparsity!
    causal_inducer_edges: List[Tuple[int, int]] = []
    for i in targets:
        for j in inducers:
            if j < i:
                causal_inducer_edges.append((i, j))

    blocked_edges = 0
    if mode == "inducer":
        for i, j in causal_inducer_edges:
            mask[0, 0, i, j] = neg_inf
            blocked_edges += 1
        if block_answer_from_inducer:
            ans_pos = list(answer_positions) if answer_positions is not None else [seq_len - 1]
            for a_i in ans_pos:
                for j in inducers:
                    if j < a_i:
                        mask[0, 0, a_i, j] = neg_inf
                        blocked_edges += 1
    elif mode == "background_control":
        # Matched-sparsity control C6: for each target i, block exact same number of causal bg edges
        rng = np.random.default_rng(seed)
        ind_count_per_target: Dict[int, int] = {}
        for i, _j in causal_inducer_edges:
            ind_count_per_target[i] = ind_count_per_target.get(i, 0) + 1
        shortfall = 0
        for i, k_edges in ind_count_per_target.items():
            avail_bg = [j for j in bgs if j < i]
            if not avail_bg:
                shortfall += k_edges
                continue
            k_pick = min(k_edges, len(avail_bg))
            shortfall += max(0, k_edges - k_pick)
            chosen = rng.choice(avail_bg, size=k_pick, replace=False)
            for j in chosen:
                mask[0, 0, i, int(j)] = neg_inf
                blocked_edges += 1
    elif mode != "none":
        raise ValueError(f"Unsupported H2 LLM mask mode: {mode!r}")

    denom = max(len(causal_inducer_edges), 1)
    edge_match_ratio = float(blocked_edges / denom) if mode == "background_control" else 1.0
    stats = {
        "mode": mode,
        "seq_len": seq_len,
        "num_targets": len(targets),
        "num_inducers": len(inducers),
        "causal_inducer_edges_available": len(causal_inducer_edges),
        "blocked_edges": blocked_edges,
        "edge_match_ratio": edge_match_ratio,
        "bg_shortfall_edges": int(shortfall) if mode == "background_control" else 0,
    }
    return mask, stats


def build_vit_bidirectional_mask(
    vit_partitions: TokenPartitions,
    mode: str = "inducer",
    seed: int = 20261204,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    strict_match: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Build exact pre-merge bidirectional ViT attention mask M_vit in {0, -inf}^{1, 1, N, N}.

    ViT layers are bidirectional at pre-merge patch resolution (e.g. 32x32 or 28x28), so both
    lower and upper triangles are open by default and ONLY directed edges
    i in T_{A,B}^vit <- j in I^vit (or matched-sparsity B_rand^vit) are set to -inf.
    """
    N = vit_partitions.total_visual_tokens
    neg_inf = torch.finfo(dtype).min
    mask = torch.zeros((1, 1, N, N), dtype=dtype, device=device)

    targets = list(vit_partitions.target_A) + list(vit_partitions.target_B)
    inducers = list(vit_partitions.inducer)
    bgs = list(vit_partitions.background)
    blocked = 0
    expected_inducer_edges = len(targets) * len(inducers)
    shortfall = 0

    if mode == "inducer":
        if targets and inducers:
            t_idx = torch.as_tensor(targets, device=device, dtype=torch.long)
            i_idx = torch.as_tensor(inducers, device=device, dtype=torch.long)
            mask[0, 0, t_idx[:, None], i_idx[None, :]] = neg_inf
            blocked = expected_inducer_edges
    elif mode == "background_control":
        rng = np.random.default_rng(seed)
        if targets and bgs and inducers:
            if strict_match and len(bgs) < len(inducers):
                raise ValueError(
                    f"Matched-sparsity ViT C6 shortfall: |BG|={len(bgs)} < |I|={len(inducers)}"
                )
            k_pick = min(len(inducers), len(bgs))
            shortfall = len(targets) * max(0, len(inducers) - k_pick)
            chosen = rng.choice(bgs, size=k_pick, replace=False)
            t_idx = torch.as_tensor(targets, device=device, dtype=torch.long)
            b_idx = torch.as_tensor(chosen, device=device, dtype=torch.long)
            mask[0, 0, t_idx[:, None], b_idx[None, :]] = neg_inf
            blocked = len(targets) * k_pick
        elif targets and inducers:
            shortfall = expected_inducer_edges
    elif mode != "none":
        raise ValueError(f"Unsupported ViT mask mode: {mode!r}")

    edge_match_ratio = (
        float(blocked / max(expected_inducer_edges, 1)) if mode == "background_control" else 1.0
    )
    return mask, {
        "mode": mode,
        "num_vit_tokens": N,
        "num_vit_targets": len(targets),
        "num_vit_inducers": len(inducers),
        "num_vit_background": len(bgs),
        "blocked_edges": blocked,
        "edge_match_ratio": edge_match_ratio,
        "bg_shortfall_edges": int(shortfall),
    }


def apply_packed_cu_seqlens_vit_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    vit_mask_full: torch.Tensor,
    window_index: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact pre-merge bidirectional masked SDPA for Qwen2.5-VL / Qwen3-VL packed cu_seqlens ViT blocks.

    Args:
        q, k, v: (1, num_heads, total_tokens, head_dim) or (num_heads, total_tokens, head_dim)
        cu_seqlens: 1D cumulative lengths tensor [0, L_1, L_1+L_2, ...]
        vit_mask_full: (1, 1, N, N) pre-merge bidirectional mask in canonical merge-block token order.
        window_index: optional permutation tensor mapping window-ordered tokens back to canonical indices
            (Qwen2.5-VL non-fullatt windowed ViT blocks reorder tokens via window_index!).
    """
    squeeze_b = False
    if q.ndim == 3:
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        squeeze_b = True

    B, H, L, D = q.shape
    assert B == 1, "Packed cu_seqlens ViT masking expects batch dim 1 (packed sequences)."

    # If block uses window_index permutation, reorder vit_mask_full into windowed order.
    # Handle Qwen2.5-VL merge-unit granularity (widx.numel() == L // 4) by expanding to patch granularity!
    M_work = vit_mask_full.to(device=q.device, dtype=q.dtype)
    if window_index is not None:
        widx = window_index.to(device=q.device, dtype=torch.long).reshape(-1)
        if widx.numel() < L and L % widx.numel() == 0:
            unit = L // widx.numel()
            widx = (widx[:, None] * unit + torch.arange(unit, device=q.device, dtype=torch.long)[None, :]).reshape(-1)
        if widx.numel() == L and M_work.shape[-1] == L:
            M_work = M_work[:, :, widx, :][:, :, :, widx]

    out = torch.empty_like(q)
    seqlens = [int(x) for x in cu_seqlens.tolist()]
    for s0, s1 in zip(seqlens[:-1], seqlens[1:]):
        if s1 <= s0:
            continue
        q_c = q[:, :, s0:s1, :]
        k_c = k[:, :, s0:s1, :]
        v_c = v[:, :, s0:s1, :]
        # Slice matching sub-block from M_work (handling single-image or packed multi-image chunks)
        chunk_len = s1 - s0
        if M_work.shape[-1] >= s1:
            m_c = M_work[:, :, s0:s1, s0:s1]
        elif M_work.shape[-1] == chunk_len:
            m_c = M_work
        else:
            m_c = None
        out[:, :, s0:s1, :] = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=m_c, is_causal=False)

    return out.squeeze(0) if squeeze_b else out


def compute_attention_hull_leakage(
    attn_weights: torch.Tensor,
    visual_offset: int,
    partitions: TokenPartitions,
) -> float:
    """Compute Attention-Hull Leakage Index L_hull^(l) from eager attention weights (B=1, H, S, S)."""
    if attn_weights.ndim == 4:
        A = attn_weights[0].float()  # (H, S, S)
    else:
        A = attn_weights.float()
    tA = [visual_offset + i for i in partitions.target_A]
    tB = [visual_offset + i for i in partitions.target_B]
    ind = [visual_offset + j for j in partitions.inducer]
    if not tA or not tB or not ind:
        return 0.0
    tA_idx = torch.as_tensor(tA, device=A.device, dtype=torch.long)
    tB_idx = torch.as_tensor(tB, device=A.device, dtype=torch.long)
    ind_idx = torch.as_tensor(ind, device=A.device, dtype=torch.long)
    mass_A = A[:, tA_idx, :][:, :, ind_idx].sum(dim=-1).mean()
    mass_B = A[:, tB_idx, :][:, :, ind_idx].sum(dim=-1).mean()
    return float((mass_A - mass_B).item())


__all__ = [
    "CachedTargetClampController",
    "LayerDepthBasis",
    "apply_cached_target_affine_clamp",
    "apply_packed_cu_seqlens_vit_sdpa",
    "build_llm_4d_sdpa_mask",
    "build_vit_bidirectional_mask",
    "compute_attention_hull_leakage",
    "stratify_h2_by_raster_orientation",
]
