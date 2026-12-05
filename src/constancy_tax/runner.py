"""Resumable, wall-clock-guarded Colab experiment runner for CONSTANCY-TAX v1.1.

Each invocation runs safely inside an atomic <=40-min Colab lease (--max-wall-sec 2400),
checkpoints completed phases incrementally to JSON, skips already-completed shards on --resume,
and emits deterministic SHA-256 manifests before teardown.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import yaml

from .datasets_ext import (
    load_blink_task,
    load_cvbench_3d_depth,
    load_da2k_pairs,
    load_hallusionbench_subset,
)
from .interventions import LayerDepthBasis, stratify_h2_by_raster_orientation
from .manifests import write_sha256_manifest
from .psychometrics import (
    constancy_tax_ratio,
    counterbalanced_margin,
    evaluate_stage0_gates,
    fit_psychometric_pse,
)
from .stimuli import (
    DEFAULT_LOG_RATIOS,
    ORIENTATIONS_DEG,
    StimulusItem,
    build_constancy_3d_suite,
    build_prompt,
    build_psychometric_suite,
    generate_blind_stimulus,
    generate_nuisance_corpus,
)
from .subspace import (
    DepthSubspace,
    fit_nuisance_basis,
    fit_orthogonal_depth_subspace,
    sample_random_orthogonal_null,
)
from .vlm_adapter import VLMAdapter


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_psychometric_family(
    adapter: VLMAdapter,
    family: str,
    strength: float,
    log_ratios: Sequence[float],
    intervention: Optional[Dict[str, Any]] = None,
    detached: bool = False,
    n_bootstrap: int = 1000,
) -> Dict[str, Any]:
    """Evaluate full 4-orientation x 2-color x 2-option counterbalanced psychometric curve."""
    items = build_psychometric_suite(
        family=family,
        strength=strength,
        log_ratios=log_ratios,
        orientations=ORIENTATIONS_DEG,
        color_orders=("RB", "BR"),
        size=adapter.image_size,
        detached=detached,
    )
    # Group RB and BR pairs by (log_ratio, orientation_deg)
    grouped: Dict[Tuple[float, int], Dict[str, StimulusItem]] = {}
    for it in items:
        key = (round(float(it.metadata["log_ratio"]), 6), int(it.metadata["orientation_deg"]))
        grouped.setdefault(key, {})[it.metadata["color_order"]] = it

    # Prepare flat evaluation list so baseline & H1 execute in fast batched forward passes!
    need_parts = intervention is not None and intervention.get("type") not in (None, "none")
    eval_keys: List[Tuple[float, int]] = []
    imgs_flat: List[Image.Image] = []
    qs_flat: List[str] = []
    c0_flat: List[str] = []
    c1_flat: List[str] = []
    llm_parts_flat: List[Any] = []
    vit_parts_flat: List[Any] = []

    q_rb = build_prompt(family, "Red", "Blue", query_mode="2d")
    q_br = build_prompt(family, "Blue", "Red", query_mode="2d")

    for (lr, ori), pair in sorted(grouped.items()):
        it_rb = pair["RB"]
        it_br = pair["BR"]
        parts_rb_llm = adapter.mapper.partition_llm_tokens(it_rb.mask_A, it_rb.mask_B, it_rb.mask_inducer) if need_parts else None
        parts_rb_vit = adapter.mapper.partition_vit_tokens(it_rb.mask_A, it_rb.mask_B, it_rb.mask_inducer) if need_parts else None
        parts_br_llm = adapter.mapper.partition_llm_tokens(it_br.mask_A, it_br.mask_B, it_br.mask_inducer) if need_parts else None
        parts_br_vit = adapter.mapper.partition_vit_tokens(it_br.mask_A, it_br.mask_B, it_br.mask_inducer) if need_parts else None

        eval_keys.append((lr, ori))
        for im, q, lp, vp in (
            (it_rb.image, q_rb, parts_rb_llm, parts_rb_vit),
            (it_rb.image, q_br, parts_rb_llm, parts_rb_vit),
            (it_br.image, q_rb, parts_br_llm, parts_br_vit),
            (it_br.image, q_br, parts_br_llm, parts_br_vit),
        ):
            imgs_flat.append(im)
            qs_flat.append(q)
            c0_flat.append("Red")
            c1_flat.append("Blue")
            llm_parts_flat.append(lp)
            vit_parts_flat.append(vp)

    scores_flat = adapter.score_pair_choice_batch(
        imgs_flat, qs_flat, c0_flat, c1_flat, intervention, llm_parts_flat, vit_parts_flat
    )
    records: List[Dict[str, Any]] = []
    for idx_k, (lr, ori) in enumerate(eval_keys):
        s0, s1, s2, s3 = scores_flat[4 * idx_k : 4 * idx_k + 4]
        dm = counterbalanced_margin(s0, s1, s2, s3)
        records.append({"log_ratio": lr, "orientation_deg": ori, "delta_logit": dm})

    fit = fit_psychometric_pse(records, n_bootstrap=n_bootstrap)
    return {
        "family": family,
        "strength": strength,
        "detached": detached,
        "fit": fit.to_dict(),
        "records": records,
    }


def _eval_blind_control(adapter: VLMAdapter) -> Dict[str, float]:
    """Evaluate Control C1: uniform grey image counterbalanced bias."""
    it_rb = generate_blind_stimulus(size=adapter.image_size, color_order="RB")
    it_br = generate_blind_stimulus(size=adapter.image_size, color_order="BR")
    q_rb = build_prompt("blank", "Red", "Blue")
    q_br = build_prompt("blank", "Blue", "Red")
    l1 = adapter.score_pair_choice(it_rb.image, q_rb, "Red", "Blue")
    l2 = adapter.score_pair_choice(it_rb.image, q_br, "Red", "Blue")
    l3 = adapter.score_pair_choice(it_br.image, q_rb, "Red", "Blue")
    l4 = adapter.score_pair_choice(it_br.image, q_br, "Red", "Blue")
    dm = counterbalanced_margin(l1, l2, l3, l4)
    return {"delta_logit_blind": float(dm), "abs_delta_logit_blind": float(abs(dm))}


def _eval_constancy_3d(
    adapter: VLMAdapter,
    items: Sequence[StimulusItem],
    intervention: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate paired 3D physical size constancy vs 2D pixel accuracy on identical pinhole scenes."""
    need_parts = intervention is not None and intervention.get("type") not in (None, "none")
    n_conf, c3d_conf, c2d_conf = 0, 0, 0
    n_cong, c3d_cong, c2d_cong = 0, 0, 0
    margins_3d_conf: List[float] = []
    margins_2d_conf: List[float] = []

    imgs_flat: List[Image.Image] = []
    qs_flat: List[str] = []
    c0_flat: List[str] = []
    c1_flat: List[str] = []
    llm_parts_flat: List[Any] = []
    vit_parts_flat: List[Any] = []
    meta_flat: List[Tuple[StimulusItem, str]] = []

    for it in items:
        parts_llm = adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer) if need_parts else None
        parts_vit = adapter.mapper.partition_vit_tokens(it.mask_A, it.mask_B, it.mask_inducer) if need_parts else None
        col_A = it.metadata["color_A_name"]
        col_B = it.metadata["color_B_name"]
        for query_mode in ("3d", "2d"):
            q1 = build_prompt("constancy_3d", col_A, col_B, query_mode=query_mode)
            q2 = build_prompt("constancy_3d", col_B, col_A, query_mode=query_mode)
            meta_flat.append((it, query_mode))
            for q in (q1, q2):
                imgs_flat.append(it.image)
                qs_flat.append(q)
                c0_flat.append(col_A)
                c1_flat.append(col_B)
                llm_parts_flat.append(parts_llm)
                vit_parts_flat.append(parts_vit)

    scores_flat = adapter.score_pair_choice_batch(
        imgs_flat, qs_flat, c0_flat, c1_flat, intervention, llm_parts_flat, vit_parts_flat
    )
    for idx_m, (it, query_mode) in enumerate(meta_flat):
        l1, l2 = scores_flat[2 * idx_m], scores_flat[2 * idx_m + 1]
        margin_A = 0.5 * ((l1[0] - l1[1]) + (l2[0] - l2[1]))
        gold = it.metadata["physical_larger"] if query_mode == "3d" else it.metadata["retinal_larger"]
        correct = (margin_A > 0.0 and gold == "A") or (margin_A < 0.0 and gold == "B")
        if it.metadata["is_conflict"]:
            if query_mode == "3d":
                n_conf += 1
                c3d_conf += int(correct)
                margins_3d_conf.append(margin_A if gold == "A" else -margin_A)
            else:
                c2d_conf += int(correct)
                margins_2d_conf.append(margin_A if gold == "A" else -margin_A)
        else:
            if query_mode == "3d":
                n_cong += 1
                c3d_cong += int(correct)
            else:
                c2d_cong += int(correct)

    return {
        "conflict_n": n_conf,
        "conflict_acc_3d": float(c3d_conf / max(1, n_conf)),
        "conflict_acc_2d": float(c2d_conf / max(1, n_conf)),
        "conflict_margin_3d": float(np.mean(margins_3d_conf)) if margins_3d_conf else 0.0,
        "conflict_margin_2d": float(np.mean(margins_2d_conf)) if margins_2d_conf else 0.0,
        "congruent_n": n_cong,
        "congruent_acc_3d": float(c3d_cong / max(1, n_cong)),
        "congruent_acc_2d": float(c2d_cong / max(1, n_cong)),
    }


def _eval_vqa_benchmark(
    adapter: VLMAdapter,
    samples: Sequence[Any],
    intervention: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate external binary forced-choice benchmark (BLINK / HallusionBench)."""
    correct = 0
    margins: List[float] = []
    # For whole-image external VQA benchmarks, H1 uses full-visual edit_arm='all_visual'
    interv_vqa = None
    if intervention is not None and intervention.get("type") == "h1_clamp":
        interv_vqa = dict(intervention)
        interv_vqa["edit_arm"] = "all_visual"

    for s in samples:
        c0, c1 = s.choice_tokens
        l0, l1 = adapter.score_pair_choice(s.image, s.prompt, c0, c1, interv_vqa, None, None)
        pred = 0 if l0 >= l1 else 1
        correct += int(pred == s.gold_index)
        margins.append((l0 - l1) if s.gold_index == 0 else (l1 - l0))
    return {
        "n": len(samples),
        "accuracy": float(correct / max(1, len(samples))),
        "mean_signed_margin": float(np.mean(margins)) if margins else 0.0,
    }


def _fit_subspace_bundle(
    adapter: VLMAdapter,
    out_dir: Path,
    n_nuisance: int = 120,
    max_da2k: int = 240,
    max_cvbench: int = 200,
    candidate_layers: Optional[Sequence[int]] = None,
) -> Tuple[Dict[int, DepthSubspace], Dict[str, Any]]:
    """Extract visual-prefix features on blank-nuisance + real 3D scenes and fit U_perp across layers."""
    cache_npz = out_dir / "depth_subspaces.npz"
    cache_meta = out_dir / "depth_subspace_summary.json"

    num_L = adapter.num_decoder_layers
    if candidate_layers is None:
        # Sample 8 evenly spaced post-DeepStack layers across early/mid/late stack
        lo = max(adapter.min_intervention_layer, int(round(num_L * 0.20)))
        hi = min(num_L - 2, int(round(num_L * 0.85)))
        candidate_layers = sorted(set(int(round(x)) for x in np.linspace(lo, hi, 8)))

    if cache_npz.is_file() and cache_meta.is_file():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        data = np.load(cache_npz)
        subspaces: Dict[int, DepthSubspace] = {}
        for l_str, l_diag in meta["layers"].items():
            l_i = int(l_str)
            subspaces[l_i] = DepthSubspace(
                U_perp=data[f"U_perp_{l_i}"],
                U_depth_raw=data[f"U_raw_{l_i}"],
                U_nuis=data[f"U_nuis_{l_i}"],
                U_pos=data[f"U_pos_{l_i}"],
                mu0=data[f"mu0_{l_i}"],
                rank=int(l_diag["rank"]),
                layer=l_i,
                diagnostics=l_diag["diagnostics"],
            )
        return subspaces, meta

    print(f"[subspace] Extracting nuisance blank corpus (n={n_nuisance}) on layers {candidate_layers}...", flush=True)
    nuis_items = generate_nuisance_corpus(n_pairs=n_nuisance, size=adapter.image_size)
    nuis_imgs = [it.image for it in nuis_items]
    nuis_tA = [adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer).target_A for it in nuis_items]
    nuis_tB = [adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer).target_B for it in nuis_items]
    nuis_feats = adapter.extract_visual_features(nuis_imgs, nuis_tA, nuis_tB, candidate_layers)

    pos_A = np.array([it.metadata["target_A_center_norm"] for it in nuis_items], dtype=np.float64)
    pos_B = np.array([it.metadata["target_B_center_norm"] for it in nuis_items], dtype=np.float64)
    logL_A = np.array([it.metadata["log_L_A"] for it in nuis_items], dtype=np.float64)
    logL_B = np.array([it.metadata["log_L_B"] for it in nuis_items], dtype=np.float64)
    rgb_A = np.array([it.metadata["rgb_A"] for it in nuis_items], dtype=np.float64)
    rgb_B = np.array([it.metadata["rgb_B"] for it in nuis_items], dtype=np.float64)

    # Load real non-illusory 3D datasets (DA-2K matched-y + CV-Bench-3D Depth) + procedural 3D scenes
    depth_samples = []
    da2k_meta: Dict[str, Any] = {}
    try:
        da2k_list, da2k_meta = load_da2k_pairs(max_pairs=max_da2k, image_size=adapter.image_size)
        depth_samples.extend(da2k_list)
        print(f"[subspace] Loaded DA-2K: {da2k_meta}", flush=True)
    except Exception as exc:
        print(f"[subspace] Warning: DA-2K load error ({exc}); continuing with CV-Bench + procedural 3D", flush=True)
        da2k_meta = {"error": str(exc), "total_selected": 0}

    try:
        cv_list = load_cvbench_3d_depth(max_samples=max_cvbench, image_size=adapter.image_size)
        depth_samples.extend(cv_list)
        print(f"[subspace] Loaded CV-Bench-3D Depth: {len(cv_list)} pairs", flush=True)
    except Exception as exc:
        print(f"[subspace] Warning: CV-Bench-3D load error ({exc})", flush=True)

    # Add disjoint procedural 3D depth-training pairs (balanced across 4 orientations -> Corr(y, z) == 0!)
    proc_3d = build_constancy_3d_suite(n_conflict=48, n_congruent=48, size=adapter.image_size, base_seed=991122)
    imgs_3d: List[Image.Image] = []
    tA_3d: List[Sequence[int]] = []
    tB_3d: List[Sequence[int]] = []
    y_far_3d: List[int] = []

    for s in depth_samples:
        if s.region_type == "point":
            pA = adapter.mapper.map_point_neighborhood(s.region_A[0], s.region_A[1], radius_cells=1)
            pB = adapter.mapper.map_point_neighborhood(s.region_B[0], s.region_B[1], radius_cells=1)
        else:
            pA = adapter.mapper.map_bbox(*s.region_A)
            pB = adapter.mapper.map_bbox(*s.region_B)
        if not pA or not pB:
            continue
        imgs_3d.append(s.image)
        tA_3d.append(pA)
        tB_3d.append(pB)
        y_far_3d.append(s.y_A_farther)

    for idx_p, it in enumerate(proc_3d):
        parts = adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer)
        if not parts.target_A or not parts.target_B:
            continue
        imgs_3d.append(it.image)
        # Alternate A/B assignment so labels are 50/50 balanced
        if idx_p % 2 == 0:
            tA_3d.append(parts.target_A)
            tB_3d.append(parts.target_B)
            y_far_3d.append(1)  # A is at z_far > z_near
        else:
            tA_3d.append(parts.target_B)
            tB_3d.append(parts.target_A)
            y_far_3d.append(0)

    # Deterministic shuffle of combined 3D pool so train/val splits mix DA-2K, CV-Bench, and procedural 3D
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(imgs_3d))
    imgs_3d = [imgs_3d[i] for i in perm]
    tA_3d = [tA_3d[i] for i in perm]
    tB_3d = [tB_3d[i] for i in perm]
    y_arr = np.array([y_far_3d[i] for i in perm], dtype=np.int64)

    print(f"[subspace] Extracting 3D depth features on {len(imgs_3d)} non-illusory 3D pairs...", flush=True)
    feats_3d = adapter.extract_visual_features(imgs_3d, tA_3d, tB_3d, candidate_layers)

    subspaces = {}
    npz_payload: Dict[str, np.ndarray] = {}
    layers_summary: Dict[str, Any] = {}

    for l_i in candidate_layers:
        hA_n, hB_n = nuis_feats[l_i]
        # Strictly disjoint split: fit U_nuis on first half, evaluate residual nuisance R^2 on held-out second half
        n_fit = max(16, int(len(hA_n) * 0.5))
        nuis_basis = fit_nuisance_basis(
            hA_n[:n_fit], hB_n[:n_fit], pos_A[:n_fit], pos_B[:n_fit],
            logL_A[:n_fit], logL_B[:n_fit], rgb_A[:n_fit], rgb_B[:n_fit],
            ridge_alpha=10.0, max_nuisance_rank=9,
        )
        hA_3, hB_3 = feats_3d[l_i]
        nuis_val_pack = {
            "h_A": hA_n[n_fit:],
            "h_B": hB_n[n_fit:],
            "pos_A": pos_A[n_fit:],
            "pos_B": pos_B[n_fit:],
            "logL_A": logL_A[n_fit:],
            "logL_B": logL_B[n_fit:],
        }
        sub = fit_orthogonal_depth_subspace(
            hA_3, hB_3, y_arr, nuis_basis, layer=l_i,
            candidate_ranks=(1, 2, 4, 8), val_frac=0.25,
            nuisance_val_pack=nuis_val_pack,
        )
        unemb_audit = adapter.unembedding_orthogonality_audit(sub.U_perp)
        subspaces[l_i] = sub
        npz_payload[f"U_perp_{l_i}"] = sub.U_perp.astype(np.float32)
        npz_payload[f"U_raw_{l_i}"] = sub.U_depth_raw.astype(np.float32)
        npz_payload[f"U_nuis_{l_i}"] = sub.U_nuis.astype(np.float32)
        npz_payload[f"U_pos_{l_i}"] = sub.U_pos.astype(np.float32)
        npz_payload[f"mu0_{l_i}"] = sub.mu0.astype(np.float32)
        layers_summary[str(l_i)] = {
            "rank": sub.rank,
            "nuisance_diagnostics": nuis_basis.diagnostics,
            "diagnostics": sub.diagnostics,
            "unembedding_audit": unemb_audit,
        }

    # Select best contiguous 3-layer window L* strictly by 3D validation AUC!
    sorted_ls = sorted(candidate_layers, key=lambda l_i: subspaces[l_i].diagnostics["val_auc_selected"], reverse=True)
    peak_layer = sorted_ls[0]
    peak_idx = candidate_layers.index(peak_layer)
    win_start = max(0, peak_idx - 1)
    win_end = min(len(candidate_layers), win_start + 3)
    window_layers = list(candidate_layers[win_start:win_end])

    meta = {
        "model_hf_id": adapter.hf_id,
        "n_nuisance": n_nuisance,
        "n_3d_total": len(imgs_3d),
        "da2k_meta": da2k_meta,
        "candidate_layers": list(candidate_layers),
        "peak_layer": peak_layer,
        "window_layers": window_layers,
        "peak_val_auc": subspaces[peak_layer].diagnostics["val_auc_selected"],
        "peak_residual_pos_r2": subspaces[peak_layer].diagnostics["residual_pos_r2"],
        "peak_residual_size_r2": subspaces[peak_layer].diagnostics["residual_size_r2"],
        "layers": layers_summary,
    }
    np.savez_compressed(cache_npz, **npz_payload)
    _save_json(cache_meta, meta)
    return subspaces, meta


def _measure_phantom_depth_on_illusions(
    adapter: VLMAdapter,
    subspaces: Dict[int, DepthSubspace],
    peak_layer: int,
) -> Dict[str, Any]:
    """Freeze U_perp and measure phantom depth differential Delta z_phantom across illusion families & cue strengths."""
    configs = [
        ("blank", 0.0, False),
        ("ponzo", 0.0, False),
        ("ponzo", 20.0, False),
        ("ponzo", 40.0, False),
        ("corridor", 1.0, False),
        ("corridor", 1.8, False),
        ("corridor", 3.0, False),
        ("muller_lyer", 45.0, False),
        ("muller_lyer", 45.0, True),
        ("ebbinghaus", 1.0, False),
        ("ebbinghaus", 2.6, False),
    ]
    sub = subspaces[peak_layer]
    out: Dict[str, Any] = {}
    for fam, strength, detached in configs:
        # Evaluate at physical equality (log_ratio = 0.0) across all 4 orientations x 2 colors = 8 stimuli
        items = build_psychometric_suite(
            family=fam, strength=strength, log_ratios=(0.0,), orientations=ORIENTATIONS_DEG,
            color_orders=("RB", "BR"), size=adapter.image_size, detached=detached,
        )
        imgs = [it.image for it in items]
        tA = [adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer).target_A for it in items]
        tB = [adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer).target_B for it in items]
        feats = adapter.extract_visual_features(imgs, tA, tB, [peak_layer])
        hA, hB = feats[peak_layer]
        diffs = [sub.phantom_depth_diff(hA[i], hB[i]) for i in range(len(items))]
        key = f"{fam}_{'det_' if detached else ''}{strength}"
        out[key] = {
            "mean_phantom_dz": float(np.mean(diffs)),
            "std_phantom_dz": float(np.std(diffs)),
            "per_item": diffs,
        }
    return out


def run_experiment(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    max_wall = float(args.max_wall_sec)

    def _time_left() -> float:
        return max_wall - (time.monotonic() - t0)

    models_cfg = yaml.safe_load(Path(args.models_config).read_text(encoding="utf-8"))["models"]
    if args.model_key not in models_cfg:
        raise ValueError(f"Unknown model_key {args.model_key!r}; available: {sorted(models_cfg)}")
    mcfg = models_cfg[args.model_key]

    out_dir = Path(args.results_dir) / args.model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[runner] Starting CONSTANCY-TAX v1.1 stage={args.stage} model={args.model_key} ({mcfg['hf_id']})", flush=True)

    adapter = VLMAdapter(mcfg)
    print(f"[runner] Loaded {mcfg['hf_id']} in {time.monotonic() - t0:.1f}s (layers={adapter.num_decoder_layers})", flush=True)

    # Ratio grid: compact 11-point grid for stage0 kill-gate speed, full 21-point grid for core/main!
    if args.stage == "stage0":
        log_ratios = tuple(DEFAULT_LOG_RATIOS[::2])  # 11 points spanning [-0.40, +0.40]
        n_boot = 500
    else:
        log_ratios = DEFAULT_LOG_RATIOS  # full 21 points
        n_boot = 1000

    # 1. Blind Control (C1) + Baseline Psychometrics (all 5 2D families)
    base_file = out_dir / f"baseline_{args.stage}.json"
    baseline = _load_json(base_file) if args.resume else None
    if baseline is None:
        print("[runner] Phase 1: Blind Control C1 & Baseline Psychometric PSE sweeps...", flush=True)
        blind_res = _eval_blind_control(adapter)
        fam_specs = [
            ("blank", 0.0, False),
            ("ponzo", 40.0, False),
            ("corridor", 3.0, False),
            ("muller_lyer", 45.0, False),
            ("muller_lyer_detached", 45.0, True),
            ("ebbinghaus", 2.6, False),
        ]
        # In core stage, also include cue-strength dose-response levels for Ponzo & Corridor
        if args.stage == "core":
            fam_specs.extend([("ponzo_20", 20.0, False), ("corridor_18", 1.8, False), ("ponzo_0", 0.0, False)])
        fams_out: Dict[str, Any] = {}
        for key, strength, detached in fam_specs:
            base_fam = "muller_lyer" if key.startswith("muller_lyer") else key.split("_")[0]
            if _time_left() < 120:
                print(f"[runner] Wall-clock guard hit before {key}; saving partial.", flush=True)
                break
            res = _eval_psychometric_family(adapter, base_fam, strength, log_ratios, None, detached, n_boot)
            fams_out[key] = res
            print(
                f"  [baseline] {key}: mu_PSE={res['fit']['mu_pse']:+.4f} "
                f"CI={tuple(round(x, 4) for x in res['fit']['mu_ci95'])} beta={res['fit']['beta']:.2f} R2={res['fit']['r2']:.3f}",
                flush=True,
            )
        baseline = {
            "model_key": args.model_key,
            "hf_id": mcfg["hf_id"],
            "stage": args.stage,
            "blind_control": blind_res,
            "families": fams_out,
        }
        _save_json(base_file, baseline)

    # 2. Subspace extraction (U_nuis + U_perp on non-illusory 3D scenes) & Phantom Depth readout
    if _time_left() >= 180:
        subspaces, sub_meta = _fit_subspace_bundle(
            adapter, out_dir,
            n_nuisance=100 if args.stage == "stage0" else 140,
            max_da2k=180 if args.stage == "stage0" else 280,
            max_cvbench=140 if args.stage == "stage0" else 220,
        )
        peak_layer = int(sub_meta["peak_layer"])
        window_layers = [int(x) for x in sub_meta["window_layers"]]
        print(
            f"[runner] Depth subspace ready: peak_layer={peak_layer} window={window_layers} "
            f"3D_val_AUC={sub_meta['peak_val_auc']:.3f} res_pos_R2={sub_meta['peak_residual_pos_r2']:.4f} "
            f"res_size_R2={sub_meta['peak_residual_size_r2']:.4f}",
            flush=True,
        )

        phantom_file = out_dir / "phantom_depth.json"
        if not (args.resume and phantom_file.is_file()):
            phantom = _measure_phantom_depth_on_illusions(adapter, subspaces, peak_layer)
            _save_json(phantom_file, {"peak_layer": peak_layer, "phantom_depth": phantom})

        # Evaluate Stage-0 Early Kill Gates immediately!
        from .psychometrics import PsychometricFit
        def _to_fit(d: Dict[str, Any]) -> PsychometricFit:
            return PsychometricFit(
                mu_pse=d["mu_pse"], pse_ratio=d["pse_ratio"], beta=d["beta"], r2=d["r2"],
                mu_ci95=tuple(d["mu_ci95"]), beta_ci95=tuple(d["beta_ci95"]),
                n_points=d["n_points"], n_orientations=d["n_orientations"], per_orientation=d["per_orientation"],
            )

        depth_fams = {
            k: _to_fit(baseline["families"][k]["fit"])
            for k in ("ponzo", "corridor", "muller_lyer")
            if k in baseline["families"]
        }
        if "blank" in baseline["families"]:
            s0_gates = evaluate_stage0_gates(
                blank_fit=_to_fit(baseline["families"]["blank"]["fit"]),
                blind_abs_delta=baseline["blind_control"]["abs_delta_logit_blind"],
                depth_family_fits=depth_fams,
                depth_val_auc=float(sub_meta["peak_val_auc"]),
                residual_pos_r2=float(sub_meta["peak_residual_pos_r2"]),
                residual_size_r2=float(sub_meta["peak_residual_size_r2"]),
            )
            _save_json(out_dir / "stage0_gates.json", s0_gates)
            print(f"[runner] Stage-0 Gates: {json.dumps(s0_gates)}", flush=True)
    else:
        subspaces, sub_meta = {}, {}
        window_layers = []

    # Build LayerDepthBasis dict for window_layers
    def _make_bases(kind: str = "U_perp", rand_seed_idx: int = 0) -> Dict[int, LayerDepthBasis]:
        bases: Dict[int, LayerDepthBasis] = {}
        for l_i in window_layers:
            sub = subspaces[l_i]
            if kind == "U_perp":
                U_np = sub.U_perp
            elif kind == "U_pos":
                U_np = sub.U_pos
            elif kind == "U_rand":
                nulls = sample_random_orthogonal_null(sub, n_seeds=10)
                U_np = nulls[rand_seed_idx]
            else:
                raise ValueError(kind)
            bases[l_i] = LayerDepthBasis(
                layer_idx=l_i,
                U=torch.from_numpy(U_np.astype(np.float32)),
                mu0=torch.from_numpy(sub.mu0.astype(np.float32)),
            )
        return bases

    # 3. H1 Cached-Target Affine Clamp Shootout + 3D Size Constancy + External Benchmarks
    h1_file = out_dir / f"h1_interventions_{args.stage}.json"
    h1_res = _load_json(h1_file) if args.resume else {}
    if h1_res is None:
        h1_res = {}

    if subspaces and _time_left() >= 180:
        lambdas = [1.0, 2.0] if args.stage == "stage0" else [0.5, 1.0, 1.5, 2.0]
        constancy_suite = build_constancy_3d_suite(
            n_conflict=32 if args.stage == "stage0" else 48,
            n_congruent=16 if args.stage == "stage0" else 24,
            size=adapter.image_size,
        )
        # Baseline 3D constancy & BLINK
        if "constancy_base" not in h1_res:
            h1_res["constancy_base"] = _eval_constancy_3d(adapter, constancy_suite, None)
            print(f"  [constancy base] {h1_res['constancy_base']}", flush=True)
            _save_json(h1_file, h1_res)

        if "blink_base" not in h1_res and _time_left() >= 150:
            try:
                blink_depth = load_blink_task("Relative_Depth", max_samples=64 if args.stage == "stage0" else 124, image_size=adapter.image_size)
                blink_spat = load_blink_task("Spatial_Relation", max_samples=48 if args.stage == "stage0" else 100, image_size=adapter.image_size)
                h1_res["blink_base"] = {
                    "relative_depth": _eval_vqa_benchmark(adapter, blink_depth, None),
                    "spatial_relation": _eval_vqa_benchmark(adapter, blink_spat, None),
                }
                if args.stage == "core":
                    hall = load_hallusionbench_subset(max_samples=80, image_size=adapter.image_size)
                    h1_res["hallusion_base"] = _eval_vqa_benchmark(adapter, hall, None)
                _save_json(h1_file, h1_res)
            except Exception as exc:
                print(f"[runner] Warning: external benchmark load failed: {exc}", flush=True)

        bases_perp = _make_bases("U_perp")
        eval_fams = [("blank", 0.0), ("ponzo", 40.0), ("corridor", 3.0), ("muller_lyer", 45.0), ("ebbinghaus", 2.6)]

        for lam in lambdas:
            lkey = f"lam_{lam:.1f}"
            if lkey in h1_res:
                continue
            if _time_left() < 150:
                print(f"[runner] Wall-clock guard hit before H1 {lkey}.", flush=True)
                break
            interv = {"type": "h1_clamp", "layer_bases": bases_perp, "lam": lam, "edit_arm": "targets"}
            lam_out: Dict[str, Any] = {"lam": lam, "families": {}}
            for fam, strength in eval_fams:
                lam_out["families"][fam] = _eval_psychometric_family(
                    adapter, fam, strength, log_ratios, interv, False, n_boot
                )
            lam_out["constancy_3d"] = _eval_constancy_3d(adapter, constancy_suite, interv)
            if lam == 1.0 and "blink_base" in h1_res:
                try:
                    blink_depth = load_blink_task("Relative_Depth", max_samples=64 if args.stage == "stage0" else 124, image_size=adapter.image_size)
                    blink_spat = load_blink_task("Spatial_Relation", max_samples=48 if args.stage == "stage0" else 100, image_size=adapter.image_size)
                    lam_out["blink"] = {
                        "relative_depth": _eval_vqa_benchmark(adapter, blink_depth, interv),
                        "spatial_relation": _eval_vqa_benchmark(adapter, blink_spat, interv),
                    }
                except Exception:
                    pass
            # Compute Constancy Tax ratio against baseline
            if lam == 1.0 and "ponzo" in baseline["families"]:
                lam_out["constancy_tax_ponzo"] = constancy_tax_ratio(
                    baseline["families"]["ponzo"]["fit"]["mu_pse"],
                    lam_out["families"]["ponzo"]["fit"]["mu_pse"],
                    h1_res["constancy_base"]["conflict_acc_3d"],
                    lam_out["constancy_3d"]["conflict_acc_3d"],
                )
                lam_out["constancy_tax_corridor"] = constancy_tax_ratio(
                    baseline["families"]["corridor"]["fit"]["mu_pse"],
                    lam_out["families"]["corridor"]["fit"]["mu_pse"],
                    h1_res["constancy_base"]["conflict_acc_3d"],
                    lam_out["constancy_3d"]["conflict_acc_3d"],
                )
            h1_res[lkey] = lam_out
            _save_json(h1_file, h1_res)
            print(
                f"  [H1 {lkey}] ponzo={lam_out['families']['ponzo']['fit']['mu_pse']:+.4f} "
                f"corridor={lam_out['families']['corridor']['fit']['mu_pse']:+.4f} "
                f"ebbinghaus={lam_out['families']['ebbinghaus']['fit']['mu_pse']:+.4f} "
                f"blank_beta={lam_out['families']['blank']['fit']['beta']:.2f} "
                f"const3d={lam_out['constancy_3d']['conflict_acc_3d']:.3f}",
                flush=True,
            )

        # Control C2 (Random orthogonal null) & Control C3 (U_pos ablation)
        if "control_c3_upos" not in h1_res and _time_left() >= 150:
            bases_pos = _make_bases("U_pos")
            interv_pos = {"type": "h1_clamp", "layer_bases": bases_pos, "lam": 1.0, "edit_arm": "targets"}
            c3_out: Dict[str, Any] = {
                "ponzo": _eval_psychometric_family(adapter, "ponzo", 40.0, log_ratios, interv_pos, False, n_boot),
                "corridor": _eval_psychometric_family(adapter, "corridor", 3.0, log_ratios, interv_pos, False, n_boot),
                "constancy_3d": _eval_constancy_3d(adapter, constancy_suite, interv_pos),
            }
            h1_res["control_c3_upos"] = c3_out
            _save_json(h1_file, h1_res)

        n_rand_seeds = 3 if args.stage == "stage0" else 10
        rand_nulls = h1_res.get("control_c2_random_nulls", [])
        for rs in range(len(rand_nulls), n_rand_seeds):
            if _time_left() < 120:
                break
            bases_r = _make_bases("U_rand", rand_seed_idx=rs)
            interv_r = {"type": "h1_clamp", "layer_bases": bases_r, "lam": 1.0, "edit_arm": "targets"}
            r_entry = {
                "seed_idx": rs,
                "ponzo_mu": _eval_psychometric_family(adapter, "ponzo", 40.0, log_ratios, interv_r, False, 200)["fit"]["mu_pse"],
                "corridor_mu": _eval_psychometric_family(adapter, "corridor", 3.0, log_ratios, interv_r, False, 200)["fit"]["mu_pse"],
                "constancy_acc_3d": _eval_constancy_3d(adapter, constancy_suite, interv_r)["conflict_acc_3d"],
            }
            rand_nulls.append(r_entry)
            h1_res["control_c2_random_nulls"] = rand_nulls
            _save_json(h1_file, h1_res)

    # 4. H2 Attention-Hull Edge Masking (LLM-only, ViT-only, ViT+LLM, Background Control C6, Raster Stratification)
    h2_file = out_dir / f"h2_attention_hull_{args.stage}.json"
    h2_res = _load_json(h2_file) if args.resume else {}
    if h2_res is None:
        h2_res = {}

    if _time_left() >= 150:
        h2_arms = [
            ("llm_inducer", {"type": "h2_llm", "mask_mode": "inducer", "block_answer_from_inducer": False}),
            ("llm_bg_control", {"type": "h2_llm", "mask_mode": "background_control", "block_answer_from_inducer": False}),
            ("vit_inducer", {"type": "h2_vit", "mask_mode": "inducer"}),
            ("vit_bg_control", {"type": "h2_vit", "mask_mode": "background_control"}),
            ("both_inducer", {"type": "h2_both", "mask_mode": "inducer", "block_answer_from_inducer": False}),
        ]
        if args.stage == "core":
            h2_arms.append(("llm_inducer_plus_ans", {"type": "h2_llm", "mask_mode": "inducer", "block_answer_from_inducer": True}))

        h2_fams = [("ponzo", 40.0), ("corridor", 3.0), ("muller_lyer", 45.0), ("ebbinghaus", 2.6)]
        # Match constancy_base sample count exactly (n=32 stage0, n=48 core) so deltas never mix denominators
        constancy_suite = build_constancy_3d_suite(
            n_conflict=32 if args.stage == "stage0" else 48,
            n_congruent=16 if args.stage == "stage0" else 24,
            size=adapter.image_size,
        )

        for arm_name, interv in h2_arms:
            if arm_name in h2_res:
                continue
            if _time_left() < 120:
                print(f"[runner] Wall-clock guard hit before H2 {arm_name}.", flush=True)
                break
            arm_out: Dict[str, Any] = {"families": {}, "raster_stratified": {}}
            for fam, strength in h2_fams:
                res_fam = _eval_psychometric_family(adapter, fam, strength, log_ratios, interv, False, n_boot)
                arm_out["families"][fam] = res_fam
                if fam in baseline["families"]:
                    arm_out["raster_stratified"][fam] = stratify_h2_by_raster_orientation(
                        baseline["families"][fam]["records"], res_fam["records"]
                    )
            arm_out["constancy_3d"] = _eval_constancy_3d(adapter, constancy_suite, interv)
            h2_res[arm_name] = arm_out
            _save_json(h2_file, h2_res)
            print(
                f"  [H2 {arm_name}] ponzo={arm_out['families']['ponzo']['fit']['mu_pse']:+.4f} "
                f"corridor={arm_out['families']['corridor']['fit']['mu_pse']:+.4f} "
                f"ml={arm_out['families']['muller_lyer']['fit']['mu_pse']:+.4f} "
                f"ebbinghaus={arm_out['families']['ebbinghaus']['fit']['mu_pse']:+.4f} "
                f"const3d={arm_out['constancy_3d']['conflict_acc_3d']:.3f}",
                flush=True,
            )

    # 5. Attention-Hull diagnostic map (optional small batch in core/deepdive)
    if args.stage in ("core", "deepdive") and _time_left() >= 90:
        hull_file = out_dir / "attention_hull_diagnostics.json"
        if not (args.resume and hull_file.is_file()):
            diag_out: Dict[str, Any] = {}
            for fam, strength in (("ponzo", 40.0), ("corridor", 3.0), ("muller_lyer", 45.0), ("ebbinghaus", 2.6)):
                items = build_psychometric_suite(
                    family=fam, strength=strength, log_ratios=(0.0,), orientations=ORIENTATIONS_DEG,
                    color_orders=("RB",), size=adapter.image_size,
                )
                imgs = [it.image for it in items]
                qs = [build_prompt(fam, "Red", "Blue") for _ in items]
                parts = [adapter.mapper.partition_llm_tokens(it.mask_A, it.mask_B, it.mask_inducer) for it in items]
                diag_out[fam] = adapter.measure_attention_hull_diagnostics(imgs, qs, parts)
            _save_json(hull_file, diag_out)

    # Write deterministic SHA-256 manifest for this model's results
    manifest_path = Path(args.results_dir) / "manifests" / f"{args.model_key}_manifest.json"
    write_sha256_manifest(
        results_dir=out_dir,
        manifest_path=manifest_path,
        metadata={
            "model_key": args.model_key,
            "hf_id": mcfg["hf_id"],
            "verified_sha": mcfg.get("verified_sha"),
            "stage": args.stage,
            "wall_seconds": round(time.monotonic() - t0, 2),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"[runner] Completed {args.model_key} ({args.stage}) in {time.monotonic() - t0:.1f}s. Manifest saved.", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CONSTANCY-TAX v1.1 resumable Colab runner.")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--stage", choices=["stage0", "core", "deepdive"], default="stage0")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--max-wall-sec", type=float, default=2400.0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    return run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
