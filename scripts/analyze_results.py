#!/usr/bin/env python3
"""Analysis, Pre-Registered Kill Criteria (K1-K5), and Paper Table Generator for CONSTANCY-TAX v1.1.

Reads all model subdirectories under `results/` (ignoring `manifests/`), verifies SHA-256
manifests when present, computes exact summary statistics across all experimental phases,
evaluates pre-registered Stage-0 Gates (G0-1..G0-3) and Full-Study Kill Criteria (K1-K5),
classifies each model and the cross-family synthesis into H1 vs. H2 vs. H3, and emits:
  1. `results/analysis_summary.json` (structured, machine-readable results; `null` for missing data)
  2. Crisp Markdown tables ready for the CONSTANCY-TAX manuscript (stdout + optional `--markdown-out`)

Zero fabricated values: missing files or unexecuted stages are explicitly reported as `null` /
`[PENDING_COLAB_RESULTS]`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

# Allow importing package helpers cleanly regardless of working directory / PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from constancy_tax.interventions import stratify_h2_by_raster_orientation
    from constancy_tax.manifests import verify_sha256_manifest
    from constancy_tax.psychometrics import constancy_tax_ratio
except Exception:  # pragma: no cover - graceful standalone fallback
    stratify_h2_by_raster_orientation = None
    verify_sha256_manifest = None
    constancy_tax_ratio = None


STAGE_PRIORITY: Tuple[str, ...] = ("core", "deepdive", "stage0")
ILLUSION_FAMILIES_4: Tuple[str, ...] = ("ponzo", "corridor", "muller_lyer", "ebbinghaus")
PERSPECTIVE_FAMILIES: Tuple[str, ...] = ("ponzo", "corridor")
H1_LAMBDAS: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
H2_ARMS: Tuple[str, ...] = (
    "llm_inducer",
    "llm_bg_control",
    "vit_inducer",
    "vit_bg_control",
    "both_inducer",
    "llm_inducer_plus_ans",
)
ORIENTATIONS: Tuple[str, ...] = ("0", "90", "180", "270")

# Canonical VLM family mapping for K5 cross-family generality (4 families, non-Qwen Pixtral required).
MODEL_FAMILY_MAP: Dict[str, str] = {
    "qwen25_vl_3b": "qwen_vl",
    "qwen25_vl_7b": "qwen_vl",
    "qwen25_vl_32b": "qwen_vl",
    "qwen3_vl_8b": "qwen_vl",
    "internvl3_8b": "internvl3",
    "llava_ov_7b": "llava_onevision",
    "pixtral_12b": "pixtral",
}


def _infer_vlm_family(model_key: str, hf_id: Optional[str] = None) -> str:
    key_l = model_key.lower()
    if key_l in MODEL_FAMILY_MAP:
        return MODEL_FAMILY_MAP[key_l]
    probe = f"{key_l} {(hf_id or '').lower()}"
    if "pixtral" in probe or "mistral" in probe:
        return "pixtral"
    if "internvl" in probe:
        return "internvl3"
    if "llava" in probe:
        return "llava_onevision"
    if "qwen" in probe:
        return "qwen_vl"
    return "unknown"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _select_stage_file(
    model_dir: Path,
    prefix: str,
    stage_priority: Sequence[str] = STAGE_PRIORITY,
) -> Tuple[Optional[Path], Optional[str]]:
    """Select highest-priority existing `<prefix>_<stage>.json` (or any matching glob fallback)."""
    for st in stage_priority:
        cand = model_dir / f"{prefix}_{st}.json"
        if cand.is_file():
            return cand, st
    matches = sorted(model_dir.glob(f"{prefix}_*.json"))
    if matches:
        p = matches[-1]
        st = p.stem[len(prefix) + 1 :]
        return p, st
    return None, None


def _compute_constancy_tax_ratio(
    mu_base: float,
    mu_ablated: float,
    acc_3d_base: float,
    acc_3d_ablated: float,
) -> Dict[str, Optional[float]]:
    if constancy_tax_ratio is not None:
        return constancy_tax_ratio(mu_base, mu_ablated, acc_3d_base, acc_3d_ablated)
    frac_illusion_drop = (
        abs(mu_base - mu_ablated) / max(abs(mu_base), 1e-6) if abs(mu_base) >= 1e-4 else None
    )
    above_chance = acc_3d_base - 0.5
    frac_constancy_drop = (
        (acc_3d_base - acc_3d_ablated) / above_chance if above_chance > 0.02 else None
    )
    t_const = (
        frac_illusion_drop / frac_constancy_drop
        if (
            frac_illusion_drop is not None
            and frac_constancy_drop is not None
            and abs(frac_constancy_drop) > 1e-4
        )
        else None
    )
    return {
        "frac_illusion_drop": frac_illusion_drop,
        "frac_constancy_drop": frac_constancy_drop,
        "t_const": t_const,
    }


def _safe_frac_reduction(mu_base: Optional[float], mu_after: Optional[float]) -> Optional[float]:
    if mu_base is None or mu_after is None or abs(mu_base) < 1e-4:
        return None
    return float((abs(mu_base) - abs(mu_after)) / abs(mu_base))


def _safe_abs_shift_frac(mu_base: Optional[float], mu_after: Optional[float]) -> Optional[float]:
    if mu_base is None or mu_after is None or abs(mu_base) < 1e-4:
        return None
    return float(abs(mu_base - mu_after) / abs(mu_base))


def _orientation_consistency(fit: Mapping[str, Any]) -> Dict[str, Any]:
    mu = float(fit["mu_pse"])
    ci = fit.get("mu_ci95", [float("nan"), float("nan")])
    ci_excludes_zero = bool((ci[0] > 0.0) or (ci[1] < 0.0))
    per_ori = fit.get("per_orientation", {})
    dom_sign = 1 if mu >= 0.0 else -1
    ori_mus: Dict[str, float] = {}
    n_consistent = 0
    for ori in ORIENTATIONS:
        if ori in per_ori and "mu_pse" in per_ori[ori]:
            m_o = float(per_ori[ori]["mu_pse"])
            ori_mus[ori] = m_o
            s_o = 1 if m_o >= 0.0 else -1
            if s_o == dom_sign:
                n_consistent += 1
    return {
        "mu_pse": mu,
        "pse_ratio": float(fit.get("pse_ratio", math.exp(mu))),
        "beta": float(fit["beta"]),
        "r2": float(fit["r2"]),
        "mu_ci95": [float(ci[0]), float(ci[1])],
        "beta_ci95": [float(fit["beta_ci95"][0]), float(fit["beta_ci95"][1])]
        if "beta_ci95" in fit
        else None,
        "ci_excludes_zero": ci_excludes_zero,
        "n_orientations_present": len(ori_mus),
        "n_orientations_sign_consistent": n_consistent,
        "per_orientation_mu": ori_mus,
    }


def _parse_phantom_key(key: str) -> Optional[Tuple[str, bool, float]]:
    """Parse runner.py phantom_depth keys like 'ponzo_40.0', 'muller_lyer_det_45.0', 'blank_0.0'."""
    parts = key.split("_")
    if len(parts) < 2:
        return None
    try:
        strength = round(float(parts[-1]), 3)
    except ValueError:
        return None
    prefix_parts = parts[:-1]
    detached = False
    if prefix_parts and prefix_parts[-1] == "det":
        detached = True
        prefix_parts = prefix_parts[:-1]
    fam = "_".join(prefix_parts)
    return (fam, detached, strength)


def _match_phantom_and_baseline(
    baseline: Optional[Mapping[str, Any]],
    phantom_doc: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Align (family, detached, strength) across phantom_depth.json and baseline_*.json and compute Spearman rho."""
    if not baseline or not phantom_doc:
        return {
            "n_matched": 0,
            "spearman_rho": None,
            "spearman_p": None,
            "matched_points": [],
        }

    p_map = phantom_doc.get("phantom_depth", {})
    parsed_phantom: Dict[Tuple[str, bool, float], Tuple[str, Mapping[str, Any]]] = {}
    for p_key, p_val in p_map.items():
        parsed = _parse_phantom_key(p_key)
        if parsed is not None:
            parsed_phantom[parsed] = (p_key, p_val)

    matched_points: List[Dict[str, Any]] = []
    fams = baseline.get("families", {})
    for b_key, b_val in sorted(fams.items()):
        fam = str(b_val.get("family", b_key))
        strength = round(float(b_val.get("strength", 0.0)), 3)
        detached = bool(b_val.get("detached", False))
        sig = (fam, detached, strength)
        if sig not in parsed_phantom:
            continue
        p_key, p_val = parsed_phantom[sig]
        mu_pse = float(b_val["fit"]["mu_pse"])
        dz = float(p_val["mean_phantom_dz"])
        matched_points.append(
            {
                "baseline_key": b_key,
                "phantom_key": p_key,
                "family": fam,
                "strength": strength,
                "detached": detached,
                "phantom_dz": dz,
                "phantom_dz_std": float(p_val.get("std_phantom_dz", 0.0)),
                "mu_pse": mu_pse,
                "neg_mu_pse": -mu_pse,
            }
        )

    rho_val: Optional[float] = None
    p_val_s: Optional[float] = None
    if len(matched_points) >= 3:
        xs = np.array([pt["phantom_dz"] for pt in matched_points], dtype=np.float64)
        ys = np.array([pt["neg_mu_pse"] for pt in matched_points], dtype=np.float64)
        if np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
            res = stats.spearmanr(xs, ys)
            rho_val = float(res.statistic) if not math.isnan(float(res.statistic)) else None
            p_val_s = float(res.pvalue) if not math.isnan(float(res.pvalue)) else None

    return {
        "peak_layer": phantom_doc.get("peak_layer"),
        "n_matched": len(matched_points),
        "spearman_rho": rho_val,
        "spearman_p": p_val_s,
        "matched_points": matched_points,
    }


def _compute_zscore_vs_null(observed: float, null_samples: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray(list(null_samples), dtype=np.float64)
    if arr.size == 0:
        return {"n_seeds": 0, "null_mean": None, "null_std": None, "z_score": None, "p_one_sided": None}
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size >= 2 else float(np.std(arr))
    if std_v > 1e-9:
        z = float((observed - mean_v) / std_v)
        p_one = float(stats.norm.sf(z))
    else:
        z = None
        p_one = None
    return {
        "n_seeds": int(arr.size),
        "null_mean": mean_v,
        "null_std": std_v,
        "z_score": z,
        "p_one_sided": p_one,
    }


def _analyze_h1(
    baseline: Optional[Mapping[str, Any]],
    h1_doc: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not h1_doc:
        return {"available": False}

    base_fams = (baseline or {}).get("families", {})
    base_blank_beta = (
        float(base_fams["blank"]["fit"]["beta"]) if "blank" in base_fams and "fit" in base_fams["blank"] else None
    )
    const_base = h1_doc.get("constancy_base")
    acc_3d_base = float(const_base["conflict_acc_3d"]) if const_base and "conflict_acc_3d" in const_base else None
    acc_2d_base = float(const_base["conflict_acc_2d"]) if const_base and "conflict_acc_2d" in const_base else None

    blink_base = h1_doc.get("blink_base", {})
    blink_depth_base = (
        float(blink_base["relative_depth"]["accuracy"])
        if isinstance(blink_base, dict) and "relative_depth" in blink_base
        else None
    )
    blink_spat_base = (
        float(blink_base["spatial_relation"]["accuracy"])
        if isinstance(blink_base, dict) and "spatial_relation" in blink_base
        else None
    )

    by_lambda: Dict[str, Any] = {}
    k3_ratios: Dict[str, Optional[float]] = {}

    for lam in H1_LAMBDAS:
        lkey = f"lam_{lam:.1f}"
        if lkey not in h1_doc:
            continue
        entry = h1_doc[lkey]
        f_out: Dict[str, Any] = {}
        for fam, fdata in entry.get("families", {}).items():
            fit = fdata.get("fit", {})
            mu_l = float(fit["mu_pse"])
            beta_l = float(fit["beta"])
            mu_b = float(base_fams[fam]["fit"]["mu_pse"]) if fam in base_fams else None
            beta_b = float(base_fams[fam]["fit"]["beta"]) if fam in base_fams else None
            f_out[fam] = {
                "mu_pse": mu_l,
                "mu_ci95": fit.get("mu_ci95"),
                "beta": beta_l,
                "r2": float(fit["r2"]),
                "delta_mu": float(mu_l - mu_b) if mu_b is not None else None,
                "frac_abs_reduction": _safe_frac_reduction(mu_b, mu_l),
                "frac_shift_magnitude": _safe_abs_shift_frac(mu_b, mu_l),
                "sign_inverted": bool(mu_b is not None and abs(mu_b) >= 1e-4 and (mu_b * mu_l < 0.0)),
                "beta_ratio": float(beta_l / beta_b) if (beta_b is not None and beta_b > 1e-8) else None,
            }

        if "blank" in f_out and base_blank_beta and base_blank_beta > 1e-8:
            k3_ratios[lkey] = float(f_out["blank"]["beta"] / base_blank_beta)
        else:
            k3_ratios[lkey] = None

        c3d = entry.get("constancy_3d", {})
        acc_3d_l = float(c3d["conflict_acc_3d"]) if "conflict_acc_3d" in c3d else None
        acc_2d_l = float(c3d["conflict_acc_2d"]) if "conflict_acc_2d" in c3d else None
        const_3d_drop_pp = (
            float((acc_3d_base - acc_3d_l) * 100.0)
            if (acc_3d_base is not None and acc_3d_l is not None)
            else None
        )
        const_2d_delta_pp = (
            float((acc_2d_l - acc_2d_base) * 100.0)
            if (acc_2d_base is not None and acc_2d_l is not None)
            else None
        )

        # Blink drop at this lambda (typically lambda=1.0)
        blink_l = entry.get("blink", {})
        blink_depth_l = (
            float(blink_l["relative_depth"]["accuracy"])
            if isinstance(blink_l, dict) and "relative_depth" in blink_l
            else None
        )
        blink_spat_l = (
            float(blink_l["spatial_relation"]["accuracy"])
            if isinstance(blink_l, dict) and "spatial_relation" in blink_l
            else None
        )
        blink_depth_drop_pp = (
            float((blink_depth_base - blink_depth_l) * 100.0)
            if (blink_depth_base is not None and blink_depth_l is not None)
            else None
        )
        blink_spat_drop_pp = (
            float((blink_spat_base - blink_spat_l) * 100.0)
            if (blink_spat_base is not None and blink_spat_l is not None)
            else None
        )

        # Constancy Tax Ratios (Ponzo & Corridor)
        t_const_map: Dict[str, Any] = {}
        for pfam in PERSPECTIVE_FAMILIES:
            pre_key = f"constancy_tax_{pfam}"
            if pre_key in entry and isinstance(entry[pre_key], dict):
                t_const_map[pfam] = entry[pre_key]
            elif (
                pfam in base_fams
                and pfam in f_out
                and acc_3d_base is not None
                and acc_3d_l is not None
            ):
                t_const_map[pfam] = _compute_constancy_tax_ratio(
                    float(base_fams[pfam]["fit"]["mu_pse"]),
                    float(f_out[pfam]["mu_pse"]),
                    acc_3d_base,
                    acc_3d_l,
                )

        by_lambda[lkey] = {
            "lam": lam,
            "families": f_out,
            "blank_beta_ratio": k3_ratios[lkey],
            "constancy_3d": {
                "conflict_acc_3d": acc_3d_l,
                "conflict_acc_2d": acc_2d_l,
                "drop_3d_pp": const_3d_drop_pp,
                "delta_2d_pp": const_2d_delta_pp,
            },
            "blink": {
                "relative_depth_acc": blink_depth_l,
                "relative_depth_drop_pp": blink_depth_drop_pp,
                "spatial_relation_acc": blink_spat_l,
                "spatial_relation_drop_pp": blink_spat_drop_pp,
            },
            "constancy_tax": t_const_map,
        }

    # Control C2: 10-seed random orthogonal null comparison against H1 lambda=1.0
    c2_entries = h1_doc.get("control_c2_random_nulls", [])
    c2_summary: Dict[str, Any] = {"n_seeds": len(c2_entries)}
    lam1 = by_lambda.get("lam_1.0")
    if c2_entries and lam1:
        for pfam in PERSPECTIVE_FAMILIES:
            mu_b = float(base_fams[pfam]["fit"]["mu_pse"]) if pfam in base_fams else None
            mu_h1 = lam1["families"].get(pfam, {}).get("mu_pse")
            if mu_b is None or mu_h1 is None:
                continue
            obs_shift = abs(mu_b - mu_h1)
            obs_red = abs(mu_b) - abs(mu_h1)
            null_shifts = [abs(mu_b - float(r[f"{pfam}_mu"])) for r in c2_entries if f"{pfam}_mu" in r]
            null_reds = [abs(mu_b) - abs(float(r[f"{pfam}_mu"])) for r in c2_entries if f"{pfam}_mu" in r]
            c2_summary[pfam] = {
                "h1_abs_shift": float(obs_shift),
                "h1_abs_reduction": float(obs_red),
                "shift_vs_null": _compute_zscore_vs_null(obs_shift, null_shifts),
                "reduction_vs_null": _compute_zscore_vs_null(obs_red, null_reds),
            }
        if acc_3d_base is not None and lam1["constancy_3d"]["conflict_acc_3d"] is not None:
            obs_c_drop = acc_3d_base - lam1["constancy_3d"]["conflict_acc_3d"]
            null_c_drops = [
                acc_3d_base - float(r["constancy_acc_3d"])
                for r in c2_entries
                if "constancy_acc_3d" in r
            ]
            c2_summary["constancy_3d_drop"] = {
                "h1_drop": float(obs_c_drop),
                "vs_null": _compute_zscore_vs_null(obs_c_drop, null_c_drops),
            }

    # Control C3: U_pos ablation comparison
    c3_raw = h1_doc.get("control_c3_upos")
    c3_summary: Dict[str, Any] = {"available": bool(c3_raw)}
    if isinstance(c3_raw, dict):
        for pfam in PERSPECTIVE_FAMILIES:
            if pfam in c3_raw and "fit" in c3_raw[pfam]:
                mu_pos = float(c3_raw[pfam]["fit"]["mu_pse"])
                mu_b = float(base_fams[pfam]["fit"]["mu_pse"]) if pfam in base_fams else None
                c3_summary[pfam] = {
                    "mu_pse": mu_pos,
                    "frac_abs_reduction": _safe_frac_reduction(mu_b, mu_pos),
                    "delta_mu": float(mu_pos - mu_b) if mu_b is not None else None,
                }
        if "constancy_3d" in c3_raw and acc_3d_base is not None:
            acc_pos = float(c3_raw["constancy_3d"]["conflict_acc_3d"])
            c3_summary["constancy_3d_acc"] = acc_pos
            c3_summary["constancy_3d_drop_pp"] = float((acc_3d_base - acc_pos) * 100.0)

    return {
        "available": True,
        "constancy_base": const_base,
        "blink_base": blink_base,
        "hallusion_base": h1_doc.get("hallusion_base"),
        "by_lambda": by_lambda,
        "k3_blank_beta_ratios": k3_ratios,
        "control_c2_random_null": c2_summary,
        "control_c3_upos": c3_summary,
    }


def _analyze_h2(
    baseline: Optional[Mapping[str, Any]],
    h2_doc: Optional[Mapping[str, Any]],
    constancy_base: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if not h2_doc:
        return {"available": False}

    base_fams = (baseline or {}).get("families", {})
    acc_3d_base = (
        float(constancy_base["conflict_acc_3d"])
        if constancy_base and "conflict_acc_3d" in constancy_base
        else None
    )

    arms_out: Dict[str, Any] = {}
    for arm_name in H2_ARMS:
        if arm_name not in h2_doc:
            continue
        arm_raw = h2_doc[arm_name]
        f_out: Dict[str, Any] = {}
        raster_out: Dict[str, Any] = {}
        for fam, fdata in arm_raw.get("families", {}).items():
            fit = fdata.get("fit", {})
            mu_a = float(fit["mu_pse"])
            mu_b = float(base_fams[fam]["fit"]["mu_pse"]) if fam in base_fams else None
            f_out[fam] = {
                "mu_pse": mu_a,
                "mu_ci95": fit.get("mu_ci95"),
                "beta": float(fit["beta"]),
                "r2": float(fit["r2"]),
                "delta_mu": float(mu_a - mu_b) if mu_b is not None else None,
                "frac_abs_reduction": _safe_frac_reduction(mu_b, mu_a),
            }
            # Explicit raster-orientation stratification phi in {0, 90, 180, 270}
            rs_cached = arm_raw.get("raster_stratified", {}).get(fam)
            if isinstance(rs_cached, dict) and rs_cached:
                rs = dict(rs_cached)
            elif (
                stratify_h2_by_raster_orientation is not None
                and fam in base_fams
                and "records" in base_fams[fam]
                and "records" in fdata
            ):
                rs = stratify_h2_by_raster_orientation(base_fams[fam]["records"], fdata["records"])
            else:
                rs = {}
            if rs:
                r0 = rs.get("0", {}).get("frac_reduction")
                r180 = rs.get("180", {}).get("frac_reduction")
                asym_180_minus_0 = (
                    float(r180 - r0) if (r0 is not None and r180 is not None) else None
                )
                raster_out[fam] = {
                    "per_orientation": rs,
                    "asymmetry_180_minus_0_frac_red": asym_180_minus_0,
                }

        c3d = arm_raw.get("constancy_3d", {})
        acc_3d_a = float(c3d["conflict_acc_3d"]) if "conflict_acc_3d" in c3d else None
        arms_out[arm_name] = {
            "families": f_out,
            "raster_stratified": raster_out,
            "constancy_3d": {
                "conflict_acc_3d": acc_3d_a,
                "drop_3d_pp": float((acc_3d_base - acc_3d_a) * 100.0)
                if (acc_3d_base is not None and acc_3d_a is not None)
                else None,
            },
        }

    # Compute net reduction over matched-sparsity background control (Control C6)
    def _net_vs_bg(ind_arm: str, bg_arm: str) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        if ind_arm not in arms_out:
            return out
        for fam in ILLUSION_FAMILIES_4:
            r_ind = arms_out[ind_arm]["families"].get(fam, {}).get("frac_abs_reduction")
            r_bg = (
                arms_out[bg_arm]["families"].get(fam, {}).get("frac_abs_reduction")
                if bg_arm in arms_out
                else None
            )
            if r_ind is not None and r_bg is not None:
                out[fam] = float(r_ind - r_bg)
            else:
                out[fam] = None
        return out

    net_controls: Dict[str, Dict[str, Optional[float]]] = {
        "llm_net_over_c6": _net_vs_bg("llm_inducer", "llm_bg_control"),
        "vit_net_over_c6": _net_vs_bg("vit_inducer", "vit_bg_control"),
    }
    # For both_inducer, conservatively subtract max(llm_bg_control, vit_bg_control) if available
    if "both_inducer" in arms_out:
        both_net: Dict[str, Optional[float]] = {}
        for fam in ILLUSION_FAMILIES_4:
            r_both = arms_out["both_inducer"]["families"].get(fam, {}).get("frac_abs_reduction")
            bg_vals = [
                arms_out[b]["families"].get(fam, {}).get("frac_abs_reduction")
                for b in ("llm_bg_control", "vit_bg_control")
                if b in arms_out
            ]
            bg_clean = [v for v in bg_vals if v is not None]
            if r_both is not None and bg_clean:
                both_net[fam] = float(r_both - max(bg_clean))
            else:
                both_net[fam] = None
        net_controls["both_net_over_max_c6"] = both_net

    return {
        "available": True,
        "arms": arms_out,
        "net_over_c6": net_controls,
    }


def _evaluate_model_kill_criteria(
    baseline_summary: Dict[str, Any],
    subspace_summary: Dict[str, Any],
    phantom_summary: Dict[str, Any],
    h1_summary: Dict[str, Any],
    h2_summary: Dict[str, Any],
    stage0_gates: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute automated binary verdicts for K1-K4 and H1 vs. H2 vs. H3 classification per model."""
    # Check Stage-0 negative-result pivot condition first: beta_0 >= 4.0 yet all |mu_PSE| < 0.03
    blank_info = baseline_summary.get("families", {}).get("blank")
    all_ill_mus = [
        abs(baseline_summary["families"][f]["mu_pse"])
        for f in ILLUSION_FAMILIES_4
        if f in baseline_summary.get("families", {})
    ]
    stage0_negative_pivot = bool(
        blank_info is not None
        and blank_info.get("beta", 0.0) >= 4.0
        and len(all_ill_mus) == len(ILLUSION_FAMILIES_4)
        and all(m < 0.03 for m in all_ill_mus)
    )

    # K3: Blank Acuity Preservation (beta_0(lambda) / beta_0(0) >= 0.85 for lambda in {1.0, 2.0})
    k3_ratios = h1_summary.get("k3_blank_beta_ratios", {}) if h1_summary.get("available") else {}
    k3_checked = [k3_ratios.get(k) for k in ("lam_1.0", "lam_2.0") if k3_ratios.get(k) is not None]
    k3_min_ratio = float(min(k3_checked)) if k3_checked else None
    k3_pass: Optional[bool] = (k3_min_ratio >= 0.85) if k3_min_ratio is not None else None

    # K1: Falsifies H1
    k1_kills_h1: Optional[bool] = None
    k1_details: Dict[str, Any] = {}
    if h1_summary.get("available") and "lam_1.0" in h1_summary.get("by_lambda", {}):
        l1 = h1_summary["by_lambda"]["lam_1.0"]
        l2 = h1_summary["by_lambda"].get("lam_2.0", {})
        blink_drop_pp = l1["blink"].get("relative_depth_drop_pp")
        const_drop_pp = l1["constancy_3d"].get("drop_3d_pp")

        persp_reds = [
            l1["families"][f]["frac_abs_reduction"]
            for f in PERSPECTIVE_FAMILIES
            if f in l1["families"] and l1["families"][f]["frac_abs_reduction"] is not None
        ]
        mean_persp_red = float(np.mean(persp_reds)) if persp_reds else None

        c2 = h1_summary.get("control_c2_random_null", {})
        c2_z_scores = [
            c2[f]["reduction_vs_null"]["z_score"]
            for f in PERSPECTIVE_FAMILIES
            if f in c2 and c2[f]["reduction_vs_null"]["z_score"] is not None
        ]
        max_c2_z = float(max(c2_z_scores)) if c2_z_scores else None

        l2_fams = l2.get("families", {}) if isinstance(l2, dict) else {}
        any_l2_sign_flip = any(
            bool(l2_fams.get(f, {}).get("sign_inverted", False)) for f in PERSPECTIVE_FAMILIES
        )

        depth_circuit_ablated = bool(
            (blink_drop_pp is not None and blink_drop_pp >= 15.0)
            and (const_drop_pp is not None and const_drop_pp >= 12.0)
        )
        illusion_unmoved = bool(
            (mean_persp_red is not None and mean_persp_red < 0.25)
            or (max_c2_z is not None and max_c2_z < 2.0)
        )
        if blink_drop_pp is not None and const_drop_pp is not None and mean_persp_red is not None:
            k1_kills_h1 = bool(depth_circuit_ablated and illusion_unmoved and (not any_l2_sign_flip))
        else:
            k1_kills_h1 = None

        k1_details = {
            "blink_depth_drop_pp": blink_drop_pp,
            "constancy_3d_drop_pp": const_drop_pp,
            "mean_perspective_frac_reduction": mean_persp_red,
            "max_c2_z_score": max_c2_z,
            "any_lam2_sign_inversion": any_l2_sign_flip,
            "depth_circuit_ablated": depth_circuit_ablated,
            "illusion_unmoved": illusion_unmoved,
        }

    # K2: Falsifies H2 (Attention-Hull reduces |mu_PSE| by < 20% over C6 across >= 3/4 illusion families)
    k2_kills_h2: Optional[bool] = None
    k2_details: Dict[str, Any] = {}
    if h2_summary.get("available"):
        net_c6 = h2_summary.get("net_over_c6", {})
        # Evaluate best H2 net reduction per family across (both, vit, llm)
        best_net_per_fam: Dict[str, Optional[float]] = {}
        for fam in ILLUSION_FAMILIES_4:
            cands = [
                net_c6.get(k, {}).get(fam)
                for k in ("both_net_over_max_c6", "vit_net_over_c6", "llm_net_over_c6")
            ]
            cands_valid = [v for v in cands if v is not None]
            best_net_per_fam[fam] = float(max(cands_valid)) if cands_valid else None
        valid_fams = [f for f, v in best_net_per_fam.items() if v is not None]
        if len(valid_fams) >= 3:
            n_below_20 = sum(1 for f in valid_fams if best_net_per_fam[f] < 0.20)
            n_ge_20 = sum(1 for f in valid_fams if best_net_per_fam[f] >= 0.20)
            k2_kills_h2 = bool(n_below_20 >= 3)
        else:
            n_below_20, n_ge_20 = 0, 0
        k2_details = {
            "best_net_over_c6_per_family": best_net_per_fam,
            "n_families_evaluated": len(valid_fams),
            "n_families_ge_20pct": n_ge_20,
            "n_families_below_20pct": n_below_20,
        }

    # K4: Double-Dissociation Specificity (U_perp shifts Ebbinghaus >= 80% as much as Ponzo/Corridor while Ebbinghaus phantom depth ~ 0)
    k4_kills_specificity: Optional[bool] = None
    k4_details: Dict[str, Any] = {}
    if h1_summary.get("available") and "lam_1.0" in h1_summary.get("by_lambda", {}):
        l1_fams = h1_summary["by_lambda"]["lam_1.0"]["families"]
        ebb_shift = l1_fams.get("ebbinghaus", {}).get("frac_shift_magnitude")
        persp_shifts = [
            l1_fams[f]["frac_shift_magnitude"]
            for f in PERSPECTIVE_FAMILIES
            if f in l1_fams and l1_fams[f]["frac_shift_magnitude"] is not None
        ]
        mean_persp_shift = float(np.mean(persp_shifts)) if persp_shifts else None

        # Compute Ebbinghaus phantom depth in units of cross-condition std sigma
        pts = phantom_summary.get("matched_points", [])
        all_dz = [pt["phantom_dz"] for pt in pts]
        dz_sigma = float(np.std(all_dz)) if len(all_dz) >= 2 else None
        ebb_dz_vals = [pt["phantom_dz"] for pt in pts if pt["family"] == "ebbinghaus"]
        ebb_dz = float(ebb_dz_vals[0]) if ebb_dz_vals else None
        ebb_near_zero_phantom = bool(
            ebb_dz is not None and dz_sigma is not None and dz_sigma > 1e-9 and abs(ebb_dz) < 0.15 * dz_sigma
        )

        ratio_ebb_to_persp = (
            float(ebb_shift / max(mean_persp_shift, 1e-6))
            if (ebb_shift is not None and mean_persp_shift is not None and mean_persp_shift > 1e-4)
            else None
        )
        if ratio_ebb_to_persp is not None:
            k4_kills_specificity = bool(ratio_ebb_to_persp >= 0.80 and ebb_near_zero_phantom)
        k4_details = {
            "ebbinghaus_frac_shift": ebb_shift,
            "mean_perspective_frac_shift": mean_persp_shift,
            "ebbinghaus_to_perspective_ratio": ratio_ebb_to_persp,
            "ebbinghaus_phantom_dz": ebb_dz,
            "phantom_dz_sigma": dz_sigma,
            "ebbinghaus_near_zero_phantom": ebb_near_zero_phantom,
        }

    # Automated H1 vs. H2 vs. H3 classification
    if stage0_negative_pivot:
        classification = "STAGE0_NEGATIVE_PIVOT"
    elif not h1_summary.get("available") and not h2_summary.get("available"):
        classification = "PENDING_DATA"
    elif k3_pass is False:
        classification = "INVALID_K3_ACUITY_COLLAPSE"
    else:
        persp_red = k1_details.get("mean_perspective_frac_reduction")
        const_drop = k1_details.get("constancy_3d_drop_pp")
        h1_positive_signal = bool(
            (k1_kills_h1 is False or k1_kills_h1 is None)
            and (k3_pass is True)
            and (k4_kills_specificity is not True)
            and (persp_red is not None and persp_red >= 0.25)
            and (const_drop is not None and const_drop >= 10.0)
        )
        best_net = k2_details.get("best_net_over_c6_per_family", {})
        ebb_h2_strong = (best_net.get("ebbinghaus") is not None and best_net["ebbinghaus"] >= 0.20)
        ml_h2_strong = (best_net.get("muller_lyer") is not None and best_net["muller_lyer"] >= 0.20)
        h2_broad_signal = bool(k2_kills_h2 is False)

        if h1_positive_signal and (ebb_h2_strong or ml_h2_strong):
            classification = "H3_DUAL_MECHANISM"
        elif h1_positive_signal and (k2_kills_h2 is True):
            classification = "H1_GREGORY_LAW"
        elif h2_broad_signal and (k1_kills_h1 is True):
            classification = "H2_ATTENTION_HULL"
        elif h1_positive_signal and not h2_summary.get("available"):
            classification = "H1_PRELIMINARY_PENDING_H2"
        elif h2_broad_signal and not h1_summary.get("available"):
            classification = "H2_PRELIMINARY_PENDING_H1"
        else:
            classification = "INCONCLUSIVE_MIXED"

    return {
        "stage0_all_pass": bool(stage0_gates.get("all_pass")) if isinstance(stage0_gates, dict) else None,
        "stage0_negative_pivot": stage0_negative_pivot,
        "K1_kills_H1": k1_kills_h1,
        "K1_details": k1_details,
        "K2_kills_H2": k2_kills_h2,
        "K2_details": k2_details,
        "K3_acuity_preserved": k3_pass,
        "K3_min_blank_beta_ratio": k3_min_ratio,
        "K4_kills_double_dissociation": k4_kills_specificity,
        "K4_details": k4_details,
        "hypothesis_classification": classification,
    }


def analyze_model_dir(
    results_root: Path,
    model_dir: Path,
    stage_priority: Sequence[str] = STAGE_PRIORITY,
) -> Dict[str, Any]:
    """Load and analyze all verified JSON outputs for a single model subdirectory."""
    model_key = model_dir.name

    # Verify SHA-256 manifest if present
    manifest_path = results_root / "manifests" / f"{model_key}_manifest.json"
    manifest_status: Dict[str, Any] = {"present": manifest_path.is_file(), "verified": None, "errors": []}
    if manifest_path.is_file() and verify_sha256_manifest is not None:
        ok, errs = verify_sha256_manifest(model_dir, manifest_path)
        manifest_status["verified"] = bool(ok)
        manifest_status["errors"] = errs

    base_path, base_stage = _select_stage_file(model_dir, "baseline", stage_priority)
    h1_path, h1_stage = _select_stage_file(model_dir, "h1_interventions", stage_priority)
    h2_path, h2_stage = _select_stage_file(model_dir, "h2_attention_hull", stage_priority)

    baseline = _load_json(base_path) if base_path else None
    subspace_doc = _load_json(model_dir / "depth_subspace_summary.json")
    phantom_doc = _load_json(model_dir / "phantom_depth.json")
    h1_doc = _load_json(h1_path) if h1_path else None
    h2_doc = _load_json(h2_path) if h2_path else None
    stage0_gates = _load_json(model_dir / "stage0_gates.json")
    hull_diag = _load_json(model_dir / "attention_hull_diagnostics.json")

    hf_id = (
        (baseline or {}).get("hf_id")
        or (subspace_doc or {}).get("model_hf_id")
        or None
    )
    vlm_family = _infer_vlm_family(model_key, hf_id)

    # 1. Baseline summary
    base_fams_summary: Dict[str, Any] = {}
    if baseline and "families" in baseline:
        for fam_k, fam_v in baseline["families"].items():
            if "fit" in fam_v:
                base_fams_summary[fam_k] = _orientation_consistency(fam_v["fit"])
    baseline_summary = {
        "available": baseline is not None,
        "stage": base_stage,
        "blind_control": (baseline or {}).get("blind_control"),
        "families": base_fams_summary,
    }

    # 2. Pure depth subspace U_perp summary
    subspace_summary: Dict[str, Any] = {"available": subspace_doc is not None}
    if subspace_doc:
        pk = subspace_doc.get("peak_layer")
        pk_layer_info = subspace_doc.get("layers", {}).get(str(pk), {})
        subspace_summary.update(
            {
                "n_nuisance": subspace_doc.get("n_nuisance"),
                "n_3d_total": subspace_doc.get("n_3d_total"),
                "da2k_meta": subspace_doc.get("da2k_meta"),
                "peak_layer": pk,
                "window_layers": subspace_doc.get("window_layers"),
                "peak_rank": pk_layer_info.get("rank"),
                "peak_val_auc": subspace_doc.get("peak_val_auc"),
                "peak_val_auc_u1": pk_layer_info.get("diagnostics", {}).get("val_auc_u1"),
                "peak_residual_pos_r2": subspace_doc.get("peak_residual_pos_r2"),
                "peak_residual_size_r2": subspace_doc.get("peak_residual_size_r2"),
                "ortho_nuis_fro_err": pk_layer_info.get("diagnostics", {}).get("ortho_nuis_fro_err"),
                "unembedding_audit": pk_layer_info.get("unembedding_audit"),
                "nuisance_diagnostics": pk_layer_info.get("nuisance_diagnostics"),
            }
        )

    # 3. Phantom depth <-> -mu_PSE Spearman correlation
    phantom_summary = _match_phantom_and_baseline(baseline, phantom_doc)

    # 4. H1 Cached-Target Affine Clamp
    h1_summary = _analyze_h1(baseline, h1_doc)
    h1_summary["stage"] = h1_stage

    # 5. H2 Attention-Hull Edge Masking + Raster Stratification
    h2_summary = _analyze_h2(
        baseline,
        h2_doc,
        constancy_base=h1_summary.get("constancy_base") if h1_summary.get("available") else None,
    )
    h2_summary["stage"] = h2_stage
    if hull_diag is not None:
        h2_summary["attention_hull_diagnostics_available"] = True

    # 6. Pre-registered Kill Criteria K1-K4 & H1/H2/H3 Verdict
    verdicts = _evaluate_model_kill_criteria(
        baseline_summary=baseline_summary,
        subspace_summary=subspace_summary,
        phantom_summary=phantom_summary,
        h1_summary=h1_summary,
        h2_summary=h2_summary,
        stage0_gates=stage0_gates,
    )

    return {
        "model_key": model_key,
        "hf_id": hf_id,
        "vlm_family": vlm_family,
        "manifest": manifest_status,
        "stage0_gates": stage0_gates,
        "baseline": baseline_summary,
        "subspace": subspace_summary,
        "phantom_depth_coupling": phantom_summary,
        "h1": h1_summary,
        "h2": h2_summary,
        "verdicts": verdicts,
    }


def _evaluate_cross_family(models: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute cross-family Spearman correlation, K5 generality, and global H1/H2/H3 verdict."""
    # Pooled phantom depth vs. -mu_PSE across all models & conditions
    all_dz: List[float] = []
    all_neg_mu: List[float] = []
    for m in models.values():
        for pt in m["phantom_depth_coupling"].get("matched_points", []):
            all_dz.append(pt["phantom_dz"])
            all_neg_mu.append(pt["neg_mu_pse"])

    pooled_rho: Optional[float] = None
    pooled_p: Optional[float] = None
    if len(all_dz) >= 4:
        xs = np.asarray(all_dz, dtype=np.float64)
        ys = np.asarray(all_neg_mu, dtype=np.float64)
        if np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
            res = stats.spearmanr(xs, ys)
            pooled_rho = float(res.statistic) if not math.isnan(float(res.statistic)) else None
            pooled_p = float(res.pvalue) if not math.isnan(float(res.pvalue)) else None

    # Group model verdicts by the 4 canonical VLM families for K5
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for m in models.values():
        by_family.setdefault(m["vlm_family"], []).append(m)

    family_classifications: Dict[str, List[str]] = {
        fam: [m["verdicts"]["hypothesis_classification"] for m in mlist]
        for fam, mlist in sorted(by_family.items())
    }

    def _family_supports(fam: str, target_labels: Sequence[str]) -> bool:
        return any(lbl in target_labels for lbl in family_classifications.get(fam, []))

    canonical_4 = ("qwen_vl", "internvl3", "llava_onevision", "pixtral")
    k5_by_hypothesis: Dict[str, Dict[str, Any]] = {}
    for hyp, labels in (
        ("H1_GREGORY_LAW", ("H1_GREGORY_LAW", "H3_DUAL_MECHANISM")),
        ("H2_ATTENTION_HULL", ("H2_ATTENTION_HULL", "H3_DUAL_MECHANISM")),
        ("H3_DUAL_MECHANISM", ("H3_DUAL_MECHANISM",)),
    ):
        supporting = [f for f in canonical_4 if _family_supports(f, labels)]
        includes_pixtral = "pixtral" in supporting
        k5_by_hypothesis[hyp] = {
            "supporting_families": supporting,
            "n_supporting_families": len(supporting),
            "includes_pixtral_non_qwen": includes_pixtral,
            "K5_vlm_general_pass": bool(len(supporting) >= 3 and includes_pixtral),
        }

    # Global K2 across VLM families: killed if >= 3/4 VLM families fail H2
    families_with_k2 = [
        fam for fam in canonical_4
        if any(m["verdicts"]["K2_kills_H2"] is not None for m in by_family.get(fam, []))
    ]
    families_k2_killed = [
        fam for fam in families_with_k2
        if all(m["verdicts"]["K2_kills_H2"] is True for m in by_family.get(fam, []) if m["verdicts"]["K2_kills_H2"] is not None)
    ]
    global_k2_kills_h2 = bool(len(families_k2_killed) >= 3) if len(families_with_k2) >= 3 else None

    # Determine overall cross-family synthesis verdict
    if not models:
        overall_verdict = "PENDING_COLAB_RESULTS"
    elif k5_by_hypothesis["H3_DUAL_MECHANISM"]["K5_vlm_general_pass"]:
        overall_verdict = "H3_DUAL_MECHANISM_VLM_GENERAL"
    elif k5_by_hypothesis["H1_GREGORY_LAW"]["K5_vlm_general_pass"] and global_k2_kills_h2 is True:
        overall_verdict = "H1_GREGORY_LAW_VLM_GENERAL"
    elif k5_by_hypothesis["H2_ATTENTION_HULL"]["K5_vlm_general_pass"] and not k5_by_hypothesis["H1_GREGORY_LAW"]["K5_vlm_general_pass"]:
        overall_verdict = "H2_ATTENTION_HULL_VLM_GENERAL"
    elif all(m["verdicts"]["stage0_negative_pivot"] for m in models.values()):
        overall_verdict = "STAGE0_NEGATIVE_PIVOT"
    else:
        overall_verdict = "PARTIAL_OR_ARCHITECTURE_SPECIFIC"

    return {
        "n_models_found": len(models),
        "families_present": sorted(by_family.keys()),
        "pooled_phantom_spearman": {
            "n_points": len(all_dz),
            "rho": pooled_rho,
            "p_value": pooled_p,
        },
        "family_classifications": family_classifications,
        "K2_cross_family_kills_H2": global_k2_kills_h2,
        "K5_generality": k5_by_hypothesis,
        "overall_verdict": overall_verdict,
    }


def _fmt(val: Optional[float], spec: str = ".3f", signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    fmt_spec = f"+{spec}" if signed else spec
    return format(val, fmt_spec)


def _fmt_ci(mu: Optional[float], ci: Optional[Sequence[float]]) -> str:
    if mu is None:
        return "—"
    if ci and len(ci) == 2 and not (math.isnan(ci[0]) or math.isnan(ci[1])):
        return f"{mu:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    return f"{mu:+.3f}"


def _fmt_bool(val: Optional[bool], true_label: str = "PASS", false_label: str = "FAIL") -> str:
    if val is None:
        return "—"
    return true_label if val else false_label


def render_markdown_tables(summary: Mapping[str, Any]) -> str:
    """Render publication-ready Markdown tables from the structured analysis summary."""
    models: Mapping[str, Dict[str, Any]] = summary.get("models", {})
    cross: Mapping[str, Any] = summary.get("cross_family", {})
    lines: List[str] = []

    lines.append("# CONSTANCY-TAX v1.1 — Automated Empirical Analysis Tables")
    lines.append("")
    lines.append(
        f"Generated UTC: `{summary.get('generated_at_utc')}` | "
        f"Models analyzed: `{cross.get('n_models_found', 0)}` | "
        f"Overall Verdict: **`{cross.get('overall_verdict', 'PENDING_COLAB_RESULTS')}`**"
    )
    lines.append("")

    if not models:
        lines.append("> **[PENDING_COLAB_RESULTS]** No model subdirectories found under `results/`.")
        lines.append("")
        return "\n".join(lines)

    # Table 1: Baseline Psychometrics, Blank Acuity & Stage-0 Gates
    lines.append("## Table 1: Blank-Canvas Acuity (G0-1 / C1) & Baseline 4-Orientation Psychometric PSE (G0-2)")
    lines.append("")
    lines.append(
        "| Model | Family | Blank $\\beta_0$ | Blank $R^2$ | $|\\mu_{\\text{ctrl}}|$ | Blind $|\\Delta\\ell|$ | "
        "Ponzo $\\mu_{\\text{PSE}}$ [95% CI] (Ori) | Corridor $\\mu_{\\text{PSE}}$ [95% CI] (Ori) | "
        "Müller-Lyer $\\mu_{\\text{PSE}}$ [95% CI] (Ori) | Ebbinghaus $\\mu_{\\text{PSE}}$ [95% CI] (Ori) | Stage-0 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|---|---|")
    for mk, m in sorted(models.items()):
        bf = m["baseline"].get("families", {})
        bl = bf.get("blank", {})
        blind = (m["baseline"].get("blind_control") or {}).get("abs_delta_logit_blind")

        def _fam_cell(fname: str) -> str:
            info = bf.get(fname)
            if not info:
                return "[PENDING]"
            ori_str = f"{info['n_orientations_sign_consistent']}/{info['n_orientations_present']}"
            return f"{_fmt_ci(info['mu_pse'], info.get('mu_ci95'))} ({ori_str})"

        s0 = _fmt_bool(m["verdicts"].get("stage0_all_pass"), "PASS", "FAIL")
        lines.append(
            f"| `{mk}` | `{m['vlm_family']}` | {_fmt(bl.get('beta'), '.2f')} | {_fmt(bl.get('r2'), '.3f')} | "
            f"{_fmt(abs(bl['mu_pse']) if 'mu_pse' in bl else None, '.3f')} | {_fmt(blind, '.4f')} | "
            f"{_fam_cell('ponzo')} | {_fam_cell('corridor')} | {_fam_cell('muller_lyer')} | {_fam_cell('ebbinghaus')} | {s0} |"
        )
    lines.append("")

    # Table 2: Pure 3D Depth Subspace Purity (G0-3) & Phantom Depth Coupling
    lines.append("## Table 2: Pure 3D Depth Subspace $\\mathbf{U}_\\perp$ Purity (G0-3) & Phantom Depth Coupling")
    lines.append("")
    lines.append(
        "| Model | Peak Layer ($\\mathcal{L}^*$) | Rank $k$ | 3D Val AUC | Res. Pos $R^2$ | Res. Size $R^2$ | "
        "$\\max|\\cos(\\mathbf{U}_\\perp, \\Delta W_U)|$ | Phantom Spearman $\\rho$ ($p$-val, $n$) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for mk, m in sorted(models.items()):
        sub = m["subspace"]
        ph = m["phantom_depth_coupling"]
        unemb = sub.get("unembedding_audit") or {}
        win = sub.get("window_layers")
        pk_str = f"{sub.get('peak_layer')} ({win})" if sub.get("available") else "[PENDING]"
        rho_str = (
            f"{_fmt(ph.get('spearman_rho'), '.3f', signed=True)} "
            f"(p={_fmt(ph.get('spearman_p'), '.3g')}, n={ph.get('n_matched', 0)})"
            if ph.get("n_matched", 0) > 0
            else "[PENDING]"
        )
        lines.append(
            f"| `{mk}` | {pk_str} | {sub.get('peak_rank', '[PENDING]')} | {_fmt(sub.get('peak_val_auc'), '.3f')} | "
            f"{_fmt(sub.get('peak_residual_pos_r2'), '.4f')} | {_fmt(sub.get('peak_residual_size_r2'), '.4f')} | "
            f"{_fmt(unemb.get('max_abs_cos'), '.4f')} | {rho_str} |"
        )
    pooled = cross.get("pooled_phantom_spearman", {})
    lines.append(
        f"| **Pooled Cross-Model** | — | — | — | — | — | — | "
        f"{_fmt(pooled.get('rho'), '.3f', signed=True)} (p={_fmt(pooled.get('p_value'), '.3g')}, n={pooled.get('n_points', 0)}) |"
    )
    lines.append("")

    # Table 3: H1 Cached-Target Affine Clamp, Constancy Tax Ratio, C2 Random Null & C3 U_pos
    lines.append("## Table 3: H1 Cached-Target Affine Clamp ($\\lambda \\in \\{0.5, 1.0, 1.5, 2.0\\}$), Constancy Tax $\\mathcal{T}_{\\text{const}}$, & Controls C2/C3/K3")
    lines.append("")
    lines.append(
        "| Model | $\\lambda=1$ Ponzo $\\Delta|\\%|$ | $\\lambda=1$ Corridor $\\Delta|\\%|$ | $\\lambda=2$ Sign Flip (P/C) | "
        "$\\Delta$3D Const. (pp) | $\\Delta$BLINK Depth (pp) | $\\mathcal{T}_{\\text{const}}$ (P / C) | "
        "C2 Null $z$ (P / C) | C3 $\\mathbf{U}_{\\text{pos}}$ Red. (P / C) | K3 $\\min \\beta_0(\\lambda)/\\beta_0(0)$ |"
    )
    lines.append("|---|---:|---:|---|---:|---:|---|---|---|---|")
    for mk, m in sorted(models.items()):
        h1 = m["h1"]
        l1 = h1.get("by_lambda", {}).get("lam_1.0", {}) if h1.get("available") else {}
        l2 = h1.get("by_lambda", {}).get("lam_2.0", {}) if h1.get("available") else {}
        f1 = l1.get("families", {})
        f2 = l2.get("families", {})
        p_red = f1.get("ponzo", {}).get("frac_abs_reduction")
        c_red = f1.get("corridor", {}).get("frac_abs_reduction")
        p_flip = _fmt_bool(f2.get("ponzo", {}).get("sign_inverted"), "Y", "N") if f2 else "[PENDING]"
        c_flip = _fmt_bool(f2.get("corridor", {}).get("sign_inverted"), "Y", "N") if f2 else "[PENDING]"
        d_const = l1.get("constancy_3d", {}).get("drop_3d_pp") if l1 else None
        d_blink = l1.get("blink", {}).get("relative_depth_drop_pp") if l1 else None
        tc_p = l1.get("constancy_tax", {}).get("ponzo", {}).get("t_const") if l1 else None
        tc_c = l1.get("constancy_tax", {}).get("corridor", {}).get("t_const") if l1 else None
        base_const3d = (h1.get("baseline_constancy_3d") or {}).get("conflict_acc_3d") if h1.get("available") else None

        def _fmt_tconst(val: Optional[float]) -> str:
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                return f"{val:.2f}"
            if l1:
                if base_const3d is not None and float(base_const3d) <= 0.52:
                    return "undef (<50%)"
                if d_const is not None and abs(float(d_const)) < 1e-4:
                    return "undef (Δ=0)"
            return "—"

        c2 = h1.get("control_c2_random_null", {}) if h1.get("available") else {}
        z_p = c2.get("ponzo", {}).get("reduction_vs_null", {}).get("z_score")
        z_c = c2.get("corridor", {}).get("reduction_vs_null", {}).get("z_score")
        c3 = h1.get("control_c3_upos", {}) if h1.get("available") else {}
        u_p = c3.get("ponzo", {}).get("frac_abs_reduction")
        u_c = c3.get("corridor", {}).get("frac_abs_reduction")
        k3_r = m["verdicts"].get("K3_min_blank_beta_ratio")
        lines.append(
            f"| `{mk}` | {_fmt(p_red * 100.0 if p_red is not None else None, '.1f', signed=True)}% | "
            f"{_fmt(c_red * 100.0 if c_red is not None else None, '.1f', signed=True)}% | "
            f"{p_flip} / {c_flip} | {_fmt(d_const, '.1f', signed=True)} | {_fmt(d_blink, '.1f', signed=True)} | "
            f"{_fmt_tconst(tc_p)} / {_fmt_tconst(tc_c)} | {_fmt(z_p, '.2f', signed=True)} / {_fmt(z_c, '.2f', signed=True)} | "
            f"{_fmt(u_p * 100.0 if u_p is not None else None, '.1f')}% / {_fmt(u_c * 100.0 if u_c is not None else None, '.1f')}% | "
            f"{_fmt(k3_r, '.3f')} |"
        )
    lines.append("")

    # Table 4: H2 Attention-Hull Masking vs. Background Control C6 & Raster-Orientation Stratification
    lines.append("## Table 4: H2 Attention-Hull Masking Net Reduction Over Matched-Sparsity C6 Control & LLM Raster Stratification")
    lines.append("")
    lines.append(
        "| Model | LLM Net $\\Delta$ (P / C / ML / E) | ViT Net $\\Delta$ (P / C / ML / E) | "
        "ViT+LLM Net $\\Delta$ (P / C / ML / E) | H2 $\\Delta$3D Const. (pp, Both) | "
        "LLM-Only Ponzo Raster $\\phi=0^\\circ / 90^\\circ / 180^\\circ / 270^\\circ$ Red. |"
    )
    lines.append("|---|---|---|---|---:|---|")
    for mk, m in sorted(models.items()):
        h2 = m["h2"]
        nc6 = h2.get("net_over_c6", {}) if h2.get("available") else {}

        def _quad(key: str) -> str:
            d = nc6.get(key, {})
            if not d:
                return "—"
            vals = [
                f"{_fmt(d.get(f) * 100.0 if d.get(f) is not None else None, '.1f', signed=True)}%"
                for f in ILLUSION_FAMILIES_4
            ]
            return " / ".join(vals)

        both_drop = (
            h2.get("arms", {}).get("both_inducer", {}).get("constancy_3d", {}).get("drop_3d_pp")
            if h2.get("available")
            else None
        )
        llm_rs = (
            h2.get("arms", {}).get("llm_inducer", {}).get("raster_stratified", {}).get("ponzo", {}).get("per_orientation", {})
            if h2.get("available")
            else {}
        )
        if llm_rs:
            rs_str = " / ".join(
                f"{_fmt(llm_rs[o]['frac_reduction'] * 100.0, '.1f', signed=True)}%"
                if o in llm_rs and "frac_reduction" in llm_rs[o]
                else "—"
                for o in ORIENTATIONS
            )
        else:
            rs_str = "—"
        lines.append(
            f"| `{mk}` | {_quad('llm_net_over_c6')} | {_quad('vit_net_over_c6')} | "
            f"{_quad('both_net_over_max_c6')} | {_fmt(both_drop, '.1f', signed=True)} | {rs_str} |"
        )
    lines.append("")

    # Table 5: Pre-Registered Kill Criteria Verdicts (K1-K5) & Hypothesis Classification
    lines.append("## Table 5: Pre-Registered Kill Criteria Verdicts (K1–K5) & Automated H1 / H2 / H3 Classification")
    lines.append("")
    lines.append(
        "| Model | Family | Manifest SHA-256 | K1 (Kills H1?) | K2 (Kills H2?) | K3 (Acuity $\\ge 0.85$) | "
        "K4 (Kills Spec.?) | Classification |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for mk, m in sorted(models.items()):
        v = m["verdicts"]
        man = _fmt_bool(m["manifest"].get("verified"), "OK", "ERR") if m["manifest"].get("present") else "NONE"
        lines.append(
            f"| `{mk}` | `{m['vlm_family']}` | {man} | "
            f"{_fmt_bool(v.get('K1_kills_H1'), 'KILL_H1', 'SURVIVES')} | "
            f"{_fmt_bool(v.get('K2_kills_H2'), 'KILL_H2', 'SURVIVES')} | "
            f"{_fmt_bool(v.get('K3_acuity_preserved'), 'PASS', 'FAIL')} | "
            f"{_fmt_bool(v.get('K4_kills_double_dissociation'), 'KILL_SPEC', 'PASS')} | "
            f"**`{v.get('hypothesis_classification')}`** |"
        )
    lines.append("")

    lines.append("### Cross-Family K5 Generality Summary")
    lines.append("")
    lines.append("| Hypothesis | Supporting Families (of 4) | Includes Non-Qwen `Pixtral-12B`? | K5 VLM-General Verdict |")
    lines.append("|---|---:|---|---|")
    for hyp, info in cross.get("K5_generality", {}).items():
        fams_str = ", ".join(info["supporting_families"]) if info["supporting_families"] else "None"
        lines.append(
            f"| `{hyp}` | {info['n_supporting_families']}/4 ({fams_str}) | "
            f"{_fmt_bool(info['includes_pixtral_non_qwen'], 'YES', 'NO')} | "
            f"**{_fmt_bool(info['K5_vlm_general_pass'], 'VLM-GENERAL', 'NOT GENERAL')}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_analysis(
    results_dir: Path,
    summary_out: Optional[Path] = None,
    markdown_out: Optional[Path] = None,
    stage_priority: Sequence[str] = STAGE_PRIORITY,
    write_outputs: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Scan `results_dir`, analyze all model subdirectories, and emit JSON + Markdown."""
    models_out: Dict[str, Any] = {}
    if results_dir.is_dir():
        for child in sorted(results_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name in ("manifests", "__pycache__") or child.name.startswith("."):
                continue
            models_out[child.name] = analyze_model_dir(results_dir, child, stage_priority=stage_priority)

    cross_summary = _evaluate_cross_family(models_out)
    summary: Dict[str, Any] = {
        "schema_version": "constancy-tax-analysis-v1.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(results_dir),
        "stage_priority": list(stage_priority),
        "models": models_out,
        "cross_family": cross_summary,
    }
    markdown = render_markdown_tables(summary)

    if write_outputs:
        s_out = summary_out or (results_dir / "analysis_summary.json")
        s_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = s_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(s_out)

        if markdown_out is not None:
            markdown_out.parent.mkdir(parents=True, exist_ok=True)
            markdown_out.write_text(markdown, encoding="utf-8")

    return summary, markdown


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze CONSTANCY-TAX v1.1 results, evaluate Kill Criteria K1-K5, and render paper tables."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Output JSON path (default: <results-dir>/analysis_summary.json).",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional Markdown file output path (tables are always printed to stdout).",
    )
    parser.add_argument(
        "--stage-priority",
        nargs="+",
        default=list(STAGE_PRIORITY),
        help="Priority order when multiple stage JSONs exist (default: core deepdive stage0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute analysis and print Markdown tables without writing files.",
    )
    args = parser.parse_args()

    _summary, markdown = run_analysis(
        results_dir=args.results_dir,
        summary_out=args.summary_out,
        markdown_out=args.markdown_out,
        stage_priority=args.stage_priority,
        write_outputs=not args.dry_run,
    )
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
