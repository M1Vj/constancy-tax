#!/usr/bin/env python3
"""Generate 300-DPI publication figures for CONSTANCY-TAX v1.1 strictly from verified results JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import yaml

from constancy_tax.psychometrics import sigmoid
from constancy_tax.stimuli import (
    generate_blank,
    generate_constancy_3d,
    generate_corridor,
    generate_ebbinghaus,
    generate_muller_lyer,
    generate_ponzo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "black": "#222222",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#7F7F7F",
    "light_grey": "#BDBDBD",
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "internvl3_2b": "InternVL3-2B",
    "internvl3_8b": "InternVL3-8B",
    "llava_ov_0_5b": "LLaVA-OV-0.5B",
    "llava_ov_7b": "LLaVA-OV-7B",
    "pixtral_12b": "Pixtral-12B",
    "qwen25_vl_3b": "Qwen2.5-VL-3B",
    "qwen25_vl_7b": "Qwen2.5-VL-7B",
    "qwen25_vl_32b": "Qwen2.5-VL-32B",
    "qwen3_vl_4b": "Qwen3-VL-4B",
    "qwen3_vl_8b": "Qwen3-VL-8B",
}

MODEL_PALETTE: List[str] = [
    OKABE_ITO["blue"],
    OKABE_ITO["vermillion"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["purple"],
    OKABE_ITO["orange"],
    OKABE_ITO["sky"],
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def _display_name(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)


def _load_model_num_layers() -> Dict[str, int]:
    cfg_path = REPO_ROOT / "configs" / "models.yaml"
    if not cfg_path.is_file():
        return {}
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    models = raw.get("models", {})
    return {k: int(v["num_layers"]) for k, v in models.items() if isinstance(v, dict) and "num_layers" in v}


def _load_model_results(results_dir: Path, model_key: str) -> Dict[str, Any]:
    mdir = results_dir / model_key
    out: Dict[str, Any] = {"model_key": model_key}
    for name in ("baseline_core.json", "baseline_stage0.json"):
        p = mdir / name
        if p.is_file():
            out["baseline"] = json.loads(p.read_text(encoding="utf-8"))
            break
    for name in ("h1_interventions_core.json", "h1_interventions_stage0.json"):
        p = mdir / name
        if p.is_file():
            out["h1"] = json.loads(p.read_text(encoding="utf-8"))
            break
    for name in ("h2_attention_hull_core.json", "h2_attention_hull_stage0.json"):
        p = mdir / name
        if p.is_file():
            out["h2"] = json.loads(p.read_text(encoding="utf-8"))
            break
    for fname, key in (
        ("depth_subspace_summary.json", "subspace"),
        ("phantom_depth.json", "phantom"),
        ("stage0_gates.json", "gates"),
        ("attention_hull_diagnostics.json", "hull_diag"),
    ):
        p = mdir / fname
        if p.is_file():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def make_fig1_stimuli_and_psychometrics(
    all_res: Dict[str, Dict[str, Any]],
    anchor_key: str,
    fig_dir: Path,
) -> Path:
    fig = plt.figure(figsize=(12.4, 5.8), dpi=300)
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.95, 1.25], hspace=0.34)
    gs_top = GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.14)
    gs_bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.75, 1.0], wspace=0.34)

    # Render thumbnails at native experimental 448px resolution so Ebbinghaus flankers are never clipped
    stim_specs = [
        ("Blank Control", generate_blank(0.0, size=448)),
        ("Ponzo (40°)", generate_ponzo(0.0, convergence_deg=40.0, size=448)),
        ("Corridor (3.0×)", generate_corridor(0.0, depth_ratio=3.0, size=448)),
        ("Müller-Lyer", generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=False, size=448)),
        ("Ebbinghaus", generate_ebbinghaus(0.0, flanker_ratio=2.6, size=448)),
        ("3D Conflict", generate_constancy_3d(1.35, 0.85, z_far=3.2, z_near=1.4, size=448)),
    ]
    for idx, (title, item) in enumerate(stim_specs):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(item.image)
        prefix = "(a) " if idx == 0 else ""
        ax.set_title(f"{prefix}{title}", fontsize=9.2)
        ax.axis("off")

    anchor = all_res.get(anchor_key, {})
    base = anchor.get("baseline", {}).get("families", {})
    plot_fams = [
        ("blank", "Blank Control", OKABE_ITO["black"]),
        ("ponzo", "Ponzo (40°)", OKABE_ITO["vermillion"]),
        ("corridor", "Corridor (3.0×)", OKABE_ITO["orange"]),
        ("muller_lyer", "Müller-Lyer", OKABE_ITO["purple"]),
        ("ebbinghaus", "Ebbinghaus", OKABE_ITO["blue"]),
    ]
    ax_p = fig.add_subplot(gs_bot[0, 0])
    xs = np.linspace(-0.42, 0.42, 200)
    for key, label, col in plot_fams:
        if key not in base:
            continue
        fit = base[key]["fit"]
        recs = base[key]["records"]
        lrs = sorted({round(float(r["log_ratio"]), 5) for r in recs})
        ys = [
            float(sigmoid(np.mean([r["delta_logit"] for r in recs if round(float(r["log_ratio"]), 5) == lr])))
            for lr in lrs
        ]
        ax_p.scatter(lrs, ys, color=col, s=18, alpha=0.8)
        ax_p.plot(
            xs,
            sigmoid(fit["beta"] * (xs - fit["mu_pse"])),
            color=col,
            lw=2.0,
            label=f"{label} ($\\mu$={fit['mu_pse']:+.3f}, $\\beta$={fit['beta']:.1f})",
        )
    ax_p.axhline(0.5, color="#888888", ls="--", lw=0.9)
    ax_p.axvline(0.0, color="#888888", ls="--", lw=0.9)
    ax_p.set_xlabel(r"Physical Log Length Ratio $\log(L_A / L_B)$")
    ax_p.set_ylabel(r"Counterbalanced $P(A > B)$")
    ax_p.set_title(f"(b) 4-Orientation Counterbalanced Psychometric Curves ({_display_name(anchor_key)})")
    ax_p.legend(fontsize=8.0, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="upper left")

    # Right bottom panel: per-orientation PSE stability across 0, 90, 180, 270 deg with >=1.5 bound markers
    ax_o = fig.add_subplot(gs_bot[0, 1])
    oris = ["0", "90", "180", "270"]
    x_pos = np.arange(len(oris))
    width = 0.19
    for idx, (key, label, col) in enumerate(plot_fams[1:]):
        if key not in base:
            continue
        po = base[key]["fit"]["per_orientation"]
        vals = [float(po.get(o, {}).get("mu_pse", 0.0)) for o in oris]
        bars = ax_o.bar(x_pos + (idx - 1.5) * width, vals, width=width, color=col, label=label, alpha=0.9)
        for bar, v in zip(bars, vals):
            if abs(v) >= 1.499:
                y_txt = v + 0.04 if v > 0 else v - 0.12
                tag = "≥1.5*" if v > 0 else "≤-1.5*"
                ax_o.text(bar.get_x() + bar.get_width() / 2.0, y_txt, tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    ax_o.axhline(0.0, color="#333333", lw=0.8)
    ax_o.set_xticks(x_pos)
    ax_o.set_xticklabels([f"{o}°" for o in oris])
    ax_o.set_ylim(-0.55, 2.30)
    ax_o.set_ylabel(r"Orientation PSE $\mu_{\mathrm{PSE},\phi}$")
    ax_o.set_title(r"(c) 4-Orientation Invariance ($\phi$; *bound-censored)")
    ax_o.legend(fontsize=7.3, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="upper center", ncol=2)

    out = fig_dir / "fig1_stimuli_and_psychometrics.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def make_fig2_depth_subspace_and_phantom(
    all_res: Dict[str, Dict[str, Any]],
    fig_dir: Path,
) -> Path:
    num_layers_map = _load_model_num_layers()
    fig = plt.figure(figsize=(12.0, 4.7), dpi=300)
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0], wspace=0.28)
    gs_left = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.25, 1.0], hspace=0.14)

    ax_top = fig.add_subplot(gs_left[0, 0])
    ax_bot = fig.add_subplot(gs_left[1, 0], sharex=ax_top)

    for idx, (mkey, res) in enumerate(sorted(all_res.items())):
        sub = res.get("subspace")
        if not sub:
            continue
        ls = sorted(int(k) for k in sub["layers"])
        n_layers = num_layers_map.get(mkey, max(ls) + 1)
        denom = max(n_layers - 1, 1)
        rel_depth = [l / denom for l in ls]
        aucs = [sub["layers"][str(l)]["diagnostics"]["val_auc_selected"] for l in ls]
        pos_r2 = [sub["layers"][str(l)]["diagnostics"]["residual_pos_r2"] for l in ls]
        col = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        ax_top.plot(rel_depth, aucs, marker="o", ms=4.5, lw=2.0, color=col, label=_display_name(mkey))
        ax_bot.plot(rel_depth, pos_r2, marker="s", ms=3.5, ls="--", lw=1.5, color=col, alpha=0.9)

    ax_top.axhline(0.72, color="#555555", ls="--", lw=1.0, label="Gate G0-3 AUC (0.72)")
    ax_top.set_ylabel("3D Depth Val AUC")
    ax_top.set_ylim(0.66, 0.96)
    ax_top.set_title(r"(a) Pure Depth Subspace $U_\perp^{(\ell)}$ AUC & Residual 2D Pos $R^2$")
    ax_top.tick_params(labelbottom=False)
    ax_top.legend(fontsize=7.3, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="lower right", ncol=2)

    ax_bot.axhline(0.05, color="#555555", ls=":", lw=1.1, label="G0-3 Purity Cap (0.05)")
    ax_bot.set_xlabel(r"True Relative Decoder Depth $\ell / (L_{\mathrm{tot}} - 1)$")
    ax_bot.set_ylabel(r"Residual 2D Pos $R^2$")
    ax_bot.set_ylim(-0.02, 0.44)
    ax_bot.set_xlim(0.15, 0.96)
    ax_bot.legend(fontsize=7.5, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="upper left")

    # Panel B: Phantom Depth Differential on flat 2D illusions (dynamic SE denominator)
    ax2 = fig.add_subplot(outer[0, 1])
    ph_keys = ["blank_0.0", "ponzo_40.0", "corridor_3.0", "muller_lyer_45.0", "ebbinghaus_2.6"]
    ph_labels = ["Blank", "Ponzo 40°", "Corridor 3×", "Müller-Lyer", "Ebbinghaus"]
    models_with_ph = [m for m in sorted(all_res) if "phantom" in all_res[m]]
    x = np.arange(len(ph_keys))
    w = 0.76 / max(1, len(models_with_ph))
    for idx, mkey in enumerate(models_with_ph):
        ph = all_res[mkey]["phantom"]["phantom_depth"]
        vals = [float(ph.get(k, {}).get("mean_phantom_dz", 0.0)) for k in ph_keys]
        errs = [
            float(ph.get(k, {}).get("std_phantom_dz", 0.0)) / np.sqrt(max(1, len(ph.get(k, {}).get("per_item", [])) or 8))
            for k in ph_keys
        ]
        ax2.bar(
            x + (idx - (len(models_with_ph) - 1) / 2.0) * w,
            vals,
            yerr=errs,
            width=w,
            color=MODEL_PALETTE[idx % len(MODEL_PALETTE)],
            label=_display_name(mkey),
            alpha=0.9,
            capsize=2,
            error_kw={"lw": 0.9},
        )
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ph_labels, rotation=15)
    ax2.set_ylabel(r"Phantom Depth $\Delta\hat{z}_{\mathrm{phantom}}$ ($\pm 1$ SE)")
    ax2.set_title("(b) Frozen 3D Probe Phantom Depth on Flat 2D Illusions")
    ax2.legend(fontsize=7.6, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="lower left")

    out = fig_dir / "fig2_depth_subspace_and_phantom.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def make_fig3_h1_constancy_tax(
    all_res: Dict[str, Dict[str, Any]],
    anchor_key: str,
    fig_dir: Path,
) -> Path:
    res = all_res.get(anchor_key, {})
    base = res.get("baseline", {}).get("families", {})
    h1 = res.get("h1", {})

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), dpi=300)
    lam_keys = sorted([k for k in h1 if k.startswith("lam_")], key=lambda s: float(s.split("_")[1]))
    lambdas = [0.0] + [float(k.split("_")[1]) for k in lam_keys]

    # Panel A: Illusion bias mu_PSE across lambda (including Muller-Lyer & C2 random-null marker at lam=1)
    ax = axes[0]
    fam_specs = [
        ("ponzo", "Ponzo", OKABE_ITO["vermillion"], "o"),
        ("corridor", "Corridor", OKABE_ITO["orange"], "s"),
        ("muller_lyer", "Müller-Lyer", OKABE_ITO["purple"], "D"),
        ("ebbinghaus", "Ebbinghaus", OKABE_ITO["blue"], "^"),
    ]
    for fam, label, col, mk in fam_specs:
        if fam not in base:
            continue
        ys = [base[fam]["fit"]["mu_pse"]] + [
            h1[k]["families"][fam]["fit"]["mu_pse"] for k in lam_keys if fam in h1[k].get("families", {})
        ]
        ax.plot(lambdas[: len(ys)], ys, marker=mk, lw=2.0, color=col, label=label)
    # Overlay C2 random-null mean +/- 1 SD at lambda=1 for Ponzo & Corridor
    c2_list = h1.get("control_c2_random_nulls", [])
    if c2_list:
        p_null = [float(r["ponzo_mu"]) for r in c2_list if "ponzo_mu" in r]
        c_null = [float(r["corridor_mu"]) for r in c2_list if "corridor_mu" in r]
        if p_null:
            ax.errorbar(
                [0.96], [float(np.mean(p_null))], yerr=[float(np.std(p_null, ddof=1)) if len(p_null) > 1 else 0.0],
                fmt="x", color=OKABE_ITO["black"], ms=6, capsize=3, label=f"C2 Null Ponzo/Corr. (n={len(p_null)})",
            )
        if c_null:
            ax.errorbar(
                [1.04], [float(np.mean(c_null))], yerr=[float(np.std(c_null, ddof=1)) if len(c_null) > 1 else 0.0],
                fmt="x", color=OKABE_ITO["grey"], ms=6, capsize=3,
            )
    ax.axhline(0.0, color="#666666", ls="--", lw=0.9)
    ax.set_xlabel(r"Cached-Target Clamp Strength $\lambda$")
    ax.set_ylabel(r"Illusion Bias $\mu_{\mathrm{PSE}}$")
    ax.set_title(f"(a) H1 Depth Clamp Trajectories ({_display_name(anchor_key)})")
    ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="center right")

    # Panel B: 3D Physical Size Constancy vs 2D Retinal Accuracy on Conflict Pairs (n=32, Wilson SE)
    ax2 = axes[1]
    if "constancy_base" in h1:
        n32 = max(1, int(h1["constancy_base"].get("conflict_n", 32)))
        acc3d = [h1["constancy_base"]["conflict_acc_3d"]] + [
            h1[k]["constancy_3d"]["conflict_acc_3d"] for k in lam_keys if "constancy_3d" in h1[k]
        ]
        acc2d = [h1["constancy_base"]["conflict_acc_2d"]] + [
            h1[k]["constancy_3d"]["conflict_acc_2d"] for k in lam_keys if "constancy_3d" in h1[k]
        ]
        se3d = [np.sqrt(max(p * (1.0 - p), 1e-4) / n32) for p in acc3d]
        se2d = [np.sqrt(max(p * (1.0 - p), 1e-4) / n32) for p in acc2d]
        ax2.errorbar(lambdas[: len(acc3d)], acc3d, yerr=se3d, marker="s", lw=2.0, capsize=3, color=OKABE_ITO["bluish_green"], label=f"3D Physical Size (n={n32})")
        ax2.errorbar(lambdas[: len(acc2d)], acc2d, yerr=se2d, marker="^", lw=2.0, capsize=3, color=OKABE_ITO["blue"], ls="--", label=f"2D Retinal Size (n={n32})")
    ax2.axhline(0.5, color="#888888", ls=":", lw=0.9, label="Chance (0.50)")
    ax2.set_xlabel(r"Cached-Target Clamp Strength $\lambda$")
    ax2.set_ylabel(r"Forced-Choice Accuracy ($\pm 1$ SE)")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("(b) 3D Constancy vs. 2D Retinal Capture")
    ax2.legend(fontsize=7.6, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="upper right")

    # Panel C: Blank Acuity Preservation (K3)
    ax3 = axes[2]
    if "blank" in base:
        b0 = max(base["blank"]["fit"]["beta"], 1e-6)
        ret = [1.0] + [
            h1[k]["families"]["blank"]["fit"]["beta"] / b0 for k in lam_keys if "blank" in h1[k].get("families", {})
        ]
        ax3.plot(lambdas[: len(ret)], ret, marker="o", lw=2.0, color=OKABE_ITO["black"], label=r"Blank Acuity $\beta_0(\lambda)/\beta_0(0)$")
    ax3.axhline(0.85, color=OKABE_ITO["vermillion"], ls="--", lw=1.1, label="K3 Specificity Floor (0.85)")
    ax3.set_xlabel(r"Cached-Target Clamp Strength $\lambda$")
    ax3.set_ylabel("Retention Ratio")
    ax3.set_ylim(0.0, 1.28)
    ax3.set_title("(c) Control K3: Blank-Canvas Metric Acuity")
    ax3.legend(fontsize=7.8, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="lower right")

    fig.tight_layout()
    out = fig_dir / "fig3_h1_constancy_tax_pareto.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def make_fig4_h1_vs_h2_shootout(
    all_res: Dict[str, Dict[str, Any]],
    anchor_key: str,
    fig_dir: Path,
) -> Path:
    res = all_res.get(anchor_key, {})
    base = res.get("baseline", {}).get("families", {})
    h1 = res.get("h1", {})
    h2 = res.get("h2", {})

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=300)
    fams = ["ponzo", "corridor", "muller_lyer", "ebbinghaus"]
    flabels = ["Ponzo", "Corridor", "Müller-Lyer", "Ebbinghaus"]

    # Include BOTH llm_bg_control AND vit_bg_control so C6 comparisons match caption!
    conditions = [
        ("Base", lambda f: base.get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["black"]),
        (r"H1 ($\lambda=1$)", lambda f: h1.get("lam_1.0", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["vermillion"]),
        ("H2 LLM", lambda f: h2.get("llm_inducer", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["blue"]),
        ("H2 ViT", lambda f: h2.get("vit_inducer", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["bluish_green"]),
        ("H2 Both", lambda f: h2.get("both_inducer", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["purple"]),
        ("LLM C6 BG", lambda f: h2.get("llm_bg_control", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["light_grey"]),
        ("ViT C6 BG", lambda f: h2.get("vit_bg_control", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), OKABE_ITO["orange"]),
    ]
    x = np.arange(len(fams))
    w = 0.115
    ax = axes[0]
    for idx, (lbl, fn, col) in enumerate(conditions):
        vals = [float(fn(f)) for f in fams]
        ax.bar(x + (idx - (len(conditions) - 1) / 2.0) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(flabels)
    ax.set_ylim(-0.22, 0.94)
    ax.set_ylabel(r"Illusion Bias $\mu_{\mathrm{PSE}}$")
    ax.set_title(f"(a) H1 vs. H2 Double-Dissociation Shootout ({_display_name(anchor_key)})", pad=38)
    ax.legend(
        fontsize=7.1,
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#DDDDDD",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
    )

    # Panel B: Raster Orientation Stratification including BOTH LLM C6 and ViT C6 controls, legend cleanly between axes & title
    ax2 = axes[1]
    oris = ["0", "90", "180", "270"]
    xo = np.arange(len(oris))
    arm_specs = [
        ("llm_inducer", "H2 LLM (Causal)", OKABE_ITO["blue"]),
        ("llm_bg_control", "LLM C6 BG", OKABE_ITO["light_grey"]),
        ("vit_inducer", "H2 ViT (Bidir.)", OKABE_ITO["bluish_green"]),
        ("vit_bg_control", "ViT C6 BG", OKABE_ITO["orange"]),
    ]
    w2 = 0.19
    all_v2: List[float] = []
    for idx, (arm_key, lbl, col) in enumerate(arm_specs):
        strat = h2.get(arm_key, {}).get("raster_stratified", {}).get("ponzo", {})
        vals = [float(strat.get(o, {}).get("delta_mu", 0.0)) for o in oris]
        all_v2.extend(vals)
        ax2.bar(xo + (idx - 1.5) * w2, vals, width=w2, color=col, label=lbl, alpha=0.92)
    ymin2 = min(-0.16, (min(all_v2) - 0.025) if all_v2 else -0.16)
    ymax2 = max(0.10, (max(all_v2) + 0.025) if all_v2 else 0.10)
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(xo)
    ax2.set_xticklabels([f"{o}°" for o in oris])
    ax2.set_ylim(ymin2, ymax2)
    ax2.set_ylabel(r"$\Delta \mu_{\mathrm{PSE}}$ (Intervened $-$ Base)")
    ax2.set_title("(b) H2 Raster-Orientation Stratification (Ponzo)", pad=38)
    ax2.legend(
        fontsize=7.4,
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#DDDDDD",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )

    fig.tight_layout()
    out = fig_dir / "fig4_h1_vs_h2_double_dissociation.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def make_fig5_cross_family_summary(
    all_res: Dict[str, Dict[str, Any]],
    fig_dir: Path,
) -> Path:
    models = sorted(all_res.keys())
    display_labels = [_display_name(m) for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    x = np.arange(len(models))
    w = 0.19

    # Panel A: Baseline illusion strength across all tested VLM families
    ax = axes[0]
    for idx, (fam, lbl, col) in enumerate([
        ("ponzo", "Ponzo", OKABE_ITO["vermillion"]),
        ("corridor", "Corridor", OKABE_ITO["orange"]),
        ("muller_lyer", "Müller-Lyer", OKABE_ITO["purple"]),
        ("ebbinghaus", "Ebbinghaus", OKABE_ITO["blue"]),
    ]):
        vals = [
            float(all_res[m].get("baseline", {}).get("families", {}).get(fam, {}).get("fit", {}).get("mu_pse", 0.0))
            for m in models
        ]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(-0.62, 0.84)
    ax.set_ylabel(r"Baseline $\mu_{\mathrm{PSE}}$")
    ax.set_title("(a) Cross-Architecture Baseline Illusion Strength")
    ax.legend(fontsize=7.8, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#DDDDDD", loc="upper right", ncol=2)

    # Panel B: 3D Depth Subspace AUC vs 3D Conflict Constancy Acc (with headroom so bars never touch legend!)
    ax2 = axes[1]
    aucs = [float(all_res[m].get("subspace", {}).get("peak_val_auc", 0.0)) for m in models]
    c3d = [float(all_res[m].get("h1", {}).get("constancy_base", {}).get("conflict_acc_3d", 0.0)) for m in models]
    c3d_ab = [
        float(all_res[m].get("h1", {}).get("lam_1.0", {}).get("constancy_3d", {}).get("conflict_acc_3d", 0.0))
        for m in models
    ]
    se_c3d = [np.sqrt(max(p * (1.0 - p), 0.0) / 32.0) for p in c3d]
    se_ab = [np.sqrt(max(p * (1.0 - p), 0.0) / 32.0) for p in c3d_ab]

    ax2.bar(x - 0.25, aucs, width=0.25, color=OKABE_ITO["bluish_green"], label=r"3D Depth $U_\perp$ Val AUC", alpha=0.92)
    ax2.bar(x, c3d, yerr=se_c3d, width=0.25, color=OKABE_ITO["blue"], capsize=2, error_kw={"lw": 0.9}, label="3D Constancy Base Acc", alpha=0.92)
    ax2.bar(x + 0.25, c3d_ab, yerr=se_ab, width=0.25, color=OKABE_ITO["vermillion"], capsize=2, error_kw={"lw": 0.9}, label=r"3D Constancy ($\lambda=1$)", alpha=0.92)
    for xi, v0, v1 in zip(x, c3d, c3d_ab):
        if v0 < 0.01:
            ax2.text(xi, 0.02, "0%", ha="center", va="bottom", fontsize=7.0, color=OKABE_ITO["blue"], fontweight="bold")
        if v1 < 0.01:
            ax2.text(xi + 0.25, 0.02, "0%", ha="center", va="bottom", fontsize=7.0, color=OKABE_ITO["vermillion"], fontweight="bold")
    ax2.axhline(0.5, color="#777777", ls=":", lw=1.0, label="Chance (0.50)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(display_labels, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel(r"AUC / Forced-Choice Accuracy ($\pm 1$ SE)")
    ax2.set_title("(b) Depth Encoding vs. 3D Size-Constancy Readout")
    ax2.legend(fontsize=7.4, frameon=True, framealpha=0.94, facecolor="white", edgecolor="#DDDDDD", loc="upper center", ncol=2)

    fig.tight_layout()
    out = fig_dir / "fig5_cross_family_and_scaling.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 300-DPI paper figures from verified results.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="paper/figures")
    parser.add_argument("--anchor-model", default="internvl3_2b")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_res: Dict[str, Dict[str, Any]] = {}
    for p in sorted(results_dir.iterdir()):
        if p.is_dir() and p.name != "manifests":
            r = _load_model_results(results_dir, p.name)
            if "baseline" in r:
                all_res[p.name] = r

    if not all_res:
        raise RuntimeError(f"No model results found in {results_dir}")

    anchor = args.anchor_model if args.anchor_model in all_res else sorted(all_res.keys())[0]
    outs = [
        make_fig1_stimuli_and_psychometrics(all_res, anchor, fig_dir),
        make_fig2_depth_subspace_and_phantom(all_res, fig_dir),
        make_fig3_h1_constancy_tax(all_res, anchor, fig_dir),
        make_fig4_h1_vs_h2_shootout(all_res, anchor, fig_dir),
        make_fig5_cross_family_summary(all_res, fig_dir),
    ]
    print("Generated 300-DPI figures:")
    for o in outs:
        print(f"  - {o}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
