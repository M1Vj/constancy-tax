#!/usr/bin/env python3
"""Generate publication-grade figures for CONSTANCY-TAX v1.1 strictly from verified results JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from constancy_tax.psychometrics import sigmoid
from constancy_tax.stimuli import (
    generate_blank,
    generate_constancy_3d,
    generate_corridor,
    generate_ebbinghaus,
    generate_muller_lyer,
    generate_ponzo,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})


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
    fig = plt.figure(figsize=(11.5, 5.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    stim_specs = [
        ("Blank Control", generate_blank(0.0, size=256)),
        ("Ponzo (40°)", generate_ponzo(0.0, convergence_deg=40.0, size=256)),
        ("Corridor (3.0×)", generate_corridor(0.0, depth_ratio=3.0, size=256)),
        ("Müller-Lyer", generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=False, size=256)),
        ("Ebbinghaus", generate_ebbinghaus(0.0, flanker_ratio=2.6, size=256)),
        ("3D Conflict", generate_constancy_3d(1.35, 0.85, z_far=3.2, z_near=1.4, size=256)),
    ]
    for idx, (title, item) in enumerate(stim_specs):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(item.image)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    anchor = all_res.get(anchor_key, {})
    base = anchor.get("baseline", {}).get("families", {})
    plot_fams = [
        ("blank", "Blank Control", "#444444"),
        ("ponzo", "Ponzo (40°)", "#D62728"),
        ("corridor", "Corridor (3.0×)", "#FF7F0E"),
        ("muller_lyer", "Müller-Lyer", "#9467BD"),
        ("ebbinghaus", "Ebbinghaus", "#1F77B4"),
    ]
    ax_p = fig.add_subplot(gs[1, 0:4])
    xs = np.linspace(-0.42, 0.42, 200)
    for key, label, col in plot_fams:
        if key not in base:
            continue
        fit = base[key]["fit"]
        recs = base[key]["records"]
        lrs = sorted({round(float(r["log_ratio"]), 5) for r in recs})
        ys = [float(sigmoid(np.mean([r["delta_logit"] for r in recs if round(float(r["log_ratio"]), 5) == lr]))) for lr in lrs]
        ax_p.scatter(lrs, ys, color=col, s=16, alpha=0.75)
        ax_p.plot(xs, sigmoid(fit["beta"] * (xs - fit["mu_pse"])), color=col, lw=2.0,
                  label=f"{label} ($\\mu$={fit['mu_pse']:+.3f}, $\\beta$={fit['beta']:.1f})")
    ax_p.axhline(0.5, color="#888888", ls="--", lw=0.9)
    ax_p.axvline(0.0, color="#888888", ls="--", lw=0.9)
    ax_p.set_xlabel(r"Physical Log Length Ratio $\log(L_A / L_B)$")
    ax_p.set_ylabel(r"Counterbalanced $P(A > B)$")
    ax_p.set_title(f"4-Orientation Counterbalanced Psychometric PSE Curves ({anchor_key})")
    ax_p.legend(fontsize=8, frameon=True, framealpha=0.88, facecolor="white", edgecolor="#DDDDDD", loc="upper left")

    # Right bottom panel: per-orientation PSE stability across 0, 90, 180, 270 deg
    ax_o = fig.add_subplot(gs[1, 4:6])
    oris = ["0", "90", "180", "270"]
    x_pos = np.arange(len(oris))
    width = 0.19
    for idx, (key, label, col) in enumerate(plot_fams[1:]):
        if key not in base:
            continue
        po = base[key]["fit"]["per_orientation"]
        vals = [po.get(o, {}).get("mu_pse", 0.0) for o in oris]
        ax_o.bar(x_pos + (idx - 1.5) * width, vals, width=width, color=col, label=label, alpha=0.88)
    ax_o.axhline(0.0, color="#333333", lw=0.8)
    ax_o.set_xticks(x_pos)
    ax_o.set_xticklabels([f"{o}°" for o in oris])
    ax_o.set_ylabel(r"$\mu_{\mathrm{PSE},\phi}$")
    ax_o.set_title(r"4-Orientation Invariance ($\phi$)")
    ax_o.legend(fontsize=7, frameon=False)

    out = fig_dir / "fig1_stimuli_and_psychometrics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_depth_subspace_and_phantom(
    all_res: Dict[str, Dict[str, Any]],
    fig_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    colors = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E", "#8C564B", "#E377C2"]

    # Panel A: Layer-wise pure 3D AUC vs residual nuisance R^2
    ax = axes[0]
    for idx, (mkey, res) in enumerate(sorted(all_res.items())):
        sub = res.get("subspace")
        if not sub:
            continue
        ls = sorted(int(k) for k in sub["layers"])
        max_l = max(ls) if ls else 1
        rel_depth = [l / max_l for l in ls]
        aucs = [sub["layers"][str(l)]["diagnostics"]["val_auc_selected"] for l in ls]
        pos_r2 = [sub["layers"][str(l)]["diagnostics"]["residual_pos_r2"] for l in ls]
        col = colors[idx % len(colors)]
        ax.plot(rel_depth, aucs, marker="o", lw=2.0, color=col, label=f"{mkey} 3D AUC")
        ax.plot(rel_depth, pos_r2, ls=":", lw=1.2, color=col, alpha=0.65)
    ax.axhline(0.72, color="#666666", ls="--", lw=1.0, label="Gate G0-3 AUC (0.72)")
    ax.axhline(0.05, color="#AAAAAA", ls=":", lw=1.0, label="Max Residual Pos $R^2$ (0.05)")
    ax.set_xlabel("Relative Decoder Depth")
    ax.set_ylabel("Held-Out 3D Depth AUC / Residual 2D $R^2$")
    ax.set_title("Pure Monocular Depth Subspace $U_\\perp^{(\\ell)}$ Across Depth")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7.5, frameon=False, loc="center right")

    # Panel B: Phantom Depth Differential on flat 2D illusions
    ax2 = axes[1]
    ph_keys = ["blank_0.0", "ponzo_40.0", "corridor_3.0", "muller_lyer_45.0", "ebbinghaus_2.6"]
    ph_labels = ["Blank", "Ponzo 40°", "Corridor 3×", "Müller-Lyer", "Ebbinghaus"]
    models_with_ph = [m for m in sorted(all_res) if "phantom" in all_res[m]]
    x = np.arange(len(ph_keys))
    w = 0.75 / max(1, len(models_with_ph))
    for idx, mkey in enumerate(models_with_ph):
        ph = all_res[mkey]["phantom"]["phantom_depth"]
        vals = [ph.get(k, {}).get("mean_phantom_dz", 0.0) for k in ph_keys]
        errs = [ph.get(k, {}).get("std_phantom_dz", 0.0) / np.sqrt(8.0) for k in ph_keys]
        ax2.bar(x + (idx - (len(models_with_ph) - 1) / 2.0) * w, vals, yerr=errs,
                width=w, color=colors[idx % len(colors)], label=mkey, alpha=0.88, capsize=2)
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ph_labels, rotation=15)
    ax2.set_ylabel(r"Phantom Depth $\Delta\hat{z}_{\mathrm{phantom}}$")
    ax2.set_title("Frozen 3D Probe Phantom Depth on Flat 2D Illusions")
    ax2.legend(fontsize=7.5, frameon=False)

    out = fig_dir / "fig2_depth_subspace_and_phantom.png"
    fig.savefig(out, bbox_inches="tight")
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

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))
    lam_keys = sorted([k for k in h1 if k.startswith("lam_")], key=lambda s: float(s.split("_")[1]))
    lambdas = [0.0] + [float(k.split("_")[1]) for k in lam_keys]

    # Panel A: Illusion bias mu_PSE across lambda
    ax = axes[0]
    for fam, label, col in [("ponzo", "Ponzo", "#D62728"), ("corridor", "Corridor", "#FF7F0E"), ("ebbinghaus", "Ebbinghaus", "#1F77B4")]:
        if fam not in base:
            continue
        ys = [base[fam]["fit"]["mu_pse"]] + [h1[k]["families"][fam]["fit"]["mu_pse"] for k in lam_keys if fam in h1[k].get("families", {})]
        ax.plot(lambdas[:len(ys)], ys, marker="o", lw=2.0, color=col, label=label)
    ax.axhline(0.0, color="#666666", ls="--", lw=0.9)
    ax.set_xlabel(r"Cached-Target Clamp Strength $\lambda$")
    ax.set_ylabel(r"Illusion Bias $\mu_{\mathrm{PSE}}$")
    ax.set_title(f"H1 Depth Clamp Trajectory ({anchor_key})")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: 3D Physical Size Constancy vs 2D Retinal Accuracy on Conflict Pairs
    ax2 = axes[1]
    if "constancy_base" in h1:
        acc3d = [h1["constancy_base"]["conflict_acc_3d"]] + [h1[k]["constancy_3d"]["conflict_acc_3d"] for k in lam_keys if "constancy_3d" in h1[k]]
        acc2d = [h1["constancy_base"]["conflict_acc_2d"]] + [h1[k]["constancy_3d"]["conflict_acc_2d"] for k in lam_keys if "constancy_3d" in h1[k]]
        ax2.plot(lambdas[:len(acc3d)], acc3d, marker="s", lw=2.0, color="#2CA02C", label="3D Physical Size (Conflict)")
        ax2.plot(lambdas[:len(acc2d)], acc2d, marker="^", lw=2.0, color="#1F77B4", ls="--", label="2D Pixel Size (Conflict)")
    ax2.axhline(0.5, color="#888888", ls=":", lw=0.9, label="Chance (0.50)")
    ax2.set_xlabel(r"Cached-Target Clamp Strength $\lambda$")
    ax2.set_ylabel("Forced-Choice Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("3D Size Constancy vs. 2D Retinal Accuracy")
    ax2.legend(fontsize=7.5, frameon=False)

    # Panel C: Blank Acuity Preservation (K3) + Random Null (C2)
    ax3 = axes[2]
    if "blank" in base:
        b0 = max(base["blank"]["fit"]["beta"], 1e-6)
        ret = [1.0] + [h1[k]["families"]["blank"]["fit"]["beta"] / b0 for k in lam_keys if "blank" in h1[k].get("families", {})]
        ax3.plot(lambdas[:len(ret)], ret, marker="o", lw=2.0, color="#333333", label=r"Blank Acuity $\beta_0(\lambda)/\beta_0(0)$")
    ax3.axhline(0.85, color="#D62728", ls="--", lw=1.0, label="K3 Specificity Floor (0.85)")
    ax3.set_xlabel(r"Cached-Target Clamp Strength $\lambda$")
    ax3.set_ylabel("Retention Ratio")
    ax3.set_ylim(0.0, 1.25)
    ax3.set_title("Control K3: Blank-Canvas Metric Acuity")
    ax3.legend(fontsize=8, frameon=False)

    out = fig_dir / "fig3_h1_constancy_tax_pareto.png"
    fig.savefig(out, bbox_inches="tight")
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

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    fams = ["ponzo", "corridor", "muller_lyer", "ebbinghaus"]
    flabels = ["Ponzo", "Corridor", "Müller-Lyer", "Ebbinghaus"]

    conditions = [
        ("Base", lambda f: base.get(f, {}).get("fit", {}).get("mu_pse", 0.0), "#555555"),
        ("H1 ($\\lambda=1$)", lambda f: h1.get("lam_1.0", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), "#D62728"),
        ("H2 LLM", lambda f: h2.get("llm_inducer", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), "#1F77B4"),
        ("H2 ViT", lambda f: h2.get("vit_inducer", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), "#2CA02C"),
        ("H2 Both", lambda f: h2.get("both_inducer", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), "#9467BD"),
        ("H2 BG Ctrl", lambda f: h2.get("llm_bg_control", {}).get("families", {}).get(f, {}).get("fit", {}).get("mu_pse", 0.0), "#BBBBBB"),
    ]
    x = np.arange(len(fams))
    w = 0.13
    ax = axes[0]
    for idx, (lbl, fn, col) in enumerate(conditions):
        vals = [fn(f) for f in fams]
        ax.bar(x + (idx - 2.5) * w, vals, width=w, color=col, label=lbl, alpha=0.9)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(flabels)
    ax.set_ylabel(r"$\mu_{\mathrm{PSE}}$")
    ax.set_title(f"H1 vs. H2 Double-Dissociation Shootout ({anchor_key})")
    ax.legend(fontsize=7.5, frameon=False, ncol=2)

    # Panel B: Reviewer C P1-3 Raster Orientation Stratification for H2 LLM-only vs ViT-only
    ax2 = axes[1]
    oris = ["0", "90", "180", "270"]
    xo = np.arange(len(oris))
    for idx, (arm_key, lbl, col) in enumerate([
        ("llm_inducer", "H2 LLM-only (Causal Raster)", "#1F77B4"),
        ("vit_inducer", "H2 ViT-only (Bidirectional)", "#2CA02C"),
        ("llm_bg_control", "LLM BG Control (C6)", "#AAAAAA"),
    ]):
        strat = h2.get(arm_key, {}).get("raster_stratified", {}).get("ponzo", {})
        vals = [strat.get(o, {}).get("delta_mu", 0.0) for o in oris]
        ax2.bar(xo + (idx - 1.0) * 0.24, vals, width=0.24, color=col, label=lbl, alpha=0.9)
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(xo)
    ax2.set_xticklabels([f"{o}°" for o in oris])
    ax2.set_ylabel(r"$\Delta \mu_{\mathrm{PSE}}$ (Intervened $-$ Base)")
    ax2.set_title("H2 Raster-Orientation Stratification (Ponzo)")
    ax2.legend(fontsize=7.5, frameon=False)

    out = fig_dir / "fig4_h1_vs_h2_double_dissociation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5_cross_family_summary(
    all_res: Dict[str, Dict[str, Any]],
    fig_dir: Path,
) -> Path:
    models = sorted(all_res.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(models))
    w = 0.20

    # Panel A: Baseline illusion strength across all tested VLM families
    ax = axes[0]
    for idx, (fam, lbl, col) in enumerate([
        ("ponzo", "Ponzo", "#D62728"),
        ("corridor", "Corridor", "#FF7F0E"),
        ("muller_lyer", "Müller-Lyer", "#9467BD"),
        ("ebbinghaus", "Ebbinghaus", "#1F77B4"),
    ]):
        vals = [all_res[m].get("baseline", {}).get("families", {}).get(fam, {}).get("fit", {}).get("mu_pse", 0.0) for m in models]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.9)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel(r"Baseline $\mu_{\mathrm{PSE}}$")
    ax.set_title("Cross-Architecture Illusion Strength (4 Families)")
    ax.legend(fontsize=7.5, frameon=False)

    # Panel B: 3D Depth Subspace AUC vs 3D Conflict Constancy Acc vs Blank Acuity
    ax2 = axes[1]
    aucs = [all_res[m].get("subspace", {}).get("peak_val_auc", 0.0) for m in models]
    c3d = [all_res[m].get("h1", {}).get("constancy_base", {}).get("conflict_acc_3d", 0.0) for m in models]
    c3d_ab = [all_res[m].get("h1", {}).get("lam_1.0", {}).get("constancy_3d", {}).get("conflict_acc_3d", 0.0) for m in models]
    ax2.bar(x - 0.25, aucs, width=0.25, color="#2CA02C", label="3D Depth $U_\\perp$ Val AUC")
    ax2.bar(x, c3d, width=0.25, color="#1F77B4", label="3D Constancy Base Acc")
    ax2.bar(x + 0.25, c3d_ab, width=0.25, color="#D62728", label="3D Constancy ($\\lambda=1$)")
    for xi, v0, v1 in zip(x, c3d, c3d_ab):
        if v0 < 0.01:
            ax2.text(xi, 0.02, "0%", ha="center", va="bottom", fontsize=6.5, color="#1F77B4", fontweight="bold")
        if v1 < 0.01:
            ax2.text(xi + 0.25, 0.02, "0%", ha="center", va="bottom", fontsize=6.5, color="#D62728", fontweight="bold")
    ax2.axhline(0.5, color="#888888", ls=":", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=22, ha="right", fontsize=8)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("AUC / Accuracy")
    ax2.set_title("Cross-Architecture 3D Depth & Constancy Tax")
    ax2.legend(fontsize=7.5, frameon=False)

    out = fig_dir / "fig5_cross_family_and_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all paper figures from verified results.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="paper/figures")
    parser.add_argument("--anchor-model", default="qwen25_vl_7b")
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
    print("Generated figures:")
    for o in outs:
        print(f"  - {o}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
