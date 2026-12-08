# CONSTANCY-TAX

**The Constancy Tax in Silicon: Testing Gregory's Law Against 2D Attention-Hull Leakage Across Vision-Language Architectures**

> **AI Involvement Disclosure:** This project, codebase, experimental pipeline, audit loop, and paper were developed with **heavy AI involvement** under human direction and approval. Full details can be found in [AI Involvement & Transparency Disclosure](#ai-involvement--transparency-disclosure) below.

[![CI](https://github.com/M1Vj/constancy-tax/actions/workflows/ci.yml/badge.svg)](https://github.com/M1Vj/constancy-tax/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Pre-Registered](https://img.shields.io/badge/protocol-CONSTANCY--TAX%20v1.1-informational)](PREREGISTRATION.md)

**CONSTANCY-TAX** is a pre-registered white-box causal interpretability suite that compares the *Inappropriate Constancy-Scaling Law* (**H1**) proposed by Richard Gregory (1963) with *2D Attention-Hull Leakage* (**H2**) and *Layer-Separated Dual Mechanism* (**H3**) across four Vision-Language Model (VLM) families and two LLM backbones (`Qwen` and `Mistral`).

- **Manuscript:** [paper/constancy_tax.md](paper/constancy_tax.md)
- **Pre-Registration & Kill Criteria (K1–K5):** [PREREGISTRATION.md](PREREGISTRATION.md)
- **Automated Empirical Tables & JSON Summary:** [results/analysis_tables.md](results/analysis_tables.md) · [results/analysis_summary.json](results/analysis_summary.json)

---

## Headline Empirical Findings (5 SHA-256 Verified Models, 4 VLM Families, 2 Backbones)

| Model | VLM Family (LLM Backbone) | Blank Acuity $`\beta_0`$ ($R^2$) | Pure 3D $`\mathbf{U}_\perp`$ AUC (G0-3) | BLINK Rel. Depth | 3D Size Constancy (Conflict) | 2D Retinal Capture | H1 Clamp Best Persp. $`\Delta\lvert\%\rvert`$ (C2 $`t_{\text{pred}}`$, $p$, $n$) | K3 Acuity | Gated H2 Net vs. C6 (K2) |
|---|---|---:|---|---:|---:|---:|---|---:|---|
| `InternVL3-2B` | Family 2 (`Qwen2.5`) | 5.29 (0.992) | **0.873** (PASS) | 68.8% | **12.5%** | 59.4% | Corridor **+19.2%** (+2.53, $p=0.063, n=3$) | 1.006 (PASS) | ViT **+26.3% / +76.4%† / +46.8% / +74.7%** (`SURVIVES`) |
| `LLaVA-OV-0.5B` | Family 3 (`Qwen2`) | 0.31 (0.922) | **0.858** (PASS) | 50.0% | **53.1%** | 56.2% | Ponzo +9.3% (+4.33, $p=0.025, n=3$), Corr. +12.9% | 0.952 (PASS) | LLM Corr. +0.4%; Both ML +5.0% (`KILL_H2`) |
| `Pixtral-12B` | Family 4 (**`Mistral-12B`**) | 7.28 (0.995) | **0.812** (FAIL*) | 73.4% | **34.4%** | 68.8% | Ponzo +43.9% (+4.29, $p=0.025, n=3$, null base) | 0.998 (PASS) | LLM ML **+20.9%** (`KILL_H2`) |
| `Qwen2.5-VL-7B` | Family 1 (`Qwen2.5`) | 6.28 (0.997) | **0.886** (PASS) | 71.9% | **0.0%** | 96.9% | -0.6% / -19.8% (+0.87, $p=0.238, n=3$) | 1.024 (PASS) | LLM Ponzo **+122.8%**; ViT *quarantined* (`KILL_H2`) |
| `Qwen3-VL-4B` | Family 1-NextGen (`Qwen3`) | 3.18 (0.990) | **0.848** (FAIL*) | 84.4% | **0.0%** | 93.8% | Corridor +23.7% ($`\lambda=2`$: +46.3%*, $n=1$ C2) | 1.025 (PASS) | — *(wall-clock guard)* |

> *Caveats:* `FAIL*` on G0-3 indicates residual 2D size $R^2 > 0.05$: `Pixtral-12B` hits `0.0502` peak / `0.096` max window, and `Qwen3-VL-4B` hits `0.0779` peak / `0.295` max window (the latter's reduction in H1 Corridor is confounded). `†` Corridor C6 background control achieves `56.6%–72.6%` BG/inducer edge sparsity due to viewport geometry, vs. `100%` for Ponzo, Müller-Lyer, and Ebbinghaus ViT. `Qwen2.5-VL-7B` Stage-0 ViT H2 arms are quarantined due to a pre-fix `window_index` omission on global attention layers `[7,15,23,31]`. This has been fixed and regression-tested in `src/constancy_tax/vlm_adapter.py`.

### Four Core Discoveries
1. **Universal Depth-Representation vs. Readout-Usage Discrepancy (Extending `arXiv:2610.17976v1`):** All 5/5 VLMs linearly represent monocular 3D depth in causal visual-prefix tokens (`0.812–0.886 AUC`), with peak residual 2D pos $`R^2 \le 0.0096`$ and unembedding cosine $`\le 0.078`$. `3/5` pass strict G0-3 size-purity ($`\le 0.05`$). On the 64 evaluated `BLINK Relative_Depth` items per model, four of the five models scored `68.8%–84.4%` zero-shot accuracy; `LLaVA-OV-0.5B` scored `32/64` (`50.0%`). **However, 4/5 VLMs show virtually complete 2D retinal capture (`0.0%–34.4%` 3D accuracy vs. `87.5%–100.0%` congruent) on exact-pinhole 3D size-constancy conflict scenes.** Strong Gregory's Law fails K5 (`0/4` families) as the baseline 3D constancy premise itself is absent in 4/5 VLMs.
2. **Modest, Architecture-Dependent H1 Depth Coupling:** Our two-pass idempotent **Cached-Target Affine Clamp** (avoiding algebraic $`(1-\lambda)^m`$ multi-layer Householder cancellation) maintains blank acuity (`K3 = 0.952–1.025`, 5/5 PASS). It also gives modest reductions on classic negative-sign perspective illusions: `InternVL3-2B` Corridor `+19.2%` (predictive-$`t`$ $`t_{\text{pred}}=+2.53, p=0.063, n=3`$); `LLaVA-OV-0.5B` Ponzo `+9.3%` ($`t_{\text{pred}}=+4.33, p=0.025, n=3`$); and `Pixtral-12B` Ponzo `+43.9%` ($`t_{\text{pred}}=+4.29, p=0.025, n=3`$, albeit based on a null `-0.022 [-0.058, +0.014]` baseline). `Qwen3-VL-4B` Corridor shifts `+23.7% -> +46.3%`, though it is confounded by `0.20–0.30` window size-$`R^2`$ leakage.
3. **Architecture-Specific Pre-Merge ViT Attention-Hull & Touching-Feature Sensitivity (`K2` Kills Universal H2 in `3/4` Families):** Increasing the separation between Müller-Lyer arrowheads and Target A endpoints by `20 px` (`6.4 px` on Target B in Stage-0; fixed to `>= 20 px` on both bars in `stimuli.py`) reverses or collapses bias in 3/5 models (`Pixtral-12B` `-69.2%`; `InternVL3-2B` `-0.068 -> +0.069`; `Qwen2.5-VL-7B` `-0.077 -> +0.236`). Under strict H2 gating (excluding null baselines, collapsed fits, and worsening inducers), **`InternVL3-2B` is the only model satisfying K2**. It demonstrates ViT net reductions over C6 for **Ponzo `+26.3%`, Corridor `+76.4%†`, Müller-Lyer `+46.8%`, and Ebbinghaus `+74.7%`**. Relative to ViT C6, 3D constancy is `-4.2 pp` (matched-$`n=24`$). Conversely, `LLaVA-OV-0.5B`, `Pixtral-12B`, and `Qwen2.5-VL-7B` fail K2 (`K2_cross_family_kills_H2 = True`).
4. **Causal Raster-Order Asymmetry in Decoder-Only Masking:** For LLM-only H2 masking, 2/4 models display a negative Ponzo net-over-C6 reduction at $`\phi = 0^\circ`$, which flips strongly positive at $`\phi = 180^\circ`$ (`Pixtral-12B`: `-2.6% -> +20.7%`; `Qwen2.5-VL-7B`: `-57.3% -> +60.4%`). `LLaVA-OV-0.5B` hits the `-1.5` optimizer bound at $`0^\circ`$. Meanwhile, `InternVL3-2B` shows a positive net-over-C6 value at $`0^\circ`$ (`+11.1%`). These findings empirically support pre-merge bidirectional ViT masking.

---

## Publication Figures (300-DPI, Colorblind-Safe Okabe-Ito)

| Figure | Description |
|---|---|
| ![Figure 1](paper/figures/fig1_stimuli_and_psychometrics.png) | **Fig. 1:** Native 448px 6-family stimulus suite + 4-orientation counterbalanced psychometric curves and bound-censored orientation stability (`InternVL3-2B`). |
| ![Figure 2](paper/figures/fig2_depth_subspace_and_phantom.png) | **Fig. 2:** Stacked layer-wise pure 3D depth AUC vs. residual 2D position $R^2$ against true relative depth $`\ell / (L_{\text{tot}} - 1)`$ across all 5 models + frozen phantom depth differential ($`\pm 1`$ SE). |
| ![Figure 3](paper/figures/fig3_h1_constancy_tax_pareto.png) | **Fig. 3:** H1 Cached-Target Affine Clamp trajectories (Ponzo, Corridor, Müller-Lyer, Ebbinghaus + C2 random-null markers), 3D vs. 2D conflict accuracy ($`\pm 1`$ SE, $n=32$), and K3 blank acuity retention (`InternVL3-2B`). |
| ![Figure 4](paper/figures/fig4_h1_vs_h2_double_dissociation.png) | **Fig. 4:** H1 vs. H2 double-dissociation shootout including both LLM C6 and ViT C6 background controls + Ponzo raster-orientation stratification (`InternVL3-2B`). |
| ![Figure 5](paper/figures/fig5_cross_family_and_scaling.png) | **Fig. 5:** Cross-architecture baseline illusion profiles and the Universal Depth Encoding vs. 3D Size-Constancy Readout Gap across all 4 VLM families. |

---

## Repository Structure

```text
constancy-tax/
├── .github/workflows/ci.yml      # GitHub Actions CI (Python 3.10 & 3.12: no-torch check, pytest, manifests, privacy)
├── PREREGISTRATION.md            # Locked hypotheses, 7 controls (C1–C7), & kill criteria (K1–K5)
├── CITATION.cff                  # Citation metadata
├── pyproject.toml                # Package, GPU, & dev dependencies
├── configs/
│   ├── models.yaml               # Ungated VLM matrix & exact processor/mapper specs
│   └── experiment.yaml           # Declarative Stage-0 & Core experiment specification
├── src/constancy_tax/
│   ├── stimuli.py                # Deterministic 6-family 4-orientation stimulus & 3D pinhole engine
│   ├── token_mapper.py           # Exact per-architecture token mappers (Qwen/InternVL3/LLaVA-OV/Pixtral)
│   ├── psychometrics.py          # 4-way counterbalanced margin, NLS PSE fit, stratified bootstrap, raster stratification
│   ├── subspace.py               # Rank-exact triple-nuisance QR (r<=9) + INLP 3D depth U_perp + C2 nulls
│   ├── interventions.py          # Multi-layer Cached-Target Affine Clamp + 4D LLM & packed/dense ViT SDPA masks
│   ├── datasets_ext.py           # Ungated DA-2K, CV-Bench-3D, BLINK, & HallusionBench loaders
│   ├── vlm_adapter.py            # Unified white-box VLM adapter with eager calibration & native SDPA hooks
│   ├── runner.py                 # Resumable wall-clock-guarded burst runner & manifest emitter
│   └── manifests.py              # SHA-256 artifact manifests & privacy/secret hygiene scanner (incl. PNG metadata)
├── scripts/
│   ├── analyze_results.py        # Torch-free SHA-256 verification, unbiased CIs, K1–K5 verdicts, JSON & Markdown tables
│   └── generate_paper_figures.py # 300-DPI Okabe-Ito publication figure generator (paper/figures/fig1..fig5.png)
├── results/
│   ├── <model_key>/              # Immutable SHA-256 signed JSON/NPZ outputs for all 5 models
│   ├── manifests/                # 5 per-model + 1 master SHA-256 manifest (41/41 files verified)
│   ├── analysis_summary.json     # Machine-readable 5-model analysis summary
│   └── analysis_tables.md        # Publication Markdown tables (Tables 1–5)
├── paper/
│   ├── constancy_tax.md          # Complete publication-grade manuscript
│   └── figures/                  # Rendered 300-DPI PNG figures (fig1..fig5)
└── tests/                        # CPU unit, adversarial edge-case, analysis, figure & static-hygiene tests
```

---

## Verification & Reproducibility

### 1. Local CPU Verification (0 GPU / 0 Downloads)
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

### 2. Re-Run SHA-256 Verification, Analysis Tables, & 300-DPI Figures (No PyTorch Required)
```bash
.venv/bin/python scripts/analyze_results.py \
  --results-dir results \
  --summary-out results/analysis_summary.json \
  --markdown-out results/analysis_tables.md

.venv/bin/python scripts/generate_paper_figures.py \
  --results-dir results \
  --figures-dir paper/figures \
  --anchor-model internvl3_2b
```

### 3. Re-Run a Single-Model GPU Evaluation (Resumable)
```bash
python3 -m constancy_tax.runner \
  --model-key internvl3_2b \
  --stage stage0 \
  --models-config configs/models.yaml \
  --results-dir results \
  --max-wall-sec 1900 \
  --resume
```

---

## AI Involvement & Transparency Disclosure

This repository and paper were developed with **heavy AI involvement** across idea generation, literature analysis, experimental design, code development, remote GPU management, statistical verification, figure generation, adversarial auditing, and writing and editing. The work was directed, supervised, and approved for release by the human author. All quantitative claims come from executed code and SHA-256 verified manifests in `results/`.

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
