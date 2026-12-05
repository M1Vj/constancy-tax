# CONSTANCY-TAX

**The Constancy Tax in Silicon: Testing Gregory's Law Against 2D Attention-Hull Leakage Across Vision-Language Architectures**

[![Tests](https://img.shields.io/badge/tests-108%20passing-brightgreen)](#verification--reproducibility)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Pre-Registered](https://img.shields.io/badge/protocol-CONSTANCY--TAX%20v1.1-informational)](PREREGISTRATION.md)

**CONSTANCY-TAX** is a pre-registered, white-box causal mechanistic interpretability suite pitting Richard Gregory's (1963) *Inappropriate Constancy-Scaling Law* (**H1**) against *2D Attention-Hull Leakage* (**H2**) and *Layer-Separated Dual Mechanism* (**H3**) across four Vision-Language Model (VLM) families and two LLM backbones (`Qwen` and `Mistral`).

- **Manuscript:** [paper/constancy_tax.md](paper/constancy_tax.md)
- **Pre-Registration & Kill Criteria (K1–K5):** [PREREGISTRATION.md](PREREGISTRATION.md)
- **Automated Empirical Tables & JSON Summary:** [results/analysis_tables.md](results/analysis_tables.md) · [results/analysis_summary.json](results/analysis_summary.json)

---

## Headline Empirical Findings (5 SHA-256 Verified Models, 4 VLM Families, 2 Backbones)

| Model | VLM Family (LLM Backbone) | Blank Acuity $\beta_0$ ($R^2$) | Pure 3D $\mathbf{U}_\perp$ Val AUC | BLINK Rel. Depth | 3D Size Constancy (Conflict) | 2D Retinal Capture | H1 Clamp Best Perspective $\Delta|\%|$ (C2 $z$) | K3 Acuity Retention | H2 Pre-Merge ViT / LLM Net vs. C6 |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `Qwen2.5-VL-7B` | Family 1 (`Qwen2.5`) | 6.28 (0.997) | **0.886** | 71.9% | **0.0%** | 96.9% | -0.6% / -19.8% (+1.01$\sigma$) | 1.024 (PASS) | LLM Ponzo **+122.8%**; ViT Corridor **+155.9%** |
| `Qwen3-VL-4B` | Family 1-NextGen (`Qwen3`) | 3.18 (0.990) | **0.848** | 84.4% | **0.0%** | 93.8% | Corridor **+23.7%** ($\lambda=2$: **+46.2%**) | 1.025 (PASS) | — *(wall-clock guard)* |
| `InternVL3-2B` | Family 2 (`Qwen2.5`) | 5.29 (0.992) | **0.873** | 68.8% | **12.5%** | 59.4% | Ponzo +7.3% (+2.89$\sigma$), Corridor **+19.2%** (+2.93$\sigma$) | 1.006 (PASS) | ViT **+26.3% / +76.4% / +46.8% / +74.7%** (0 Tax) |
| `LLaVA-OV-0.5B` | Family 3 (`Qwen2`) | 0.31 (0.922) | **0.858** | 50.0% | **53.1%** | 56.2% | Ponzo +9.3% (**+5.00$\sigma$**), Corridor +12.9% | 0.952 (PASS) | LLM Ebbinghaus **+132.6%**; ViT P/C +414%/+378% |
| `Pixtral-12B` | Family 4 (**`Mistral-12B`**) | 7.28 (0.995) | **0.812** | 73.4% | **34.4%** | 68.8% | Ponzo **+43.9%** (**+4.95$\sigma$**, $\lambda=2$ sign flip!) | 0.998 (PASS) | LLM ML **+20.9%**, Ebbinghaus **+81.4%** |

### Four Core Discoveries
1. **Universal Depth-Representation vs. Readout-Usage Gap (Extending `arXiv:2610.17976v1`):** All 5/5 models linearly encode clean monocular 3D depth in causal visual-prefix tokens (`0.812–0.886 AUC`, residual 2D pos $R^2 \le 0.0096$, unembedding cosine $\le 0.078$) and score `68.8%–84.4%` zero-shot on `BLINK Relative_Depth`, **yet 4/5 models exhibit near-total 2D retinal capture (`0.0%–34.4%` 3D accuracy vs. `87.5%–100.0%` congruent) on exact-pinhole 3D size-constancy conflict scenes**. Strong Gregory's Law fails K5 (`0/4` families) because the baseline 3D constancy premise itself is absent in 4/5 VLMs.
2. **Real, Null-Exceeding Partial Depth Coupling:** Our two-pass idempotent **Cached-Target Affine Clamp** (fixing algebraic $(1-\lambda)^m$ multi-layer Householder cancellation) yields statistically specific ($+2.89\sigma\text{--}+5.00\sigma$ above C2 random orthogonal nulls), acuity-preserving (`K3 = 0.952–1.025`, 5/5 PASS) reductions on human-like perspective illusions (`Pixtral-12B` Ponzo `+43.9%` & $\lambda=2$ sign flip; `InternVL3-2B` Corridor `+19.2%`; `Qwen3-VL-4B` Corridor `+23.7%` $\to$ `+46.2%` at $\lambda=2$; `LLaVA-OV-0.5B` Ponzo/Corridor `+9.3%/+12.9%`) while sparing non-depth Ebbinghaus.
3. **2D Local-Feature & Pre-Merge ViT Attention-Hull Dominance:** Detaching Müller-Lyer arrowheads by a single patch (`20 px`) destroys or sign-flips the illusion in 3/5 models (`Pixtral-12B` `-69%`, `InternVL3-2B` and `Qwen2.5-VL-7B` full sign flip). Pre-merge bidirectional ViT Attention-Hull masking on `InternVL3-2B` collapses all 4 illusions over matched-sparsity background controls C6 (**`+26.3%` Ponzo, `+76.4%` Corridor, `+46.8%` Müller-Lyer, `+74.7%` Ebbinghaus**) with **zero Constancy Tax** (`+4.2 pp` 3D constancy).
4. **4/4 Universal Causal Raster-Order Asymmetry:** Across 4/4 models with LLM-only H2 masking, Ponzo reduction at $\phi = 0^\circ$ is consistently negative (`-1.8%` to `-20.0%`) due to causal top-to-bottom decoding, flipping positive at $\phi = 180^\circ$ in 3/4 models (`+13.6%` to `+33.6%`)—proving why pre-merge bidirectional ViT masking is indispensable.

---

## Publication Figures

| Figure | Description |
|---|---|
| ![Figure 1](paper/figures/fig1_stimuli_and_psychometrics.png) | **Fig. 1:** Deterministic 6-family stimulus suite + 4-orientation counterbalanced psychometric PSE curves (`internvl3_2b`). |
| ![Figure 2](paper/figures/fig2_depth_subspace_and_phantom.png) | **Fig. 2:** Layer-wise pure 3D depth subspace $\mathbf{U}_\perp^{(\ell)}$ ROC-AUC vs. residual 2D $R^2$ across all 5 models + frozen phantom depth differential on flat 2D illusions. |
| ![Figure 3](paper/figures/fig3_h1_constancy_tax_pareto.png) | **Fig. 3:** H1 Cached-Target Affine Clamp trajectory ($\lambda \in \{0, 1, 2\}$), 3D vs. 2D conflict accuracy, and K3 blank-canvas metric acuity retention. |
| ![Figure 4](paper/figures/fig4_h1_vs_h2_double_dissociation.png) | **Fig. 4:** H1 vs. H2 double-dissociation shootout + causal raster-orientation stratification ($\phi \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$). |
| ![Figure 5](paper/figures/fig5_cross_family_and_scaling.png) | **Fig. 5:** Cross-architecture illusion profiles and the Universal 3D Depth vs. Constancy Readout-Usage Gap across all 4 VLM families. |

---

## Repository Structure

```text
constancy-tax/
├── PREREGISTRATION.md            # Locked hypotheses, 7 controls (C1–C7), & kill criteria (K1–K5)
├── CITATION.cff                  # Citation metadata
├── pyproject.toml                # Package & dev dependencies
├── configs/
│   ├── models.yaml               # Ungated VLM matrix & exact processor/mapper specs
│   └── experiment.yaml           # Psychometric, subspace, H1, H2, & Stage-0 parameters
├── src/constancy_tax/
│   ├── stimuli.py                # Deterministic 6-family 4-orientation stimulus & 3D pinhole engine
│   ├── token_mapper.py           # Exact per-architecture token mappers (Qwen/InternVL3/LLaVA-OV/Pixtral)
│   ├── psychometrics.py          # 4-way counterbalanced margin, NLS PSE fit, cluster bootstrap, Stage-0 gates
│   ├── subspace.py               # Rank-exact triple-nuisance QR (r<=9) + INLP 3D depth U_perp + C2 nulls
│   ├── interventions.py          # Cached-Target Affine Clamp (P0-1) + 4D LLM & packed/dense ViT SDPA masks
│   ├── datasets_ext.py           # Ungated DA-2K, CV-Bench-3D, BLINK, & HallusionBench loaders
│   ├── vlm_adapter.py            # Unified white-box VLM adapter with eager calibration & native SDPA hooks
│   ├── runner.py                 # Resumable wall-clock-guarded burst runner & manifest emitter
│   └── manifests.py              # SHA-256 artifact manifests & privacy/secret hygiene scanner
├── scripts/
│   ├── analyze_results.py        # SHA-256 verification, K1–K5 verdicts, JSON summary & Markdown tables
│   ├── generate_paper_figures.py # Publication figure generator (paper/figures/fig1..fig5.png)
│   └── launch_colab_burst.py     # Generic remote GPU burst launcher (external lease broker path via CLI)
├── results/
│   ├── <model_key>/              # Verified JSON/NPZ outputs for all 5 models
│   ├── manifests/                # Per-model + master SHA-256 manifests
│   ├── analysis_summary.json     # Machine-readable 5-model analysis summary
│   └── analysis_tables.md        # Publication Markdown tables (Tables 1–5)
├── paper/
│   ├── constancy_tax.md          # Complete publication-grade manuscript
│   └── figures/                  # Rendered 300-DPI PNG figures (fig1..fig5)
└── tests/                        # 108 CPU unit & adversarial edge-case tests
```

---

## Verification & Reproducibility

### 1. Local CPU Verification (0 GPU / 0 Downloads)
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

### 2. Re-Run SHA-256 Verification, Analysis Tables, & Figures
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

### 3. Re-Run a Remote GPU Model Burst (Resumable)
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

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
