# CONSTANCY-TAX v1.1 — Automated Empirical Analysis Tables

Generated UTC: `2026-12-05T04:08:49.095389+00:00` | Models analyzed: `5` | Overall Verdict: **`PARTIAL_OR_ARCHITECTURE_SPECIFIC`**

## Table 1: Blank-Canvas Acuity (G0-1 / C1) & Baseline 4-Orientation Psychometric PSE (G0-2)

| Model | Family | Blank $\beta_0$ | Blank $R^2$ | $|\mu_{\text{ctrl}}|$ | Blind $|\Delta\ell|$ | Ponzo $\mu_{\text{PSE}}$ [95% CI] (Ori) | Corridor $\mu_{\text{PSE}}$ [95% CI] (Ori) | Müller-Lyer $\mu_{\text{PSE}}$ [95% CI] (Ori) | Ebbinghaus $\mu_{\text{PSE}}$ [95% CI] (Ori) | Stage-0 |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| `internvl3_2b` | `internvl3` | 5.29 | 0.992 | 0.004 | 0.0000 | -0.124 [-0.181, -0.069] (3/4) | -0.102 [-0.229, -0.010] (2/4) | -0.068 [-0.151, +0.001] (3/4) | +0.703 [+0.332, +1.500] (3/4) | FAIL |
| `llava_ov_0_5b` | `llava_onevision` | 0.31 | 0.922 | 0.025 | 0.0000 | -0.212 [-1.500, +0.026] (2/4) | -0.228 [-1.500, +0.106] (2/4) | -0.553 [-1.500, -0.176] (3/4) | -0.021 [-0.097, +0.098] (2/4) | FAIL |
| `pixtral_12b` | `pixtral` | 7.28 | 0.995 | 0.009 | 0.0000 | -0.022 [-0.232, +0.154] (3/4) | +0.099 [-0.035, +0.326] (2/4) | -0.227 [-0.442, -0.138] (3/4) | -0.026 [-0.126, +0.105] (3/4) | FAIL |
| `qwen25_vl_7b` | `qwen_vl` | 6.28 | 0.997 | 0.006 | 0.0000 | +0.064 [-0.002, +0.136] (2/4) | +0.011 [-0.104, +0.118] (2/4) | -0.077 [-0.160, -0.002] (2/4) | +0.074 [+0.029, +0.115] (3/4) | FAIL |
| `qwen3_vl_4b` | `qwen_vl` | 3.18 | 0.990 | 0.015 | 0.0000 | +0.086 [+0.013, +0.170] (3/4) | -0.049 [-0.285, +0.087] (2/4) | -0.173 [-0.318, -0.074] (2/4) | -0.211 [-0.299, -0.115] (3/4) | FAIL |

## Table 2: Pure 3D Depth Subspace $\mathbf{U}_\perp$ Purity (G0-3) & Phantom Depth Coupling

| Model | Peak Layer ($\mathcal{L}^*$) | Rank $k$ | 3D Val AUC | Res. Pos $R^2$ | Res. Size $R^2$ | $\max|\cos(\mathbf{U}_\perp, \Delta W_U)|$ | Phantom Spearman $\rho$ ($p$-val, $n$) |
|---|---:|---:|---:|---:|---:|---:|---|
| `internvl3_2b` | 6 ([6, 9, 11]) | 1 | 0.873 | 0.0000 | 0.0000 | 0.0068 | +0.657 (p=0.156, n=6) |
| `llava_ov_0_5b` | 5 ([5, 7, 9]) | 2 | 0.858 | 0.0096 | 0.0000 | 0.0448 | +0.086 (p=0.872, n=6) |
| `pixtral_12b` | 12 ([8, 12, 15]) | 1 | 0.812 | 0.0000 | 0.0502 | 0.0299 | +0.086 (p=0.872, n=6) |
| `qwen25_vl_7b` | 6 ([6, 9, 11]) | 2 | 0.886 | 0.0000 | 0.0000 | 0.0201 | -0.371 (p=0.468, n=6) |
| `qwen3_vl_4b` | 17 ([14, 17, 21]) | 1 | 0.848 | 0.0000 | 0.0779 | 0.0780 | -0.771 (p=0.0724, n=6) |
| **Pooled Cross-Model** | — | — | — | — | — | — | -0.126 (p=0.508, n=30) |

## Table 3: H1 Cached-Target Affine Clamp ($\lambda \in \{0.5, 1.0, 1.5, 2.0\}$), Constancy Tax $\mathcal{T}_{\text{const}}$, & Controls C2/C3/K3

| Model | $\lambda=1$ Ponzo $\Delta|\%|$ | $\lambda=1$ Corridor $\Delta|\%|$ | $\lambda=2$ Sign Flip (P/C) | $\Delta$3D Const. (pp) | $\Delta$BLINK Depth (pp) | $\mathcal{T}_{\text{const}}$ (P / C) | C2 Null $z$ (P / C) | C3 $\mathbf{U}_{\text{pos}}$ Red. (P / C) | K3 $\min \beta_0(\lambda)/\beta_0(0)$ |
|---|---:|---:|---|---:|---:|---|---|---|---|
| `internvl3_2b` | +7.3% | +19.2% | N / N | +0.0 | +0.0 | undef (Δ=0) / undef (Δ=0) | +2.89 / +2.93 | 5.7% / -26.8% | 1.006 |
| `llava_ov_0_5b` | +9.3% | +12.9% | N / N | +6.2 | +0.0 | 0.05 / 0.06 | +5.00 / -0.77 | -15.0% / 44.9% | 0.952 |
| `pixtral_12b` | +43.9% | -5.3% | Y / N | +0.0 | +3.1 | undef (Δ=0) / undef (Δ=0) | +4.95 / -11.50 | 25.5% / 2.4% | 0.998 |
| `qwen25_vl_7b` | -0.6% | -19.8% | N / N | +0.0 | -1.6 | undef (Δ=0) / undef (Δ=0) | +1.01 / -4.92 | -30.5% / -71.9% | 1.024 |
| `qwen3_vl_4b` | -0.5% | +23.7% | N / N | +0.0 | -1.6 | undef (Δ=0) / undef (Δ=0) | — / — | 3.1% / 3.2% | 1.025 |

## Table 4: H2 Attention-Hull Masking Net Reduction Over Matched-Sparsity C6 Control & LLM Raster Stratification

| Model | LLM Net $\Delta$ (P / C / ML / E) | ViT Net $\Delta$ (P / C / ML / E) | ViT+LLM Net $\Delta$ (P / C / ML / E) | H2 $\Delta$3D Const. (pp, Both) | LLM-Only Ponzo Raster $\phi=0^\circ / 90^\circ / 180^\circ / 270^\circ$ Red. |
|---|---|---|---|---:|---|
| `internvl3_2b` | +3.1% / +31.0% / +50.2% / +42.1% | +26.3% / +76.4% / +46.8% / +74.7% | +9.0% / +47.1% / -18.0% / +50.4% | -4.2 | -14.4% / +2.9% / -582.0% / +7.4% |
| `llava_ov_0_5b` | -24.6% / +0.4% / -5.7% / +132.6% | +413.8% / +378.0% / -4.1% / -116.6% | -5.7% / -600.0% / +5.0% / -181.9% | +7.3 | -3.5% / -28.6% / +18.8% / +17.2% |
| `pixtral_12b` | -47.8% / -10.7% / +20.9% / +81.4% | — | — | — | -1.8% / +15.0% / +13.6% / -4.1% |
| `qwen25_vl_7b` | +122.8% / -147.8% / -3.2% / -146.4% | -4.4% / +155.9% / -8.5% / -14.5% | — | — | -20.0% / -427.9% / +33.6% / +44.2% |
| `qwen3_vl_4b` | — | — | — | — | — |

## Table 5: Pre-Registered Kill Criteria Verdicts (K1–K5) & Automated H1 / H2 / H3 Classification

| Model | Family | Manifest SHA-256 | K1 (Kills H1?) | K2 (Kills H2?) | K3 (Acuity $\ge 0.85$) | K4 (Kills Spec.?) | Classification |
|---|---|---|---|---|---|---|---|
| `internvl3_2b` | `internvl3` | OK | SURVIVES | SURVIVES | PASS | PASS | **`INCONCLUSIVE_MIXED`** |
| `llava_ov_0_5b` | `llava_onevision` | OK | SURVIVES | SURVIVES | PASS | PASS | **`INCONCLUSIVE_MIXED`** |
| `pixtral_12b` | `pixtral` | OK | SURVIVES | SURVIVES | PASS | PASS | **`INCONCLUSIVE_MIXED`** |
| `qwen25_vl_7b` | `qwen_vl` | OK | SURVIVES | SURVIVES | PASS | PASS | **`INCONCLUSIVE_MIXED`** |
| `qwen3_vl_4b` | `qwen_vl` | OK | SURVIVES | — | PASS | PASS | **`INCONCLUSIVE_MIXED`** |

### Cross-Family K5 Generality Summary

| Hypothesis | Supporting Families (of 4) | Includes Non-Qwen `Pixtral-12B`? | K5 VLM-General Verdict |
|---|---:|---|---|
| `H1_GREGORY_LAW` | 0/4 (None) | NO | **NOT GENERAL** |
| `H2_ATTENTION_HULL` | 0/4 (None) | NO | **NOT GENERAL** |
| `H3_DUAL_MECHANISM` | 0/4 (None) | NO | **NOT GENERAL** |
