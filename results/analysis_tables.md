# CONSTANCY-TAX v1.1 — Automated Empirical Analysis Tables

Generated UTC: `2026-12-05T04:45:54.865490+00:00` | Models analyzed: `5` | Overall Verdict: **`PARTIAL_OR_ARCHITECTURE_SPECIFIC`**

## Table 1: Blank-Canvas Acuity (G0-1 / C1) & Baseline 4-Orientation Psychometric PSE (G0-2)

| Model | Family | Blank $`\beta_0`$ | Blank $R^2$ | $`\lvert\mu_{\text{ctrl}}\rvert`$ | Blind $`\lvert\Delta\ell\rvert`$ | Ponzo $`\mu_{\text{PSE}}`$ [95% CI] (Ori) | Corridor $`\mu_{\text{PSE}}`$ [95% CI] (Ori) | Müller-Lyer $`\mu_{\text{PSE}}`$ [95% CI] (Ori) | Ebbinghaus $`\mu_{\text{PSE}}`$ [95% CI] (Ori) | Stage-0 |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| InternVL3-2B | `internvl3` | 5.29 | 0.992 | 0.004 | 0.0000 | -0.124 [-0.176, -0.080] (3/4) | -0.102 [-0.152, -0.056] (2/4) | -0.068 [-0.148, -0.011] (3/4) | +0.703 [+0.535, +1.032] (3/4) | PASS* (raw: FAIL) |
| LLaVA-OV-0.5B | `llava_onevision` | 0.31 | 0.922 | 0.025 | 0.0000 | -0.212 [-0.301, -0.097] (2/4) | -0.228 [-0.924, -0.067] (2/4) | -0.553 [-1.500, -0.267] (3/4) | -0.021 [-0.064, +0.030] (2/4) | FAIL |
| Pixtral-12B | `pixtral` | 7.28 | 0.995 | 0.009 | 0.0000 | -0.022 [-0.058, +0.014] (3/4) | +0.099 [+0.055, +0.140] (2/4) | -0.227 [-0.267, -0.175] (3/4) | -0.026 [-0.049, +0.004] (3/4) | FAIL |
| Qwen2.5-VL-7B | `qwen_vl` | 6.28 | 0.997 | 0.006 | 0.0000 | +0.064 [+0.018, +0.110] (2/4) | +0.011 [-0.020, +0.041] (2/4) | -0.077 [-0.103, -0.052] (2/4) | +0.074 [+0.045, +0.106] (3/4) | FAIL |
| Qwen3-VL-4B | `qwen_vl` | 3.18 | 0.990 | 0.015 | 0.0000 | +0.086 [+0.064, +0.108] (3/4) | -0.049 [-0.093, -0.011] (2/4) | -0.173 [-0.230, -0.112] (2/4) | -0.211 [-0.255, -0.170] (3/4) | FAIL |

> *Table 1 Note:* 95% CIs are recomputed offline using the stratified log-ratio cluster bootstrap matched to the orientation-averaged point estimator (0 point-outside-CI violations). `PASS* (raw: FAIL)` on InternVL3-2B reflects passing G0-1, G0-2 (`ponzo`, `muller_lyer`), and G0-3 under unbiased stratified CIs, whereas the raw on-disk Stage-0 log recorded `FAIL` under the pre-fix un-averaged bootstrap.

## Table 2: Pure 3D Depth Subspace $`\mathbf{U}_\perp`$ Purity (G0-3) & Phantom Depth Coupling

| Model | Peak Layer ($`\mathcal{L}^*`$) | Rank $k$ | 3D Val AUC | Peak Pos $R^2$ | Peak Size $R^2$ (Max Win.) | G0-3 | $`\max\lvert\cos(\mathbf{U}_\perp, \Delta W_U)\rvert`$ | Phantom Spearman $`\rho`$ ($`p`$-val, $n$) |
|---|---:|---:|---:|---:|---:|---|---:|---|
| InternVL3-2B | 6 ([6, 9, 11]) | 1 | 0.873 | 0.0000 | 0.0000 (0.000) | PASS | 0.0068 | +0.657 (p=0.156, n=6) |
| LLaVA-OV-0.5B | 5 ([5, 7, 9]) | 2 | 0.858 | 0.0096 | 0.0000 (0.013) | PASS | 0.0448 | +0.086 (p=0.872, n=6) |
| Pixtral-12B | 12 ([8, 12, 15]) | 1 | 0.812 | 0.0000 | 0.0502 (0.096) | FAIL | 0.0299 | +0.086 (p=0.872, n=6) |
| Qwen2.5-VL-7B | 6 ([6, 9, 11]) | 2 | 0.886 | 0.0000 | 0.0000 (0.000) | PASS | 0.0201 | -0.371 (p=0.468, n=6) |
| Qwen3-VL-4B | 17 ([14, 17, 21]) | 1 | 0.848 | 0.0000 | 0.0779 (0.295) | FAIL | 0.0780 | -0.771 (p=0.0724, n=6) |
| **Pooled Cross-Model** | — | — | — | — | — | — | — | -0.126 (p=0.508, n=30) |

## Table 3: H1 Cached-Target Affine Clamp ($`\lambda \in \{1, 2\}`$), Constancy Tax $`\mathcal{T}_{\text{const}}`$, & Controls C2/C3/K3

| Model | $`\lambda=1`$ Ponzo $`\Delta\lvert\%\rvert`$ | $`\lambda=1`$ Corridor $`\Delta\lvert\%\rvert`$ | $`\lambda=2`$ Sign Flip (P/C) | 3D Const. Drop (Base$`-`$Int., pp) | BLINK Depth Drop (Base$`-`$Int., pp) | $`\mathcal{T}_{\text{const}}`$ (P / C) | C2 Null $`t_{\text{pred}}`$ ($p$, $n$) P / C | C3 $`\mathbf{U}_{\text{pos}}`$ Red. (P / C) | K3 $`\min \beta_0(\lambda)/\beta_0(0)`$ |
|---|---:|---:|---|---:|---:|---|---|---|---|
| InternVL3-2B | +7.3% | +19.2% | N / N | +0.0 | +0.0 | undef (<52%) / undef (<52%) | +2.50 (p=0.065, n=3) / +2.53 (p=0.063, n=3) | +5.7% / -26.8% | 1.006 |
| LLaVA-OV-0.5B | +9.3% | +12.9% | N / N | +6.2 | +0.0 | 0.05 / 0.06 | +4.33 (p=0.025, n=3) / -0.67 (p=0.714, n=3) | -15.0% / +44.9% | 0.952 |
| Pixtral-12B | +43.9% | -5.3% | Y / N | +0.0 | +3.1 | undef (<52%) / undef (<52%) | +4.29 (p=0.025, n=3) / -9.96 (p=0.995, n=3) | +25.5% / +2.4% | 0.998 |
| Qwen2.5-VL-7B | -0.6% | -19.8% | N / N | +0.0 | -1.6 | undef (<52%) / undef (<52%) | +0.87 (p=0.238, n=3) / -4.26 (p=0.975, n=3) | -30.5% / -71.9% | 1.024 |
| Qwen3-VL-4B | -0.5% | +23.7% | N / N | +0.0 | -1.6 | undef (<52%) / undef (<52%) | — (n=1) / — (n=1) | +3.1% / +3.2% | 1.025 |

## Table 4: H2 Attention-Hull Masking (Gated Net Reduction Over C6, Matched-n 3D Constancy & Raster Stratification)

| Model | LLM Gated Net $`\Delta`$ (P / C / ML / E) | ViT Gated Net $`\Delta`$ (P / C / ML / E) | ViT+LLM Gated Net $`\Delta`$ (P / C / ML / E) | Matched-$`n`$ ($n=24$) 3D Const. Ind.$`-`$C6 (LLM / ViT, pp) | LLM Ponzo Raster Net-over-C6 ($`\phi=0^\circ / 90^\circ / 180^\circ / 270^\circ`$) |
|---|---|---|---|---|---|
| InternVL3-2B | n/a / +31.0% / +50.2% / +42.1% | +26.3% / +76.4% / +46.8% / +74.7% | +9.0% / +47.1% / n/a / +50.4% | +0.0 / -4.2 | +11.1% / -62.7% / -16.0% / -4.7% |
| LLaVA-OV-0.5B | n/a / +0.4% / n/a / n/a | n/a / n/a / n/a / n/a | n/a / n/a / +5.0% / n/a | -4.2 / -16.7 | -0.0% / +74.8% / +18.5% / +62.6% |
| Pixtral-12B | n/a / -10.7% / +20.9% / n/a | — | — | +0.0 / — | -2.6% / +21.5% / +20.7% / +36.0% |
| Qwen2.5-VL-7B | +122.8% / n/a / -3.2% / n/a | quarantined* | — | +4.2 / quar.* | -57.3% / -132.6% / +60.4% / +42.1% |
| Qwen3-VL-4B | — | — | — | — | — |

> *Notes:* `n/a` denotes families failing H2 gating (null/small baseline $`|\mu_{\text{base}}|<0.05`$ or CI crossing 0, collapsed/bound-censored fit $R^2<0.50$ or $`|\mu|\ge 1.49`$, or non-positive raw inducer reduction). `quarantined*`: `Qwen2.5-VL-7B` Stage-0 ViT arms are excluded due to a pre-fix `window_index` omission on global attention layers `[7,15,23,31]` (fixed in `src/constancy_tax/vlm_adapter.py`). Corridor C6 background control achieves `56.6%–72.6%` BG/inducer edge sparsity due to corridor viewport geometry (vs. `100%` on Ponzo/Müller-Lyer/Ebbinghaus ViT).

## Table 5: Pre-Registered Kill Criteria Verdicts (K1–K5) & Automated H1 / H2 / H3 Classification

| Model | Family | Manifest SHA-256 | K1 (Kills H1?) | K2 (Kills H2?) | K3 (Acuity $`\ge 0.85`$) | K4 (Kills Spec.? / Ebb:Persp Ratio) | Classification |
|---|---|---|---|---|---|---|---|
| InternVL3-2B | `internvl3` | OK | SURVIVES | SURVIVES | PASS | PASS (0.47, nz=F) | **`INCONCLUSIVE_MIXED`** |
| LLaVA-OV-0.5B | `llava_onevision` | OK | SURVIVES | KILL_H2 | PASS | PASS (9.99, nz=F) | **`INCONCLUSIVE_MIXED`** |
| Pixtral-12B | `pixtral` | OK | SURVIVES | KILL_H2 | PASS | PASS (0.94, nz=F) | **`INCONCLUSIVE_MIXED`** |
| Qwen2.5-VL-7B | `qwen_vl` | OK | SURVIVES | KILL_H2 | PASS | PASS (0.86, nz=F) | **`INCONCLUSIVE_MIXED`** |
| Qwen3-VL-4B | `qwen_vl` | OK | SURVIVES | — | PASS | PASS (0.08, nz=T) | **`INCONCLUSIVE_MIXED`** |

### Cross-Family K5 Generality Summary

| Hypothesis | Supporting Families (of 4) | Includes Non-Qwen `Pixtral-12B`? | K5 VLM-General Verdict |
|---|---:|---|---|
| `H1_GREGORY_LAW` | 0/4 (None) | NO | **NOT GENERAL** |
| `H2_ATTENTION_HULL` | 0/4 (None) | NO | **NOT GENERAL** |
| `H3_DUAL_MECHANISM` | 0/4 (None) | NO | **NOT GENERAL** |
