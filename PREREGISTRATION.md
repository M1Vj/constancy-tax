# Pre-Registration: CONSTANCY-TAX v1.1

**Title:** *The Constancy Tax in Silicon: Testing Gregory's Law Against 2D Attention-Hull Leakage Across Vision-Language Architectures*  
**Version:** 1.1 (Pre-Registered Hardening Specifications Locked Prior to GPU Execution)  
**Pre-Registration Date:** 2026-12-04 (Locked Prior to GPU Allocation)  
**Compute Envelope:** Planned `<= 236.0 CU` / Hard Cap `330.0 CU` (Atomic `<= 40`-min resumable bursts via isolated GPU leases)

---

## 1. Hypotheses & Double-Dissociation Shootout

This work tests Richard Gregory's (1963) *Inappropriate Constancy-Scaling Law* against an architectural *2D Attention-Hull Leakage* alternative across open-weight vision-language models (VLMs):

- **H1 (Gregory's Law: The Constancy Tax Conservation Trade-Off):**
  VLMs represent monocular depth in a prompt-decoupled, triple-nuisance-orthogonalized visual-token subspace $`\mathbf{U}_{\perp}^{(\ell)} \in \mathbb{R}^{d \times k}`$. Training uses strictly non-illusory 3D scenes (`DA-2K`, `CV-Bench-3D`, and procedural pinhole 3D scenes), with zero illusion exposure. On flat 2D perspective illusions (Ponzo, Corridor, and Müller-Lyer), $`\mathbf{U}_{\perp}^{(\ell)}`$ generates a systematic phantom depth differential $`\Delta \hat{z}_{\text{phantom}}^{(\ell)}`$ that predicts continuous 4-orientation psychometric bias $`\mu_{\text{PSE}}`$. Causally clamping $`\mathbf{U}_{\perp}^{(\ell)}`$ to neutral ($`\lambda = 1`$) decreases 2D perspective illusion bias $`|\mu_{\text{PSE}}|`$ while degrading real 3D physical size constancy (the *Constancy Tax*). Reflection ($`\lambda = 2`$) shifts or inverts the perspective illusion without damaging non-depth Ebbinghaus illusions or blank-canvas pixel acuity ($`\beta_0`$).
- **H2 (2D Attention-Hull Leakage: Non-Gregory Architectural Artifact):**
  Ablating $`\mathbf{U}_{\perp}^{(\ell)}`$ ($`\lambda = 1`$) impairs real 3D depth perception (`BLINK Relative_Depth`) and 3D size constancy, yet leaves 2D geometric illusion bias $`\mu_{\text{PSE}}`$ unchanged. Instead, causally masking directed visual attention edges from inducer tokens to target tokens ($`\mathcal{T}_{A,B} \leftarrow \mathcal{I}`$) collapses Ponzo, Corridor, Müller-Lyer, **and** non-depth Ebbinghaus bias while preserving 3D physical size constancy.
- **H3 (Layer-Separated Dual Mechanism):**
  Pre-merge ViT and early local attention-hull leakage drive non-perspective Ebbinghaus and touching-fin Müller-Lyer bias. Perspective Corridor and Ponzo biases are driven by mid-to-late LLM $`\mathbf{U}_{\perp}^{(\ell)}`$, which incurs the Constancy Tax trade-off.

---

## 2. Locked Methodological Specifications (v1.1)

### 2.1 Multi-Layer Cached-Target Affine Clamp (Eliminating Involution Cancellation)
Successive application of $`(\mathbf{I}_d - \lambda \mathbf{U}_\perp^{(\ell)} (\mathbf{U}_\perp^{(\ell)})^\top)`$ across $`m = |\mathcal{L}^*|`$ residual-stream layers scales the retained depth coordinate by $`(1-\lambda)^m`$. Even-length windows cancel $`\lambda=2`$ back to $+1$ and collapse $`\lambda \in \{0.5, 1.5\}`$ exponentially. Rather than using naive cumulative reflection, we apply the **Cached-Target Affine Clamp**:
1. **Pass 1 (Clean Cache):** For edited visual tokens $`i \in \mathcal{V}_{\text{edit}}`$ and every $`\ell \in \mathcal{L}^*`$, record $`\mathbf{z}_{\text{clean},i}^{(\ell)} = (\mathbf{U}_\perp^{(\ell)})^\top (\mathbf{h}_{\text{clean},i}^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)})`$.
2. **Pass 2 (Idempotent Multi-Layer Clamp):** For every $`\ell \in \mathcal{L}^*`$, replace only the current $`\mathbf{U}_\perp^{(\ell)}`$ component with $`(1 - \lambda)\mathbf{z}_{\text{clean},i}^{(\ell)}`$:

```math
\mathbf{h}_i'^{(\ell)} = \mathbf{h}_i^{(\ell)} - \mathbf{U}_\perp^{(\ell)} (\mathbf{U}_\perp^{(\ell)})^\top (\mathbf{h}_i^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)}) + (1 - \lambda)\,\mathbf{U}_\perp^{(\ell)} \mathbf{z}_{\text{clean},i}^{(\ell)}, \qquad \lambda \in \{0, 0.5, 1.0, 1.5, 2.0\}.
```
Verified by 0-CU unit tests for $`|\mathcal{L}^*| \in \{1, 2, 3, 4\}`$ and all $`\lambda \in [0, 2]`$. It preserves the centered norm $`\|\mathbf{h}' - \boldsymbol{\mu}_0\|_2`$ at $`\lambda = 2`$, and on `Qwen3-VL-8B-Instruct` it enforces $`\ell \ge 3`$ post-DeepStack.

### 2.2 Exact Per-Architecture Coordinate-to-Token Mapping & 32B Consolidation
- `Qwen/Qwen2.5-VL-{3B,7B,32B}-Instruct`: $448^2$ image size, `patch=14`, `merge=2` $`\to`$ $`32\times 32=1024`$ pre-merge ViT tokens ($`2\times 2`$ merge-block order) and $`16\times 16=256`$ LLM visual tokens. Stage-5 32B uses `HF_HUB_ENABLE_HF_TRANSFER=1` with `bs=2..4`. Runs are grouped into `3–4 × 40m` bursts.
- `Qwen/Qwen3-VL-8B-Instruct`: $448^2$ image size, `patch=16`, `merge=2` $`\to`$ $`28\times 28=784`$ ViT tokens and $`14\times 14=196`$ LLM visual tokens. It requires `transformers >= 4.57` and a direct non-thinking assistant prefix (no `enable_thinking` branch), with strictly $`\ell \ge 3`$ enforced post-DeepStack (`[8, 16, 24]`).
- `OpenGVLab/InternVL3-8B-hf`: $448^2$ image size, `patch=14`, `merge=2`. Set up using `GotOcr2ImageProcessorFast(crop_to_patches=False, max_patches=1)` (NOT `max_num=1`) $`\to`$ $1025$ ViT tokens (CLS + $`32\times 32`$) and $256$ LLM visual tokens.
- `llava-hf/llava-onevision-qwen2-7b-ov-hf`: $384^2$ image size, `patch=14` ($`27\times 27`$ base grid). This is dynamically confirmed by matching against the actual emitted visual token count: either `1485` (`729` base + `27 × 28` AnyRes grid with `image_newline`) or `729` (base-only).
- `mistral-community/pixtral-12b`: $448^2$ image size, `patch=16`, `merge=1` $`\to`$ $`28\times 28=784`$ ViT tokens and **`28 × 29 = 812`** LLM visual tokens. This happens because `[IMG_BREAK]`/`[IMG_END]` row-break tokens sit at column `28`, and they are strictly excluded from target, inducer, and background partitions.
- `Depth-Anything/DA-2K`: Pool $`3\times 3`$-patch neighborhoods around annotated points. The primary matched-$`y`$ filter is $`|y_1 - y_2| < 0.05H`$, with an automatic fallback band of $`|y_1 - y_2| < 0.10H`$ applied if fewer than 150 pairs survive.

### 2.3 Fixed Nuisance-Basis Rank/Symmetry & H2 Pre-Merge ViT / Raster-Stratified LLM Masking
- **Nuisance QR Basis (`r_nuis <= 9`):** Fit single-object $`\bar{\mathbf{h}}_i \mapsto (x_i, y_i)`$ [2] and $`\log L_i`$ [1], plus pairwise contrasts $`\boldsymbol{\Delta h}_{AB} \mapsto (\Delta x, \Delta y)`$ [2] and $`\log(L_A/L_B)`$ [1]. Combine pooled single+pairwise RGB [3] on blank-canvas 2D pairs, then apply reduced QR (`r_nuis <= 9`).
- **H2 Pre-Merge Bidirectional ViT Masking + LLM Raster Stratification:** ViT layers `(b)/(c)` apply explicit pre-merge bidirectional additive float masks (with packed `cu_seqlens` + `window_index` support for Qwen2.5-VL/Qwen3-VL). LLM-only masking `(a)` is stratified by raster orientation $`\phi \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}`$, paired with matched-sparsity neutral background controls ($`\mathcal{T}_{A,B} \leftarrow \mathcal{B}_{\text{rand}}`$).

---

## 3. Late-2026 Literature Differentiation

Beyond past black-box illusion benchmarks (`arXiv:2611.27242v1`, `2506.05765v2`, `2412.18613v2`, `2603.29428v1`, `2605.08841v1`), behavioral constancy probes (`2502.10273v3`), and static 3D/position-code diagnostics (`2611.39740v2`, `2611.14060v1`, `2612.03353v1`), we contrast CONSTANCY-TAX directly with three closely related mid/late-2026 studies:
1. **`arXiv:2610.17976v1` (Zou & Marttinen, Oct 2026: *Seeing Depth but Choosing Cues in Vision-Language Models*):** Builds depth-cue conflicts (apparent size and vertical position), decodes depth order from visual tokens when VLM answers default to 2D cues, and runs object-level visual-token depth write-back interventions. **Differentiation:** While `2610.17976v1` examines *depth judgments corrupted by 2D cues* (`2D cues -> depth answer`), CONSTANCY-TAX tests the **converse Gregory's Law mechanism** (`3D monocular depth subspace -> 2D metric PSE warps on flat illusions`) against 2D Attention-Hull leakage and real 3D physical size constancy in a causal framework. In addition, the readout-vs-usage gap in `2610.17976v1` further sharpens the split between H1 and H2. Even if a VLM accurately encodes depth in $`\mathbf{U}_\perp^{(\ell)}`$, causal intervention is necessary to see whether that depth representation actually drives 2D length illusions.
2. **`arXiv:2608.22916v1` (Wang & Xu, Aug 2026: *Knowing Isn't Always Saying: When Do Spatial Encodings Reach Answers in Vision-Language Models?*):** Examines the disconnect between internal visual representations and verbalized VLM responses. Our causal-prefix extraction and forced-choice log-odds PSE method directly tests internal vs. behavioral coupling without CoT confounds.
3. **`arXiv:2607.27747v2` (Zhao et al., Jul 2026: *Can LVLMs Uncover the Truth Behind Visual Illusions? An Analysis of Perceptual and Reasoning Capabilities*):** Assesses LVLM illusion behavior and perceptual-vs-knowledge failures on classic illusions. CONSTANCY-TAX rules out memorization by fitting continuous 4-orientation parametric PSE curves and running white-box causal surgery.

---

## 4. Pre-Registered Binary Kill Criteria

- **Stage-0 Early Kill-Gates:**
  - **G0-1 (Blank Acuity):** $`\beta_0 \ge 4.0`$; $`R^2 \ge 0.85`$; $`|\mu_{\text{PSE,ctrl}}| \le 0.04`$; and blinded $`|\Delta\ell_{\text{blind}}| < 0.02`$.
  - **G0-2 (Orientation-Invariant Illusion):** $`\ge 2/3`$ depth-cued families have $`|\bar{\mu}_{\text{PSE}}| \ge 0.05`$. The cluster-bootstrapped 95% CI excludes `0`, and sign stays consistent across $`\ge 3/4`$ orientations. (If $`|\bar{\mu}_{\text{PSE}}| < 0.03`$ across all families even when $`\beta_0 \ge 4.0`$, pivot to a rigorous negative-result empirical study.)
  - **G0-3 (Depth Subspace Purity):** Held-out 3D relative-depth AUC $`\ge 0.72`$ AND residual 2D pos $`R^2 \le 0.05`$ and size $`R^2 \le 0.05`$.
- **Full-Study Criteria (K1–K5):**
  - **K1 (Falsifies H1):** Should $`\lambda=1`$ ablation drop real 3D depth AUC by $`\ge 15`$ pp and 3D constancy by $`\ge 12`$ pp, yet cut Ponzo/Corridor $`|\mu_{\text{PSE}}|`$ by $`<25\%`$ while $`\lambda=2`$ fails to invert sign, H1 is falsified.
  - **K2 (Falsifies H2):** Should Attention-Hull masking cut illusion $`|\mu_{\text{PSE}}|`$ by $`<20\%`$ over matched-sparsity background control across $`\ge 3/4`$ families, H2 is falsified.
  - **K3 (Blank Acuity Preservation):** For any H1 claim to be valid, it is necessary that $`\beta_0(\lambda)/\beta_0(0) \ge 0.85`$.
  - **K4 (Double-Dissociation Specificity):** Reject Gregory-specific depth mediation if $`\mathbf{U}_\perp`$ ablation shifts non-depth Ebbinghaus by $`\ge 80\%`$ as much as perspective illusions while Ebbinghaus shows near-zero phantom depth.
  - **K5 (Cross-Family Generality):** VLM-general claims must replicate across $`\ge 3/4`$ families, including non-Qwen `Pixtral-12B`.
