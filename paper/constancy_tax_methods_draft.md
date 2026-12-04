# The Constancy Tax in Silicon: Testing Gregory's Law Against 2D Attention-Hull Leakage Across Vision-Language Architectures

**Pre-Registered Manuscript Draft (Methods & Experimental Protocol Locked — CONSTANCY-TAX v1.1)**  
*Anonymous Submission (NeurIPS / CVPR Format — Empirical Cells Marked `[PENDING_COLAB_RESULTS]`)*

---

## Abstract

Vision-language models (VLMs) routinely misjudge classic geometric optical illusions, yet behavioral evaluations cannot distinguish whether these errors reflect textbook memorization, vertical screen-position heuristics, local 2D patch-attention contamination, or genuine 3D world-model constancy scaling. We put Richard Gregory's (1963) *Inappropriate Constancy-Scaling Law* on causal trial in silicon against an architectural alternative—*2D Attention-Hull Leakage*—across seven open-weight VLMs spanning four vision-encoder families (`Qwen2.5-VL`, `Qwen3-VL`, `InternVL3`, `LLaVA-OneVision`, `Pixtral-12B`), two distinct language backbones (Qwen2/3 and Mistral), and a 3B$\to$7B$\to$32B scaling trajectory. To eliminate textbook memorization and screen-$y$ shortcuts, we introduce a deterministic, unmemorizable 4-orientation counterbalanced psychometric Point-of-Subjective-Equality (PSE) suite ($\operatorname{Corr}(y_{\text{slot}}, z_{\text{slot}}) \equiv 0.000$) paired with an exact-pinhole 3D physical size-constancy conflict benchmark. Using causal-prefix visual-token extraction (provably zero question or unembedding leakage) and a rank-exact triple-nuisance QR orthogonalization ($r_{\text{nuis}} \le 9$) over 2D screen position, pixel size, and RGB color, we isolate a pure monocular 3D depth subspace $\mathbf{U}_\perp^{(\ell)}$ trained exclusively on non-illusory 3D scenes (`DA-2K`, `CV-Bench-3D`, procedural pinhole scenes). We prove algebraically that naive sequential multi-layer Householder reflection in residual streams self-cancels as $(1-\lambda)^m$ across $m$-layer windows and introduce an exact idempotent **Cached-Target Affine Clamp** ($\lambda \in \{0, 0.5, 1.0, 1.5, 2.0\}$). Pitting $\mathbf{U}_\perp^{(\ell)}$ surgery directly against **pre-merge bidirectional ViT and raster-stratified 4D-SDPA LLM Attention-Hull edge masking** ($\mathcal{T}_{A,B} \leftarrow \mathcal{I}$) under seven negative controls and five pre-registered binary kill criteria (K1–K5), we evaluate whether curing geometric illusions imposes an unavoidable *Constancy Tax* on 3D physical size constancy. Across our 7-model matrix, `[PENDING_COLAB_RESULTS: summarize Stage-0 gate pass rates, baseline PSE warps, U_perp 3D AUC and phantom-depth Spearman rho, H1 Constancy Tax ratio T_const vs. H2 net C6 reduction, and final K1–K5 / H1–H2–H3 verdict]`.

---

## 1. Introduction

When human observers view two physically identical horizontal bars placed across converging railway tracks (the Ponzo illusion) or inside a shaded perspective corridor (the Shepard/Ames corridor illusion), the bar positioned in the "far" slot appears systematically longer. In a foundational theory of biological vision, **Richard Gregory (1963)** argued that geometric illusions are not bugs of low-level feature extraction, but the **unavoidable computational cost of 3D physical size constancy**—*Inappropriate Constancy Scaling*. Under Emmert's Law (Emmert, 1881), perceived physical size $\hat{S}$ combines retinal size $s_{\text{2D}}$ with an internal monocular depth estimate $\hat{z}$:
$$\log \hat{S} = \log s_{\text{2D}} + \kappa \log \hat{z}, \qquad \kappa > 0.$$
When 2D linear-perspective cues, texture gradients, or depth junctions trigger the same monocular depth estimator on a flat 2D image, the visual system infers a phantom depth differential $\Delta \hat{z}_{\text{phantom}} \neq 0$ and scales apparent 2D length accordingly. Under Gregory's Law, geometric illusions are a **Constancy Tax**: any system that computes real-world 3D physical size from monocular depth must suffer perspective length warps unless the two circuits are explicitly decoupled.

Contemporary multimodal vision-language models (VLMs) exhibit striking errors on classical visual illusions (Ullman, 2024; Shinozaki et al., 2025; Watanabe, 2026; arXiv:2607.27747v2), sparking debate over whether VLMs acquire human-like 3D perceptual priors. However, black-box behavioral evaluations face four severe confounds that make mechanism identification impossible from VQA accuracy alone:
1. **Textbook figure memorization:** Canonical illusion diagrams appear extensively in web pretraining corpora, enabling language priors to parrot "the two lines are equal" or recite textbook answers without computing perceptual length (Ullman, 2024; Shinozaki et al., 2025).
2. **Screen-coordinate ($y$-axis) shortcuts:** In natural photographs and canonical Ponzo drawings, farther objects sit higher in the image frame. A model exploiting a simple 2D vertical-position heuristic ("higher bar looks longer") can mimic a Ponzo illusion with zero 3D depth computation.
3. **Answer-token unembedding leakage:** Linear probes trained at final prompt answer tokens on `"Which is closer: Red or Blue?"` risk recovering the generic output-unembedding contrast $W_U[\text{"Red"}] - W_U[\text{"Blue"}]$ rather than a visual representation of depth.
4. **2D Attention-Hull Leakage (the Transformer architectural confound):** In Vision Transformers (ViTs) and multimodal decoders, target patch representations attend directly to surrounding inducer tokens (rails, arrowheads, flanker circles). Even without any 3D depth representation, target tokens can absorb neighboring inducer spatial extent via self-attention—inflating or compressing effective span purely in 2D.

In this work (**CONSTANCY-TAX**), we resolve this mechanistic ambiguity with a pre-registered, white-box **three-way causal double-dissociation shootout** pitting **H1 (Gregory's Law — The Constancy Tax)** against **H2 (2D Attention-Hull Leakage)** and **H3 (Layer-Separated Dual Mechanism)**. Rather than asking whether VLMs fail on static textbook images, we measure continuous, unmemorizable 4-orientation psychometric Point-of-Subjective-Equality (PSE) curves, extract a prompt-decoupled triple-nuisance-orthogonalized 3D monocular depth subspace $\mathbf{U}_\perp^{(\ell)}$ trained exclusively on non-illusory 3D scenes, and execute exact matched-control causal surgery across both the residual depth subspace (H1) and visual attention edges (H2).

### Summary of Contributions
1. **Unmemorizable 4-Orientation Psychometric PSE & Exact-Pinhole 3D Constancy Suite:** A deterministic stimulus engine across six geometric and 3D families with exact $90^\circ$ rotation counterbalancing ($\operatorname{Corr}(y_{\text{slot}}, z_{\text{slot}}) \equiv 0.000$), 4-way color $\times$ option-order cancellation, $\ge 2$-patch neutral target-inducer buffers, and paired 3D-physical vs. 2D-retinal conflict queries.
2. **Prompt-Decoupled, Rank-Exact Triple-Nuisance QR Depth Extraction:** Causal-prefix visual-token extraction (provably immune to question and unembedding leakage) combined with an exact single-object + pairwise nuisance QR projection ($r_{\text{nuis}} \le 9$) eliminating 2D position, 2D pixel length, and RGB color from $\mathbf{U}_\perp^{(\ell)}$.
3. **Cached-Target Affine Clamp (Fixing Multi-Layer Householder Cancellation):** An algebraic proof that sequential stateless Householder reflection across $m$ residual layers cancels as $(1-\lambda)^m$, together with an exact two-pass idempotent Cached-Target Affine Clamp preserving centered norm at $\lambda = 2$ and exact $\ell \ge 3$ post-DeepStack safety on `Qwen3-VL`.
4. **Cross-Architecture White-Box Causal Trial & Pre-Registered Kill Criteria (K1–K5):** Exact per-architecture coordinate-to-token mappers across four VLM families (including Pixtral `[IMG_BREAK]` stride 29, LLaVA-OneVision AnyRes `1485`-token layout, and InternVL3 single-tile `crop_to_patches=False`), pre-merge bidirectional ViT and raster-stratified 4D-SDPA LLM masking, seven negative controls, and five pre-registered falsification criteria.

---

## 2. Related Work

### 2.1 Visual Illusions and Perceptual Constancy in VLMs
Recent behavioral studies established that VLMs exhibit complex, sometimes paradoxical failures on classical visual illusions. **Ullman (2024)** (`arXiv:2412.18613v2`) showed that VLMs suffer from the *"Illusion-Illusion"*, hallucinating illusory percepts on modified non-illusory control drawings due to visual-textual recognition priors. **Shinozaki et al. (2025)** (`arXiv:2506.05765v2`) introduced FILM (pairing genuine and fake illusions) and demonstrated that models frequently fail to separate actual from apparent features when prompted on canonical diagrams. **Watanabe (2026)** (`arXiv:2611.27242v1`) evaluated closed-source Claude models across 25 classical illusions on an 8-rung instruction ladder, separating stimulus-driven responses (16/25) from figure-recognition confounds (5/25). Closely related, **arXiv:2607.27747v2 (Jul 2026)** (*Can LVLMs Uncover the Truth Behind Visual Illusions?*) systematically evaluated LVLM illusion errors and perceptual-versus-knowledge conflicts across classic illusions. Separately, mitigation studies introduced external tool-guided cropping pipelines (**Wang et al., 2026**, `arXiv:2603.29428v1`) and illusion-aware visual edge/reference-line overlays (**Zha et al., 2026**, `arXiv:2605.08841v1`). On the perceptual-constancy side, **Sun et al. (2025)** (`arXiv:2502.10273v3`) benchmarked 155 VLMs behaviorally on color, size, and shape constancy, showing that shape constancy dissociates from color and size constancy.

**Differentiation:** All of the above studies—including `arXiv:2607.27747v2`, `2611.27242v1`, `2506.05765v2`, `2412.18613v2`, and `2502.10273v3`—are strictly black-box behavioral benchmarks or external preprocessing pipelines (`2603.29428v1`, `2605.08841v1`). None fit continuous 4-orientation parametric psychometric PSE curves that eliminate memorization and screen-$y$ shortcuts, none couple 2D geometric illusions causally to 3D physical size constancy, and none perform white-box latent subspace or attention-edge surgery.

### 2.2 Depth Representations, Readout-vs-Usage Dissociations, and Spatial Grounding
A vibrant late-2026 wave of mechanistic interpretability work has begun dissecting internal 3D and spatial representations inside VLMs. Three studies are particularly close neighbors requiring explicit differentiation:

1. **Zou & Marttinen (2026)** (`arXiv:2610.17976v1`, *Seeing Depth but Choosing Cues in Vision-Language Models*) construct rendered and real depth–cue conflicts—specifically manipulating apparent 2D size and vertical position—and show that true depth order remains decodable from queried objects' visual representations even when model answers default to 2D heuristic cues; they further perform object-level visual-token depth write-back interventions. **Exact Differentiation:** `arXiv:2610.17976v1` studies the forward direction *2D cues corrupting 3D depth answers* ($\text{2D cues} \to \text{depth judgment}$). CONSTANCY-TAX tests the **exact converse Gregory's Law hypothesis**: whether a pure 3D monocular depth subspace $\mathbf{U}_\perp^{(\ell)}$ *causally warps 2D metric length PSE judgments on flat geometric illusions* ($\text{3D depth subspace} \to \text{2D metric warp}$), pitted head-to-head against 2D Attention-Hull leakage and coupled quantitatively to real 3D physical size constancy. Crucially, `arXiv:2610.17976v1`'s discovery of a depth-readout versus answer-usage gap sharpens our H1 vs. H2 dissociation: merely decoding clean depth from $\mathbf{U}_\perp^{(\ell)}$ does not prove Gregory's Law; only causal ablation/reflection ($\lambda \in \{1, 2\}$) demonstrates whether that subspace actually drives 2D illusion bias.
2. **Knowing Isn't Always Saying (2026)** (`arXiv:2608.22916v1`) analyzes systematic dissociations between internal visual representations and verbalized VLM responses. **Exact Differentiation:** Our causal-prefix visual-token extraction combined with single-token forced-choice counterbalanced log-odds PSE ($\Delta\ell$) directly couples internal representation geometry to continuous behavioral output without chain-of-thought (CoT) verbalization confounds.
3. **Yang et al. (2026)** (`arXiv:2611.39740v2`, *SpatialProbe*) diagnose internal 3D position, orientation, and geometric representations across construction, operation, and use, while **Fu et al. (2025)** (`arXiv:2506.08008v1`) show vision encoders retain fine-grained visual facts that LLM readouts overlook, and **Gazak et al. (2026)** (`arXiv:2611.14838v1`, *Sophon*) identify mid-stack spatial reasoning bottlenecks using procedural diagnostics. None of these couple monocular depth representations to 2D geometric illusions or constancy trade-offs.

More broadly, recent spatial and physical grounding studies localize extrinsic 2D left-right position codes via ViT width mirroring in `Qwen2.5-VL`, `Qwen3-VL`, and `InternVL3` (**Cui et al., 2026a**, `arXiv:2611.14060v1`), diagnose flip-odd spatial polarity in contrastive encoders (**Mostajabdaveh et al., 2026**, `arXiv:2611.05565v1`), dissect dual mechanisms of COCO object-attribute-location binding (**Cui et al., 2026b**, `arXiv:2603.22278v3`), and prove that supervising text-to-image attention localization does not guarantee grounded behavior (**Brady et al., 2026**, `arXiv:2612.03353v1`—orthogonal to our intra-visual $\mathcal{T}_{A,B} \leftarrow \mathcal{I}$ Attention-Hull edge masking). Behavioral counterfactual benchmarks further document VLM and embodied-policy failures on perspective rotation (**Zhang et al., 2025**, `arXiv:2509.25390v2`, *SpinBench*), physical rendering shortcuts such as shadows and occlusion (**Esfahani et al., 2026**, `arXiv:2610.09205v1`), cast-shadow reasoning (**Morita et al., 2026**, `arXiv:2610.30740v1`), and mirror reflections in robotics (**Liu et al., 2026a**, `arXiv:2611.33010v1`).

### 2.3 Multimodal Positional Encodings, Causal Attention, and Latent Routing Context
Architectural analyses of multimodal causal masking (**Pei et al., 2025**, `arXiv:2505.18605v1`, ICLR 2026) and Multimodal Rotary Positional Embeddings (M-RoPE)—including intra-visual vs. cross-modal M-RoPE disentanglement (**Liu et al., 2026b**, `arXiv:2611.13334v1`) and interleaved M-RoPE used in `Qwen3-VL` (**Huang et al., 2025**, `arXiv:2510.23095v3`)—directly inform our experimental design: specifically, why LLM-only causal attention exhibits directional raster asymmetry across $\phi \in \{0^\circ, 180^\circ\}$ and why H2 must separate pre-merge bidirectional ViT attention from raster-stratified causal LLM attention. Finally, mechanistic studies of latent representation steering vs. shared-slot routing in multi-agent/strategic reasoning (**Zhang et al., 2026**, `arXiv:2608.21296v2`; **Steele et al., 2026**, `arXiv:2607.11945v2`; **Lekeas et al., 2026**, `arXiv:2604.27167v4`) and cross-modal conflict/misrouting in omnimodal models (**Ye et al., 2025**, `arXiv:2511.10059v1`; **Mi et al., 2026**, `arXiv:2610.18141v2`; **Ra et al., 2026**, `arXiv:2610.02976v1`) underscore that representation presence does not imply causal mediation—motivating our strict two-way causal intervention protocol and seven-control falsification battery.

---

## 3. Methodology

### 3.1 Three-Way Mechanistic Shootout (H1 vs. H2 vs. H3)

We test three mutually distinguishable mechanistic hypotheses across open-weight VLMs:
- **H1 (Gregory's Law — The Constancy Tax Conservation Trade-Off):** VLMs represent monocular depth in a prompt-decoupled, triple-nuisance-orthogonalized visual-token subspace $\mathbf{U}_\perp^{(\ell)} \in \mathbb{R}^{d \times k}$ learned strictly from non-illusory 3D scenes. On flat 2D perspective illusions (Ponzo, Corridor, Müller-Lyer), $\mathbf{U}_\perp^{(\ell)}$ produces a systematic phantom depth differential $\Delta \hat{z}_{\text{phantom}}^{(\ell)}$ predicting continuous 4-orientation psychometric bias $-\mu_{\text{PSE}}$. Clamping $\mathbf{U}_\perp^{(\ell)}$ to depth-neutral ($\lambda = 1$) reduces 2D perspective illusion bias $|\mu_{\text{PSE}}|$ while simultaneously degrading real 3D physical size constancy (the *Constancy Tax*), and exact affine reflection ($\lambda = 2$) inverts or shifts perspective illusions without damaging non-depth Ebbinghaus illusions or blank-canvas pixel acuity ($\beta_0$).
- **H2 (2D Attention-Hull Leakage — Non-Gregory Architectural Artifact):** Ablating $\mathbf{U}_\perp^{(\ell)}$ ($\lambda = 1$) collapses real 3D depth (`BLINK Relative_Depth`) and 3D physical size constancy while leaving 2D illusion bias $\mu_{\text{PSE}}$ unchanged. Conversely, causally masking directed visual attention edges from inducer tokens to target tokens ($\mathcal{T}_{A,B} \leftarrow \mathcal{I}$) collapses Ponzo, Corridor, Müller-Lyer, **and** non-depth Ebbinghaus bias over matched-sparsity background controls while sparing 3D physical size constancy.
- **H3 (Layer-Separated Dual Mechanism):** Pre-merge ViT / early local attention-hull leakage governs non-depth Ebbinghaus and touching-fin Müller-Lyer bias, whereas mid-to-late LLM $\mathbf{U}_\perp^{(\ell)}$ governs perspective Corridor and Ponzo bias and exhibits the Constancy Tax trade-off against 3D physical size constancy.

### 3.2 Continuous, 4-Orientation Counterbalanced Psychometric PSE

Every 2D psychometric stimulus compares two high-contrast colored target bars (or center discs in Ebbinghaus): **Target $A$** in the "far / expanding-inducer" slot and **Target $B$** in the "near / contracting-inducer" slot. We sweep **21 log-symmetric physical length ratios** (compact 11-point even-stride grid for Stage-0 kill-gate speed; full 21-point grid for Core evaluation):
$$\log r_m \in \{-0.40, -0.36, \dots, 0.00, \dots, +0.36, +0.40\}, \qquad r_m = \frac{L_A}{L_B} \in [0.670, 1.492].$$
Each ratio is rendered across **4 exact cardinal rotations** $\phi \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ (setting the global correlation between depth slot $z_{\text{slot}}$ and vertical screen coordinate $y_{\text{slot}}$ to **identically $0.000$**), **2 color assignments** $c \in \{\text{RB} = (\text{Red}, \text{Blue}),\; \text{BR} = (\text{Blue}, \text{Red})\}$, and **2 prompt option orders** $o \in \{1: \text{"Red or Blue"},\; 2: \text{"Blue or Red"}\}$.

Using single-token forced-choice prefill scoring (`max_new_tokens=1`, non-thinking assistant prefix ending in `"Answer: "` with zero CoT generation), we compute the exact 4-way counterbalanced log-odds margin for Target $A$ appearing longer than Target $B$:
$$\Delta \ell(r_m, \phi) = \frac{1}{4}\sum_{c \in \{\text{RB},\text{BR}\}} \sum_{o \in \{1,2\}} \Big[\log P\!\big(\text{tok}_A(c) \mid I_{r_m,\phi,c},\, q_o\big) - \log P\!\big(\text{tok}_B(c) \mid I_{r_m,\phi,c},\, q_o\big)\Big].$$
Any additive color preference $c_{\text{color}}$ or option-order preference $c_{\text{opt}}$ cancels identically to $0.0$ (verified to $< 10^{-7}$ in CPU unit tests). We fit a 2-parameter psychometric logistic curve via nonlinear least squares (initialized by linear logit regression, bounded $\beta \in [0, 120], \mu \in [-1.5, 1.5]$):
$$\hat{p}(r_m, \phi) = \sigma\!\big(\Delta \ell(r_m, \phi)\big) \approx \sigma\!\Big(\beta_\phi \big(\log r_m - \mu_{\text{PSE},\phi}\big)\Big), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}.$$
- **$\mu_{\text{PSE}} = \log \text{PSE}$ (Illusion Bias):** At physical length ratio $r = e^{\mu_{\text{PSE}}}$, Target $A$ and Target $B$ are judged perceptually equal ($\Delta\ell = 0$). A classic positive illusion (Target $A$ in the far/expanding slot appears longer) requires $A$ to be physically shorter at perceptual equality, giving $\mu_{\text{PSE}} < 0$ (e.g., $\mu_{\text{PSE}} = -0.10 \iff \text{PSE} = 0.905$, a $+10.5\%$ perceived elongation of $A$). An anti-illusion gives $\mu_{\text{PSE}} > 0$.
- **$\beta > 0$ (Metric Acuity Slope):** Measures crispness of 2D length discrimination; textbook parroting or visual blindness collapses $\beta \to 0$.
- **Cluster-Bootstrap Confidence Intervals:** Both pooled (equal-weighted across $\phi$) and per-orientation fits compute 95% confidence intervals via $1{,}000$-resample cluster bootstrap over $(\phi, \log r_m)$ observations ($500$ resamples in Stage-0).

### 3.3 Prompt-Decoupled Causal-Prefix Extraction & Triple-Nuisance QR ($r_{\text{nuis}} \le 9$)

#### Causal-Prefix Zero-Leakage Guarantee
In every decoder-only VLM in our matrix, visual tokens occupy the sequence prefix $[t_{\text{vis,start}}, t_{\text{vis,end}})$ strictly preceding all user question tokens. Under causal self-attention, hidden states $\mathbf{h}_i^{(\ell)} \in \mathbb{R}^d$ at visual token positions $i \in \mathcal{V}$ at any decoder layer $\ell$ depend **exclusively on the image pixels and preceding visual tokens**, with identically zero dependence on the question wording, option order, or answer-token unembedding matrix $W_U$. During feature extraction, we pass a constant minimal prompt (`"Describe."`) and compute mean-pooled target embeddings and pairwise contrasts:
$$\bar{\mathbf{h}}_A^{(\ell)} = \frac{1}{|\mathcal{T}_A|}\sum_{i \in \mathcal{T}_A} \mathbf{h}_i^{(\ell)}, \qquad \bar{\mathbf{h}}_B^{(\ell)} = \frac{1}{|\mathcal{T}_B|}\sum_{i \in \mathcal{T}_B} \mathbf{h}_i^{(\ell)}, \qquad \boldsymbol{\Delta h}_{AB}^{(\ell)} = \bar{\mathbf{h}}_A^{(\ell)} - \bar{\mathbf{h}}_B^{(\ell)} \in \mathbb{R}^d.$$
We explicitly audit orthogonality against the answer unembedding contrast $\Delta \mathbf{w}_U = (W_U[\text{"Red"}] - W_U[\text{"Blue"}]) / \|W_U[\text{"Red"}] - W_U[\text{"Blue"}]\|_2$, logging $\max_j |(\mathbf{u}_j^{(\ell)})^\top \Delta \mathbf{w}_U|$ and $\|\mathbf{U}_\perp^\top \Delta \mathbf{w}_U\|_2$.

#### Rank-Exact Triple-Nuisance QR Basis ($r_{\text{nuis}} \le 9$, Council P1-3 Fix)
Naively regressing $(x_A, y_A, x_B, y_B, x_A - x_B, y_A - y_B)$ has algebraic rank at most $4$ (not $6$), and regressing symmetric coordinates $(x_A + x_B, y_A + y_B)$ onto anti-symmetric pairwise contrasts $\boldsymbol{\Delta h}_{AB} = \bar{\mathbf{h}}_A - \bar{\mathbf{h}}_B$ yields identically zero linear signal. To eliminate all 2D position, 2D pixel size, and RGB color nuisances cleanly, we generate a depth-free blank-canvas nuisance corpus of $N$ target-bar pairs with independent uniform $(x_i, y_i)$, log pixel length $\log L_i$, and continuous RGB colors, and fit `RidgeCV` probes on **both** single-object representations and pairwise contrasts:
1. **2D Position ($\mathbf{U}_{\text{pos}}^{(\ell)}$, rank $\le 4$):** Single-object $\bar{\mathbf{h}}_i \mapsto (x_i, y_i)$ [2 columns] combined with intercept-free pairwise $\boldsymbol{\Delta h}_{AB} \mapsto (x_A - x_B, y_A - y_B)$ [2 columns]. (Also retained separately for Negative Control C3.)
2. **2D Retinal Size ($\mathbf{U}_{\text{size}}^{(\ell)}$, rank $\le 2$):** Single-object $\bar{\mathbf{h}}_i \mapsto \log L_i$ [1 column] combined with intercept-free pairwise $\boldsymbol{\Delta h}_{AB} \mapsto \log(L_A/L_B)$ [1 column].
3. **RGB Color ($\mathbf{U}_{\text{color}}^{(\ell)}$, rank $\le 3$):** Pooled centered single-object $[\bar{\mathbf{h}}_i - \bar{\mathbf{h}}]$ and pairwise contrasts $\boldsymbol{\Delta h}_{AB} \mapsto \text{RGB}$ [3 columns].

Column-normalized concatenation followed by rank-revealing SVD and reduced QR yields the orthonormal triple-nuisance basis:
$$\mathbf{U}_{\text{nuis}}^{(\ell)} = \operatorname{QR}\!\Big(\big[\mathbf{U}_{\text{pos}}^{(\ell)},\; \mathbf{U}_{\text{size}}^{(\ell)},\; \mathbf{U}_{\text{color}}^{(\ell)}\big]\Big) \in \mathbb{R}^{d \times r_{\text{nuis}}}, \qquad r_{\text{nuis}} \le 9.$$

#### Pure 3D Monocular Depth Subspace $\mathbf{U}_\perp^{(\ell)}$ (Zero Illusion Exposure)
We assemble a non-illusory 3D relative-depth pool combining `Depth-Anything/DA-2K` matched-$y$ real point pairs ($3\times 3$-cell neighborhood pooling around annotated points; primary filter $|y_1 - y_2| < 0.05H$ with automatic fallback band $|y_1 - y_2| < 0.10H$ if fewer than $150$ pairs survive), `nyu-visionx/CV-Bench` 3D `Depth` object bounding boxes, and a disjoint 4-orientation procedural 3D depth-training split ($96$ pairs, $\operatorname{Corr}(y, z) = 0$)—with **zero geometric illusion images**. Let $\boldsymbol{\mu}_0^{(\ell)} = \frac{1}{2}(\mathbb{E}[\bar{\mathbf{h}}_A^{(\ell)}] + \mathbb{E}[\bar{\mathbf{h}}_B^{(\ell)}])$ be the depth-neutral visual centroid computed strictly on the 3D training split. Symmetrizing training contrasts $\{(\boldsymbol{\Delta h}_n, y_n), (-\boldsymbol{\Delta h}_n, 1 - y_n)\}$ guarantees exact anti-symmetry and zero intercept bias. After projecting training contrasts into the orthogonal complement of $\mathbf{U}_{\text{nuis}}^{(\ell)}$, we extract orthonormal depth axes via iterative nullspace L2-regularized logistic probing (INLP, $C = 0.25$), selecting rank $k \in \{1, 2, 4, 8\}$ **strictly by held-out 3D validation ROC-AUC** (never on illusions). Modified Gram-Schmidt against $\mathbf{U}_{\text{nuis}}^{(\ell)}$ produces $\mathbf{U}_\perp^{(\ell)} \in \mathbb{R}^{d \times k}$ satisfying:
$$\|(\mathbf{U}_\perp^{(\ell)})^\top \mathbf{U}_{\text{nuis}}^{(\ell)}\|_F < 10^{-6}, \qquad \|(\mathbf{U}_\perp^{(\ell)})^\top \mathbf{U}_\perp^{(\ell)} - \mathbf{I}_k\|_F < 10^{-6}.$$
The top axis $\mathbf{u}_1^{(\ell)}$ is oriented so $(\mathbf{u}_1^{(\ell)})^\top \boldsymbol{\Delta h}_{AB}^{(\ell)} > 0 \iff z_A > z_B$ ($A$ farther than $B$). We select the contiguous 3-layer intervention window $\mathcal{L}^*$ centered on the peak 3D validation-AUC layer $\ell^*$ (sampled from 8 evenly spaced layers in $[\max(\ell_{\min}, 0.20 L), 0.85 L]$, enforcing $\ell_{\min} = 3$ on `Qwen3-VL`).

#### Frozen Phantom Depth Differential
Freezing $\mathbf{u}_1^{(\ell^*)}$, we measure the **Phantom Depth Differential** on flat 2D illusions at physical equality ($\log r = 0$, averaged over 4 orientations $\times$ 2 colors):
$$\Delta \hat{z}_{\text{phantom}}^{(\ell^*)}(I) = \big(\mathbf{u}_1^{(\ell^*)}\big)^\top \big(\bar{\mathbf{h}}_A^{(\ell^*)}(I) - \bar{\mathbf{h}}_B^{(\ell^*)}(I)\big),$$
and compute the Spearman rank correlation $\rho$ (and $p$-value) between $\Delta \hat{z}_{\text{phantom}}^{(\ell^*)}$ and $-\mu_{\text{PSE}}$ across illusion families and cue strengths.

### 3.4 H1 Causal Surgery: Cached-Target Affine Clamp (P0-1) & Proof of Householder Cancellation

#### Proposition 1 (Algebraic Self-Cancellation of Stateless Multi-Layer Householder Reflection)
Consider a transformer residual stream $\mathbf{h}^{(\ell+1)} = \mathbf{h}^{(\ell)} + \boldsymbol{\Delta}^{(\ell)}$ across a contiguous $m$-layer intervention window $\mathcal{L}^* = \{\ell_0, \dots, \ell_0 + m - 1\}$ in which the depth subspace varies smoothly ($\mathbf{U}_\perp^{(\ell)} \approx \mathbf{U}_\perp$, $\boldsymbol{\mu}_0^{(\ell)} \approx \boldsymbol{\mu}_0$). Suppose one applies the naive stateless affine operator
$$\mathcal{H}_\lambda(\mathbf{h}) = \boldsymbol{\mu}_0 + \big(\mathbf{I}_d - \lambda \mathbf{U}_\perp \mathbf{U}_\perp^\top\big)(\mathbf{h} - \boldsymbol{\mu}_0)$$
independently at every layer $\ell \in \mathcal{L}^*$. Let $\mathbf{z}^{(\ell)} = \mathbf{U}_\perp^\top (\mathbf{h}^{(\ell)} - \boldsymbol{\mu}_0)$ denote the depth coordinate after layer $\ell$.

**Proof.** At step $0$, $\mathbf{z}^{(0)} = (1 - \lambda)\mathbf{z}_{\text{clean}}^{(0)}$. Inductively, layer $j$ receives $\mathbf{h}^{(j-1)} + \boldsymbol{\Delta}^{(j)}$, whose depth projection is $\mathbf{z}^{(j-1)} + \mathbf{U}_\perp^\top \boldsymbol{\Delta}^{(j)}$. Applying $\mathcal{H}_\lambda$ multiplies the entire projection by $(1 - \lambda)$, giving the exact recurrence $\mathbf{z}^{(j)} = (1 - \lambda)\big(\mathbf{z}^{(j-1)} + \mathbf{U}_\perp^\top \boldsymbol{\Delta}^{(j)}\big)$. Unrolling across $m$ layers yields:
$$\mathbf{z}^{(m-1)} = (1 - \lambda)^m \mathbf{z}_{\text{clean}}^{(0)} + \sum_{j=1}^{m-1} (1 - \lambda)^{m-j} \mathbf{U}_\perp^\top \boldsymbol{\Delta}^{(j)}.$$
This exposes two fatal algebraic pathologies:
1. **Even-Window Involution Cancellation at $\lambda = 2$:** At $\lambda = 2$ (Householder reflection), $(1 - 2)^m = (-1)^m$. For any even window length $m \in \{2, 4, 6, \dots\}$, the reflected initial signal cancels back to $+1 \cdot \mathbf{z}_{\text{clean}}^{(0)}$ (exact identity!), and for every $m \ge 2$ the residual stream ping-pongs between $-\mathbf{z}$ and $+\mathbf{z}$ on alternating layers.
2. **Exponential Pareto Collapse at $\lambda \in \{0.5, 1.5\}$:** Because $|1 - \lambda| = 0.5$, $(1 - \lambda)^m = (\pm 0.5)^m$ decays exponentially to $\pm 0.0625$ by $m = 4$, collapsing intermediate points of the $\lambda \in [0, 2]$ Pareto curve onto $\lambda = 1$. $\blacksquare$

#### Exact Fix: Two-Pass Idempotent Cached-Target Affine Clamp
We eliminate Proposition 1's cancellation via a two-pass **Cached-Target Affine Clamp** across all $\ell \in \mathcal{L}^*$ on edited visual tokens $i \in \mathcal{V}_{\text{edit}}$ (primary arm: target tokens $\mathcal{T}_A \cup \mathcal{T}_B$; whole-image external VQA arm: all visual tokens $\mathcal{V}$):
1. **Pass 1 (Clean Depth Cache):** Run an unmodified forward pass and record $\mathbf{z}_{\text{clean},i}^{(\ell)} = (\mathbf{U}_\perp^{(\ell)})^\top (\mathbf{h}_{\text{clean},i}^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)})$ for all $\ell \in \mathcal{L}^*$ and $i \in \mathcal{V}_{\text{edit}}$.
2. **Pass 2 (Idempotent Clamp):** At every $\ell \in \mathcal{L}^*$, strip the current $\mathbf{U}_\perp^{(\ell)}$ component and write $(1 - \lambda)\mathbf{z}_{\text{clean},i}^{(\ell)}$:
$$\mathbf{h}_i'^{(\ell)} = \mathbf{h}_i^{(\ell)} - \mathbf{U}_\perp^{(\ell)} (\mathbf{U}_\perp^{(\ell)})^\top \big(\mathbf{h}_i^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)}\big) + (1 - \lambda)\,\mathbf{U}_\perp^{(\ell)} \mathbf{z}_{\text{clean},i}^{(\ell)}, \qquad \lambda \in \{0,\, 0.5,\, 1.0,\, 1.5,\, 2.0\}.$$

**Exact Guarantees (Verified by 0-CU Unit Tests for $|\mathcal{L}^*| \in \{1, 2, 3, 4\}$):**
- For every $\ell \in \mathcal{L}^*$ and any window length $m \ge 1$, projecting onto $\mathbf{U}_\perp^{(\ell)}$ yields $(\mathbf{U}_\perp^{(\ell)})^\top (\mathbf{h}_i'^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)}) = (1 - \lambda)\mathbf{z}_{\text{clean},i}^{(\ell)}$ identically—zero ping-pong, zero even-layer cancellation, and zero exponential shrinkage.
- At $\lambda = 0$, the operator is exact identity when $\mathbf{h}_i^{(\ell)} = \mathbf{h}_{\text{clean},i}^{(\ell)}$. At $\lambda = 1$, $\Delta \hat{z}_{\text{phantom}}'^{(\ell)} \equiv 0$. At $\lambda = 2$, centered Euclidean norm $\|\mathbf{h}_i'^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)}\|_2 = \|\mathbf{h}_{\text{clean},i}^{(\ell)} - \boldsymbol{\mu}_0^{(\ell)}\|_2$ is preserved exactly while perceived depth is inverted ($\Delta \hat{z}'^{(\ell)} = -\Delta \hat{z}_{\text{clean}}^{(\ell)}$).
- Because evaluation uses single-token prefill scoring (`use_cache=False`, `max_new_tokens=1`), there is zero stale KV-cache leakage.

#### Constancy Tax Conservation Ratio
At $\lambda = 1$, we quantify the trade-off between 2D illusion suppression and 3D physical size-constancy loss via the **Constancy Tax Ratio**:
$$\mathcal{T}_{\text{const}} = \frac{\big|\mu_{\text{PSE}}^{\text{base}} - \mu_{\text{PSE}}^{\lambda=1}\big| \big/ |\mu_{\text{PSE}}^{\text{base}}|}{\big(\text{Acc}_{\text{3D-const}}^{\text{base}} - \text{Acc}_{\text{3D-const}}^{\lambda=1}\big) \big/ \big(\text{Acc}_{\text{3D-const}}^{\text{base}} - 0.5\big)}.$$
Under H1, both numerator and denominator are substantial ($\ge 0.40$), tracing a monotonic conservation curve as $\lambda$ sweeps from $0$ to $2$.

### 3.5 H2 Causal Surgery: Pre-Merge Bidirectional ViT & Raster-Stratified 4D-SDPA LLM Masking

To test whether 2D illusions arise instead from visual attention leakage from inducer tokens $\mathcal{I}$ into target tokens $\mathcal{T}_{A,B} = \mathcal{T}_A \cup \mathcal{T}_B$, we partition visual tokens strictly into disjoint sets $(\mathcal{T}_A, \mathcal{T}_B, \mathcal{I}, \mathcal{B}, \mathcal{S}_{\text{break}})$. On diagnostic eager-attention batches we record the per-layer **Attention-Hull Leakage Index**:
$$\mathcal{L}_{\text{hull}}^{(\ell)} = \frac{1}{H}\sum_{h=1}^{H} \left[\frac{1}{|\mathcal{T}_A|}\sum_{i\in\mathcal{T}_A}\sum_{j\in\mathcal{I}} A_{h,ij}^{(\ell)} - \frac{1}{|\mathcal{T}_B|}\sum_{i\in\mathcal{T}_B}\sum_{j\in\mathcal{I}} A_{h,ij}^{(\ell)}\right].$$
Causally, we intervene in three distinct architectural loci using native PyTorch `scaled_dot_product_attention` (SDPA) without custom CUDA kernels:
- **Arm (a) — LLM-Only 4D Additive Float Mask (`h2_llm`):** Constructs $M \in \{0, -\infty\}^{1 \times 1 \times S \times S}$ combining strict causal text/visual masking ($j > i \implies -\infty$) with $M_{i,j} = -\infty$ on directed causal visual edges $i \in \mathcal{T}_{A,B},\; j \in \mathcal{I}$ ($j < i$), while leaving answer query tokens $t_{\text{ans}} \leftarrow \mathcal{I}$ intact (plus a secondary core arm `llm_inducer_plus_ans` also masking $t_{\text{ans}} \leftarrow \mathcal{I}$).
- **Explicit Raster-Orientation Stratification (Council P1-3 Fix):** Because decoder-only LLM self-attention is causally ordered top-to-bottom in raster scan, at $\phi = 0^\circ$ upper Target $A$ cannot attend to inducers strictly below it, whereas at $\phi = 180^\circ$ lower Target $A$ can attend to all preceding inducers. We therefore stratify all LLM-only H2 shifts explicitly across $\phi \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ and report the $\phi = 180^\circ$ vs. $\phi = 0^\circ$ asymmetry directly.
- **Arm (b) — Pre-Merge Bidirectional ViT Masking (`h2_vit`) & Arm (c) — Combined ViT + LLM (`h2_both`):** Vision encoders use bidirectional self-attention at **pre-merge patch resolution** ($32\times 32$ or $28\times 28$). We construct an explicit bidirectional additive mask $M_{\text{vit}} \in \{0, -\infty\}^{1 \times 1 \times N_{\text{vit}} \times N_{\text{vit}}}$ blocking all directed edges $i \in \mathcal{T}_{A,B}^{\text{vit}} \leftarrow j \in \mathcal{I}^{\text{vit}}$ regardless of raster order. For packed variable-length `cu_seqlens` ViTs (`Qwen2.5-VL` and `Qwen3-VL`), our hook captures `window_index` on non-`fullatt` windowed blocks, permutes $M_{\text{vit}}$ into windowed token order ($M_{\text{work}} = M_{\text{vit}}[\text{widx}, \text{widx}]$), and executes chunked bidirectional masked SDPA across each `cu_seqlens` segment; for dense bidirectional ViTs (`InternVL3`, `LLaVA-OneVision`, `Pixtral-12B`), we intercept dense SDPA calls matching sequence length $N_{\text{vit}}$.
- **Matched-Sparsity Background Control (Control C6):** For both LLM (`llm_bg_control`) and ViT (`vit_bg_control`) arms, we mask the **exact same count of edges per target token** sampled uniformly from neutral background tokens ($\mathcal{T}_{A,B} \leftarrow \mathcal{B}_{\text{rand}}$), isolating specific inducer content from generic attention-sparsity perturbations.

### 3.6 Exact Per-Architecture Coordinate-to-Token Mapping (Council P1-2 Fix)

Naive `row * W + col` indexing silently corrupts visual masks on non-contiguous multimodal tokenizers. Our `ArchitectureTokenMapper` enforces fail-closed runtime token-count verification (`assert_matches_runtime_token_count`) and exact disjoint partitioning across all five architectural layouts:

| Architecture Family | Input Res. | Patch / Merge | Pre-Merge ViT Tokens ($N_{\text{vit}}$) | Post-Merge LLM Visual Tokens ($N_{\text{llm}}$) | Exact Coordinate & Structural Guardrails |
|---|---|---|---|---|---|
| `Qwen2.5-VL-{3B,7B,32B}` | $448^2$ | `14` / `2` | $32 \times 32 = 1024$ | $16 \times 16 = 256$ | ViT patches packed in $2\times 2$ merge-block order $(r//2, c//2, r\%2, c\%2)$; windowed ViT blocks reordered by `window_index` (fullatt at `[7,15,23,31]`). |
| `Qwen3-VL-8B-Instruct` | $448^2$ | `16` / `2` | $28 \times 28 = 784$ | $14 \times 14 = 196$ | Requires `transformers >= 4.57`; direct non-thinking assistant prefix (no `enable_thinking` branch); **strictly $\ell \ge 3$ post-DeepStack** (DeepStack `[8,16,24]` injects into LLM layers `{0,1,2}`). |
| `InternVL3-8B-hf` | $448^2$ | `14` / `2` | $1 + 32\times 32 = 1025$ | $16 \times 16 = 256$ | Configured via `GotOcr2ImageProcessorFast(crop_to_patches=False, max_patches=1)` (not legacy `max_num=1`); index `0` in ViT is CLS token (excluded from target/inducer/bg). |
| `LLaVA-OneVision-7B-OV` | $384^2$ | `14` / `1` | $27 \times 27 = 729$ | `1485` (AnyRes) or `729` (base) | Dynamically verifies emitted visual token count: in `anyres_base_plus_grid`, cell $(r,c)$ maps to **both** base index $27r+c$ and AnyRes grid index $729 + 28r + c$, excluding `image_newline` breaks at column `27`. |
| `Pixtral-12B` | $448^2$ | `16` / `1` | $28 \times 28 = 784$ | **`28 × 29 = 812`** | Interleaves `[IMG_BREAK]` after every row and `[IMG_END]` at end: spatial cell $(r,c) \mapsto 29r + c$; column `28` break tokens strictly excluded from $(\mathcal{T}_A, \mathcal{T}_B, \mathcal{I}, \mathcal{B})$. |

### 3.7 Airtight 7-Control Negative Control Battery (C1–C7)

Every potential confound is mapped to a quantitative negative control:
- **C1 (Blinded Uniform-Grey Control):** Uniform RGB $(128,128,128)$ image verifying counterbalanced language/option-order bias $|\Delta\ell_{\text{blind}}| < 0.02$.
- **C2 (10-Seed Matched-Rank Random Orthogonal Subspace Null):** Applies the exact H1 $\lambda = 1$ clamp along $10$ random rank-$k$ orthonormal bases $\mathbf{U}_{\text{rand}} \perp \operatorname{span}(\mathbf{U}_{\text{depth,raw}}, \mathbf{U}_\perp, \mathbf{U}_{\text{nuis}})$ ($3$ seeds in Stage-0, $10$ in Core); H1 effects must exceed the null by $\ge 2\sigma$ (target $\ge 3\sigma$, $p < 0.01$).
- **C3 (2D Position-Subspace Ablation Control $\mathbf{U}_{\text{pos}}$):** Clamps the blank-canvas 2D position basis $\mathbf{U}_{\text{pos}}$ ($\lambda = 1$) to contrast screen-coordinate ablation against pure 3D depth ablation.
- **C4 (Non-Depth Illusion Placebo — Ebbinghaus):** Surrounds target discs with small vs. large flanker rings (zero monocular 3D depth cues) to test double dissociation against Ponzo/Corridor.
- **C5 (4-Orientation Rotation-Invariance Control):** Enforces $\phi \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ globally ($\operatorname{Corr}(y_{\text{slot}}, z_{\text{slot}}) = 0.000$), testing whether illusions and causal shifts survive $180^\circ$ inversion and horizontal $90^\circ/270^\circ$ layouts.
- **C6 (Matched-Sparsity Background Edge Control for H2):** Blocks the exact same per-target count of neutral background edges ($\mathcal{T}_{A,B} \leftarrow \mathcal{B}_{\text{rand}}$) in both LLM and ViT masking arms.
- **C7 (1-Patch-Detached Müller-Lyer + Blank-Canvas Acuity Preservation $\beta_0$):** Detaches Müller-Lyer fins by $\ge 20$ px ($> 1$ patch) to decouple sub-patch `Conv2d` blending from cross-patch attention, and monitors blank-canvas slope retention $\beta_0(\lambda)/\beta_0(0)$ under all H1 interventions.

### 3.8 Pre-Registered Stage-0 Kill-Gates (G0-1..G0-3) & Full-Study Kill Criteria (K1–K5)

All falsification thresholds were locked in `PREREGISTRATION.md` prior to GPU allocation and are evaluated automatically by `scripts/analyze_results.py`:
- **Stage-0 Early Kill-Gates (evaluated before full matrix):**
  - **G0-1 (Blank Acuity):** $\beta_0 \ge 4.0$, $R^2 \ge 0.85$, $|\mu_{\text{PSE,ctrl}}| \le 0.04$, blinded $|\Delta\ell_{\text{blind}}| < 0.02$.
  - **G0-2 (Orientation-Invariant Illusion):** $\ge 2/3$ depth-cued families (Ponzo, Corridor, Müller-Lyer) satisfy $|\bar{\mu}_{\text{PSE}}| \ge 0.05$, 95% cluster-bootstrap CI excludes $0$, and consistent sign across $\ge 3/4$ orientations. *(If $|\bar{\mu}_{\text{PSE}}| < 0.03$ across all four illusion families despite $\beta_0 \ge 4.0$, pivot honestly to a negative-result empirical paper.)*
  - **G0-3 (Depth Subspace Purity):** Held-out 3D relative-depth validation AUC $\ge 0.72$ AND residual blank-canvas 2D position $R^2 \le 0.05$ and 2D size $R^2 \le 0.05$.
- **Full-Study Binary Kill Criteria (K1–K5):**
  - **K1 (Falsifies H1):** If $\lambda = 1$ ablation drops real 3D depth accuracy (`BLINK Relative_Depth`) by $\ge 15$ pp AND 3D physical size constancy by $\ge 12$ pp, yet reduces Ponzo/Corridor $|\bar{\mu}_{\text{PSE}}|$ by $< 25\%$ (or fails to exceed C2 random null by $\ge 2\sigma$) AND $\lambda = 2$ fails to invert sign on any perspective family $\implies$ **H1 is falsified**.
  - **K2 (Falsifies H2):** If Attention-Hull masking reduces $|\bar{\mu}_{\text{PSE}}|$ by $< 20\%$ over matched-sparsity background control C6 across $\ge 3/4$ families $\implies$ **H2 is falsified**.
  - **K3 (Blank Acuity Preservation Gate):** $\beta_0(\lambda)/\beta_0(0) \ge 0.85$ at $\lambda \in \{1, 2\}$ is mandatory for any valid H1 claim; violations invalidate H1 as non-specific metric damage.
  - **K4 (Double-Dissociation Specificity):** Reject Gregory-specific depth mediation if $\mathbf{U}_\perp$ ablation ($\lambda = 1$) shifts non-depth Ebbinghaus by $\ge 80\%$ as much as perspective Ponzo/Corridor while Ebbinghaus exhibits near-zero phantom depth ($|\Delta\hat{z}_{\text{phantom}}| < 0.15\sigma$).
  - **K5 (Cross-Family Generality Boundary):** Any VLM-general claim requires directional replication across $\ge 3/4$ VLM families, explicitly including the non-Qwen Mistral LLM backbone (`Pixtral-12B`).

---

## 4. Experimental Setup

### 4.1 Model Matrix (7 Ungated Open-Weight Models, 4 Families, 2 LLM Backbones)
All seven models were verified ungated (`gated=False`) via the HuggingFace Hub API on 2026-12-04 and loaded in `bfloat16` with native `attn_implementation="sdpa"`:
1. `Qwen/Qwen2.5-VL-3B-Instruct` (SHA `66285546d2b8`, 3.75B; Family 1 scale anchor; L4-24GB).
2. `Qwen/Qwen2.5-VL-7B-Instruct` (SHA `cc594898137f`, 8.29B; Family 1 primary anchor; A100-40GB).
3. `Qwen/Qwen3-VL-8B-Instruct` (SHA `0c351dd01ed8`, 8.77B; Family 1-NextGen, interleaved M-RoPE + DeepStack; A100-40GB).
4. `OpenGVLab/InternVL3-8B-hf` (SHA `259a3b64a146`, 7.94B; Family 2, InternViT-300M + PixelShuffle + 1D RoPE; A100-40GB).
5. `llava-hf/llava-onevision-qwen2-7b-ov-hf` (SHA `0d5068052768`, 8.03B; Family 3, SigLIP-SO400M + AnyRes + Qwen2; A100-40GB).
6. `mistral-community/pixtral-12b` (SHA `c2756cbbb942`, 12.68B; Family 4, **distinct Mistral LLM backbone** + Pixtral 2D-RoPE ViT; H100-80GB).
7. `Qwen/Qwen2.5-VL-32B-Instruct` (SHA `7cfb30d71a1f`, 33.45B; Family 1 scaling capstone; H100-80GB, consolidated into `3–4 × 40`-min bursts with `HF_HUB_ENABLE_HF_TRANSFER=1` and `bs=2..4`).

### 4.2 External Datasets (100% Ungated) & Procedural Stimulus Engine
Four ungated external benchmarks (`gated=False`, live-verified 2026-12-04) ground our 3D depth probes and transfer evaluations:
- `Depth-Anything/DA-2K` (SHA `528f83c26f02`): Matched-$y$ real 3D point pairs with $3\times 3$-cell pooling and automatic fallback band ($0.05H \to 0.10H$).
- `nyu-visionx/CV-Bench` (SHA `bc284db50d03`): 3D `Depth` object bounding boxes for depth subspace training/validation.
- `BLINK-Benchmark/BLINK` (SHA `a3666eb24923`): Held-out zero-shot `Relative_Depth` and `Spatial_Relation` VQA benchmarks.
- `lmms-lab/HallusionBench` (SHA `cd417161857a`): Textbook-illusion sanity benchmark contrasting memorized canonical diagrams against our parametric PSE suite.

Our deterministic procedural stimulus engine renders six families at exact LCM patch resolution ($448^2$; $384^2$ for LLaVA-OneVision) with randomized non-canonical background textures/palettes and $\ge 2$-patch neutral separation between targets and inducers:
1. **Blank-Canvas 2D Acuity & Nuisance Corpus:** Matched bar positions on flat canvases (plus independent uniform $(x, y, \log L, \text{RGB})$ nuisance corpus).
2. **Parametric Perspective-Grid Ponzo:** Converging rails + foreshortened cross-ties at $\alpha \in \{0^\circ, 20^\circ, 40^\circ\}$.
3. **Procedural 3D-Shaded Corridor:** Ray-cast perspective stone walls, floor tiles, ceiling slats, and depth shading at $z_A/z_B \in \{1.0, 1.8, 3.0\}$.
4. **Parametric Müller-Lyer (Touching & 1-Patch-Detached):** Expanding vs. contracting arrowheads at $\theta = 45^\circ$, rendered both touching (`gap=2 px`) and detached (`gap=20 px > 1 patch`).
5. **Non-Depth Ebbinghaus Control:** Center target discs surrounded by small ($n=8$) vs. large ($n=6$) flanker rings at flanker ratio $2.6$.
6. **Exact-Pinhole 3D Physical Size-Constancy Suite:** Shaded 3D cuboids with ground-plane contact shadows rendered via exact pinhole projection $s_{\text{2D}} = f \cdot S_{\text{3D}} / z$ across all 4 orientations, oversampling **Retinal-vs-Physical Conflict** pairs ($S_{\text{far}} > S_{\text{near}}$ yet $s_{\text{2D,far}} < s_{\text{2D,near}}$) queried identically under paired 3D-physical vs. 2D-pixel prompts.

### 4.3 Compute Protocol, Verification, and Reproducibility
Prior to any GPU allocation, all algebraic invariants (4-way counterbalancing, $\operatorname{Corr}(y, z)=0$, triple-nuisance QR orthogonality, multi-layer Cached-Target Affine Clamp invariance for $|\mathcal{L}^*| \in \{1, 2, 3, 4\}$, causal-prefix zero question leakage, exact 4D LLM and bidirectional packed/dense ViT SDPA masking, and all 5 architecture token mappers) are verified by 0-CU CPU unit tests. GPU execution runs inside atomic $\le 40$-minute resumable bursts (`--max-wall-sec 2400 --resume`) within a planned `236.0 CU` envelope (`330.0 CU` hard cap), emitting deterministic per-model SHA-256 manifests (`results/manifests/<model>_manifest.json`) verified automatically by `scripts/analyze_results.py`.

---

## 5. Results

> **Empirical Status Notice:** All tables and quantitative metrics below are explicitly marked `[PENDING_COLAB_RESULTS]` pending completion of Stage-0 and Core GPU runs on Colab. No experimental values are fabricated or extrapolated in this pre-registered methods draft. Final numbers will be populated directly from `results/analysis_summary.json` generated by `scripts/analyze_results.py`.

### 5.1 Stage-0 Early Kill-Gates & Baseline Psychometric PSE Curves

`[PENDING_COLAB_RESULTS: Narrative summary of G0-1 blank-canvas acuity (beta_0, R^2, |mu_ctrl|, blind |Delta l|), G0-2 orientation-invariant PSE bias across Ponzo/Corridor/Muller-Lyer/Ebbinghaus, touching vs. 1-patch-detached Muller-Lyer comparison, and Stage-0 GO/PIVOT decision.]`

| Model | Family | Blank $\beta_0$ | Blank $R^2$ | Blind $|\Delta\ell|$ | Ponzo $\mu_{\text{PSE}}$ [95% CI] | Corridor $\mu_{\text{PSE}}$ [95% CI] | Müller-Lyer $\mu_{\text{PSE}}$ [95% CI] | Ebbinghaus $\mu_{\text{PSE}}$ [95% CI] | Stage-0 |
|---|---|---:|---:|---:|---|---|---|---|---|
| `qwen25_vl_3b` | `qwen_vl` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `qwen25_vl_7b` | `qwen_vl` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `qwen3_vl_8b` | `qwen_vl` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `internvl3_8b` | `internvl3` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `llava_ov_7b` | `llava_onevision` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `pixtral_12b` | `pixtral` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `qwen25_vl_32b` | `qwen_vl` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 5.2 Pure 3D Depth Subspace Purity (G0-3) & Phantom Depth Coupling

`[PENDING_COLAB_RESULTS: Report peak layer l* and 3-layer window L*, selected rank k, held-out 3D validation AUC on DA-2K/CV-Bench/procedural 3D, residual blank-canvas 2D position R^2 and size R^2, unembedding orthogonality max|cos(U_perp, Delta W_U)|, and per-model + pooled Spearman rho (p-value) between frozen Delta z_phantom and -mu_PSE across illusion families and cue strengths.]`

| Model | Peak Layer ($\mathcal{L}^*$) | Rank $k$ | 3D Val AUC | Res. Pos $R^2$ | Res. Size $R^2$ | $\max|\cos(\mathbf{U}_\perp, \Delta W_U)|$ | Phantom Spearman $\rho$ ($p$-val) |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen25_vl_3b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `qwen25_vl_7b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `qwen3_vl_8b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `internvl3_8b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `llava_ov_7b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `pixtral_12b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `qwen25_vl_32b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 5.3 H1 Cached-Target Affine Clamp & The Constancy Tax Conservation Curve

`[PENDING_COLAB_RESULTS: Report continuous lambda in {0, 0.5, 1.0, 1.5, 2.0} shifts across Ponzo, Corridor, Muller-Lyer, Ebbinghaus, 3D Physical Size Constancy conflict accuracy, paired 2D pixel conflict accuracy, and BLINK Relative_Depth/Spatial_Relation; report Constancy Tax Ratio T_const, z-score vs. 10-seed C2 random orthogonal null, comparison against C3 U_pos ablation, and K3 blank acuity retention beta_0(lambda)/beta_0(0).]`

| Model | $\lambda=1$ Ponzo $\Delta|\mu|$ | $\lambda=1$ Corridor $\Delta|\mu|$ | $\lambda=2$ Sign Flip (P/C) | $\Delta$3D Const. (pp) | $\Delta$BLINK Depth (pp) | $\mathcal{T}_{\text{const}}$ (P / C) | C2 Null $z$ (P / C) | C3 $\mathbf{U}_{\text{pos}}$ Red. (P / C) | K3 $\min \beta_0(\lambda)/\beta_0(0)$ |
|---|---:|---:|---|---:|---:|---|---|---|---|
| All 7 Models | `[PENDING_COLAB_RESULTS]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 5.4 H2 Attention-Hull Edge Masking, Background Controls, & Raster-Orientation Stratification

`[PENDING_COLAB_RESULTS: Compare H2 LLM-only, ViT-only, and ViT+LLM Attention-Hull masking against matched-sparsity background controls (C6) across Ponzo, Corridor, Muller-Lyer, Ebbinghaus, and 3D physical size constancy; report explicit raster-orientation stratification phi in {0, 90, 180, 270} deg (especially 180 deg vs. 0 deg causal asymmetry in LLM-only masking) and Attention-Hull Leakage Index L_hull^(l) profiles.]`

| Model | LLM Net $\Delta$ vs. C6 (P/C/ML/E) | ViT Net $\Delta$ vs. C6 (P/C/ML/E) | ViT+LLM Net $\Delta$ vs. C6 (P/C/ML/E) | H2 $\Delta$3D Const. (pp) | LLM-Only Ponzo Raster $\phi=0^\circ/90^\circ/180^\circ/270^\circ$ |
|---|---|---|---|---:|---|
| All 7 Models | `[PENDING_COLAB_RESULTS]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 5.5 Cross-Family Synthesis, Scaling ($3\text{B}\to 7\text{B}\to 32\text{B}$), & Kill Criteria Verdicts (K1–K5)

`[PENDING_COLAB_RESULTS: Synthesize automated binary verdicts for K1, K2, K3, K4, and K5 (explicitly checking replication on non-Qwen Pixtral-12B), 3B -> 7B -> 32B scaling trajectory on Qwen2.5-VL, HallusionBench comparison, and final H1 vs. H2 vs. H3 classification.]`

| Model | Family | K1 (Kills H1?) | K2 (Kills H2?) | K3 (Acuity $\ge 0.85$) | K4 (Kills Spec.?) | Classification |
|---|---|---|---|---|---|---|
| All 7 Models | 4 Families | `[PENDING_COLAB_RESULTS]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

---

## 6. Discussion & Explicit Non-Claims

### 6.1 Mechanistic Implications Across All Pre-Registered Branches
Because our double-dissociation design pits opposing mechanistic predictions head-to-head under strict falsification thresholds, every empirical outcome resolves a concrete scientific question about multimodal vision-language architectures:
- **If H1 (Gregory's Law) dominates:** Perspective geometric illusions in VLMs are a genuine conservation tax of internal 3D monocular depth scaling, proving that eliminating illusions via subspace suppression necessarily impairs real-world 3D physical size constancy unless readouts learn task-conditioned gating.
- **If H2 (2D Attention-Hull Leakage) dominates:** Even when VLMs encode decodable 3D depth in $\mathbf{U}_\perp^{(\ell)}$ (echoing the readout-vs-usage dissociation of Zou & Marttinen, 2026), geometric illusions are driven by separable 2D target-to-inducer attention contamination—falsifying Gregory's Law in silicon and demonstrating a zero-constancy-tax architectural remedy.
- **If H3 (Layer-Separated Dual Mechanism) dominates:** Local pre-merge ViT attention-hull contamination accounts for non-depth flanker/touching-fin illusions (Ebbinghaus, touching Müller-Lyer), whereas mid-to-late LLM depth subspaces drive linear-perspective constancy scaling (Corridor, Ponzo).
- **If Stage-0 triggers the Negative-Result Pivot ($|\bar{\mu}_{\text{PSE}}| < 0.03$ despite $\beta_0 \ge 4.0$):** Apparent geometric illusions reported on static VQA benchmarks vanish once textbook figure memorization and vertical screen-$y$ shortcuts are mathematically removed.

`[PENDING_COLAB_RESULTS: Final discussion interpreting the winning empirical branch once Colab outputs are verified.]`

### 6.2 Explicit Non-Claims Boundary
To prevent over-interpretation, we state three explicit non-claims:
1. **No biological homology claim:** We do **not** claim mechanistic or anatomical homology between transformer residual subspaces and primate V1/V4/IT dorsal-ventral pathways. Gregory's Law is tested strictly as a functional computational conservation principle in artificial multimodal networks.
2. **Parametric metric warping vs. textbook memorization:** We do **not** claim that intervening on $\mathbf{U}_\perp^{(\ell)}$ or visual attention edges eliminates textual/knowledge-based illusion errors on famous internet images; we evaluate `HallusionBench` explicitly to separate memorized textbook priors from active metric warping.
3. **Architectural scope:** We do **not** claim universal behavior across proprietary closed-weight models or gated weights that cannot be inspected white-box. All claims are scoped strictly to the seven tested ungated open-weight VLMs across four vision-encoder families and two LLM backbones, subject to Kill Criterion K5.

### 6.3 Limitations & Future Work
Our causal interventions evaluate single-token prefill forced-choice judgments (`max_new_tokens=1`) to ensure zero stale-KV confounds and exact log-odds calibration; extending white-box constancy-tax analysis to multi-turn chain-of-thought reasoning and multi-image stereo/video depth cues remains important future work.

---

## References

- **arXiv:2607.27747v2 (2026).** *Can LVLMs Uncover the Truth Behind Visual Illusions?* arXiv:2607.27747v2 (Jul 2026).
- **arXiv:2608.22916v1 (2026).** *Knowing Isn't Always Saying.* arXiv:2608.22916v1 (Aug 2026).
- **Brady, et al. (2026).** *Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior.* arXiv:2612.03353v1 (Dec 2026).
- **Cui, et al. (2026a).** *Where Do Vision-Language Models Get Left and Right? Position-Code Counterfactuals in Qwen2.5-VL, Qwen3-VL and InternVL3.* arXiv:2611.14060v1 (Nov 2026).
- **Cui, et al. (2026b).** *The Dual Mechanisms of Spatial Variable Binding in Vision-Language Models.* arXiv:2603.22278v3 (Mar 2026).
- **Emmert, E. (1881).** Größenverhältnisse der Nachbilder. *Klinische Monatsblätter für Augenheilkunde*, 19, 443–450.
- **Esfahani, et al. (2026).** *Do Vision Models Learn Physical Constraints or Rendering Shortcuts? A Counterfactual Benchmark for Grounded Physical Consistency.* arXiv:2610.09205v1 (Oct 2026).
- **Fu, X., et al. (2024).** *BLINK: Multimodal Large Language Models Can See but Not Perceive.* (`BLINK-Benchmark/BLINK`).
- **Fu, et al. (2025).** *Hidden in plain sight: VLMs overlook their visual representations.* arXiv:2506.08008v1 (Jun 2025).
- **Gazak, et al. (2026).** *Sophon: A Procedural Diagnostic for Spatial Reasoning in Vision-Language Models.* arXiv:2611.14838v1 (Nov 2026).
- **Gregory, R. L. (1963).** Distortion of visual space as inappropriate constancy scaling. *Nature*, 199(4894), 678–680.
- **Guan, T., et al. (2024).** *HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models.* (`lmms-lab/HallusionBench`).
- **Huang, et al. (2025).** *Revisiting Multimodal Positional Encoding in Vision-Language Models.* arXiv:2510.23095v3 (Oct 2025).
- **Lekeas, et al. (2026).** *How a Cooperative-Override Circuit Suppresses Nash Play...* arXiv:2604.27167v4 (Apr 2026).
- **Liu, et al. (2026a).** *Embodied AI Fails the Mirror Test: How a Simple Mirror Breaks Robot Policies.* arXiv:2611.33010v1 (Nov 2026).
- **Liu, et al. (2026b).** *Disentangling Multimodal Rotary Positional Embedding in Vision-Language Models.* arXiv:2611.13334v1 (Nov 2026).
- **Mi, et al. (2026).** *Mitigating Cross-Modal Hallucinations by Correcting Modality Misrouting...* arXiv:2610.18141v2 (Oct 2026).
- **Morita, et al. (2026).** *Where Did the Light Come From? Diagnosing Cast-Shadow Reasoning in VLMs and Borrowing the Missing Shadow Prior from Image Generation Models.* arXiv:2610.30740v1 (Oct 2026).
- **Mostajabdaveh, et al. (2026).** *Discarded or Unreachable? Diagnosing and Repairing Spatial Relation Failure in Vision–Language Similarity.* arXiv:2611.05565v1 (Nov 2026).
- **Pei, et al. (2025).** *Rethinking Causal Mask Attention for Vision-Language Inference.* arXiv:2505.18605v1 (May 2025; ICLR 2026).
- **Ra, et al. (2026).** *Relevant Evidence Decoding...* arXiv:2610.02976v1 (Oct 2026).
- **Shinozaki, et al. (2025).** *Do Large Vision-Language Models Distinguish between the Actual and Apparent Features of Illusions?* arXiv:2506.05765v2 (Jun 2025).
- **Steele, et al. (2026).** *Belief-reality separation lives in routing over a shared value slot...* arXiv:2607.11945v2 (Jul 2026).
- **Sun, et al. (2025).** *Probing Perceptual Constancy in Large Vision-Language Models.* arXiv:2502.10273v3 (Feb 2025).
- **Tong, S., et al. (2024).** *Cambrian-1 / CV-Bench: A Fully Vision-Centric Exploration of Multimodal LLMs.* (`nyu-visionx/CV-Bench`).
- **Ullman (2024).** *The Illusion-Illusion: Vision Language Models See Illusions Where There Are None.* arXiv:2412.18613v2 (Dec 2024).
- **Wang, et al. (2026).** *Seeing the Evidence, Missing the Answer: Tool-Guided Vision-Language Models on Visual Illusions.* arXiv:2603.29428v1 (Mar 2026).
- **Watanabe (2026).** *Classical visual illusions in vision-language models under an instruction ladder.* arXiv:2611.27242v1 (Nov 2026).
- **Yang, L., et al. (2024).** *Depth Anything V2 / DA-2K Relative Depth Benchmark.* (`Depth-Anything/DA-2K`).
- **Yang, et al. (2026).** *SpatialProbe: Diagnosing Internal 3D Representations of Vision-Language Models for Fine-Grained Spatial Reasoning.* arXiv:2611.39740v2 (Nov 2026).
- **Ye, et al. (2025).** *When Eyes and Ears Disagree...* arXiv:2511.10059v1 (Nov 2025).
- **Zha, et al. (2026).** *Illusion-Aware Visual Preprocessing and Anti-Illusion Prompting for Classic Illusion Understanding in Vision-Language Models.* arXiv:2605.08841v1 (May 2026).
- **Zhang, et al. (2025).** *SpinBench: Perspective and Rotation as a Lens on Spatial Reasoning in VLMs.* arXiv:2509.25390v2 (Sep 2025).
- **Zhang, et al. (2026).** *Level-k Distinguishable Mechanisms...* arXiv:2608.21296v2 (Aug 2026).
- **Zou, Z., & Marttinen, P. (2026).** *Seeing Depth but Choosing Cues in Vision-Language Models.* arXiv:2610.17976v1 (Oct 2026).
