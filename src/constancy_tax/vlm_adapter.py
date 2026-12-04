"""Unified white-box VLM adapter for all 4 families & 7 ungated models in CONSTANCY-TAX v1.1.

Supports:
- Qwen2.5-VL (3B, 7B, 32B) with packed cu_seqlens ViT + M-RoPE
- Qwen3-VL (8B) with transformers>=4.57, direct non-thinking prefix, post-DeepStack min_layer=3
- InternVL3-8B-hf with GotOcr2ImageProcessorFast(crop_to_patches=False, max_patches=1)
- LLaVA-OneVision-Qwen2-7B-OV-hf with dynamic AnyRes (1485) / base (729) visual-token verification
- Pixtral-12B (Mistral LLM backbone) with [IMG_BREAK]/[IMG_END] row-break stride 29 (812 visual tokens)
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interventions import (
    CachedTargetClampController,
    LayerDepthBasis,
    apply_packed_cu_seqlens_vit_sdpa,
    build_llm_4d_sdpa_mask,
    build_vit_bidirectional_mask,
    compute_attention_hull_leakage,
)
from .token_mapper import ArchitectureTokenMapper, TokenPartitions


class VLMAdapter:
    """Architecture-agnostic white-box hook & scoring interface for CONSTANCY-TAX."""

    def __init__(self, model_cfg: Dict[str, Any], device: str = "cuda") -> None:
        self.cfg = dict(model_cfg)
        self.hf_id = self.cfg["hf_id"]
        self.family = self.cfg["family"]
        self.image_size = int(self.cfg["image_size"])
        self.min_intervention_layer = int(self.cfg.get("min_intervention_layer", 0))
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        if self.cfg.get("hf_transfer", False):
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

        self.mapper = ArchitectureTokenMapper(
            family=self.family,
            image_size=self.image_size,
            patch_size=self.cfg.get("patch_size"),
            merge_size=self.cfg.get("merge_size"),
        )
        self.model: Any = None
        self.processor: Any = None
        self.tokenizer: Any = None
        self._load_model()

    def _load_model(self) -> None:
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        req_ver = self.cfg.get("requires_transformers_min")
        if req_ver:
            from packaging.version import Version
            if Version(transformers.__version__) < Version(req_ver):
                raise RuntimeError(
                    f"{self.hf_id} requires transformers>={req_ver}, found {transformers.__version__}"
                )

        proc_kwargs: Dict[str, Any] = {}
        if self.family in ("qwen2_5_vl", "qwen3_vl"):
            px = self.image_size * self.image_size
            proc_kwargs["min_pixels"] = px
            proc_kwargs["max_pixels"] = px

        self.processor = AutoProcessor.from_pretrained(self.hf_id, **proc_kwargs)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

        # Reviewer C P1-2: InternVL3 uses GotOcr2ImageProcessorFast(crop_to_patches=False, max_patches=1)
        if self.family == "internvl3":
            img_proc = getattr(self.processor, "image_processor", None)
            if img_proc is not None:
                if hasattr(img_proc, "crop_to_patches"):
                    img_proc.crop_to_patches = False
                if hasattr(img_proc, "max_patches"):
                    img_proc.max_patches = 1
                if hasattr(img_proc, "min_patches"):
                    img_proc.min_patches = 1

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "attn_implementation": "sdpa",
            "device_map": "auto" if self.device.type == "cuda" else None,
        }

        if self.family == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.hf_id, **load_kwargs)
        elif self.family == "llava_onevision":
            from transformers import LlavaOnevisionForConditionalGeneration
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(self.hf_id, **load_kwargs)
        elif self.family == "pixtral":
            from transformers import LlavaForConditionalGeneration
            self.model = LlavaForConditionalGeneration.from_pretrained(self.hf_id, **load_kwargs)
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(self.hf_id, **load_kwargs)

        self.model.eval()
        if self.device.type != "cuda":
            self.model.to(self.device)

    @property
    def decoder_layers(self) -> nn.ModuleList:
        """Return the LLM transformer decoder layers ModuleList across all 4 families."""
        candidates = [
            ("model", "language_model", "layers"),
            ("language_model", "model", "layers"),
            ("language_model", "layers"),
            ("model", "layers"),
        ]
        for chain in candidates:
            obj = self.model
            ok = True
            for attr in chain:
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(obj, nn.ModuleList):
                return obj
        raise AttributeError(f"Could not locate LLM decoder layers on {type(self.model)}")

    @property
    def vision_module(self) -> nn.Module:
        for chain in [("model", "visual"), ("visual",), ("vision_tower",), ("vision_model",)]:
            obj = self.model
            ok = True
            for attr in chain:
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(obj, nn.Module):
                return obj
        raise AttributeError(f"Could not locate vision encoder on {type(self.model)}")

    @property
    def lm_head_weight(self) -> torch.Tensor:
        out_emb = self.model.get_output_embeddings()
        return out_emb.weight.detach()

    @property
    def num_decoder_layers(self) -> int:
        return len(self.decoder_layers)

    def format_prompt(self, question: str) -> str:
        """Construct non-thinking single-token forced-choice prompt with image prefix strictly first."""
        if self.family in ("qwen2_5_vl", "qwen3_vl"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            # Reviewer C P1-2: Qwen3-VL-8B-Instruct chat_template has NO enable_thinking kwarg
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return text + "Answer: "
        if self.family == "internvl3":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return text + "Answer: "
        if self.family == "llava_onevision":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return text + "Answer: "
        if self.family == "pixtral":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            try:
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                text = f"<s>[INST][IMG]\n{question}[/INST]"
            return text + "Answer: "
        raise ValueError(f"Unsupported family: {self.family}")

    def prepare_inputs(self, image: Image.Image, question: str) -> Dict[str, Any]:
        """Tokenize single image + prompt and move tensors to model device."""
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.BICUBIC)
        prompt = self.format_prompt(question)
        proc_extra: Dict[str, Any] = {}
        if self.family == "internvl3":
            # Explicitly enforce single-tile no-crop mode on GotOcr2ImageProcessorFast
            proc_extra["crop_to_patches"] = False
            proc_extra["max_patches"] = 1
        try:
            inputs = self.processor(text=[prompt], images=[image], return_tensors="pt", **proc_extra)
        except TypeError:
            inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        out: Dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(self.device)
            else:
                out[k] = v
        return out

    def find_visual_token_span(self, input_ids: torch.Tensor) -> Tuple[int, int]:
        """Locate exact [vis_start, vis_end) span of visual tokens in input_ids and verify count."""
        ids = input_ids[0].tolist()
        cfg = self.model.config
        vis_token_ids = set()
        for attr in ("image_token_id", "image_token_index", "img_context_token_id"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int):
                vis_token_ids.add(val)

        # Pixtral includes [IMG], [IMG_BREAK], [IMG_END] as contiguous visual sequence!
        if self.family == "pixtral":
            for tok_str in ("[IMG]", "[IMG_BREAK]", "[IMG_END]"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    vis_token_ids.add(tid)
        elif self.family == "internvl3":
            for tok_str in ("<IMG_CONTEXT>", "<image>"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    vis_token_ids.add(tid)
        elif self.family in ("qwen2_5_vl", "qwen3_vl"):
            for tok_str in ("<|image_pad|>",):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    vis_token_ids.add(tid)
        elif self.family == "llava_onevision":
            for tok_str in ("<image>",):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    vis_token_ids.add(tid)

        positions = [i for i, tid in enumerate(ids) if tid in vis_token_ids]
        if not positions:
            raise RuntimeError(f"No visual token IDs {vis_token_ids} found in input_ids for {self.hf_id}")
        vis_start, vis_end = positions[0], positions[-1] + 1
        actual_count = vis_end - vis_start
        self.mapper.assert_matches_runtime_token_count(actual_count)
        return vis_start, vis_end

    def resolve_choice_token_id(self, word: str) -> int:
        """Resolve exact first token ID for forced-choice answer after 'Answer: '."""
        # Try bare word (since prompt ends with 'Answer: ', next token typically starts without leading space)
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Could not tokenize choice word {word!r}")
        return int(ids[0])

    @torch.inference_mode()
    def extract_visual_features(
        self,
        images: Sequence[Image.Image],
        token_sets_A: Sequence[Sequence[int]],
        token_sets_B: Sequence[Sequence[int]],
        layers: Sequence[int],
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Extract causal-prefix mean-pooled visual embeddings (h_bar_A, h_bar_B) across layers.

        Uses a constant minimal prompt so visual prefix has zero question leakage.
        """
        valid_layers = [l for l in layers if l >= self.min_intervention_layer]
        d_model = int(self.cfg["hidden_size"])
        N = len(images)
        H_A = {l: np.zeros((N, d_model), dtype=np.float32) for l in valid_layers}
        H_B = {l: np.zeros((N, d_model), dtype=np.float32) for l in valid_layers}
        dec_layers = self.decoder_layers

        for idx in range(N):
            inputs = self.prepare_inputs(images[idx], "Describe.")
            vis_start, _ = self.find_visual_token_span(inputs["input_ids"])
            idx_A = [vis_start + i for i in token_sets_A[idx]]
            idx_B = [vis_start + i for i in token_sets_B[idx]]
            if not idx_A or not idx_B:
                continue

            captured: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_hook(l_i: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    captured[l_i] = h[0].detach()
                return _hook

            for l_i in valid_layers:
                handles.append(dec_layers[l_i].register_forward_hook(_make_hook(l_i)))
            try:
                _ = self.model(**inputs, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            tA = torch.as_tensor(idx_A, device=self.device, dtype=torch.long)
            tB = torch.as_tensor(idx_B, device=self.device, dtype=torch.long)
            for l_i in valid_layers:
                h_l = captured[l_i].float()
                H_A[l_i][idx] = h_l[tA].mean(dim=0).cpu().numpy()
                H_B[l_i][idx] = h_l[tB].mean(dim=0).cpu().numpy()

        return {l: (H_A[l], H_B[l]) for l in valid_layers}

    @contextmanager
    def _vit_mask_context(self, vit_mask: torch.Tensor) -> Iterator[None]:
        """Temporarily inject pre-merge bidirectional ViT mask into vision encoder attention blocks."""
        vit = self.vision_module
        patched: List[Tuple[nn.Module, Any]] = []

        if self.family in ("qwen2_5_vl", "qwen3_vl"):
            # Patch Qwen2.5-VL / Qwen3-VL ViT attention blocks handling packed cu_seqlens!
            blocks = getattr(vit, "blocks", [])
            # Capture window_index if Qwen2.5-VL computes it during forward
            win_holder: Dict[str, Optional[torch.Tensor]] = {"window_index": None}
            orig_get_win = getattr(vit, "get_window_index", None)
            if callable(orig_get_win):
                def _wrapped_get_win(*args: Any, **kwargs: Any) -> Any:
                    res = orig_get_win(*args, **kwargs)
                    win_holder["window_index"] = res[0]
                    return res
                vit.get_window_index = _wrapped_get_win  # type: ignore[assignment]
                patched.append((vit, ("get_window_index", orig_get_win)))

            fullatt = set(self.cfg.get("vit_fullatt_layers", []))
            for b_idx, blk in enumerate(blocks):
                attn = getattr(blk, "attn", None)
                if attn is None:
                    continue
                orig_fwd = attn.forward

                def _make_qwen_vit_fwd(mod: nn.Module, orig_fn: Any, is_full: bool):
                    def _fwd(hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, *args: Any, **kwargs: Any):
                        # Replicate Qwen2.5/Qwen3 ViT QKV projection + RoPE, then call masked packed SDPA
                        rotary_pos_emb = kwargs.get("rotary_pos_emb", args[0] if len(args) > 0 else None)
                        position_embeddings = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
                        seq_length = hidden_states.shape[0]
                        qkv = mod.qkv(hidden_states).reshape(seq_length, 3, mod.num_heads, -1).permute(1, 0, 2, 3)
                        q, k, v = qkv.unbind(0)
                        if position_embeddings is not None:
                            cos, sin = position_embeddings
                            cos = cos.unsqueeze(1)
                            sin = sin.unsqueeze(1)
                            def _rot_half(x: torch.Tensor) -> torch.Tensor:
                                x1 = x[..., : x.shape[-1] // 2]
                                x2 = x[..., x.shape[-1] // 2 :]
                                return torch.cat((-x2, x1), dim=-1)
                            q = (q * cos) + (_rot_half(q) * sin)
                            k = (k * cos) + (_rot_half(k) * sin)
                        elif rotary_pos_emb is not None:
                            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
                            cos = emb.cos().unsqueeze(1).to(q.dtype)
                            sin = emb.sin().unsqueeze(1).to(q.dtype)
                            def _rot_half(x: torch.Tensor) -> torch.Tensor:
                                x1 = x[..., : x.shape[-1] // 2]
                                x2 = x[..., x.shape[-1] // 2 :]
                                return torch.cat((-x2, x1), dim=-1)
                            q = (q * cos) + (_rot_half(q) * sin)
                            k = (k * cos) + (_rot_half(k) * sin)
                        q_t = q.transpose(0, 1)  # (H, L, D)
                        k_t = k.transpose(0, 1)
                        v_t = v.transpose(0, 1)
                        widx = None if is_full else win_holder["window_index"]
                        out = apply_packed_cu_seqlens_vit_sdpa(
                            q_t, k_t, v_t, cu_seqlens, vit_mask, window_index=widx
                        )
                        out = out.transpose(0, 1).reshape(seq_length, -1)
                        return mod.proj(out)

                    return _fwd

                is_full_layer = (self.family == "qwen3_vl") or (b_idx in fullatt)
                attn.forward = _make_qwen_vit_fwd(attn, orig_fwd, is_full_layer)  # type: ignore[assignment]
                patched.append((attn, ("forward", orig_fwd)))
        else:
            # Dense bidirectional ViTs (InternVL3, SigLIP / LLaVA-OV, Pixtral):
            # Intercept torch.nn.functional.scaled_dot_product_attention when L == vit_mask.shape[-1]
            orig_sdpa = F.scaled_dot_product_attention
            N_vit = vit_mask.shape[-1]

            def _masked_sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Any = None, **kwargs: Any):
                if query.shape[-2] == N_vit and key.shape[-2] == N_vit:
                    m = vit_mask.to(device=query.device, dtype=query.dtype)
                    if attn_mask is not None:
                        m = m + attn_mask.to(device=query.device, dtype=query.dtype)
                    return orig_sdpa(query, key, value, attn_mask=m, **kwargs)
                return orig_sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

            F.scaled_dot_product_attention = _masked_sdpa  # type: ignore[assignment]
            patched.append((F, ("scaled_dot_product_attention", orig_sdpa)))

        try:
            yield
        finally:
            for mod, (attr, orig) in reversed(patched):
                setattr(mod, attr, orig)

    @contextmanager
    def _llm_4d_mask_context(self, llm_mask: torch.Tensor) -> Iterator[Dict[str, int]]:
        """Inject exact 4D additive SDPA float mask on LLM decoder layers only (S == seq_len)."""
        orig_sdpa = F.scaled_dot_product_attention
        S = llm_mask.shape[-1]
        counter = {"calls": 0}

        def _masked_llm_sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Any = None, is_causal: bool = False, **kwargs: Any):
            if query.shape[-2] == S and key.shape[-2] == S:
                counter["calls"] += 1
                m = llm_mask.to(device=query.device, dtype=query.dtype)
                # Explicit 4D causal+edge mask supersedes is_causal=True (PyTorch SDPA forbids both)
                return orig_sdpa(query, key, value, attn_mask=m, is_causal=False, **kwargs)
            return orig_sdpa(query, key, value, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

        F.scaled_dot_product_attention = _masked_llm_sdpa  # type: ignore[assignment]
        try:
            yield counter
        finally:
            F.scaled_dot_product_attention = orig_sdpa  # type: ignore[assignment]

    @torch.inference_mode()
    def score_pair_choice(
        self,
        image: Image.Image,
        question: str,
        choice_0: str,
        choice_1: str,
        intervention: Optional[Dict[str, Any]] = None,
        llm_partitions: Optional[TokenPartitions] = None,
        vit_partitions: Optional[TokenPartitions] = None,
    ) -> Tuple[float, float]:
        """Return (logP(choice_0), logP(choice_1)) under optional H1 clamp or H2 attention mask."""
        inputs = self.prepare_inputs(image, question)
        tok0 = self.resolve_choice_token_id(choice_0)
        tok1 = self.resolve_choice_token_id(choice_1)

        if intervention is None or intervention.get("type") in (None, "none"):
            logits = self.model(**inputs, use_cache=False).logits[0, -1, :].float()
        else:
            itype = intervention["type"]
            vis_start, vis_end = self.find_visual_token_span(inputs["input_ids"])

            if itype == "h1_clamp":
                layer_bases: Mapping[int, LayerDepthBasis] = intervention["layer_bases"]
                lam = float(intervention["lam"])
                edit_arm = intervention.get("edit_arm", "targets")
                if edit_arm == "targets" and llm_partitions is not None:
                    rel_idxs = list(llm_partitions.target_A) + list(llm_partitions.target_B)
                else:
                    rel_idxs = list(range(vis_end - vis_start))
                abs_idxs = [vis_start + i for i in rel_idxs]

                ctrl = CachedTargetClampController(
                    decoder_layers=self.decoder_layers,
                    layer_bases=layer_bases,
                    edit_token_indices_per_batch=[abs_idxs],
                    min_allowed_layer=self.min_intervention_layer,
                )
                # Pass 1: clean cache
                with ctrl.record_clean():
                    _ = self.model(**inputs, use_cache=False)
                # Pass 2: cached-target affine clamp
                with ctrl.apply_clamp(lam=lam):
                    logits = self.model(**inputs, use_cache=False).logits[0, -1, :].float()

            elif itype in ("h2_llm", "h2_vit", "h2_both"):
                assert llm_partitions is not None, "H2 requires llm_partitions"
                mask_mode = intervention.get("mask_mode", "inducer")
                block_ans = bool(intervention.get("block_answer_from_inducer", False))
                seed = int(intervention.get("seed", 20261204))
                seq_len = int(inputs["input_ids"].shape[1])

                if itype == "h2_llm":
                    m_llm, _ = build_llm_4d_sdpa_mask(
                        seq_len=seq_len,
                        visual_offset=vis_start,
                        partitions=llm_partitions,
                        mode=mask_mode,
                        block_answer_from_inducer=block_ans,
                        seed=seed,
                        dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                        device=self.device,
                    )
                    with self._llm_4d_mask_context(m_llm) as cnt:
                        logits = self.model(**inputs, use_cache=False).logits[0, -1, :].float()
                    if cnt["calls"] == 0:
                        raise RuntimeError(f"H2 LLM 4D SDPA mask did not intercept any attention call for {self.hf_id}!")
                elif itype == "h2_vit":
                    assert vit_partitions is not None, "h2_vit requires vit_partitions"
                    m_vit, _ = build_vit_bidirectional_mask(
                        vit_partitions=vit_partitions,
                        mode=mask_mode,
                        seed=seed,
                        dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                        device=self.device,
                    )
                    with self._vit_mask_context(m_vit):
                        logits = self.model(**inputs, use_cache=False).logits[0, -1, :].float()
                else:  # h2_both
                    assert vit_partitions is not None, "h2_both requires vit_partitions"
                    m_vit, _ = build_vit_bidirectional_mask(
                        vit_partitions=vit_partitions,
                        mode=mask_mode,
                        seed=seed,
                        dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                        device=self.device,
                    )
                    m_llm, _ = build_llm_4d_sdpa_mask(
                        seq_len=seq_len,
                        visual_offset=vis_start,
                        partitions=llm_partitions,
                        mode=mask_mode,
                        block_answer_from_inducer=block_ans,
                        seed=seed,
                        dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                        device=self.device,
                    )
                    with self._vit_mask_context(m_vit), self._llm_4d_mask_context(m_llm):
                        logits = self.model(**inputs, use_cache=False).logits[0, -1, :].float()
            else:
                raise ValueError(f"Unknown intervention type: {itype!r}")

        log_probs = F.log_softmax(logits, dim=-1)
        return float(log_probs[tok0].item()), float(log_probs[tok1].item())

    @torch.inference_mode()
    def unembedding_orthogonality_audit(self, U_perp: np.ndarray) -> Dict[str, float]:
        """Measure cosine similarity between U_perp and answer unembedding contrast W_U[Red]-W_U[Blue]."""
        w_u = self.lm_head_weight.float().cpu().numpy()
        t_red = self.resolve_choice_token_id("Red")
        t_blue = self.resolve_choice_token_id("Blue")
        diff = w_u[t_red] - w_u[t_blue]
        diff /= max(float(np.linalg.norm(diff)), 1e-12)
        if diff.shape[0] != U_perp.shape[0]:
            return {"max_abs_cos": float("nan"), "proj_norm": float("nan")}
        projs = U_perp.T @ diff
        return {
            "max_abs_cos": float(np.max(np.abs(projs))),
            "u1_abs_cos": float(abs(projs[0])),
            "subspace_proj_norm": float(np.linalg.norm(projs)),
        }

    @torch.inference_mode()
    def measure_attention_hull_diagnostics(
        self,
        images: Sequence[Image.Image],
        questions: Sequence[str],
        partitions_list: Sequence[TokenPartitions],
    ) -> Dict[str, float]:
        """Compute per-layer Attention-Hull Leakage Index L_hull^(l) on a small diagnostic batch."""
        # Switch temporarily to eager attention if supported
        orig_impl = getattr(self.model.config, "_attn_implementation", "sdpa")
        try:
            self.model.set_attn_implementation("eager")
        except Exception:
            pass
        layer_vals: Dict[int, List[float]] = {}
        try:
            for im, q, parts in zip(images, questions, partitions_list):
                inputs = self.prepare_inputs(im, q)
                vis_start, _ = self.find_visual_token_span(inputs["input_ids"])
                out = self.model(**inputs, use_cache=False, output_attentions=True)
                attns = getattr(out, "attentions", None)
                if not attns:
                    continue
                for l_idx, a_t in enumerate(attns):
                    if a_t is None:
                        continue
                    val = compute_attention_hull_leakage(a_t, vis_start, parts)
                    layer_vals.setdefault(l_idx, []).append(val)
        finally:
            try:
                self.model.set_attn_implementation(orig_impl)
            except Exception:
                pass
        return {str(l): float(np.mean(vs)) for l, vs in sorted(layer_vals.items()) if vs}
