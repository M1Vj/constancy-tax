"""Regression tests covering causal masking fixes, unbiased bootstrap, offline analysis, figures, and static hygiene."""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
import py_compile
import subprocess
import symtable
import sys

import numpy as np
from PIL import Image
import pytest
from scipy import stats
import torch
import torch.nn as nn

from constancy_tax.interventions import (
    build_llm_4d_sdpa_mask,
    build_vit_bidirectional_mask,
)
from constancy_tax.manifests import scan_repo_privacy, verify_sha256_manifest
from constancy_tax.psychometrics import constancy_tax_ratio, fit_psychometric_pse
from constancy_tax.stimuli import ORIENTATIONS_DEG, generate_corridor, generate_ponzo
from constancy_tax.token_mapper import ArchitectureTokenMapper
from constancy_tax.vlm_adapter import VLMAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_results  # noqa: E402
import generate_paper_figures  # noqa: E402


def test_qwen25_vit_fullatt_layers_preserve_window_index_permutation() -> None:
    """Qwen2.5-VL keeps hidden_states in window_index order through ALL blocks including fullatt [7,15,23,31]."""
    torch.manual_seed(17)
    N = 16  # 4 merge units x 4 patches each
    D = 16
    H = 2

    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = H
            self.qkv = nn.Linear(D, 3 * D, bias=False)
            self.proj = nn.Linear(D, D, bias=False)

        def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, **kwargs):
            return hidden_states

    class _DummyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _DummyAttn()

    class _DummyQwen25ViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Block 0 = windowed, Block 1 = fullatt (simulating layers [7, 15, 23, 31])
            self.blocks = nn.ModuleList([_DummyBlock(), _DummyBlock()])
            self._widx = torch.tensor([2, 0, 3, 1], dtype=torch.long)  # merge-unit permutation

        def get_window_index(self):
            return self._widx, [0, 8, 16]

        def forward(self, x_canon: torch.Tensor) -> torch.Tensor:
            widx, _cu_win = self.get_window_index()
            # Expand merge-unit permutation to patch granularity (matches HF Qwen2_5_VisionTransformerPretrainedModel)
            patch_widx = (widx[:, None] * 4 + torch.arange(4)[None, :]).reshape(-1)
            inv_patch = torch.argsort(patch_widx)
            h = x_canon[patch_widx]  # permuted ONCE before block loop!
            cu_full_t = torch.tensor([0, x_canon.shape[0]], dtype=torch.int32)
            # Full-attention layer (in vit_fullatt_layers) still receives window-permuted h!
            h = self.blocks[1].attn(h, cu_full_t)
            return h[inv_patch]

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _DummyQwen25ViT()

    adapter = VLMAdapter.__new__(VLMAdapter)
    adapter.family = "qwen2_5_vl"
    adapter.cfg = {"vit_fullatt_layers": [1]}
    adapter.model = _DummyModel()

    # Canonical mask blocks target token 0 from attending to inducer token 12 (different merge unit!)
    vit_mask = torch.zeros((1, 1, N, N), dtype=torch.float32)
    vit_mask[0, 0, 0, 12] = torch.finfo(torch.float32).min

    x_base = torch.randn(N, D)
    x_pert = x_base.clone()
    x_pert[12] += 1000.0  # Perturb ONLY canonical inducer token 12

    with adapter._vit_mask_context(vit_mask) as counter:
        out1 = adapter.model.visual(x_base)
        out2 = adapter.model.visual(x_pert)

    assert counter["calls"] == 2
    # Canonical target token 0 MUST stay invariant to +1000 perturbation on canonical inducer 12 at fullatt block!
    assert torch.allclose(out1[0], out2[0], atol=1e-4)


def test_all_visual_edit_arm_excludes_structural_break_tokens() -> None:
    """edit_arm='all_visual' must exclude [IMG_BREAK]/[IMG_END] (Pixtral) and image_newline (LLaVA-OV)."""
    for family, img_size, expected_total, expected_breaks in (
        ("pixtral", 448, 812, 28),
        ("llava_onevision", 384, 1485, 27),
    ):
        mapper = ArchitectureTokenMapper(family=family, image_size=img_size)
        breaks = set(mapper.special_break_indices())
        assert len(breaks) == expected_breaks
        rel_idxs = [i for i in range(expected_total) if i not in breaks]
        assert len(rel_idxs) == expected_total - expected_breaks
        assert not (set(rel_idxs) & breaks)


def test_stratified_bootstrap_contains_point_estimates_under_orientation_offsets() -> None:
    """Stratified cluster bootstrap must contain point (mu, beta) even under large per-orientation offsets."""
    rng = np.random.default_rng(99)
    lrs = np.linspace(-0.4, 0.4, 11)
    ori_offsets = {0: -0.45, 90: -0.65, 180: +0.40, 270: +0.70}
    records = []
    for ori in ORIENTATIONS_DEG:
        for lr in lrs:
            dm = 7.0 * (float(lr) - ori_offsets[ori]) + float(rng.normal(0.0, 0.12))
            records.append({"log_ratio": float(lr), "orientation_deg": ori, "delta_logit": dm})

    fit = fit_psychometric_pse(records, n_bootstrap=400, seed=11)
    assert fit.mu_ci95[0] <= fit.mu_pse <= fit.mu_ci95[1]
    assert fit.beta_ci95[0] <= fit.beta <= fit.beta_ci95[1]
    assert fit.mu_censored_at_bound is False

    # Bound censoring detection on strictly negative non-crossing curve
    cens_recs = [
        {"log_ratio": float(lr), "orientation_deg": ori, "delta_logit": -0.8 + 0.1 * float(lr)}
        for ori in ORIENTATIONS_DEG
        for lr in lrs
    ]
    cfit = fit_psychometric_pse(cens_recs, n_bootstrap=100, seed=11)
    assert cfit.mu_censored_at_bound is True
    assert all(v["censored_at_bound"] for v in cfit.per_orientation.values())


def test_constancy_tax_ratio_signed_numerator_penalizes_worsening() -> None:
    """Illusion worsening (|mu_ablated| > |mu_base|) must produce a negative frac_illusion_drop."""
    worsened = constancy_tax_ratio(mu_base=-0.10, mu_ablated=-0.20, acc_3d_base=0.80, acc_3d_ablated=0.60)
    assert worsened["frac_illusion_drop"] is not None and worsened["frac_illusion_drop"] < -0.99
    assert worsened["t_const"] is not None and worsened["t_const"] < 0.0

    improved = constancy_tax_ratio(mu_base=-0.10, mu_ablated=-0.04, acc_3d_base=0.80, acc_3d_ablated=0.60)
    assert improved["frac_illusion_drop"] is not None and math.isclose(improved["frac_illusion_drop"], 0.60, rel_tol=1e-6)


def test_c6_edge_match_diagnostics_and_strict_mode() -> None:
    """Verify edge_match_ratio & bg_shortfall_edges reporting and strict_match enforcement."""
    mapper = ArchitectureTokenMapper(family="internvl3", image_size=448)
    stim_corr = generate_corridor(0.0, depth_ratio=3.0, size=448)
    vparts_corr = mapper.partition_vit_tokens(stim_corr.mask_A, stim_corr.mask_B, stim_corr.mask_inducer)
    _m, st = build_vit_bidirectional_mask(vparts_corr, mode="background_control", strict_match=False)
    assert 0.5 < st["edge_match_ratio"] < 1.0
    assert st["bg_shortfall_edges"] > 0
    with pytest.raises(ValueError, match="shortfall"):
        build_vit_bidirectional_mask(vparts_corr, mode="background_control", strict_match=True)

    stim_ponzo = generate_ponzo(0.0, convergence_deg=40.0, size=448)
    vparts_p = mapper.partition_vit_tokens(stim_ponzo.mask_A, stim_ponzo.mask_B, stim_ponzo.mask_inducer)
    _mp, stp = build_vit_bidirectional_mask(vparts_p, mode="background_control", strict_match=True)
    assert stp["edge_match_ratio"] == 1.0
    assert stp["bg_shortfall_edges"] == 0

    lparts_p = mapper.partition_llm_tokens(stim_ponzo.mask_A, stim_ponzo.mask_B, stim_ponzo.mask_inducer)
    _ml, stl = build_llm_4d_sdpa_mask(4 + lparts_p.total_visual_tokens + 8, 4, lparts_p, mode="background_control")
    assert "edge_match_ratio" in stl and "bg_shortfall_edges" in stl


def test_analyze_results_no_torch_import_and_parity_guards() -> None:
    """analyze_results must import cleanly without torch, use predictive Student-t, guard matched-n, and quarantine Qwen2.5 ViT."""
    # Subprocess test blocking any import of torch via sys.meta_path
    code = (
        "import sys\n"
        "class _BlockTorch:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ImportError('torch blocked in base CPU test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
        "import analyze_results\n"
        "assert 'torch' not in sys.modules\n"
        "assert analyze_results.verify_sha256_manifest is not None\n"
        "assert analyze_results.constancy_tax_ratio is not None\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"

    # Predictive Student-t exact check (n=3 -> df=2, factor sqrt(1 + 1/3))
    c2 = analyze_results._compute_zscore_vs_null(0.05, [0.01, 0.02, 0.00])
    assert c2["n_seeds"] == 3 and c2["df"] == 2
    expected_t = (0.05 - 0.01) / (np.std([0.01, 0.02, 0.00], ddof=1) * math.sqrt(1.0 + 1.0 / 3.0))
    assert math.isclose(c2["t_pred"], expected_t, rel_tol=1e-9)
    assert math.isclose(c2["p_one_sided"], float(stats.t.sf(expected_t, df=2)), rel_tol=1e-9)

    # Verify committed analysis_summary.json & analysis_tables.md properties directly
    summary = json.loads((REPO_ROOT / "results" / "analysis_summary.json").read_text(encoding="utf-8"))
    tables_md = (REPO_ROOT / "results" / "analysis_tables.md").read_text(encoding="utf-8")
    assert "undef (<52%)" in tables_md
    assert "undef (Δ=0)" not in tables_md
    assert "quarantined*" in tables_md
    assert summary["models"]["qwen25_vl_7b"]["h2"]["arms"]["vit_inducer"]["quarantined"] is True
    assert summary["models"]["internvl3_2b"]["h2"]["arms"]["vit_inducer"]["constancy_3d"]["drop_3d_pp"] is None
    assert summary["models"]["llava_ov_0_5b"]["verdicts"]["K2_kills_H2"] is True
    assert summary["models"]["pixtral_12b"]["verdicts"]["K2_kills_H2"] is True
    assert summary["cross_family"]["K2_cross_family_kills_H2"] is True


def test_generate_figures_smoke_300_dpi(tmp_path: Path) -> None:
    """Verify all 5 publication figures regenerate deterministically at 300 DPI."""
    results_dir = REPO_ROOT / "results"
    all_res = {}
    for p in sorted(results_dir.iterdir()):
        if p.is_dir() and p.name != "manifests":
            r = generate_paper_figures._load_model_results(results_dir, p.name)
            if "baseline" in r:
                all_res[p.name] = r
    assert len(all_res) == 5
    outs = [
        generate_paper_figures.make_fig1_stimuli_and_psychometrics(all_res, "internvl3_2b", tmp_path),
        generate_paper_figures.make_fig2_depth_subspace_and_phantom(all_res, tmp_path),
        generate_paper_figures.make_fig3_h1_constancy_tax(all_res, "internvl3_2b", tmp_path),
        generate_paper_figures.make_fig4_h1_vs_h2_shootout(all_res, "internvl3_2b", tmp_path),
        generate_paper_figures.make_fig5_cross_family_summary(all_res, tmp_path),
    ]
    assert len(outs) == 5
    for out in outs:
        assert out.is_file() and out.stat().st_size > 20_000
        with Image.open(out) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 300 and round(dpi[1]) == 300


def test_all_python_files_compile_with_zero_undefined_globals_and_verified_manifests() -> None:
    """Static py_compile + symtable guard across all repo .py files plus 6/6 SHA-256 manifest verification."""
    builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__package__", "__spec__", "__cached__", "__class__"}

    def _find_undef(tbl: symtable.SymbolTable, scope_def: set[str]) -> list[str]:
        local_def = set(scope_def)
        for sym in tbl.get_symbols():
            if sym.is_assigned() or sym.is_imported() or sym.is_parameter() or sym.is_declared_global() or sym.is_namespace():
                local_def.add(sym.get_name())
        undef = []
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if sym.is_referenced() and not (
                sym.is_assigned()
                or sym.is_imported()
                or sym.is_parameter()
                or sym.is_local()
                or sym.is_free()
                or name in local_def
                or name in builtin_names
            ):
                undef.append(name)
        for ch in tbl.get_children():
            undef.extend(_find_undef(ch, local_def))
        return undef

    py_files = sorted(
        list((REPO_ROOT / "src").rglob("*.py"))
        + list((REPO_ROOT / "scripts").rglob("*.py"))
        + list((REPO_ROOT / "tests").rglob("*.py"))
    )
    assert len(py_files) >= 15
    for sp in py_files:
        py_compile.compile(str(sp), doraise=True)
        code = sp.read_text(encoding="utf-8")
        undefs = _find_undef(symtable.symtable(code, str(sp), "exec"), set())
        assert not undefs, f"Undefined globals in {sp.relative_to(REPO_ROOT)}: {undefs}"

    results_dir = REPO_ROOT / "results"
    manifests = sorted((results_dir / "manifests").glob("*_manifest.json"))
    assert len(manifests) == 6
    for mp in manifests:
        base_dir = results_dir if mp.name == "master_manifest.json" else results_dir / mp.name.replace("_manifest.json", "")
        ok, errs = verify_sha256_manifest(base_dir, mp)
        assert ok, f"Manifest {mp.name} failed: {errs}"
    assert scan_repo_privacy(REPO_ROOT) == []


def test_all_markdown_tables_are_gfm_valid() -> None:
    """Verify every Markdown table in the repo has balanced columns and zero unescaped pipes in cells."""
    import re

    md_files = [p for p in sorted(REPO_ROOT.rglob("*.md")) if ".git" not in p.parts and ".venv" not in p.parts]
    assert len(md_files) >= 3
    for p in md_files:
        lines = p.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            if lines[i].lstrip().startswith("|"):
                block = []
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    block.append((i + 1, lines[i]))
                    i += 1
                col_counts = []
                for ln, row in block:
                    parts = re.split(r"(?<!\\)\|", row.strip())
                    if parts and parts[0] == "":
                        parts = parts[1:]
                    if parts and parts[-1] == "":
                        parts = parts[:-1]
                    col_counts.append((ln, len(parts)))
                unique_cols = {c for _, c in col_counts}
                assert len(unique_cols) == 1, f"Unbalanced GFM table columns in {p.relative_to(REPO_ROOT)}: {col_counts[:5]}"
            else:
                i += 1
