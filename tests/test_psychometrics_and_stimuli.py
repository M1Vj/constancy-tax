"""Unit tests for stimuli, counterbalancing, orientation invariance, and psychometric PSE fitting."""

from __future__ import annotations

import math

import numpy as np
import pytest

from constancy_tax.psychometrics import (
    constancy_tax_ratio,
    counterbalanced_margin,
    evaluate_stage0_gates,
    fit_psychometric_pse,
)
from constancy_tax.stimuli import (
    DEFAULT_LOG_RATIOS,
    ORIENTATIONS_DEG,
    build_constancy_3d_suite,
    build_psychometric_suite,
    generate_blind_stimulus,
    generate_muller_lyer,
    generate_nuisance_corpus,
)


def test_psychometric_counterbalance_cancels_arbitrary_bias() -> None:
    """Color and option-order swaps must cancel arbitrary constant logit biases to < 1e-7."""
    true_signal = 1.37  # Target A truly favored by +1.37 logits
    rng = np.random.default_rng(42)
    for _ in range(50):
        color_bias = float(rng.uniform(-5.0, 5.0))  # arbitrary preference for Red over Blue
        option_bias = float(rng.uniform(-4.0, 4.0))  # arbitrary preference for option 1 over option 2
        baseline = float(rng.uniform(-3.0, 3.0))

        # RB, o1 (Red first, Blue second): Red=A, Blue=B
        l_rb_o1 = (baseline + 0.5 * true_signal + color_bias + option_bias, baseline - 0.5 * true_signal)
        # RB, o2 (Blue first, Red second): Red=A, Blue=B
        l_rb_o2 = (baseline + 0.5 * true_signal + color_bias, baseline - 0.5 * true_signal + option_bias)
        # BR, o1 (Red first, Blue second): Blue=A, Red=B
        l_br_o1 = (baseline - 0.5 * true_signal + color_bias + option_bias, baseline + 0.5 * true_signal)
        # BR, o2 (Blue first, Red second): Blue=A, Red=B
        l_br_o2 = (baseline - 0.5 * true_signal + color_bias, baseline + 0.5 * true_signal + option_bias)

        dm = counterbalanced_margin(l_rb_o1, l_rb_o2, l_br_o1, l_br_o2)
        assert abs(dm - true_signal) < 1e-7


@pytest.mark.parametrize("family,strength", [
    ("blank", 0.0),
    ("ponzo", 40.0),
    ("corridor", 3.0),
    ("muller_lyer", 45.0),
    ("ebbinghaus", 2.6),
])
def test_four_orientation_zero_y_depth_correlation_and_disjoint_masks(family: str, strength: float) -> None:
    """Across 4 orientations, Corr(y_slot, z_slot) must be identically 0.0 and masks strictly disjoint."""
    items = build_psychometric_suite(
        family=family,
        strength=strength,
        log_ratios=(0.0,),
        orientations=ORIENTATIONS_DEG,
        color_orders=("RB",),
        size=448,
    )
    assert len(items) == 4
    ys = []
    zs = []
    for it in items:
        it.verify_disjoint()
        assert it.mask_A.sum() > 50
        assert it.mask_B.sum() > 50
        if family != "blank":
            assert it.mask_inducer.sum() > 50
        ys.append(it.metadata["target_A_center_norm"][1])
        zs.append(it.metadata["z_slot_A"])
        ys.append(it.metadata["target_B_center_norm"][1])
        zs.append(it.metadata["z_slot_B"])

    corr = float(np.corrcoef(ys, zs)[0, 1])
    assert abs(corr) < 1e-12, f"Expected Corr(y, z_slot) == 0.0, got {corr}"


def test_muller_lyer_detached_vs_touching_separation() -> None:
    """1-patch-detached Muller-Lyer must maintain >= 14 px separation on BOTH Target A AND Target B."""
    for size in (384, 448):
        det = generate_muller_lyer(0.0, fin_angle_deg=45.0, detached=True, orientation_deg=0, size=size)
        det.verify_disjoint()
        yI, xI = np.where(det.mask_inducer)
        pts_I = np.stack([yI, xI], axis=1).astype(np.float64)
        for mask_t, name in ((det.mask_A, "mask_A"), (det.mask_B, "mask_B")):
            yT, xT = np.where(mask_t)
            pts_T = np.stack([yT, xT], axis=1).astype(np.float64)
            # Exact minimum Euclidean distance from every target pixel to nearest inducer pixel
            dists = np.sqrt(((pts_T[:, None, :] - pts_I[None, :, :]) ** 2).sum(axis=-1))
            min_d = float(dists.min())
            assert min_d >= 16.0, f"Detached ML {name} at size={size} too close to inducer: {min_d:.2f} px"


def test_constancy_3d_conflict_and_congruent_pinhole_geometry() -> None:
    """Verify 3D constancy suite creates genuine retinal-vs-physical conflicts across all 4 orientations."""
    suite = build_constancy_3d_suite(n_conflict=16, n_congruent=8, size=448)
    conflicts = [it for it in suite if it.metadata["is_conflict"]]
    congruents = [it for it in suite if not it.metadata["is_conflict"]]
    assert len(conflicts) == 16
    assert len(congruents) == 8
    for it in conflicts:
        it.verify_disjoint()
        assert it.metadata["S_far"] > it.metadata["S_near"]
        assert it.metadata["s2d_A_px"] < it.metadata["s2d_B_px"]
        assert it.metadata["physical_larger"] == "A"
        assert it.metadata["retinal_larger"] == "B"


def test_psychometric_pse_recovery_and_gates() -> None:
    """Psychometric NLS fit must recover synthetic (mu_pse, beta) accurately with calibrated CI."""
    true_mu = -0.115
    true_beta = 8.5
    rng = np.random.default_rng(123)
    records = []
    for ori in ORIENTATIONS_DEG:
        for lr in DEFAULT_LOG_RATIOS:
            dm = true_beta * (lr - true_mu) + float(rng.normal(0.0, 0.08))
            records.append({"log_ratio": lr, "orientation_deg": ori, "delta_logit": dm})

    fit = fit_psychometric_pse(records, n_bootstrap=400, seed=7)
    assert abs(fit.mu_pse - true_mu) < 0.015
    assert abs(fit.beta - true_beta) < 0.8
    assert fit.r2 > 0.98
    assert fit.mu_ci95[0] < true_mu < fit.mu_ci95[1]

    # Check Stage-0 gate evaluator passes cleanly on synthetic passing metrics
    blank_recs = [
        {"log_ratio": lr, "orientation_deg": ori, "delta_logit": 9.0 * lr}
        for ori in ORIENTATIONS_DEG
        for lr in DEFAULT_LOG_RATIOS
    ]
    blank_fit = fit_psychometric_pse(blank_recs, n_bootstrap=200)
    gates = evaluate_stage0_gates(
        blank_fit=blank_fit,
        blind_abs_delta=0.003,
        depth_family_fits={"ponzo": fit, "corridor": fit, "muller_lyer": fit},
        depth_val_auc=0.84,
        residual_pos_r2=0.01,
        residual_size_r2=0.02,
    )
    assert gates["all_pass"] is True

    # Check Constancy Tax ratio calculation
    tax = constancy_tax_ratio(mu_base=-0.12, mu_ablated=-0.04, acc_3d_base=0.85, acc_3d_ablated=0.60)
    assert tax["frac_illusion_drop"] is not None and tax["frac_illusion_drop"] > 0.6
    assert tax["frac_constancy_drop"] is not None and tax["frac_constancy_drop"] > 0.7


def test_nuisance_corpus_and_blind_control() -> None:
    nuis = generate_nuisance_corpus(n_pairs=16, size=448)
    assert len(nuis) == 16
    for it in nuis:
        it.verify_disjoint()
    blind = generate_blind_stimulus(size=448)
    assert blind.mask_background.all()
