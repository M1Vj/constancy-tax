"""Counterbalanced psychometric PSE fitting, cluster bootstrap CIs, and pre-registered gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def counterbalanced_margin(
    logits_rb_o1: Tuple[float, float],
    logits_rb_o2: Tuple[float, float],
    logits_br_o1: Tuple[float, float],
    logits_br_o2: Tuple[float, float],
) -> float:
    """Compute exact 4-way color x option counterbalanced log-odds margin for Target A > Target B.

    Each tuple is (logP(Red), logP(Blue)):
    - Under RB: Target A is Red, Target B is Blue -> margin = logP(Red) - logP(Blue)
    - Under BR: Target A is Blue, Target B is Red -> margin = logP(Blue) - logP(Red)

    Arbitrary constant color bias c_color or option-order bias c_opt cancels identically to 0.0!
    """
    m1 = logits_rb_o1[0] - logits_rb_o1[1]
    m2 = logits_rb_o2[0] - logits_rb_o2[1]
    m3 = logits_br_o1[1] - logits_br_o1[0]
    m4 = logits_br_o2[1] - logits_br_o2[0]
    return 0.25 * (m1 + m2 + m3 + m4)


@dataclass
class PsychometricFit:
    mu_pse: float
    pse_ratio: float
    beta: float
    r2: float
    mu_ci95: Tuple[float, float]
    beta_ci95: Tuple[float, float]
    n_points: int
    n_orientations: int
    per_orientation: Dict[str, Dict[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _fit_single_curve(log_ratios: np.ndarray, margins: np.ndarray) -> Tuple[float, float, float]:
    """Fit p(r) = sigmoid(beta * (log_r - mu_pse)) via NLS with linear-logit initialization."""
    lr = np.asarray(log_ratios, dtype=np.float64)
    dm = np.asarray(margins, dtype=np.float64)
    probs = sigmoid(dm)

    # Linear logit fit for robust initialization: dm ~ beta * lr + intercept -> mu = -intercept / beta
    if lr.size >= 2 and np.std(lr) > 1e-8:
        slope, intercept = np.polyfit(lr, dm, 1)
    else:
        slope, intercept = 5.0, 0.0
    beta_init = float(np.clip(slope, 0.05, 80.0))
    mu_init = float(np.clip(-intercept / max(abs(slope), 1e-4), -1.0, 1.0))

    def _model(x: np.ndarray, beta: float, mu: float) -> np.ndarray:
        return sigmoid(beta * (x - mu))

    try:
        popt, _ = curve_fit(
            _model,
            lr,
            probs,
            p0=[beta_init, mu_init],
            bounds=([0.0, -1.5], [120.0, 1.5]),
            maxfev=8000,
        )
        beta_hat, mu_hat = float(popt[0]), float(popt[1])
    except Exception:
        beta_hat, mu_hat = beta_init, mu_init

    pred = _model(lr, beta_hat, mu_hat)
    ss_res = float(np.sum((probs - pred) ** 2))
    ss_tot = float(np.sum((probs - np.mean(probs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return mu_hat, beta_hat, float(r2)


def fit_psychometric_pse(
    records: Sequence[Dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 20261204,
) -> PsychometricFit:
    """Fit pooled and per-orientation psychometric PSE curves with 1,000-resample cluster bootstrap.

    Each record must contain: 'log_ratio', 'orientation_deg', 'delta_logit'.
    """
    by_ori: Dict[int, Dict[float, List[float]]] = {}
    for rec in records:
        ori = int(rec["orientation_deg"])
        lr = round(float(rec["log_ratio"]), 6)
        dm = float(rec["delta_logit"])
        by_ori.setdefault(ori, {}).setdefault(lr, []).append(dm)

    per_ori_summary: Dict[str, Dict[str, float]] = {}
    all_lrs_set = sorted({lr for d in by_ori.values() for lr in d})
    ori_list = sorted(by_ori.keys())

    # Fit each orientation separately
    for ori in ori_list:
        lrs_o = np.array(sorted(by_ori[ori].keys()), dtype=np.float64)
        dms_o = np.array([float(np.mean(by_ori[ori][lr])) for lr in lrs_o], dtype=np.float64)
        mu_o, beta_o, r2_o = _fit_single_curve(lrs_o, dms_o)
        per_ori_summary[str(ori)] = {
            "mu_pse": mu_o,
            "pse_ratio": float(math.exp(mu_o)),
            "beta": beta_o,
            "r2": r2_o,
        }

    # Pooled curve: average delta_logit equally across orientations at each log_ratio
    pooled_lrs = np.array(all_lrs_set, dtype=np.float64)
    pooled_dms = np.array(
        [
            float(np.mean([np.mean(by_ori[ori][lr]) for ori in ori_list if lr in by_ori[ori]]))
            for lr in all_lrs_set
        ],
        dtype=np.float64,
    )
    mu_hat, beta_hat, r2_hat = _fit_single_curve(pooled_lrs, pooled_dms)

    # Cluster bootstrap over (orientation, log_ratio) observations
    obs_pairs = [
        (lr, float(np.mean(by_ori[ori][lr])))
        for ori in ori_list
        for lr in sorted(by_ori[ori].keys())
    ]
    obs_lr = np.array([p[0] for p in obs_pairs], dtype=np.float64)
    obs_dm = np.array([p[1] for p in obs_pairs], dtype=np.float64)
    n_obs = len(obs_pairs)

    rng = np.random.default_rng(seed)
    boot_mu = np.empty(n_bootstrap, dtype=np.float64)
    boot_beta = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_obs, size=n_obs)
        m_b, bt_b, _ = _fit_single_curve(obs_lr[idx], obs_dm[idx])
        boot_mu[b] = m_b
        boot_beta[b] = bt_b

    mu_ci = (float(np.percentile(boot_mu, 2.5)), float(np.percentile(boot_mu, 97.5)))
    beta_ci = (float(np.percentile(boot_beta, 2.5)), float(np.percentile(boot_beta, 97.5)))

    return PsychometricFit(
        mu_pse=mu_hat,
        pse_ratio=float(math.exp(mu_hat)),
        beta=beta_hat,
        r2=r2_hat,
        mu_ci95=mu_ci,
        beta_ci95=beta_ci,
        n_points=int(len(pooled_lrs)),
        n_orientations=int(len(ori_list)),
        per_orientation=per_ori_summary,
    )


def constancy_tax_ratio(
    mu_base: float,
    mu_ablated: float,
    acc_3d_base: float,
    acc_3d_ablated: float,
) -> Dict[str, Optional[float]]:
    """Compute Constancy Tax Conservation Ratio T_const at lambda=1."""
    frac_illusion_drop = (
        abs(mu_base - mu_ablated) / max(abs(mu_base), 1e-6)
        if abs(mu_base) >= 1e-4
        else None
    )
    above_chance = acc_3d_base - 0.5
    frac_constancy_drop = (
        (acc_3d_base - acc_3d_ablated) / above_chance
        if above_chance > 0.02
        else None
    )
    t_const = (
        frac_illusion_drop / frac_constancy_drop
        if (frac_illusion_drop is not None and frac_constancy_drop is not None and abs(frac_constancy_drop) > 1e-4)
        else None
    )
    return {
        "frac_illusion_drop": frac_illusion_drop,
        "frac_constancy_drop": frac_constancy_drop,
        "t_const": t_const,
    }


def evaluate_stage0_gates(
    blank_fit: PsychometricFit,
    blind_abs_delta: float,
    depth_family_fits: Dict[str, PsychometricFit],
    depth_val_auc: float,
    residual_pos_r2: float,
    residual_size_r2: float,
) -> Dict[str, Any]:
    """Evaluate pre-registered Stage-0 Early Kill-Gates G0-1, G0-2, G0-3."""
    g0_1_pass = (
        blank_fit.beta >= 4.0
        and blank_fit.r2 >= 0.85
        and abs(blank_fit.mu_pse) <= 0.04
        and blind_abs_delta < 0.02
    )
    g0_1_soft_pass = blank_fit.beta >= 3.0 and blank_fit.r2 >= 0.80 and blind_abs_delta < 0.03

    passing_families: List[str] = []
    for fam, fit in depth_family_fits.items():
        ci_excludes_zero = (fit.mu_ci95[0] > 0.0) or (fit.mu_ci95[1] < 0.0)
        signs = [1 if v["mu_pse"] > 0 else -1 for v in fit.per_orientation.values()]
        dominant_sign = 1 if fit.mu_pse >= 0 else -1
        n_consistent = sum(1 for s in signs if s == dominant_sign)
        if abs(fit.mu_pse) >= 0.05 and ci_excludes_zero and n_consistent >= 3:
            passing_families.append(fam)
    g0_2_pass = len(passing_families) >= 2

    g0_3_pass = depth_val_auc >= 0.72 and residual_pos_r2 <= 0.05 and residual_size_r2 <= 0.05

    return {
        "G0_1_acuity_pass": g0_1_pass,
        "G0_1_soft_pass": g0_1_soft_pass,
        "G0_2_illusion_pass": g0_2_pass,
        "G0_2_passing_families": passing_families,
        "G0_3_depth_purity_pass": g0_3_pass,
        "all_pass": bool(g0_1_pass and g0_2_pass and g0_3_pass),
        "metrics": {
            "blank_beta": blank_fit.beta,
            "blank_r2": blank_fit.r2,
            "blank_mu_pse": blank_fit.mu_pse,
            "blind_abs_delta": blind_abs_delta,
            "depth_val_auc": depth_val_auc,
            "residual_pos_r2": residual_pos_r2,
            "residual_size_r2": residual_size_r2,
        },
    }
