"""Prompt-decoupled, triple-nuisance-orthogonalized 3D depth subspace extraction (Reviewer C P1-3 Fix).

Key mathematical guarantees:
1. Nuisance basis U_nuis (rank r_nuis <= 9):
   - Fits single-object representations h_bar_i -> (x_i, y_i) [2], log L_i [1]
   - Fits pairwise contrasts Delta h_AB -> (Delta x, Delta y) [2], log(L_A / L_B) [1]
   - Fits pooled single+pairwise color representations -> RGB [3]
   Total raw columns = 2 + 1 + 2 + 1 + 3 = 9 -> reduced QR yields orthonormal U_nuis in R^{d x r_nuis}, r_nuis <= 9.
   This resolves both rank deficiency (4 vs 6) and the anti-symmetric contrast zero-signal bug.
2. Pure monocular depth basis U_perp in R^{d x k}:
   - Learned strictly on non-illusory 3D scenes (DA-2K matched-y + CV-Bench-3D train + procedural 3D depth)
   - Extracted via iterative nullspace L2-regularized logistic probing (INLP) on nuisance-projected contrasts
   - Strictly orthogonal to U_nuis: ||U_perp^T U_nuis||_F < 1e-6 and ||U_perp^T U_perp - I_k||_F < 1e-6
   - Top direction u_1 oriented so u_1^T (h_bar_A - h_bar_B) > 0 iff z_A > z_B (A farther than B)
3. 10-seed matched-rank random orthogonal null bases U_rand perp span(U_depth, U_nuis) for Control C2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score


@dataclass
class NuisanceBasis:
    """Orthonormal triple-nuisance basis U_nuis in R^{d x r_nuis} with r_nuis <= 9."""

    U_nuis: np.ndarray  # (d, r_nuis)
    U_pos: np.ndarray  # (d, r_pos <= 4) for Control C3
    U_size: np.ndarray  # (d, r_size <= 2)
    U_color: np.ndarray  # (d, r_color <= 3)
    diagnostics: Dict[str, float]


@dataclass
class DepthSubspace:
    """Pure monocular 3D depth subspace U_perp orthogonalized against U_nuis."""

    U_perp: np.ndarray  # (d, k)
    U_depth_raw: np.ndarray  # (d, k)
    U_nuis: np.ndarray  # (d, r_nuis)
    U_pos: np.ndarray  # (d, r_pos)
    mu0: np.ndarray  # (d,) depth-neutral centroid computed strictly on balanced 3D training set
    rank: int
    layer: int
    diagnostics: Dict[str, float]

    def project_coords(self, h: np.ndarray) -> np.ndarray:
        """Compute z = U_perp^T (h - mu0) for h of shape (..., d)."""
        return (h - self.mu0) @ self.U_perp

    def phantom_depth_diff(self, h_bar_A: np.ndarray, h_bar_B: np.ndarray) -> float:
        """Signed scalar Delta z_phantom = u_1^T (h_bar_A - h_bar_B)."""
        u1 = self.U_perp[:, 0]
        return float(np.dot(u1, h_bar_A - h_bar_B))


def _orthonormalize_columns(mat: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Reduced QR with rank-revealing SVD fallback to drop near-zero singular directions."""
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    # Normalize non-zero columns before SVD so scale differences across (x, y, logL, RGB) don't distort rank
    cols = []
    for j in range(mat.shape[1]):
        nrm = float(np.linalg.norm(mat[:, j]))
        if nrm > tol:
            cols.append(mat[:, j] / nrm)
    if not cols:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    M = np.column_stack(cols).astype(np.float64)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    keep = s > (tol * max(float(s[0]), 1.0))
    Q = U[:, keep]
    # Re-orthogonalize with QR for <1e-14 precision
    if Q.shape[1] > 0:
        Q, _ = np.linalg.qr(Q, mode="reduced")
    return Q


def fit_nuisance_basis(
    h_A: np.ndarray,
    h_B: np.ndarray,
    pos_A: np.ndarray,
    pos_B: np.ndarray,
    logL_A: np.ndarray,
    logL_B: np.ndarray,
    rgb_A: np.ndarray,
    rgb_B: np.ndarray,
    ridge_alpha: float = 10.0,
    max_nuisance_rank: int = 9,
    val_frac: float = 0.25,
) -> NuisanceBasis:
    """Fit single-object AND pairwise nuisance probes, then form reduced QR (r_nuis <= 9).

    Args:
        h_A, h_B: (N, d) visual-token mean embeddings of Target A and Target B on blank-canvas pairs.
        pos_A, pos_B: (N, 2) normalized (x, y) coordinates.
        logL_A, logL_B: (N,) log pixel lengths.
        rgb_A, rgb_B: (N, 3) normalized RGB triplets.
    """
    h_A = np.asarray(h_A, dtype=np.float64)
    h_B = np.asarray(h_B, dtype=np.float64)
    pos_A = np.asarray(pos_A, dtype=np.float64)
    pos_B = np.asarray(pos_B, dtype=np.float64)
    logL_A = np.asarray(logL_A, dtype=np.float64).reshape(-1, 1)
    logL_B = np.asarray(logL_B, dtype=np.float64).reshape(-1, 1)
    rgb_A = np.asarray(rgb_A, dtype=np.float64)
    rgb_B = np.asarray(rgb_B, dtype=np.float64)

    N, d = h_A.shape
    n_val = max(4, int(round(N * val_frac)))
    n_tr = N - n_val
    if n_tr < 4:
        raise ValueError(f"Need at least 8 nuisance pairs, got {N}")

    # Single-object stacked datasets (2 * n_tr, d)
    X_s_tr = np.vstack([h_A[:n_tr], h_B[:n_tr]])
    X_s_va = np.vstack([h_A[n_tr:], h_B[n_tr:]])
    Y_pos_s_tr = np.vstack([pos_A[:n_tr], pos_B[:n_tr]])
    Y_pos_s_va = np.vstack([pos_A[n_tr:], pos_B[n_tr:]])
    Y_sz_s_tr = np.vstack([logL_A[:n_tr], logL_B[:n_tr]])
    Y_sz_s_va = np.vstack([logL_A[n_tr:], logL_B[n_tr:]])
    Y_rgb_s_tr = np.vstack([rgb_A[:n_tr], rgb_B[:n_tr]])
    Y_rgb_s_va = np.vstack([rgb_A[n_tr:], rgb_B[n_tr:]])

    # Pairwise contrast datasets (n_tr, d)
    X_p_tr = h_A[:n_tr] - h_B[:n_tr]
    X_p_va = h_A[n_tr:] - h_B[n_tr:]
    Y_pos_p_tr = pos_A[:n_tr] - pos_B[:n_tr]
    Y_pos_p_va = pos_A[n_tr:] - pos_B[n_tr:]
    Y_sz_p_tr = logL_A[:n_tr] - logL_B[:n_tr]
    Y_sz_p_va = logL_A[n_tr:] - logL_B[n_tr:]
    Y_rgb_p_tr = rgb_A[:n_tr] - rgb_B[:n_tr]
    Y_rgb_p_va = rgb_A[n_tr:] - rgb_B[n_tr:]

    alphas = (0.01, 0.1, 1.0, float(ridge_alpha), 100.0, 1000.0)
    # 1. Position: single-object (x, y) [2] + pairwise (dx, dy) [2] -> max 4 cols
    reg_pos_s = RidgeCV(alphas=alphas).fit(X_s_tr, Y_pos_s_tr)
    reg_pos_p = RidgeCV(alphas=alphas, fit_intercept=False).fit(X_p_tr, Y_pos_p_tr)
    W_pos = np.hstack([np.atleast_2d(reg_pos_s.coef_).T, np.atleast_2d(reg_pos_p.coef_).T])  # (d, 4)
    U_pos = _orthonormalize_columns(W_pos)

    # 2. 2D Size: single-object log L [1] + pairwise log(L_A/L_B) [1] -> max 2 cols
    reg_sz_s = RidgeCV(alphas=alphas).fit(X_s_tr, Y_sz_s_tr)
    reg_sz_p = RidgeCV(alphas=alphas, fit_intercept=False).fit(X_p_tr, Y_sz_p_tr)
    W_sz = np.hstack([np.atleast_2d(reg_sz_s.coef_).T, np.atleast_2d(reg_sz_p.coef_).T])  # (d, 2)
    U_size = _orthonormalize_columns(W_sz)

    # 3. Color: pooled centered single-object + pairwise RGB -> exactly 3 cols
    X_col_tr = np.vstack([X_s_tr - X_s_tr.mean(axis=0, keepdims=True), X_p_tr])
    Y_col_tr = np.vstack([Y_rgb_s_tr - Y_rgb_s_tr.mean(axis=0, keepdims=True), Y_rgb_p_tr])
    reg_col = RidgeCV(alphas=alphas, fit_intercept=False).fit(X_col_tr, Y_col_tr)
    U_color = _orthonormalize_columns(np.atleast_2d(reg_col.coef_).T)  # (d, <= 3)

    # Combined reduced QR basis with rank <= max_nuisance_rank (9)
    raw_combined = np.hstack([U_pos, U_size, U_color])
    U_nuis = _orthonormalize_columns(raw_combined)
    if U_nuis.shape[1] > max_nuisance_rank:
        U_nuis = U_nuis[:, :max_nuisance_rank]

    # Validation R^2 diagnostics
    r2_pos_s = float(r2_score(Y_pos_s_va, reg_pos_s.predict(X_s_va)))
    r2_pos_p = float(r2_score(Y_pos_p_va, reg_pos_p.predict(X_p_va)))
    r2_sz_s = float(r2_score(Y_sz_s_va, reg_sz_s.predict(X_s_va)))
    r2_sz_p = float(r2_score(Y_sz_p_va, reg_sz_p.predict(X_p_va)))
    r2_col_p = float(r2_score(Y_rgb_p_va, reg_col.predict(X_p_va)))

    return NuisanceBasis(
        U_nuis=U_nuis,
        U_pos=U_pos,
        U_size=U_size,
        U_color=U_color,
        diagnostics={
            "rank_nuis": int(U_nuis.shape[1]),
            "rank_pos": int(U_pos.shape[1]),
            "rank_size": int(U_size.shape[1]),
            "rank_color": int(U_color.shape[1]),
            "val_r2_pos_single": r2_pos_s,
            "val_r2_pos_pair": r2_pos_p,
            "val_r2_size_single": r2_sz_s,
            "val_r2_size_pair": r2_sz_p,
            "val_r2_color_pair": r2_col_p,
        },
    )


def fit_orthogonal_depth_subspace(
    h_A_3d: np.ndarray,
    h_B_3d: np.ndarray,
    y_A_farther: np.ndarray,
    nuisance: NuisanceBasis,
    layer: int,
    candidate_ranks: Sequence[int] = (1, 2, 4, 8),
    val_frac: float = 0.25,
    C_reg: float = 0.25,
    nuisance_val_pack: Optional[Dict[str, np.ndarray]] = None,
) -> DepthSubspace:
    """Fit pure 3D monocular depth subspace U_perp orthogonalized against U_nuis.

    Args:
        h_A_3d, h_B_3d: (N, d) mean visual-token embeddings on real non-illusory 3D depth pairs.
        y_A_farther: (N,) binary labels (1 if z_A > z_B [A farther], 0 if z_B > z_A).
        nuisance: NuisanceBasis fitted on blank-canvas 2D pairs.
    """
    h_A_3d = np.asarray(h_A_3d, dtype=np.float64)
    h_B_3d = np.asarray(h_B_3d, dtype=np.float64)
    y = np.asarray(y_A_farther, dtype=np.int64)
    N, d = h_A_3d.shape

    n_val = max(8, int(round(N * val_frac)))
    n_tr = N - n_val
    if n_tr < 10:
        raise ValueError(f"Need at least 18 3D depth pairs, got {N}")

    # Depth-neutral centroid computed strictly on balanced 3D training object tokens
    mu0 = 0.5 * (h_A_3d[:n_tr].mean(axis=0) + h_B_3d[:n_tr].mean(axis=0))

    # Pairwise contrasts (symmetrized by adding negated copies for balanced intercept-free direction)
    dh_tr = h_A_3d[:n_tr] - h_B_3d[:n_tr]
    y_tr = y[:n_tr]
    dh_va = h_A_3d[n_tr:] - h_B_3d[n_tr:]
    y_va = y[n_tr:]

    # Symmetrize training set: (dh, y) and (-dh, 1-y) ensures zero bias & exact anti-symmetry
    X_sym = np.vstack([dh_tr, -dh_tr])
    y_sym = np.concatenate([y_tr, 1 - y_tr])

    # Project training contrasts onto nuisance complement BEFORE iterative depth extraction
    U_n = nuisance.U_nuis
    def _proj_out(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        if U.shape[1] == 0:
            return X
        return X - (X @ U) @ U.T

    max_k = min(max(candidate_ranks), d - U_n.shape[1] - 1, max(1, n_tr - 2))
    raw_dirs: List[np.ndarray] = []
    perp_dirs: List[np.ndarray] = []

    X_curr_raw = X_sym.copy()
    X_curr_perp = _proj_out(X_sym, U_n)

    for _ in range(max_k):
        # Raw depth direction (for logging/comparison)
        clf_raw = LogisticRegression(C=C_reg, fit_intercept=False, max_iter=1000)
        clf_raw.fit(X_curr_raw, y_sym)
        w_raw = clf_raw.coef_[0].astype(np.float64)
        nrm_r = float(np.linalg.norm(w_raw))
        if nrm_r > 1e-10:
            w_raw /= nrm_r
            raw_dirs.append(w_raw)
            X_curr_raw = X_curr_raw - np.outer(X_curr_raw @ w_raw, w_raw)

        # Nuisance-orthogonal depth direction (INLP)
        clf_p = LogisticRegression(C=C_reg, fit_intercept=False, max_iter=1000)
        clf_p.fit(X_curr_perp, y_sym)
        w_p = clf_p.coef_[0].astype(np.float64)
        # Re-orthogonalize explicitly against U_n and all prior perp_dirs
        if U_n.shape[1] > 0:
            w_p = w_p - U_n @ (U_n.T @ w_p)
        for prev in perp_dirs:
            w_p = w_p - prev * float(np.dot(prev, w_p))
        nrm_p = float(np.linalg.norm(w_p))
        if nrm_p <= 1e-10:
            break
        w_p /= nrm_p
        perp_dirs.append(w_p)
        X_curr_perp = X_curr_perp - np.outer(X_curr_perp @ w_p, w_p)

    if not perp_dirs:
        raise RuntimeError("Failed to extract any non-zero orthogonal depth direction.")

    # Select optimal rank k strictly on held-out 3D validation AUC (never on illusions!)
    best_k = 1
    best_auc = -1.0
    rank_aucs: Dict[str, float] = {}
    for k in candidate_ranks:
        k_eff = min(k, len(perp_dirs))
        Uk = np.column_stack(perp_dirs[:k_eff])
        Uk, _ = np.linalg.qr(Uk, mode="reduced")
        # Evaluate held-out 3D AUC using rank-k classifier trained on projected coords
        Z_tr = X_sym @ Uk
        Z_va = dh_va @ Uk
        clf_k = LogisticRegression(C=1.0, fit_intercept=False, max_iter=500).fit(Z_tr, y_sym)
        scores = clf_k.decision_function(Z_va)
        auc_k = float(roc_auc_score(y_va, scores)) if len(np.unique(y_va)) > 1 else 0.5
        rank_aucs[f"k{k}"] = auc_k
        if auc_k > best_auc + 1e-4:
            best_auc = auc_k
            best_k = k_eff

    # Assemble final orthonormal U_perp (guaranteed u_1 = top oriented depth axis!)
    U_perp = np.column_stack(perp_dirs[:best_k])
    # Exact modified Gram-Schmidt against U_nuis and self, preserving u_1 orientation
    cols_clean: List[np.ndarray] = []
    for j in range(U_perp.shape[1]):
        v = U_perp[:, j].copy()
        if U_n.shape[1] > 0:
            v = v - U_n @ (U_n.T @ v)
        for prev in cols_clean:
            v = v - prev * float(np.dot(prev, v))
        v /= max(float(np.linalg.norm(v)), 1e-12)
        cols_clean.append(v)
    U_perp = np.column_stack(cols_clean)

    # Orient u_1 so u_1^T (h_A - h_B) > 0 iff y_A_farther == 1
    scores_u1 = dh_tr @ U_perp[:, 0]
    if float(np.mean(scores_u1[y_tr == 1]) - np.mean(scores_u1[y_tr == 0])) < 0:
        U_perp[:, 0] = -U_perp[:, 0]

    U_depth_raw = np.column_stack(raw_dirs[:best_k]) if raw_dirs else U_perp.copy()
    U_depth_raw, _ = np.linalg.qr(U_depth_raw, mode="reduced")

    # Verify algebraic orthogonality errors
    ortho_nuis_err = float(np.linalg.norm(U_perp.T @ U_n, ord="fro")) if U_n.shape[1] > 0 else 0.0
    orthonorm_err = float(np.linalg.norm(U_perp.T @ U_perp - np.eye(U_perp.shape[1]), ord="fro"))
    u1_val_auc = (
        float(roc_auc_score(y_va, dh_va @ U_perp[:, 0]))
        if len(np.unique(y_va)) > 1
        else 0.5
    )

    # Optional residual nuisance R^2 diagnostic decoded strictly FROM U_perp coordinates
    res_pos_r2 = 0.0
    res_size_r2 = 0.0
    if nuisance_val_pack is not None:
        hA_n = nuisance_val_pack["h_A"]
        hB_n = nuisance_val_pack["h_B"]
        posA_n = nuisance_val_pack["pos_A"]
        posB_n = nuisance_val_pack["pos_B"]
        logLA_n = nuisance_val_pack["logL_A"]
        logLB_n = nuisance_val_pack["logL_B"]
        mid = len(hA_n) // 2
        Z_n_tr = (hA_n[:mid] - hB_n[:mid]) @ U_perp
        Z_n_va = (hA_n[mid:] - hB_n[mid:]) @ U_perp
        dpos_tr = posA_n[:mid] - posB_n[:mid]
        dpos_va = posA_n[mid:] - posB_n[mid:]
        dsz_tr = (logLA_n[:mid] - logLB_n[:mid]).reshape(-1, 1)
        dsz_va = (logLA_n[mid:] - logLB_n[mid:]).reshape(-1, 1)
        r_p = Ridge(alpha=1.0).fit(Z_n_tr, dpos_tr)
        r_s = Ridge(alpha=1.0).fit(Z_n_tr, dsz_tr)
        res_pos_r2 = float(max(0.0, r2_score(dpos_va, r_p.predict(Z_n_va))))
        res_size_r2 = float(max(0.0, r2_score(dsz_va, r_s.predict(Z_n_va))))

    return DepthSubspace(
        U_perp=U_perp,
        U_depth_raw=U_depth_raw,
        U_nuis=U_n,
        U_pos=nuisance.U_pos,
        mu0=mu0,
        rank=int(U_perp.shape[1]),
        layer=int(layer),
        diagnostics={
            "val_auc_selected": best_auc,
            "val_auc_u1": u1_val_auc,
            "ortho_nuis_fro_err": ortho_nuis_err,
            "orthonorm_fro_err": orthonorm_err,
            "residual_pos_r2": res_pos_r2,
            "residual_size_r2": res_size_r2,
            "rank_aucs": rank_aucs,
        },
    )


def sample_random_orthogonal_null(
    subspace: DepthSubspace,
    n_seeds: int = 10,
    base_seed: int = 20261204,
) -> List[np.ndarray]:
    """Generate matched-rank random orthonormal bases U_rand perp span(U_depth_raw, U_perp, U_nuis) (Control C2)."""
    d, k = subspace.U_perp.shape
    forbidden_parts = [subspace.U_perp, subspace.U_depth_raw]
    if subspace.U_nuis.shape[1] > 0:
        forbidden_parts.append(subspace.U_nuis)
    F = _orthonormalize_columns(np.hstack(forbidden_parts))

    nulls: List[np.ndarray] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s * 997)
        G = rng.standard_normal((d, k + 4))
        G = G - F @ (F.T @ G)
        Q, _ = np.linalg.qr(G, mode="reduced")
        # Extra pass against F to guarantee <1e-12 orthogonality
        Q = Q[:, :k]
        Q = Q - F @ (F.T @ Q)
        Q, _ = np.linalg.qr(Q, mode="reduced")
        nulls.append(Q)
    return nulls
