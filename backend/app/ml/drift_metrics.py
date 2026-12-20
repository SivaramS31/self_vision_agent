from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import ks_2samp


def compute_rbf_mmd2(
    x: np.ndarray,
    y: np.ndarray,
    sigma: Optional[float] = None,
    max_samples: int = 350,
    n_permutations: int = 40,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute RBF-kernel Maximum Mean Discrepancy (MMD^2) with permutation p-value.

    Returns (mmd_score, p_value, sigma_used).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if len(x) > max_samples:
        x = x[rng.choice(len(x), size=max_samples, replace=False)]
    if len(y) > max_samples:
        y = y[rng.choice(len(y), size=max_samples, replace=False)]

    # L2 normalize embeddings so scale is comparable across models/runs
    x_norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    y_norm = np.linalg.norm(y, axis=1, keepdims=True) + 1e-12
    x = x / x_norm
    y = y / y_norm

    dxx = cdist(x, x, metric="sqeuclidean")
    dyy = cdist(y, y, metric="sqeuclidean")
    dxy = cdist(x, y, metric="sqeuclidean")

    if sigma is None:
        all_d = np.concatenate([dxx[np.triu_indices_from(dxx, k=1)], dyy[np.triu_indices_from(dyy, k=1)]])
        all_d = all_d[all_d > 0]
        med = float(np.median(all_d)) if len(all_d) > 0 else 1.0
        sigma = float(np.sqrt(max(med, 1e-6) / 2.0))

    gamma = 1.0 / (2.0 * (sigma ** 2) + 1e-12)
    kxx = np.exp(-gamma * dxx)
    kyy = np.exp(-gamma * dyy)
    kxy = np.exp(-gamma * dxy)

    nx = len(x)
    ny = len(y)
    # Unbiased MMD^2 estimator
    sum_xx = (np.sum(kxx) - np.trace(kxx)) / max(nx * (nx - 1), 1)
    sum_yy = (np.sum(kyy) - np.trace(kyy)) / max(ny * (ny - 1), 1)
    sum_xy = np.mean(kxy)
    mmd2 = float(max(0.0, sum_xx + sum_yy - 2.0 * sum_xy))
    mmd = float(np.sqrt(mmd2))

    # Permutation test on pooled kernel matrix for p-value
    k_full = np.block([[kxx, kxy], [kxy.T, kyy]])
    total = nx + ny
    exceed = 0
    for _ in range(n_permutations):
        perm = rng.permutation(total)
        ix = perm[:nx]
        iy = perm[nx:]
        p_xx = (np.sum(k_full[np.ix_(ix, ix)]) - nx) / max(nx * (nx - 1), 1)
        p_yy = (np.sum(k_full[np.ix_(iy, iy)]) - ny) / max(ny * (ny - 1), 1)
        p_xy = np.mean(k_full[np.ix_(ix, iy)])
        p_mmd2 = max(0.0, p_xx + p_yy - 2.0 * p_xy)
        if p_mmd2 >= mmd2:
            exceed += 1
    p_value = float((exceed + 1) / (n_permutations + 1))

    return round(mmd, 5), round(p_value, 4), round(sigma, 4)


def compute_js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute bounded Jensen-Shannon divergence in [0, 1]."""
    p = np.asarray(p, dtype=np.float64) + 1e-12
    q = np.asarray(q, dtype=np.float64) + 1e-12
    p = p / np.sum(p)
    q = q / np.sum(q)
    dist = float(jensenshannon(p, q, base=2.0))
    if np.isnan(dist):
        return 0.0
    return round(dist ** 2, 5)


def compute_centroid_cosine_shift(x: np.ndarray, y: np.ndarray) -> float:
    mx = np.mean(x, axis=0)
    my = np.mean(y, axis=0)
    denom = (np.linalg.norm(mx) * np.linalg.norm(my)) + 1e-12
    cos_sim = float(np.clip(np.dot(mx, my) / denom, -1.0, 1.0))
    return round(1.0 - cos_sim, 5)


def compute_mean_ks_statistic(x: np.ndarray, y: np.ndarray, max_dims: int = 64) -> float:
    """Compute mean Kolmogorov-Smirnov statistic across top-variance embedding dimensions."""
    var = np.var(np.vstack([x, y]), axis=0)
    dims = np.argsort(var)[::-1][: min(max_dims, x.shape[1])]
    stats = []
    for d in dims:
        res = ks_2samp(x[:, d], y[:, d])
        stats.append(float(res.statistic))
    return round(float(np.mean(stats)) if stats else 0.0, 5)


def compute_embedding_drift_report(
    ref_embeddings: np.ndarray,
    curr_embeddings: np.ndarray,
    ref_probs: Optional[np.ndarray] = None,
    curr_probs: Optional[np.ndarray] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    t = thresholds or {}
    mmd_warn = float(t.get("drift_mmd_warning", 0.08))
    mmd_high = float(t.get("drift_mmd_high", 0.16))
    mmd_crit = float(t.get("drift_mmd_critical", 0.28))
    js_thresh = float(t.get("drift_js_threshold", 0.10))

    mmd_score, p_value, sigma = compute_rbf_mmd2(ref_embeddings, curr_embeddings)
    centroid_shift = compute_centroid_cosine_shift(ref_embeddings, curr_embeddings)
    mean_ks = compute_mean_ks_statistic(ref_embeddings, curr_embeddings)

    # Prediction class distribution JS divergence
    ref_dist = np.array([])
    curr_dist = np.array([])
    js_div = 0.0
    if ref_probs is not None and curr_probs is not None and len(ref_probs) > 0 and len(curr_probs) > 0:
        ref_dist = np.mean(ref_probs, axis=0)
        curr_dist = np.mean(curr_probs, axis=0)
        js_div = compute_js_divergence(ref_dist, curr_dist)

    # Weighted combined drift score (feature-heavy since MMD is primary detector)
    combined = float(np.clip(0.55 * min(mmd_score / max(mmd_crit, 1e-6), 1.5) + 0.25 * mean_ks + 0.20 * min(js_div / max(js_thresh, 1e-6), 1.5), 0.0, 1.0))

    if mmd_score >= mmd_crit:
        severity = "critical"
    elif mmd_score >= mmd_high:
        severity = "high"
    elif mmd_score >= mmd_warn or js_div >= js_thresh:
        severity = "medium"
    elif mmd_score >= mmd_warn * 0.6:
        severity = "low"
    else:
        severity = "none"

    drift_detected = severity in {"medium", "high", "critical"}

    # Feature distribution histogram (projection along primary shift axis) for dashboard visualization
    mx = np.mean(ref_embeddings, axis=0)
    my = np.mean(curr_embeddings, axis=0)
    axis = my - mx
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        axis = np.zeros(ref_embeddings.shape[1])
        axis[0] = 1.0
    else:
        axis = axis / norm

    ref_proj = ref_embeddings @ axis
    curr_proj = curr_embeddings @ axis
    lo = float(min(np.percentile(ref_proj, 1), np.percentile(curr_proj, 1)))
    hi = float(max(np.percentile(ref_proj, 99), np.percentile(curr_proj, 99)))
    if hi <= lo:
        hi = lo + 1.0
    bins = np.linspace(lo, hi, 17)
    ref_hist, _ = np.histogram(ref_proj, bins=bins, density=True)
    curr_hist, _ = np.histogram(curr_proj, bins=bins, density=True)
    distribution_bins = [
        {
            "bin": f"{(bins[i] + bins[i + 1]) / 2:.2f}",
            "reference": round(float(ref_hist[i]), 4),
            "current": round(float(curr_hist[i]), 4),
        }
        for i in range(len(ref_hist))
    ]

    # Simple image-level statistics shift hint if caller attaches them
    return {
        "mmd_score": mmd_score,
        "p_value": p_value,
        "sigma": sigma,
        "js_divergence": js_div,
        "centroid_shift": centroid_shift,
        "mean_feature_ks": mean_ks,
        "combined_drift_score": round(combined, 4),
        "severity": severity,
        "drift_detected": drift_detected,
        "ref_class_distribution": [round(float(v), 4) for v in ref_dist.tolist()],
        "curr_class_distribution": [round(float(v), 4) for v in curr_dist.tolist()],
        "feature_distribution_bins": distribution_bins,
    }
