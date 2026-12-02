"""
stats - statistics shared by the RQ1 and RQ2 evaluations (D79 / T1.13).

  holm(pvals)                         Holm-adjusted p-values
  paired(a, b, rng)                   paired comparison per scenario: Wilcoxon p, rank-biserial r, mean difference +
                                      95% bootstrap CI, share of pairs where a is lower / higher
  boot_mean_ci(x, rng)                95% bootstrap CI of a mean
  wilson(k, n)                        95% Wilson CI of a proportion
  tost_paired(a, b, margin, rng)      equivalence test of two paired proportions / means: both one-sided tests at
                                      alpha (bootstrap), equivalent if the 90% CI of the difference lies in +-margin
  chi2_2xk(counts)                    chi-square test of independence for a 2 x k table (k groups)
"""

from typing import Dict, Sequence

import numpy as np

N_BOOT = 2000
ALPHA = 0.05


def holm(pvals: Sequence[float]) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - i) * pvals[k]))
        adj[k] = running
    return adj


def paired(a, b, rng, n_boot: int = N_BOOT) -> Dict:
    """a - b per pair: Wilcoxon p (two-sided), rank-biserial r (> 0: a lower = better), mean diff + 95% CI,
    share of pairs with a lower (better) / higher (worse)."""
    from scipy.stats import rankdata, wilcoxon
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = d[d != 0]
    if len(nz) == 0:
        return dict(p=1.0, r=0.0, diff=0.0, lo=0.0, hi=0.0, n=0, better=0.0, worse=0.0)
    p = float(wilcoxon(nz).pvalue)
    ranks = rankdata(np.abs(nz))
    r = float((ranks[nz < 0].sum() - ranks[nz > 0].sum()) / ranks.sum())
    lo, hi = boot_mean_ci(d, rng, n_boot)
    return dict(p=p, r=r, diff=float(d.mean()), lo=lo, hi=hi, n=len(nz),
                better=float((d < 0).mean()), worse=float((d > 0).mean()))


def boot_mean_ci(x, rng, n_boot: int = N_BOOT, level: float = 0.95):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    q = (1 - level) / 2
    return float(np.quantile(means, q)), float(np.quantile(means, 1 - q))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def tost_paired(a, b, margin: float, rng, alpha: float = ALPHA, n_boot: int = N_BOOT) -> Dict:
    """Equivalence of paired values a and b (e.g. correct = 1 / 0 per decision) within +-margin: the
    (1 - 2 alpha) bootstrap CI of mean(a - b) must lie inside (-margin, margin). p = max of the two one-sided
    bootstrap p-values."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))
    p_low = float((means <= -margin).mean())         # H0: diff <= -margin
    p_high = float((means >= margin).mean())         # H0: diff >= +margin
    return dict(diff=float(d.mean()), lo=lo, hi=hi, margin=margin, p=max(p_low, p_high),
                equivalent=bool(-margin < lo and hi < margin), n=len(d))


def chi2_2xk(counts) -> Dict:
    """counts: (2, k) array (row 0 = yes, row 1 = no per group). Chi-square test of independence."""
    from scipy.stats import chi2_contingency
    t = np.asarray(counts, dtype=float)
    keep = t.sum(axis=0) > 0
    t = t[:, keep]
    if t.shape[1] < 2 or (t.sum(axis=1) == 0).any():
        return dict(chi2=float("nan"), p=float("nan"), dof=0)
    chi2, p, dof, _ = chi2_contingency(t)
    return dict(chi2=float(chi2), p=float(p), dof=int(dof))
