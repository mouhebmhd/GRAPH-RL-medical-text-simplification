"""Percentile bootstrap, paired sign-flip permutation test, Holm-Bonferroni (spec section 6)."""
import numpy as np


def bootstrap_ci(values, n_boot, alpha, seed, clusters=None):
    """CI of the mean. With `clusters`, whole clusters (texts) are resampled."""
    v = np.asarray(values, float)
    if clusters is None:
        clusters = range(len(v))
    groups = {}
    for c, x in zip(clusters, v):
        groups.setdefault(c, []).append(x)
    sums = np.array([sum(g) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    idx = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    means = sums[idx].sum(1) / sizes[idx].sum(1)
    return [float(q) for q in np.quantile(means, [alpha / 2, 1 - alpha / 2])]


def sign_flip_p(values, n_perm, seed):
    """Two-sided. Ties with the observed statistic count as extreme."""
    v = np.asarray(values, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], (n_perm, len(v)))
    null = np.abs((signs * v).mean(1))
    return float((1 + (null >= abs(v.mean()) - 1e-12).sum()) / (n_perm + 1))


def holm(pvalues, family_size):
    """{key: p} -> {key: adjusted p}, for a family of fixed size."""
    out, running = {}, 0.0
    for rank, (key, p) in enumerate(sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))):
        running = max(running, min(1.0, (family_size - rank) * p))
        out[key] = running
    return out
