#!/usr/bin/env python
"""Paired comparison of two scripts/run_eval.py rows.json outputs.

Example:
  python scripts/compare_reward_runs.py `
    --baseline runs/s_only_eval/rows.json `
    --candidate runs/hybrid_eval/rows.json `
    --system rules `
    --out runs/reward_comparison

Positive differences mean candidate - baseline is higher.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

METRICS = [
    ("SARI", "sari", 1.0),
    ("Semantic score S", "S", 1.0),
    ("FKGL", "fkgl", 1.0),
    ("Layman-term hit", "layman_term_hit", 100.0),
    ("Expert-term retention", "expert_term_kept", 100.0),
    ("Fidelity F1", "fid", 100.0),
    ("Changed examples", "changed", 100.0),
    ("Edits per example", "n_edits", 1.0),
    ("Verifier pass", "verifier_ok", 100.0),
]

def load(path, system):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if system not in obj:
        raise SystemExit(f"System '{system}' absent in {path}; available: {list(obj)}")
    return {r["id"]: r for r in obj[system]}

def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    adjusted, running = {}, 0.0
    m = len(order)
    for i, key in enumerate(order):
        val = min(1.0, (m-i) * pvals[key])
        running = max(running, val)
        adjusted[key] = running
    return adjusted

def paired_test(a, b, rng, boot=10000, perm=20000):
    # Difference is candidate minus baseline.
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = float(d.mean())
    bs = d[rng.integers(0, n, size=(boot, n))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # Paired sign-flip randomization test, two-sided.
    signs = rng.choice(np.array([-1.0, 1.0]), size=(perm, n))
    null = (signs * d).mean(axis=1)
    p = (1 + np.count_nonzero(np.abs(null) >= abs(obs))) / (perm + 1)
    return obs, float(lo), float(hi), float(p), n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="s_only run_eval rows.json")
    ap.add_argument("--candidate", required=True, help="hybrid-reward run_eval rows.json")
    ap.add_argument("--system", default="rules")
    ap.add_argument("--out", default="reward_comparison")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    base, cand = load(a.baseline, a.system), load(a.candidate, a.system)
    ids = sorted(set(base) & set(cand), key=str)
    if not ids:
        raise SystemExit("No shared example IDs between the two runs.")
    rng = np.random.default_rng(a.seed)
    results, pvals = [], {}
    for label, key, scale in METRICS:
        pairs = [(cand[i].get(key), base[i].get(key)) for i in ids]
        pairs = [(x, y) for x, y in pairs if isinstance(x, (int, float)) and isinstance(y, (int, float))]
        if not pairs:
            continue
        x, y = zip(*pairs)
        diff, lo, hi, p, n = paired_test(x, y, rng)
        results.append({
            "metric": label, "field": key, "n": n,
            "candidate_minus_baseline": diff * scale,
            "ci95_low": lo * scale, "ci95_high": hi * scale,
            "p_raw": p
        })
        pvals[key] = p
    adj = holm(pvals)
    for r in results:
        r["p_holm"] = adj[r["field"]]
    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "paired_reward_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    lines = [
        f"# Paired reward comparison: {a.system}",
        f"Shared examples: {len(ids)}",
        "Differences are candidate minus baseline; positive means the candidate is higher.",
        "",
        "| Metric | n | Difference | 95% bootstrap CI | p (raw) | p (Holm) |",
        "|---|---:|---:|---:|---:|---:|"
    ]
    for r in results:
        lines.append(
            f"| {r['metric']} | {r['n']} | {r['candidate_minus_baseline']:+.3f} | "
            f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] | "
            f"{r['p_raw']:.4f} | {r['p_holm']:.4f} |"
        )
    (outdir / "paired_reward_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {outdir / 'paired_reward_comparison.csv'} and .md")

if __name__ == "__main__":
    main()
