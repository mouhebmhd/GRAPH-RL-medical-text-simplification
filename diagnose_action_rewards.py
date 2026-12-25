"""Inspect the immediate reward of invoking every graph node from the source state.

Run from the repository root:
  python scripts/diagnose_action_rewards.py --corpus data/medeasi_train.jsonl --limit 100 --reward sari_layman_fkgl --out runs/debug_action_rewards
"""
from __future__ import annotations
import argparse
import csv
import os
from collections import defaultdict
import numpy as np

from sipg_rl.pipeline import default_parts
from sipg_rl.env import EnvConfig, make_env
from sipg_rl.realize import RuleRealizer
from sipg_rl.training_data import load_supervised_graphs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--reward", choices=["s_only", "v1", "v2", "sari_layman_fkgl"], default="sari_layman_fkgl")
    ap.add_argument("--gamma", type=float, default=0.03)
    ap.add_argument("--target-grade", type=float, default=7.0)
    ap.add_argument("--reject-penalty", type=float, default=0.10)
    ap.add_argument("--out", default="runs/debug_action_rewards")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cfg = EnvConfig(gamma=a.gamma, target_grade=a.target_grade,
                    reward_version=a.reward, reject_penalty=a.reject_penalty)
    parts = default_parts(target_grade=a.target_grade, cfg=cfg, realizer=RuleRealizer())
    graphs, skipped = load_supervised_graphs(
        a.corpus, parts["builder"], parts["nlp"], limit=a.limit,
        require_layman=(a.reward == "sari_layman_fkgl"), seed=a.data_seed)

    rows = []
    summary = defaultdict(list)
    for gi, graph in enumerate(graphs):
        env = make_env(parts)
        env.reset(graph)
        phi0 = env.phi
        for node in graph.nodes:
            snap = env.st.snapshot()
            changed = bool(env.rz.apply(graph, node, env.st))
            candidate = env.st.render()
            event, verifier_ok = "noop", ""
            S_after, sim_after, fid_after = env.S, env.sim, env.fid
            phi_after, delta_phi = phi0, 0.0
            if changed:
                vr = env.ver.check(env.src, candidate, use_nli=False)
                verifier_ok = bool(vr.ok)
                if not vr.ok:
                    event = "rejected"
                    net_reward = -a.gamma - a.reject_penalty
                else:
                    event = "edited"
                    S_after, sim_after, fid_after, extra = env._score(candidate)
                    phi_after = env._phi(S_after, sim_after, fid_after, extra)
                    delta_phi = phi_after - phi0
                    net_reward = delta_phi - a.gamma
            else:
                net_reward = -a.gamma

            row = {
                "graph_idx": gi, "node_id": node.id, "kind": node.kind,
                "node_text": node.text, "changed": changed, "event": event,
                "verifier_ok": verifier_ok, "S_before": env.S, "S_after": S_after,
                "sim_after": sim_after, "fid_after": fid_after,
                "phi_before": phi0, "phi_after": phi_after,
                "delta_phi": delta_phi, "invocation_net_reward": net_reward,
                "source": env.src, "candidate": candidate,
            }
            rows.append(row)
            summary[node.kind].append(row)
            env.st.restore(snap)

    path = os.path.join(a.out, "node_action_rewards.csv")
    fields = list(rows[0].keys()) if rows else ["graph_idx", "node_id", "kind"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"Loaded {len(graphs)} graphs; skipped={skipped}")
    print(f"Reward={a.reward}; invocation cost={a.gamma:.3f}; reject penalty={a.reject_penalty:.3f}")
    print("\nPer-node-kind results (each node invoked once from the unchanged source):")
    print(f"{'kind':10s} {'nodes':>6s} {'changed':>8s} {'accepted':>9s} {'mean dPhi':>11s} {'mean net':>10s}")
    for kind in sorted(summary):
        rr = summary[kind]
        changed_n = sum(x["changed"] for x in rr)
        accepted_n = sum(x["event"] == "edited" for x in rr)
        print(f"{kind:10s} {len(rr):6d} {changed_n:8d} {accepted_n:9d} "
              f"{np.mean([x['delta_phi'] for x in rr]):11.4f} "
              f"{np.mean([x['invocation_net_reward'] for x in rr]):10.4f}")
    print(f"\nDetailed CSV: {path}")


if __name__ == "__main__":
    main()
