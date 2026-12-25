"""Write fit_eval input with the model's own outputs: one row per text x profile x system.
<system> is run WITH the profile; <system>_blind is the same system WITHOUT any profile (blind control).
usage: python scripts/make_fit_texts.py [--seeds 0,1,2,3,4] [--ckpt "sipg_policy_v3_seed{seed}.pt"]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sipg_rl.pipeline import SIPGRL, default_parts
from sipg_rl.patient_profile import PRESETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default="texts.jsonl")
    ap.add_argument("--profiles", default="data/profiles.json")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--ckpt", default="sipg_policy_v3_seed{seed}.pt")
    ap.add_argument("--out", default="texts_model.jsonl")
    a = ap.parse_args()
    sources = {}
    with open(a.texts, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                sources[str(r["id"])] = r["source"]
    with open(a.profiles, encoding="utf-8-sig") as f:
        profiles = [p["id"] for p in json.load(f)["profiles"]]
    parts = default_parts()
    seeds = [int(s) for s in a.seeds.split(",")]
    systems = {"greedy_rules": SIPGRL(parts, traversal="greedy")}
    for s in seeds:
        systems[f"sipg_rules_seed{s}"] = SIPGRL(parts, checkpoint=a.ckpt.format(seed=s))
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        for name, model in systems.items():
            # profile conditioning for the first seed and greedy; other seeds only blind (seed variability)
            with_profile = name in ("greedy_rules", f"sipg_rules_seed{seeds[0]}")
            for tid, src in sources.items():
                blind = model.simplify(src).text
                for pid in profiles:
                    rows = [(name + "_blind", blind)]
                    if with_profile:
                        rows.append((name, model.simplify(src, profile=PRESETS[pid]).text))
                    for system, text in rows:
                        out.write(json.dumps(dict(id=tid, profile_id=pid, source=src, output=text, system=system),
                                             ensure_ascii=False) + "\n")
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
