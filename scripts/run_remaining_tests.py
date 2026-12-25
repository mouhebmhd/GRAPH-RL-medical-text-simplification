"""Validation tests 8-13, 14, 16, 24 and the five pre-registered criteria on the Med-EASi test split (no LLM, no NLI).
sipg_rl/metrics.py still holds a merge conflict, so its HEAD side is loaded in memory; the file is not changed."""
import importlib.util, json, os, re, sys, types
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fit_eval import stats

keep, side = [], None
for line in open(os.path.join(ROOT, "sipg_rl/metrics.py"), encoding="utf-8-sig").read().splitlines():
    if line.startswith("<<<<<<<"): side = "head"; continue
    if side and re.match(r"^=======\s*$", line): side = "other"; continue
    if line.startswith(">>>>>>>"): side = None; continue
    if side != "other": keep.append(line)
import sipg_rl
M = types.ModuleType("sipg_rl.metrics"); M.__package__ = "sipg_rl"; sys.modules["sipg_rl.metrics"] = M
exec(compile("\n".join(keep), "metrics_head", "exec"), M.__dict__)
from sipg_rl.pipeline import SIPGRL, default_parts

rows = [json.loads(l) for l in open(os.path.join(ROOT, "data/medeasi_test.jsonl"), encoding="utf-8-sig") if l.strip()]
parts = default_parts()
ver = parts["verifier"]
models = {"rules_all": SIPGRL(parts, traversal="invoke_all"), "greedy": SIPGRL(parts, traversal="greedy")}
for k in range(5):
    models[f"sipg{k}"] = SIPGRL(parts, checkpoint=os.path.join(ROOT, f"sipg_policy_v3_seed{k}.pt"))
res = {}
for name in ["copy", *models]:
    R = []
    for r in rows:
        src, ref = r["Expert"], r["Simple"]
        if name == "copy":
            out, fallback = src, 0
        else:
            x = models[name].simplify(src)
            out, fallback = x.text, int(any(s["fallback"] for s in x.sentences))
        hit = M.term_retention(M.parse_terms(r.get("layman_terms")), out)
        crit = M.critical_preservation_by_category(src, out)
        R.append(dict(out=out, sari=M.sari(src, out, ref)["sari"], hit=hit, fkgl=M.fkgl(out),
                      S=parts["scorer"](out), crit=crit, ok=int(ver.check(src, out, use_nli=False).ok),
                      fallback=fallback, changed=int(out != src)))
    res[name] = R
    print("done", name, flush=True)

def mean(name, key, scale=1.0):
    v = [r[key] for r in res[name] if r[key] is not None]
    return scale * float(np.mean(v))

print("\nsystem      SARI   hit%   FKGL      S  changed%  verif%  fallback%")
for n in res:
    print(f"{n:10}{mean(n,'sari'):7.2f}{mean(n,'hit',100):7.1f}{mean(n,'fkgl'):7.2f}{mean(n,'S'):7.3f}"
          f"{mean(n,'changed',100):9.1f}{mean(n,'ok',100):8.1f}{mean(n,'fallback',100):9.1f}")

pairs, cmp = {}, [("sipg0", "copy"), ("greedy", "copy"), ("sipg0", "rules_all"), ("sipg0", "greedy")]
for a, b in cmp:
    for key in ("sari", "hit", "S"):
        d = [(x[key] - y[key]) * (100 if key == "hit" else 1) for x, y in zip(res[a], res[b]) if x[key] is not None]
        pairs[f"{a} - {b} {key}"] = (float(np.mean(d)), stats.bootstrap_ci(d, 5000, .05, 0), stats.sign_flip_p(d, 5000, 0))
adj = stats.holm({k: v[2] for k, v in pairs.items()}, len(pairs))
print("\npaired differences: mean [95% CI] p_holm")
for k, (m, ci, _) in pairs.items():
    print(f"  {k:28}{m:+8.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] {adj[k]:.4f}")

print("\ncritical preservation % (n)")
for n in ("sipg0", "greedy", "rules_all"):
    cells = []
    for c in res[n][0]["crit"]:
        v = [r["crit"][c] for r in res[n] if r["crit"][c] is not None]
        cells.append(f"{c} {100*np.mean(v):.1f} ({len(v)})" if v else f"{c} n/a")
    print(" ", n, "; ".join(cells))

print("\nlayman hit by node type (share)")
docs = {}
for n in ("sipg0", "greedy"):
    tot = {}
    for r, x in zip(rows, res[n]):
        for sent in parts["nlp"](r["Expert"]).sents:
            g = parts["builder"].build(sent)
            for k, v in M.layman_hit_by_node_type(sent.text, x["out"], g).items():
                if v is None: continue
                h, t = (v[0], v[1]) if isinstance(v, (tuple, list)) else (v, 1)
                a = tot.setdefault(k, [0, 0]); a[0] += h; a[1] += t
    print(" ", n, {k: f"{100*h/t:.1f}% (n={t})" for k, (h, t) in tot.items() if t})

again = [models["sipg0"].simplify(r["Expert"]).text for r in rows]
print("\nTest 24: outputs that differ on a second run:", sum(a != b["out"] for a, b in zip(again, res["sipg0"])))
prof = json.load(open(os.path.join(ROOT, "data/profiles.json"), encoding="utf-8-sig"))["profiles"]
print("Test 10: % of outputs inside each profile's FKGL band (sipg0)")
for p in prof:
    lo, hi = p["target_fkgl"]
    print(f"  {p['id']:24}{100*np.mean([lo <= r['fkgl'] <= hi for r in res['sipg0']]):.1f}")
