"""Algorithm (spec section 5), negative controls (section 7) and output files (section 3)."""
import hashlib, json, os, random
from collections import defaultdict
from statistics import fmean
from . import __version__, metrics as M, stats, style

MIN_N = 30


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_inputs(profiles_path, texts_path, lexicon_path):
    with open(profiles_path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    with open(lexicon_path, encoding="utf-8-sig") as f:
        lexicon = M.Lexicon(json.load(f)["terms"])
    weights = cfg.get("weights", {"fkgl": 0.3, "layman": 0.3, "formality": 0.2, "register": 0.2})
    profiles = {p["id"]: p for p in cfg["profiles"]}
    rows, seen = [], set()
    with open(texts_path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["profile_id"] not in profiles:
                raise SystemExit(f"error: line {number}: unknown profile_id {r['profile_id']!r}")
            key = (str(r["id"]), r["profile_id"], r["system"])
            if key in seen:
                raise SystemExit(f"error: line {number}: duplicate (id, profile_id, system) {key}")
            seen.add(key)
            rows.append(r)
    return profiles, weights, float(cfg.get("tau", 4.0)), lexicon, rows


class Scorer:
    def __init__(self, lexicon, classify, weights, tau):
        self.lex, self.classify, self.w, self.tau = lexicon, classify, weights, tau

    def __call__(self, text, source, profile):
        grade = M.fkgl(text)
        hit = self.lex.hit(text, self.lex.concepts(source))
        formality, register = self.classify(text)
        d = dict(fkgl=grade, fkgl_fit=M.fkgl_fit(grade, profile, self.tau),
                 layman_hit=hit, layman_fit=M.layman_fit(hit, profile),
                 formality=formality, formality_fit=1 - abs(formality - profile["target_formality"]),
                 register=register, register_fit=float(register == profile["target_register"]))
        d["fit"] = M.composite({k: d[k + "_fit"] for k in ("fkgl", "layman", "formality", "register")}, self.w)
        return d


def _mean(values):
    return round(fmean(values), 6) if values else None


def run(profiles_path, texts_path, lexicon_path, classifier="heuristic", out_dir="results",
        n_boot=5000, seed=0, alpha=0.05, blind_system="reference"):
    profiles, weights, tau, lexicon, inputs = load_inputs(profiles_path, texts_path, lexicon_path)
    classify, is_heuristic = style.load(classifier)
    score = Scorer(lexicon, classify, weights, tau)
    outputs = {(r["system"], str(r["id"]), r["profile_id"]):
               r["source"] if r["output"] is None else r["output"] for r in inputs}
    rng = random.Random(seed)
    rows = []
    for r in sorted(inputs, key=lambda r: (r["system"], r["profile_id"], str(r["id"]))):
        system, tid, pid, source = r["system"], str(r["id"]), r["profile_id"], r["source"]
        profile, output = profiles[pid], outputs[(r["system"], tid, pid)]
        src, out = score(source, source, profile), score(output, source, profile)
        row = dict(id=tid, profile_id=pid, system=system, identical_output=output == source)
        for k in src:
            row[k + "_source"], row[k + "_output"] = src[k], out[k]
        row["delta_fit"] = None if src["fit"] is None or out["fit"] is None else out["fit"] - src["fit"]

        def control(text):
            fit = None if text is None else score(text, source, profile)["fit"]
            return None if fit is None or src["fit"] is None else fit - src["fit"]

        others = [p for p in sorted(profiles) if p != pid and (system, tid, p) in outputs]
        row["shuffled_profile"] = rng.choice(others) if others else None
        row["delta_shuffled"] = control(outputs.get((system, tid, row["shuffled_profile"])))
        own = f"{system}_blind"   # the same system without a profile, when provided
        row["blind_used"] = own if (own, tid, pid) in outputs else blind_system
        row["delta_blind"] = control(outputs.get((row["blind_used"], tid, pid)))
        rows.append(row)

    summary, controls = {}, {}
    for system in sorted({r["system"] for r in rows}):
        mine = [r for r in rows if r["system"] == system]
        used = [r for r in mine if r["delta_fit"] is not None]
        by_profile, ctl, pvals = {}, {}, {}
        for pid in sorted({r["profile_id"] for r in used}):
            group = [r for r in used if r["profile_id"] == pid]
            delta = [r["delta_fit"] for r in group]
            enough = len(group) >= MIN_N
            ci = stats.bootstrap_ci(delta, n_boot, alpha, seed) if enough else [None, None]
            by_profile[pid] = dict(
                n=len(group), mean_fit_source=_mean([r["fit_source"] for r in group]),
                mean_fit_output=_mean([r["fit_output"] for r in group]), mean_delta=_mean(delta),
                ci_low=ci[0], ci_high=ci[1], p_value=None, p_holm=None, significant=False,
                descriptive_only=not enough)
            if enough:
                pvals[pid] = by_profile[pid]["p_value"] = stats.sign_flip_p(delta, n_boot, seed)
            paired = [r for r in group if r["delta_shuffled"] is not None]
            diff = [r["delta_fit"] - r["delta_shuffled"] for r in paired]
            ctl[pid] = dict(
                mean_delta=_mean(delta),
                mean_delta_blind=_mean([r["delta_blind"] for r in group if r["delta_blind"] is not None]),
                mean_delta_shuffled=_mean([r["delta_shuffled"] for r in paired]),
                mean_delta_minus_shuffled=_mean(diff),
                delta_minus_shuffled_ci=stats.bootstrap_ci(diff, n_boot, alpha, seed) if len(diff) >= MIN_N else None)
        for pid, p in stats.holm(pvals, len(profiles)).items():
            by_profile[pid]["p_holm"], by_profile[pid]["significant"] = p, p < alpha
        delta = [r["delta_fit"] for r in used]
        ci = (stats.bootstrap_ci(delta, n_boot, alpha, seed, [r["id"] for r in used])
              if delta else [None, None])
        summary[system] = dict(
            by_profile=by_profile, n_excluded=len(mine) - len(used),
            identical_output_rate=_mean([float(r["identical_output"]) for r in mine]),
            overall=dict(n=len(used), mean_delta=_mean(delta), ci_low=ci[0], ci_high=ci[1]))
        controls[system] = ctl

    warnings = []
    if is_heuristic:
        warnings.append("style classifier is the built-in heuristic, not an independent model")
    if len({json.dumps({k: v for k, v in p.items() if k != "id"}, sort_keys=True)
            for p in profiles.values()}) < len(profiles):
        warnings.append("some profiles have identical targets and cannot be told apart by this score")
    for system, s in summary.items():
        if s["identical_output_rate"] == 1:
            warnings.append(f"{system}: every output equals its source, so delta is 0 by construction")
    meta = dict(version=__version__, seed=seed, n_bootstrap=n_boot, n_permutations=n_boot, alpha=alpha,
                weights=weights, tau=tau, style_classifier=classifier, blind_system=blind_system,
                holm_family_size=len(profiles), overall_ci="bootstrap clustered by text id",
                profiles_sha256=sha256(profiles_path), texts_sha256=sha256(texts_path),
                lexicon_sha256=sha256(lexicon_path), warnings=warnings)
    write(out_dir, rows, dict(meta=meta, systems=summary), dict(meta=meta, systems=controls))
    return summary, controls, warnings


def write(out_dir, rows, summary, controls):
    os.makedirs(out_dir, exist_ok=True)

    def save(name, text):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    save("fit_eval_rows.jsonl", "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    save("fit_eval_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    save("fit_eval_controls.json", json.dumps(controls, indent=2, sort_keys=True) + "\n")

    def num(x, fmt="{:+.3f}"):
        return "--" if x is None else fmt.format(x)

    lines = [r"\begin{tabular}{llrrlrrr}", r"\hline",
             r"System & Profile & $n$ & $\Delta$ & CI & $p_{Holm}$ & $\Delta_{blind}$ & $\Delta_{shuf}$ \\", r"\hline"]
    for system, s in summary["systems"].items():
        for pid, v in s["by_profile"].items():
            c = controls["systems"][system][pid]
            ci = f"[{num(v['ci_low'])}, {num(v['ci_high'])}]"
            cells = [system, pid, str(v["n"]), num(v["mean_delta"]), ci, num(v["p_holm"], "{:.4f}"),
                     num(c["mean_delta_blind"]), num(c["mean_delta_shuffled"])]
            lines.append(" & ".join(x.replace("_", r"\_") for x in cells) + r" \\")
    save("fit_eval_table.tex", "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n")
