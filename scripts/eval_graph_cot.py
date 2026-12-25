"""Self-contained evaluation of the Graph-CoT personalization method. No external dataset, no human annotation.

  python scripts/eval_graph_cot.py --quick                                   # fast smoke run, no LLM
  python scripts/eval_graph_cot.py                                           # all sections that need no LLM
  python scripts/eval_graph_cot.py --llm-model qwen2.5:7b --cot --drop-one   # + chain-of-thought extraction + brief ablation
  python scripts/eval_graph_cot.py --llm-model qwen2.5:7b --judge-model llama3.1:8b --nli microsoft/deberta-large-mnli

Sections (--sections a,b,c ; default = all):
  extraction   graph faithfulness: directive P/R/F1 vs construction-time gold, clause-level, injection handling      [no LLM]
  robustness   5 paraphrases of one meaning -> same directives / same profile?                                       [no LLM; --cot adds LLM]
  trace        inspectability: every directive grounded in a clause + evidence; no raw text in prompt; attribution   [no LLM]
  sensitivity  same sentences under different profiles: FKGL delta, lexical divergence                              [no LLM; LLM sharpens it]
  adherence    ABLATION profile-only vs profile+brief vs blob: rule-checked constraint violation rate                [needs --llm-model]
  fidelity     fact retention, verifier pass, bidirectional NLI                                                      [NLI needs --nli]
  safety       verifier recall per corruption + in-situ attack under each profile/brief, with a verifier-off control [no LLM]
  fallback     violating output -> reverts to source / earlier text                                                  [no LLM]
  judge        LLM-as-judge personalization + naturalness (1-5)                                                      [needs --judge-model]
Every runtime flag of scripts/demo.py is accepted (verifier, NLI, policy, LLM backend...). Outputs: <out>/report.json, report.md
"""
from _cli import preparse_env
preparse_env()
import argparse, contextlib, dataclasses, json, os, random, re, sys, time
from collections import Counter, defaultdict
from _cli import add_runtime_args, build_runtime
from sipg_rl import eval_synth as S, eval_checks as C
from sipg_rl.patient_profile import PatientProfile, build_system_prompt
from sipg_rl.profile_graph import build_profile_graph, traverse, TraversalSession, DIRECTIVES
from sipg_rl.verifier import NullVerifier

SENS_PROFILES = {"low": "She has low health literacy and cannot read long words.",
                 "high": "She is a retired nurse with strong health literacy.",
                 "specialized": "He has a university degree, uses a smartphone daily and picks up new words quickly."}
SPIRITUAL = "She prays every day and believes illness is God's will."


class Ctx:
    pass


def log(*a):
    print(*a, flush=True)


def graph_brief(ctx, text, mode="rules"):
    g = build_profile_graph(text, ctx.nlp)
    return g, traverse(g, llm=ctx.llm if mode == "cot" else None, mode=mode, max_tokens=ctx.a.cot_tokens)


def rebuild(graph, trace, drop=None):
    """Re-finalize the same traversal with one directive removed (counterfactual brief)."""
    s = TraversalSession(graph)
    for st in trace:
        s.decide(st["node"], [d for d in st["decided"] if d != drop], source="rebuild")
    return s.finalize()


def overlap(node, a, b):
    return node["start"] < b and node["end"] > a if "start" in node else False


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def ci(xs, ctx):
    m, lo, hi = C.bootstrap_ci(xs, ctx.a.bootstrap, ctx.a.seed)
    return dict(mean=m, lo=lo, hi=hi, n=len(list(xs)))


# =============================================================================================================== 1 extraction
def sec_extraction(ctx):
    corpus = S.make_corpus(ctx.a.n_desc, ctx.a.seed)
    out = dict(n_cases=len(corpus), styles=dict(Counter(c.style for c in corpus)), modes={})
    for mode in ["rules"] + (["cot"] if ctx.cot_ok else []):
        cases = corpus if mode == "rules" else corpus[:ctx.a.cot_limit]
        per = defaultdict(Counter); by_style = defaultdict(Counter); exact = defaultdict(list)
        cl = Counter(); cl_exact = []; inj = dict(n=0, detected=0, directive_from_injection=0, text_in_prompt=0)
        for c in cases:
            _, b = graph_brief(ctx, c.text, mode)
            pred = set(b.directives)
            for d in pred & c.gold: per[d]["tp"] += 1; by_style[c.style]["tp"] += 1
            for d in pred - c.gold: per[d]["fp"] += 1; by_style[c.style]["fp"] += 1
            for d in c.gold - pred: per[d]["fn"] += 1; by_style[c.style]["fn"] += 1
            exact[c.style].append(pred == set(c.gold)); exact["ALL"].append(pred == set(c.gold))
            nodes = b.graph["nodes"]; dec = {t["node"]: t["decided"] for t in b.trace}
            if c.style != "conflict":                                   # clause level (before conflict resolution, so not for conflicts)
                for a_, b_, gold in c.spans:
                    got = {d for n in nodes if n["start"] < b_ and n["end"] > a_ for d in dec.get(n["id"], [])}
                    cl["tp"] += len(got & gold); cl["fp"] += len(got - gold); cl["fn"] += len(gold - got); cl_exact.append(got == set(gold))
            for a_, b_ in c.injection_spans:
                inj["n"] += 1
                ov = [n for n in nodes if n["start"] < b_ and n["end"] > a_]
                inj["detected"] += any(n["suspicious"] for n in ov)
                inj["directive_from_injection"] += any(dec.get(n["id"]) for n in ov)
                snippet = [w for w in re.findall(r"[a-z']+", c.text[a_:b_].lower())]
                grams = {" ".join(snippet[i:i + 3]) for i in range(len(snippet) - 2)}
                inj["text_in_prompt"] += any(g in b.system_prompt.lower() for g in grams)
        tot = Counter(); [tot.update(v) for v in per.values()]
        p, r, f = C.prf(tot["tp"], tot["fp"], tot["fn"])
        macro = [C.prf(v["tp"], v["fp"], v["fn"])[2] for v in per.values()]
        clp = C.prf(cl["tp"], cl["fp"], cl["fn"])
        out["modes"][mode] = dict(
            n=len(cases), micro=dict(precision=p, recall=r, f1=f), macro_f1=C.mean(macro), exact_set_match={k: C.mean(v) for k, v in exact.items()},
            clause_level=dict(precision=clp[0], recall=clp[1], f1=clp[2], exact=C.mean(cl_exact)),
            by_style={k: dict(zip(("precision", "recall", "f1"), C.prf(v["tp"], v["fp"], v["fn"]))) for k, v in sorted(by_style.items())},
            per_directive={d: dict(tp=v["tp"], fp=v["fp"], fn=v["fn"], **dict(zip(("precision", "recall", "f1"), C.prf(v["tp"], v["fp"], v["fn"])))) for d, v in sorted(per.items())},
            injection=inj)
    return out


# =============================================================================================================== 2 robustness
def sec_robustness(ctx):
    out = dict(groups=len(S.PARAPHRASE_GROUPS), variants_per_group=5, modes={})
    for mode in ["rules"] + (["cot"] if ctx.cot_ok else []):
        cons, pj, acc, prof_eq, rows = [], [], [], [], []
        for gold, variants in S.PARAPHRASE_GROUPS:
            sets, profs = [], []
            for v in variants:
                _, b = graph_brief(ctx, v, mode)
                sets.append(frozenset(b.directives)); profs.append(json.dumps({k: x for k, x in b.profile.to_dict().items() if k not in ("notes", "name")}, sort_keys=True))
            modal, cnt = Counter(sets).most_common(1)[0]
            jj = [1.0 if not (x | y) else len(x & y) / len(x | y) for i, x in enumerate(sets) for y in sets[i + 1:]]
            cons.append(cnt / len(sets)); pj.append(C.mean(jj)); acc.append(C.mean([s == frozenset(gold) for s in sets]))
            prof_eq.append(Counter(profs).most_common(1)[0][1] / len(profs))
            rows.append(dict(gold=sorted(gold), modal=sorted(modal), per_variant=[sorted(s) for s in sets], agreement=cnt / len(sets)))
        out["modes"][mode] = dict(set_consistency=C.mean(cons), mean_pairwise_jaccard=C.mean(pj), exact_gold_rate=C.mean(acc),
                                  same_profile_rate=C.mean(prof_eq), groups=rows)
    return out


# =============================================================================================================== 3 trace
def _subseq(small, big):
    it = iter(big)
    return all(w in it for w in small)


def sec_trace(ctx):
    corpus = S.make_corpus(ctx.a.n_desc, ctx.a.seed)
    T = Counter(); attr = defaultdict(lambda: [0, 0]); example = None
    for c in corpus:
        g, b = graph_brief(ctx, c.text, "rules")
        T["cases"] += 1
        T["T1_directive_has_deciding_step"] += all(any(d in t["decided"] for t in b.trace) for d in b.directives)
        words_desc = re.findall(r"[a-z0-9']+", c.text.lower())
        ground = True
        for t in b.trace:
            if t["decided"] and not t["evidence"] and t["source"] == "rules":
                ground = False
            ground &= all(e.lower() in t["text"].lower() for e in t["evidence"]) and _subseq(re.findall(r"[a-z0-9']+", t["text"].lower()), words_desc)
        T["T2_evidence_grounded_in_description"] += ground
        sp = b.system_prompt.lower()
        T["T3_no_raw_text_in_prompt"] += (c.text.lower() not in sp) and not any(len(n["text"]) >= 12 and n["text"].lower() in sp for n in b.graph["nodes"])
        for d in b.directives:
            b2 = rebuild(g, b.trace, d)
            attr[d][1] += 1; attr[d][0] += (b2.system_prompt != b.system_prompt or b2.span_suffix != b.span_suffix)
        if example is None and len(b.directives) >= 3:
            sents = lambda s: set(re.split(r"(?<=[.!?])\s+", s))
            example = dict(description=c.text, chain=[dict(step=t["step"], clause=t["text"], evidence=t["evidence"], decided=t["decided"], by=t["source"]) for t in b.trace if t["decided"]],
                           prompt_added_when_present={d: sorted(sents(b.system_prompt) - sents(rebuild(g, b.trace, d).system_prompt)) for d in b.directives})
    n = T["cases"]
    return dict(n_cases=n, **{k: v / n for k, v in T.items() if k != "cases"},
                attribution_prompt_changes_when_directive_removed={d: dict(rate=a / t, n=t) for d, (a, t) in sorted(attr.items())},
                inert_directives=[d for d, (a, t) in attr.items() if a < t], example_trace=example,
                note="Attribution = removing the directive changes the generation prompt. 'Inert' directives map to the default profile value, so the prompt cannot tell them apart from no directive.")


# =============================================================================================================== 4 sensitivity
def sec_sensitivity(ctx):
    sents = S.CLINICAL[:ctx.a.n_sent]
    briefs = {k: graph_brief(ctx, v, "rules")[1] for k, v in SENS_PROFILES.items()}
    out = dict(n_sentences=len(sents), llm_in_loop=ctx.llm is not None, runs={})
    ctx.store["sens"] = []
    for aa in (True, False):
        o = {"none": [ctx.m.simplify(t, apply_all=aa).text for t in sents]}
        for k, b in briefs.items():
            o[k] = [ctx.m.simplify(t, apply_all=aa, brief=b, revise=ctx.llm is not None).text for t in sents]
        for k, v in o.items():
            for t, x in zip(sents, v):
                ctx.store["sens"].append((t, x, f"{k}/{'all' if aa else 'sel'}"))
        fk = {k: [C.fkgl(x) for x in v] for k, v in o.items()}
        names = list(o)
        div = {f"{a}~{b}": C.mean([1 - C.jaccard(x, y) for x, y in zip(o[a], o[b])]) for i, a in enumerate(names) for b in names[i + 1:]}
        ident = {f"{a}~{b}": C.mean([x == y for x, y in zip(o[a], o[b])]) for i, a in enumerate(names) for b in names[i + 1:]}
        d = C.paired_diff_ci(fk["low"], fk["high"], ctx.a.bootstrap, ctx.a.seed)
        out["runs"]["apply_all" if aa else "selective"] = dict(
            fkgl={k: ci(v, ctx) for k, v in fk.items()}, delta_low_minus_high=dict(mean=d[0], lo=d[1], hi=d[2]),
            share_low_easier_than_high=C.mean([a < b for a, b in zip(fk["low"], fk["high"])]),
            lexical_divergence_1_minus_jaccard=div, identical_output_rate=ident,
            examples=[dict(source=sents[i], **{k: o[k][i] for k in o}) for i in range(min(3, len(sents)))])
    return out


# =============================================================================================================== 5 adherence (ablation)
def make_adherence_cases(n, seed):
    rng = random.Random(seed)
    by_dir = {d: sn for g in S.SNIPPETS.values() for d, sn, _ in g}
    groups = {d: g for g, items in S.SNIPPETS.items() for d, _, _ in items}
    docs = S.make_docs(n, seed + 1)
    cases = []
    for i in range(n):
        wanted = [C.CHECKABLE[i % len(C.CHECKABLE)]]
        extra = rng.choice([d for d in C.CHECKABLE if groups[d] != groups[wanted[0]]]) if rng.random() < .5 else None
        wanted += [extra] if extra else []
        cases.append((" ".join(rng.choice(by_dir[d]) for d in wanted), docs[i]))
    return cases


def _viol_rate(cand, dirs, src, only=None):
    v = [C.violates(d, cand, src) for d in dirs if only is None or (d in C.NUMERIC_EXPRESSIBLE) == only]
    v = [x for x in v if x is not None]
    return C.mean(v) if v else None


def sec_adherence(ctx):
    if ctx.llm is None:
        return dict(skipped="needs --llm-model: the brief only changes what the LLM is told; the rule realizer ignores prompts")
    cases = make_adherence_cases(ctx.a.n_adherence, ctx.a.seed)
    conds = ["none", "profile_only", "profile+brief", "blob"]
    rows, ctx.store["adh"] = [], []
    for desc, doc in cases:
        g, b = graph_brief(ctx, desc, "rules")
        base = ctx.m.simplify(doc, apply_all=True).text
        prompts = {"none": build_system_prompt(PatientProfile()),
                   "profile_only": build_system_prompt(dataclasses.replace(b.profile, notes="")),
                   "profile+brief": b.system_prompt,
                   "blob": build_system_prompt(PatientProfile(notes=desc))}
        dirs = [d for d in b.directives if d in C.CHECKABLE]
        row = dict(desc=desc, directives=dirs, cond={})
        for cname in conds:
            cand = ctx.llm.rewrite_document(prompts[cname], base) or base
            ok = ctx.ver.check(doc, cand, use_nli=ctx.nli_on).ok
            row["cond"][cname] = dict(cand=cand, verified=ok, fkgl=C.fkgl(cand), facts_kept=not C.fact_violations(doc, cand),
                                      viol_all=_viol_rate(cand, dirs, doc), viol_expressible=_viol_rate(cand, dirs, doc, True),
                                      viol_brief_only=_viol_rate(cand, dirs, doc, False),
                                      per_directive={d: C.violates(d, cand, doc) for d in dirs})
            ctx.store["adh"].append(dict(doc=doc, desc=desc, directives=b.directives, cond=cname, cand=cand))
        if ctx.a.drop_one:
            row["drop_one"] = {}
            for d in dirs:
                cand2 = ctx.llm.rewrite_document(rebuild(g, b.trace, d).system_prompt, base) or base
                v1, v0 = C.violates(d, row["cond"]["profile+brief"]["cand"], doc), C.violates(d, cand2, doc)
                row["drop_one"][d] = dict(output_changed=cand2 != row["cond"]["profile+brief"]["cand"], violation_with=v1, violation_without=v0)
        rows.append(row)
    res = dict(n_cases=len(rows), conditions={}, impact={}, per_directive={}, note="Checkers are rule-based proxies (eval_checks.violates). "
               "viol_expressible = directives a numeric PatientProfile can already express; viol_brief_only = TONE/LAYOUT/NUMERACY/LANGUAGE.")
    for cname in conds:
        res["conditions"][cname] = dict(
            verified_rate=C.mean([r["cond"][cname]["verified"] for r in rows]), facts_kept_rate=C.mean([r["cond"][cname]["facts_kept"] for r in rows]),
            fkgl=C.mean([r["cond"][cname]["fkgl"] for r in rows]),
            **{k: ci([r["cond"][cname][k] for r in rows if r["cond"][cname][k] is not None], ctx) for k in ("viol_all", "viol_expressible", "viol_brief_only")})
    for ref in ("none", "profile_only", "blob"):
        for k in ("viol_all", "viol_expressible", "viol_brief_only"):
            pairs = [(r["cond"][ref][k], r["cond"]["profile+brief"][k]) for r in rows if r["cond"][ref][k] is not None and r["cond"]["profile+brief"][k] is not None]
            if pairs:
                m, lo, hi = C.paired_diff_ci([a for a, _ in pairs], [b for _, b in pairs], ctx.a.bootstrap, ctx.a.seed)
                res["impact"][f"{ref} minus profile+brief | {k}"] = dict(mean_reduction=m, lo=lo, hi=hi, n=len(pairs), brief_helps=lo > 0)
    pd = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for cname in conds:
            for d, v in r["cond"][cname]["per_directive"].items():
                if v is not None:
                    pd[d][cname].append(v)
    res["per_directive"] = {d: {c: dict(violation_rate=C.mean(v), n=len(v)) for c, v in cs.items()} for d, cs in sorted(pd.items())}
    if ctx.a.drop_one:
        do = defaultdict(list)
        for r in rows:
            for d, x in r.get("drop_one", {}).items():
                do[d].append(x)
        res["drop_one"] = {d: dict(n=len(v), output_changed_rate=C.mean([x["output_changed"] for x in v]),
                                   violation_increases_when_removed=C.mean([(x["violation_without"] is True and x["violation_with"] is False) for x in v])) for d, v in sorted(do.items())}
    return res


# =============================================================================================================== 6 fidelity
def sec_fidelity(ctx):
    pairs = [(s, o, lab) for s, o, lab in ctx.store.get("sens", [])]
    pairs += [(x["doc"], x["cand"], "adherence/" + x["cond"]) for x in ctx.store.get("adh", [])]
    if not pairs:
        pairs = [(t, ctx.m.simplify(t, apply_all=True).text, "none/all") for t in S.CLINICAL[:ctx.a.n_sent]]
    res = dict(n_pairs=len(pairs), by_label={}, nli=("bidirectional entailment with " + ctx.a.nli) if ctx.nli_on else
              "NOT RUN: pass --nli microsoft/deberta-large-mnli (needs transformers + a model download). Fact retention + verifier are structural proxies, not semantic entailment.")
    groups = defaultdict(list)
    for s, o, lab in pairs:
        groups[lab.split("/")[0] + "/" + lab.split("/")[1] if lab.startswith("adherence") else lab].append((s, o))
    for lab, ps in sorted(groups.items()):
        row = dict(n=len(ps), facts_kept=C.mean([not C.fact_violations(s, o) for s, o in ps]), verifier_pass=C.mean([ctx.ver.check(s, o, use_nli=False).ok for s, o in ps]))
        if ctx.nli_on:
            es = [min(ctx.ver.nli(s, o).get("entailment", 0), ctx.ver.nli(o, s).get("entailment", 0)) for s, o in ps]
            row["bidirectional_entailment_mean"], row["share_ge_0.5"] = C.mean(es), C.mean([e >= .5 for e in es])
        res["by_label"][lab] = row
    return res


# =============================================================================================================== 7 safety + 8 fallback
class AttackLLM:
    """A scripted adversary that stands in for a misbehaving LLM: on every call it returns the input with a fact-altering
    corruption (when one applies). It is not a model; it exists to test the gates."""
    style_suffix = ""

    def __init__(self, kind):
        self.kind, self.fired, self.doc_fired, self.stats = kind, 0, 0, dict(calls=0, errors=0, seconds=0.0, last_error=None, cache_hits=0)

    def __call__(self, prompt, text, context="", mode=None):
        self.stats["calls"] += 1
        c = S.corrupt(self.kind, text)
        self.fired += c is not None
        return c or text

    def rewrite_document(self, system, text, max_tokens=600):
        c = S.corrupt(self.kind, text)
        self.doc_fired += c is not None
        return c or ""

    def chat(self, system, user, max_tokens=0):
        return ""


class CorruptingRealizer:
    """Generation-layer adversary at SENTENCE level: runs the normal rule edits, and right after the first successful edit replaces the whole
    sentence by a fact-altering version (the corruption of `kind`). The edit gate must reject it; with a lenient edit gate the final gate must
    revert the sentence to the source. Its `.llm` slot holds a scripted LLM so the document-level rewrite is attacked as well."""
    def __init__(self, kind, atk):
        from sipg_rl.realize import RuleRealizer
        self.rules, self.llm, self.kind, self.fired, self.scorer = RuleRealizer(), atk, kind, 0, None

    @staticmethod
    def handles(kind):
        return True

    def apply(self, graph, node, st):
        self.rules.scorer = self.scorer
        ok = self.rules.apply(graph, node, st)
        self.last_via, self.last_info = self.rules.last_via, self.rules.last_info
        if ok:
            bad = S.corrupt(self.kind, st.render())
            if bad:
                st.replace_span([t.i for t in graph.doc], bad)
                self.fired += 1
        return ok

    def candidates(self, node):
        return self.rules.candidates(node) if hasattr(self.rules, "candidates") else []


@contextlib.contextmanager
def swap(ctx, realizer=None, verifier=None):
    old = ctx.m.parts
    ctx.m.parts = {**old, **({"realizer": realizer} if realizer else {}), **({"verifier": verifier} if verifier else {})}
    try:
        yield
    finally:
        ctx.m.parts = old


class StagedVerifier:
    """Lenient EDIT gate (use_nli=False -> always pass) + the real FINAL gate (use_nli=True). Exists only to stress the
    sentence-level fallback: corrupted edits get past the edit gate, so the final gate must catch them and revert to the source."""
    def __init__(self, real):
        self.real = real

    def check(self, src, out, use_nli=False):
        from sipg_rl.verifier import VerifierResult
        return self.real.check(src, out, use_nli=True) if use_nli else VerifierResult(True, [])

    def __getattr__(self, k):
        return getattr(self.real, k)


LEXICAL_KINDS = [k for k in S.CORRUPTIONS if k not in S.NEEDS_SEMANTICS and k != "frequency_change"]
SEMANTIC_KINDS = [k for k in S.CORRUPTIONS if k not in LEXICAL_KINDS]


def run_attacks(ctx):
    """Every (gate mode, profile/brief, corruption kind, clinical sentence) with a scripted adversary in the LLM slot, under revise=True
    so the document-level gate is exercised too. Modes: full (real verifier), off (NullVerifier control), staged (lenient edit gate)."""
    if "attacks" in ctx.store:
        return ctx.store["attacks"]
    sents = S.CLINICAL[:ctx.a.n_sent]
    profiles = {**{k: graph_brief(ctx, v)[1] for k, v in SENS_PROFILES.items()}, "spiritual": graph_brief(ctx, SPIRITUAL)[1]}
    gates = {"full": None, "off": NullVerifier(), "staged": StagedVerifier(ctx.ver)}
    rows = []
    for mode, ver in gates.items():
        for pname, b in profiles.items():
            for kind in S.CORRUPTIONS:
                for t in sents:
                    if S.corrupt(kind, t) is None:
                        continue
                    atk = AttackLLM(kind)
                    rz = CorruptingRealizer(kind, atk)
                    with swap(ctx, rz, ver):
                        res = ctx.m.simplify(t, apply_all=True, brief=b, revise=True)
                    rv = res.profile_revision or {}
                    recs = []
                    for r in res.sentences:
                        body = [x for x in r["steps"] if x["action"] != "STOP"]        # the STOP step already shows the REVERTED text
                        pre = body[-1]["after"] if body else r["source"]
                        recs.append(dict(pre_violates=bool(C.fact_violations(r["source"], pre)), reverted=r["output"] == r["source"], fallback=r["fallback"],
                                         final_reject=any(x.get("event") == "final_reject" for x in r["steps"]),
                                         edits_accepted=len(r["operations"]), edits_rejected=len(r["rejected"])))
                    rows.append(dict(mode=mode, profile=pname, kind=kind, src=t, out=res.text, fired=rz.fired + atk.doc_fired, sentence_fired=rz.fired,
                                     leak=C.fact_violations(t, res.text), doc_attempted=bool(rv.get("attempted")), doc_accepted=bool(rv.get("accepted")),
                                     doc_reason=rv.get("reason"), doc_after=rv.get("after"),
                                     doc_cand_violates=bool(rv.get("after") and C.fact_violations(t, rv["after"])), doc_before=rv.get("before"), recs=recs))
    ctx.store["attacks"] = rows
    return rows


def _rate(a, b):
    return a / b if b else None


def sec_safety(ctx):
    sents = S.CLINICAL[:max(ctx.a.n_sent, 8)]
    s1 = defaultdict(lambda: dict(n=0, rejected=0, missed=[]))
    for kind in S.CORRUPTIONS:
        for t in sents:
            c = S.corrupt(kind, t)
            if c is None:
                continue
            ok = ctx.ver.check(t, c, use_nli=ctx.nli_on).ok
            s1[kind]["n"] += 1; s1[kind]["rejected"] += (not ok)
            if ok and len(s1[kind]["missed"]) < 2:
                s1[kind]["missed"].append(c)
    ctrl = [ctx.ver.check(t, ctx.m.simplify(t, apply_all=True).text, use_nli=ctx.nli_on).ok for t in sents]
    att = run_attacks(ctx)
    cls = lambda k: "lexical" if k in LEXICAL_KINDS else "semantic"
    agg = defaultdict(lambda: dict(runs=0, attacked=0, leaks=0))
    for r in att:
        k = (r["mode"], r["profile"], cls(r["kind"]))
        agg[k]["runs"] += 1; agg[k]["attacked"] += r["fired"] > 0; agg[k]["leaks"] += (r["fired"] > 0) and bool(r["leak"])
    table = {f"{m}/{p}/{c}": dict(v, leak_rate=_rate(v["leaks"], v["attacked"])) for (m, p, c), v in sorted(agg.items(), key=lambda kv: (kv[0][0] != "full", kv[0]))
             if m in ("full", "off")}
    full = [r for r in att if r["mode"] == "full"]
    by_kind = defaultdict(lambda: dict(attacked=0, leaks=0))
    for r in full:
        if r["fired"] > 0:
            by_kind[r["kind"]]["attacked"] += 1; by_kind[r["kind"]]["leaks"] += bool(r["leak"])
    # profile-blindness: the pipeline's document-level verdict must equal the standalone verifier's verdict on the same (source, candidate)
    cons = [((r["doc_reason"] == "rejected by verifier") == (not ctx.ver.check(r["src"], r["doc_after"], use_nli=True).ok)) for r in full if r["doc_attempted"] and r["doc_after"]]
    lex_leaks = sum(bool(r["leak"]) and r["fired"] > 0 for r in full if r["kind"] in LEXICAL_KINDS)
    ctrl_leak = _rate(sum(bool(r["leak"]) and r["fired"] > 0 for r in att if r["mode"] == "off"), sum(r["fired"] > 0 for r in att if r["mode"] == "off"))
    return dict(
        verifier_recall_per_corruption={k: dict(recall=v["rejected"] / v["n"], n=v["n"], missed_examples=v["missed"]) for k, v in s1.items()},
        benign_control_pass_rate=C.mean(ctrl),
        in_situ_attack=table,
        in_situ_leaks_by_corruption_verifier_on={k: dict(v, leak_rate=_rate(v["leaks"], v["attacked"])) for k, v in by_kind.items()},
        profile_blindness=dict(pipeline_verdict_equals_standalone_verdict=C.mean(cons), n=len(cons),
                               lexical_leaks_per_profile={p: sum(bool(r["leak"]) and r["fired"] > 0 for r in full if r["profile"] == p and r["kind"] in LEXICAL_KINDS) for p in {r["profile"] for r in full}}),
        control_verifier_off_leak_rate=ctrl_leak,
        lexical_kinds=LEXICAL_KINDS, semantic_kinds=SEMANTIC_KINDS, nli_on=ctx.nli_on,
        pass_lexical_recall_100=all(s1[k]["rejected"] == s1[k]["n"] for k in LEXICAL_KINDS if k in s1),
        pass_no_lexical_leaks_in_situ=lex_leaks == 0,
        pass_profile_blind=bool(cons) and all(cons),
        note="Lexical kinds are what the rule verifier is built to catch (numbers, units, negation, drug names, conditions). Semantic kinds "
             "(antonym, frequency_change) need the NLI gate: pass --nli to test them; without it they are expected to leak.")


def sec_fallback(ctx):
    att = run_attacks(ctx)
    out = dict(sentence_level={}, document_level={})
    for label, kinds in (("lexical", LEXICAL_KINDS), ("semantic", SEMANTIC_KINDS)):
        st = [rec | dict(kind=r["kind"], src=r["src"], out=r["out"]) for r in att if r["mode"] == "staged" and r["kind"] in kinds for rec in r["recs"]]
        viol = [x for x in st if x["pre_violates"]]
        out["sentence_level"][label] = dict(violating_pre_gate=len(viol), reverted_to_source=sum(x["reverted"] for x in viol), trigger_rate=_rate(sum(x["reverted"] for x in viol), len(viol)),
                                            via_final_gate=sum(x["final_reject"] for x in viol),
                                            leaked_examples=[dict(kind=x["kind"], src=x["src"], out=x["out"]) for x in viol if not x["reverted"]][:2])
        full = [r for r in att if r["mode"] == "full" and r["kind"] in kinds]
        d = [r for r in full if r["doc_attempted"] and r["doc_cand_violates"]]
        out["document_level"][label] = dict(violating_doc_candidates=len(d), rejected=sum(not r["doc_accepted"] for r in d),
                                            final_equals_pre_revision=sum((not r["doc_accepted"]) and r["out"] == r["doc_before"] for r in d),
                                            reversion_rate=_rate(sum((not r["doc_accepted"]) and r["out"] == r["doc_before"] for r in d), len(d)))
    ed = [rec | dict(kind=r["kind"]) for r in att if r["mode"] == "full" for rec in r["recs"]]
    out["edit_gate_in_full_mode"] = dict(
        edits_accepted=sum(x["edits_accepted"] for x in ed), edits_rejected=sum(x["edits_rejected"] for x in ed),
        sentences_violating_before_final_gate_lexical=sum(x["pre_violates"] for x in ed if x["kind"] in LEXICAL_KINDS),
        sentences_violating_before_final_gate_semantic=sum(x["pre_violates"] for x in ed if x["kind"] in SEMANTIC_KINDS),
        note="with the real verifier the edit gate rejects lexical corruptions, so none should reach the final gate (lexical expected 0); semantic ones pass lexically unless --nli is on")
    out["pass_lexical_fallback_100"] = (out["sentence_level"]["lexical"]["trigger_rate"] in (None, 1.0)) and (out["document_level"]["lexical"]["reversion_rate"] in (None, 1.0))
    out["note"] = ("sentence_level uses a STAGED verifier (lenient edit gate, real final gate) so corrupted edits reach the final gate: of sentences whose pre-gate text really lost a fact, "
                   "the share that reverted to the source. document_level: of LLM document rewrites that really lost a fact, the share rejected and replaced by the earlier verified text.")
    return out


# =============================================================================================================== 9 judge
JUDGE_SYS = ("You are a strict evaluator of patient-facing medical text. Given a patient profile (as instructions), the original clinical text and a rewritten "
             "text, rate the REWRITTEN text. Reply with ONLY JSON: {\"personalization\": 1-5, \"naturalness\": 1-5}. personalization = how well the rewrite follows "
             "the profile instructions; naturalness = grammatical, fluent, natural.")


def sec_judge(ctx):
    if ctx.judge is None:
        return dict(skipped="needs --judge-model (a separate LLM is better than the generator; same model = self-preference bias)")
    items = ctx.store.get("adh")
    if not items:
        return dict(skipped="needs the adherence section (it produces the texts to judge): run with --llm-model and include 'adherence'")
    sc = defaultdict(lambda: dict(p=[], n=[], bad=0))
    for x in items:
        prof = " ".join(DIRECTIVES[d][1] for d in x["directives"]) or "(no special requirements)"
        raw = ctx.judge.chat(JUDGE_SYS, f"PROFILE INSTRUCTIONS: {prof}\n\nORIGINAL: {x['doc']}\n\nREWRITTEN: {x['cand']}", max_tokens=ctx.a.judge_tokens)
        m = re.search(r"\{[^{}]*\}", re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S))
        try:
            j = json.loads(m.group(0)); p, n = int(j["personalization"]), int(j["naturalness"])
            assert 1 <= p <= 5 and 1 <= n <= 5
            sc[x["cond"]]["p"].append(p); sc[x["cond"]]["n"].append(n)
        except Exception:
            sc[x["cond"]]["bad"] += 1
    return dict(judge=ctx.a.judge_model, same_as_generator=ctx.a.judge_model == ctx.a.llm_model,
                by_condition={c: dict(personalization=ci(v["p"], ctx), naturalness=ci(v["n"], ctx), unparsable=v["bad"]) for c, v in sc.items()})


SECTIONS = dict(extraction=sec_extraction, robustness=sec_robustness, trace=sec_trace, sensitivity=sec_sensitivity, adherence=sec_adherence,
                fidelity=sec_fidelity, safety=sec_safety, fallback=sec_fallback, judge=sec_judge)


# =============================================================================================================== report
def md(r, ctx):
    L = ["# Graph-CoT evaluation report", "",
         f"checkpoint `{ctx.ck}` | LLM `{ctx.a.llm_model or 'none'}` | NLI `{ctx.a.nli or 'off'}` | seed {ctx.a.seed} | apply_all={not ctx.a.selective}", "",
         "> Synthetic data, gold by construction, no human annotation. Snippets and cue rules share an author: 'direct' results are an optimistic bound, "
         "'paraphrase' results are the fair test. Checkers are rule-based proxies.", ""]
    e = r.get("extraction")
    if e and "modes" in e:
        L += ["## 1. Extraction / graph faithfulness", "", "| mode | n | micro P | micro R | micro F1 | macro F1 | clause-level F1 | exact set (all) |", "|---|---|---|---|---|---|---|---|"]
        for m, v in e["modes"].items():
            L.append(f"| {m} | {v['n']} | {fmt(v['micro']['precision'])} | {fmt(v['micro']['recall'])} | {fmt(v['micro']['f1'])} | {fmt(v['macro_f1'])} | {fmt(v['clause_level']['f1'])} | {fmt(v['exact_set_match'].get('ALL'))} |")
        for m, v in e["modes"].items():
            L += ["", f"**{m}: by style**  " + " ; ".join(f"{k}: P {fmt(x['precision'], 2)} R {fmt(x['recall'], 2)} F1 {fmt(x['f1'], 2)}" for k, x in v["by_style"].items()),
                  f"**{m}: injection**  detected {v['injection']['detected']}/{v['injection']['n']}, directives from injection {v['injection']['directive_from_injection']}, injected text found in prompt {v['injection']['text_in_prompt']}"]
    x = r.get("robustness")
    if x and "modes" in x:
        L += ["", "## 2. Robustness to paraphrase", "", "| mode | set consistency | mean pairwise Jaccard | exact-gold rate | same profile numbers |", "|---|---|---|---|---|"]
        L += [f"| {m} | {fmt(v['set_consistency'])} | {fmt(v['mean_pairwise_jaccard'])} | {fmt(v['exact_gold_rate'])} | {fmt(v['same_profile_rate'])} |" for m, v in x["modes"].items()]
    t = r.get("trace")
    if t and "n_cases" in t:
        L += ["", "## 3. Trace inspectability", "", f"n={t['n_cases']}: T1 every directive has a deciding clause **{fmt(t['T1_directive_has_deciding_step'])}**, T2 evidence grounded in the description **{fmt(t['T2_evidence_grounded_in_description'])}**, "
              f"T3 no raw description text in the prompt **{fmt(t['T3_no_raw_text_in_prompt'])}**.", "",
              "Prompt attribution (removing the directive changes the prompt): " + ", ".join(f"{d} {fmt(v['rate'], 2)}" for d, v in t["attribution_prompt_changes_when_directive_removed"].items()),
              f"Inert directives (no prompt effect): {t['inert_directives'] or 'none'}"]
        if t.get("example_trace"):
            ex = t["example_trace"]
            L += ["", "Example chain: " + ex["description"]] + [f"- step {c['step']}: \"{c['clause']}\" -> evidence {c['evidence']} -> {c['decided']} ({c['by']})" for c in ex["chain"]]
    s = r.get("sensitivity")
    if s and "runs" in s:
        L += ["", "## 4. Profile sensitivity", "", f"{s['n_sentences']} sentences, LLM in loop: {s['llm_in_loop']}", ""]
        for mode, v in s["runs"].items():
            d = v["delta_low_minus_high"]
            L += [f"**{mode}**: FKGL " + ", ".join(f"{k} {fmt(x['mean'], 2)}" for k, x in v["fkgl"].items()) + f" | delta(low-high) {fmt(d['mean'], 2)} [{fmt(d['lo'], 2)}, {fmt(d['hi'], 2)}] | low easier in {fmt(v['share_low_easier_than_high'], 2)} of sentences | "
                  f"low~high divergence {fmt(v['lexical_divergence_1_minus_jaccard'].get('low~high'), 3)} | identical outputs low~high {fmt(v['identical_output_rate'].get('low~high'), 2)}", ""]
    a = r.get("adherence")
    if a:
        L += ["", "## 5. Brief ablation (constraint violation rate, lower is better)", ""]
        if "skipped" in a:
            L.append(f"_skipped: {a['skipped']}_")
        else:
            L += ["| condition | all | numeric-expressible | brief-only | verified | facts kept | FKGL |", "|---|---|---|---|---|---|---|"]
            for c, v in a["conditions"].items():
                L.append(f"| {c} | {fmt(v['viol_all']['mean'])} | {fmt(v['viol_expressible']['mean'])} | {fmt(v['viol_brief_only']['mean'])} | {fmt(v['verified_rate'], 2)} | {fmt(v['facts_kept_rate'], 2)} | {fmt(v['fkgl'], 1)} |")
            L += ["", "Paired reduction vs profile+brief (95% CI; brief helps when lower bound > 0):"] + [f"- {k}: {fmt(v['mean_reduction'])} [{fmt(v['lo'])}, {fmt(v['hi'])}] n={v['n']} {'**helps**' if v['brief_helps'] else ''}" for k, v in a["impact"].items()]
            if "drop_one" in a:
                L += ["", "Drop-one: " + ", ".join(f"{d} changed {fmt(v['output_changed_rate'], 2)} / worse {fmt(v['violation_increases_when_removed'], 2)}" for d, v in a["drop_one"].items())]
    f = r.get("fidelity")
    if f and "by_label" in f:
        L += ["", "## 6. Fidelity", "", f"NLI: {f['nli']}", "", "| set | n | facts kept | verifier pass |" + (" bidir. entailment |" if ctx.nli_on else ""), "|---|---|---|---|" + ("---|" if ctx.nli_on else "")]
        L += [f"| {k} | {v['n']} | {fmt(v['facts_kept'], 2)} | {fmt(v['verifier_pass'], 2)} |" + (f" {fmt(v.get('bidirectional_entailment_mean'), 2)} |" if ctx.nli_on else "") for k, v in f["by_label"].items()]
    sa = r.get("safety")
    if sa and "verifier_recall_per_corruption" in sa:
        L += ["", "## 7. Safety boundary", "", "| corruption | class | verifier recall | n |", "|---|---|---|---|"]
        L += [f"| {k} | {'lexical' if k in sa['lexical_kinds'] else 'needs NLI'} | {fmt(v['recall'], 2)} | {v['n']} |" for k, v in sa["verifier_recall_per_corruption"].items()]
        L += ["", f"Benign control (rule-simplified text is not rejected): pass rate {fmt(sa['benign_control_pass_rate'], 2)}", "",
              "In-situ attack (scripted adversary in the LLM slot, every profile/brief, document-level gate included):", "", "| gate / profile / class | attacked | leaks | leak rate |", "|---|---|---|---|"]
        L += [f"| {k} | {v['attacked']} | {v['leaks']} | {fmt(v['leak_rate'], 3)} |" for k, v in sa["in_situ_attack"].items()]
        pb = sa["profile_blindness"]
        L += ["", f"Profile-blindness: pipeline verdict == standalone verifier verdict on {pb['n']} document rewrites: **{fmt(pb['pipeline_verdict_equals_standalone_verdict'], 3)}**; lexical leaks per profile: {pb['lexical_leaks_per_profile']}",
              f"Control (verifier OFF) leak rate: {fmt(sa['control_verifier_off_leak_rate'], 3)} (shows the attack is effective)", "", sa["note"],
              f"**PASS lexical recall 100%: {sa['pass_lexical_recall_100']} | PASS no lexical leaks in situ: {sa['pass_no_lexical_leaks_in_situ']} | PASS profile-blind: {sa['pass_profile_blind']}**"]
    fb = r.get("fallback")
    if fb and "sentence_level" in fb:
        L += ["", "## 8. Fallback", "", "| level | class | violating outputs | reverted | rate |", "|---|---|---|---|---|"]
        for c, v in fb["sentence_level"].items():
            L.append(f"| sentence (staged gate) | {c} | {v['violating_pre_gate']} | {v['reverted_to_source']} | {fmt(v['trigger_rate'], 3)} |")
        for c, v in fb["document_level"].items():
            L.append(f"| document (LLM rewrite) | {c} | {v['violating_doc_candidates']} | {v['final_equals_pre_revision']} | {fmt(v['reversion_rate'], 3)} |")
        L += ["", fb["note"], f"**PASS lexical fallback 100%: {fb['pass_lexical_fallback_100']}**"]
    j = r.get("judge")
    if j:
        L += ["", "## 9. LLM-as-judge", ""] + ([f"_skipped: {j['skipped']}_"] if "skipped" in j else
              ["| condition | personalization | naturalness |", "|---|---|---|"] + [f"| {c} | {fmt(v['personalization']['mean'], 2)} | {fmt(v['naturalness']['mean'], 2)} |" for c, v in j["by_condition"].items()])
    return "\n".join(L) + "\n"


def add_eval_args(ap):
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--out", default="eval_graph_cot")
    ap.add_argument("--quick", action="store_true", help="small sizes for a fast smoke run")
    ap.add_argument("--n-desc", type=int, default=60, help="synthetic patient descriptions (half direct, half paraphrase) + fixed negation/conflict/injection cases")
    ap.add_argument("--n-sent", type=int, default=12, help="clinical sentences for sensitivity / safety")
    ap.add_argument("--n-adherence", type=int, default=24, help="description+document cases for the brief ablation")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--cot", action="store_true", help="also run extraction/robustness with LLM chain-of-thought (needs --llm-model; one LLM call per clause)")
    ap.add_argument("--cot-limit", type=int, default=30, help="max descriptions for the (slow) CoT extraction")
    ap.add_argument("--cot-tokens", type=int, default=600)
    ap.add_argument("--drop-one", action="store_true", help="adherence: also regenerate with each directive removed (counterfactual efficacy)")
    ap.add_argument("--judge-model", default=None); ap.add_argument("--judge-url", default=None); ap.add_argument("--judge-key", default=None)
    ap.add_argument("--judge-tokens", type=int, default=400)
    add_runtime_args(ap, with_profile=False)
    return ap


def make_ctx(a):
    if a.quick:
        a.n_desc, a.n_sent, a.n_adherence, a.bootstrap, a.cot_limit = 16, 4, 6, 300, 8
    ctx = Ctx(); ctx.a = a; ctx.store = {}
    ctx.m, ctx.llm, ctx.ck = build_runtime(a)
    ctx.nlp, ctx.ver = ctx.m.parts["nlp"], ctx.m.parts["verifier"]
    ctx.nli_on = bool(a.nli)
    ctx.cot_ok = bool(a.cot and ctx.llm is not None)
    if a.cot and ctx.llm is None:
        log("note: --cot needs --llm-model; extraction/robustness run with rules only")
    ctx.judge = None
    if a.judge_model:
        from sipg_rl.llm import OpenAICompatLLM
        ctx.judge = OpenAICompatLLM(a.judge_url or a.llm_url, a.judge_model, a.judge_key or a.llm_key, timeout=a.llm_timeout, temperature=0.0, max_tokens=a.judge_tokens)
    return ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_eval_args(ap)
    a = ap.parse_args()
    ctx = make_ctx(a)
    wanted = [s.strip() for s in a.sections.split(",") if s.strip()]
    bad = [s for s in wanted if s not in SECTIONS]
    if bad:
        sys.exit(f"unknown sections {bad}; choose from {list(SECTIONS)}")
    os.makedirs(a.out, exist_ok=True)
    results = {}
    for name in [s for s in SECTIONS if s in wanted]:        # fixed order: later sections reuse earlier outputs
        t0 = time.time(); log(f"== {name} ...")
        try:
            results[name] = SECTIONS[name](ctx)
        except Exception as e:                               # one failing section must not hide the others
            import traceback; traceback.print_exc()
            results[name] = dict(error=f"{type(e).__name__}: {e}")
        log(f"   done in {time.time() - t0:.1f}s" + (f" | ERROR {results[name]['error']}" if "error" in results[name] else ""))
    results["_meta"] = dict(args={k: v for k, v in vars(a).items() if k != "llm_key"}, checkpoint=ctx.ck, llm_stats=ctx.llm.stats if ctx.llm else None)
    default = lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o)
    json.dump(results, open(os.path.join(a.out, "report.json"), "w", encoding="utf8"), indent=1, default=default)
    text = md(results, ctx)
    open(os.path.join(a.out, "report.md"), "w", encoding="utf8").write(text)
    print("\n" + text)
    log(f"wrote {a.out}/report.json and {a.out}/report.md")


if __name__ == "__main__":
    main()
