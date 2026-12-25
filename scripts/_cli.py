"""One place that turns command-line flags into the real objects, so no script silently drops an option.

Usage in a script (ORDER MATTERS: `preparse_env()` must run before the first `import sipg_rl...`, because the critical-term
list and the glossary are read from environment variables at import time):

    from _cli import preparse_env; preparse_env()
    from _cli import add_runtime_args, build_runtime, build_profile_inputs
"""
import argparse, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
CKPT_CANDIDATES = ("sipg_policy_v3.pt", "sipg_policy_bonus.pt", "sipg_policy.pt")


def preparse_env(argv=None):
    """--critical-terms FILE / --glossary FILE -> SIPG_CRITICAL_TERMS / SIPG_GLOSSARY (read by sipg_rl at import)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--critical-terms"); p.add_argument("--glossary")
    a, _ = p.parse_known_args(argv)
    for flag, var in ((a.critical_terms, "SIPG_CRITICAL_TERMS"), (a.glossary, "SIPG_GLOSSARY")):
        if flag:
            if not os.path.exists(flag):
                sys.exit(f"error: {flag} not found")
            os.environ[var] = os.path.abspath(flag)


def add_runtime_args(ap, with_profile=True):
    g = ap.add_argument_group("LLM backend (OpenAI-compatible; Ollama by default)")
    g.add_argument("--llm-model", default=None, help="e.g. deepseek-r1:latest. Enables the hybrid realizer (rules first, constrained LLM fallback)")
    g.add_argument("--llm-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    g.add_argument("--llm-key", default=os.environ.get("LLM_API_KEY"), help="hosted APIs only (text leaves your machine - never use with real patient data)")
    g.add_argument("--llm-timeout", type=float, default=90.0)
    g.add_argument("--llm-temperature", type=float, default=0.0)
    g.add_argument("--llm-max-tokens", type=int, default=80, help="span rewrites. Reasoning models (deepseek-r1) may need more")
    g.add_argument("--llm-cache", default=None, help="JSONL cache file: reproducible, cheap re-runs")
    g = ap.add_argument_group("hybrid realizer limits (only with --llm-model)")
    g.add_argument("--no-lexical-llm", action="store_true", help="LLM may not do lexical swaps (rules only for terms)")
    g.add_argument("--no-structural-llm", action="store_true", help="LLM may not split clauses (rules only for structure)")
    g.add_argument("--max-span-words", type=int, default=4, help="longest LLM lexical replacement, in words")
    g.add_argument("--max-growth", type=int, default=3, help="extra words an LLM edit may add")
    g.add_argument("--min-keep", type=float, default=0.7, help="share of original content words an LLM clause split must keep")
    g = ap.add_argument_group("fidelity verifier (safety)")
    g.add_argument("--nli", default=None, help="HF NLI model, e.g. microsoft/deberta-large-mnli (needs transformers). Off by default")
    g.add_argument("--nli-scope", choices=["all", "critical"], default="all")
    g.add_argument("--nli-mode", choices=["forward", "bidirectional"], default="bidirectional")
    g.add_argument("--nli-threshold", type=float, default=0.5)
    g.add_argument("--no-verifier", action="store_true", help="ABLATION ONLY: accepts every edit. Never use on real text")
    g.add_argument("--critical-terms", default=None, help="file, one drug/critical term per line (adds to the built-in list)")
    g.add_argument("--glossary", default=None, help="JSON file of extra glossary entries")
    g = ap.add_argument_group("policy / traversal of the CLINICAL sentence graph")
    g.add_argument("--ckpt", default=None, help=f"policy checkpoint (default: first existing of {', '.join(CKPT_CANDIDATES)} in the repo root)")
    g.add_argument("--traversal", choices=["learned", "greedy", "random", "invoke_all"], default="learned")
    g.add_argument("--selective", action="store_true", help="let the policy skip operations (default: apply ALL operations)")
    g.add_argument("--sweep", action="store_true", help="after the policy stops, also try term nodes it skipped")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--target-grade", type=float, default=7.0, help="target FKGL of the base suitability scorer")
    g.add_argument("--reward", choices=["s_only", "v1", "v2"], default="s_only")
    g.add_argument("--gamma", type=float, default=None, help="edit cost (EnvConfig.gamma)")
    g.add_argument("--move-cost", type=float, default=None)
    g.add_argument("--reject-penalty", type=float, default=None)
    g.add_argument("--max-steps-factor", type=int, default=None)
    if with_profile:
        add_profile_args(ap)
    return ap


def add_profile_args(ap):
    g = ap.add_argument_group("patient profile")
    g.add_argument("--profile", default=None, help="preset (balanced, low_literacy, specialized_digital, specialized_functional, transitional, spiritual_first), "
                                                   ".json file, or inline JSON (all PatientProfile fields incl. notes)")
    g.add_argument("--profile-text", default=None, help="free-text description of the patient")
    g.add_argument("--profile-file", default=None, help="file containing the free-text description")
    g.add_argument("--profile-mode", choices=["graph-rules", "graph-cot", "blob"], default="graph-rules",
                   help="how the description reaches generation. graph-rules: split into clauses, graph, deterministic traversal. "
                        "graph-cot: same graph, LLM chain-of-thought at every node (needs --llm-model). "
                        "blob: legacy behaviour, the whole text pasted into the prompt as notes")
    g.add_argument("--cot-tokens", type=int, default=600, help="max tokens per CoT step (reasoning models need room for their <think> block)")
    g.add_argument("--show-profile-graph", action="store_true", help="print the clause graph and the traversal trace")
    g.add_argument("--revise", action=argparse.BooleanOptionalAction, default=None,
                   help="one document-level LLM revision under the profile (default: on when --llm-model is set)")


def resolve_ckpt(a):
    if a.ckpt:
        if not os.path.exists(a.ckpt):
            sys.exit(f"error: checkpoint {a.ckpt} not found")
        return a.ckpt
    return next((os.path.join(ROOT, c) for c in CKPT_CANDIDATES if os.path.exists(os.path.join(ROOT, c))), None)


def build_runtime(a):
    """-> (SIPGRL, llm|None, checkpoint|None). Every flag above lands in the object that uses it."""
    from sipg_rl.pipeline import SIPGRL, default_parts
    from sipg_rl.env import EnvConfig
    from sipg_rl.verifier import FidelityVerifier, HFNLI
    cfgkw = {k: v for k, v in dict(gamma=a.gamma, move_cost=a.move_cost, reject_penalty=a.reject_penalty,
                                   max_steps_factor=a.max_steps_factor).items() if v is not None}
    cfg = EnvConfig(reward_version=a.reward, target_grade=a.target_grade, **cfgkw)
    llm, realizer = None, None
    if a.llm_model:
        from sipg_rl.llm import OpenAICompatLLM
        from sipg_rl.realize import HybridRealizer, RuleRealizer
        llm = OpenAICompatLLM(a.llm_url, a.llm_model, a.llm_key, timeout=a.llm_timeout, temperature=a.llm_temperature,
                              max_tokens=a.llm_max_tokens, cache_path=a.llm_cache)
        health = llm.health()
        if not health["reachable"] or health["model_available"] is False or health.get("chat_available") is False:
            print(f"WARNING: LLM disabled because its chat endpoint is unavailable: {health}", file=sys.stderr)
            llm = None
        else:
            realizer = HybridRealizer(llm, RuleRealizer(), lexical_llm=not a.no_lexical_llm, structural_llm=not a.no_structural_llm,
                                      max_span_words=a.max_span_words, max_growth=a.max_growth, min_keep=a.min_keep)
    parts = default_parts(target_grade=a.target_grade, cfg=cfg, realizer=realizer)
    parts["verifier"] = FidelityVerifier(nli=HFNLI(a.nli) if a.nli else None, nli_threshold=a.nli_threshold, nli_scope=a.nli_scope,
                                         nli_mode=a.nli_mode, enabled=not a.no_verifier)
    if a.no_verifier:
        print("WARNING: --no-verifier: nothing protects numbers, doses, negations or drug names. Ablation only.", file=sys.stderr)
    ck = resolve_ckpt(a)
    if not ck:
        print("WARNING: no policy checkpoint found - the policy is untrained (fine with apply-all, wrong for --selective).", file=sys.stderr)
    m = SIPGRL(parts, checkpoint=ck, sweep=a.sweep, traversal=a.traversal, seed=a.seed)
    return m, llm, ck


def build_profile_inputs(a, m, llm):
    """-> (profile | None, brief | None). Validates flag combinations loudly instead of silently ignoring one of them."""
    from sipg_rl.patient_profile import load_profile
    from sipg_rl.profile_graph import build_brief
    desc = a.profile_text
    if a.profile_file:
        desc = open(a.profile_file, encoding="utf8").read()
    if desc and a.profile:
        sys.exit("error: give either --profile (structured) or --profile-text/--profile-file (description), not both")
    if not desc:
        return load_profile(a.profile), None
    if a.profile_mode == "blob":                      # legacy: whole description pasted into the prompt as notes
        from sipg_rl.patient_profile import PatientProfile
        return PatientProfile(notes=desc, name="blob"), None
    if a.profile_mode == "graph-cot" and llm is None:
        sys.exit("error: --profile-mode graph-cot needs --llm-model (no silent fallback to rules)")
    brief = build_brief(desc, mode="cot" if a.profile_mode == "graph-cot" else "rules", llm=llm, nlp=m.parts["nlp"],
                        cot_tokens=a.cot_tokens)
    return None, brief
