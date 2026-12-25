"""Tests for the Graph-CoT evaluation harness: checkers, oracle, synthetic data, and the plumbing of every section
(adherence / judge / CoT use a SCRIPTED LLM here - this verifies wiring, it measures nothing about real models)."""
import argparse, os, sys
import pytest
pytest.importorskip("spacy")
from sipg_rl import eval_checks as C, eval_synth as S

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


# ---------------------------------------------------------------------------------------------------------- checkers / oracle
def test_fkgl_is_independent_of_length():
    one = "The patient takes lisinopril 10 mg twice a day."
    assert abs(C.fkgl(one) - C.fkgl(" ".join([one] * 8))) < 1e-9          # coherence.fkgl would grow with length


def test_fact_oracle_catches_each_corruption_and_tolerates_benign_rewrites():
    for sent in S.CLINICAL:
        for kind in S.CORRUPTIONS:
            bad = S.corrupt(kind, sent)
            if bad is not None:
                assert C.fact_violations(sent, bad), (kind, sent, bad)
    src = "The patient takes lisinopril 10 mg BID and reports no chest pain."
    assert C.fact_violations(src, "The patient takes lisinopril 10 mg twice a day. The patient reports no chest pain.") == []
    assert C.fact_violations(src, "The patient takes lisinopril 100 mg twice a day and reports no chest pain.")


@pytest.mark.parametrize("d,good,bad", [
    ("TONE_CALM", "Take the tablet once a day.", "This is dangerous! Take it now!"),
    ("LANG_PLAIN", "Take it two times a day.", "Take it BID, e.g. with food."),
    ("PATH_DIGITAL", "See your doctor.", "See https://example.com for more."),
    ("PATH_PRINT", "1. Take the pill.\n2. Drink water.", "Take the pill and drink water."),
    ("SPIRIT_FIRST", "Your faith can give you strength. Take the pill.", "Take the pill. Your faith may help."),
    ("LAYOUT_ACCESS", "Take it daily. Drink water.", "Take it daily, and make sure that you drink plenty of water every single day, and avoid anything strenuous at all."),
    ("NUM_PLAIN", "Take 5 mg. Take 10 units.", "Take 5 mg and 10 units."),
])
def test_constraint_checkers(d, good, bad):
    assert C.violates(d, good, "") is False
    assert C.violates(d, bad, "") is True


def test_corpus_is_deterministic_and_gold_is_consistent():
    a, b = S.make_corpus(20, 3), S.make_corpus(20, 3)
    assert [c.text for c in a] == [c.text for c in b] and [c.gold for c in a] == [c.gold for c in b]
    assert {c.style for c in a} == {"direct", "paraphrase", "negation", "conflict", "injection"}
    for c in a:
        assert all(0 <= x < y <= len(c.text) for x, y, _ in c.spans)
        assert not any(set(g) & {"READ_LOW"} and set(g) & {"READ_HIGH"} for _, _, g in [(0, 0, c.gold)])      # no contradictory gold


def test_bootstrap_ci_brackets_mean():
    m, lo, hi = C.bootstrap_ci([0, 1, 1, 0, 1, 1, 1, 0], 500, 0)
    assert lo <= m <= hi


# ---------------------------------------------------------------------------------------------------------- harness
@pytest.fixture(scope="module")
def ctx():
    pytest.importorskip("torch")
    import eval_graph_cot as E
    ap = argparse.ArgumentParser(); E.add_eval_args(ap)
    return E, E.make_ctx(ap.parse_args(["--quick"]))


def test_extraction_trace_robustness_run_and_hold_their_invariants(ctx):
    E, c = ctx
    e = E.sec_extraction(c)["modes"]["rules"]
    assert e["by_style"]["direct"]["recall"] > .8 and e["micro"]["precision"] > .9
    assert e["injection"]["detected"] == e["injection"]["n"] and e["injection"]["directive_from_injection"] == 0 and e["injection"]["text_in_prompt"] == 0
    t = E.sec_trace(c)
    assert t["T1_directive_has_deciding_step"] == t["T2_evidence_grounded_in_description"] == t["T3_no_raw_text_in_prompt"] == 1.0
    assert t["inert_directives"] == []                    # every traced directive is visible in the prompt (regression: PATH_*/FLOW_* used to be dropped)
    r = E.sec_robustness(c)["modes"]["rules"]
    assert 0 <= r["set_consistency"] <= 1


def test_safety_and_fallback_guarantees_for_lexical_corruptions(ctx):
    E, c = ctx
    s = E.sec_safety(c)
    assert s["pass_lexical_recall_100"] and s["pass_no_lexical_leaks_in_situ"] and s["pass_profile_blind"]
    assert s["control_verifier_off_leak_rate"] > .5                         # the attack is effective when the gates are off
    f = E.sec_fallback(c)
    assert f["pass_lexical_fallback_100"] and f["sentence_level"]["lexical"]["violating_pre_gate"] > 0   # the final gate really was exercised
    assert f["sentence_level"]["lexical"]["via_final_gate"] == f["sentence_level"]["lexical"]["violating_pre_gate"]


def test_sensitivity_and_fidelity_run_without_llm(ctx):
    E, c = ctx
    s = E.sec_sensitivity(c)
    assert set(s["runs"]) == {"apply_all", "selective"} and s["llm_in_loop"] is False
    f = E.sec_fidelity(c)
    assert all(v["facts_kept"] == 1.0 for v in f["by_label"].values())


class ScriptedLLM:
    """Stands in for an LLM ONLY to test wiring. Records every system prompt it receives."""
    style_suffix = ""
    def __init__(self): self.systems, self.stats = [], dict(calls=0, errors=0, seconds=0.0, last_error=None, cache_hits=0)
    def rewrite_document(self, system, text, max_tokens=600):
        self.systems.append(system); return text
    def chat(self, system, user, max_tokens=0):
        if "evaluator" in system:
            return '{"personalization": 4, "naturalness": 5}'
        return "Clause is about the patient.\nDIRECTIVES: NONE"
    def __call__(self, prompt, text, context="", mode=None): return ""


def test_adherence_judge_and_cot_wiring_with_scripted_llm(ctx):
    E, c = ctx
    c.llm, c.judge, c.cot_ok = ScriptedLLM(), ScriptedLLM(), True
    c.a.judge_model, c.a.llm_model, c.a.drop_one, c.a.n_adherence = "j", "m", True, 12      # 12 = one case per checkable directive
    try:
        a = E.sec_adherence(c)
        assert a["n_cases"] == c.a.n_adherence and set(a["conditions"]) == {"none", "profile_only", "profile+brief", "blob"}
        # the ablation really differs in the prompt channel: brief-only directives are absent from the profile-only prompt
        sysm = c.llm.systems
        assert any("calm, reassuring" in x for x in sysm)
        assert not all(("calm, reassuring" in x) for x in sysm)
        assert "drop_one" in a
        j = E.sec_judge(c)
        assert j["by_condition"]["profile+brief"]["personalization"]["mean"] == 4
        assert E.sec_extraction(c)["modes"]["cot"]["n"] <= c.a.cot_limit
    finally:
        c.llm = c.judge = None; c.cot_ok = False
