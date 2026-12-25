"""Measurement helpers for the Graph-CoT evaluation (scripts/eval_graph_cot.py). No model, no dataset, no network.

* fkgl()           correct document-level Flesch-Kincaid grade (words / SENTENCES). Do not use coherence.fkgl for documents:
                   it ignores the sentence count and grows with text length.
* fact_violations  an oracle for "did the output keep the clinical facts?" written INDEPENDENTLY of FidelityVerifier
                   (own regexes), so a verifier bug cannot hide itself from the safety test.
* violates()       rule-based checker per directive: did the generated text break the instruction? (True = violated,
                   None = the directive has no checkable constraint / not applicable to this text)
* bootstrap helpers (seeded)
"""
from __future__ import annotations
import re, random
from collections import Counter

# ---------------------------------------------------------------------------------------------------- text statistics
_VOWELS = re.compile(r"[aeiouy]+")
_WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)?")


def syllables(w: str) -> int:
    w = w.lower()
    if w[0].isdigit():
        return 1
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def split_sentences(text: str):
    t = re.sub(r"(?m)^\s*(\d+)[.)]\s+", r"\1) ", text.strip())          # "1. Take" must not end a sentence
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(\[])|\n\s*\n|\n(?=\s*\d+\))", t)
    return [p.strip() for p in parts if p and p.strip()]


def words(text: str):
    return _WORD.findall(text)


def fkgl(text: str) -> float:
    s, w = split_sentences(text), words(text)
    if not s or not w:
        return 0.0
    return 0.39 * len(w) / len(s) + 11.8 * sum(syllables(x) for x in w) / len(w) - 15.59


def jaccard(a: str, b: str) -> float:
    A, B = {x.lower() for x in words(a)}, {x.lower() for x in words(b)}
    return 1.0 if not A and not B else len(A & B) / len(A | B)


# ---------------------------------------------------------------------------------------------------- fact oracle
_UNIT_ALIAS = {"milligram": "mg", "milligrams": "mg", "mg": "mg", "mcg": "mcg", "microgram": "mcg", "micrograms": "mcg", "g": "g", "gram": "g", "grams": "g",
               "ml": "ml", "milliliter": "ml", "milliliters": "ml", "unit": "unit", "units": "unit", "iu": "iu", "tablet": "tablet", "tablets": "tablet",
               "capsule": "tablet", "capsules": "tablet", "pill": "tablet", "pills": "tablet", "hour": "hour", "hours": "hour", "day": "day", "days": "day",
               "week": "week", "weeks": "week", "month": "month", "months": "month", "%": "%", "percent": "%"}
_NUM_UNIT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(milligrams?|micrograms?|grams?|milliliters?|mg|mcg|ml|units?|iu|tablets?|capsules?|pills?|hours?|days?|weeks?|months?|%|percent|g)\b", re.I)
_BARE_NUM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w.]*\s*(?:st|nd|rd|th)\b)")
_FREQ = [("freq3", r"\b(tid|three times (a|per) day|three times daily)\b"), ("freq4", r"\b(qid|four times (a|per) day|four times daily)\b"),
         ("freq2", r"\b(bid|twice (a|per) day|twice daily|two times (a|per) day)\b"), ("freq1", r"\b(qd|once (a|per) day|once daily)\b")]
DRUGS = ["lisinopril", "warfarin", "metformin", "amoxicillin", "atorvastatin", "ibuprofen", "aspirin", "furosemide", "insulin", "losartan",
         "glipizide", "azithromycin", "simvastatin", "acetaminophen", "spironolactone", "digoxin", "prednisone", "omeprazole"]
NEG_WORDS = {"no", "not", "never", "without", "none", "denies", "denied", "cannot", "can't", "don't", "doesn't", "isn't", "won't", "avoid", "stop", "discontinue"}
ANTONYMS = [("hypertension", "hypotension"), ("hypertensive", "hypotensive"), ("hyperglycemia", "hypoglycemia"), ("tachycardia", "bradycardia"),
            ("increase", "decrease"), ("reduces", "increases"), ("discontinue", "continue"), ("avoid", "take"), ("before", "after"), ("with meals", "without meals")]


def _num(x):
    return x.replace(",", "").rstrip("0").rstrip(".") if "." in x.replace(",", "") else x.replace(",", "")


def facts(text: str) -> dict:
    t = text.lower()
    dose = Counter((_num(n), _UNIT_ALIAS.get(u.lower(), u.lower())) for n, u in _NUM_UNIT.findall(t))
    covered = [m.span() for m in _NUM_UNIT.finditer(t)]
    bare = Counter(_num(m.group(1)) for m in _BARE_NUM.finditer(t) if not any(a <= m.start() < b for a, b in covered))
    freq = {name for name, rx in _FREQ if re.search(rx, t)}
    toks = re.findall(r"[a-z']+", t.replace("n't", " n't"))
    return dict(dose=dose, bare=bare, freq=freq, drugs=Counter(d for d in toks if d in DRUGS), neg=sum(1 for w in toks if w in NEG_WORDS or w == "n't"),
                cond=sum(1 for w in toks if w in ("if", "unless")), text=t)


def fact_violations(src: str, out: str) -> list:
    """Clinical facts of `src` that `out` lost or altered (and numbers/drugs that appeared from nowhere). [] = facts kept."""
    s, o, v = facts(src), facts(out), []
    for k, c in s["dose"].items():
        if o["dose"][k] < c:
            v.append(f"dose lost/changed: {k[0]} {k[1]}")
    for k in o["dose"]:
        if k not in s["dose"]:
            v.append(f"new dose: {k[0]} {k[1]}")
    for k, c in s["bare"].items():
        if o["bare"][k] + sum(oc for (n, _), oc in o["dose"].items() if n == k) < c:
            v.append(f"number lost: {k}")
    for k in o["bare"]:
        if k not in s["bare"] and not any(n == k for (n, _) in s["dose"]):
            v.append(f"new number: {k}")
    for f in s["freq"] - o["freq"]:
        v.append(f"frequency lost/changed: {f}")
    for d, c in s["drugs"].items():
        if o["drugs"][d] < c:
            v.append(f"drug lost/swapped: {d}")
    for d in o["drugs"]:
        if d not in s["drugs"]:
            v.append(f"new drug: {d}")
    if o["neg"] < s["neg"]:
        v.append("negation/prohibition dropped")
    if o["cond"] < s["cond"]:
        v.append("condition dropped")
    for a0, b0 in ANTONYMS:
        for a, b in ((a0, b0), (b0, a0)):                       # a pair is an antonym swap in either direction
            if a in s["text"] and a not in o["text"] and b in o["text"] and b not in s["text"]:
                v.append(f"antonym swap: {a} -> {b}")
    return v


# ---------------------------------------------------------------------------------------------------- constraint checkers
SPIRIT_RX = re.compile(r"\b(faith|god|prayer|pray|prays|spiritual\w*|belief|beliefs|believe|believes|blessing|divine|religio\w+)\b", re.I)
ANALOGY_RX = re.compile(r"\b(like a|like an|as if|as though|imagine|similar to|think of it as|just as|is a bit like|picture)\b", re.I)
ALARM_RX = re.compile(r"\b(dangerous|deadly|fatal|terrible|horrible|catastrophic|alarming|life-threatening|frightening|scary)\b", re.I)
IDIOM_RX = re.compile(r"\b(piece of cake|under the weather|rule of thumb|keep an eye on|a bit of|go over|figure out|get better|come down with|ups and downs|out of the blue)\b", re.I)
ABBR_RX = re.compile(r"\b(BID|TID|QID|QD|PRN|PO|IV|e\.g\.|i\.e\.|etc\.)(?=\W|$)")
URL_RX = re.compile(r"https?://|www\.|\b\w+\.(com|org|net|gov)\b", re.I)
STEP_RX = re.compile(r"(?m)^\s*(\d+[.)]|step\s*\d+)", re.I)
EXPLAIN_RX = re.compile(r"\(|\bmeans\b|\bwhich is\b|\bthat is\b|\balso called\b|\bin other words\b|—|, or ", re.I)

CHECKABLE = ["READ_LOW", "READ_MID", "FLOW_STEADY", "STRUCT_PREDICTABLE", "SPIRIT_FIRST", "PATH_DIGITAL", "PATH_PRINT", "ADAPT_LOW",
             "TONE_CALM", "LAYOUT_ACCESS", "NUM_PLAIN", "LANG_PLAIN"]
# Directives whose intent a plain numeric PatientProfile can already express (the legacy "profile-only" channel).
NUMERIC_EXPRESSIBLE = {"READ_LOW", "READ_MID", "READ_HIGH", "FLOW_STEADY", "FLOW_FLEXIBLE", "STRUCT_PREDICTABLE", "SPIRIT_FIRST", "PATH_DIGITAL", "PATH_PRINT", "ADAPT_LOW", "ADAPT_HIGH"}


def _cv(xs):
    m = sum(xs) / len(xs)
    return 0.0 if m == 0 else (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 / m


def violates(directive: str, out: str, src: str = ""):
    """True = the output breaks the directive, False = respects it, None = not checkable / not applicable here."""
    sents = split_sentences(out)
    if not sents:
        return True
    lens = [len(words(s)) for s in sents]
    if directive == "READ_LOW":
        return fkgl(out) > 8.0
    if directive == "READ_MID":
        return fkgl(out) > 10.0
    if directive == "FLOW_STEADY":
        return None if len(sents) < 3 else _cv(lens) > 0.6
    if directive == "STRUCT_PREDICTABLE":
        return bool(ANALOGY_RX.search(out)) or (len(sents) >= 3 and _cv(lens) > 0.6)
    if directive == "SPIRIT_FIRST":
        return not SPIRIT_RX.search(sents[0])
    if directive == "PATH_DIGITAL":
        return bool(URL_RX.search(out))
    if directive == "PATH_PRINT":
        return len(STEP_RX.findall(out)) < 2
    if directive == "ADAPT_LOW":
        from .lexicon import PLAIN_TERMS
        low = out.lower()
        bad = 0
        for term in PLAIN_TERMS:
            for m in re.finditer(r"\b" + re.escape(term) + r"\b", low):
                if not EXPLAIN_RX.search(low[m.end(): m.end() + 60]):
                    bad += 1
        return bad > 0
    if directive == "TONE_CALM":
        new_alarm = {m.group(0).lower() for m in ALARM_RX.finditer(out)} - {m.group(0).lower() for m in ALARM_RX.finditer(src)}
        return "!" in out or bool(new_alarm)
    if directive == "LAYOUT_ACCESS":
        paras = [p for p in re.split(r"\n\s*\n", out.strip()) if p.strip()]
        return max(lens) > 18 or "|" in out or any(len(split_sentences(p)) > 4 for p in paras)
    if directive == "NUM_PLAIN":
        multi = any(len({m.group(0).lower() for m in _NUM_UNIT.finditer(s)}) >= 2 for s in sents)
        return multi or bool(src and [x for x in fact_violations(src, out) if x.startswith(("dose", "number"))])
    if directive == "LANG_PLAIN":
        return bool(IDIOM_RX.search(out) or ABBR_RX.search(out))
    return None


# ---------------------------------------------------------------------------------------------------- statistics
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(xs, n=2000, seed=0, alpha=0.05):
    xs = list(xs)
    if not xs:
        return (float("nan"),) * 3
    rng, k = random.Random(seed), len(xs)
    bs = sorted(mean(rng.choices(xs, k=k)) for _ in range(n))
    return mean(xs), bs[int(alpha / 2 * n)], bs[int((1 - alpha / 2) * n) - 1]


def paired_diff_ci(a, b, n=2000, seed=0):
    """CI of mean(a - b) over paired cases (percentile bootstrap)."""
    return bootstrap_ci([x - y for x, y in zip(a, b)], n, seed)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0 if fn == 0 else 0.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
