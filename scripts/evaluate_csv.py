"""Quantitative evaluation of evaluation_dataset.csv (columns input, output). No reference texts, so no SARI."""
import argparse, csv, difflib, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sipg_rl.utils import syllables, WORD_RE

NEG = re.compile(r"\b(?:no|not|never|without|none|neither|nor|cannot)\b|n't\b", re.I)


def stats(text):
    words = WORD_RE.findall(text)
    sentences = max(1, len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]))
    n = max(1, len(words))
    syl = [syllables(w) for w in words]
    return dict(fkgl=0.39 * n / sentences + 11.8 * sum(syl) / n - 15.59, words=len(words),
                sentence_length=len(words) / sentences, long_words=100 * sum(s >= 3 for s in syl) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="evaluation_dataset.csv")
    ap.add_argument("--band", nargs=2, type=float, default=[8.0, 10.0], help="FKGL target (balanced profile)")
    a = ap.parse_args()
    csv.field_size_limit(10**8)
    with open(a.input, encoding="utf-8-sig", newline="") as f:
        rows = [(r["input"], r["output"]) for r in csv.DictReader(f) if r["input"].strip()]
    if not rows:
        sys.exit("no rows to evaluate")
    n = len(rows)
    before, after = [stats(i) for i, _ in rows], [stats(o) for _, o in rows]
    mean = lambda values: sum(values) / len(values)
    print(f"rows: {n}")
    print(f"rows changed: {100 * mean([i != o for i, o in rows]):.1f}%")
    print(f"mean share of words edited: {100 * mean([1 - difflib.SequenceMatcher(None, i.split(), o.split(), autojunk=False).ratio() for i, o in rows]):.1f}%")
    for key, label in [("fkgl", "FKGL"), ("sentence_length", "words per sentence"),
                       ("long_words", "% words with 3+ syllables"), ("words", "words per text")]:
        x, y = mean([s[key] for s in before]), mean([s[key] for s in after])
        print(f"{label:28} input {x:7.2f}   output {y:7.2f}   change {y - x:+.2f}")
    lo, hi = a.band
    for label, group in (("input", before), ("output", after)):
        print(f"{label} inside FKGL {lo}-{hi}: {100 * mean([lo <= s['fkgl'] <= hi for s in group]):.1f}%")
    num = lambda t: Counter(re.findall(r"\d+(?:\.\d+)?", t))
    print(f"rows keeping every number: {100 * mean([not (num(i) - num(o)) for i, o in rows]):.1f}%")
    neg = lambda t: len(NEG.findall(t))
    print(f"rows keeping the negation count: {100 * mean([neg(i) == neg(o) for i, o in rows]):.1f}%")


if __name__ == "__main__":
    main()
