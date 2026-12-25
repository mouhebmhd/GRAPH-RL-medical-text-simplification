"""The four metrics (spec section 4). All values are in [0,1]; None means "not computable"."""
import re

MIN_WORDS = 5
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*")


def syllables(word):
    w = word.lower()
    if not w.isalpha() and "'" not in w:
        return 1
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    return max(1, n)


def looks_english(text):
    """Coarse guard only: mostly ASCII letters and, for longer texts, some English function words."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return False
    words = [w.lower() for w in _WORD.findall(text)]
    common = {"the", "of", "and", "to", "a", "in", "is", "are", "for", "with", "or", "that", "be", "can", "you", "it",
              "may", "not", "but", "by", "on", "as", "at", "an", "this", "these", "was", "were", "have", "has", "if", "when"}
    return len(words) < 12 or any(w in common for w in words)


def fkgl(text):
    words = _WORD.findall(text)
    if len(words) < MIN_WORDS or not looks_english(text):
        return None
    sentences = max(1, len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if _WORD.search(s)]))
    return 0.39 * len(words) / sentences + 11.8 * sum(map(syllables, words)) / len(words) - 15.59


def fkgl_fit(grade, profile, tau):
    if grade is None:
        return None
    lo, hi = profile["target_fkgl"]
    return max(0.0, 1.0 - max(lo - grade, grade - hi, 0.0) / tau)


def _pattern(phrase):
    body = r"[\s-]+".join(map(re.escape, re.split(r"[\s-]+", phrase.lower())))
    return re.compile(rf"(?<![a-z]){body}(?:s|es)?(?![a-z])")


class Lexicon:
    def __init__(self, terms):
        # longest jargon first, so "renal insufficiency" is not also counted as "renal"
        self.terms = [(j, _pattern(j), [_pattern(v) for v in terms[j]])
                      for j in sorted(terms, key=lambda t: (-len(t), t))]

    def concepts(self, source):
        rest, found = source.lower(), []
        for jargon, pat, variants in self.terms:
            if pat.search(rest):
                found.append((jargon, variants))
                rest = pat.sub(" | ", rest)
        return found

    def hit(self, text, concepts):
        """Share of the source's jargon concepts whose plain wording appears in `text`."""
        if not concepts:
            return None
        t = text.lower()
        return sum(any(v.search(t) for v in vs) for _, vs in concepts) / len(concepts)


def layman_fit(hit, profile):
    return None if hit is None else float(hit >= profile["target_layman_min"] - 1e-12)


def composite(parts, weights):
    """Weighted mean. A missing layman score is dropped and the other weights renormalised;
    a missing FKGL excludes the row (returns None)."""
    if parts["fkgl"] is None:
        return None
    used = {k: v for k, v in parts.items() if v is not None}
    return sum(weights[k] * v for k, v in used.items()) / sum(weights[k] for k in used)
