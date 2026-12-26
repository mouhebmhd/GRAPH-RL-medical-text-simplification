"""Insert "term (definition)" after the first occurrence of each medical term left unexplained."""
from __future__ import annotations
import os
import re
from . import constraints, glossary

MAX_WORDS = 20
_DOSE = re.compile(r"\s*\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|%)(?!\w)", re.I)


def short_definition(text):
    d = re.split(r"(?<=[.!?])\s", text.strip())[0].rstrip(".!? ")
    if not d or len(d.split()) > MAX_WORDS or any(c in d for c in "()"):
        return ""
    return d[0].lower() + d[1:] if d[1:2].islower() or d[1:2] == " " else d


def add_definitions(source, output, seen, gate=None):
    """Returns (text, inserted). `seen` holds the terms already handled earlier in the document."""
    if os.environ.get("SIPG_EXPLAIN", "on").lower() == "off":
        return output, []
    text, inserted, shift = output, [], 0
    for m in glossary.find_terms(output, guess=False):
        e = m.entry
        if e.type == "body" or e.key in seen:      # body parts (heart, lung) are already plain words
            continue
        seen.add(e.key)
        d = short_definition(e.definition)
        end = m.end + shift
        dose = _DOSE.match(text, end)
        if dose:                                   # keep "warfarin 5 mg" together
            end = dose.end()
        if not d or m.surface.lower() not in source.lower():
            continue
        if text[end:].lstrip().startswith("(") or text[:m.start + shift].rstrip().endswith("("):
            continue                                # already explained
        cand = text[:end] + f" ({d})" + text[end:]
        if constraints.violations(output, cand):
            continue
        if gate is not None and not gate.ok(source, text, cand):
            continue
        shift += len(cand) - len(text)
        text = cand
        inserted.append(dict(term=m.surface, definition=d))
    return text, inserted
