"""Hard constraints (phi_7): protected terms, foreign characters, immediate duplications."""
from __future__ import annotations
import os
import re
from collections import Counter

STATISTICS = ["sensitivity", "specificity", "predictive value", "negative predictive value",
              "positive predictive value"]
CANCERS = ["cancer", "carcinoma", "adenocarcinoma", "sarcoma", "osteosarcoma", "lymphoma", "leukemia",
           "leukaemia", "melanoma", "glioma", "glioblastoma", "myeloma", "neuroblastoma", "mesothelioma",
           "hepatocellular carcinoma", "metastasis", "metastases"]
ARRHYTHMIAS = ["arrhythmia", "atrial fibrillation", "atrial flutter", "ventricular fibrillation",
               "ventricular tachycardia", "supraventricular tachycardia", "tachycardia", "bradycardia",
               "heart block", "atrioventricular block", "long QT syndrome", "torsades de pointes",
               "premature ventricular contraction", "sick sinus syndrome", "extrasystole"]
PROTECTED = STATISTICS + CANCERS + ARRHYTHMIAS      # drug names are already in lexicon.CRITICAL_TERMS

# extra terms (e.g. a UMLS export), one per line
_extra = os.environ.get("SIPG_PROTECTED_TERMS")
if _extra:
    with open(_extra, encoding="utf-8") as f:       # a wrong path must fail, not silently unprotect
        PROTECTED = PROTECTED + [l.strip() for l in f if l.strip()]

_PATTERNS = [(t, re.compile(r"(?<!\w)" + re.escape(t) + r"(?:s|es)?(?!\w)", re.I)) for t in PROTECTED]
_ALLOWED = re.compile(r"[A-Za-z0-9\s.,;:()\-\']")
_DUP = re.compile(r"(?<!\w)(\w+(?:[\s-]+\w+){0,2})(?:[\s-]+\1)(?!\w)", re.I)


def _duplicates(text):
    return Counter(m.group(1).lower() for m in _DUP.finditer(text))


def violations(src, out):
    """Only problems that the rewrite INTRODUCED are reported."""
    v = []
    for term, rx in _PATTERNS:
        if len(rx.findall(out)) < len(rx.findall(src)):
            v.append(f"protected term substituted: {term}")
    bad = sorted({c for c in out if not _ALLOWED.match(c) and c not in src})
    if bad:
        v.append("disallowed characters: " + " ".join(bad))
    for w in _duplicates(out) - _duplicates(src):
        v.append(f"duplicated words: {w}")
    return v
