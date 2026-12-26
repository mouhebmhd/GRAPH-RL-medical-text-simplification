"""Fluency gate: an edit is kept only if the sentence stays about as fluent as before AND as the source.

SIPG_FLUENCY = gpt2 (default) | off | package.module:function
A custom function takes a text and returns a score where HIGHER is more fluent (your Fluency Agent).
SIPG_FLUENCY_EPS = tolerance (default 0.01; 0 = strict)."""
from __future__ import annotations
import importlib
import math
import os
from functools import lru_cache


class FluencyGate:
    def __init__(self, score, eps=0.01, relative=False):
        """relative=False: after >= ref - eps (scores). relative=True: score is a log-likelihood per token,
        so eps is a relative perplexity margin: ppl_after <= ppl_ref * (1 + eps)."""
        self.score, self.eps, self.relative = lru_cache(maxsize=4096)(score), eps, relative

    def ok(self, source, before, after):
        ref = max(self.score(source), self.score(before))
        margin = math.log1p(self.eps) if self.relative else self.eps
        return self.score(after) >= ref - margin - 1e-12


def gpt2_scorer(model="gpt2-medium"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model).eval()

    def score(text):
        ids = tok(tok.eos_token + text, return_tensors="pt", truncation=True, max_length=1024).input_ids
        with torch.no_grad():
            return -lm(ids, labels=ids).loss.item()       # = -log(perplexity)
    return score


@lru_cache(maxsize=1)
def default_gate():
    spec = os.environ.get("SIPG_FLUENCY", "gpt2")
    eps = float(os.environ.get("SIPG_FLUENCY_EPS", "0.01"))
    if spec.lower() == "off":
        return None
    if spec.lower() == "gpt2":
        return FluencyGate(gpt2_scorer(), eps, relative=True)
    module, name = spec.split(":")
    return FluencyGate(getattr(importlib.import_module(module), name), eps)
