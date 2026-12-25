# SIPG-RL / CADRE — code revision for supervisor feedback

This revision changes the implementation and adds regression tests. It does **not** claim that the full experimental
programme has been rerun. Existing `eval_r3` outputs are retained as historical artifacts.

## What changed

### 1. Reference-supervised composite reward

Added `reward_version="sari_layman_fkgl"` with explicit weights:

- 0.40 × SARI (normalised to [0, 1]);
- 0.30 × annotated layman-term hit rate;
- 0.30 × smooth FKGL fit around `target_grade` (default 7.0).

The reference-based terms are computed on every candidate state, so the existing potential-difference reward remains
telescoping. The environment fails loudly if a reference or layman-term annotation is missing; it does not silently
replace SARI or layman-hit with an unrelated proxy. This objective is opt-in and does not change the default `s_only`
configuration or the meaning of previously trained checkpoints.

`load_supervised_graphs` accepts JSONL rows with `source`/`target` or `Expert`/`Simple`, plus `layman_terms`. For the
reference reward it retains only single-sentence aligned rows with non-empty layman-term annotations. Use a training
split file only; never pass the held-out test file to PPO.

Example:

```bash
python scripts/train_policy.py \
  --corpus data/medeasi_train.jsonl \
  --reward sari_layman_fkgl \
  --target-grade 7 \
  --seeds 0,1,2,3,4 \
  --n 450 --iters 100 --episodes 32 \
  --out runs/sari_layman_fkgl
```

If the data do not contain aligned references and `layman_terms`, keep `--reward s_only` or prepare the annotations first.
SARI cannot be used as an online training reward without reference simplifications.

### 2. Profile-conditioned generation

The patient-specific directive is already part of the LLM system prompt in the original code. The revision strengthens
its wording and adds a bounded profile-revision loop (at most two document-level attempts). The loop:

1. measures the profile report;
2. requests a candidate under the profile system prompt (profile pass uses temperature at least 0.3, restored afterward);
3. checks the candidate with the profile-blind verifier;
4. accepts it only if it improves readability/coherence (or is the explicit first spiritual-first ordering pass).

Rejected, unchanged, or non-improving candidates are recorded in `profile_revision.attempts`. This is not a guarantee
that every profile will produce a different text. In the historical `eval_llm/report.json`, the recorded HTTP 404 errors
are a stronger immediate explanation for the identical outputs than temperature alone.

The LLM client's `health()` now tests both `/models` and the actual `/chat/completions` endpoint. A server that answers
`/models` but returns HTTP 404 for chat is reported as unavailable before the evaluation silently falls back to rules.
Call/error/time counters now include glossary, document-rewrite, and chat calls as well as span rewrites.

### 3. Antonym / polarity safety and NLI

Added deterministic `phi7` checks for explicit polarity reversals (e.g. increased/decreased, present/absent,
positive/negative, left/right, before/after, mild/severe, benign/malignant). This guard is independent of the NLI scope.
The verifier supports `forward`, `bidirectional`, `entailment`, `contradiction`, and `either` modes. Runtime CLI defaults
for evaluation now select bidirectional NLI where an NLI model is configured. This may increase false positives and
must be measured against faithful paraphrases; it is not a clinical validation claim.

### 4. Evaluation sample size and seeds

The current `scripts/eval_suite.py` already defaults to 150 evaluation examples and five checkpoint paths. The historical
`eval_r3/rows_sipg.jsonl` contains only 15 rows while copy/rules/reference contain 150; this revision does not fabricate
the missing 135 SIPG outputs. After training five new checkpoints, run the evaluation into a **new output directory**:

```bash
python scripts/eval_suite.py prereg --out eval_composite
python scripts/eval_suite.py run \
  --split test --limit 150 \
  --ckpts runs/sari_layman_fkgl/policy_seed0.pt,runs/sari_layman_fkgl/policy_seed1.pt,runs/sari_layman_fkgl/policy_seed2.pt,runs/sari_layman_fkgl/policy_seed3.pt,runs/sari_layman_fkgl/policy_seed4.pt \
  --nli hf --nli-mode bidirectional \
  --out eval_composite
```

Use `--nli none` only for an explicitly labelled no-NLI ablation. The 150 test examples must be held out from training.

### 5. FKGL controller / profile iteration

The profile-level rewrite is now bounded and re-measured after each accepted candidate. It is verifier-gated and logs
its attempts. A deterministic local transformation controller (sentence splitting and glossary substitution with
repeated FKGL measurement) has **not** been added; it should be developed only with separate preservation tests.

### 6. Fallback diagnostics

The final gate and fallback behaviour remain in the pipeline. The LLM endpoint check and complete request counters make
upstream API failures visible. Threshold calibration on a real validation set has not been performed; do not tune a
threshold against the test set.

### 7. Layman lexicon

The existing train-only mining workflow is made compatible with the current lexicon loader. Use
`scripts/mine_lexicon.py` on the training split and `scripts/lexicon_recall.py` on a held-out validation split before
adding mined entries to the deployed lexicon. No new domain terms are invented in this patch.

## Repository repairs

- Removed unresolved merge-conflict markers from `sipg_rl/metrics.py`, `sipg_rl/adversarial.py`, and the affected scripts.
- Added compatibility for the evaluation scripts' `BandSuitabilityScorer` / `ContentEncoder`, routed realizer, mined
  lexicon, and legacy verifier interfaces.
- Added `pytest.ini` so pytest uses the top-level `tests/` directory rather than collecting a duplicate nested legacy
  test tree.
- Added regression tests for the composite reward, profile revision loop, and polarity guard.

## Verification performed in this environment

- `python -m compileall -q sipg_rl scripts tests`: passed.
- CLI smoke tests for `train_policy.py`, `train_seeds.py`, `eval_suite.py`, and `eval_graph_cot.py`: passed.
- Focused tests: 57 passed, 4 deselected; the separate round-3 audit subset: 24 passed, 1 deselected.
- Full model-dependent tests could not run here because spaCy model `en_core_web_sm` is not installed. NLI-backed tests
  also require the configured Hugging Face model. Install those dependencies before treating the full suite as passed.
- No PPO retraining, 150-example inference run, five-seed evaluation, or real NLI sweep was performed in this session.
