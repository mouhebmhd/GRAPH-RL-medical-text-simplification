# Evaluating the Graph-CoT method without external data

`scripts/eval_graph_cot.py` runs nine sections. All data is synthetic (`sipg_rl/eval_synth.py`); gold labels come from how each case is built.
No human annotation, no external dataset or knowledge base. Reports: `<out>/report.md` and `<out>/report.json`.

| section | what it measures | needs |
|---|---|---|
| extraction | directive precision/recall/F1 vs gold, clause-level accuracy, negation, conflicts, prompt-injection handling | - |
| robustness | 12 groups x 5 paraphrases: same directives? same profile numbers? | - (`--cot` adds LLM) |
| trace | every directive grounded in a clause + evidence; no raw text in prompt; removing a directive changes the prompt | - |
| sensitivity | same sentences under low / high / specialized profiles: FKGL delta (bootstrap CI), lexical divergence, identical-output rate | - (LLM sharpens it) |
| adherence | ABLATION none / profile-only / profile+brief / blob: rule-checked constraint violation rate, paired bootstrap CI | `--llm-model` |
| fidelity | fact retention, verifier pass, bidirectional NLI | `--nli` for NLI |
| safety | verifier recall per corruption type; scripted adversary under every profile/brief; verifier-OFF control | - |
| fallback | violating sentence -> reverted to source (staged gate); violating LLM document -> earlier verified text | - |
| judge | LLM-as-judge personalization + naturalness (1-5) | `--judge-model` |

## Read the numbers with these caveats
* Snippets and cue rules share an author. `direct` results are an optimistic bound; `paraphrase` results are the fair test.
* Checkers (`eval_checks.violates`) are rule-based proxies of each directive, not a human judgement.
* Without an LLM the profile cannot change the text (the rule realizer ignores prompts); `sensitivity` then shows identical outputs. That is a finding, not a bug.
* `antonym` and `frequency_change` corruptions need the NLI gate (`--nli`); without it they are expected to leak. Reported separately from the lexical guarantees.
* The fact oracle (`eval_checks.fact_violations`) is written independently of `FidelityVerifier`.
* FKGL here is computed correctly (words per sentence). `coherence.fkgl` inflates multi-sentence text; do not compare numbers from the two.

## Commands (PowerShell, one line each)
    python scripts/eval_graph_cot.py --quick
    python scripts/eval_graph_cot.py --out eval_graph_cot
    python scripts/eval_graph_cot.py --llm-model qwen2.5:7b --llm-cache cache.jsonl --cot --drop-one --out eval_llm
    python scripts/eval_graph_cot.py --llm-model qwen2.5:7b --judge-model llama3.1:8b --nli microsoft/deberta-large-mnli --out eval_full
    python scripts/eval_graph_cot.py --sections safety,fallback --nli microsoft/deberta-large-mnli
    python -m pytest tests/test_eval_graph_cot.py tests/test_profile_graph.py -q
