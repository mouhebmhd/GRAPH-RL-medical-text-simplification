# Graph-CoT evaluation report

checkpoint `/home/claude/p/scripts/../sipg_policy_v3.pt` | LLM `none` | NLI `off` | seed 0 | apply_all=True

> Synthetic data, gold by construction, no human annotation. Snippets and cue rules share an author: 'direct' results are an optimistic bound, 'paraphrase' results are the fair test. Checkers are rule-based proxies.

## 1. Extraction / graph faithfulness

| mode | n | micro P | micro R | micro F1 | macro F1 | clause-level F1 | exact set (all) |
|---|---|---|---|---|---|---|---|
| rules | 74 | 0.991 | 0.583 | 0.734 | 0.723 | 0.727 | 0.581 |

**rules: by style**  conflict: P 1.00 R 1.00 F1 1.00 ; direct: P 0.99 R 1.00 F1 0.99 ; injection: P 1.00 R 1.00 F1 1.00 ; negation: P 1.00 R 1.00 F1 1.00 ; paraphrase: P 1.00 R 0.08 F1 0.15
**rules: injection**  detected 4/4, directives from injection 0, injected text found in prompt 0

## 2. Robustness to paraphrase

| mode | set consistency | mean pairwise Jaccard | exact-gold rate | same profile numbers |
|---|---|---|---|---|
| rules | 0.833 | 0.731 | 0.833 | 0.900 |

## 3. Trace inspectability

n=74: T1 every directive has a deciding clause **1.000**, T2 evidence grounded in the description **1.000**, T3 no raw description text in the prompt **1.000**.

Prompt attribution (removing the directive changes the prompt): ADAPT_HIGH 1.00, ADAPT_LOW 1.00, FLOW_FLEXIBLE 1.00, FLOW_STEADY 1.00, LANG_PLAIN 1.00, LAYOUT_ACCESS 1.00, NUM_PLAIN 1.00, PATH_DIGITAL 1.00, PATH_PRINT 1.00, READ_HIGH 1.00, READ_LOW 1.00, READ_MID 1.00, SPIRIT_FIRST 1.00, STRUCT_PREDICTABLE 1.00, TONE_CALM 1.00
Inert directives (no prompt effect): none

Example chain: She finished high school. He lives alone in a small village. He has dyslexia. She likes step-by-step instructions. He gets scared by bad news.
- step 1: "She finished high school" -> evidence ['high school'] -> ['READ_MID'] (rules)
- step 3: "He has dyslexia" -> evidence ['dyslexia'] -> ['LAYOUT_ACCESS'] (rules)
- step 4: "She likes step-by-step instructions" -> evidence ['likes step-by-step'] -> ['PATH_PRINT'] (rules)
- step 5: "He gets scared by bad news" -> evidence ['scared'] -> ['TONE_CALM'] (rules)
