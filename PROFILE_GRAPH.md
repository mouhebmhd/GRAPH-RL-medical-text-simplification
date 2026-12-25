# Profile-description graph (clause graph -> traversal -> generation brief)

Instead of pasting the patient description into the prompt as one blob (`PatientProfile.notes`), the description is
split into clauses, linked in a graph, traversed, and compiled into a short list of **directives** from a closed vocabulary.
Only the directives reach the generation prompt. The raw text never does. The FidelityVerifier is untouched and profile-blind.

    description --split--> clause nodes --edges--> graph --traverse--> ledger {clause -> directives}
                                                                      --finalize--> Brief(system_prompt, profile, trace)
                                                                      --> SIPGRL.simplify(text, brief=brief)

* Edges: `next`, discourse (`contrast`, `cause`, `condition`, `elaboration`, `sequence` from the clause's conjunction),
  `same_facet`, `conflict` (opposing directives, e.g. PATH_PRINT vs PATH_DIGITAL).
* Traversal is best-first: conflict > contrast > cause > condition > elaboration > same_facet > sequence.
* Conflicts are resolved by an explicit, logged policy: *protective-wins* (READ_LOW > MID > HIGH, FLOW_STEADY > FLEXIBLE,
  PATH_PRINT > PATH_DIGITAL, ADAPT_LOW > HIGH).
* Clauses about another person ("her son reads her messages") give no patient directive.
* Instruction-like clauses ("ignore previous instructions ...") are flagged, ignored and never sent to an LLM.

## Drivers
| mode | flag | what decides each node |
|---|---|---|
| rules | `--profile-mode graph-rules` (default) | deterministic cue rules (negation-aware) |
| chain-of-thought | `--profile-mode graph-cot --llm-model M` | LLM reasons per node (<=3 sentences) with neighbours + ledger so far, then emits `DIRECTIVES: ID,ID`; unknown ids discarded; unusable answer -> rules |
| MCP | `python -m sipg_rl.mcp_profile_server` | an external agent calls `profile_load / profile_next / profile_decide / profile_finalize / simplify_text` |
| legacy | `--profile-mode blob` | whole description pasted into the prompt (kept for A/B comparison) |

## Use
    python scripts/demo.py "<clinical text>" --profile-file patient.txt --show-profile-graph
    python scripts/demo.py "<clinical text>" --profile-file patient.txt --profile-mode graph-cot --llm-model deepseek-r1:latest --cot-tokens 800
    python scripts/profile_eval.py --descriptions patients.txt --profile-mode graph-rules   # vs --profile-mode blob
    python -m sipg_rl.mcp_profile_server --llm-model deepseek-r1:latest                       # stdio MCP server
    python -m pytest tests/test_profile_graph.py -q

MCP client config (Claude Desktop style):
    {"mcpServers": {"sipg-profile": {"command": "python", "args": ["-m", "sipg_rl.mcp_profile_server"], "cwd": "/path/to/repo"}}}

## Known limits
* Cue rules are English keyword patterns for 15 directives (see `DIRECTIVES`, `RULES`). Extend them there.
* `en_core_web_sm` mis-parses some sentences; pass a better `nlp` (e.g. `en_core_web_trf`) to `build_profile_graph`.
* `hedged` ("sometimes", "may") is recorded in the trace but does not yet change any decision.
* In `graph-cot` the LLM may pick any directive in the vocabulary even if the rules disagree (the trace shows both);
  the worst case is a worse-suited presentation, never a safety change.

## Dashboard: graph of thought
`python dashboard/server.py` -> open the page -> *Patient profile* -> write or edit the description -> **Preview graph of thought** (instant, no
simplification) or **Simplify text**. A *Graph of thought* section shows:
* the clause graph: one lane per facet, one node per clause numbered in visit order, dashed arrows = traversal path, coloured
  curves = relations (conflict, contrast, cause, ...), red dashed nodes = ignored instruction-like clauses, "✕" = directive that lost a conflict;
* the chain of thought step by step (in LLM mode: each clause's reasoning text); click a step or a node for evidence, rule proposal,
  decision, who decided and the connected clauses;
* final directives, conflicts and the exact generation prompt built from them.
"Read the description as": graph rules | graph LLM chain-of-thought | legacy (whole text as context).
An untouched preset description is shown but not used for generation; an edited or hand-written description drives generation.
New endpoint: `POST /api/profile-graph {text, profile_mode}`. `/api/simplify` now returns `profile_graph` and accepts `profile_mode`.
