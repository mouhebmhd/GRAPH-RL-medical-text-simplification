"""Load paired training examples and attach supervision to sentence graphs.

The reference-based reward is only valid when each graph has one aligned reference and
non-empty human layman-term annotations. Multi-sentence rows are skipped rather than
silently reusing a document-level reference for every sentence.
"""
from __future__ import annotations
import json
from pathlib import Path
from .metrics import parse_terms


def load_supervised_graphs(path, builder, nlp, limit=0, require_layman=False, seed=42):
    graphs, skipped = [], {"missing_source": 0, "missing_reference": 0, "multi_sentence": 0, "missing_layman_terms": 0}
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            src = next((row[k] for k in ("source", "Expert", "expert", "src") if row.get(k)), None)
            ref = next((row[k] for k in ("target", "Simple", "simple", "ref") if row.get(k)), None)
            if not src:
                skipped["missing_source"] += 1
                continue
            if not ref:
                skipped["missing_reference"] += 1
                continue
            doc = nlp(src)
            sents = [s for s in doc.sents if s.text.strip()]
            if len(sents) != 1:
                skipped["multi_sentence"] += 1
                continue
            terms = parse_terms(row.get("layman_terms"))
            if not terms:
                skipped["missing_layman_terms"] += 1
                if require_layman:
                    continue
            graph = builder.build(sents[0])
            graph.reference = ref
            graph.layman_terms = terms
            graphs.append(graph)
    import random
    random.Random(seed).shuffle(graphs)
    if limit:
        graphs = graphs[:limit]
    return graphs, skipped
