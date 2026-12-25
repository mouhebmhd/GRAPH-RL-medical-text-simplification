import json
from types import SimpleNamespace
import spacy
from sipg_rl.training_data import load_supervised_graphs


class Builder:
    def build(self, sentence):
        return SimpleNamespace(text=sentence.text)


def test_supervised_loader_requires_reference_terms_and_shuffles_deterministically(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"source": f"The patient has condition {i}.", "target": f"The patient has problem {i}.",
         "layman_terms": [f"problem {i}"]}
        for i in range(5)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    a, skipped_a = load_supervised_graphs(path, Builder(), nlp, limit=4, require_layman=True, seed=7)
    b, skipped_b = load_supervised_graphs(path, Builder(), nlp, limit=4, require_layman=True, seed=7)
    assert [x.text for x in a] == [x.text for x in b]
    assert len(a) == 4 and all(x.reference and x.layman_terms for x in a)
    assert skipped_a == skipped_b
