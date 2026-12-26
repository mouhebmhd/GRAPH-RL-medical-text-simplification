"""Simplify the `text` column of a CSV with the model. Writes a CSV with columns input, output."""
import argparse, csv, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sipg_rl.pipeline import SIPGRL, default_parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/medical_abstract dataset.csv")
    ap.add_argument("--output", default="evaluation_dataset.csv")
    ap.add_argument("--column", default="text")
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "sipg_policy_v3_seed0.pt"))
    ap.add_argument("--limit", type=int, help="only the first N rows (quick trial)")
    ap.add_argument("--llm-model", help="Ollama model, e.g. gpt-oss. Without it only the rules are used")
    ap.add_argument("--llm-url", default="http://localhost:11434/v1")
    ap.add_argument("--profile", default="balanced")
    
    a = ap.parse_args()
    csv.field_size_limit(10**8)
    with open(a.input, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if a.column not in (reader.fieldnames or []):
            sys.exit(f"no column {a.column!r}; columns found: {reader.fieldnames}")
        texts = [r[a.column] or "" for r in reader][: a.limit]
    from sipg_rl.patient_profile import PRESETS
    llm, realizer = None, None
    if a.llm_model:
        from sipg_rl.llm import OpenAICompatLLM
        from sipg_rl.realize import HybridRealizer, RuleRealizer
        llm = OpenAICompatLLM(a.llm_url, a.llm_model, timeout=600, max_tokens=3000, cache_path="llm_cache.jsonl")
        raw_request = llm._request

        def without_reasoning(*args, **kwargs):
            """Drop DeepSeek-R1's <think> text (also an unfinished block) before the project reads the reply."""
            data = raw_request(*args, **kwargs)
            for choice in data.get("choices", []):
                content = choice["message"].get("content") or ""
                choice["message"]["content"] = re.sub(r"(?is)<think>.*?(</think>|$)", "", content).strip()
            return data

        llm._request = without_reasoning
        health = llm.health()
        if not health["reachable"] or health["model_available"] is False:
            sys.exit(f"DeepSeek is not available, nothing was written: {health}")
        realizer = HybridRealizer(llm, RuleRealizer())
    model = SIPGRL(default_parts(realizer=realizer), checkpoint=a.checkpoint)
    changed = 0
    with open(a.output, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "output"])
        for i, text in enumerate(texts, 1):
            out = model.simplify(text, apply_all=True, profile=PRESETS[a.profile]).text if text.strip() else ""
            if llm and llm.stats["errors"] and llm.stats["errors"] == llm.stats["calls"]:
                sys.exit(f"every DeepSeek call failed: {llm.stats['last_error']}")
            changed += out != text
            writer.writerow([text, out])
            if i % 100 == 0 or i == len(texts):
                f.flush()
                print(f"{i}/{len(texts)} rows, {changed} changed" + (f", LLM calls {llm.stats['calls']}, errors {llm.stats['errors']}" if llm else ""), flush=True)


if __name__ == "__main__":
    
    main()
