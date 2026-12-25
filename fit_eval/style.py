"""Style classifiers: callable(text) -> (formality in [0,1], register in simple|neutral|technical).

--style-classifier accepts:
  heuristic          built-in stand-in. NOT independent: it relies on word length, like FKGL.
  path/to/file.py    a file defining classify(text) -> (formality, register)
  llm:MODEL[@URL]    LLM judge on an OpenAI-compatible server (default: local Ollama).
                     MODEL must differ from the model that generated the outputs.
"""
import importlib.util, json, re, urllib.request
from .metrics import syllables

REGISTERS = ("simple", "neutral", "technical")


def heuristic(text):
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return 0.5, "neutral"
    n = len(words)
    long_share = sum(syllables(w) >= 3 for w in words) / n
    personal = sum(w.lower() in {"you", "your", "we", "our", "i"} for w in words) / n
    formality = min(1.0, max(0.0, 0.35 + 1.8 * long_share - 3.0 * personal))
    register = "simple" if formality < 0.4 else "technical" if formality > 0.65 else "neutral"
    return formality, register


def _validate(result):
    formality, register = float(result[0]), str(result[1]).strip().lower()
    if not 0.0 <= formality <= 1.0 or register not in REGISTERS:
        raise ValueError(f"invalid style classifier result: {result!r}")
    return formality, register


def _llm(model, url):
    prompt = ("Rate the style of the medical text below. Reply with JSON only: "
              '{"formality": <number 0 to 1>, "register": "simple"|"neutral"|"technical"}\n\nTEXT:\n')

    def classify(text):
        body = dict(model=model, temperature=0, seed=0,
                    messages=[{"role": "user", "content": prompt + text}])
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            reply = json.load(r)["choices"][0]["message"]["content"]
        match = re.search(r"\{[^{}]*\}", reply)
        if not match:
            raise ValueError(f"LLM judge did not return JSON: {reply[:200]!r}")
        data = json.loads(match.group())
        return data["formality"], data["register"]
    return classify


def load(spec):
    if spec in ("heuristic", "style_classifier"):
        fn = heuristic
    elif spec.startswith("llm:"):
        model, _, url = spec[4:].partition("@")
        fn = _llm(model, url or "http://localhost:11434/v1")
    else:
        path = spec if spec.endswith(".py") else spec + ".py"
        mod_spec = importlib.util.spec_from_file_location("user_style", path)
        if mod_spec is None:
            raise ValueError(f"cannot load style classifier {spec!r}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        fn = module.classify
    cache = {}

    def cached(text):
        if text not in cache:
            cache[text] = _validate(fn(text))
        return cache[text]
    return cached, fn is heuristic
