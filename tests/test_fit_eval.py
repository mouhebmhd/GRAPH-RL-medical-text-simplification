import json
import pytest
from fit_eval import metrics as M, stats
from fit_eval.runner import run

P = {"target_fkgl": [6, 8], "target_layman_min": 0.7}
SRC = "The patient with hypertension and dyspnea requires continued pharmacological management."
OUT = "You have high blood pressure and trouble breathing. Keep taking your medicine."


def files(tmp_path, rows):
    profiles = tmp_path / "p.json"
    profiles.write_text(json.dumps({"profiles": [dict(id=i, target_fkgl=[6, 8], target_register="simple",
                        target_formality=0.3, target_layman_min=0.7) for i in ("a", "b")]}))
    lex = tmp_path / "l.json"
    lex.write_text(json.dumps({"terms": {"hypertension": ["high blood pressure"], "dyspnea": ["trouble breathing"]}}))
    texts = tmp_path / "t.jsonl"
    texts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(profiles), str(texts), str(lex)


def rows(n, output, profile="a"):
    return [dict(id=str(i), profile_id=profile, source=SRC, output=output, system="s") for i in range(n)]


def test_fkgl_fit_bounds():
    assert M.fkgl_fit(7, P, 4) == 1 and M.fkgl_fit(10, P, 4) == 0.5 and M.fkgl_fit(12, P, 4) == 0
    assert M.fkgl("Too short.") is None


def test_longest_term_wins():
    lex = M.Lexicon({"renal": ["kidney"], "renal insufficiency": ["kidney failure"]})
    assert [j for j, _ in lex.concepts("Renal insufficiency was noted.")] == ["renal insufficiency"]


def test_missing_layman_renormalises():
    w = dict(fkgl=0.3, layman=0.3, formality=0.2, register=0.2)
    assert M.composite(dict(fkgl=1, layman=None, formality=1, register=1), w) == pytest.approx(1)


def test_holm():
    assert stats.holm({"a": 0.01, "b": 0.04}, 6) == pytest.approx({"a": 0.06, "b": 0.2})


@pytest.mark.parametrize("output", [None, SRC])
def test_null_or_identical_gives_zero(tmp_path, output):
    s, _, _ = run(*files(tmp_path, rows(30, output)), out_dir=str(tmp_path / "o"), n_boot=200)
    assert s["s"]["overall"]["mean_delta"] == 0 and s["s"]["by_profile"]["a"]["p_value"] == 1


def test_better_output_is_positive_and_small_n_untested(tmp_path):
    s, _, _ = run(*files(tmp_path, rows(30, OUT) + rows(5, OUT, "b")), out_dir=str(tmp_path / "o"), n_boot=500)
    a, b = s["s"]["by_profile"]["a"], s["s"]["by_profile"]["b"]
    assert a["mean_delta"] > 0 and a["significant"] and b["descriptive_only"] and b["p_value"] is None


def test_unknown_profile_stops(tmp_path):
    with pytest.raises(SystemExit):
        run(*files(tmp_path, rows(1, OUT, "zzz")), out_dir=str(tmp_path / "o"))


def test_byte_identical_reruns(tmp_path):
    f = files(tmp_path, rows(30, OUT))
    for d in ("o1", "o2"):
        run(*f, out_dir=str(tmp_path / d), n_boot=200)
    for p in (tmp_path / "o1").iterdir():
        assert p.read_bytes() == (tmp_path / "o2" / p.name).read_bytes()


def test_long_english_sentence_is_scored():
    s = ("Clinically evident chronic venous insufficiency may not cause any symptoms but always causes "
         "signs; postphlebitic syndrome always causes symptoms.")
    assert M.fkgl(s) is not None


def test_blind_control_uses_the_same_system(tmp_path):
    data = rows(2, OUT) + [dict(r, system="s_blind", output=SRC) for r in rows(2, OUT)]
    run(*files(tmp_path, data), out_dir=str(tmp_path / "o"), n_boot=50)
    got = [json.loads(l) for l in (tmp_path / "o" / "fit_eval_rows.jsonl").read_text().splitlines()]
    mine = [r for r in got if r["system"] == "s"]
    assert all(r["blind_used"] == "s_blind" and r["delta_blind"] == 0 for r in mine)
