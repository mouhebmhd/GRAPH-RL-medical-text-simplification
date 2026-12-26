from sipg_rl import constraints
from sipg_rl.explain import add_definitions
from sipg_rl.fluency import FluencyGate
from sipg_rl.verifier import FidelityVerifier


def test_protected_terms():
    assert constraints.violations("Atrial fibrillation was found.", "An irregular heartbeat was found.")
    assert constraints.violations("The specificity was high.", "The accuracy was high.")


def test_characters_and_duplicates():
    assert constraints.violations("A cyst.", "A cyst \u56ca\u80bf.")
    for bad in ["polymyxin B B", "beta-beta-adrenergic", "staining staining", "look back look back"]:
        assert constraints.violations("x", bad), bad
    assert not constraints.violations("It had had 5% effect.", "It had had 5% effect.")
    assert not constraints.violations("The dose.", "The patient's dose, step by step.")


def test_verifier_uses_constraints():
    assert not FidelityVerifier().check("Lymphoma was found.", "A tumour was found.").ok


def test_fluency_gate_does_not_drift():
    g = FluencyGate({"s": 0.9, "a": 0.895, "b": 0.885}.get, eps=0.01)
    assert g.ok("s", "s", "a")
    assert not g.ok("s", "a", "b")


def test_definitions_first_occurrence_and_gate():
    src = "Metformin was given. Metformin was stopped."
    out, ins = add_definitions(src, src, set())
    assert out.startswith("Metformin (") and out.count("(") == 1 and len(ins) == 1
    reject = FluencyGate(lambda t: -len(t), eps=0)
    assert add_definitions(src, src, set(), reject) == (src, [])


def test_definition_goes_after_dose():
    src = "Stop warfarin 5 mg today."
    assert add_definitions(src, src, set())[0].startswith("Stop warfarin 5 mg (")
