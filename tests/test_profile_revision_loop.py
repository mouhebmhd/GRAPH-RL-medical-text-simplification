from types import SimpleNamespace
from sipg_rl.pipeline import SIPGRL
from sipg_rl.patient_profile import PatientProfile


class AcceptVerifier:
    def __init__(self): self.calls = []
    def check(self, src, out, use_nli=True):
        self.calls.append((src, out, use_nli))
        return SimpleNamespace(ok=True, violations=[])


class IterativeFakeLLM:
    def __init__(self):
        self.temperature = 0.0
        self.outputs = ["Your doctor will check your medicine."]
        self.calls = []
    def rewrite_document(self, system, text):
        self.calls.append((system, text, self.temperature))
        return self.outputs.pop(0)


def test_profile_revision_is_iterative_profile_conditioned_and_verifier_gated():
    model = SIPGRL.__new__(SIPGRL)
    source = "The administration of medication necessitates comprehensive surveillance throughout hospitalization."
    result = SimpleNamespace(text=source, terms=[])
    profile = PatientProfile(core_proficiency=0.2)
    verifier, llm = AcceptVerifier(), IterativeFakeLLM()
    model._apply_profile(result, source, profile, {"verifier": verifier}, True, llm)
    assert result.text == "Your doctor will check your medicine."
    assert result.profile_revision["attempted"] is True
    assert result.profile_revision["accepted"] is True
    assert verifier.calls and verifier.calls[0][0] == source
    assert llm.calls[0][2] == 0.3
    assert llm.temperature == 0.0  # restored after the revision attempt
