from sipg_rl.verifier import FidelityVerifier, polarity_violations


def test_explicit_antonym_substitution_is_rejected_without_nli():
    v = FidelityVerifier(nli=None)
    result = v.check("Blood pressure increased after treatment.",
                     "Blood pressure decreased after treatment.", use_nli=False)
    assert not result.ok
    assert any("polarity/antonym changed" in x for x in result.violations)


def test_faithful_rewording_does_not_trigger_polarity_guard():
    v = FidelityVerifier(nli=None)
    result = v.check("The result was normal.", "The result was within the normal range.", use_nli=False)
    assert result.ok


def test_polarity_guard_handles_positive_negative_pair():
    assert polarity_violations("The test was positive.", "The test was negative.")
