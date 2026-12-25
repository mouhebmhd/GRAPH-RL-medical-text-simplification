import pytest
from sipg_rl.reward import PRESETS, potential
from sipg_rl.env import EnvConfig


def test_reference_reward_is_explicitly_weighted_and_not_default():
    cfg = EnvConfig(reward_version="sari_layman_fkgl")
    assert cfg.reward_components == ("sari", "layman", "fkgl_fit")
    assert cfg.reward_weights == {"sari": 0.4, "layman": 0.3, "fkgl_fit": 0.3}
    assert EnvConfig().reward_components == ("S",)


def test_reference_reward_potential_uses_all_three_components():
    cfg = EnvConfig(reward_version="sari_layman_fkgl")
    score = potential({"sari": 0.5, "layman": 0.8, "fkgl_fit": 1.0, "cal": None}, cfg)
    assert score == pytest.approx(0.4 * 0.5 + 0.3 * 0.8 + 0.3)


def test_reference_reward_computes_real_sari_layman_and_fkgl_components():
    import numpy as np
    from types import SimpleNamespace
    from sipg_rl.env import SimplifyEnv, N_MAX
    from sipg_rl.graph import STATIC_DIM
    from sipg_rl.scoring import BandSuitabilityScorer, ContentEncoder

    class Fidelity:
        def prepare(self, text): return text
        def score_prepared(self, prepared, text): return {"f1": 1.0}

    class Verifier:
        def check(self, *args, **kwargs): return SimpleNamespace(ok=True, violations=[])

    class Realizer:
        pass

    graph = SimpleNamespace(
        toks=[(0, "Hypertension", " "), (1, "is", " "), (2, "present", ".")],
        src_vec={}, start=0, n=1, adj=np.full((1, 1), -1, dtype=np.int64),
        static=np.zeros((N_MAX, STATIC_DIM), dtype=np.float32),
        reference="High blood pressure is present.",
        layman_terms=["high blood pressure"],
    )
    env = SimplifyEnv(BandSuitabilityScorer(), ContentEncoder(), Verifier(), Realizer(),
                      EnvConfig(reward_version="sari_layman_fkgl"), fidelity=Fidelity())
    env.reset(graph)
    assert set(env.reference_scores) == {"sari", "layman", "fkgl_fit"}
    assert 0 <= env.reference_scores["sari"] <= 1
    assert env.reference_scores["layman"] == 0.0  # source contains no annotated layman phrase yet
    assert 0 <= env.reference_scores["fkgl_fit"] <= 1
