"""Hermetic unit tests for `WsdArbiter` and Lesson 42 WSD candidate recall fixes."""

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.wsd_arbiter import WsdArbiter


def _sample_candidates():
    return [
        {"pos": "verb", "definition": "to leave your present job or activity", "examples": ["It was time to move on."]},
        {"pos": "verb", "definition": "to start taking action on something", "examples": ["They have yet to move on the report."]},
    ]


def test_wsd_arbiter_single_letter_and_caching():
    calls = []

    def fake_llm(prompt, model):
        calls.append((prompt, model))
        return "B"

    cache = {}
    arbiter = WsdArbiter(llm_caller=fake_llm, cache_store=cache, model_resolver=lambda m: m or "fake-model")
    cands = _sample_candidates()

    res1 = arbiter.disambiguate("move on", "Let us move on the plan.", cands)
    assert res1.chosen_idx == 1
    assert res1.error is None
    assert res1.cached is False
    assert len(calls) == 1

    res2 = arbiter.disambiguate("move on", "Let us move on the plan.", cands)
    assert res2.chosen_idx == 1
    assert res2.cached is True
    assert len(calls) == 1


def test_wsd_arbiter_json_reply_and_refusal_guard():
    arbiter_json = WsdArbiter(llm_caller=lambda _p, _m: '{"answer": "A"}')
    res_json = arbiter_json.disambiguate("move on", "Time to move on.", _sample_candidates())
    assert res_json.chosen_idx == 0
    assert res_json.error is None

    arbiter_ref = WsdArbiter(llm_caller=lambda _p, _m: "Neither A nor B fits here.")
    res_ref = arbiter_ref.disambiguate("move on", "Time to move on.", _sample_candidates())
    assert res_ref.chosen_idx == -1
    assert res_ref.error is not None
    assert res_ref.rejected_as_none is False


def test_wsd_arbiter_allow_none_appends_option_and_caches_rejection():
    calls = []

    def fake_llm(prompt, _model):
        calls.append(prompt)
        return "C"

    cache = {}
    arbiter = WsdArbiter(llm_caller=fake_llm, cache_store=cache)
    cands = _sample_candidates()

    res1 = arbiter.disambiguate(
        "move on",
        "His feet move on, but his head stays still.",
        cands,
        allow_none=True,
        none_label="Literal physical movement rather than an idiomatic phrasal verb",
    )
    assert len(calls) == 1
    assert "C. [NONE / LITERAL]" in calls[0]
    assert res1.chosen_idx == -1
    assert res1.rejected_as_none is True
    assert res1.error is None
    assert res1.cached is False

    res2 = arbiter.disambiguate(
        "move on",
        "His feet move on, but his head stays still.",
        cands,
        allow_none=True,
        none_label="Literal physical movement rather than an idiomatic phrasal verb",
    )
    assert res2.chosen_idx == -1
    assert res2.rejected_as_none is True
    assert res2.cached is True
    assert len(calls) == 1


def test_wsd_arbiter_allow_none_invokes_llm_even_with_single_candidate():
    calls = []

    def fake_llm(prompt, _model):
        calls.append(prompt)
        return "B"

    arbiter = WsdArbiter(llm_caller=fake_llm)
    res = arbiter.disambiguate(
        "stand up",
        "The rod stands up.",
        [cands := _sample_candidates()[0]],
        allow_none=True,
    )
    assert cands["definition"]
    assert len(calls) == 1
    assert "B. [NONE / LITERAL]" in calls[0]
    assert res.chosen_idx == -1
    assert res.rejected_as_none is True
    assert res.error is None


def test_longitudinal_retains_spatial_direction_candidate():
    cands = LinguisticEngine.build_top_k_vocab_candidates(
        "longitudinal",
        "The first records the arrival of longitudinal vibrations.",
        pos="adjective",
    )
    assert len(cands) >= 2
    defs = " ".join(str(c.get("definition") or "").lower() for c in cands)
    assert "going from top to bottom, not across" in defs
