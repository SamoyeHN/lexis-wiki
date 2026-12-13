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


def test_wsd_prompt_omits_pos_check_for_single_pos_and_meta_pos():
    prompts = []

    def capture_llm(prompt, _model):
        prompts.append(prompt)
        return "A"

    arbiter = WsdArbiter(llm_caller=capture_llm)

    # Single grammatical POS -> omits POS constraint and legacy contradictory bias
    arbiter.disambiguate("move on", "Let us move on the plan.", _sample_candidates())
    assert len(prompts) == 1
    p1 = prompts[0]
    assert "Prefer core general senses" not in p1
    assert "MANDATORY PART-OF-SPEECH" not in p1
    assert "GRAMMATICAL PART-OF-SPEECH" not in p1
    assert "grammatical role" not in p1
    assert "is used as a" not in p1
    assert "Choose the single option whose meaning best explains how 'move on' is used in the target sentence." in p1

    # Meta-POS tags (collocation + literal) -> not treated as grammatical multi-POS
    meta_cands = [
        {"pos": "collocation", "definition": "everything being considered"},
        {"pos": "literal", "definition": "an entire physical object"},
    ]
    arbiter.disambiguate("the whole thing", "Consider the whole thing carefully.", meta_cands)
    assert len(prompts) == 2
    p2 = prompts[1]
    assert "GRAMMATICAL PART-OF-SPEECH" not in p2
    assert "grammatical role" not in p2


def test_wsd_prompt_includes_concise_pos_hint_for_multi_grammatical_pos():
    prompts = []

    def capture_llm(prompt, _model):
        prompts.append(prompt)
        return "A"

    arbiter = WsdArbiter(llm_caller=capture_llm)
    multi_cands = [
        {"pos": "noun", "definition": "a written record"},
        {"pos": "verb", "definition": "to write down or store sound or information"},
    ]

    arbiter.disambiguate("record", "They kept a careful record.", multi_cands)
    arbiter.disambiguate("record", "They kept a careful record.", multi_cands, target_pos="noun")

    assert len(prompts) == 2
    assert "- Match the grammatical role of 'record' in the sentence (noun, verb)." in prompts[0]
    assert "- 'record' is used as a noun here; choose a matching sense." in prompts[1]

