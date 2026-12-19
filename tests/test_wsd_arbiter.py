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
    assert "going downwards rather than across" in defs or "going from top to bottom" in defs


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


def test_esteem_inflected_ed_not_locked_to_mistagged_noun_pos():
    sent = (
        "Cities like Birmingham, Liverpool, Bristol and Manchester had their own universities, "
        "but these were not as esteemed as Oxbridge and in 1963 a new wave of universities was founded."
    )
    cands_mistagged = LinguisticEngine.build_top_k_vocab_candidates("esteem", sent, pos="noun")
    assert len(cands_mistagged) >= 2
    poses_mistagged = {str(c.get("pos") or "").strip().lower() for c in cands_mistagged}
    assert "verb" in poses_mistagged
    defs_mistagged = " ".join(str(c.get("definition") or "").lower() for c in cands_mistagged)
    assert "respect and admire" in defs_mistagged

    cands_open = LinguisticEngine.build_top_k_vocab_candidates("esteem", sent, pos=None)
    assert any(
        str(c.get("pos") or "").strip().lower() == "verb"
        and "respect and admire" in str(c.get("definition") or "").lower()
        for c in cands_open
    )


def test_cross_pos_recall_supports_inflected_s_forms_via_extractor():
    prompts = []

    sent = "Officials have repeated claims that the new policy disputes older findings."
    orig_disamb = LinguisticEngine.disambiguate_via_llm.__func__

    @classmethod
    def spy_disamb(cls, item_name, sentence, candidates, **kwargs):
        prompts.append((item_name, [str(c.get("pos") or "").lower() for c in candidates]))
        return 0

    LinguisticEngine.disambiguate_via_llm = spy_disamb
    try:
        LinguisticEngine.extract_deterministic_vocabulary(
            sent,
            syllabus_vocab=["dispute"],
            target_count=1,
            enable_llm_disambiguation=True,
        )
    finally:
        LinguisticEngine.disambiguate_via_llm = classmethod(orig_disamb)

    dispute_calls = [p for p in prompts if p[0].lower() == "dispute"]
    assert dispute_calls, "Expected inflected 'disputes' to trigger Cross-POS recall and WSD arbitration"
    assert set(dispute_calls[0][1]) <= {"noun", "verb"}


def test_soft_constraints_retained_for_llm_while_missing_particle_pruned():
    # 1. 'obtain' retains both verb senses (soft transitivity does not hide sense 1 from WsdArbiter)
    cands_obtain = LinguisticEngine.build_top_k_vocab_candidates(
        "obtain",
        "If no other safe supply can be obtained, tap water is generally safe to drink.",
        pos="verb",
        k=8,
    )
    assert len(cands_obtain) == 2
    assert "to get something" in cands_obtain[0]["definition"].lower()

    # 2. 'fascination' after 'an' still retains [uncountable] senses rather than dropping them
    cands_fasc = LinguisticEngine.build_top_k_vocab_candidates(
        "fascination",
        "This organic process is of an indescribable fascination.",
        pos="noun",
        k=8,
    )
    assert len(cands_fasc) >= 2

    # 3. Missing phrasal verb particles ('pipe down', 'pipe in', 'pipe up') ARE still hard-pruned
    cands_pipe = LinguisticEngine.build_top_k_vocab_candidates(
        "pipe",
        "Water is piped from the reservoir to the town.",
        pos="verb",
        k=12,
    )
    defs_pipe = " ".join(str(c.get("definition") or "").lower() for c in cands_pipe)
    assert "pipe down" not in defs_pipe
    assert "suddenly say something" not in defs_pipe


def test_is_locked_np_does_not_block_prenominal_modifiers():
    calls = []
    sent = "Security officers inspected a suspect package left near the gate."
    orig_disamb = LinguisticEngine.disambiguate_via_llm.__func__

    @classmethod
    def spy_disamb(cls, item_name, sentence, candidates, **kwargs):
        calls.append((item_name, [str(c.get("pos") or "").lower() for c in candidates]))
        return 0

    LinguisticEngine.disambiguate_via_llm = spy_disamb
    try:
        LinguisticEngine.extract_deterministic_vocabulary(
            sent,
            syllabus_vocab=["suspect"],
            target_count=1,
            enable_llm_disambiguation=True,
        )
    finally:
        LinguisticEngine.disambiguate_via_llm = classmethod(orig_disamb)

    suspect_calls = [c for c in calls if c[0].lower() == "suspect"]
    assert suspect_calls, "Expected 'a suspect package' not to lock 'suspect' away from WsdArbiter"
    assert "adjective" in suspect_calls[0][1]


def test_wordnet_selectional_restriction_penalty_is_soft_capped():
    score = LinguisticEngine._score_adjective_selectional_restriction(
        "acute",
        "an acute angle is less than 90 degrees",
        "crisis",
    )
    assert score == -25.0


def test_plural_headword_merges_singular_lemma_into_wsd_pool():
    calls = []
    sent = "It is a world of red sandy deserts (hence its name -- the Red Planet), cloudless skies, savage sandstorms."
    orig_disamb = LinguisticEngine.disambiguate_via_llm.__func__

    @classmethod
    def spy_disamb(cls, item_name, sentence, candidates, **kwargs):
        defs = [str(c.get("definition") or "") for c in candidates]
        calls.append((item_name, defs))
        for idx, d in enumerate(defs):
            if "sand" in d.lower() or "dry" in d.lower() or "rain" in d.lower():
                return idx
        return 0

    LinguisticEngine.disambiguate_via_llm = spy_disamb
    try:
        items = LinguisticEngine.extract_deterministic_vocabulary(
            sent,
            syllabus_vocab=["deserts"],
            target_count=1,
            enable_llm_disambiguation=True,
        )
    finally:
        LinguisticEngine.disambiguate_via_llm = classmethod(orig_disamb)

    desert_calls = [c for c in calls if c[0].lower() == "deserts"]
    assert desert_calls, "Expected plural 'deserts' to merge singular 'desert' into WsdArbiter pool"
    joined_defs = " || ".join(desert_calls[0][1]).lower()
    assert "to be punished" in joined_defs or "what somebody deserves" in joined_defs
    assert "sand" in joined_defs or "dry" in joined_defs
    assert items and items[0]["word"] == "desert"


def test_locked_np_activates_for_plural_surface_form_and_excludes_verb():
    calls = []
    sent = "How's the weather in your country now? Let us know in the comments."
    orig_disamb = LinguisticEngine.disambiguate_via_llm.__func__

    @classmethod
    def spy_disamb(cls, item_name, sentence, candidates, **kwargs):
        poses = [str(c.get("pos") or "").strip().lower() for c in candidates]
        calls.append((item_name, poses))
        return 0

    LinguisticEngine.disambiguate_via_llm = spy_disamb
    try:
        items = LinguisticEngine.extract_deterministic_vocabulary(
            sent,
            syllabus_vocab=["comment"],
            target_count=1,
            enable_llm_disambiguation=True,
        )
    finally:
        LinguisticEngine.disambiguate_via_llm = classmethod(orig_disamb)

    comment_calls = [c for c in calls if c[0].lower() == "comment"]
    # OALD 10 has 2 distinct noun senses for `comment`; verb MUST be excluded.
    assert all(p == "noun" for _, pos_list in comment_calls for p in pos_list), comment_calls
    assert items and items[0]["word"] == "comment"
    assert items[0]["part_of_speech"] == "noun"
    assert "opinion" in items[0]["definition"].lower()


def test_lexical_distractor_proposer_enforces_hyphen_symmetry_for_hyphenated_targets():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    sk_hyphen = {
        "target_word": "stand-by",
        "part_of_speech": "noun",
        "anchor_type": "prep",
        "cloze_slot_frame": "If you're leaving your computer for a while, put it on ____.",
        "distractor_mechanisms": {},
        "base_headword": "stand-by",
    }
    captured_prompts = []

    def fake_llm(messages):
        captured_prompts.append(messages[1]["content"])
        return '{"items": [{"id": 1, "word": "stand-by", "siblings": [{"word": "network"}, {"word": "set-up"}, {"word": "add-on"}, {"word": "follow-up"}, {"word": "profile"}]}]}'

    proposer = LexicalDistractorProposer(LinguisticEngine, llm_client=fake_llm)
    eligible = proposer._collect_eligible([sk_hyphen], "A2")
    assert len(eligible) == 1
    assert eligible[0]["target_word"] == "stand-by"
    assert eligible[0]["is_hyphen_target"] is True

    raw_resp = proposer._call_llm(eligible)
    assert captured_prompts and "hyphenated" in captured_prompts[0].lower()

    survivors = proposer._filter_candidates(
        raw_resp["items"][0]["siblings"],
        eligible[0],
        banned=set(),
        batch_used=Counter(),
        passage_level="A2",
    )
    assert len(survivors) == 3
    assert all("-" in s for s in survivors), f"Expected all hyphenated survivors, got {survivors}"
    assert "network" not in survivors and "profile" not in survivors


def test_canonicalize_nonstandard_hyphen_to_ldoce_headword_and_preserve_true_hyphen():
    assert LinguisticEngine.text_contains_form(
        "If you're leaving your computer for a while, put it on stand-by.", "standby"
    ) is True
    assert LinguisticEngine.text_contains_form("waste-prone", "prone") is False

    items_standby = LinguisticEngine.extract_deterministic_vocabulary(
        "If you're leaving your computer for a while, put it on stand-by.",
        syllabus_vocab=["stand-by"],
        target_count=1,
        enable_llm_disambiguation=False,
    )
    assert items_standby and items_standby[0]["word"] in ("standby", "stand-by")
    assert "stand-by" in items_standby[0]["quoted_sentence"].lower()

    items_parttime = LinguisticEngine.extract_deterministic_vocabulary(
        "She works a part-time job at the local library.",
        syllabus_vocab=["part-time"],
        target_count=1,
        enable_llm_disambiguation=False,
    )
    assert items_parttime and items_parttime[0]["word"] == "part-time"


def test_lexical_distractor_proposer_bans_tokens_already_in_stem_frame():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    sk = {
        "target_word": "recycle",
        "part_of_speech": "verb",
        "anchor_type": "object",
        "cloze_slot_frame": "... ____ waste materials in",
        "distractor_mechanisms": {},
        "base_headword": "recycle",
    }
    proposer = LexicalDistractorProposer(LinguisticEngine)
    eligible = proposer._collect_eligible([sk], "A2")
    assert len(eligible) == 1
    survivors = proposer._filter_candidates(
        [{"word": "burn"}, {"word": "waste"}, {"word": "ignore"}, {"word": "discard"}],
        eligible[0],
        banned=set(),
        batch_used=Counter(),
        passage_level="A2",
    )
    assert "waste" not in survivors
    assert survivors == ["burn", "ignore", "discard"]




