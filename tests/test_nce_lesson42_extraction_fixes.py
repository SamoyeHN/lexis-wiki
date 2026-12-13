"""Regression tests for systemic NCE Book 4 Lesson 42 extraction fixes."""

from librarian.grammar_patterns import GrammarPatternEngine
from librarian.linguistics import LinguisticEngine


def test_card_example_rejects_hyphenated_noun_and_bare_infinitive_verb():
    ex_stand_up = LinguisticEngine.ensure_distinct_example(
        "stand up",
        "phrasal verb",
        "Mark used to do stand-up at Roxy's Bar.",
        "One, for instance, consisted of rods of various lengths and thicknesses which would stand up on end like ninepins.",
    )
    assert ex_stand_up != "Mark used to do stand-up at Roxy's Bar."
    assert "stand-up" not in ex_stand_up.lower()

    ex_quake = LinguisticEngine.ensure_distinct_example(
        "quake",
        "noun",
        "The explosion made the whole house quake.",
        "The ideal to be aimed at was to devise an instrument that could record with a pen on paper, the movements of the ground or of the table as the quake passed by.",
    )
    assert ex_quake != "The explosion made the whole house quake."


def test_hostless_preposition_initial_fragment_of_a_shock_vetoed():
    text = (
        "Thus the rods, by falling, and by the direction in which they fell, "
        "recorded for the slumbering scientist the strength of a shock that was too weak "
        "to waken him, and the direction from which it came."
    )
    exprs = LinguisticEngine.extract_deterministic_expressions(
        text,
        target_count=5,
        enable_llm_disambiguation=False,
    )
    formulas = [str(e.get("word") or "").lower() for e in exprs]
    assert all("of a shock" not in f for f in formulas), f"Unexpected fragment: {formulas}"


def test_progressive_while_rejected_from_concession_clausal():
    nlp = LinguisticEngine.get_spacy()
    gp = GrammarPatternEngine.get_engine(nlp)

    temporal_while = (
        "As long as all was still, the pen drew a straight line, "
        "but while the drum was being shaken, the line that the pen was drawing wriggled from side to side."
    )
    matches_temp = [m["pattern_id"] for m in gp.match_sentence(nlp(temporal_while))]
    assert "concession_clausal" not in matches_temp

    concessive_while = "While this method is simple, it cannot record vertical vibrations."
    matches_conc = [m["pattern_id"] for m in gp.match_sentence(nlp(concessive_while))]
    assert "concession_clausal" in matches_conc


def test_wriggle_spacy_false_passive_locks_intransitive_sense():
    e = LinguisticEngine.get_ldoce_entry("wriggle") or {}
    assert e and e.get("senses")
    quote = (
        "As long as all was still, the pen drew a straight line, "
        "but while the drum was being shaken, the line that the pen was drawing wriggled from side to side."
    )
    idx = LinguisticEngine._lock_sense(e, quote=quote, target_pos="verb")
    assert idx == 0
    assert "intransitive" in str(e["senses"][idx].get("grammar") or "").lower()


def test_so_that_purpose_clause_not_misrouted_to_cleft_focus():
    q = (
        "It is then left completely undisturbed with plenty of food and water "
        "so that it can absorb the atmosphere of its new home and see that nothing "
        "particularly alarming is happening to its companions."
    )
    prof = LinguisticEngine.match_cobuild_grammar_profile(
        "[Main Clause] + so that + [Purpose Clause]",
        q,
        category="Logic & Stance",
        pattern_id="",
    )
    assert prof.get("profile_key") == "purpose_infinitive_adjunct"


def test_vocab_card_enrichment_rejects_non_headword_patterns_and_collocations():
    enr_seldom = LinguisticEngine.get_vocab_card_enrichment(
        "seldom", pos="adverb", quote="seldom afterwards uses it"
    )
    assert "very often" not in str(enr_seldom.get("collocations") or "").lower()
    assert "*don't*" not in str(enr_seldom.get("pattern_note") or "").lower()

    enr_severe = LinguisticEngine.get_vocab_card_enrichment(
        "severe", pos="adjective", quote="If it were severe, they all fell."
    )
    assert "*serious*" not in str(enr_severe.get("pattern_note") or "").lower()


def test_passive_set_phrase_triggers_allow_none_arbitration(monkeypatch):
    seen_calls = []

    def fake_disambiguate(
        cls,
        item_name,
        sentence,
        candidates,
        model=None,
        discourse_context="",
        target_pos=None,
        allow_none=False,
        none_label=None,
    ):
        seen_calls.append((item_name, allow_none))
        if "be taken with" in str(item_name).lower():
            return -1
        return 0

    monkeypatch.setattr(LinguisticEngine, "disambiguate_via_llm", classmethod(fake_disambiguate))
    q = (
        "Such extreme cases must probably be taken with a grain of salt, "
        "but they do underline the general principle that the relationship "
        "between elephant and mahout is the key to successful training."
    )
    exprs = LinguisticEngine.extract_deterministic_expressions(
        q,
        target_count=5,
        enable_llm_disambiguation=True,
    )
    assert any("be taken with" in str(name).lower() and allow for name, allow in seen_calls)
    assert all("be taken with" not in str(e.get("word") or "").lower() for e in exprs)


def test_vocab_selection_rerank_preserves_full_passage_marks_awl_and_filters_a1_a2(monkeypatch):
    import json
    from librarian.llm import LLMClient

    captured_messages = []

    def fake_chat(self, messages, **kwargs):
        captured_messages.append(messages)
        return json.dumps({"selected": ["component", "horizontal"]})

    monkeypatch.setattr(LLMClient, "chat", fake_chat)

    filler_words = [
        "vibration", "apparatus", "slumber", "longitudinal", "transverse",
        "rotate", "waken", "wriggle", "situate", "quake",
        "rigid", "interior", "delicate", "devise", "unstable",
        "particle", "precisely", "interval", "severe", "principle",
        "underline", "assign", "undertake", "soothe", "economical",
    ]
    cands = [
        {"word": "everyday", "pos": "adjective", "cefr": "A1"},
        {"word": "metal", "pos": "noun", "cefr": "A2"},
        {"word": "component", "pos": "noun", "cefr": "B2"},
        {"word": "horizontal", "pos": "adjective", "cefr": "B2"},
    ] + [{"word": w, "pos": "noun", "cefr": "B2"} for w in filler_words]

    long_passage = ("Opening scientific background sentence. " * 90) + " TAIL_MARKER_PARAGRAPH"
    assert len(long_passage) > 3000

    res = LinguisticEngine._rerank_vocab_candidates_via_llm(
        long_passage,
        cands,
        target_count=20,
        passage_cefr="B2",
        enable_llm_selection=True,
    )
    assert len(captured_messages) == 1
    user_msg = captured_messages[0][1]["content"]
    assert "TAIL_MARKER_PARAGRAPH" in user_msg
    assert "component (noun, B2, AWL)" in user_msg
    assert "everyday" not in user_msg
    assert "metal" not in user_msg
    assert [r["word"] for r in res[:2]] == ["component", "horizontal"]
    assert len(res) == len(cands)


def test_spatial_prep_set_phrase_triggers_allow_none_arbitration(monkeypatch):
    seen_calls = []

    def fake_disambiguate(
        cls,
        item_name,
        sentence,
        candidates,
        model=None,
        discourse_context="",
        target_pos=None,
        allow_none=False,
        none_label=None,
    ):
        seen_calls.append((item_name, allow_none, none_label))
        if "on the surface" in str(item_name).lower():
            return -1
        return 0

    monkeypatch.setattr(LinguisticEngine, "disambiguate_via_llm", classmethod(fake_disambiguate))
    q = (
        "An ocean wave passing through deep water causes a particle on the surface "
        "to move in a roughly circular orbit."
    )
    exprs = LinguisticEngine.extract_deterministic_expressions(
        q,
        target_count=5,
        enable_llm_disambiguation=True,
    )
    assert any(
        "on the surface" in str(name).lower() and allow is True
        for name, allow, _lbl in seen_calls
    )
    assert all("on the surface" not in str(e.get("word") or "").lower() for e in exprs)


def test_auxiliary_wrapped_expression_dedup_blocks_have_heard_of_and_hear_of():
    text = (
        "I have heard of writers who read nothing but their own books. "
        "I never heard of anyone making a skeleton."
    )
    exprs = LinguisticEngine.extract_deterministic_expressions(
        text,
        target_count=6,
        enable_llm_disambiguation=False,
    )
    forms = [str(e.get("word") or "").lower() for e in exprs]
    heard_variants = [f for f in forms if "hear" in f]
    assert len(heard_variants) <= 1, f"Duplicate hear/heard expressions: {forms}"


def test_narrow_ing_adjective_merges_base_verb_senses_for_wsd(monkeypatch):
    seen_candidates = []

    def fake_disambiguate(
        cls,
        item_name,
        sentence,
        candidates,
        model=None,
        discourse_context="",
        target_pos=None,
        allow_none=False,
        none_label=None,
    ):
        seen_candidates.append((item_name, candidates))
        for i, c in enumerate(candidates):
            if c.get("_promoted_headword") == "advance":
                return i
        return 0

    monkeypatch.setattr(LinguisticEngine, "disambiguate_via_llm", classmethod(fake_disambiguate))
    text = (
        "An ocean wave passing through deep water causes a particle on the surface "
        "to move in a roughly circular orbit, drawing the particle first towards the advancing wave."
    )
    vocab = LinguisticEngine.extract_deterministic_vocabulary(
        text,
        syllabus_vocab=["advancing"],
        target_count=1,
        enable_llm_disambiguation=True,
    )
    assert seen_candidates, "Expected disambiguate_via_llm to be called for advancing + advance"
    defs = " ".join(str(c.get("definition") or "").lower() for c in seen_candidates[0][1])
    assert "growing older" in defs
    assert any(c.get("_promoted_headword") == "advance" for c in seen_candidates[0][1])
    assert len(vocab) == 1
    assert vocab[0]["word"] == "advance"
    assert vocab[0]["part_of_speech"] == "verb"
