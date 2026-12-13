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
