"""Regression tests for syntactic slot-slicing integrity in derive_cloze_slot_frame_from_example."""

import re

from librarian.linguistics import LinguisticEngine


def test_object_complement_noun_preserves_governing_verb_and_article():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Alan found the constant noise of the traffic an annoyance.",
        "annoyance",
        "annoyance",
        "noun",
        has_mixed_vc_initials=True,
    )
    assert frame == "... found [something] a(n) ____"


def test_mixed_vc_adjective_uses_neutral_article_not_a_very():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The next day the union voted to begin an indefinite strike.",
        "indefinite",
        "indefinite",
        "adj",
        has_mixed_vc_initials=True,
    )
    assert frame == "... begin a(n) ____ strike"
    assert "a very" not in frame


def test_base_verb_preserves_infinitive_to():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "We expect to triple our profits next year.",
        "triple",
        "triple",
        "verb",
        verb_form_tag="VB",
    )
    assert frame == "... to ____ [someone's] profits"


def test_predicate_adjective_preserves_finite_auxiliary():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "About a hundred species are becoming extinct every day.",
        "extinct",
        "extinct",
        "adj",
        is_copula_adj=True,
    )
    assert frame == "... species are becoming ____"


def test_treaty_preserves_verb_article_and_preposition():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "He was instructed to negotiate a treaty with France.",
        "treaty",
        "treaty",
        "noun",
        has_mixed_vc_initials=True,
    )
    assert frame is not None
    assert "negotiate a(n) ____ with" in frame


def test_compulsory_preserves_attributive_collocation():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Compulsory education was introduced in 1870.",
        "compulsory",
        "compulsory",
        "adj",
        has_mixed_vc_initials=True,
    )
    assert frame == "... ____ education"


def test_copular_subject_noun_preserves_be_complement():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "If you live in an area where burglary is common, it may be worth investing in an alarm system.",
        "burglary",
        "burglary",
        "noun",
        is_pure_uncountable_target=True,
    )
    assert frame == "... ____ is common"


def test_passive_agent_by_noun_preserved():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The acquisition of the 61 Gateway stores was approved by shareholders.",
        "shareholders",
        "shareholder",
        "noun",
        is_plural_noun=True,
    )
    assert frame == "... approved by ____"


def test_exemplar_preposition_like_preserved():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "luxuries like chocolate and perfume",
        "luxuries",
        "luxury",
        "noun",
        is_plural_noun=True,
    )
    assert frame is not None
    assert "____ like chocolate" in frame


def test_compound_modifier_noun_preserves_head_noun():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Seeed gives you the tools from hardware to crowdfunding services to bring your concept to life.",
        "crowdfunding",
        "crowdfunding",
        "noun",
        is_pure_uncountable_target=True,
    )
    assert frame == "... ____ services"


def test_roundtrip_gate_rejects_malformed_and_accepts_valid_frames():
    ok_n, r_n = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... found [something] a(n) ____", "annoyance", "noun")
    assert ok_n and not r_n

    bad_det, r_det = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... the a ____", "treaty", "noun")
    assert not bad_det and "double determiner" in r_det

    bad_very, r_very = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... begin a very ____ strike", "indefinite", "adj")
    assert not bad_very and "residual 'a very ____'" in r_very

    bad_v, r_v = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... the ____", "triple", "verb")
    assert not bad_v and "verb target directly after determiner" in r_v

    bad_vbg, r_vbg = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... species becoming ____", "extinct", "adj")
    assert not bad_vbg and "aux-less progressive participle before target" in r_vbg


def test_extract_verb_gramexa_valency_and_pos_exclusion():
    v_struggle = LinguisticEngine._extract_verb_gramexa_valency(
        {"gramexa": ["struggle to do something", "struggle with", "struggle for"]},
        "struggle",
    )
    assert v_struggle["takes_to_inf"] is True
    assert v_struggle["bound_preps"] == ["with", "for"]

    v_resist = LinguisticEngine._extract_verb_gramexa_valency(
        {"gramexa": ["cannot resist (doing) something"]},
        "resist",
    )
    assert v_resist["takes_gerund"] is True

    v_pledge = LinguisticEngine._extract_verb_gramexa_valency(
        {"gramexa": ["make a pledge", "pledge to do something"]},
        "pledge",
    )
    assert v_pledge["takes_to_inf"] is True
    assert v_pledge["bound_preps"] == []


def test_bare_verb_example_upgraded_by_gramexa_valency():
    f_inf = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She struggled.",
        "struggled",
        "struggle",
        "verb",
        verb_form_tag="VBD",
        locked_sense={"gramexa": ["struggle to do something"]},
    )
    assert f_inf == "... she ____ to [verb]"

    f_prep = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "They protested.",
        "protested",
        "protest",
        "verb",
        verb_form_tag="VBD",
        locked_sense={"gramexa": ["protest against"]},
    )
    assert f_prep == "... they ____ against"


def test_incidental_adverb_not_sliced_as_verb_complement():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Richard's jokes make you groan rather than laugh.",
        "groan",
        "groan",
        "verb",
        verb_form_tag="VB",
    )
    assert frame is not None
    assert not frame.endswith("rather")


def test_groan_pron_subject_before_vb_preserves_you_and_gramexa_prep():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Richard's jokes make you groan rather than laugh.",
        "groan",
        "groan",
        "verb",
        verb_form_tag="VB",
        patient_ontology_slot="[situation/event, e.g. the sound]",
        locked_sense={"gramexa": ["groan with"]},
    )
    assert frame == "... you ____ with"
    assert "rather" not in frame
    assert "the sound" not in frame


def test_uncountable_contrast_uses_neutral_article_not_each():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "They tried to agree an agenda for the meeting.",
        "agenda",
        "agenda",
        "noun",
        has_mixed_vc_initials=True,
        has_uncountable_contrast_foil=True,
    )
    assert frame == "... agree a(n) ____ for the meeting"
    assert "each ____" not in frame


def test_pre_nominal_prepositions_preserved_across_noun_constructions():
    assert "on ____" in LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Don't leave the television on stand-by overnight, as it still uses electricity.",
        "stand-by", "stand-by", "noun", anchor="on", anchor_type="prep",
    )
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Skilled workers are in high demand.",
        "demand", "demand", "noun", anchor="in", anchor_type="prep",
    ) == "... in high ____"
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "They tried in vain to open the door.",
        "vain", "vain", "noun", anchor="in", anchor_type="prep",
    ) == "... in ____ to open"
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She works well under heavy pressure.",
        "pressure", "pressure", "noun", anchor="under", anchor_type="prep",
    ) == "... under heavy ____"


def test_verb_quantitative_ner_slots_and_dobj_of_preservation():
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The crowd swelled to around 10,000.",
        "swelled", "swell", "verb", anchor="to", anchor_type="prep", verb_form_tag="VBD",
    ) == "... ____ to [number/amount]"
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "We had to pay £200 for the repairs.",
        "pay", "pay", "verb", anchor="for", anchor_type="prep", verb_form_tag="VB",
    ) == "... to ____ [amount of money] for"
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Prices increased by 15% last year.",
        "increased", "increase", "verb", anchor="by", anchor_type="prep", verb_form_tag="VBD",
    ) == "... ____ by [percentage/amount]"
    assert LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Large numbers of refugees have swollen the ranks of the unemployed.",
        "swollen", "swell", "verb", anchor="ranks", anchor_type="object", verb_form_tag="VBN",
    ) == "... have ____ the ranks of"


def test_five_source_subject_gate_and_sense_example_priority():
    assert LinguisticEngine._is_complete_finite_sentence(
        "Told him he didn't want to accept hospitality from patrons."
    ) is False
    assert LinguisticEngine._is_complete_finite_sentence(
        "The crowd swelled to around 10,000."
    ) is True

    raw = open("wiki/Book_1_Unit_6_Passage_A/extractions/Book_1_Unit_6_Passage_A_vocabulary.md").read()
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        raw, target_count=10, multi_word_ratio=0.0, passage_level="A2"
    )
    hosp = next((s for s in skels if s["target_word"].lower() == "hospitality"), None)
    assert hosp is not None
    ex_low = (hosp.get("authentic_example") or "").lower()
    assert "told him" not in ex_low
    assert "cuckolding" not in ex_low
    assert "patrons" not in ex_low
    assert "accept ____ from patrons" not in (hosp.get("cloze_slot_frame") or "").lower()


def test_authentic_indefinite_article_preserved_for_uncountable_sense():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The show is a celebration of new young talent.",
        "celebration",
        "celebration",
        "noun",
        is_pure_uncountable_target=True,
    )
    assert frame == "... is a ____ of new young talent"


def test_bare_plural_existential_and_countability_preserve_zero_article():
    # Existential 'there are' + pre-nominal adjective must preserve 'intelligent' and never inject 'the'
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Are there intelligent beings on other planets?",
        "beings",
        "being",
        "noun",
        is_plural_noun=True,
    )
    assert frame == "... there are intelligent ____ on other planets"
    assert "the ____" not in frame

    # Bare plural with uncountable contrast foil must NOT inject synthetic 'several' or 'the'
    frame_contrast = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She offered useful suggestions for the report.",
        "suggestions",
        "suggestion",
        "noun",
        is_plural_noun=True,
        has_uncountable_contrast_foil=True,
    )
    assert frame_contrast == "... offered useful ____ for the report"
    assert "several" not in frame_contrast
    assert "the ____" not in frame_contrast


def test_pronoun_object_psych_verb_preserves_stimulus_subject():
    f_fasc = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The idea of travelling through time fascinated him.",
        "fascinated",
        "fascinate",
        "verb",
        verb_form_tag="VBD",
    )
    assert f_fasc == "... the idea ____ [person/group]"

    f_ast = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Her reply astonished me.",
        "astonished",
        "astonish",
        "verb",
        verb_form_tag="VBD",
    )
    assert f_ast == "... her reply ____ [person/group]"

    f_puz = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "He was puzzled by the reactions to his remark.",
        "puzzled",
        "puzzle",
        "verb",
        verb_form_tag="VBN",
    )
    assert f_puz == "... was ____ by the reactions"


def test_compound_passive_auxiliary_chain_preserved_for_vbn():
    cases = [
        ("Her body had been almost entirely devoured by the disease.", "devoured", "devour", "had been ____"),
        ("The policy has been widely criticized by experts.", "criticized", "criticize", "has been ____"),
        ("The bridge will be carefully inspected by engineers.", "inspected", "inspect", "will be ____"),
        ("A new bridge is being actively built by the city.", "built", "build", "is being ____"),
        ("The letters would have been completely destroyed by fire.", "destroyed", "destroy", "would have been ____"),
        ("All equipment must be thoroughly checked before use.", "checked", "check", "must be ____"),
        ("The building was damaged and eventually demolished by the storm.", "demolished", "demolish", "was ____"),
        ("The report needs to be thoroughly reviewed before Friday.", "reviewed", "review", "to be ____"),
    ]
    for ex, tgt, base, expected_sub in cases:
        f = LinguisticEngine.derive_cloze_slot_frame_from_example(
            ex, tgt, base, "verb", verb_form_tag="VBN"
        )
        assert f is not None and expected_sub in f, f"{ex} -> {f} (expected {expected_sub})"


def test_transitive_dobj_not_skipped_before_prep_and_plural_noun_drops_singular_copula():
    for ex in (
        "I got it at a fraction of the original price.",
        "I got these shoes at a fraction of the original price.",
    ):
        f = LinguisticEngine.derive_cloze_slot_frame_from_example(
            ex, "fraction", "fraction", "noun", has_mixed_vc_initials=True
        )
        assert f == "... at a(n) ____ of the original price", f"{ex} -> {f}"
        assert "got at" not in f

    f_eat_sg = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "I'm not a big meat eater.", "eater", "eater", "noun"
    )
    assert f_eat_sg == "... a big meat ____", f_eat_sg
    assert "am " not in f_eat_sg

    f_eat = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "I'm not a big meat eater.", "eaters", "eater", "noun", is_plural_noun=True
    )
    assert f_eat == "... big meat ____", f_eat
    assert "am " not in f_eat
    ok, reasons = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... am big meat ____", "eaters", "noun"
    )
    assert ok is False
    assert any("singular copula before plural noun" in r for r in reasons)


def test_contiguous_span_slicing_eliminates_distance_and_synthetic_heuristics():
    # 1. Branch 4e intervening object guard: must not skip 'it' to emit 'put in ____'
    f_put = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She put it in the drawer.", "drawer", "drawer", "noun"
    )
    assert f_put == "... in the ____", f_put
    assert "put in" not in f_put

    # 2. Branch 4e negation preservation: must not drop 'not' between copula and adj
    f_neg = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Prices are not subject to change.", "change", "change", "noun"
    )
    assert f_neg == "... are not subject to ____", f_neg

    # 3. Branch 4e no synthetic 'is ' when no copula exists
    f_open = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Open to criticism, the director listened carefully.", "criticism", "criticism", "noun"
    )
    assert f_open == "... open to ____", f_open
    assert "is open to" not in f_open

    # 4. Verb amod must not fabricate synthetic 'the <noun> was ____'
    f_amod = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The shattered vase lay on the floor.", "shattered", "shatter", "verb"
    )
    if f_amod is not None:
        assert "vase was ____" not in f_amod

    # 5. Adverb blind-neighbor elimination: parenthetical adverb must not grab cross-comma neighbors
    f_adv = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "We left, sadly, before the end.", "sadly", "sadly", "adv"
    )
    if f_adv is not None:
        assert "before" not in f_adv and "left" not in f_adv


def test_phrase_adj_and_4d_cleanup_regressions():
    # 1. Branch 4d negation preservation via contiguous span rendering
    f_rumor = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The rumor is not true.", "rumor", "rumor", "noun"
    )
    assert f_rumor == "... the ____ is not true", f_rumor

    # 2. _slice_adj_slot must not emit synthetic '... the ____ [noun]' fallback
    f_adj = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Happy, she smiled.", "happy", "happy", "adj"
    )
    assert f_adj != "... the ____ [noun]"

    # 3. _slice_phrase_slot uses is_human_noun rather than hardcoded student/teacher list
    f_vol = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The volunteers were equipped with radios.", "be equipped with", "be equipped with", "phrase"
    )
    assert f_vol is not None and "[someone, e.g. volunteers]" in f_vol, f_vol


def test_possessive_sv_agreement_and_wh_object_anchor_guards():
    # 1. Possessive 's in common-noun subject preserved verbatim; person PROPN possessive maps to [someone's]
    f_und = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The president's speech repeatedly underscored the progress that has been made.",
        "underscored",
        "underscore",
        "verb",
        verb_form_tag="VBD",
    )
    assert f_und is not None
    assert "president speech" not in f_und and "their speech" not in f_und
    assert "the president's speech ____ the progress" in f_und, f_und

    f_jim = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Jim's voice became aggressive.",
        "aggressive",
        "aggressive",
        "adj",
    )
    assert f_jim == "... [someone's] voice became ____", f_jim

    # 2. Singular target noun must not receive bare/plural verb frame ('... ____ happen');
    #    V + prep + N pattern ('charged with burglary') detects pre-nominal prep direction and picks 'He was charged with burglary.'
    for ex_b in ("Most burglaries happen at night.", "When does a burglary happen?"):
        f_b = LinguisticEngine.derive_cloze_slot_frame_from_example(
            ex_b, "burglary", "burglary", "noun", is_plural_noun=False
        )
        assert f_b is None or "happen" not in f_b, f"{ex_b} -> {f_b}"
    ok_b, reasons_b = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... ____ happen", "burglary", "noun"
    )
    assert ok_b is False
    assert any("singular noun before plural/bare verb" in r for r in reasons_b)

    md_burglary = """## [[burglary]] noun B2 `[countable, uncountable]`
- **Definition**: the crime of getting into a building to steal things
- **Quoted Sentence**: Thus, essentially, she committed the crime of burglary and grabbed a full serving of food belonging to an innocent child.
- **Example Usage**: Burglaries have risen by 5%.
- **Collocations**: charged with burglary
- **Pattern**: *charged with burglary*
"""
    skels_b = LinguisticEngine.build_precomputed_target_skeletons(
        md_burglary, target_count=1, multi_word_ratio=0.0, passage_level="B1"
    )
    assert skels_b and skels_b[0]["cloze_slot_frame"] == "... was charged with ____", skels_b[0]["cloze_slot_frame"]

    f_red = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The man charged with burglary denied everything.", "burglary", "burglary", "noun"
    )
    assert f_red == "... charged with ____", f_red


def test_reflexive_pattern_preserved_across_person_inflection():
    entry = LinguisticEngine.get_ldoce_entry("accustom")
    assert entry is not None
    s0 = entry["senses"][0]
    win_ex, synced_pat, _ = LinguisticEngine.select_optimal_five_source_example(
        target_entry=entry,
        locked_sense=s0,
        t_s_idx=0,
        final_target="accustom",
        base_word="accustom",
        canonical_pos="verb",
        definition=s0.get("definition"),
        quote="It took a while to accustom myself to all the new rules.",
        anchor="to",
        anchor_type="prep",
        best_pattern="accustom yourself to something",
        current_example="It took a while to accustom myself to all the new rules.",
    )
    assert synced_pat == "accustom yourself to something", (win_ex, synced_pat)

    md_accustom = """## [[accustom]] verb B2 `[transitive]`
- **Definition**: to make yourself or someone else become used to a situation or place
- **Quoted Sentence**: He soon accustomed himself to the cold weather.
- **Example Usage**: It took a while to accustom myself to all the new rules.
- **Collocations**: accustom yourself to something
- **Pattern**: *accustom yourself to something*
"""
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        md_accustom, target_count=1, multi_word_ratio=0.0, passage_level="B1"
    )
    assert skels
    fr = skels[0]["cloze_slot_frame"]
    assert ("yourself" in fr or "oneself" in fr), fr
    assert "the situation" not in fr, fr


    # 3. Wh-/function pronoun object anchor must not emit '... ____ what' for causative psych-verb 'annoy'
    md_annoy = """## [[annoy]] verb A2 `[transitive]`
- **Definition**: to make someone feel slightly angry and unhappy about something
- **Quoted Sentence**: If the team had been a punctual one, it's likely that they would have been annoyed.
- **Example Usage**: What annoyed him most was that he had received no apology.
- **Collocations**: it annoys somebody when/how/that; got on his nerves
- **Pattern**: *it annoys somebody when/how/that*
"""
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        md_annoy, target_count=1, multi_word_ratio=0.0, passage_level="A2"
    )
    assert skels
    assert skels[0]["cloze_slot_frame"] != "... ____ what"
    assert skels[0]["cloze_slot_frame"] in ("... ____ [person/group]", "... ____ [someone]", "... ____ someone"), skels[0]["cloze_slot_frame"]


def test_station3_dobj_of_preserves_pobj_power():
    """Verb 3c `_dobj_of` must preserve its prepositional object (`positions of power`)."""
    fr = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Women are occupying more positions of power.",
        "occupying",
        "occupy",
        "verb",
        verb_form_tag="VBG",
    )
    assert fr is not None
    assert "positions of power" in fr, fr
    assert not fr.rstrip().endswith(" of"), fr


def test_station3_adj_amod_preserves_intervening_single_and_in_sight():
    """Adj `amod` must keep intervening `single` and trailing `in sight` without `a(n)` corruption."""
    fr = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "There was not a single solitary figure in sight.",
        "solitary",
        "solitary",
        "adj",
        has_mixed_vc_initials=True,
    )
    assert fr is not None
    assert "a single ____ figure in sight" in fr, fr
    assert "a(n)" not in fr, fr


def test_station3_adj_amod_preserves_governing_verb_with_trailing_prep():
    """Adj `amod` must keep governing verb `played` even when `head_n` has trailing `in ...`."""
    fr = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She played a pioneering role in the development of the vaccine.",
        "pioneering",
        "pioneering",
        "adj",
    )
    assert fr is not None
    assert "played a ____ role in" in fr, fr


def test_station3_verb3b_reflexive_beats_patient_ontology_slot():
    """Verb 3b `_mid_slot` must prioritize reflexive pronouns over `patient_ontology_slot`."""
    fr = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "It took a while to accustom myself to all the new rules.",
        "accustom",
        "accustom",
        "verb",
        anchor="to",
        anchor_type="prep",
        verb_form_tag="VB",
        patient_ontology_slot="[situation/event, e.g. the situation]",
    )
    assert fr is not None
    assert "oneself" in fr, fr
    assert "the situation" not in fr, fr


def test_station3_structural_pattern_borrows_vbn_passive_auxiliary():
    """Structural valency pattern for VBN passive must keep both left passive aux and right valency."""
    md_accustom_vbn = """## [[accustomed]] verb B2 `[transitive]`
- **Definition**: to make yourself or someone else become used to a situation or place
- **Quoted Sentence**: He was accustomed to working late at night.
- **Example Usage**: You will soon get accustomed to the job.
- **Collocations**: accustom yourself to something
- **Pattern**: *accustom yourself to something*
"""
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        md_accustom_vbn, target_count=1, multi_word_ratio=0.0, passage_level="B2"
    )
    assert skels
    fr = skels[0]["cloze_slot_frame"]
    assert "to [something]" in fr or "to [(doing) something]" in fr, fr
    assert re.search(r"\b(?:get|become|became|was|were|is|are|be|been)\s+____\b", fr), fr


def test_station3_pioneering_v_gov_keeps_trailing_prep_compact():
    """Adj `amod` with `v_gov` (`played`) must keep trailing `in` compact without appending `pcomp`."""
    fr = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She played a pioneering role in opening higher education to women.",
        "pioneering",
        "pioneering",
        "adj",
        has_mixed_vc_initials=True,
    )
    assert fr == "... played a(n) ____ role in", fr


def test_currency_symbol_glues_to_amount_and_possessive_noun_preserved():
    """Currency symbols must glue without space (£200) and noun possessives must stay verbatim."""
    fr_charity = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "They raised £200 for charity.",
        "charity",
        "charity",
        "noun",
    )
    assert fr_charity == "... raised £200 for ____", fr_charity

    fr_speech = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The president's speech was broadcast live on television.",
        "speech",
        "speech",
        "noun",
    )
    assert fr_speech is not None
    assert "the president's ____" in fr_speech.lower(), fr_speech
    assert "their ____" not in fr_speech.lower(), fr_speech


def test_predicative_adj_masks_person_propn_subject():
    """Predicative adj slicing must abstract PERSON proper nouns to `[someone]` instead of leaking names."""
    fr_harry = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Harry can be very charming.",
        "charming",
        "charming",
        "adj",
    )
    assert fr_harry == "... [someone] can be very ____", fr_harry

    fr_alan = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Alan was silent.",
        "silent",
        "silent",
        "adj",
    )
    assert fr_alan == "... [someone] was ____", fr_alan

    fr_rocks = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The rocks are slippery.",
        "slippery",
        "slippery",
        "adj",
    )
    assert fr_rocks == "... the rocks are ____", fr_rocks


def test_forbidden_dobj_returns_none_and_projects_same_sense_units_slash_alt():
    """Forbidden lexical dobj must not graft synthetic patient onto original subject; use same-sense units alt."""
    fr_raw = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "a 16-week premature baby who defied the odds and survived",
        "defied",
        "defy",
        "verb",
        verb_form_tag="VBD",
        forbidden_words={"odds"},
        patient_ontology_slot="[statement/opinion, e.g. the ban]",
    )
    assert fr_raw is None, fr_raw

    items = [
        {
            "word": "odds",
            "pos": "noun",
            "definition": "if two statements, descriptions, actions etc are at odds with each other, they are different although they should be the same",
            "quote": "The two messages are at odds with each other.",
        },
        {
            "word": "defied",
            "pos": "verb",
            "definition": "to not happen according to the principles you would expect",
            "quote": "I think that the messages we get from our environment seem to defy common sense.",
        },
    ]
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        items, target_count=2, multi_word_ratio=0.0, passage_level="B1", enable_llm_rerank=False
    )
    by_w = {s["target_word"].lower(): s for s in skels}
    assert "defied" in by_w
    fr_def = by_w["defied"]["cloze_slot_frame"] or ""
    assert fr_def == "... ____ logic", fr_def
    assert "baby" not in fr_def.lower() and "ban" not in fr_def.lower() and "odds" not in fr_def.lower()


def test_best_pattern_frame_clears_batch_target_leakage_and_uses_units_alt():
    """Frame-level batch-target gate must clear `... ____ the odds` when `odds` is a batch target."""
    items = [
        {
            "word": "odds",
            "pos": "noun",
            "definition": "if two statements, descriptions, actions etc are at odds with each other, they are different although they should be the same",
            "quote": "The two messages are at odds with each other.",
        },
        {
            "word": "defied",
            "pos": "verb",
            "definition": "to not happen according to the principles you would expect",
            "quote": "I think that the messages we get from our environment seem to defy common sense and contradict each other.",
            "pattern": "defy logic/the odds etc",
        },
    ]
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        items, target_count=2, multi_word_ratio=0.0, passage_level="B1", enable_llm_rerank=False
    )
    by_w = {s["target_word"].lower(): s for s in skels}
    assert "defied" in by_w
    fr_def = by_w["defied"]["cloze_slot_frame"] or ""
    assert "odds" not in fr_def.lower(), fr_def
    assert fr_def == "... ____ logic", fr_def


def test_slot_frame_preserves_someone_and_doing_something_without_duplicate_notes():
    """SlotFrame preserves `[someone]` and `[(doing) something]` cleanly without duplicate per-item boilerplate."""
    from librarian.linguistics_core.slot_frame import SlotFrame

    for raw_frame, target in (
        ("... have ____ [something] upon [someone]", "urged"),
        ("... [someone] can be very ____", "charming"),
        ("... ____ [someone] into [(doing) something]", "manipulate"),
    ):
        surface, notes = SlotFrame(raw_symbolic=raw_frame).to_llm_surface(
            skeleton={"target_word": target}
        )
        assert "[someone]" in surface, surface
        joined = " ".join(notes)
        assert "Replace '[someone]'" not in joined, notes
        assert "Object slot requires" not in joined, notes

    sf_manip = SlotFrame(raw_symbolic="... ____ [someone] into [(doing) something]")
    surf_m, _ = sf_manip.to_llm_surface(skeleton={"target_word": "manipulate"})
    assert surf_m == "... ____ [someone] into [(doing) something]", surf_m

    proj = LinguisticEngine._project_dictionary_pattern_to_frame(
        raw_pattern="manipulate somebody into (doing) something",
        final_target="manipulate",
        base_word="manipulate",
        canonical_pos="verb",
    )
    assert proj == "... ____ [someone] into [(doing) something]", proj


def test_same_sense_pattern_order_and_object_anchor_non_hijack():
    """Lexicographic pattern order wins ties (`persuade`) and non-quote `object` anchors cannot hijack canonical complement patterns (`urge`)."""
    ent_p = LinguisticEngine.get_ldoce_entry("persuade")
    if ent_p and ent_p.get("senses"):
        pb_p = LinguisticEngine.pick_atomic_pattern_bundle(ent_p["senses"][0], "persuade", quote=None)
        assert pb_p and pb_p["pattern"] == "persuade somebody to do something", pb_p

    md_urge = """## [[urged]] verb B2 `[transitive]`
- **Definition**: to strongly suggest that someone does something
- **Quoted Sentence**: The other, which we could call an "upright" message, urges us, "Work hard and save."
- **Example Usage**: I have urged upon him the need for extreme secrecy.
- **Collocations**: urge somebody to do something; urge that; urge something on/upon somebody
- **Pattern**: *urge somebody to do something*
"""
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        md_urge, target_count=1, multi_word_ratio=0.0, passage_level="B2", enable_llm_rerank=False
    )
    assert skels
    fr_u = skels[0].get("cloze_slot_frame") or ""
    assert "upon" not in fr_u.lower(), fr_u
    assert skels[0].get("best_pattern") == "urge somebody to do something", skels[0]


def test_determiner_ellipsis_noun_normalizes_to_adj_not_sth():
    """Syllabus `from a ... perspective` must normalize `...` to `[adj]`, not `[sth]`."""
    text = "We must look at our own lives and decisions from a more valuable perspective."
    skels = LinguisticEngine.mine_expression_skeletons(
        text,
        target_count=3,
        syllabus_expressions=["from a ... perspective"],
    )
    phrases = [s.get("phrase") for s in skels]
    assert "from a [adj] perspective" in phrases, phrases
    assert "from a [sth] perspective" not in phrases, phrases


def test_shell_to_do_subcat_contrast_excludes_to_inf_attested_nouns():
    """`shell_to_do` subcategorization contrast must exclude nouns like `intention` that also attest `to do something`."""
    dists = LinguisticEngine.generate_vocab_distractors(
        "chance",
        "noun",
        context_anchor="to",
        anchor_type="shell_to_do",
        target_count=3,
        definition="a suitable time or situation when you have the opportunity to do something",
    )
    assert "intention" not in {d.lower() for d in dists}, dists


def test_long_idiom_cannot_attest_truncated_two_word_verb_prep():
    """Longer phrase-tier idioms (`know something in your bones`) must not attest truncated `know in`."""
    assert LinguisticEngine.is_attested_phrase("know in") is False
    assert LinguisticEngine.is_attested_phrase("find out") is True
    assert LinguisticEngine.is_attested_phrase("rely on") is True
    skels = LinguisticEngine.mine_expression_skeletons(
        "How is the weather in your country now? Let us know in the comments.",
        target_count=5,
    )
    assert all((s.get("phrase") or "").lower() != "know in" for s in skels), skels


def test_conj_adj_on_passive_verb_drops_coordinated_verb():
    """Adjective coordinated with a passive/lexical verb (`were cut off or unintelligible`) must drop `cut` and keep `were`."""
    fr_unint = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Radio transmissions were often cut off or unintelligible.",
        "unintelligible",
        "unintelligible",
        "adj",
    )
    assert fr_unint is not None
    assert "cut" not in fr_unint.split(), fr_unint
    assert "were ____" in fr_unint, fr_unint

    fr_unus = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The old radio was damaged and unusable.",
        "unusable",
        "unusable",
        "adj",
    )
    assert fr_unus is not None
    assert "damaged" not in fr_unus.split(), fr_unus
    assert "was ____" in fr_unus, fr_unus


def test_trailing_prep_phrase_before_gerund_preserves_vbg_slot():
    """Trailing-preposition phrases followed by a VBG gerund must preserve the gerund slot rather than projecting its pronoun object as 'someone'."""
    fr = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Health education will play a part in preparing us for old age.",
        "play a part in",
        "play a part in",
        "collocation",
    )
    assert fr is not None
    assert fr == "... will ____ preparing [someone]", fr


def test_dangling_leading_of_resolves_to_head_plus_of_pp_or_strips_quantifier():
    """Substantive N1 + of + PP preserves N1 (`standards of waste ____`, `a glass of ____ mineral water`);
    light quantifiers (`a lot of`) never trigger `... of ` frames."""
    f_disp = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Most countries have improved their standards of waste disposal.",
        "disposal",
        "disposal",
        "noun",
        is_pure_uncountable_target=True,
    )
    assert f_disp == "... standards of waste ____"

    f_carb = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "I'd like a glass of carbonated mineral water, please.",
        "carbonated",
        "carbonated",
        "adj",
    )
    assert f_carb == "... a glass of ____ mineral water"

    f_val = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She gave him a lot of valuable advice.",
        "valuable",
        "valuable",
        "adj",
    )
    assert f_val is not None
    assert not f_val.lower().startswith("... of ")
    assert "a lot of" not in f_val.lower()


def test_participle_auxiliary_guard_for_base_verb_and_vbg_preservation():
    """Base-form verb targets (e.g. 'decline') must never inherit participle auxiliaries ('has been ____'),
    while '-ing' targets ('declining') and invariant VBNs ('cut') remain valid."""
    ok_base, reasons_base = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... her health has been ____", "decline", "verb"
    )
    assert not ok_base
    assert any("participle auxiliary" in r for r in reasons_base)

    ok_vbg, reasons_vbg = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... her health has been ____", "declining", "verb"
    )
    assert ok_vbg and not reasons_vbg

    ok_inv, reasons_inv = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... the budget was ____", "cut", "verb"
    )
    assert ok_inv and not reasons_inv

    fr_vb = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Her health has been declining progressively for several months.",
        "decline",
        "decline",
        "verb",
        verb_form_tag="VB",
    )
    assert not fr_vb or "has been" not in fr_vb.lower()

    fr_vbg = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Her health has been declining progressively for several months.",
        "declining",
        "decline",
        "verb",
        verb_form_tag="VBG",
    )
    assert fr_vbg == "... her health has been ____ progressively"


def test_decline_in_this_way_does_not_fabricate_prep_in_and_reconciles_to_vbg():
    """Free adjunct 'decline in this way' must not create a spurious verb+prep anchor 'in',
    so the skeleton properly reconciles `decline` -> `declining` (`VBG`) matching `has been ____`."""
    items = [
        {
            "word": "decline",
            "part_of_speech": "verb",
            "definition": "to become gradually worse in quality",
            "quote": (
                "It is one of the most unpleasant discoveries which we all make that we must decline in this way, "
                "and this happens at a rate which differs little from person to person."
            ),
            "example_usage": "Her health has been declining progressively for several months.",
        }
    ]
    skels = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=1, passage_level="B2")
    assert len(skels) == 1
    skel = skels[0]
    assert skel["cloze_slot_frame"] != "... ____ in"
    assert skel["target_word"] == "declining"
    assert skel["verb_form_tag"] == "VBG"
    assert "has been ____" in str(skel["cloze_slot_frame"]).lower()
    assert all(str(opt).lower().endswith("ing") for opt in skel["prescribed_options"]), skel["prescribed_options"]


def test_noun_amod_left_prep_drops_non_anchored_trailing_of_tail():
    """Noun frame `prep + det + amod + ____` must not drag in unanchored trailing `of ...` modifier tails."""
    from unittest.mock import patch

    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "the re-emergence of Richard Nixon from the political wilderness of sectarian isolationism",
        "wilderness",
        "wilderness",
        "noun",
        anchor="political",
        anchor_type="adj",
    )
    assert frame == "... from the political ____"

    items = [
        {
            "word": "wilderness",
            "pos": "noun",
            "target_word": "wilderness",
            "quote": "Education is the passport to the future, not a journey into the political wilderness.",
            "selected_sense_index": 2,
            "selected_sense_definition": (
                "someone who is in the wilderness does not have power or is not involved in "
                "something in an important way at a particular time"
            ),
            "selected_sense_patterns": ["political wilderness"],
            "selected_sense_units": ["in/from/out of the wilderness"],
        }
    ]
    with patch(
        "librarian.linguistics_core.lexical_distractor_proposer.LexicalDistractorProposer.propose_for_skeletons",
        return_value={},
    ):
        skels = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=1, passage_level="B2")
    assert len(skels) == 1
    assert "sectarian" not in (skels[0].get("cloze_slot_frame") or "").lower()
    assert skels[0].get("cloze_slot_frame") == "... from the political ____"


def test_postpositive_adj_preserves_word_order():
    """Postpositive adjectives (`resorts imaginable`, `means possible`) must keep post-nominal order."""
    from unittest.mock import patch

    f_imag = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The travel brochure is full of the most wonderful resorts imaginable.",
        "imaginable",
        "imaginable",
        "adj",
        anchor="resort",
        anchor_type="modified_noun",
    )
    assert f_imag == "... the most wonderful resorts ____"

    f_poss = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "We tried every means possible to solve the problem.",
        "possible",
        "possible",
        "adj",
        anchor="means",
        anchor_type="modified_noun",
    )
    assert f_poss == "... every means ____"

    items = [
        {
            "word": "imaginable",
            "pos": "adjective",
            "target_word": "imaginable",
            "quote": "It is hard to think of a more remarkable achievement imaginable.",
            "selected_sense_index": 0,
            "selected_sense_definition": "used to emphasize that something is the best, worst etc that can be imagined",
            "selected_sense_patterns": [],
            "selected_sense_units": [],
        }
    ]
    with patch(
        "librarian.linguistics_core.lexical_distractor_proposer.LexicalDistractorProposer.propose_for_skeletons",
        return_value={},
    ):
        skels = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=1, passage_level="B2")
    assert len(skels) == 1
    assert skels[0].get("cloze_slot_frame") != "... the ____ resort"
    assert skels[0].get("cloze_slot_frame") == "... the most wonderful resorts ____"
    assert skels[0].get("anchor_type") == "modified_noun"


def test_verb_object_personal_possessive_generalized():
    """Concrete personal possessives in verb-object frames generalize to `[someone's]`, while articles & 3rd-person subjects stay intact."""
    f_my = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Restart my computer.",
        "restart",
        "restart",
        "verb",
    )
    assert f_my == "... ____ [someone's] computer"

    f_her = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "She restarted her computer.",
        "restarted",
        "restart",
        "verb",
        verb_form_tag="VBD",
    )
    assert f_her == "... she ____ [someone's] computer"

    f_the = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Restart the computer.",
        "restart",
        "restart",
        "verb",
    )
    assert f_the == "... ____ the computer"

    f_subj = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Her health has been declining progressively for several months.",
        "declining",
        "decline",
        "verb",
        verb_form_tag="VBG",
    )
    assert f_subj == "... her health has been ____ progressively"


def test_nway_out_of_slash_resolution_and_double_prep_gate():
    """N-way `.../out of` slash units (e.g. `in/from/out of the wilderness`) must not leave orphan `of` (`... from of the ____`)."""
    from unittest.mock import patch

    proj = LinguisticEngine._project_dictionary_pattern_to_frame(
        raw_pattern="in/from/out of the wilderness",
        final_target="wilderness",
        base_word="wilderness",
        canonical_pos="noun",
    )
    assert proj == "... in the ____"

    ok_bad, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... from of the ____", "wilderness", "noun")
    assert not ok_bad
    ok_out, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... out of the ____", "wilderness", "noun")
    assert ok_out
    ok_from, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... from the ____", "wilderness", "noun")
    assert ok_from

    items = [
        {
            "word": "wilderness",
            "pos": "noun",
            "target_word": "wilderness",
            "quote": "Education in the wilderness is not a matter of monetary means.",
            "selected_sense_index": 2,
            "selected_sense_definition": (
                "someone who is in the wilderness does not have power or is not involved in "
                "something in an important way at a particular time"
            ),
            "selected_sense_patterns": ["political wilderness"],
            "selected_sense_units": ["in/from/out of the wilderness"],
        }
    ]
    with patch(
        "librarian.linguistics_core.lexical_distractor_proposer.LexicalDistractorProposer.propose_for_skeletons",
        return_value={},
    ):
        skels = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=1, passage_level="B2")
    assert len(skels) == 1
    frame_low = (skels[0].get("cloze_slot_frame") or "").lower()
    assert "from of" not in frame_low
    assert frame_low in ("... from the political ____", "... in the ____", "... from the ____")


def test_sense_example_not_downgraded_by_colloinexa_or_colloc_self_voting():
    """Primary `sense_example` must not be downgraded to `pattern_bundle_colloinexa` (10 pts) or beaten by self-voting `collocations_entry`."""
    entry = LinguisticEngine.get_ldoce_entry("obligation")
    assert entry and entry.get("senses")
    locked_sense = entry["senses"][0]
    win_ex, _, win_tier = LinguisticEngine.select_optimal_five_source_example(
        final_target="obligation",
        base_word="obligation",
        canonical_pos="noun",
        target_entry=entry,
        locked_sense=locked_sense,
        t_s_idx=0,
        definition="a moral or legal duty to do something",
        quote="In primitive cultures the obligation to seek and to receive the traditional instruction is binding to all.",
        anchor="to",
        anchor_type="prep",
        best_pattern="obligation to",
    )
    assert win_tier == "sense_example", (win_ex, win_tier)
    assert win_ex != "We have a moral obligation to take care of our environment."
    assert "to take care" not in (win_ex or "").lower()


def test_quiz_pipeline_blocks_corpus_collocations_for_trap():
    """Quiz anchor, example-selection, and frame-slicing must physically ignore `source == 'corpus'` collocations."""
    from unittest.mock import patch

    entry = LinguisticEngine.get_ldoce_entry("trap")
    assert entry and len(entry.get("senses") or []) > 15
    s15 = entry["senses"][15]
    quote = "As we have learned, these greenhouse gases trap energy in the atmosphere and make the Earth warmer."

    win_ex, _, win_tier = LinguisticEngine.select_optimal_five_source_example(
        final_target="trap",
        base_word="trap",
        canonical_pos="verb",
        target_entry=entry,
        locked_sense=s15,
        t_s_idx=15,
        definition=s15.get("definition"),
        quote=quote,
    )
    assert win_tier != "collocations_corpus"
    assert "dams also render" not in (win_ex or "").lower()

    items = [
        {
            "word": "trap",
            "part_of_speech": "verb",
            "definition": s15.get("definition"),
            "quote": quote,
        }
    ]
    with patch(
        "librarian.linguistics_core.lexical_distractor_proposer.LexicalDistractorProposer.propose_for_skeletons",
        return_value={},
    ):
        skels = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=1, passage_level="A2")
    assert len(skels) == 1
    assert skels[0].get("cloze_slot_frame") == "... ____ the sun's heat"


def test_minimal_projection_corner_celebration_and_pattern_your():
    """Verify minimal projection for `corner`, `celebration`, and `your` -> `[someone's]` in patterns."""
    from unittest.mock import patch

    p_tip = LinguisticEngine._project_dictionary_pattern_to_frame(
        raw_pattern="tip your hat",
        final_target="tipped",
        base_word="tip",
        canonical_pos="verb",
    )
    assert p_tip == "... ____ [someone's] hat"

    f_cel = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The show is a celebration of new young talent.",
        "celebration",
        "celebration",
        "noun",
        anchor="of",
        anchor_type="prep",
    )
    assert f_cel == "... is a ____ of new young talent"

    md_corner = """## [[corner]] noun A2 `[countable]`
- **Definition**: a distant place in another part of the world
- **Quoted Sentence**: Within one day, they can carry people to nearly any corner of the earth.
- **Example Usage**: She's gone off to work in some remote corner of the world.
- **Collocations**: corner of; the four corners of the world
- **Pattern**: *corner of*
"""
    with patch(
        "librarian.linguistics_core.lexical_distractor_proposer.LexicalDistractorProposer.propose_for_skeletons",
        return_value={},
    ):
        skels = LinguisticEngine.build_precomputed_target_skeletons(md_corner, target_count=1, passage_level="A2")
    assert len(skels) == 1
    fr_corner = skels[0].get("cloze_slot_frame") or ""
    assert fr_corner != "... ____ of"
    assert "of the world" in fr_corner.lower()












