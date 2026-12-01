"""Regression tests for syntactic slot-slicing integrity in derive_cloze_slot_frame_from_example."""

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
    assert frame == "... to ____ our profits"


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
