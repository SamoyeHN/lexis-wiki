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
