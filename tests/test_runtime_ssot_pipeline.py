"""End-to-end runtime verification tests for the 3-pillar SSOT pipeline wiring."""

from __future__ import annotations

from librarian.linguistics import LinguisticEngine


def test_non_gradable_wa5_clash_and_f_prep_wiring():
    """Verify Wa5 non_gradable and F_prep syntax_codes integrate into valency guards."""
    has_clash, reason = LinguisticEngine.evaluate_syntactic_slot_clash(
        "happy",
        "adjacent",
        anchor="very",
        anchor_type="adv",
        pos="adj",
        quote="The room was very ____.",
    )
    assert has_clash is True
    assert reason == "non_gradable_adj_in_scalar_adverb_slot"

    # Must be rejected as a giveaway in BOTH semantic_meaning and valency_collocation modes
    ctx = {"anchor": "very", "anchor_type": "adv", "pos": "adj", "quote": "The room was very ____."}
    for mode in ("semantic_meaning", "valency_collocation"):
        ok, _ = LinguisticEngine.evaluate_distractor_by_construct("happy", "adjacent", slot_context=ctx, construct_mode=mode)
        assert not ok

    # F_of syntax_code enriches governed prepositions
    assert "of" in LinguisticEngine.get_governed_prepositions("aware", pos="adj")


def test_sense_locked_anchors_isolated_on_conviction():
    """Verify aligned collocations prevent cross-sense anchor drift on polysemous 'conviction'."""
    conv = LinguisticEngine.get_ldoce_entry("conviction")
    assert conv is not None
    senses = conv.get("senses") or []

    # Sense 0: strong belief or opinion
    anc_belief, _, _, _ = LinguisticEngine.find_ldoce_zero_collision_anchor(
        "conviction",
        pos="noun",
        definition=senses[0]["definition"],
        quote="She held a deep conviction that honesty matters.",
    )
    assert anc_belief.lower() not in ("criminal", "previous", "murder", "wrongful")

    # Sense 2: decision in a court of law
    anc_law, _, _, _ = LinguisticEngine.find_ldoce_zero_collision_anchor(
        "conviction",
        pos="noun",
        definition=senses[2]["definition"],
        quote="He had a previous conviction for theft.",
    )
    assert anc_law.lower() in ("lead", "obtain", "secure", "criminal", "previous", "wrongful", "theft", "fraud", "murder")
    assert anc_law.lower() not in ("deep", "firm", "strong", "religious", "political")


def test_a1_b1_oald10_topics_runtime_distractors():
    """Verify A1-B1 modern words produce valid, CEFR-compliant noun distractors via OALD 10 Topics."""
    dists = LinguisticEngine.generate_zero_collision_distractors(
        "internet",
        pos="noun",
        count=3,
        context_sentence="Students use the internet to send email and search information.",
    )
    assert len(dists) == 3
    assert "internet" not in dists
    for d in dists:
        assert LinguisticEngine.is_cefr_compliant_distractor(d, "internet")
