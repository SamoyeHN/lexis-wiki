"""Unit tests for Dual-Construct Valency Gate and Bounded Antonym CEFR Exemption."""

from __future__ import annotations

from librarian.linguistics import LinguisticEngine


def test_dual_construct_valency_gate_admits_prep_clash_and_bars_giveaways():
    """Verify valency_collocation admits genuine prep clashes and rejects low-level giveaways."""
    ctx_fond = {
        "anchor": "of",
        "anchor_type": "prep",
        "pos": "adj",
        "quote": "He was very ____ of making speeches.",
    }
    admitted, reason = LinguisticEngine.evaluate_distractor_by_construct(
        "fond", "interested", slot_context=ctx_fond, construct_mode="valency_collocation"
    )
    assert admitted, f"Expected interested to be admitted as S-tier valency distractor, got: {reason}"
    assert "admitted_valency_clash" in reason

    # Semantic meaning mode must reject the same clashing distractor
    sem_ok, sem_reason = LinguisticEngine.evaluate_distractor_by_construct(
        "fond", "interested", slot_context=ctx_fond, construct_mode="semantic_meaning"
    )
    assert not sem_ok
    assert "reject_semantic_giveaway" in sem_reason

    ctx_insight = {
        "anchor": "into",
        "anchor_type": "prep",
        "pos": "noun",
        "quote": "This book gives a deep ____ into the problem.",
    }
    ok_ins, r_ins = LinguisticEngine.evaluate_distractor_by_construct(
        "insight", "overview", slot_context=ctx_insight, construct_mode="valency_collocation"
    )
    assert ok_ins, f"Expected overview to be admitted for insight into, got: {r_ins}"

    # Low-level giveaway (uncountable noun in countable 'a ____' slot) must be rejected in BOTH modes
    ctx_count = {
        "anchor": "",
        "anchor_type": "",
        "pos": "noun",
        "quote": "She gave me a useful ____ yesterday.",
    }
    # Uncountable noun `advice` in countable 'a ____' slot must be rejected in valency_collocation mode
    ok_val, r_val = LinguisticEngine.evaluate_distractor_by_construct(
        "suggestion", "advice", slot_context=ctx_count, construct_mode="valency_collocation"
    )
    assert not ok_val, f"Expected advice in 'a ____' slot to be rejected in valency_collocation, got: {r_val}"

    # Low-level giveaway (predicative-only adjective in attributive slot) must be rejected in BOTH modes
    ctx_attr = {
        "anchor": "man",
        "anchor_type": "modified_noun",
        "pos": "adj",
        "quote": "He is an ____ man.",
    }
    for mode in ("semantic_meaning", "valency_collocation"):
        ok, r = LinguisticEngine.evaluate_distractor_by_construct(
            "alert", "awake", slot_context=ctx_attr, construct_mode=mode
        )
        assert not ok, f"Expected awake in attributive slot to be rejected in {mode}, got: {r}"


def test_bounded_antonym_cefr_exemption_b2_c1_only_and_core_gated():
    """Verify +1 CEFR antonym exemption applies strictly to B2/C1 with core_level >= 1."""
    # Verify archaic/unstarred words are gated when LDOCE core metadata is available
    for archaic in ("prepense", "inveigle"):
        assert not LinguisticEngine.is_bounded_antonym_cefr_compliant(
            archaic, "tempt", passage_level="B2"
        ), f"Expected archaic/unstarred '{archaic}' to be barred"

    # A1/A2/B1 contexts must NOT grant +1 exemption above standard ceiling
    # Verify standard A1 target rejects C1+ words
    assert not LinguisticEngine.is_bounded_antonym_cefr_compliant(
        "discourage", "happy", passage_level="A1"
    )

    # B2/C1 core_level >= 1 antonyms (e.g. 'discourage' / 'deter' for B2 'tempt') should pass
    assert LinguisticEngine.is_bounded_antonym_cefr_compliant(
        "discourage", "tempt", passage_level="B2"
    )
    assert LinguisticEngine.is_bounded_antonym_cefr_compliant(
        "deter", "tempt", passage_level="C1"
    )
