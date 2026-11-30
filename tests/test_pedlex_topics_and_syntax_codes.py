"""Unit tests for OALD 10 Oxford Topics and LLOCE offline syntax_codes integration."""

from __future__ import annotations

from librarian.linguistics import LinguisticEngine


def test_oald10_oxford_topics_peers_and_modern_coverage():
    """Verify get_oxford_topic_peers returns CEFR-bounded, same-POS peers including modern A1-B1 words."""
    hosp_peers = LinguisticEngine.get_oxford_topic_peers("hospital", "noun", max_cefr="B1", limit=12)
    assert len(hosp_peers) >= 3
    assert "hospital" not in hosp_peers
    assert "doctor" in hosp_peers or "building" in hosp_peers

    # Modern A1-B1 tech vocabulary missing in LLOCE (1981) must be covered by OALD 10
    net_peers = LinguisticEngine.get_oxford_topic_peers("internet", "noun", max_cefr="B1", limit=12)
    assert len(net_peers) >= 3
    assert "internet" not in net_peers
    assert any(w in net_peers for w in ("blog", "address", "email", "website"))


def test_lloce_syntax_codes_enriched_in_gram_profile():
    """Verify LLOCE offline syntax_codes enrich get_word_gram_profile without polluting dirty entries."""
    # Adjective F_of (e.g. aware / mindful)
    aware_prof = LinguisticEngine.get_word_gram_profile("aware", pos="adj")
    assert "F_of" in aware_prof["allowed_frames"]

    # Verb V3 (e.g. compel / challenge)
    compel_prof = LinguisticEngine.get_word_gram_profile("compel", pos="verb")
    assert "V3" in compel_prof["allowed_frames"]

    # Non-gradable Wa5 (monosemous 'adjacent' -> True; polysemous 'atomic' without all-sense Wa5 -> False)
    adjacent_prof = LinguisticEngine.get_word_gram_profile("adjacent", pos="adj")
    assert adjacent_prof["non_gradable"] is True
    atomic_prof = LinguisticEngine.get_word_gram_profile("atomic", pos="adj")
    assert atomic_prof["non_gradable"] is False

    # Collective GU (monosemous 'bourgeoisie' -> 'GU')
    bourg_prof = LinguisticEngine.get_word_gram_profile("bourgeoisie", pos="noun")
    assert bourg_prof["collective_type"] == "GU"

    # Dirty entry opiate (noun [C] inside LLOCE E100 verbs) must NOT have verb syntax_codes
    opiate_entry = LinguisticEngine.get_ldoce_entry("opiate")
    assert opiate_entry is not None
    verb_senses = [s for s in (opiate_entry.get("senses") or []) if "verb" in str(s.get("pos") or "").lower()]
    assert not verb_senses


def test_oxford_topics_sense_gating_and_cross_domain_block():
    """Verify Oxford Topics sense-gating prevents cross-domain distractor leakage."""
    # 1. Polysemous 'group' in human social context retrieves society/organization, NEVER 'advert'
    group_peers = LinguisticEngine.get_oxford_topic_peers(
        "group",
        "noun",
        max_cefr="B1",
        quote="A group of students gathered in the hall.",
        definition="several people or things that are connected with each other",
        limit=12,
    )
    assert "advert" not in group_peers
    assert "accident" not in group_peers
    assert any(w in group_peers for w in ("society", "class", "race", "generation", "organization", "princess"))

    # 2. Polysemous 'plant' in botanical context retrieves flora, NEVER 'advert'
    plant_peers = LinguisticEngine.get_oxford_topic_peers(
        "plant",
        "noun",
        max_cefr="B1",
        quote="She watered the house plant on the windowsill.",
        definition="a living thing that has leaves and roots and grows in earth, especially one that is smaller than a tree",
        limit=12,
    )
    assert "advert" not in plant_peers
    assert any(w in plant_peers for w in ("grass", "mushroom", "tree", "flower", "leaf", "seed", "branch"))

    # 3. Polysemous 'bank' in river context retrieves geography, NEVER 'money' or 'bicycle'
    bank_peers = LinguisticEngine.get_oxford_topic_peers(
        "bank",
        "noun",
        max_cefr="B1",
        quote="They sat on the grassy river bank watching the sunset.",
        definition="land along the side of a river or lake",
        limit=12,
    )
    assert "money" not in bank_peers
    assert any(w in bank_peers for w in ("coast", "lake", "ocean", "valley", "forest", "pool", "waterfall", "river", "beach", "island", "mountain"))


def test_verb_ontology_compatibility_and_inflection_symmetry():
    """Verify is_verb_ontology_compatible blocks cross-domain verbs (e.g. fried for warned)."""
    # 1. Negative domain filter: communication vs change/cooking/consumption
    assert not LinguisticEngine.is_verb_ontology_compatible("warn", "fry")
    assert not LinguisticEngine.is_verb_ontology_compatible("warn", "boil")
    assert not LinguisticEngine.is_verb_ontology_compatible("eat", "talk")
    assert not LinguisticEngine.is_verb_ontology_compatible("rain", "cook")

    # Positive domain matches
    assert LinguisticEngine.is_verb_ontology_compatible("warn", "advise")
    assert LinguisticEngine.is_verb_ontology_compatible("warn", "suggest")
    assert LinguisticEngine.is_verb_ontology_compatible("warn", "praise")
    assert LinguisticEngine.is_verb_ontology_compatible("eat", "drink")
    assert LinguisticEngine.is_verb_ontology_compatible("rain", "snow")

    # 2. Prescribed inflection reconciliation: zero-marked 'let' for 'warned' replaced by Oxford peer 'advised'
    res = LinguisticEngine._reconcile_prescribed_inflection(
        base_options=["warn", "let", "agree", "decide"],
        target_index=0,
        target_word="warn",
        canonical_pos="verb",
        inflection_desc="base form",
        authentic_example="The scientists warned that climate change would accelerate.",
        quote="The report warned governments of rising temperatures.",
    )
    desc, options, new_target, tag = res
    assert desc == "past tense (VBD)"
    assert new_target == "warned"
    assert "let" not in options
    assert "fried" not in options
    assert "advised" in options
    assert all(opt.endswith("ed") for opt in options)


def test_preposition_gerund_cloze_frame_slicing():
    """Verify prepositional verbal complements are sliced as gerunds (-ing) rather than past participles."""
    # 1. Perfect gerund 'having saved many lives' -> slices as gerund 'saving many lives' (never ungrammatical 'saved')
    ex_perf = "He was recognized for having saved many lives."
    frame_perf = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text=ex_perf,
        final_target="recognized",
        base_word="recognize",
        canonical_pos="verb",
        anchor="for",
        verb_form_tag="VBN",
    )
    assert frame_perf == "... was ____ for saving many lives"
    assert "saved" not in frame_perf
    assert "saving" in frame_perf

    # 2. Simple gerund 'saving lives' -> slices as 'saving lives'
    ex_simp = "She was recognized for saving lives."
    frame_simp = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text=ex_simp,
        final_target="recognized",
        base_word="recognize",
        canonical_pos="verb",
        anchor="for",
        verb_form_tag="VBN",
    )
    assert frame_simp == "... was ____ for saving lives"


