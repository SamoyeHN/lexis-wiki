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
