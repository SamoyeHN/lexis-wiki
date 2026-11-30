"""Unit and regression tests for `pedlex_collocation_peers` and Tier 3b distributional semantic recall."""

from librarian.linguistics import LinguisticEngine


def test_get_collocation_graph_peers_freedom():
    peers = LinguisticEngine.get_collocation_graph_peers("freedom", "noun", limit=15)
    assert peers, "Expected collocation graph peers for abstract noun 'freedom'"
    assert any(p in peers for p in ("privacy", "safety", "success", "ability"))
    assert "gas" not in peers
    assert "raw" not in peers


def test_get_collocation_graph_peers_verb_and_adjective():
    verb_peers = LinguisticEngine.get_collocation_graph_peers("achieve", "verb", limit=10)
    assert verb_peers
    assert any(p in verb_peers for p in ("fulfil", "attain", "reach", "accomplish"))

    adj_peers = LinguisticEngine.get_collocation_graph_peers("important", "adjective", limit=10)
    assert adj_peers
    assert any(p in adj_peers for p in ("crucial", "vital", "essential", "significant"))


def test_get_collocation_graph_peers_disabled_pedlex(monkeypatch):
    monkeypatch.setenv("DISABLE_PEDLEX", "1")
    assert LinguisticEngine.get_collocation_graph_peers("freedom", "noun") == []


def test_generate_vocab_distractors_freedom_no_concrete_fallback():
    distractors = LinguisticEngine.generate_vocab_distractors(
        "freedom",
        pos="noun",
        context_anchor="have",
        anchor_type="verb_obj",
        definition="the right to do what you want without being controlled or restricted by anyone",
        quote="College gives students more freedom to choose their own courses.",
        passage_level="A2",
    )
    assert len(distractors) == 3
    for d in distractors:
        assert LinguisticEngine.is_cefr_compliant_distractor(d, "freedom", passage_level="A2")
    assert not (set(distractors) & {"gas", "hurry", "raw"})


def test_generate_vocab_distractors_abstract_nouns_missing_from_oald_topics():
    ability_d = LinguisticEngine.generate_vocab_distractors(
        "ability",
        pos="noun",
        context_anchor="have",
        anchor_type="verb_obj",
        definition="the state of being able to do something",
        quote="She has the ability to explain complex ideas clearly.",
        passage_level="B1",
    )
    assert len(ability_d) == 3
    for d in ability_d:
        assert LinguisticEngine.is_cefr_compliant_distractor(d, "ability", passage_level="B1")

    awareness_d = LinguisticEngine.generate_vocab_distractors(
        "awareness",
        pos="noun",
        context_anchor="raise",
        anchor_type="verb_obj",
        definition="knowledge or understanding of a particular subject or situation",
        quote="The campaign aims to raise public awareness of environmental issues.",
        passage_level="B2",
    )
    assert len(awareness_d) == 3
    for d in awareness_d:
        assert LinguisticEngine.is_cefr_compliant_distractor(d, "awareness", passage_level="B2")
