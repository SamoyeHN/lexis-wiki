"""Unit tests for the unified ldoce_phrase_index slot-template query engine."""

from librarian.linguistics import LinguisticEngine as LE


def test_query_phrase_slot_peers_across_mwu_families():
    # Family 9: Zero-article prepositional adverbial (`in ____`) for `advance`
    in_peers = LE.query_phrase_slot_peers("in ____", "advance", "noun", max_cefr="B1", limit=10)
    assert len(in_peers) >= 3
    assert "advance" not in in_peers
    assert "abeyance" not in in_peers
    # High-core A1-B1 nouns should outrank rare entries
    assert any(w in in_peers for w in ("return", "person", "detail", "fact", "order", "time", "addition"))

    # Family 7: Complex preposition (`in ____ of`)
    in_of_peers = LE.query_phrase_slot_peers("in ____ of", "terms", "noun", limit=10)
    assert any(w in in_of_peers for w in ("light", "view", "spite", "case", "front"))

    # Family 8: Bare verbal idiom (`give ____ to`)
    give_to_peers = LE.query_phrase_slot_peers("give ____ to", "rise", "noun", limit=10)
    assert any(w in give_to_peers for w in ("birth", "attention", "thought", "voice", "consideration"))

    # Idiom (`at a ____`)
    at_a_peers = LE.query_phrase_slot_peers("at a ____", "loss", "noun", limit=10)
    assert any(w in at_a_peers for w in ("glance", "distance", "time", "price", "rate"))

    # Family 1: Phrasal verb (`get ____`)
    get_peers = LE.query_phrase_slot_peers("get ____", "ahead", tiers=("phrasal_verb",), host_word="get", limit=15)
    assert any(p in get_peers for p in ("along", "by", "away", "back", "over"))


def test_query_phrase_slot_peers_multiword_slot():
    # Multi-word fill support (`max_slot_words=2`)
    mw_peers = LE.query_phrase_slot_peers("in ____ of", "terms", max_slot_words=2, limit=20)
    assert len(mw_peers) >= 5


def test_is_attested_phrase_slot_double_key_screen():
    assert LE.is_attested_phrase_slot("by ____", "mistake") is True
    assert LE.is_attested_phrase_slot("by ____", "accident") is True
    assert LE.is_attested_phrase_slot("by ____", "incident") is False


def test_extract_bound_phrase_slot_template():
    assert LE.extract_bound_phrase_slot_template("Please let us know in advance.", "advance", "noun", anchor="in", anchor_type="prep") == "in ____"
    assert LE.extract_bound_phrase_slot_template("Evaluated in terms of experience.", "terms", "noun", anchor="of", anchor_type="prep") == "in ____ of"
    assert LE.extract_bound_phrase_slot_template("Stress can give rise to illness.", "rise", "noun") == "give ____ to"
    assert LE.extract_bound_phrase_slot_template("She was at a loss for words.", "loss", "noun") == "at a ____"


def test_book1_unit4_advance_and_annoy_improved():
    txt = open("wiki/Book_1_Unit_4_Passage_A/extractions/Book_1_Unit_4_Passage_A_vocabulary.md").read()
    skels = LE.build_precomputed_target_skeletons(txt, target_count=10, multi_word_ratio=0.0, passage_level="A2")
    adv = next((s for s in skels if s["target_word"].lower() == "advance"), None)
    if adv is not None:
        opts = {o.lower() for o in adv["prescribed_options"]}
        assert "damage" not in opts
        assert "dance" not in opts

    ann = next((s for s in skels if s["target_word"].lower() == "annoy"), None)
    if ann is not None:
        opts = {o.lower() for o in ann["prescribed_options"]}
        assert "jump" not in opts
