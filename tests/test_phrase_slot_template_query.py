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


def test_advance_in_advance_uses_bound_phrase_slot_peers_exclusively():
    dists, meta = LE.generate_vocab_distractors(
        "advance",
        pos="noun",
        definition="before something happens or is expected to happen",
        quote="Schedule meetings and appointments in advance — a few days, a week, even a month in advance.",
        context_anchor="in",
        anchor_type="prep",
        target_count=3,
        return_metadata=True,
        passage_level="A2",
    )
    assert len(dists) == 3
    assert all(meta.get(d) == "phrase_slot_peer" for d in dists)
    assert "discovery" not in dists
    assert "research" not in dists


def test_book1_unit4_advance_and_annoy_improved():
    txt = open("wiki/Book_1_Unit_4_Passage_A/extractions/Book_1_Unit_4_Passage_A_vocabulary.md").read()
    skels = LE.build_precomputed_target_skeletons(txt, target_count=10, multi_word_ratio=0.0, passage_level="A2")
    adv = next((s for s in skels if s["target_word"].lower() == "advance"), None)
    assert adv is not None
    assert adv["part_of_speech"] == "noun (set phrase)"
    assert "book in ____" in adv["cloze_slot_frame"]
    assert "Set phrase: 'in advance'" in adv["micro_task"]
    opts = {o.lower() for o in adv["prescribed_options"]}
    assert "damage" not in opts
    assert "dance" not in opts
    assert "discovery" not in opts
    assert "research" not in opts

    ann = next((s for s in skels if s["target_word"].lower() == "annoy"), None)
    if ann is not None:
        opts = {o.lower() for o in ann["prescribed_options"]}
        assert "jump" not in opts


def test_hyphenated_noun_phrase_slot_and_compound_peers():
    assert LE.is_attested_phrase_slot("on ____", "stand-by") is True
    assert LE.extract_bound_phrase_slot_template("Don't leave the television on stand-by.", "stand-by", "noun", anchor="on", anchor_type="prep") == "on ____"

    # Standalone hyphenated noun selects hyphenated compound noun peers
    dists, meta = LE.generate_vocab_distractors(
        "check-in", pos="noun", definition="the place where you report your arrival at an airport or hotel",
        quote="Passengers must go to the check-in desk.", target_count=3, return_metadata=True, passage_level="B1",
    )
    assert len(dists) == 3
    assert all("-" in d for d in dists)
    assert all(meta.get(d) == "compound_noun_peer" for d in dists)

    # Book_1_Unit_5_Passage_A stand-by & swell
    txt5 = open("wiki/Book_1_Unit_5_Passage_A/extractions/Book_1_Unit_5_Passage_A_vocabulary.md").read()
    skels5 = LE.build_precomputed_target_skeletons(txt5, target_count=10, multi_word_ratio=0.0, passage_level="A2")
    sb = next((s for s in skels5 if s["target_word"].lower() == "stand-by"), None)
    if sb is not None:
        assert "on ____" in sb["cloze_slot_frame"]
        sb_opts = {o.lower() for o in sb["prescribed_options"]}
        assert not (sb_opts & {"button", "toy", "plate"})
    sw = next((s for s in skels5 if s["target_word"].lower() in ("swell", "swollen")), None)
    if sw is not None:
        assert "to [number/amount]" in sw["cloze_slot_frame"]

