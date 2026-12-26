# -*- coding: utf-8 -*-
"""Regression tests for the pure-`pedlex.db` CEFR engine (zero `cefrpy` dependency)."""

import pathlib
import re

from librarian.linguistics import LinguisticEngine as LE


def test_zero_cefrpy_imports_in_librarian():
    root = pathlib.Path("librarian")
    offenders = []
    pat = re.compile(r"^\s*(?:from|import)\s+cefrpy\b", re.MULTILINE)
    for py in root.rglob("*.py"):
        txt = py.read_text(encoding="utf-8", errors="ignore")
        if pat.search(txt):
            offenders.append(str(py))
    assert not offenders, f"Found residual cefrpy imports: {offenders}"


def test_homograph_pos_union_prevents_core_word_inflation():
    for w in ("main", "police", "coast", "ferry", "march", "polish", "tense"):
        lvl = LE.get_word_cefr(w)
        assert lvl in ("A1", "A2", "B1"), f"{w} inflated to {lvl}"
    for w in ("appropriate", "till"):
        lvl = LE.get_word_cefr(w)
        assert lvl in ("A1", "A2", "B1", "B2"), f"{w} inflated to {lvl}"


def test_awl_only_words_not_capped_to_b2():
    assert LE.get_word_cefr("unparalleled") == "C1"
    assert LE.get_word_cefr("conceivability") == "C1"


def test_oald_topics_phrase_cefr():
    assert LE.get_phrase_cefr("die out") == "B2"
    assert LE.get_phrase_cefr("guide dog") == "B1"
    assert LE.get_phrase_cefr("polar bear") == "B2"


def test_spoken_mode_text_cefr_calibration():
    dialogue = (
        "Hey, do you want to grab a coffee after work? "
        "Yeah, that sounds great. Where should we go? "
        "How about that little place on the corner? They make really good tea too. "
        "Sure, I can meet you there in ten minutes. See you soon!"
    )
    lvl = LE.calculate_text_cefr(dialogue, mode="spoken")
    assert lvl in ("A1", "A2"), f"Expected A1/A2 for everyday S1 dialogue, got {lvl}"


def test_compositional_cefr_for_attested_hyphenated_compounds():
    for w in ("brand-new", "low-cost", "high-end", "well-behaved", "award-winning"):
        lvl = LE.get_word_cefr(w)
        assert lvl == "B1", f"{w} expected B1, got {lvl}"
    assert LE.get_word_cefr("worn-out") == "C1"  # explicit OALD 10 tag preserved
    assert LE.is_cefr_compliant_distractor("brand-new", "old-fashioned", passage_level="B2")
    assert LE.is_cefr_compliant_distractor("low-cost", "high-tech", passage_level="B2")


def test_compositional_cefr_for_attested_ly_adverbs():
    assert LE.get_word_cefr("poorly") == "B1"
    assert LE.get_word_cefr("weakly") == "B1"
    assert LE.is_cefr_compliant_distractor("poorly", "successfully", passage_level="B1")
    assert LE.get_word_cefr("quickly") == "A1"  # explicit OALD 10 tag preserved


def test_unified_transparent_derivational_cefr():
    # fkcefr backfill rescued single-sense entries
    assert LE.get_oald_pos_cefr_info("heat", "verb")[0] == "A2"
    assert LE.get_oald_pos_cefr_info("advice", "noun")[0] == "A1"
    # rescued transparent prefix derivatives (including 3-letter bases & niche C2 topic override)
    assert LE.get_word_cefr("preheat") == "B1"
    assert LE.get_word_cefr("overpay") == "B1"
    assert LE.get_word_cefr("underpay") == "B1"
    # -ness (noun <- adj, Nation +1: B2 -> C1)
    assert LE.get_word_cefr("bitterness") == "C1"
    assert LE.get_word_cefr("awkwardness") == "C1"
    # -er (noun <- verb: admire B1 -> B2, advertise A2 -> B1)
    assert LE.get_word_cefr("admirer") == "B2"
    assert LE.get_word_cefr("advertiser") == "B1"
    # -ed (adj <- verb: lemma/explicit preserved)
    assert LE.get_word_cefr("accepted") in ("A2", "B1")
    assert LE.get_word_cefr("adopted") in ("B1", "B2")
    # false-split guards: opaque definitions blocked by semantic transparency check
    assert LE.get_word_cefr("pretext") in ("C1", "C2")
    assert LE.get_word_cefr("listless") in ("C1", "C2")
    assert LE.get_word_cefr("wilderness") in ("C1", "C2")
    assert LE.get_word_cefr("antifreeze") == "C1"
    # negative guards: explicit / opaque high-level words preserved
    assert LE.get_word_cefr("unparalleled") == "C1"
    assert LE.get_word_cefr("conceivability") == "C1"
    assert LE.get_word_cefr("quickly") == "A1"
    assert LE.get_word_cefr("worn-out") == "C1"


def test_passage_anchored_cefr_ceiling_for_low_cefr_target_in_higher_passage():
    assert LE.is_cefr_compliant_distractor("guidance", "evidence", passage_level="B2", pos="noun") is True
    assert LE.is_cefr_compliant_distractor("intuition", "evidence", passage_level="B2", pos="noun") is True
    assert LE.is_cefr_compliant_distractor("guidance", "evidence", passage_level="A2", pos="noun") is False
