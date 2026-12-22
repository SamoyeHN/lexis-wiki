# -*- coding: utf-8 -*-
"""Unit tests for OALD 10 senses[].synonym_groups integration in get_ldoce_thesaurus."""

from pathlib import Path
import pytest

from librarian.linguistics import LinguisticEngine as LE

PEDLEX_DB = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"

pytestmark = pytest.mark.skipif(not PEDLEX_DB.exists(), reason="pedlex.db not available")


def test_tempt_returns_oald_synonym_groups_and_excludes_self():
    items = LE.get_ldoce_thesaurus("tempt")
    words = {it["word"].lower() for it in items}
    assert {"lure", "entice", "seduce"} <= words
    assert "tempt" not in words
    assert all(it.get("source") == "oald_synonym_group" for it in items if it["word"].lower() in {"lure", "entice", "seduce"})


def test_sense_isolation_for_polysemous_verbs():
    # suggest[0]: propose a plan/idea; suggest[2]: indicate/imply
    s0_words = {it["word"].lower() for it in LE.get_ldoce_thesaurus("suggest", sense_idx=0)}
    assert "propose" in s0_words
    assert "imply" not in s0_words
    assert "indicate" not in s0_words
    assert "suggest" not in s0_words

    # abandon[1]: leave a place/building; abandon[2]: stop doing sth
    a1_words = {it["word"].lower() for it in LE.get_ldoce_thesaurus("abandon", sense_idx=1)}
    assert "vacate" in a1_words
    assert "evacuate" in a1_words
    assert "cease" not in a1_words
    assert "quit" not in a1_words


def test_pos_isolation_for_control():
    noun_words = {it["word"].lower() for it in LE.get_ldoce_thesaurus("control", pos="noun")}
    assert "authority" in noun_words
    assert "power" in noun_words
    assert "manipulate" not in noun_words
    assert "stifle" not in noun_words

    verb_words = {it["word"].lower() for it in LE.get_ldoce_thesaurus("control", pos="verb")}
    assert "manipulate" in verb_words or "administer" in verb_words
    assert "authority" not in verb_words


def test_sense_compare_positive_contrasts():
    _, pure_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("pure", pos="a")
    assert "applied" in pure_ants

    _, gross_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("gross", pos="a")
    assert "net" in gross_ants

    _, horiz_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("horizontal", pos="a")
    assert "vertical" in horiz_ants

    _, dig_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("digestion", pos="n")
    assert "indigestion" in dig_ants

    _, hdr_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("header", pos="n")
    assert "footer" in hdr_ants

    _, h_adv_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("horizontally", pos="r")
    assert "vertically" in h_adv_ants


def test_sense_compare_blocks_synonym_collision_and_cross_pos():
    _, mark_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("mark", pos="v")
    assert "grade" not in mark_ants

    _, steer_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("steer", pos="v")
    assert "bullock" not in steer_ants
    assert "ox" not in steer_ants
