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


def test_ote_and_opp_groups_polar_antonyms_and_pos_gate():
    _, arr_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("arrogant", pos="a")
    arr_set = set(arr_ants)
    assert {"humble", "modest"} <= arr_set, arr_ants
    assert arr_set & {"unassuming", "unpretentious", "self-effacing"}, arr_ants

    _, boon_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("boon", pos="n")
    assert {"curse", "disadvantage"} <= set(boon_ants), boon_ants

    _, det_ants = LE.get_pedlex_and_oxford_synonyms_antonyms("detrimental", pos="a")
    assert {"beneficial", "benign"} <= set(det_ants), det_ants

    _, out1_ants = LE.get_pedlex_and_oxford_synonyms_antonyms(
        "outrageous", pos="a", definition="very shocking and unacceptable"
    )
    assert set(out1_ants) & {"acceptable", "mild", "moderate"}, out1_ants

    _, vuln_ants = LE.get_pedlex_and_oxford_synonyms_antonyms(
        "vulnerable", pos="a", definition="weak and easily hurt physically or emotionally"
    )
    vuln_set = set(vuln_ants)
    assert vuln_set & {"invulnerable", "resilient"}, vuln_ants
    assert "above" not in vuln_set, vuln_ants


def test_ote_sense_disambiguation_handsome():
    _, h1_ants = LE.get_pedlex_and_oxford_synonyms_antonyms(
        "handsome", pos="a", definition="attractive"
    )
    assert "ugly" in h1_ants, h1_ants
    assert "meagre" not in h1_ants, h1_ants

    _, h3_ants = LE.get_pedlex_and_oxford_synonyms_antonyms(
        "handsome", pos="a", definition="large in amount"
    )
    assert "meagre" in h3_ants or "meager" in h3_ants, h3_ants
    assert "ugly" not in h3_ants, h3_ants


def test_ldoce_warm_has_rescued_friendly_synonym_group():
    entry = LE.get_ldoce_entry("warm") or {}
    groups = {
        g.get("group_headword")
        for s in (entry.get("senses") or [])
        if s.get("pos") == "adjective"
        for g in (s.get("synonym_groups") or [])
        if isinstance(g, dict)
    }
    assert {"hot", "friendly", "dark"} <= groups, groups


def test_ote_first_group_synonyms_block_unparalleled_unprecedented_without_overblocking():
    syns, _ = LE.get_pedlex_and_oxford_synonyms_antonyms("unparalleled", pos="a")
    assert "unprecedented" in syns, syns
    assert "exclusive" not in syns, syns
    assert "formidable" not in syns, syns

    mod_syns, _ = LE.get_pedlex_and_oxford_synonyms_antonyms("modernize", pos="v")
    assert "expand" not in mod_syns, mod_syns
    assert "standardize" not in mod_syns, mod_syns

    bane_syns, _ = LE.get_pedlex_and_oxford_synonyms_antonyms("bane", pos="n")
    assert "plague" in bane_syns, bane_syns
