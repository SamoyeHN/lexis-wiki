# -*- coding: utf-8 -*-
"""Comprehensive verification of CEFR floor gates, fine-grained noun ontologies,
and cross-domain isolation across A1-C2 lexical levels.
"""

import pytest
from librarian.linguistics import LinguisticEngine


@pytest.fixture(scope="module")
def engine():
    return LinguisticEngine()


def test_cefr_floor_gate_c1_c2_rejection(engine):
    """Verifies that C1 and C2 targets strictly reject A1 and A2 distractors,
    preventing cognitive underload and irrelevant elementary distractors."""
    # Proliferation (C2) -> effective_base_rank 6 -> floor rank 4 (B2)
    # A1 ('accident' if treated as A1/A2, or elementary words) must be rejected
    assert not engine.is_cefr_compliant_distractor("accident", "proliferation")
    assert not engine.is_cefr_compliant_distractor("dog", "proliferation")
    assert not engine.is_cefr_compliant_distractor("table", "proliferation")
    assert not engine.is_cefr_compliant_distractor("water", "proliferation")

    # B2/C1/C2 candidates within bounds should pass CEFR check
    assert engine.is_cefr_compliant_distractor("decrease", "proliferation")
    assert engine.is_cefr_compliant_distractor("expansion", "proliferation")

    # Deterioration (C1) -> effective_base_rank 5 -> floor rank 3 (B1)
    # A1/A2 words must be rejected
    assert not engine.is_cefr_compliant_distractor("car", "deterioration")
    assert not engine.is_cefr_compliant_distractor("apple", "deterioration")
    assert not engine.is_cefr_compliant_distractor("happy", "deterioration")

    # B2 target (e.g. 'mortgage') -> floor rank 2 (A2), rejects A1
    assert not engine.is_cefr_compliant_distractor("cat", "mortgage")


def test_cefr_floor_gate_a1_a2_allows_foundational(engine):
    """Verifies that A1 and A2 targets retain floor rank 1 (A1),
    permitting natural foundational peers without false rejection."""
    # A1 target 'hospital' allows A1/A2
    assert engine.is_cefr_compliant_distractor("school", "hospital")
    assert engine.is_cefr_compliant_distractor("hotel", "hospital")

    # A2 target 'advantage' allows A1/A2/B1
    assert engine.is_cefr_compliant_distractor("chance", "advantage")
    assert engine.is_cefr_compliant_distractor("choice", "advantage")
    # But C2 is blocked by ceiling
    assert not engine.is_cefr_compliant_distractor("supererogation", "advantage")


def _build_skeleton(engine, word, pos, quote, definition, passage_level=None):
    md = f"""## [[{word}]]
- **Part Of Speech**: {pos}
- **Definition**: {definition}
- **Quoted Sentence**: "{quote}"
"""
    skels = engine.build_precomputed_target_skeletons(md, target_count=1, passage_level=passage_level)
    return skels[0] if skels else None


def test_treaty_distractor_assembly_no_tray_or_trek(engine):
    """Verifies that 'treaty' (noun.communication, B2) accesses Oxford Topics,
    blocks physical concrete objects ('tray') and hiking events ('trek'),
    and selects high-level diplomatic/agreement peers."""
    skel = _build_skeleton(
        engine,
        word="treaty",
        pos="noun",
        quote="Multiple international treaties have been proposed to limit the use of fossil fuels for this very reason.",
        definition="a formal written agreement between two or more countries or governments",
        passage_level="C1",
    )
    assert skel is not None
    opts = skel["prescribed_options"]
    assert "treaty" in opts
    assert len(opts) == 4

    # Ensure physical concrete objects and unrelated outdoor journey words are blocked
    assert "tray" not in opts, f"'tray' leaked into treaty options: {opts}"
    assert "trek" not in opts, f"'trek' leaked into treaty options: {opts}"
    for forbidden in ("plate", "box", "car", "dog"):
        assert forbidden not in opts, f"Concrete object '{forbidden}' leaked: {opts}"

    print(f"\n[PASS] Treaty prescribed options: {opts}")
    print(f"       Distractor mechanisms: {skel['distractor_mechanisms']}")


def test_advantage_distractor_assembly_no_sports_or_accidents(engine):
    """Verifies that 'advantage' in general context does not leak into sports ('soccer', 'game')
    or discrete physical accidents, and selects semantic peers from Language Activator / Oxford Topics."""
    skel = _build_skeleton(
        engine,
        word="advantage",
        pos="noun",
        quote="One major advantage of the new system is its high speed and reliability.",
        definition="something that helps you to be more successful than others, or that makes something better",
    )
    assert skel is not None
    opts = skel["prescribed_options"]
    assert "advantage" in opts
    assert len(opts) == 4

    # Critical cross-domain guards:
    # Must NOT contain ball sports or discrete accidents
    for forbidden in ("soccer", "basketball", "tennis", "accident", "volleyball", "baseball"):
        assert forbidden not in opts, f"Forbidden cross-domain word '{forbidden}' leaked into advantage distractors: {opts}"

    print(f"\n[PASS] Advantage prescribed options: {opts}")


def test_proliferation_distractor_assembly_no_accidents(engine):
    """Verifies that 'proliferation' (macro_process, C2) does not pick 'accident' (discrete_event, A2)
    or low-level elementary noise, but instead picks aligned process/cause-and-effect peers."""
    skel = _build_skeleton(
        engine,
        word="proliferation",
        pos="noun",
        quote="The rapid proliferation of nuclear weapons remains a serious global threat.",
        definition="a rapid increase in the number or amount of something",
        passage_level="C2",
    )
    assert skel is not None
    opts = skel["prescribed_options"]
    assert "proliferation" in opts
    assert len(opts) == 4

    assert "accident" not in opts, f"'accident' leaked into proliferation distractors: {opts}"
    for forbidden in ("cat", "dog", "school", "water", "soccer"):
        assert forbidden not in opts, f"Elementary or cross-domain word '{forbidden}' leaked: {opts}"

    print(f"\n[PASS] Proliferation prescribed options: {opts}")


def test_multi_level_cefr_nouns_verbs_adjectives(engine):
    """Runs a multi-level cross-domain validation across A1, A2, B1, B2, C1, and C2 targets."""
    test_cases = [
        # (word, pos, quote, definition, forbidden_words, passage_level)
        (
            "hospital", "noun",
            "She was taken to the nearest hospital after the incident.",
            "a large building where sick or injured people receive medical care",
            ["advantage", "proliferation", "speed", "accident"],
            "A1",
        ),
        (
            "warn", "verb",
            "Doctors warned patients about the dangers of smoking.",
            "to tell someone about a possible danger or problem",
            ["eat", "run", "sleep", "sing"],
            "B1",
        ),
        (
            "originate", "verb",
            "The tradition originated in ancient Greece centuries ago.",
            "to come from a particular place or start in a particular situation",
            ["buy", "cook", "paint"],
            "B2",
        ),
        (
            "deterioration", "noun",
            "The rapid deterioration of the weather forced them to turn back.",
            "the process of becoming progressively worse",
            ["accident", "car", "hospital", "soccer"],
            "C1",
        ),
        (
            "ubiquitous", "adj",
            "Smartphones have become ubiquitous in modern daily life.",
            "seeming to be everywhere at the same time",
            ["cheap", "hot", "cold", "sad"],
            "C2",
        ),
        (
            "extinct", "adj",
            "Inexpensive and seemingly abundant non-renewable energy from dead plants and extinct animals fueled the 20th-century economy, but geologists warn that many species are at risk.",
            "an extinct type of animal or plant does not exist any more",
            ["furry", "active", "hot", "cheap"],
            "B2",
        ),
    ]

    for word, pos, quote, defn, forbidden_words, p_lvl in test_cases:
        skel = _build_skeleton(
            engine,
            word=word,
            pos=pos,
            quote=quote,
            definition=defn,
            passage_level=p_lvl,
        )
        assert skel is not None, f"Skeleton failed for {word}"
        opts = skel["prescribed_options"]
        target = skel["target_word"]
        assert target in opts or word in opts
        assert len(opts) == 4
        for fw in forbidden_words:
            assert fw not in opts, f"Forbidden word '{fw}' present in {word} distractors: {opts}"
        print(f"\n[PASS] Level {p_lvl} {word} ({pos}) options: {opts}")
