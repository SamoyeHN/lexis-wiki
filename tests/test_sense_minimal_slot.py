# -*- coding: utf-8 -*-
"""Unit tests for 3-tier Sense-Locked Minimal Slot rescue pipeline."""

from librarian.config import config
from librarian.linguistics import LinguisticEngine as LE


def _disable_llm(monkeypatch):
    orig_get = config.get
    monkeypatch.setattr(
        config,
        "get",
        lambda k, default=None: False
        if k in ("enable_llm_lexical_distractors", "enable_llm_distractor_rerank", "enable_llm_vocab_selection")
        else orig_get(k, default),
    )


def test_tier1_example_fragments_slash_expansion_and_collision_avoidance():
    sense = {
        "pos": "noun",
        "sensenum": "1",
        "definition": "a statement that tells somebody that you will definitely do or not do something",
        "example_fragments": ["to make/keep/fulfil/break a promise"],
        "collocations": {},
    }
    frame = LE._project_sense_minimal_slot(
        sense, "promise", "promise", "noun", distractors=["threat", "excuse", "rumor"]
    )
    assert frame is not None
    assert "____" in frame
    assert "promise" not in frame.lower()
    assert "/" not in frame


def test_collocations_phrases_excluded_for_single_words_across_pos():
    """OALD `collocations.phrases` stores fixed set phrases/idioms/binomials and must not be
    projected as single-word cloze frames for noun, verb, adj, or adv."""
    cases = [
        (
            "noun",
            "ink",
            {
                "pos": "noun",
                "sensenum": "1",
                "definition": "coloured liquid for writing, drawing and printing",
                "patterns": ["in ink"],
                "examples": ["written in ink"],
                "collocations": {"phrases": ["pen and ink"]},
            },
        ),
        (
            "noun",
            "ability",
            {
                "pos": "noun",
                "sensenum": "1",
                "definition": "the fact that somebody/something is able to do something",
                "collocations": {"phrases": ["to the best of your ability"]},
            },
        ),
        (
            "adj",
            "absent",
            {
                "pos": "adjective",
                "sensenum": "1",
                "definition": "not in a place because of illness, etc.",
                "collocations": {"phrases": ["absent without leave"]},
            },
        ),
        (
            "adv",
            "free",
            {
                "pos": "adverb",
                "sensenum": "1",
                "definition": "without having to pay",
                "collocations": {"phrases": ["for free"]},
            },
        ),
        (
            "verb",
            "accuse",
            {
                "pos": "verb",
                "sensenum": "1",
                "definition": "to say that somebody has done something wrong",
                "collocations": {"phrases": ["stand accused of"]},
            },
        ),
    ]
    for pos, word, sense in cases:
        assert LE._project_sense_minimal_slot(sense, word, word, pos) is None, (
            f"{pos}:{word} should not project collocations.phrases"
        )


def test_tier3a_passive_be_vbn_prep_aligns_target_to_vbn(monkeypatch):
    _disable_llm(monkeypatch)
    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "saturate",
                "pos": "verb",
                "cefr": "C1",
                "definition": "to fill something/somebody completely with something so that it is impossible or useless to add any more",
                "quote": "The larger lesson, though, is that our thoughts are saturated with the familiar.",
                "example": "Newspapers were saturated with reports about the royal wedding.",
                "collocations": "be saturated (with something)",
            }
        ],
        target_count=1,
    )
    assert len(skels) == 1
    sk = skels[0]
    assert sk["target_word"] == "saturated"
    assert sk["anchor_downgrade"] is None
    assert sk["cloze_slot_frame"] is not None
    assert "with" in sk["cloze_slot_frame"].lower()


def test_tier3b_noun_to_inf_left_boundary_completion():
    sense = {
        "pos": "noun",
        "sensenum": "1",
        "is_shared_snippet": False,
        "definition": "strong pressure that makes somebody do something",
        "patterns": ["compulsion (to do something)"],
        "examples": ["You are under no compulsion to pay immediately."],
        "collocations": {"preposition": ["under compulsion"]},
    }
    frame = LE._project_sense_minimal_slot(
        sense,
        "compulsion",
        "compulsion",
        "noun",
        best_pattern="compulsion (to do something)",
    )
    assert frame == "... under no ____ to [verb]"


def test_adj_tier2_blocks_degree_adverb_and_attributive_guards():
    # Pure degree-adverb fragment ("to be a little/a bit/quite surprised") must be rejected
    surprised_sense = {
        "pos": "adjective",
        "example_fragments": ["to be a little/a bit/quite surprised"],
        "collocations": {},
    }
    assert (
        LE._project_sense_minimal_slot(
            surprised_sense, "surprised", "surprised", "adj", only_example_fragments=True
        )
        is None
    )

    # Attributive-only adj must reject predicative "to remain ____" and pick "____ <noun>"
    attr_sense = {
        "pos": "adjective",
        "example_fragments": ["to remain/stay academic", "academic qualifications/subjects"],
        "collocations": {},
    }
    assert (
        LE._project_sense_minimal_slot(
            attr_sense,
            "academic",
            "academic",
            "adj",
            is_attributive_only_adj=True,
            only_example_fragments=True,
        )
        == "... ____ qualifications"
    )


def test_noun_uncountable_guard_and_proper_noun_guard():
    uncountable_sense = {
        "pos": "noun",
        "example_fragments": ["a Dada movement", "the abolition of apartheid"],
        "collocations": {},
    }
    assert (
        LE._project_sense_minimal_slot(
            uncountable_sense,
            "abolition",
            "abolition",
            "noun",
            is_pure_uncountable=True,
            only_example_fragments=True,
        )
        == "... the ____ of apartheid"
    )

    # Proper-noun fragment ("Monty Python") must be rejected
    proper_sense = {
        "pos": "noun",
        "example_fragments": ["the humour of Monty Python"],
        "collocations": {},
    }
    assert (
        LE._project_sense_minimal_slot(
            proper_sense, "humour", "humour", "noun", only_example_fragments=True
        )
        is None
    )


def test_adj_firm_uses_tier2_example_fragments_over_hard_slicing(monkeypatch):
    _disable_llm(monkeypatch)
    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "firm",
                "pos": "adjective",
                "cefr": "B2",
                "definition": "not likely to change; strong and definite",
                "quote": "He was a firm believer in traditional values.",
                "example": "He was a firm believer in socialism.",
            }
        ],
        target_count=1,
    )
    assert len(skels) == 1
    frame = (skels[0].get("cloze_slot_frame") or "").lower()
    assert "socialism" not in frame
    assert "____" in frame


def test_tier2c_narrow_shared_sense_indices_admitted_and_wide_blocked():
    # Narrow cluster (2 sibling senses): `pressure` S5 (atmospheric pressure)
    pressure_s5 = {
        "pos": "noun",
        "sensenum": "5",
        "is_shared_snippet": True,
        "shared_sense_indices": [3, 5],
        "definition": "the force of the atmosphere on the earth's surface",
        "examples": ["A band of high pressure is moving east."],
        "collocations": {"adjective": ["elevated", "high", "low"]},
    }
    f_pressure = LE._project_sense_minimal_slot(
        pressure_s5, "pressure", "pressure", "noun", is_pure_uncountable=True
    )
    assert f_pressure is not None
    assert "____" in f_pressure
    assert "high" in f_pressure.lower()

    # Narrow cluster (3 sibling senses): `plan` S2 (drawing/map)
    plan_s2 = {
        "pos": "noun",
        "sensenum": "2",
        "is_shared_snippet": True,
        "shared_sense_indices": [2, 3, 4],
        "definition": "a drawing of a building, room, or town",
        "examples": ["The architects showed us a detailed drawing."],
        "collocations": {
            "verb_obj": ["draw", "file"],
            "adjective": ["street", "town", "seating"],
        },
    }
    f_plan = LE._project_sense_minimal_slot(plan_s2, "plan", "plan", "noun")
    assert f_plan is not None
    assert "____" in f_plan
    assert any(k in f_plan.lower() for k in ("draw", "file", "street", "town", "seating"))

    # Wide shared box (>3 sibling senses) must stay strictly blocked
    wide_shared = dict(pressure_s5, shared_sense_indices=[0, 1, 2, 3, 4, 5])
    assert (
        LE._project_sense_minimal_slot(
            wide_shared, "pressure", "pressure", "noun", is_pure_uncountable=True
        )
        is None
    )

    # Empty shared_sense_indices with is_shared_snippet=True must stay strictly blocked
    empty_shared = dict(pressure_s5, shared_sense_indices=[])
    assert (
        LE._project_sense_minimal_slot(
            empty_shared, "pressure", "pressure", "noun", is_pure_uncountable=True
        )
        is None
    )

