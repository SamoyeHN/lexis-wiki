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


def test_tier2_shared_phrases_gated_by_sense_preposition():
    s1 = {
        "pos": "noun",
        "sensenum": "1",
        "is_shared_snippet": True,
        "definition": "the power or right to do or say what you want",
        "patterns": ["freedom of something", "freedom to do something"],
        "examples": ["Press freedom is under attack."],
        "collocations": {"phrases": ["freedom of choice", "freedom of expression", "freedom of speech"]},
    }
    f1 = LE._project_sense_minimal_slot(s1, "freedom", "freedom", "noun")
    assert f1 is not None and "____ of " in f1

    s5 = {
        "pos": "noun",
        "sensenum": "5",
        "is_shared_snippet": True,
        "definition": "the state of not being affected by the thing mentioned",
        "patterns": ["freedom from something"],
        "examples": ["freedom from fear"],
        "collocations": {"phrases": ["freedom of choice", "freedom of expression", "freedom of speech"]},
    }
    f5 = LE._project_sense_minimal_slot(s5, "freedom", "freedom", "noun")
    assert f5 is None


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
