# -*- coding: utf-8 -*-
"""Regression tests for blueprint pre-flight invariants (0-token)."""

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


def test_project_dictionary_pattern_normalizes_persevere_doing_something():
    frame = LE._project_dictionary_pattern_to_frame(
        "persevere (in something doing something)",
        "persevere",
        "persevere",
        "verb",
    )
    assert frame == "... ____ in [something]"

    frame_gerund = LE._project_dictionary_pattern_to_frame(
        "resist doing something",
        "resist",
        "resist",
        "verb",
    )
    assert frame_gerund == "... ____ [doing something]"


def test_effort_no_dangling_to_be(monkeypatch):
    _disable_llm(monkeypatch)
    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "effort",
                "pos": "noun",
                "cefr": "B1",
                "definition": "an attempt to do something especially when it is difficult to do",
                "quote": "Students need to make an effort to improve.",
                "example": "Please make an effort to be on time.",
                "collocations": "make an effort to do something",
            }
        ],
        target_count=1,
    )
    assert len(skels) == 1
    frame = skels[0]["cloze_slot_frame"] or ""
    assert not frame.endswith("to be")
    assert "[sb]" not in frame and "[doing sth]" not in frame


def test_appoint_no_sb_bracket_and_no_double_key(monkeypatch):
    _disable_llm(monkeypatch)
    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "appoint",
                "pos": "verb",
                "cefr": "B2",
                "definition": "to choose someone for a job or position of responsibility",
                "quote": "The board decided to appoint her to lead the team.",
                "example": "He promised to appoint more women to senior positions.",
                "collocations": "appoint somebody to do something",
            }
        ],
        target_count=1,
    )
    assert len(skels) == 1
    sk = skels[0]
    frame = sk["cloze_slot_frame"] or ""
    assert "[sb]" not in frame
    opts = sk["prescribed_options"]
    assert 0 <= sk["correct_answer_index"] < len(opts)
    assert opts[sk["correct_answer_index"]].lower() == sk["target_word"].lower()
    for o in opts:
        if o.lower() != sk["target_word"].lower():
            is_dk, _ = LE.double_key_collision(
                "appoint", o.lower(), anchor=sk["context_anchor"], anchor_type=sk["anchor_type"], pos="verb", quote=sk.get("licensed_quote")
            )
            has_clash, _ = LE.evaluate_syntactic_slot_clash(
                "appoint", o.lower(), anchor=sk["context_anchor"], anchor_type=sk["anchor_type"], pos="verb", quote=sk.get("licensed_quote")
            )
            assert not (is_dk and not has_clash)


def test_invalid_answer_idx_never_out_of_bounds_for_sparse_adverb(monkeypatch):
    _disable_llm(monkeypatch)
    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "typically",
                "pos": "adverb",
                "cefr": "B1",
                "definition": "used to say that something usually happens in the way that you are stating",
                "quote": "Typically, the course lasts six weeks.",
                "example": "Typically, he would come in late and then say that he had to go early.",
            }
        ],
        target_count=1,
    )
    assert len(skels) == 1
    sk = skels[0]
    opts = sk["prescribed_options"]
    assert 0 <= sk["correct_answer_index"] < len(opts)
    assert opts[sk["correct_answer_index"]].lower() == sk["target_word"].lower()
