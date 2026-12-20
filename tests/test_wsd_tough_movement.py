# -*- coding: utf-8 -*-
"""Regression tests for pure syntactic Tough-Movement (ADJ + to + V) WSD handling."""

from librarian.linguistics import LinguisticEngine


def test_tough_movement_shape_locks_transitive_sense():
    eng = LinguisticEngine()
    entry = eng.get_ldoce_entry("shape")
    if not entry:
        return
    sent = (
        "Fortunately, however, ancient men made tools of stone, especially flint, "
        "because this is easier to shape than other kinds."
    )
    defn = "to make something have a particular shape, especially by pressing it"
    idx, _score, _gap, _conf, _scores = eng._lock_sense(
        entry,
        definition=defn,
        quote=sent,
        target_pos="verb",
        return_scores=True,
    )
    locked_def = (entry["senses"][idx].get("definition") or "").lower()
    assert "into a particular shape" in locked_def
    assert "hit or kick" not in locked_def


def test_tough_movement_shape_locks_without_definition():
    eng = LinguisticEngine()
    entry = eng.get_ldoce_entry("shape")
    if not entry:
        return
    sent = (
        "Fortunately, however, ancient men made tools of stone, especially flint, "
        "because this is easier to shape than other kinds."
    )
    idx, _score, _gap, _conf, _scores = eng._lock_sense(
        entry,
        definition=None,
        quote=sent,
        target_pos="verb",
        return_scores=True,
    )
    locked_def = (entry["senses"][idx].get("definition") or "").lower()
    assert "into a particular shape" in locked_def


def test_bare_active_intransitive_still_prefers_intransitive_sense():
    eng = LinguisticEngine()
    entry = eng.get_ldoce_entry("shape")
    if not entry:
        return
    sent = "Our plans for the new project are shaping well."
    idx, _score, _gap, _conf, _scores = eng._lock_sense(
        entry,
        definition=None,
        quote=sent,
        target_pos="verb",
        return_scores=True,
    )
    locked_gram = (entry["senses"][idx].get("grammar") or "").lower()
    assert "intransitive" in locked_gram
