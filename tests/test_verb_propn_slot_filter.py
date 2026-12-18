# -*- coding: utf-8 -*-
"""Regression tests for filtering proper nouns / named entities from verb object slots."""

from librarian.linguistics import LinguisticEngine


def test_select_verb_2a_2b_skips_proper_noun_harley_davidson():
    ride_sense = {
        "pos": "verb",
        "definition": "to sit on and control a bicycle, motorcycle, etc.",
        "examples": [
            "The boys were riding their bikes around the streets.",
            "He rode a Harley Davidson.",
            "It 's like riding a bicycle: one day you can't and the next day you can.",
        ],
        "collocations": {},
    }
    frame = LinguisticEngine.select_verb_2a_2b_concrete_frame(
        ride_sense, "ride", "ride", verb_form_tag="VB"
    )
    assert frame == "... to ____ a bicycle"


def test_select_verb_2a_2b_returns_none_when_only_proper_nouns():
    visit_sense = {
        "pos": "verb",
        "definition": "to go to see a place",
        "examples": [
            "She visited Paris last summer.",
        ],
        "collocations": {},
    }
    assert (
        LinguisticEngine.select_verb_2a_2b_concrete_frame(
            visit_sense, "visit", "visit", verb_form_tag="VB"
        )
        is None
    )

    buy_sense = {
        "pos": "verb",
        "definition": "to obtain something by paying money",
        "examples": [
            "He bought an iPhone yesterday.",
        ],
        "collocations": {},
    }
    assert (
        LinguisticEngine.select_verb_2a_2b_concrete_frame(
            buy_sense, "buy", "buy", verb_form_tag="VB"
        )
        is None
    )


def test_select_verb_2a_2b_keeps_common_noun_objects():
    recycle_sense = {
        "pos": "verb",
        "definition": "to treat things that have already been used so they can be used again",
        "examples": ["The factory recycles 85% of its paper."],
        "collocations": {"noun": ["paper"]},
    }
    assert (
        LinguisticEngine.select_verb_2a_2b_concrete_frame(
            recycle_sense, "recycle", "recycles", verb_form_tag="VBZ"
        )
        == "... ____ paper"
    )
