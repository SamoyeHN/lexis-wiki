"""Hermetic unit tests for unified `ValencyProfile` and `ValencyResolver`."""

import pytest

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.valency_profile import (
    ValencyProfile,
    ValencyResolver,
    normalize_valency_pos,
    strip_infinitive_to,
)


def _make_resolver(entries=None, oxford=None, bbi=None, adj_map=None):
    entries = entries or {}
    oxford = oxford or {}
    bbi = bbi or {}

    def get_entry(word):
        return entries.get(word)

    def get_collocs(word, pos=None, **_kwargs):
        if (word, pos) in oxford:
            return oxford[(word, pos)]
        return oxford.get(word, {})

    def get_bbi(word, pos):
        return bbi.get((word, pos))

    return ValencyResolver(
        get_ldoce_entry=get_entry,
        get_pedlex_collocations=get_collocs,
        get_bbi_valency=get_bbi,
        adj_prep_valency_map=adj_map or {},
    )


def test_normalize_valency_pos_and_strip_infinitive_to():
    assert normalize_valency_pos("v") == "verb"
    assert normalize_valency_pos("VBG") == "verb"
    assert normalize_valency_pos("n") == "noun"
    assert normalize_valency_pos("NNP") == "noun"
    assert normalize_valency_pos("adj") == "adjective"
    assert normalize_valency_pos("a") == "adjective"
    assert normalize_valency_pos("JJ") == "adjective"
    assert normalize_valency_pos("adv") == "adverb"
    assert normalize_valency_pos("RB") == "adverb"
    assert normalize_valency_pos("") == ""

    assert "to" not in strip_infinitive_to("decide to do something")
    assert "to" not in strip_infinitive_to("be likely to")
    assert "to" not in strip_infinitive_to("be pleased to hear")


def test_infinitive_to_excluded_while_prepositional_to_kept():
    entries = {
        "likely": {
            "pos": "adjective",
            "senses": [
                {
                    "pos": "adjective",
                    "patterns": ["be likely to do something", "be likely to"],
                    "syntax_codes": [],
                }
            ],
        },
        "accustomed": {
            "pos": "adjective",
            "senses": [
                {
                    "pos": "adjective",
                    "patterns": ["accustomed to something"],
                    "syntax_codes": ["F_to"],
                }
            ],
        },
    }
    resolver = _make_resolver(entries=entries)

    likely_prof = resolver.resolve("likely", pos="adj")
    assert "to" not in likely_prof.post_head_preps("ldoce")
    assert "to" not in likely_prof.post_head_preps("recall")

    accustomed_prof = resolver.resolve("accustomed", pos="adj")
    assert "to" in accustomed_prof.post_head_preps("ldoce")
    assert "to" in accustomed_prof.post_head_preps("recall")


def test_multi_pos_isolation_between_noun_and_verb():
    entries = {
        "study": {
            "pos": "verb",
            "base_word": "study",
            "senses": [
                {
                    "pos": "verb",
                    "patterns": ["study for something"],
                    "syntax_codes": ["F_about"],
                },
                {
                    "pos": "noun",
                    "patterns": ["study of something"],
                    "syntax_codes": ["F_into"],
                },
            ],
        }
    }
    oxford = {
        ("study", "verb"): {"prep": ["for"]},
        ("study", "noun"): {"prep": ["of", "into"]},
    }
    resolver = _make_resolver(entries=entries, oxford=oxford)

    noun_prof = resolver.resolve("study", pos="noun")
    assert noun_prof.post_head_preps("ldoce") == {"of", "into"}
    assert noun_prof.post_head_preps("recall") == {"of", "into"}

    verb_prof = resolver.resolve("study", pos="verb")
    assert verb_prof.post_head_preps("ldoce") == {"for", "about"}
    assert verb_prof.post_head_preps("recall") == {"for", "about"}


def test_noun_bbi_preps_stay_isolated_while_verb_d_and_adj_enter_post_preps():
    bbi = {
        ("crisis", "noun"): {
            "word": "crisis",
            "pos": "noun",
            "verb_codes": [],
            "prep_patterns": ["in"],
            "tr_prep_patterns": [],
            "comp_patterns": ["that_subj"],
            "verb_collocs": ["face"],
            "adj_collocs": ["economic"],
        },
        ("rely", "verb"): {
            "word": "rely",
            "pos": "verb",
            "verb_codes": ["D"],
            "prep_patterns": ["on", "upon"],
            "tr_prep_patterns": [],
            "comp_patterns": [],
            "verb_collocs": [],
            "adj_collocs": [],
        },
        ("sleep", "verb"): {
            "word": "sleep",
            "pos": "verb",
            "verb_codes": ["I"],
            "prep_patterns": ["in"],
            "tr_prep_patterns": [],
            "comp_patterns": [],
            "verb_collocs": [],
            "adj_collocs": [],
        },
        ("allergic", "adjective"): {
            "word": "allergic",
            "pos": "adjective",
            "verb_codes": [],
            "prep_patterns": ["to"],
            "tr_prep_patterns": [],
            "comp_patterns": [],
            "verb_collocs": [],
            "adj_collocs": [],
        },
    }
    resolver = _make_resolver(bbi=bbi)

    crisis = resolver.resolve("crisis", pos="noun")
    assert crisis.bbi_noun_preps == frozenset({"in"})
    assert "in" not in crisis.post_head_preps("ldoce")
    assert "in" not in crisis.post_head_preps("strict")
    assert "in" in crisis.post_head_preps("recall")
    assert crisis.has_comp_pattern("that_subj")

    rely = resolver.resolve("rely", pos="verb")
    assert rely.bbi_post_preps == frozenset({"on", "upon"})
    assert rely.post_head_preps("strict") == {"on", "upon"}
    assert rely.has_verb_code("D")

    sleep = resolver.resolve("sleep", pos="verb")
    assert sleep.bbi_post_preps == frozenset()
    assert sleep.post_head_preps("recall") == set()

    allergic = resolver.resolve("allergic", pos="adj")
    assert allergic.bbi_post_preps == frozenset({"to"})
    assert allergic.post_head_preps("strict") == {"to"}


def test_ldoce_syntax_codes_pattern_bundles_and_projection_modes():
    entries = {
        "insight": {
            "pos": "noun",
            "senses": [
                {
                    "pos": "noun",
                    "patterns": [],
                    "pattern_bundles": [{"pattern": "insight into something"}],
                    "syntax_codes": ["F_to"],
                }
            ],
        },
        "immune": {
            "pos": "adjective",
            "senses": [
                {
                    "pos": "adjective",
                    "patterns": ["immune from something"],
                    "syntax_codes": [],
                }
            ],
        },
    }
    oxford = {("immune", "adj"): {"prep": ["against"]}}
    bbi = {
        ("immune", "adjective"): {
            "verb_codes": [],
            "prep_patterns": ["to"],
            "comp_patterns": [],
            "tr_prep_patterns": [],
            "verb_collocs": [],
            "adj_collocs": [],
        }
    }
    adj_map = {"from": ["immune"]}
    resolver = _make_resolver(entries=entries, oxford=oxford, bbi=bbi, adj_map=adj_map)

    insight = resolver.resolve("insight", pos="noun")
    assert insight.ldoce_post_preps == frozenset({"into", "to"})

    immune = resolver.resolve("immune", pos="adj")
    assert immune.post_head_preps("ldoce") == {"from"}
    assert immune.post_head_preps("strict") == {"from", "to"}
    assert immune.post_head_preps("recall") == {"from", "to", "against"}

    with pytest.raises(ValueError, match="Unknown valency mode"):
        immune.post_head_preps("invalid")


def test_linguistic_engine_facade_delegates_consistently(monkeypatch):
    entries = {
        "insight": {
            "pos": "noun",
            "senses": [
                {
                    "pos": "noun",
                    "patterns": ["insight into something"],
                    "syntax_codes": ["F_into"],
                }
            ],
        }
    }
    monkeypatch.setattr(LinguisticEngine, "get_ldoce_entry", classmethod(lambda cls, w: entries.get(w)))
    monkeypatch.setattr(
        LinguisticEngine,
        "get_pedlex_collocations",
        classmethod(lambda cls, w=None, pos=None, **_kw: {"prep": ["of"]} if w == "insight" and pos == "noun" else {}),
    )
    monkeypatch.setattr(LinguisticEngine, "get_bbi_valency", classmethod(lambda cls, w, pos: None))

    prof = LinguisticEngine.get_valency_profile("insight", pos="noun")
    assert isinstance(prof, ValencyProfile)
    assert LinguisticEngine.get_ldoce_preps("insight", pos="noun") == {"into"}
    assert LinguisticEngine.get_governed_prepositions("insight", pos="noun") == {"into", "of"}
