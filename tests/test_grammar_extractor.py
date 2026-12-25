"""Hermetic unit tests for the standalone GrammarExtractor composable service."""

from __future__ import annotations

import spacy

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.grammar_extractor import GrammarExtractor

_NLP = spacy.load("en_core_web_sm")


def _sample_profiles(label: str = "HermeticProfile") -> dict:
    return {
        "profiles": {
            "fronted_negative_inversion": {
                "name": f"{label} Inversion",
                "category": "Rhetoric & Emphasis",
                "pattern_formula": "Not only + [Aux] + [Subject] + [VP], but + [Subject] + [also] + [VP]",
                "priority": {"A1_A2": 75, "B1_B2": 95, "C1_C2": 95},
                "tiers": {
                    "B1_B2": {
                        "pedagogical_function": "Highlights paired arguments with inverted auxiliary.",
                        "imitation_example": "Not only did the team finish early, but they also verified every result.",
                        "common_mistakes": "Grammar Warning (Inversion): Do not omit the auxiliary after 'Not only'.",
                        "variants": [],
                    }
                },
            },
            "dummy_it_extraposition": {
                "name": f"{label} Dummy-It",
                "category": "Information Packaging",
                "pattern_formula": "It + [be] + [Adj] + to + [VP]",
                "priority": {"A1_A2": 80, "B1_B2": 90, "C1_C2": 85},
                "tiers": {
                    "B1_B2": {
                        "pedagogical_function": "Packages an infinitive evaluation smoothly.",
                        "imitation_example": "It is essential to check the sensor readings before launch.",
                        "common_mistakes": "Grammar Warning (Extraposition): Do not drop dummy subject 'It'.",
                        "variants": [],
                    }
                },
            },
        },
        "fallbacks": {
            "Rhetoric & Emphasis": {
                "name": f"{label} Rhetoric Fallback",
                "category": "Rhetoric & Emphasis",
                "priority": {"B1_B2": 70},
                "tiers": {
                    "B1_B2": {
                        "pedagogical_function": "Emphasizes a rhetorical contrast.",
                        "imitation_example": "What matters most is transparent communication.",
                        "common_mistakes": "Grammar Warning (Rhetoric): Keep parallel clause structure.",
                        "variants": [],
                    }
                },
            },
            "Information Packaging": {
                "name": f"{label} Info Fallback",
                "category": "Information Packaging",
                "priority": {"B1_B2": 70},
                "tiers": {
                    "B1_B2": {
                        "pedagogical_function": "Organizes clause information clearly.",
                        "imitation_example": "The report that arrived yesterday summarized all key findings.",
                        "common_mistakes": "Grammar Warning (Syntax): Keep main and subordinate predicates aligned.",
                        "variants": [],
                    }
                },
            },
        },
    }


def test_classify_and_generate_formula_hermetic():
    extractor = GrammarExtractor(_NLP, profiles=_sample_profiles())

    s_inv = "Not only did the crew repair the engine, but they also saved the spacecraft."
    assert extractor.classify_grammar_dependency(s_inv) == "Rhetoric & Emphasis"
    f_inv = extractor.generate_cobuild_formula(s_inv, category="Rhetoric & Emphasis")
    assert "Not only" in f_inv

    s_pass = "The delicate instruments were carefully calibrated by the senior engineers."
    assert extractor.classify_grammar_dependency(s_pass) == "Information Packaging"
    f_pass = extractor.generate_cobuild_formula(s_pass, category="Information Packaging")
    assert "[Subject]" in f_pass

    s_if = "If a nation is essentially disunited, it relies heavily on central administration."
    assert extractor.classify_grammar_dependency(s_if) == "Logic & Stance"
    f_if = extractor.generate_cobuild_formula(s_if, category="Logic & Stance")
    assert "If" in f_if


def test_extract_deterministic_grammar_without_pedlex(monkeypatch):
    def _boom(*_a, **_kw):
        raise AssertionError("GrammarExtractor must run without PedLex DB calls")

    monkeypatch.setattr(LinguisticEngine, "get_ldoce_entry", classmethod(_boom))
    monkeypatch.setattr(LinguisticEngine, "get_ldoce_grammar_alert", classmethod(_boom))

    extractor = GrammarExtractor(_NLP, profiles=_sample_profiles("Isolated"))
    passage = (
        "Space Exploration Overview. "
        "Not only did the crew repair the engine quickly, but they also stabilized the orbit. "
        "It is essential to measure the remaining fuel before attempting a landing."
    )
    items = extractor.extract_deterministic_grammar(passage, target_count=3, cefr_band="B1_B2")
    assert len(items) >= 2
    topics = {it["syntax_topic"] for it in items}
    assert any(t.startswith("Isolated") for t in topics)
    for it in items:
        assert it["cefr_band"] == "B1_B2"
        assert it["imitation_example"]
        assert it["common_mistakes"]


def test_grammar_extractor_instances_have_isolated_profiles():
    ext_a = GrammarExtractor(_NLP, profiles=_sample_profiles("Alpha"))
    ext_b = GrammarExtractor(_NLP, profiles=_sample_profiles("Beta"))

    prof_a = ext_a.match_cobuild_grammar_profile(
        "It + [be] + [Adj] + to + [VP]",
        "It is crucial to test the valves before launch.",
        category="Information Packaging",
        cefr_band="B1_B2",
        pattern_id="dummy_it_extraposition",
    )
    prof_b = ext_b.match_cobuild_grammar_profile(
        "It + [be] + [Adj] + to + [VP]",
        "It is crucial to test the valves before launch.",
        category="Information Packaging",
        cefr_band="B1_B2",
        pattern_id="dummy_it_extraposition",
    )
    assert prof_a["name"] == "Alpha Dummy-It"
    assert prof_b["name"] == "Beta Dummy-It"


def test_linguistic_engine_forwarding_shim_compatibility():
    passage = (
        "Not only did the crew repair the outer hull, but they also saved the flight data. "
        "It is vital to verify every valve before ignition begins."
    )
    items = LinguisticEngine.extract_deterministic_grammar(passage, target_count=3)
    assert items
    assert all(it.get("pattern_formula") and it.get("profile_id") is not None for it in items)


def test_grammar_veto_and_rerank_via_llm_vetoes_false_positive_and_dedupes():
    from unittest.mock import MagicMock, patch

    ext = GrammarExtractor(_NLP, profiles=_sample_profiles())
    cands = [
        {"profile_id": "conditional_clause_if", "category": "Logic & Stance", "pattern_formula": "If...", "quote": "If I am right, wait."},
        {"profile_id": "relative_clause_restrictive", "category": "Information Packaging", "pattern_formula": "who...", "quote": "If I am right, wait."},
        {"profile_id": "cleft_focus", "category": "Rhetoric & Emphasis", "pattern_formula": "It + be + X + that", "quote": "It's a word that tells you about a verb."},
        {"profile_id": "participial_adjunct", "category": "Information Packaging", "pattern_formula": "V-ed..., S + VP", "quote": "Equipped with grammar, you succeed."},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "vetoed": [
                {"id": 2, "reason": "Duplicate quote of #1"},
                {"id": 3, "reason": "Referential It, not a cleft construction"},
            ],
            "selected_ids": [4, 1],
        }
        mock_llm_cls.return_value = mock_inst
        out = ext._veto_and_rerank_grammar_via_llm(
            cands, target_count=2, cefr_band="B1_B2", enable_llm_review=True
        )
    assert [it["profile_id"] for it in out] == ["participial_adjunct", "conditional_clause_if"]


def test_grammar_veto_and_rerank_falls_back_cleanly_on_error():
    from unittest.mock import MagicMock, patch

    ext = GrammarExtractor(_NLP, profiles=_sample_profiles())
    cands = [
        {"profile_id": "a", "category": "Logic & Stance", "pattern_formula": "If...", "quote": "Sentence A."},
        {"profile_id": "b", "category": "Information Packaging", "pattern_formula": "V-ed...", "quote": "Sentence B."},
        {"profile_id": "c", "category": "Rhetoric & Emphasis", "pattern_formula": "Not only...", "quote": "Sentence C."},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.side_effect = RuntimeError("LLM unavailable")
        mock_llm_cls.return_value = mock_inst
        out = ext._veto_and_rerank_grammar_via_llm(
            cands, target_count=2, cefr_band="B1_B2", enable_llm_review=True
        )
    assert [it["profile_id"] for it in out] == ["a", "b"]


def test_grammar_veto_and_rerank_auto_skips_under_pytest():
    from unittest.mock import patch

    ext = GrammarExtractor(_NLP, profiles=_sample_profiles())
    cands = [
        {"profile_id": "a", "category": "Logic & Stance", "pattern_formula": "If...", "quote": "Sentence A."},
        {"profile_id": "b", "category": "Information Packaging", "pattern_formula": "V-ed...", "quote": "Sentence B."},
    ]
    with patch("librarian.llm.LLMClient", side_effect=AssertionError("LLM must not be called under pytest")):
        out = ext._veto_and_rerank_grammar_via_llm(
            cands, target_count=2, cefr_band="B1_B2", enable_llm_review=None
        )
    assert [it["profile_id"] for it in out] == ["a", "b"]


def test_imitation_instantiates_formula_catches_literal_anchor_mismatch():
    ext = GrammarExtractor(_NLP, profiles=_sample_profiles())
    assert not ext._imitation_instantiates_formula(
        "[S] + may + have + [V3]",
        "The engineers could have adjusted the valve earlier.",
    )
    assert ext._imitation_instantiates_formula(
        "[S] + may + have + [V3]",
        "The engineers may have adjusted the valve earlier.",
    )
    assert not ext._imitation_instantiates_formula(
        "The + confidence + that/of + [Proposition Clause]",
        "The assumption that longer hours increase output is flawed.",
    )


