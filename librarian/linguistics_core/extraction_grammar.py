"""
Backward-compatible ExtractionGrammarMixin forwarding shim delegating to GrammarExtractor.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .grammar_extractor import GrammarExtractor

__all__ = ["ExtractionGrammarMixin", "GrammarExtractor"]


class ExtractionGrammarMixin:
    """Thin classmethod facade delegating grammar extraction to a default GrammarExtractor."""

    _grammar_extractor_instance: Optional[GrammarExtractor] = None
    _grammar_extractor_nlp_id: Optional[int] = None

    @classmethod
    def get_grammar_extractor(cls) -> GrammarExtractor:
        """Return a cached GrammarExtractor wired to LinguisticEngine collaborators."""
        nlp = cls.get_spacy()
        nlp_id = id(nlp) if nlp is not None else None
        if (
            cls._grammar_extractor_instance is None
            or cls._grammar_extractor_nlp_id != nlp_id
        ):
            cls._grammar_extractor_instance = GrammarExtractor(
                nlp=nlp,
                is_stative_participle=lambda surf, lem: cls.is_stative_participle(surf, lem),
                is_byline_or_meta_line=lambda s: cls._is_byline_or_meta_line(s),
                text_contains_form=lambda text, form, **kw: cls.text_contains_form(text, form, **kw),
                tokenize_sentences=lambda text: cls.tokenize_and_index_sentences(text),
                calculate_text_cefr=lambda text: cls.calculate_text_cefr(text),
                get_cefr_analyzer=lambda: cls.get_cefr_analyzer(),
                grammar_alert_lookup=lambda w, **kw: cls.get_ldoce_grammar_alert(w, **kw),
            )
            cls._grammar_extractor_nlp_id = nlp_id
        return cls._grammar_extractor_instance

    @classmethod
    def classify_grammar_dependency(cls, sentence: str) -> Optional[str]:
        return cls.get_grammar_extractor().classify_grammar_dependency(sentence)

    @classmethod
    def generate_cobuild_formula(cls, sentence: str, category: Optional[str] = None) -> str:
        return cls.get_grammar_extractor().generate_cobuild_formula(sentence, category=category)

    @classmethod
    def mine_grammar_skeletons(
        cls,
        sentence_pool: Dict[str, str],
        target_count: int = 5,
        syllabus_grammar: Optional[List[str]] = None,
        cefr_band: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        return cls.get_grammar_extractor().mine_grammar_skeletons(
            sentence_pool,
            target_count=target_count,
            syllabus_grammar=syllabus_grammar,
            cefr_band=cefr_band,
        )

    @classmethod
    def get_grammar_profiles_data(cls) -> Dict[str, Any]:
        return cls.get_grammar_extractor().get_grammar_profiles_data()

    @classmethod
    def resolve_grammar_cefr_band(
        cls, text_or_pool: Union[str, Dict[str, str], List[str]]
    ) -> str:
        return cls.get_grammar_extractor().resolve_grammar_cefr_band(text_or_pool)

    @classmethod
    def match_cobuild_grammar_profile(
        cls,
        formula: str,
        quote: str,
        category: str = "",
        cefr_band: str = "B1_B2",
        pattern_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return cls.get_grammar_extractor().match_cobuild_grammar_profile(
            formula,
            quote,
            category=category,
            cefr_band=cefr_band,
            pattern_id=pattern_id,
        )

    @classmethod
    def _select_profile_variant(
        cls,
        profile: Dict[str, Any],
        quote: str,
        full_text: str,
        used_imitations: Set[str],
        used_mistakes: Set[str],
        formula: str = "",
    ) -> Tuple[str, str]:
        return cls.get_grammar_extractor()._select_profile_variant(
            profile,
            quote,
            full_text=full_text,
            used_imitations=used_imitations,
            used_mistakes=used_mistakes,
            formula=formula,
        )

    @classmethod
    def extract_deterministic_grammar(
        cls,
        text: str,
        sentence_pool: Optional[Dict[str, str]] = None,
        target_count: int = 5,
        syllabus_grammar: Optional[List[str]] = None,
        cefr_band: Optional[str] = None,
        enable_llm_review: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        return cls.get_grammar_extractor().extract_deterministic_grammar(
            text,
            sentence_pool=sentence_pool,
            target_count=target_count,
            syllabus_grammar=syllabus_grammar,
            cefr_band=cefr_band,
            enable_llm_review=enable_llm_review,
        )
