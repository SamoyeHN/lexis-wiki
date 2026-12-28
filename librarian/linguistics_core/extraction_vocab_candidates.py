"""
Deterministic academic vocabulary candidate mining and Top-K candidate pool generation.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("librarian.linguistics")


class ExtractionVocabCandidatesMixin:
    _CORE_STRUCTURAL_FUNC_WORDS = frozenset({
        "in", "at", "on", "to", "for", "with", "from", "by", "of", "about",
        "out", "off", "up", "down", "like",
        "and", "but", "or", "nor", "so", "yet",
        "if", "when", "as", "than", "that", "because",
    })
    _ELEMENTARY_FUNC_WORDS = frozenset({
        "into", "onto", "under", "above", "below", "between", "among",
        "around", "behind", "across", "through", "before", "after",
        "during", "until", "till", "since", "while", "without",
        "once", "where", "wherever", "whenever", "against", "towards", "toward",
        "over", "along", "near", "past",
    })
    _INTERMEDIATE_FUNC_WORDS = frozenset({
        "although", "though", "unless", "whether", "within", "beyond",
        "besides", "except", "despite", "throughout", "upon",
    })

    @classmethod
    def _has_ldoce_pos_sense(cls, word: str, target_pos: str) -> bool:
        """Return True when `word` is a non-derived LDOCE headword carrying `target_pos`."""
        if not word:
            return False
        ent = cls.get_ldoce_entry(word)
        if not isinstance(ent, dict) or ent.get("kind") == "derived":
            return False
        if str(ent.get("word") or "").strip().lower() != word:
            return False
        if target_pos in str(ent.get("pos") or "").lower():
            return True
        pos_all = ent.get("pos_all")
        if isinstance(pos_all, (list, tuple)):
            if any(target_pos in str(p or "").lower() for p in pos_all):
                return True
        elif target_pos in str(pos_all or "").lower():
            return True
        return any(
            isinstance(s, dict) and target_pos in str(s.get("pos") or "").lower()
            for s in (ent.get("senses") or [])
        )

    @classmethod
    def _has_ldoce_preposition_sense(cls, word: str) -> bool:
        """Return True when `word` is an authoritative non-derived LDOCE preposition entry."""
        return cls._has_ldoce_pos_sense(word, "preposition")

    @classmethod
    def _has_ldoce_conjunction_sense(cls, word: str) -> bool:
        """Return True when `word` is an authoritative non-derived LDOCE conjunction entry."""
        return cls._has_ldoce_pos_sense(word, "conjunction")

    @classmethod
    def mine_vocabulary_skeletons(
        cls,
        text: str,
        target_count: int = 20,
        passage_cefr: Optional[str] = None,
        prior_words: Optional[Set[str]] = None,
        prior_word_pos: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deterministically mines genuine academic vocabulary targets from the indexed sentence pool.
        Uses spaCy context-aware lemmatization to extract base dictionary headwords,
        prioritizes the Academic Word List (AWL 560), and filters out low-value everyday words.

        Returns list of dicts:
            [{
                "sid": "S-1",
                "quote": "full sentence text",
                "word": "autonomy",
                "part_of_speech": "noun",
                "is_awl": True
            }, ...]
        """
        _, pool = cls.tokenize_and_index_sentences(text)
        if not pool:
            return []

        nlp = cls.get_spacy()
        eff_cefr = (passage_cefr or cls.calculate_text_cefr(text) or "B1").strip().upper()
        _CEFR_RANK = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        eff_cefr_rank = _CEFR_RANK.get(eff_cefr, 3)
        blocked_func_words = set(cls._CORE_STRUCTURAL_FUNC_WORDS)
        if eff_cefr_rank >= 3:
            blocked_func_words.update(cls._ELEMENTARY_FUNC_WORDS)
        if eff_cefr_rank >= 4:
            blocked_func_words.update(cls._INTERMEDIATE_FUNC_WORDS)
        prior_words_l = {str(w).strip().lower() for w in (prior_words or set()) if w}
        prior_wp_l = {str(wp).strip().lower() for wp in (prior_word_pos or set()) if wp}
        _POS_TO_LEDGER = {
            "noun": "noun",
            "verb": "verb",
            "adjective": "adj",
            "adverb": "adv",
            "preposition": "prep",
            "conjunction": "conj",
        }

        # Closed whitelist of parts of speech accepted by schema
        VALID_POS_MAP = {
            "NOUN": "noun",
            "VERB": "verb",
            "ADJ": "adjective",
            "ADV": "adverb",
        }

        # Exclude trivial grammaticalized or ultra-common verbs/words
        TRIVIAL_WORDS = frozenset({
            "be", "have", "do", "say", "get", "make", "go", "know", "take", "see",
            "come", "think", "look", "want", "give", "use", "find", "tell", "ask",
            "work", "seem", "feel", "try", "leave", "call", "good", "new", "first",
            "last", "long", "great", "little", "own", "other", "old", "right", "big",
            "high", "different", "small", "large", "next", "early", "young", "important",
            "few", "public", "bad", "same", "able", "man", "woman", "person", "people",
            "child", "time", "year", "day", "way", "thing", "life", "hand", "part",
            "eye", "place", "case", "week", "company", "system", "program", "question",
            "government", "number", "night", "point", "home", "water", "room", "mother",
            "area", "money", "story", "fact", "month", "lot", "study", "book",
            "word", "business", "issue", "side", "kind", "head", "house", "service",
            "friend", "father", "power", "hour", "game", "line", "end", "member", "law",
            "car", "city", "community", "name", "president", "team", "minute", "idea",
            "kid", "body", "information", "back", "parent", "face", "others", "level",
            "office", "door", "health", "art", "war", "history", "party",
            "result", "change", "morning", "reason", "research", "girl", "guy", "moment",
            "air", "teacher", "force", "education",
            "yesterday", "today", "tomorrow", "tonight", "later", "daily"
        })

        # Dependent adverbial connectives: these heads are grammatically incomplete
        # without their obligatory prepositional complement. They are only valid as
        # the fixed 'head + of' phrase (POS = preposition), never as a bare adverb —
        # a bare 'regardless' is not a testable single-blank target and, being absent
        # from the Oxford/ACL collocation model, would yield a broken distractor space.
        # This is a small, closed, stable set of 'of'-licensing connective heads
        # (deliberately NOT an open-ended valency map): any connective whose bare
        # form is incomplete on its own belongs here.
        DEPENDENT_CONNECTIVES = {
            "regardless": "of",
            "irrespective": "of",
        }

        candidates: List[Dict[str, Any]] = []
        seen_lemmas: Set[str] = set()

        cand_map: Dict[str, Dict[str, Any]] = {}
        propn_lemmas: Set[str] = set()
        lowercase_lemmas: Set[str] = set()
        _NUMBER_WORDS = frozenset({
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
            "eighty", "ninety", "hundred", "thousand", "million", "billion", "trillion",
            "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
            "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
            "seventeenth", "eighteenth", "nineteenth", "twentieth", "thirtieth", "fortieth",
            "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth",
            "hundredth", "thousandth", "millionth", "billionth", "half", "quarter",
        })

        def _add_or_update_candidate(
            word_key: str,
            sid_val: str,
            quote_val: str,
            pos_val: str,
            is_awl_val: bool,
            score_val: float,
            is_connective_val: bool = False,
        ) -> None:
            ledger_pos = _POS_TO_LEDGER.get(pos_val, pos_val)
            is_prior_repeat = f"{word_key}#{ledger_pos}" in prior_wp_l
            if is_prior_repeat:
                adj_score = round(score_val - 45.0, 2)
            elif word_key in prior_words_l:
                adj_score = round(score_val - 3.0, 2)
            else:
                adj_score = score_val
            if word_key in cand_map:
                existing_occs = cand_map[word_key]["occurrences"]
                if all(o[0] != sid_val for o in existing_occs):
                    existing_occs.append((sid_val, quote_val, pos_val))
                if adj_score > cand_map[word_key]["score"]:
                    cand_map[word_key]["score"] = adj_score
                return
            entry_dict: Dict[str, Any] = {
                "sid": sid_val,
                "quote": quote_val,
                "word": word_key,
                "part_of_speech": pos_val,
                "is_awl": is_awl_val,
                "score": adj_score,
                "is_prior_repeat": is_prior_repeat,
                "occurrences": [(sid_val, quote_val, pos_val)],
            }
            if is_connective_val:
                entry_dict["is_connective"] = True
            cand_map[word_key] = entry_dict

        for sid, sentence in pool.items():
            sent_clean = sentence.strip()
            if len(sent_clean.split()) < (2 if sid == "S-1" else 5):
                continue

            doc = nlp(cls._strip_lexical_quotes(sent_clean))
            # Mask out token spans belonging to PedLex-attested non-compositional idioms and set phrases
            # (e.g. 'pros and cons', 'peace of mind', 'keep in touch with') so bound phrase constituents
            # like 'cons' in "There are pros and cons in this change." are never decomposed into single words.
            from ..expression_patterns import ExpressionPatternEngine
            expr_engine = ExpressionPatternEngine.get_engine(nlp)
            bound_phrase_token_indices: Set[int] = set()
            for em in expr_engine.match_sentence(doc):
                if em.get("type") in ("idiom", "set phrase"):
                    bound_phrase_token_indices.update(em.get("token_indices") or [])

            # First pass: mine any attested hyphenated compounds in the sentence as intact units
            for m_hc in re.finditer(r"\b([a-zA-Z]+(?:-[a-zA-Z]+)+)\b", sent_clean):
                hc = m_hc.group(1).lower()
                hc_parts = hc.split("-")
                if all(p in _NUMBER_WORDS for p in hc_parts):
                    continue
                hc_entry = cls.get_ldoce_entry(hc)
                if hc_entry and hc_entry.get("kind") != "derived" and hc_entry.get("senses"):
                    hc_pos_raw = (hc_entry.get("pos") or "adjective").lower()
                    if "number" in hc_pos_raw:
                        continue
                    hc_pos = "noun" if "noun" in hc_pos_raw else ("verb" if "verb" in hc_pos_raw else ("adverb" if "adverb" in hc_pos_raw else "adjective"))
                    _add_or_update_candidate(
                        hc, sid, sent_clean, hc_pos, True, round(30.0 + min(len(hc), 10) * 0.3, 2)
                    )

            WH_AND_PRONOUN_STOPS = frozenset({
                "what", "whatever", "who", "whoever", "whom", "whose", "which", "whichever",
                "where", "wherever", "when", "whenever", "why", "how", "however"
            })
            for token in doc:
                if token.i in bound_phrase_token_indices:
                    continue
                # Never extract a severed sub-token that is attached to a hyphen (e.g. 'waste' or 'prone' in 'waste-prone')
                if (token.i > 0 and doc[token.i - 1].text == "-" and not doc[token.i - 1].whitespace_) or (
                    token.i + 1 < len(doc) and doc[token.i + 1].text == "-" and not token.whitespace_
                ):
                    continue
                surf_low = token.text.lower().strip()
                lemma = token.lemma_.lower().strip()
                # Skip quantifier `lot` inside `a lot (of)` / `lots of` (keep nominal `parking lot`, `his lot`, etc.)
                if lemma == "lot" and (
                    (token.i > 0 and doc[token.i - 1].text.lower() == "a")
                    or (token.i + 1 < len(doc) and doc[token.i + 1].text.lower() == "of" and surf_low == "lots")
                ):
                    continue
                if (
                    token.pos_ == "VERB"
                    and surf_low != lemma
                    and surf_low.endswith(("ing", "ed"))
                    and lemma.isalpha()
                    and surf_low not in cls.inflected_forms(lemma)
                ):
                    if not lemma.endswith("e") and surf_low in cls.inflected_forms(lemma + "e"):
                        lemma = lemma + "e"
                    elif lemma.endswith("e") and len(lemma) > 3 and surf_low in cls.inflected_forms(lemma[:-1]):
                        lemma = lemma[:-1]
                if (lemma == "accord" and surf_low == "according") or (lemma == "depend" and surf_low == "depending"):
                    continue
                if lemma == "prime" and token.i + 1 < len(doc) and doc[token.i + 1].text.lower() in ("minister", "ministers"):
                    continue
                if token.dep_ == "amod" and surf_low.endswith(("ing", "ed")) and surf_low != lemma:
                    surf_entry = cls.get_ldoce_entry(surf_low)
                    if (
                        surf_entry
                        and surf_entry.get("kind") != "derived"
                        and str(surf_entry.get("word") or "").strip().lower() == surf_low
                        and any("adj" in str(s.get("pos") or surf_entry.get("pos") or "").lower() for s in (surf_entry.get("senses") or []))
                    ):
                        lemma = surf_low
                if (
                    token.pos_ == "NOUN"
                    and surf_low != lemma
                    and surf_low.endswith("s")
                    and not surf_low.endswith(("ss", "us", "is", "as"))
                    and surf_low.isalpha()
                ):
                    surf_entry = cls.get_ldoce_entry(surf_low)
                    if (
                        surf_entry
                        and surf_entry.get("kind") == "article"
                        and str(surf_entry.get("word") or "").strip().lower() == surf_low
                        and any(
                            "noun" in str(p).lower()
                            for p in (surf_entry.get("all_poses") or [surf_entry.get("pos") or ""])
                        )
                    ):
                        lemma = surf_low
                _is_participial_prep = False
                if (
                    surf_low.isalpha()
                    and len(surf_low) >= 3
                    and surf_low != lemma
                    and not (surf_low == "following" and token.i > 0 and doc[token.i - 1].text.lower() == "the")
                ):
                    _prep_dep_ok = token.dep_ in ("prep", "case", "mark") or (
                        token.dep_ in ("advcl", "acl")
                        and not any(c.dep_ in ("aux", "auxpass", "nsubj", "nsubjpass", "xcomp") for c in token.children)
                        and (
                            any(c.dep_ in ("pobj", "dobj", "obj") for c in token.children)
                            or (token.i + 1 < len(doc) and doc[token.i + 1].pos_ in ("PRON", "DET", "NOUN", "PROPN", "NUM"))
                        )
                    )
                    if _prep_dep_ok and (cls.is_function_word(surf_low) or cls._has_ldoce_preposition_sense(surf_low)):
                        lemma = surf_low
                        _is_participial_prep = True
                if len(lemma) < 3 or not lemma.isalpha() or lemma in WH_AND_PRONOUN_STOPS:
                    continue
                if token.text and token.text[0].islower():
                    lowercase_lemmas.add(lemma)
                if token.pos_ == "PROPN" or token.ent_type_ in ("PERSON", "ORG", "GPE"):
                    propn_lemmas.add(lemma)
                if token.ent_type_ == "ORDINAL" or lemma in _NUMBER_WORDS:
                    continue

                # 1. Academic Closed-Paradigm Function Word & Preposition Gate:
                # Recall closed-paradigm connectives and non-basic LDOCE prepositions (CEFR-tiered),
                # bypassing spaCy's stopword filter and verb-lemma lock on participial prepositions.
                if cls.is_function_word(lemma):
                    if lemma in blocked_func_words:
                        continue

                    f_idx = cls._get_function_word_index()
                    _fam, stype = f_idx[lemma][0]
                    # Map syntactic complement type to schema-supported POS; never overwrite clausal conjunctions
                    assigned_pos = (
                        "conjunction"
                        if stype == "clausal"
                        else ("preposition" if (stype == "prepositional" or _is_participial_prep) else "adverb")
                    )
                    w_cefr = (
                        cls.get_word_pos_cefr(lemma, assigned_pos) or cls.get_word_cefr(lemma)
                        if assigned_pos in ("preposition", "conjunction")
                        else cls.get_word_cefr(lemma)
                    )
                    is_awl = (w_cefr in ("B2", "C1", "C2")) or _is_participial_prep
                    score = (36.5 if is_awl else 12.0) + min(len(lemma), 8) * 0.3
                    _add_or_update_candidate(lemma, sid, sent_clean, assigned_pos, is_awl, round(score, 2), is_connective_val=True)
                    continue
                if _is_participial_prep or (
                    token.pos_ == "ADP"
                    and token.dep_ != "prt"
                    and surf_low.isalpha()
                    and len(surf_low) >= 3
                    and cls._has_ldoce_preposition_sense(surf_low)
                ):
                    if surf_low in blocked_func_words or surf_low in WH_AND_PRONOUN_STOPS:
                        continue
                    w_cefr = cls.get_word_pos_cefr(surf_low, "preposition") or cls.get_word_cefr(surf_low) or "B2"
                    is_awl = (w_cefr in ("B2", "C1", "C2")) or _is_participial_prep
                    score = (36.5 if is_awl else 12.0) + min(len(surf_low), 8) * 0.3
                    _add_or_update_candidate(surf_low, sid, sent_clean, "preposition", is_awl, round(score, 2), is_connective_val=True)
                    continue
                if (
                    token.pos_ == "SCONJ"
                    and surf_low.isalpha()
                    and len(surf_low) >= 3
                    and cls._has_ldoce_conjunction_sense(surf_low)
                ):
                    if surf_low in blocked_func_words or surf_low in WH_AND_PRONOUN_STOPS:
                        continue
                    w_cefr = cls.get_word_pos_cefr(surf_low, "conjunction") or cls.get_word_cefr(surf_low) or "B2"
                    is_awl = w_cefr in ("B2", "C1", "C2")
                    score = (36.5 if is_awl else 12.0) + min(len(surf_low), 8) * 0.3
                    _add_or_update_candidate(surf_low, sid, sent_clean, "conjunction", is_awl, round(score, 2), is_connective_val=True)
                    continue

                # 2. Open-Class Content Words (Noun, Verb, Adjective, Adverb)
                if token.pos_ not in VALID_POS_MAP:
                    continue
                if token.is_stop:
                    continue
                # Reject mid-sentence capitalized proper nouns / acronym expansions (e.g., 'Placement' in 'AP (Advanced Placement)')
                if token.text and token.text[0].isupper() and token.i > 0 and doc[token.i - 1].text not in (".", "!", "?", ":", ";", '"', "\u201c", "'", "\u2018", "\u2014", "--"):
                    if token.pos_ == "PROPN" or doc[token.i - 1].text == "(" or (token.i > 0 and doc[token.i - 1].text[0].isupper()):
                        continue
                if not cls.is_pedagogical_target(lemma, ent_type=token.ent_type_):
                    continue
                if lemma in TRIVIAL_WORDS:
                    _tok_pos_cand = VALID_POS_MAP.get(token.pos_, "")
                    _triv_oald = cls.get_oald_pos_cefr_info(lemma, _tok_pos_cand) if _tok_pos_cand else None
                    _is_advanced_triv_pos = bool(
                        _triv_oald is not None
                        and (not _triv_oald[2] or _triv_oald[0] in ("B2", "C1", "C2"))
                        and cls.has_lower_primary_pos(lemma, _tok_pos_cand)
                    )
                    if not _is_advanced_triv_pos:
                        continue

                w_cefr = cls.get_word_cefr(lemma) or "B1"
                is_awl = w_cefr in ("B2", "C1", "C2")

                # Dependent-connective gate (extraction-stage quality, Pillar 0).
                if token.pos_ == "ADV" and lemma in DEPENDENT_CONNECTIVES:
                    required_prep = DEPENDENT_CONNECTIVES[lemma]
                    has_prep = (
                        any(ch.dep_ == "prep" and ch.text.lower() == required_prep for ch in token.children)
                        or (token.i + 1 < len(doc) and doc[token.i + 1].text.lower() == required_prep)
                    )
                    if not has_prep:
                        continue
                    phrase = f"{lemma} {required_prep}"
                    score = (28.0 if is_awl else 16.0) + min(len(phrase), 10) * 0.3
                    _add_or_update_candidate(phrase, sid, sent_clean, "preposition", is_awl, round(score, 2), is_connective_val=True)
                    continue

                if lemma == "following" and re.search(r"\bthe\s+following\b", sent_clean, re.IGNORECASE):
                    continue
                l_entry = cls.get_ldoce_entry(lemma) or {}
                if "number" in str(l_entry.get("pos") or "").lower():
                    continue
                _resolved_verb_from_ed_alias = False
                if token.pos_ == "ADJ" and surf_low.endswith("ed"):
                    _resolved_base = str(
                        l_entry.get("alias_of")
                        or l_entry.get("payload_headword")
                        or l_entry.get("word")
                        or ""
                    ).strip().lower()
                    _all_poses_low = [str(p).lower() for p in (l_entry.get("all_poses") or [])]
                    if (
                        _resolved_base
                        and _resolved_base != lemma
                        and cls.get_oald_pos_cefr_info(lemma, "adjective") is None
                        and (
                            cls.get_oald_pos_cefr_info(_resolved_base, "verb") is not None
                            or "verb" in _all_poses_low
                        )
                    ):
                        lemma = _resolved_base
                        l_entry = cls.get_ldoce_entry(lemma) or l_entry
                        w_cefr = cls.get_word_cefr(lemma) or "B1"
                        is_awl = w_cefr in ("B2", "C1", "C2")
                        _resolved_verb_from_ed_alias = True
                # Comparative/Superlative Adjective De-inflection Fallback:
                # If a token is an inflected comparative (-er) or superlative (-est) adjective (e.g. 'plumper' -> 'plump', 'warmer' -> 'warm'),
                # resolve to the attested base adjective lemma in PedLex and prevent spurious agent/instrument noun entries
                # (e.g. 'warmer' [noun = plate warmer], 'cooler' [noun = cool box]) from hijacking predicative or causative adjective slots.
                base_adj = cls.deinflect_comparative_superlative(surf_low) or cls.deinflect_comparative_superlative(lemma)
                if base_adj:
                    has_nom_child = any(ch.dep_ in ("det", "poss", "amod", "nummod") for ch in token.children)
                    has_noun_sense = bool(
                        l_entry.get("senses")
                        and any(cls._pos_code(s.get("pos")) == "n" for s in (l_entry.get("senses") or []))
                    )
                    has_adj_sense = bool(
                        l_entry.get("senses")
                        and any(cls._pos_code(s.get("pos")) == "adj" for s in (l_entry.get("senses") or []))
                    )
                    is_nominal_token = token.pos_ in ("NOUN", "PROPN") and (has_nom_child or has_noun_sense)
                    is_attested_base_adj = has_adj_sense and token.tag_ not in ("JJR", "JJS")
                    if not is_nominal_token and not is_attested_base_adj:
                        is_causative = cls.is_causative_object_complement(token, doc)
                        is_copula_pred = (
                            token.head.lemma_.lower() in ("be", "become", "seem", "look", "feel", "get", "remain", "stay", "grow", "appear", "sound")
                            and token.pos_ != "NOUN"
                            and not has_nom_child
                            and not any(c.pos_ == "VERB" and c.tag_ in ("VBN", "VBG") for c in token.head.children)
                        )
                        is_attr_before_noun = (
                            token.dep_ == "amod"
                            or (token.i + 1 < len(doc) and doc[token.i + 1].pos_ in ("NOUN", "PROPN") and not doc[token.i + 1].text.startswith((".", ",", "!", "?", ":", ";", '"', "'", "”", "’")))
                        )
                        if (
                            token.pos_ == "ADJ"
                            or token.tag_ in ("JJR", "JJS")
                            or is_causative
                            or is_copula_pred
                            or is_attr_before_noun
                            or (token.dep_ in ("acomp", "oprd") and token.pos_ != "NOUN")
                        ):
                            lemma = base_adj
                            l_entry = cls.get_ldoce_entry(base_adj) or {}
                            w_cefr = cls.get_word_cefr(base_adj) or "B1"
                            is_awl = w_cefr in ("B2", "C1", "C2")
                if l_entry.get("kind") == "derived":
                    if not (
                        l_entry.get("senses")
                        and w_cefr in ("B2", "C1", "C2")
                        and VALID_POS_MAP.get(token.pos_) in ("noun", "verb", "adjective")
                    ):
                        continue
                if cls._ldoce_conn is not None and not l_entry.get("senses"):
                    continue
                # Bound Idiom Constituent Gate:
                if (
                    token.pos_ == "NOUN"
                    and token.dep_ in ("dobj", "obj", "pobj", "attr")
                    and not any(ch.dep_ in ("det", "poss", "amod", "nummod") for ch in token.children)
                    and token.head is not token
                ):
                    head_lem = token.head.lemma_.lower()
                    pair_forms = {f"{head_lem} {lemma}", f"{head_lem} {surf_low}"}
                    is_bound_verbal_unit = False
                    for s_u in (l_entry.get("senses") or []):
                        u_list_s = s_u.get("units") or []
                        s_def_u = str(s_u.get("definition") or "").strip().lower()
                        if u_list_s and s_def_u.startswith(("to ", "if ", "used ")):
                            for u_raw in u_list_s:
                                u_str = (u_raw.get("phrase") if isinstance(u_raw, dict) else str(u_raw or "")).strip().lower()
                                u_clean_p = re.sub(r"\[.*?\]|\(.*?\)", "", u_str).strip()
                                if u_clean_p in pair_forms:
                                    is_bound_verbal_unit = True
                                    break
                        if is_bound_verbal_unit:
                            break
                    if is_bound_verbal_unit:
                        continue

                # Comprehension-First Tri-Factor Lexical Ranking (PedLex v3 OALD 10 Core + CEFR + AWL):
                # In PedLex v3 (`pedlex_core.py`):
                #   1. `core_level == 1`: Elementary A1/A2 everyday core (filtered at A1; -6.0 fallback at A2).
                #   2. `core_level == 2`: Intermediate B1/B2 core (+12.0).
                #   3. `core_level == 3`: Advanced C1/C2 Oxford 5000 core (+18.0 verb/adj, +17.0 noun) — e.g. 'attain', 'displace', 'distort'.
                #   4. `core_level == 0`: Ungraded / beyond-5000 tail (often transparent derivatives like '-ly'/'-ness'/'un-' -> capped below core=3).
                core_raw = l_entry.get("core_level")
                core_lv = 0 if core_raw is None else int(core_raw)
                pedlex_awl = bool(l_entry.get("is_awl"))

                # Transparent Gerund / Verbal Noun De-inflation:
                # If a '-ing' noun (e.g. 'learning', 'understanding', 'finding', 'opening') derives from an
                # A1/A2 elementary (`core_level == 1`) base verb, align its difficulty to its base verb.
                if lemma.endswith("ing") and len(lemma) > 5:
                    for b_cand in (lemma[:-3], lemma[:-4], lemma[:-3] + "e"):
                        if len(b_cand) >= 3:
                            b_ld = cls.get_ldoce_entry(b_cand)
                            if b_ld and int(b_ld.get("core_level") or 0) == 1 and (cls.get_word_cefr(b_cand) or "A1") in ("A1", "A2"):
                                core_lv = 1
                                w_cefr = "A2"
                                break

                # Compositional Closed Compound De-inflation:
                # If a `core_level == 0` word splits cleanly into two `core_level == 1` (A1/A2) halves
                # AND its primary definition explicitly contains one of those halves (e.g. 'birthplace' -> 'birth' + 'place'),
                # treat its frequency band as `core_level = 2` rather than an opaque beyond-5000 root.
                if core_lv == 0 and len(lemma) >= 8:
                    first_def = str(((l_entry.get("senses") or [{}])[0]).get("definition") or "").lower()
                    for split_i in range(4, len(lemma) - 3):
                        p1, p2 = lemma[:split_i], lemma[split_i:]
                        ld1, ld2 = cls.get_ldoce_entry(p1), cls.get_ldoce_entry(p2)
                        if (
                            ld1 and ld2
                            and int(ld1.get("core_level") or 0) == 1
                            and int(ld2.get("core_level") or 0) == 1
                            and (p1 in first_def or p2 in first_def)
                        ):
                            core_lv = 2
                            break

                ctx_pos = "verb" if _resolved_verb_from_ed_alias else (cls.determine_contextual_pos(lemma, sent_clean) or VALID_POS_MAP[token.pos_])
                lookup_pos = ctx_pos
                if (
                    ctx_pos == "adjective"
                    and (token.tag_ == "VBN" or (token.pos_ == "ADJ" and surf_low.endswith("ed")))
                    and cls.get_oald_pos_cefr_info(lemma, "adjective") is None
                    and cls.get_oald_pos_cefr_info(lemma, "verb") is not None
                ):
                    lookup_pos = "verb"
                pos_cefr = cls.get_word_pos_cefr(lemma, lookup_pos, default=w_cefr)
                if pos_cefr:
                    w_cefr = pos_cefr
                    is_awl = w_cefr in ("B2", "C1", "C2")

                # Filter out elementary A1 words ('science', 'language', 'famous', etc.);
                # keep A2 / AWL words at negative base score (-6.0) only as last-resort fallback for beginner texts.
                if core_lv == 1 and w_cefr == "A1" and not pedlex_awl:
                    continue

                reg_tags = [str(r).lower() for r in (l_entry.get("register_tags") or [])]
                senses_ent = l_entry.get("senses") or []
                n_senses_ent = len(senses_ent)
                off_cnt = sum(
                    1 for s in senses_ent
                    if any(k in str(s.get("register") or "").lower() for k in ("slang", "offensive", "taboo"))
                )
                inf_cnt = sum(
                    1 for s in senses_ent
                    if any(k in str(s.get("register") or "").lower() for k in ("informal", "spoken", "slang", "offensive", "taboo"))
                )
                sense0_reg = str((senses_ent[0].get("register") if senses_ent else "") or "").lower()
                is_offensive_slang = bool(senses_ent) and (
                    (off_cnt * 2 >= n_senses_ent)
                    or (any(k in sense0_reg for k in ("slang", "offensive", "taboo")) and inf_cnt * 2 >= n_senses_ent)
                )
                if is_offensive_slang:
                    continue
                is_informal = (
                    any("informal" in r or "spoken" in r or "slang" in r for r in reg_tags)
                    or (bool(senses_ent) and inf_cnt * 2 >= n_senses_ent)
                )

                if core_lv == 3:
                    core_pts = 18.0 if ctx_pos in ("verb", "adjective") else 17.0
                elif core_lv == 2:
                    core_pts = 12.0
                elif core_lv == 0:
                    if is_informal:
                        core_pts = 4.0
                    elif ctx_pos == "adverb":
                        core_pts = 6.0
                    elif ctx_pos in ("verb", "adjective"):
                        core_pts = 12.0
                    else:
                        core_pts = 11.0
                else:
                    core_pts = -6.0

                raw_cefr_pts = {
                    "C2": 22.0 if (core_lv >= 2 or ctx_pos in ("verb", "adjective")) else 20.0,
                    "C1": 20.0,
                    "B2": 16.0,
                    "B1": 12.0 if core_lv >= 2 else 6.0,
                    "A2": 6.0 if core_lv >= 2 else 0.0,
                    "A1": 0.0,
                }.get(w_cefr, 8.0)
                # Cross-calibrate CEFR under-ratings using PedLex v3 core tiers:
                # Oxford 5000 C1/C2 (`core=3`) floors at 18.0; ungraded (`core=0`) floors at 8.0 so ungraded derivatives
                # never outrank attested C1/C2 verbs/nouns ('attain', 'displace', 'distort', 'reminiscence').
                core_floor_pts = {3: 18.0, 2: 8.0, 0: 8.0 if not is_informal else 4.0, 1: 0.0}.get(core_lv, 0.0)
                cefr_pts = max(raw_cefr_pts, core_floor_pts)

                deriv_penalty = 0.0
                if ctx_pos == "adverb" and lemma.endswith("ly"):
                    deriv_penalty -= 5.0
                if core_lv == 0 and not pedlex_awl and not str(l_entry.get("cefr") or "").strip():
                    if lemma.endswith(("ness", "less")) or (
                        lemma.startswith(("un", "re")) and len(lemma) >= 6
                    ):
                        deriv_penalty -= 4.0

                # Intra-Tier AWL Priority ("同级加分，不能越级加分"):
                # Adjacent tiers of `core_pts` (16 vs 12) and `cefr_pts` (22 / 20 / 16 / 12 / 6) are separated by >= 4.0 pts.
                # Keeping `awl_pts` at +2.0 (strictly < 4.0) ensures AWL words always win within their own (core_level, CEFR) tier,
                # while never leapfrogging across tiers over higher-difficulty `core=0/1` or higher-CEFR targets.
                has_opal_w = "W" in {str(t).upper() for t in (l_entry.get("opal") or [])}
                if pedlex_awl or has_opal_w:
                    awl_pts = 2.0 if (core_lv >= 2 or w_cefr not in ("A1", "A2")) else 0.0
                else:
                    awl_pts = 0.0

                cefr_delta = _CEFR_RANK.get(w_cefr, 3) - eff_cefr_rank
                if cefr_delta == 1:
                    level_fit_pts = 4.0
                elif cefr_delta == 0:
                    level_fit_pts = 3.0
                elif cefr_delta >= 2:
                    level_fit_pts = -3.0 if (ctx_pos == "noun" and core_lv == 0 and not pedlex_awl) else 0.0
                elif cefr_delta == -1:
                    level_fit_pts = -1.0
                else:
                    level_fit_pts = -4.0

                freq_tags_u = {str(t).upper() for t in (l_entry.get("freq_tags") or [])}
                written_freq_pts = (
                    3.0 if "W1" in freq_tags_u
                    else (2.0 if "W2" in freq_tags_u else (1.5 if "W3" in freq_tags_u else 0.0))
                )
                ex_count_s = sum(len(s.get("examples") or []) for s in senses_ent)
                richness_pts = min(ex_count_s, 20) * 0.1

                title_boost = 3.0 if sid == "S-1" else 0.0
                score = round(core_pts + cefr_pts + awl_pts + written_freq_pts + richness_pts + level_fit_pts + title_boost + deriv_penalty + min(len(lemma), 10) * 0.2, 2)
                is_awl_flag = bool(pedlex_awl or w_cefr in ("B2", "C1", "C2") or core_lv <= 1)

                _add_or_update_candidate(lemma, sid, sent_clean, ctx_pos, is_awl_flag, score)

        if propn_lemmas:
            cand_map = {
                k: v for k, v in cand_map.items()
                if not (k in propn_lemmas and k not in lowercase_lemmas)
            }

        if not cand_map:
            return []

        candidates = list(cand_map.values())
        candidates.sort(key=lambda x: x["score"], reverse=True)

        selected: List[Dict[str, Any]] = []
        selected_words: Set[str] = set()
        selected_word_pos: Dict[str, str] = {}
        sid_counts: Dict[str, int] = {}

        def _is_distinct_plural_noun_headword_pair(w1: str, p1: str, w2: str, p2: str) -> bool:
            if not p1 or not p2 or p1 == p2:
                return False
            if not ((w1.endswith("s") and w1[:-1] == w2) or (w2.endswith("s") and w2[:-1] == w1)):
                return False
            e1 = cls.get_ldoce_entry(w1)
            e2 = cls.get_ldoce_entry(w2)
            return bool(
                e1
                and e2
                and e1.get("kind") != "derived"
                and e2.get("kind") != "derived"
                and str(e1.get("word") or "").strip().lower() == w1
                and str(e2.get("word") or "").strip().lower() == w2
            )

        def _get_sid_index(sid_str: str) -> int:
            m = re.search(r'\d+', sid_str)
            return int(m.group(0)) if m else -999

        # Dynamic Sentence-Load Selection:
        # Balances intrinsic word comprehension value (`score`) against sentence density (`sid_counts[sid]`).
        # A 2nd word in the same sentence incurs a -2.5 pt intra-tier penalty (spreading same-tier words across
        # sentences first, while never forcing a higher-tier word to lose to a lower-tier word from another sentence);
        # 3rd+ words in the same sentence incur a steep -14.0 * cnt penalty.
        while len(selected) < target_count:
            best_cand: Optional[Dict[str, Any]] = None
            best_occ: Optional[Tuple[str, str, str]] = None
            best_eff_score = -999.0

            for item in candidates:
                w = item["word"]
                w_pos = str(item.get("part_of_speech") or "").lower()
                if w in selected_words or any(
                    cls.are_same_word_family(w, sw)
                    and not _is_distinct_plural_noun_headword_pair(w, w_pos, sw, selected_word_pos.get(sw, ""))
                    for sw in selected_words
                ):
                    continue
                occs = item.get("occurrences") or [(item["sid"], item["quote"], item["part_of_speech"])]

                def _occ_penalty(occ: Tuple[str, str, str]) -> float:
                    s_id = occ[0]
                    cnt = sid_counts.get(s_id, 0)
                    s_num = _get_sid_index(s_id)
                    adj_clash = (
                        cnt == 0
                        and any(abs(s_num - _get_sid_index(ssid)) <= 1 for ssid, c_v in sid_counts.items() if c_v > 0)
                    )
                    density_pen = 2.5 * cnt if cnt <= 1 else 5.0 * cnt
                    title_pref_pen = 1.5 if (s_id == "S-1" and len(occs) > 1) else 0.0
                    return density_pen + title_pref_pen + (0.8 if adj_clash else 0.0)

                chosen_occ = min(occs, key=_occ_penalty)
                eff_score = item["score"] - _occ_penalty(chosen_occ)
                if eff_score > best_eff_score:
                    best_eff_score = eff_score
                    best_cand = item
                    best_occ = chosen_occ

            if best_cand is None or best_occ is None:
                break
            if (
                eff_cefr in ("B1", "B2", "C1", "C2")
                and len(selected) >= min(target_count, 10)
                and best_cand["score"] < 0.0
            ):
                break

            chosen_sid, chosen_quote, chosen_pos = best_occ
            selected.append({
                "sid": chosen_sid,
                "quote": chosen_quote,
                "word": best_cand["word"],
                "part_of_speech": chosen_pos,
                "is_awl": best_cand["is_awl"],
                "score": best_cand["score"],
                **({"is_connective": True} if best_cand.get("is_connective") else {}),
            })
            selected_words.add(best_cand["word"])
            selected_word_pos[best_cand["word"]] = str(chosen_pos or "").lower()
            sid_counts[chosen_sid] = sid_counts.get(chosen_sid, 0) + 1

        return selected[:target_count]

    @classmethod
    def build_top_k_vocab_candidates(
        cls,
        word: str,
        quote: str,
        pos: Optional[str] = None,
        k: int = 16,
        discourse_context: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Morphology-Gated Full-Spectrum Cross-POS Candidate Selection (NO Embedding Model).
        Retrieves top-k (k <= 16) candidate senses from PedLex across all morphologically
        compatible parts of speech using:
        1. Surface-token morphological POS compatibility (eliminating single-POS tagger lock-in)
        2. Syntactic valency / frame / particle agreement
        3. Simplified Lesk overlap, 2nd-order collocate projection, and discourse window cue scoring
        4. PedLex natural frequency order fallback
        """
        w_low_clean = (word or "").strip().lower()
        entry = cls.get_pedlex_entry(word)
        if " " in w_low_clean:
            u_blocks_wsd = cls._unit_blocks(w_low_clean)
            block_senses: List[Dict[str, Any]] = []
            for ub in u_blocks_wsd:
                for us in cls._unit_senses(ub, w_low_clean):
                    if isinstance(us, dict) and str(us.get("definition") or "").strip():
                        block_senses.append(dict(us, pos=pos or us.get("pos") or "verb"))
            if block_senses:
                existing_senses = (entry.get("senses") or []) if isinstance(entry, dict) else []
                # Drop redirect senses from `entry` whose patterns explicitly name a different
                # phrasal verb (e.g. `pass away` returned by `get_pedlex_entry("pass on")`).
                kept_existing: List[Dict[str, Any]] = []
                for es in existing_senses:
                    if not isinstance(es, dict):
                        continue
                    es_pats = [str(p or "").strip().lower() for p in (es.get("patterns") or []) if str(p or "").strip()]
                    if es_pats and not any(
                        (cls._unit_key(ep) == w_low_clean or w_low_clean in ep)
                        for ep in es_pats
                    ):
                        continue
                    kept_existing.append(es)
                merged_senses: List[Dict[str, Any]] = []
                seen_defs: Set[str] = set()
                for s_cand in list(block_senses) + kept_existing:
                    d_sig = str(s_cand.get("definition") or "").strip().lower()
                    if d_sig and d_sig not in seen_defs:
                        seen_defs.add(d_sig)
                        merged_senses.append(s_cand)
                if isinstance(entry, dict):
                    entry = dict(entry, senses=merged_senses)
                else:
                    entry = {"headword": word, "pos": pos or "verb", "senses": merged_senses}
        if not entry and ("-" in w_low_clean or " " in w_low_clean):
            u_res = cls._unit_owning_sense(
                w_low_clean.replace("-", " "), context_sentence=quote
            )
            if u_res and u_res[0] and u_res[1]:
                u_owner, u_sense, _u_row = u_res
                entry = {"headword": word, "pos": pos or u_sense.get("pos"), "senses": [dict(u_sense, pos=pos or u_sense.get("pos"))]}
        if entry and entry.get("kind") == "derived" and (
            not entry.get("senses")
            or all(s.get("gloss_source") in ("wordnet", "empty") or not s.get("definition") for s in entry.get("senses", []))
        ):
            return []
        raw_senses = entry.get("senses", []) if entry else []

        # Filter out morphological pointer senses ("the past participle of...", "the plural of...", "= a goodie")
        # whenever substantive semantic definitions exist in the entry
        _morph_ptr_re = re.compile(
            r"^(?:(?:the\s+)?(?:past\s+participle|past\s+tense|present\s+participle|plural|comparative|superlative)\s+of\b|=)",
            re.IGNORECASE
        )
        non_ptr_senses = [
            s for s in raw_senses
            if not _morph_ptr_re.match((s.get("definition") or "").strip())
        ]
        senses = non_ptr_senses if non_ptr_senses else raw_senses

        explicit_target_p = cls._pos_code(pos) if pos else None
        target_pos = pos or (entry.get("pos") if entry else None)
        target_p = cls._pos_code(target_pos)
        q_low = (quote or "").lower()

        # Determine morphologically compatible POS codes from the surface token(s) of `word` in `quote`
        all_sense_poses = {cls._pos_code(s.get("pos")) for s in senses if s.get("pos")}
        q_toks_raw = re.findall(r"\b[a-z]+(?:-[a-z]+)*\b", q_low)
        matched_surf_toks = [t for t in q_toks_raw if t == w_low_clean or cls.form_matches(t, w_low_clean)]
        morph_poses: Set[str] = set()
        if (
            target_p == "adj"
            and "adj" not in all_sense_poses
            and "n" in all_sense_poses
            and not w_low_clean.endswith(("ed", "ing"))
        ):
            # Attributive noun adjunct (e.g. 'fossil fuels', 'rival options') where PedLex records
            # noun (+ verb) senses but no standalone adjective sense: lock to noun senses.
            morph_poses = {"n"}
        elif not matched_surf_toks or w_low_clean in matched_surf_toks:
            # Base uninflected form (e.g. 'trap', 'ride', 'stamp', 'present') is morphologically compatible with all entry POS,
            # EXCEPT when an explicit attributive adjective (`amod` preceding NOUN/PROPN) has both adj and noun senses
            # (e.g. 'an unfortunate victim' must not leak marginal noun sense 'one of life's unfortunates').
            _locked_amod_adj = False
            if (
                (not explicit_target_p or explicit_target_p == "adj")
                and "adj" in all_sense_poses
                and "n" in all_sense_poses
                and not w_low_clean.endswith(("ed", "ing"))
                and quote
            ):
                nlp = cls.get_spacy() if hasattr(cls, "get_spacy") else None
                if nlp is not None:
                    doc_q = nlp(quote)
                    _locked_amod_adj = any(
                        tok.text.lower() == w_low_clean
                        and tok.pos_ == "ADJ"
                        and tok.dep_ == "amod"
                        and tok.head.pos_ in ("NOUN", "PROPN")
                        and tok.i < tok.head.i
                        for tok in doc_q
                    )
            if _locked_amod_adj:
                morph_poses = {"adj"}
            else:
                morph_poses = set(all_sense_poses) | ({target_p} if target_p else set())
        else:
            for st in matched_surf_toks:
                if st.endswith("ed"):
                    # An inflected -ed form of a non-ed base headword ('presented' != 'present') can ONLY inflect a verb
                    morph_poses.add("v")
                elif st.endswith("ing"):
                    morph_poses.add("v")
                elif st.endswith("s"):
                    morph_poses.update({"n", "v"})
                elif st.endswith(("er", "est")):
                    morph_poses.update({"adj", "adv"})
                else:
                    morph_poses.update({"v", "n", "adj"})
            if not (morph_poses & all_sense_poses) and target_p:
                morph_poses.add(target_p)
        if not morph_poses and target_p:
            morph_poses = {target_p}

        has_pos_match = bool(
            any(cls._sense_matches_pos(s, target_p) for s in senses)
            if target_p
            else (morph_poses and any(cls._pos_code(s.get("pos")) in morph_poses for s in senses))
        )
        # Zero-derived run-on guard: just like suffixed `kind == "derived"` entries (line 2805),
        # a zero-derived conversion listed in `derived_forms` (e.g. `showcase` verb under `showcase` noun)
        # has no independent dictionary definition in `senses` and must not steal the base POS definition.
        if (
            target_p
            and not has_pos_match
            and entry
            and any(
                isinstance(df, dict)
                and str(df.get("word") or "").strip().lower() == w_low_clean
                and cls._pos_code(df.get("pos")) == target_p
                for df in (entry.get("derived_forms") or [])
            )
        ):
            return []

        if not senses:
            candidates = []
        else:
            entry_filtered = dict(entry, senses=senses) if senses is not raw_senses else entry
            # Always pass target_pos=None so _lock_sense scores every sense under its own POS (`eff_p`),
            # while `pos_filtered_trace` enforces `_sense_in_morph_poses`.
            res = cls._lock_sense(
                entry_filtered,
                quote=quote,
                target_pos=None,
                return_scores=True,
                discourse_context=discourse_context
            )

            def _is_unattested_phrase_unit_sense(s_obj: Dict[str, Any]) -> bool:
                u_list = s_obj.get("units") or []
                if not u_list:
                    return False
                w_low = word.strip().lower()
                s_defn_low = str(s_obj.get("definition") or "").strip().lower()
                s_p = cls._pos_code(s_obj.get("pos")) or target_p
                # When extracting a single-word noun, any unit sense with a verbal/clausal/pragmatic definition
                # ('to ...', 'if ...', 'used ...', e.g. 'make sense' -> 'to be a sensible thing to do') defines
                # the multi-word idiom rather than the standalone noun.
                if " " not in w_low and s_p == "n" and s_defn_low.startswith(("to ", "if ", "used ")):
                    return True
                # If sense carries a core semantic signpost (e.g. [MAIL] on 'stamp' Sense 0) and is not a conditional/usage idiom,
                # its unit (e.g. 'postage stamp') is an illustrative compound rather than an obligatory multi-word idiom.
                if s_obj.get("signpost") and not s_defn_low.startswith(("to ", "if ", "used ")):
                    return False
                # If a verb sense explicitly declares [transitive], its prepositional unit (e.g. 'tend to sb/sth')
                # is an optional prepositional variant, not an obligatory multi-word idiom
                s_gram_low = str(s_obj.get("grammar") or "").lower()
                if s_p == "v" and re.search(r"(?<!in)transitive", s_gram_low):
                    return False
                # Check if any unit phrase is attested or shares its grammatical preposition/frame with the quote
                all_multi_unattested = True
                def _unit_tok_matches(q_text: str, u_tok: str) -> bool:
                    if cls.text_contains_form(q_text, u_tok):
                        return True
                    if u_tok == "be":
                        return bool(re.search(r"\b(?:be|am|is|are|was|were|been|being|'m|'s|'re)\b", q_text))
                    if u_tok == "have":
                        return bool(re.search(r"\b(?:have|has|had|having|'ve|'d)\b", q_text))
                    if u_tok == "get":
                        return bool(re.search(r"\b(?:get|gets|got|gotten|getting)\b", q_text))
                    if u_tok == "do":
                        return bool(re.search(r"\b(?:do|does|did|done|doing)\b", q_text))
                    if u_tok in ("yourself", "oneself"):
                        return bool(re.search(r"\b(?:myself|yourself|himself|herself|itself|ourselves|yourselves|themselves|oneself)\b", q_text))
                    if u_tok == "your":
                        return bool(re.search(r"\b(?:my|your|his|her|its|our|their|one's)\b", q_text))
                    return False

                for u_it in u_list:
                    u_phr = (u_it.get("phrase") if isinstance(u_it, dict) else str(u_it or "")).strip()
                    u_clean = re.sub(r'\[.*?\]|\(.*?\)', '', u_phr).strip().lower()
                    if " " not in w_low and u_clean.startswith(("not ", "no ", "never ")) and s_defn_low.startswith(("no ", "not ", "never ")):
                        continue
                    u_clean_no_slot = re.sub(r"\b(?:somebody's|someone's|something's|somebody|someone|something|sb's|sb|sth|one's|oneself|your|my|his|her|their|our|etc)\b\.?", "", u_clean).strip()
                    # Preserve slash alternatives (e.g. "hat/cap", "to/toward") as alternative slot groups
                    raw_slots = [s for s in re.split(r"\s+", u_clean_no_slot) if s]
                    u_groups: List[List[str]] = []
                    for s_tok in raw_slots:
                        alts = [t for t in re.findall(r"[a-z]+", s_tok) if t not in ("a", "an", "the", "some", "any", "doing")]
                        if alts:
                            u_groups.append(alts)
                    u_toks = [g[0] for g in u_groups if g]
                    # For predicative adjective valency units starting with a copula/linking verb
                    # (e.g. 'be accustomed to (doing) something', 'be aware of', 'be fond of'),
                    # strip the leading copula so the unit is evaluated on its '<adj> + <prep>' core.
                    if (
                        s_p == "adj"
                        and len(u_toks) >= 2
                        and u_toks[0] in ("be", "get", "become", "grow", "feel", "seem", "look", "remain", "stay")
                        and cls.form_matches(u_toks[1], w_low)
                    ):
                        u_toks = u_toks[1:]
                        u_groups = u_groups[1:]
                    # Preserve 2-word nominal compound <modifier> + <headword> or <headword> + <noun> (e.g. 'postage stamp', 'comic book')
                    if (
                        s_p == "n"
                        and not s_defn_low.startswith(("to ", "if ", "used "))
                        and len(u_toks) == 2
                        and (
                            cls.form_matches(u_toks[0], w_low)
                            or (
                                cls.form_matches(u_toks[-1], w_low)
                                and u_toks[0] not in ("in", "on", "at", "by", "for", "of", "to", "with", "from", "under", "out", "beyond", "without", "within")
                            )
                        )
                    ):
                        all_multi_unattested = False
                        break
                    # Check contiguous phrase or typed slot pattern match first
                    if cls.match_typed_slot_pattern(u_phr, quote, headword=w_low) or (u_clean and re.search(rf"\b{re.escape(u_clean)}\b", q_low)):
                        all_multi_unattested = False
                        break
                    if len(u_groups) <= 1:
                        all_multi_unattested = False
                        break
                    # When extracting a single-word headword (e.g. 'likelihood'), do NOT allow a prepositional/adverbial idiom unit
                    # starting with another word (e.g. 'in all likelihood') to define the bare noun if not contiguously present!
                    if " " not in w_low and len(u_toks) >= 2 and not cls.form_matches(u_toks[0], w_low):
                        continue
                    if " " not in w_low and u_toks[0] in ("not", "no", "never") and s_defn_low.startswith(("no ", "not ", "never ")):
                        continue
                    if all(any(_unit_tok_matches(q_low, alt) for alt in grp) for grp in u_groups):
                        all_multi_unattested = False
                        break
                    # Preserve unit sense if it is a <headword> + <preposition> frame (e.g. 'an embarrassment of riches')
                    # and the quote contains <headword> + <preposition> (e.g. 'an embarrassment of possibilities')
                    if len(u_toks) >= 2 and u_toks[0] == w_low and u_toks[1] in ("of", "to", "for", "with", "in", "on", "from", "about"):
                        if f"{w_low} {u_toks[1]}" in q_low:
                            all_multi_unattested = False
                            break
                if not all_multi_unattested:
                    return False
                return True

            def _sense_in_morph_poses(s_obj: Dict[str, Any]) -> bool:
                sp_code = cls._pos_code(s_obj.get("pos"))
                if not sp_code:
                    return True
                eff_target_allowed = (
                    explicit_target_p
                    and explicit_target_p in all_sense_poses
                    and (not morph_poses or explicit_target_p in morph_poses)
                )
                if eff_target_allowed:
                    if cls._sense_matches_pos(s_obj, explicit_target_p):
                        return True
                    # Allow cross-POS sense ONLY if it declares an explicit multi-word pattern/unit matching the quote
                    for u_it in (s_obj.get("units") or []):
                        u_phr = (u_it.get("phrase") if isinstance(u_it, dict) else str(u_it or "")).strip()
                        if u_phr and " " in u_phr and cls.match_typed_slot_pattern(u_phr, quote, headword=w_low_clean):
                            return True
                    for p_it in (s_obj.get("patterns") or []):
                        p_str = str(p_it or "").strip()
                        if p_str and " " in p_str and cls.match_typed_slot_pattern(p_str, quote, headword=w_low_clean):
                            return True
                    return False
                if explicit_target_p and morph_poses and explicit_target_p not in morph_poses:
                    allowed_poses = morph_poses | {explicit_target_p}
                    return sp_code in allowed_poses or any(cls._sense_matches_pos(s_obj, ap) for ap in allowed_poses)
                if not morph_poses:
                    return not has_pos_match or cls._sense_matches_pos(s_obj, target_p)
                return sp_code in morph_poses or any(cls._sense_matches_pos(s_obj, mp) for mp in morph_poses)

            if not res or len(res) < 5:
                matched = [
                    s for s in senses
                    if _sense_in_morph_poses(s)
                    and not _is_unattested_phrase_unit_sense(s)
                ] or [s for s in senses if _sense_in_morph_poses(s)] or senses
                candidates = [{
                    "definition": cls.format_ldoce_definition(s) or s.get("definition", ""),
                    "pos": s.get("pos") or pos or target_pos,
                    "sense_idx": i,
                    "signpost": s.get("signpost", ""),
                    "patterns": list(dict.fromkeys(list(s.get("patterns") or []) + list(s.get("units") or []))),
                    "examples": s.get("examples", []),
                    "raw_sense": s,
                    "score": 0.0,
                    "margin": 0.0,
                    "confidence": "high" if len(matched) <= 1 else "low",
                } for i, s in enumerate(matched[:k])]
            else:
                idx, score, margin, conf, score_trace = res
                # Enforce morphological POS compatibility gate and filter unattested multi-word idiom senses
                pos_filtered_trace = [
                    (s_i, sc) for s_i, sc in score_trace
                    if _sense_in_morph_poses(senses[s_i])
                ] or score_trace
                non_idiom_trace = [
                    (s_i, sc) for s_i, sc in pos_filtered_trace
                    if not _is_unattested_phrase_unit_sense(senses[s_i])
                ] or pos_filtered_trace

                # Symbolic Hard Pruning (Grammar / Number / Valency / Register / Domain / Phrasal Particle):
                # Eliminate senses that violate hard syntactic/morphological invariants in the quote
                # whenever at least one grammatically compatible sense survives.
                q_seq_prune = [w.lower() for w in re.findall(r"\b[a-zA-Z']+\b", quote or "")]
                target_w_clean_p = (entry.get("word") or word or "").strip().lower()
                headword_tokens_p = set(re.findall(r"\b[a-z]+\b", target_w_clean_p))

                _pv_slot_stop_p = {"something", "somebody", "someone", "sth", "sb", "<->", "\u2194", "oneself", "one's", "etc"}
                _raw_pv_parts = [
                    w for w in re.sub(r"[\(\)\[\]]", " ", (word or "")).lower().split()
                    if w not in _pv_slot_stop_p
                ]
                target_pv_particles = _raw_pv_parts[1:] if len(_raw_pv_parts) >= 2 else []
                pv_sense_map_p: Dict[int, List[str]] = {}
                for pv in entry.get("phrasal_verbs") or []:
                    phr = re.sub(r"[\(\)\[\]]", " ", pv.get("phrase", ""))
                    p_words = [
                        w for w in phr.lower().split()
                        if w != target_w_clean_p and not cls.form_matches(w, target_w_clean_p) and w not in _pv_slot_stop_p
                    ]
                    if p_words:
                        for pvs in pv.get("senses") or []:
                            p_defn = pvs.get("definition")
                            for s_idx_p, s_cand_p in enumerate(senses):
                                if (
                                    s_cand_p.get("definition") == p_defn
                                    and not s_cand_p.get("sensenum")
                                    and s_cand_p.get("homograph_num") in (None, 0)
                                ):
                                    pv_sense_map_p[s_idx_p] = p_words

                def _is_grammatically_hard_pruned_sense(s_idx_c: int, _sc_c: float) -> bool:
                    s_c = senses[s_idx_c]
                    s_p_c = cls._pos_code(s_c.get("pos")) or target_p
                    s_defn_c = (s_c.get("definition") or "").lower()

                    # 1. Missing mandatory phrasal verb particle (or prefix-shorter phrasal verb pollution, e.g. 'get away' for 'get away with')
                    if target_pv_particles:
                        if s_idx_c in pv_sense_map_p:
                            req_ps = pv_sense_map_p[s_idx_c]
                            if not all(
                                any(cls.form_matches(tp, alt) for rp in req_ps for alt in rp.split("/") if alt)
                                for tp in target_pv_particles
                            ):
                                return True
                        else:
                            return True
                    elif s_idx_c in pv_sense_map_p:
                        req_ps = pv_sense_map_p[s_idx_c]
                        if not all(
                            any(cls.form_matches(tok_q, alt) for tok_q in q_seq_prune for alt in rp.split("/") if alt)
                            for rp in req_ps
                        ):
                            return True
                    elif s_p_c == "v":
                        m_pv_def = re.match(
                            rf"^if\s+[^,]+?\s+(?:{re.escape(target_w_clean_p)}[a-z]*)\s+(up|down|out|off|away|back|over|through|around|round|apart|aside|ahead|along|about)\b",
                            s_defn_c.strip(),
                        )
                        if m_pv_def and not any(cls.form_matches(tok_q, m_pv_def.group(1)) for tok_q in q_seq_prune):
                            return True

                    # 2. Verbal idiom unit hard clash (only for single-word noun senses)
                    if s_p_c == "n":
                        if " " not in target_w_clean_p and s_c.get("units") and s_defn_c.strip().startswith(("to ", "if ", "used ")):
                            return True

                    # 3. Cross-reference inflection or variant stub
                    if re.match(r"^(?:(?:the\s+)?(?:past\s+participle|past\s+tense|present\s+participle|plural|comparative|superlative)\s+of\b|=)", s_defn_c.strip()):
                        return True

                    # 4. Plural surface noun ('comments') cannot match exclusively [uncountable] sense
                    if (
                        s_p_c == "n"
                        and target_p == "n"
                        and not target_w_clean_p.endswith("s")
                        and matched_surf_toks
                        and all(st != target_w_clean_p and st.endswith("s") for st in matched_surf_toks)
                    ):
                        s_gram_c = str(s_c.get("grammar") or "").lower()
                        if (
                            re.search(r"\buncountable\b", s_gram_c)
                            and not re.search(r"\bcountable\b", s_gram_c)
                            and not re.search(r"\bplural\b", s_gram_c)
                        ):
                            return True

                    return False

                pruned_trace = [
                    (s_i, sc) for s_i, sc in non_idiom_trace
                    if not _is_grammatically_hard_pruned_sense(s_i, sc)
                ] or non_idiom_trace

                # 8. Reflexive verb frame hard lock ('reverse myself' -> 'reverse yourself'):
                if target_p == "v" and len(pruned_trace) > 1 and quote:
                    surf_alts = "|".join(re.escape(t) for t in (matched_surf_toks or [w_low_clean]))
                    if re.search(rf"\b(?:{surf_alts})\s+(?:myself|yourself|himself|herself|itself|ourselves|yourselves|themselves|oneself)\b", q_low):
                        refl_trace = []
                        for s_i, sc in pruned_trace:
                            s_cand_r = senses[s_i]
                            u_strs = [str(u.get("phrase") if isinstance(u, dict) else u).lower() for u in (s_cand_r.get("units") or [])]
                            p_strs = [str(p).lower() for p in (s_cand_r.get("patterns") or [])]
                            if any("yourself" in up or "oneself" in up for up in (u_strs + p_strs)):
                                refl_trace.append((s_i, sc))
                        if refl_trace:
                            pruned_trace = refl_trace

                sorted_trace = sorted(pruned_trace, key=lambda x: -x[1])
                valid_idx_set = {s_i for s_i, _ in pruned_trace}
                ordered_indices = [s_i for s_i, _ in sorted_trace]
                if idx is not None and idx in valid_idx_set:
                    ordered_indices = [idx] + [s_i for s_i in ordered_indices if s_i != idx]
                elif not ordered_indices:
                    ordered_indices = [0]

                candidates = []
                seen_cand_keys = set()
                for s_i in ordered_indices:
                    if len(candidates) >= k:
                        break
                    s = senses[s_i]
                    cand_def = cls.format_ldoce_definition(s) or s.get("definition", "")
                    cand_pos = s.get("pos") or pos or target_pos
                    dedup_key = (
                        str(cand_pos or "").strip().lower(),
                        re.sub(r"[^a-z0-9]+", " ", str(s.get("definition") or cand_def).lower()).strip(),
                    )
                    if dedup_key[1] and dedup_key in seen_cand_keys:
                        continue
                    seen_cand_keys.add(dedup_key)
                    s_exs = list(s.get("examples") or [])
                    if quote and len(s_exs) > 1:
                        _ex_stop = set(cls._PATTERN_FUNCTION_WORDS) | set(cls._PATTERN_PREPS) | {
                            "want", "they", "have", "from", "with", "that", "this", "what", "when", "where",
                            "which", "their", "there", "also", "very", "more", "most", "some", "many", "much",
                            "other", "such", "only", "just", "even", "into", "over", "after", "before", "about",
                        }
                        q_open_toks = {
                            w for w in re.findall(r"[a-z]{4,}", q_low)
                            if w not in _ex_stop and w != w_low_clean and w not in cls.inflected_forms(w_low_clean)
                        }
                        if q_open_toks:
                            s_exs.sort(
                                key=lambda ex_str: -sum(1 for qt in q_open_toks if re.search(rf"\b{re.escape(qt)}\b", str(ex_str).lower()))
                            )
                    if quote and s.get("pattern_bundles"):
                        for pb in (s.get("pattern_bundles") or []):
                            if isinstance(pb, dict) and pb.get("pattern") and pb.get("example"):
                                pb_pat = str(pb["pattern"]).strip()
                                pb_ex = str(pb["example"]).strip()
                                if pb_ex and cls.match_typed_slot_pattern(pb_pat, quote, headword=(entry.get("word") or word)):
                                    s_exs = [pb_ex] + [e for e in s_exs if e != pb_ex]
                                    break
                    s_unit_strs = [u.get("phrase") if isinstance(u, dict) else str(u or "") for u in (s.get("units") or [])]
                    candidates.append({
                        "definition": cand_def,
                        "pos": cand_pos,
                        "sense_idx": s_i,
                        "signpost": s.get("signpost", ""),
                        "patterns": list(dict.fromkeys([str(p) for p in (s.get("patterns") or []) if p] + [u for u in s_unit_strs if u])),
                        "examples": s_exs,
                        "raw_sense": s,
                        "score": next((sc for s_idx, sc in score_trace if s_idx == s_i), 0.0),
                        "margin": float(margin or 0.0),
                        "confidence": conf or "high",
                    })

            if candidates:
                candidates.sort(key=lambda c: float(c.get("score", 0.0)), reverse=True)
                if len(candidates) > 1:
                    top_sc = float(candidates[0].get("score", 0.0))
                    runner_sc = float(candidates[1].get("score", 0.0))
                    eff_margin = max(0.0, top_sc - runner_sc)
                    eff_conf = "high" if eff_margin >= 15.0 else ("medium" if eff_margin >= 8.0 else "low")
                    candidates[0]["margin"] = eff_margin
                    candidates[0]["confidence"] = eff_conf
                    for c in candidates[1:]:
                        c["margin"] = max(0.0, float(c.get("score", 0.0)) - top_sc)
                        c["confidence"] = "low"
                else:
                    candidates[0]["margin"] = 999.0
                    candidates[0]["confidence"] = "high"

        return candidates[:k]



