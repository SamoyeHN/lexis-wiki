"""
Deterministic CEFR difficulty calibration, Zipf frequency gates, and ceiling calculations.
"""

import logging
import math
import os
import re
import sqlite3
import threading
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

logger = logging.getLogger("librarian.linguistics")

try:
    from wordfreq import zipf_frequency as _WORDFREQ_ZIPF
except Exception:
    _WORDFREQ_ZIPF = None

# Thread-safe and async-safe context variable for the currently active passage CEFR level.
_CURRENT_PASSAGE_CEFR: ContextVar[Optional[str]] = ContextVar("_CURRENT_PASSAGE_CEFR", default=None)

_CEFR_TO_FLOAT = {"A1": 1.0, "A2": 2.0, "B1": 3.0, "B2": 4.0, "C1": 5.0, "C2": 5.6}
_TAG_TO_OALD_POS = {
    "NN": "noun", "NNS": "noun", "NNP": "noun", "NNPS": "noun",
    "VB": "verb", "VBD": "verb", "VBG": "verb", "VBN": "verb", "VBP": "verb", "VBZ": "verb",
    "JJ": "adjective", "JJR": "adjective", "JJS": "adjective",
    "RB": "adverb", "RBR": "adverb", "RBS": "adverb",
}


class _PedLexCEFRAnalyzer:
    """Lightweight pure-`pedlex.db` CEFR analyzer interface (OALD 10 + Oxford Topics + Longman S/W + OPAL)."""

    def __init__(self, engine_cls: Any) -> None:
        self._engine = engine_cls

    def get_average_word_level_CEFR(self, word: str) -> Optional[str]:
        return self._engine._pure_pedlex_word_cefr(word)

    def get_average_word_level_float(self, word: str) -> Optional[float]:
        lvl = self._engine._pure_pedlex_word_cefr(word)
        return _CEFR_TO_FLOAT.get(lvl) if lvl else None

    def get_word_pos_level_CEFR(self, word: str, pos_tag: str) -> Optional[str]:
        p = _TAG_TO_OALD_POS.get(str(pos_tag or "").upper(), str(pos_tag or "").lower())
        return self._engine._pure_pedlex_word_cefr(word, pos=p or None)

    def is_word_in_database(self, word: str) -> bool:
        w = str(word or "").strip().lower()
        if not w:
            return False
        if self._engine._is_ldoce_disabled():
            return False
        ent = self._engine.get_ldoce_entry(w)
        return bool(ent and (ent.get("senses") or ent.get("cefr")))


class CefrCalibrationMixin:
    _cefr_analyzer = None
    CEFR_ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}

    @classmethod
    @lru_cache(maxsize=65536)
    def _zipf_freq(cls, word: str) -> float:
        w = (word or "").strip().lower()
        if not w:
            return 0.0
        if _WORDFREQ_ZIPF is not None:
            try:
                return float(_WORDFREQ_ZIPF(w, "en"))
            except Exception:
                return 0.0
        if hasattr(cls, "_get_ldoce_zipf_map"):
            zmap = cls._get_ldoce_zipf_map()
            if zmap is not None:
                z = zmap.get(w)
                if z is not None and z > 0.0:
                    return z
                if hasattr(cls, "_headword_candidates"):
                    best = 0.0
                    for q_cand in cls._headword_candidates(w):
                        zc = zmap.get(q_cand)
                        if zc is not None and zc > best:
                            best = zc
                    if best > 0.0:
                        return best
                return 0.0
        if hasattr(cls, "get_ldoce_entry"):
            try:
                ent = cls.get_ldoce_entry(w)
                if ent:
                    core = int(ent.get("core_level") or 0)
                    if core >= 3:
                        return 5.2
                    if core == 2:
                        return 4.6
                    if core == 1:
                        return 4.1
                    freq_tags = set(ent.get("freq_tags") or [])
                    if freq_tags & {"S1", "W1"}:
                        return 5.0
                    if freq_tags & {"S2", "W2"}:
                        return 4.5
                    if freq_tags & {"S3", "W3"}:
                        return 4.0
                    if ent.get("is_awl"):
                        return 3.8
                    if ent.get("senses"):
                        return 3.2
            except Exception:
                pass
        return 0.0

    @classmethod
    def word_zipf(cls, word: str) -> float:
        return cls._zipf_freq(word)

    # Authoritative Closed Paradigms for Grammatical / Function Words
    # Organized by Functional Discourse Family and Syntactic Complement Requirements:
    # - clausal: Governs finite clause (Subject + Finite Verb)
    # - prepositional: Governs noun phrase / gerund (NP / V-ing)
    # - adverbial: Independent discourse adverbial adjunct
    _FUNCTION_WORD_PARADIGMS = {
        "concession": {
            "clausal": ["although", "though", "even though", "while", "whereas"],
            "prepositional": ["despite", "in spite of", "regardless of", "notwithstanding"],
            "adverbial": ["however", "nevertheless", "nonetheless"]
        },
        "cause": {
            "clausal": ["because", "since", "as", "now that", "in that"],
            "prepositional": ["because of", "due to", "owing to", "on account of"],
            "adverbial": ["therefore", "consequently", "thus"]
        },
        "condition": {
            "clausal": ["if", "unless", "provided", "providing", "supposing", "assuming", "provided that", "providing that", "as long as"],
            "prepositional": ["without", "but for"],
            "adverbial": ["otherwise"]
        },
        "purpose": {
            "clausal": ["so that", "in order that", "in case", "for fear that"],
            "prepositional": ["in order to", "so as to", "for fear of"],
        },
        "manner": {
            "clausal": ["as if", "as though"],
            "prepositional": ["like"],
        },
        "reference": {
            "prepositional": ["regarding", "concerning", "considering", "given", "involving", "about", "including", "excluding"]
        },
        "addition": {
            "clausal": ["not only...but also"],
            "prepositional": ["in addition to", "besides", "as well as", "apart from"],
            "adverbial": ["furthermore", "moreover", "in addition", "besides"]
        },
        "time": {
            "clausal": ["while", "when", "as", "until", "before", "after", "since"],
            "prepositional": ["during", "throughout"],
            "adverbial": ["meanwhile", "afterwards"]
        },
        "scope": {
            "prepositional": [
                "beyond", "within", "across", "throughout", "along", "alongside", "among",
                "beneath", "above", "below", "behind", "beside", "between", "via", "toward", "towards",
            ]
        },
        "contrast_prep": {
            "prepositional": ["unlike", "against", "amid", "except", "versus", "despite", "without", "beyond"]
        },
        "noun_clause": {
            "clausal": ["whether", "if", "that", "what", "whatever", "how", "why"]
        }
    }

    _FUNCTION_WORD_INDEX = None

    _FUNCTION_WORD_SYNONYM_GROUPS = (
        {"regarding", "concerning", "about"},
        {"despite", "in spite of", "notwithstanding"},
        {"although", "though", "even though"},
        {"beneath", "below", "underneath", "under"},
        {"toward", "towards"},
        {"because of", "due to", "owing to", "on account of"},
        {"because", "since"},
        {"besides", "in addition to", "as well as"},
        {"given", "considering"},
        {"alongside", "beside"},
        {"if", "assuming", "provided", "providing", "supposing", "provided that", "providing that", "as long as"},
        {"so that", "in order that"},
        {"in order to", "so as to"},
        {"as if", "as though"},
    )

    @classmethod
    def _select_function_word_family(
        cls,
        t_clean: str,
        entries: List[Tuple[str, str]],
        definition: Optional[str] = None,
        quote: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Pick the contextually appropriate (family, syntactic_type) for multi-family function words."""
        if len(entries) <= 1:
            return entries[0]
        def_l = str(definition or "").lower()
        q_l = str(quote or "").lower()
        entry_set = set(entries)

        if ("time", "clausal") in entry_set and (
            ("concession", "clausal") in entry_set or ("cause", "clausal") in entry_set
        ):
            temporal_re = r"\b(?:during|at the same time|period of time|from a particular time|after a time|until now|time)\b"
            non_temporal_re = r"\b(?:although|whereas|contrast|despite|because|reason)\b"
            if re.search(temporal_re, def_l) and not re.search(non_temporal_re, def_l):
                return ("time", "clausal")

        if ("noun_clause", "clausal") in entry_set and ("condition", "clausal") in entry_set:
            if re.search(r"\b(?:whether|doubt|choice|ask|indirect question)\b", def_l):
                return ("noun_clause", "clausal")

        if ("scope", "prepositional") in entry_set and ("time", "prepositional") in entry_set:
            if re.search(r"\b(?:every part of|place|area|country|building|region)\b", def_l) and not re.search(
                r"\b(?:period|time|year|day|night)\b", def_l
            ):
                return ("scope", "prepositional")

        if ("addition", "adverbial") in entry_set and ("addition", "prepositional") in entry_set:
            if re.search(r"(?:^|[.?!;]\s*)besides\s*,", q_l):
                return ("addition", "adverbial")

        return entries[0]

    @classmethod
    def _get_function_word_index(cls) -> Dict[str, List[Tuple[str, str]]]:
        if cls._FUNCTION_WORD_INDEX is None:
            idx: Dict[str, List[Tuple[str, str]]] = {}
            for fam, types in cls._FUNCTION_WORD_PARADIGMS.items():
                for stype, words in types.items():
                    for w in words:
                        idx.setdefault(w.lower(), []).append((fam, stype))
            cls._FUNCTION_WORD_INDEX = idx
        return cls._FUNCTION_WORD_INDEX

    @classmethod
    def is_function_word(cls, word: str) -> bool:
        """Returns True if word is an indexed grammatical function word / connective."""
        if not word:
            return False
        return word.strip().lower() in cls._get_function_word_index()

    @classmethod
    def get_function_word_distractors(
        cls,
        target_word: str,
        target_count: int = 3,
        exclude_words: Optional[Set[str]] = None,
        definition: Optional[str] = None,
        quote: Optional[str] = None,
    ) -> Tuple[List[str], Dict[str, str]]:
        """
        Synthesizes high-discrimination closed-class distractors for function words/connectives.
        Enforces two psychometric distractor models:
        1. Syntactic Complement Contrast (Gold Standard):
           For concession/cause/condition, pairs prepositional connectors (e.g. 'despite')
           with clausal conjunctions ('although', 'though') to test clausal vs nominal government.
        2. Closed Paradigm Contrast:
           For scope prepositions ('beyond') and noun clause markers ('whether'),
           selects peers within the exact same closed functional paradigm.
        """
        t_clean = target_word.strip().lower()
        idx = cls._get_function_word_index()
        exclude = set(exclude_words or set())
        exclude.add(t_clean)
        syn_groups = cls._FUNCTION_WORD_SYNONYM_GROUPS
        for _sg in syn_groups:
            if t_clean in _sg:
                exclude.update(_sg)

        if t_clean not in idx:
            _generic_preps = (
                "beyond", "within", "despite", "without", "across", "throughout",
                "beneath", "unlike", "against", "between", "before", "after",
            )
            _fb_preps = [w for w in _generic_preps if w not in exclude][:target_count]
            if len(_fb_preps) < target_count:
                syn_ban = {t_clean}
                for _sg in syn_groups:
                    if t_clean in _sg:
                        syn_ban.update(_sg)
                for _w in _generic_preps:
                    if len(_fb_preps) >= target_count:
                        break
                    if _w not in syn_ban and _w not in _fb_preps:
                        _fb_preps.append(_w)
            meta = {
                "target_word": t_clean,
                "paradigm_family": "generic_prep",
                "syntactic_type": "prepositional",
                "distractor_strategy": "scope_preposition_contrast",
            }
            for _d in _fb_preps:
                meta[_d] = "function_word_generic_prep"
            return _fb_preps, meta

        fam, stype = cls._select_function_word_family(t_clean, idx[t_clean], definition=definition, quote=quote)
        fam_dict = cls._FUNCTION_WORD_PARADIGMS[fam]

        if fam in ("scope", "contrast_prep"):
            pool = [w for w in fam_dict.get("prepositional", []) if w not in exclude]
            strategy = "scope_preposition_contrast"
        elif fam == "reference":
            pool = [w for w in fam_dict.get("prepositional", []) if w not in exclude]
            for _sup in ("despite", "without", "beyond", "unlike", "excluding"):
                if len(pool) >= target_count:
                    break
                if _sup not in exclude and _sup not in pool:
                    pool.append(_sup)
            strategy = "reference_preposition_contrast"
        elif fam == "noun_clause":
            pool = [w for w in fam_dict.get("clausal", []) if w not in exclude]
            strategy = "noun_clause_complementizer_contrast"
        else:
            opp_candidates = []
            for other_type, words in fam_dict.items():
                if other_type != stype:
                    for w in words:
                        if w not in exclude and w not in opp_candidates:
                            opp_candidates.append(w)

            cross_candidates = []
            for other_fam, other_types in cls._FUNCTION_WORD_PARADIGMS.items():
                if other_fam != fam and stype in other_types:
                    for w in other_types[stype]:
                        if w not in exclude and w not in opp_candidates and w not in cross_candidates:
                            cross_candidates.append(w)

            same_candidates = [
                w for w in fam_dict.get(stype, [])
                if w not in exclude and w not in opp_candidates and w not in cross_candidates
            ]
            if stype == "adverbial":
                # For sentence/conjunctive adverbs (e.g. furthermore, however, therefore, otherwise),
                # students are tested on logical relation discourse contrast under identical syntactic slot
                pool = cross_candidates + opp_candidates + same_candidates
                strategy = "discourse_logical_contrast"
            else:
                pool = opp_candidates[:2] + cross_candidates[:2] + same_candidates
                strategy = "syntactic_complement_contrast"

        # Deduplicate mutually synonymous candidates (e.g. 'although' & 'though', 'because of' & 'due to')
        dedup_pool: List[str] = []
        seen_syn_excl: Set[str] = set(exclude)
        ordered_pool = (
            pool + [w for w in ("despite", "without", "although", "unless", "beyond", "within", "across") if w not in pool]
            if len(pool) > 1
            else pool
        )
        for cand in ordered_pool:
            c_low = cand.strip().lower()
            if c_low in seen_syn_excl or cand in dedup_pool:
                continue
            dedup_pool.append(cand)
            seen_syn_excl.add(c_low)
            for _sg in syn_groups:
                if c_low in _sg:
                    seen_syn_excl.update(_sg)

        distractors = dedup_pool[:target_count]
        meta = {
            "target_word": t_clean,
            "paradigm_family": fam,
            "syntactic_type": stype,
            "distractor_strategy": strategy,
        }
        for _d in distractors:
            meta[_d] = f"function_word_{strategy}"
        return distractors, meta

    @classmethod
    def _ensure_oald_cefr_caches(cls) -> bool:
        """Load OALD 10 POS CEFR & Oxford Topics (incl. 5,691 phrases) into memory once."""
        if cls._is_ldoce_disabled():
            return False
        if getattr(cls, "_oald_pos_cefr_map", None) is not None and getattr(cls, "_oald_topic_phrase_cefr", None) is not None:
            return True
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        if cls._ldoce_conn is None:
            return False
        pos_map: Dict[Tuple[str, str], Tuple[str, int]] = {}
        word_min: Dict[str, str] = {}
        topic_pos: Dict[Tuple[str, str], str] = {}
        topic_word: Dict[str, str] = {}
        topic_phrase: Dict[str, str] = {}
        order = cls.CEFR_ORDER
        try:
            if cls._ldoce_table_exists("pedlex_oald_pos_cefr"):
                for w, pos, min_c, has_ox in cls._ldoce_conn.execute(
                    "SELECT word, pos, min_cefr, has_ox5000 FROM pedlex_oald_pos_cefr"
                ):
                    wl = str(w or "").strip().lower()
                    pl = str(pos or "").strip().lower()
                    mc = str(min_c or "").strip().upper()
                    if not wl:
                        continue
                    pos_map[(wl, pl)] = (mc, int(has_ox or 0))
                    if mc in order:
                        prev = word_min.get(wl)
                        if not prev or order[mc] < order[prev]:
                            word_min[wl] = mc
            if cls._ldoce_table_exists("pedlex_oxford_topics"):
                for w, pos, cefr in cls._ldoce_conn.execute(
                    "SELECT word, pos, cefr FROM pedlex_oxford_topics WHERE cefr IS NOT NULL AND cefr != ''"
                ):
                    wl = str(w or "").strip().lower()
                    pl = str(pos or "").strip().lower()
                    c = str(cefr or "").strip().upper()
                    if not wl or c not in order:
                        continue
                    if " " in wl:
                        prev_p = topic_phrase.get(wl)
                        if not prev_p or order[c] < order[prev_p]:
                            topic_phrase[wl] = c
                    else:
                        prev_tp = topic_pos.get((wl, pl))
                        if not prev_tp or order[c] < order[prev_tp]:
                            topic_pos[(wl, pl)] = c
                        prev_tw = topic_word.get(wl)
                        if not prev_tw or order[c] < order[prev_tw]:
                            topic_word[wl] = c
                        # Fold Topics CEFR into word_min (prevents rare homograph POS from inflating core words like main/police/coast)
                        prev_wm = word_min.get(wl)
                        if not prev_wm or order[c] < order[prev_wm]:
                            word_min[wl] = c
                        # Fill empty min_cefr slots in pos_map (e.g. ('main', 'adjective'))
                        if (wl, pl) in pos_map and not pos_map[(wl, pl)][0]:
                            pos_map[(wl, pl)] = (c, pos_map[(wl, pl)][1])
        except Exception:
            return False
        cls._oald_pos_cefr_map = pos_map
        cls._oald_word_min_cefr = word_min
        cls._oald_topic_pos_cefr = topic_pos
        cls._oald_topic_word_cefr = topic_word
        cls._oald_topic_phrase_cefr = topic_phrase
        return True

    @classmethod
    def get_cefr_analyzer(cls):
        """Returns the pure-`pedlex.db` CEFR analyzer (zero `cefrpy` dependency)."""
        if cls._cefr_analyzer is None or not isinstance(cls._cefr_analyzer, _PedLexCEFRAnalyzer):
            cls._cefr_analyzer = _PedLexCEFRAnalyzer(cls)
        return cls._cefr_analyzer

    @classmethod
    def get_phrase_cefr(cls, phrase: str, default: Optional[str] = None) -> Optional[str]:
        """Return official OALD 10 Topic / entry CEFR for a multi-word phrase, or constituent max fallback."""
        clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(phrase or "").lower()).strip()
        clean = re.sub(r"\s+", " ", clean)
        if not clean:
            return default
        if cls._ensure_oald_cefr_caches():
            tp = cls._oald_topic_phrase_cefr.get(clean)
            if tp:
                return tp
            ent = cls.get_ldoce_entry(clean)
            if ent:
                ec = str(ent.get("cefr") or "").strip().upper()
                if ec in cls.CEFR_ORDER:
                    return ec
                s_cefrs = [
                    str(s.get("cefr") or "").strip().upper()
                    for s in (ent.get("senses") or [])
                    if isinstance(s, dict) and str(s.get("cefr") or "").strip().upper() in cls.CEFR_ORDER
                ]
                if s_cefrs:
                    return min(s_cefrs, key=lambda c: cls.CEFR_ORDER[c])
        tokens = [
            t for t in re.findall(r"[a-z]+", clean)
            if t not in ("be", "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with", "from", "about", "as", "into", "up", "down", "out", "off", "over", "one", "ones", "sth", "sb")
        ]
        if not tokens:
            tokens = re.findall(r"[a-z]+", clean)
        best_lvl = None
        best_rank = 0
        for tok in tokens:
            lvl = cls._pure_pedlex_word_cefr(tok)
            if lvl and cls.CEFR_ORDER.get(lvl, 0) > best_rank:
                best_rank = cls.CEFR_ORDER[lvl]
                best_lvl = lvl
        if best_lvl in ("A1", "A2"):
            return "B1"
        return best_lvl or default

    @classmethod
    def _pure_pedlex_word_cefr(
        cls,
        word: str,
        pos: Optional[str] = None,
        *,
        mode: str = "written",
        _depth: int = 0,
    ) -> Optional[str]:
        """
        Pure-`pedlex.db` 4-layer CEFR lookup (zero `cefrpy` dependency):
          - Spoken mode: Longman S1–S3 / OPAL S spoken frequency exemptions.
          - L1: OALD 10 `pedlex_oald_pos_cefr` (POS-specific, then headword min).
          - L2: OALD 10 `pedlex_oxford_topics` (POS-specific, then word min; guarded for S1/W1).
          - L3: Longman `S1–S3`/`W1–W3` + `OPAL` + `is_awl`.
          - L4: Beyond-Oxford-5000 tail in OALD 10 (`examples >= 2 -> C1`, else `C2`).
        """
        if not word or _depth > 2:
            return None
        clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word).lower()).strip()
        if not clean:
            return None
        if " " in clean:
            return cls.get_phrase_cefr(clean)
        if not cls._ensure_oald_cefr_caches():
            return None

        p_norm = str(pos or "").strip().lower()
        p_norm = {"n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb"}.get(p_norm, p_norm)

        ent = cls.get_ldoce_entry(clean)
        ftags = {str(t).upper() for t in ((ent or {}).get("freq_tags") or [])}
        opal = {str(t).upper() for t in ((ent or {}).get("opal") or [])}

        if mode == "spoken":
            if "S1" in ftags:
                ox_min = cls._oald_word_min_cefr.get(clean)
                return "A1" if ox_min == "A1" else "A2"
            if "S2" in ftags:
                return "B1"
            if "S3" in ftags or "S" in opal:
                return "B2"

        def _maybe_deriv_lower(c_lvl: str) -> str:
            if (
                ent
                and ent.get("senses")
                and cls.CEFR_ORDER.get(c_lvl, 0) >= 5
                and not str(ent.get("cefr") or "").strip()
            ):
                _d_lvl = cls._infer_derivational_cefr(clean, ent, mode=mode, _depth=_depth)
                if _d_lvl in cls.CEFR_ORDER and cls.CEFR_ORDER[_d_lvl] < cls.CEFR_ORDER[c_lvl]:
                    return _d_lvl
            return c_lvl

        # L1: OALD 10 pedlex_oald_pos_cefr (union with Topics)
        if p_norm in ("noun", "verb", "adjective", "adverb"):
            info = cls._oald_pos_cefr_map.get((clean, p_norm))
            if info and info[0] in cls.CEFR_ORDER:
                return _maybe_deriv_lower(info[0])
        if clean in cls._oald_word_min_cefr:
            wm = cls._oald_word_min_cefr[clean]
            if not p_norm and cls.CEFR_ORDER.get(wm, 0) >= 5 and ("W1" in ftags or "S1" in ftags):
                return "B2"
            return _maybe_deriv_lower(wm)
        if ent:
            ec = str(ent.get("cefr") or "").strip().upper()
            if ec in cls.CEFR_ORDER:
                if not p_norm and cls.CEFR_ORDER.get(ec, 0) >= 5 and ("W1" in ftags or "S1" in ftags):
                    return "B2"
                return ec

        # L2: OALD 10 pedlex_oxford_topics (guarded against niche inflation on S1/W1 words)
        if "W1" in ftags or "S1" in ftags:
            return "A2"
        if p_norm in ("noun", "verb", "adjective", "adverb"):
            tp = cls._oald_topic_pos_cefr.get((clean, p_norm))
            if tp:
                if ("W2" in ftags or "S2" in ftags) and cls.CEFR_ORDER.get(tp, 0) >= 5:
                    return "B1"
                return _maybe_deriv_lower(tp)
        tw = cls._oald_topic_word_cefr.get(clean)
        if tw:
            if ("W2" in ftags or "S2" in ftags) and cls.CEFR_ORDER.get(tw, 0) >= 5:
                return "B1"
            return _maybe_deriv_lower(tw)

        # L3: Longman W1-W3 / S1-S3 / OPAL (do NOT cap beyond-Oxford-5000 is_awl-only words to B2)
        if "W2" in ftags or "S2" in ftags:
            return "B1"
        if "W3" in ftags or "S3" in ftags or "W" in opal:
            return "B2"

        # L4: Inflectional surface lemma fallback -> beyond-Oxford-5000 tail -> WordNet C2
        if "-" not in clean:
            s_lem = cls._surface_lemma(clean) if hasattr(cls, "_surface_lemma") else None
            if s_lem and s_lem != clean:
                lem_lvl = cls._pure_pedlex_word_cefr(s_lem, pos=p_norm or None, mode=mode, _depth=_depth + 1)
                if lem_lvl:
                    return lem_lvl
        if ent and ent.get("senses"):
            _deriv_lvl = cls._infer_derivational_cefr(clean, ent, mode=mode, _depth=_depth)
            if _deriv_lvl:
                return _deriv_lvl
            ex_cnt = sum(len(s.get("examples") or []) for s in ent.get("senses") if isinstance(s, dict))
            return "C1" if ex_cnt >= 2 else "C2"
        if ent is None:
            wn = cls.get_wordnet() if hasattr(cls, "get_wordnet") else None
            if wn is not None and wn.lemmas(clean):
                return "C2"
        return None

    @classmethod
    def _infer_derivational_cefr(
        cls,
        clean: str,
        ent: Dict[str, Any],
        *,
        mode: str = "written",
        _depth: int = 0,
    ) -> Optional[str]:
        """
        Unified transparent derivational CEFR fallback (Nation Word-Family +1 rule):
        1. Hyphenated compounds -> max(B1, max(part_ranks)) with surface-lemma fallback for C1/C2 parts.
        2. Six high-transparency suffixes (`-ly`, `-ness`, `-less`/`-ful`, `-able`, `-er`/`-or`, `-ed`/`-ing`)
           with strict target-POS and base-POS checks (excludes opaque `-ment`/`-tion`/`-ity`).
        3. Twelve high-transparency prefixes (`un-`, `dis-`, `non-`, `mis-`, `re-`, `over-`, `under-`,
           `anti-`, `pre-`, `post-`, `semi-`, `multi-`) requiring shared POS (excludes `co-`/`in-`/`im-`).
        Suffix/prefix derivatives map base rank (A1..B2) -> min(C1, max(B1, base_rank + 1)).
        """
        _REV_CEFR = {1: "A1", 2: "A2", 3: "B1", 4: "B2", 5: "C1", 6: "C2"}
        _POS_NORM = {"n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb"}

        def _ent_pos_codes(e: Dict[str, Any]) -> Set[str]:
            out: Set[str] = set()
            for p in (
                list(e.get("all_poses") or [])
                + list(e.get("pos_all") or [])
                + ([e.get("pos")] if e.get("pos") else [])
            ):
                if not p:
                    continue
                pn = str(p).strip().lower()
                pn = _POS_NORM.get(pn, pn)
                if pn in ("noun", "verb", "adjective", "adverb"):
                    out.add(pn)
            return out

        # 1. Hyphenated compounds
        if "-" in clean:
            _h_parts = [pt for pt in clean.split("-") if pt]
            if len(_h_parts) >= 2 and all(pt.isalpha() for pt in _h_parts):
                _part_ranks: List[int] = []
                for _pt in _h_parts:
                    _pl = cls._pure_pedlex_word_cefr(_pt, mode=mode, _depth=_depth + 1)
                    if _pl in ("C1", "C2") and hasattr(cls, "_surface_lemma"):
                        _pt_lem = cls._surface_lemma(_pt)
                        if _pt_lem and _pt_lem != _pt:
                            _pl_lem = cls._pure_pedlex_word_cefr(_pt_lem, mode=mode, _depth=_depth + 1)
                            if _pl_lem in cls.CEFR_ORDER and cls.CEFR_ORDER[_pl_lem] < cls.CEFR_ORDER[_pl]:
                                _pl = _pl_lem
                    if _pl not in cls.CEFR_ORDER:
                        _part_ranks = []
                        break
                    _part_ranks.append(cls.CEFR_ORDER[_pl])
                if _part_ranks:
                    return _REV_CEFR.get(max(3, max(_part_ranks)), "B1")
            return None

        target_poses = _ent_pos_codes(ent)
        if not target_poses:
            return None

        _def_blob = " ".join(
            str(s.get("definition") or "")
            for s in (ent.get("senses") or [])
            if isinstance(s, dict)
        ).lower()

        def _def_supports_base(base_w: str) -> bool:
            if not _def_blob:
                return True
            if re.search(rf"\b{re.escape(base_w)}", _def_blob):
                return True
            if len(base_w) >= 5 and base_w[-1] in ("e", "y"):
                if re.search(rf"\b{re.escape(base_w[:-1])}", _def_blob):
                    return True
            return False

        # 2. High-transparency suffixes: (target_pos, base_pos, min_len, cond, stems_fn)
        _SUFFIX_RULES = (
            (
                "adverb",
                "adjective",
                5,
                lambda w: w.endswith("ly"),
                lambda w: (
                    ([w[:-3] + "y"] if w.endswith("ily") else [])
                    + ([w[:-4] + "al", w[:-4]] if w.endswith("ally") else [])
                    + [w[:-2], w[:-1] + "e", w[:-2] + "e"]
                ),
            ),
            (
                "noun",
                "adjective",
                7,
                lambda w: w.endswith("ness"),
                lambda w: ([w[:-5] + "y"] if w.endswith("iness") else []) + [w[:-4]],
            ),
            (
                "adjective",
                "noun",
                6,
                lambda w: w.endswith("less") or w.endswith("ful"),
                lambda w: (
                    ([w[:-5] + "y"] if w.endswith("iless") else ([w[:-4] + "y"] if w.endswith("iful") else []))
                    + ([w[:-4]] if w.endswith("less") else [w[:-3]])
                ),
            ),
            (
                "adjective",
                "verb",
                7,
                lambda w: w.endswith("able"),
                lambda w: ([w[:-5] + "y"] if w.endswith("iable") else []) + [w[:-4], w[:-4] + "e"],
            ),
            (
                "noun",
                "verb",
                5,
                lambda w: w.endswith("er") or w.endswith("or"),
                lambda w: (
                    ([w[:-3] + "y"] if w.endswith("ier") else [])
                    + [w[:-2], w[:-1]]
                    + ([w[:-3]] if len(w) >= 6 and w[-3] == w[-4] else [])
                ),
            ),
            (
                "adjective",
                "verb",
                5,
                lambda w: w.endswith("ed") or w.endswith("ing"),
                lambda w: (
                    (
                        ([w[:-3] + "y"] if w.endswith("ied") else [])
                        + [w[:-2], w[:-1]]
                        + ([w[:-3]] if len(w) >= 6 and w[-3] == w[-4] else [])
                    )
                    if w.endswith("ed")
                    else (
                        [w[:-3], w[:-3] + "e"]
                        + ([w[:-4]] if len(w) >= 7 and w[-4] == w[-5] else [])
                    )
                ),
            ),
        )
        for _tgt_p, _base_p, _min_len, _cond, _stems_fn in _SUFFIX_RULES:
            if _tgt_p in target_poses and len(clean) >= _min_len and _cond(clean):
                for _st in _stems_fn(clean):
                    if not _st or len(_st) < 3:
                        continue
                    _st_ent = cls.get_ldoce_entry(_st)
                    if not _st_ent or _base_p not in _ent_pos_codes(_st_ent):
                        continue
                    if _tgt_p != "adverb" and not _def_supports_base(_st):
                        continue
                    _base_lvl = cls._pure_pedlex_word_cefr(_st, pos=_base_p, mode=mode, _depth=_depth + 1)
                    if _base_lvl in cls.CEFR_ORDER:
                        _b_rank = cls.CEFR_ORDER[_base_lvl]
                        if _b_rank <= 4:
                            return _REV_CEFR[min(5, max(3, _b_rank + 1))]
                    break

        # 3. High-transparency prefixes (same-POS + definition semantic transparency required)
        _TRANSPARENT_PREFIXES = (
            "un", "dis", "non", "mis", "re", "over",
            "under", "anti", "pre", "post", "semi", "multi",
        )
        for _pre in _TRANSPARENT_PREFIXES:
            if clean.startswith(_pre) and len(clean) - len(_pre) >= 3:
                _p_base = clean[len(_pre):]
                _pb_ent = cls.get_ldoce_entry(_p_base)
                if not _pb_ent:
                    continue
                _shared = target_poses & _ent_pos_codes(_pb_ent)
                if not _shared:
                    continue
                if not _def_supports_base(_p_base):
                    continue
                _sp = next(iter(sorted(_shared)))
                _base_lvl = cls._pure_pedlex_word_cefr(_p_base, pos=_sp, mode=mode, _depth=_depth + 1)
                if _base_lvl in cls.CEFR_ORDER:
                    _b_rank = cls.CEFR_ORDER[_base_lvl]
                    if _b_rank <= 4:
                        return _REV_CEFR[min(5, max(3, _b_rank + 1))]
                break

        return None

    @classmethod
    def get_word_cefr(cls, word: str, default: Optional[str] = None) -> Optional[str]:
        """Returns the CEFR level string ('A1', 'A2', 'B1', 'B2', 'C1', 'C2') for a word or multi-word expression."""
        if not word:
            return default
        clean = re.sub(r"\[.*?\]|\(.*?\)", "", word.lower()).strip()
        if not clean:
            return default
        pedlex_on = not cls._is_ldoce_disabled()
        res = _cached_get_word_cefr(cls, clean, pedlex_on)
        return res if res is not None else default

    @classmethod
    def _compute_word_cefr_uncached(cls, clean: str) -> Optional[str]:
        if " " in clean:
            return cls.get_phrase_cefr(clean)
        return cls._pure_pedlex_word_cefr(clean)

    _oald_pos_cefr_cache: Dict[Tuple[str, str], Optional[Tuple[Optional[str], Optional[str], bool]]] = {}

    @classmethod
    def get_oald_pos_cefr_info(
        cls, word: str, pos: Optional[str]
    ) -> Optional[Tuple[Optional[str], Optional[str], bool]]:
        """
        Returns (min_cefr, max_cefr, has_ox5000) for (word, pos) from OALD 10 (`pedlex_oald_pos_cefr`).
        Returns None when PedLex is disabled, the table is absent, or the (word, pos) pair is missing.
        """
        if not word or not pos or cls._is_ldoce_disabled():
            return None
        p_norm = str(pos).strip().lower()
        p_norm = {"n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb"}.get(p_norm, p_norm)
        if p_norm not in ("noun", "verb", "adjective", "adverb"):
            return None
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word).lower()).strip()
        if not w_clean or " " in w_clean:
            return None
        key = (w_clean, p_norm)
        if key in cls._oald_pos_cefr_cache:
            return cls._oald_pos_cefr_cache[key]

        res: Optional[Tuple[Optional[str], Optional[str], bool]] = None
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        if cls._ldoce_conn and cls._ldoce_table_exists("pedlex_oald_pos_cefr"):
            try:
                row = cls._ldoce_conn.execute(
                    "SELECT min_cefr, max_cefr, has_ox5000 FROM pedlex_oald_pos_cefr WHERE word = ? AND pos = ? LIMIT 1",
                    (w_clean, p_norm),
                ).fetchone()
                if row:
                    min_c = str(row[0]).upper() if row[0] else None
                    max_c = str(row[1]).upper() if row[1] else None
                    res = (min_c, max_c, bool(row[2]))
            except Exception:
                res = None
        cls._oald_pos_cefr_cache[key] = res
        return res

    @classmethod
    def has_lower_primary_pos(cls, word: str, exclude_pos: str) -> bool:
        """Returns True if `word` has an A1/A2 primary entry in a different POS in OALD 10."""
        if not word or cls._is_ldoce_disabled():
            return False
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word).lower()).strip()
        if not w_clean or " " in w_clean:
            return False
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        if cls._ldoce_conn and cls._ldoce_table_exists("pedlex_oald_pos_cefr"):
            try:
                row = cls._ldoce_conn.execute(
                    "SELECT 1 FROM pedlex_oald_pos_cefr WHERE word = ? AND pos != ? AND min_cefr IN ('A1', 'A2') LIMIT 1",
                    (w_clean, exclude_pos),
                ).fetchone()
                return bool(row)
            except Exception:
                return False
        return False

    @classmethod
    def get_word_pos_cefr(
        cls, word: str, pos: Optional[str] = None, default: Optional[str] = None
    ) -> Optional[str]:
        """
        Pure-`pedlex.db` POS-aware CEFR lookup:
          1. OALD 10 `pedlex_oald_pos_cefr` for (word, pos).
          2. 4-layer `_pure_pedlex_word_cefr(word, pos=p_norm)`.
        """
        if not word:
            return default
        p_norm = str(pos or "").strip().lower()
        p_norm = {"n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb"}.get(p_norm, p_norm)
        if p_norm in ("noun", "verb", "adjective", "adverb"):
            info = cls.get_oald_pos_cefr_info(word, p_norm)
            if info is not None:
                min_c, _max_c, has_ox = info
                if min_c in cls.CEFR_ORDER:
                    return min_c
                if not has_ox:
                    return "C1"
        res = cls._pure_pedlex_word_cefr(word, pos=p_norm or None)
        return res if res is not None else default

    # Closed-class function words / grammar stopwords excluded from passage CEFR lexical density
    # so function-word dilution (~55-60% of running tokens at A1=1.0) never artificially caps
    # technical/academic C1 passages (e.g. IELTS reading) at B2.
    _CEFR_FUNCTION_WORDS = {
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its",
        "our", "their", "mine", "yours", "hers", "ours", "theirs", "i", "you", "he", "she",
        "it", "we", "they", "me", "him", "us", "them", "myself", "yourself", "himself",
        "herself", "itself", "ourselves", "themselves", "who", "whom", "whose", "which", "what",
        "where", "when", "why", "how", "be", "am", "is", "are", "was", "were", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "done", "will", "would",
        "shall", "should", "can", "cannot", "could", "may", "might", "must", "ought", "in", "on", "at",
        "to", "for", "of", "with", "by", "from", "up", "down", "out", "off", "over", "under",
        "into", "onto", "upon", "about", "above", "below", "between", "among", "through",
        "during", "before", "after", "since", "until", "till", "around", "along", "across",
        "behind", "beyond", "within", "without", "against", "toward", "towards", "near",
        "and", "but", "or", "nor", "so", "yet", "if", "because", "as", "than", "then",
        "while", "whilst", "although", "though", "whether", "unless", "not", "no", "yes", "very", "too",
        "also", "just", "only", "even", "still", "already", "always", "never", "often",
        "sometimes", "usually", "again", "here", "there", "now", "well", "much", "many",
        "more", "most", "some", "any", "all", "both", "each", "every", "other", "another",
        "such", "same", "own", "one", "ones", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "first", "second", "third", "according",
    }

    # Measurement units, era markers, and common initialisms excluded from CEFR ceiling checks
    _CEFR_NOISE_ABBREVS = {
        "cm", "mm", "km", "kg", "mg", "ml", "bc", "ad", "am", "pm", "uv", "led", "cfl",
        "ioc", "dna", "uk", "us", "tv", "pc", "id", "ok", "mr", "mrs", "ms", "dr", "st", "etc",
    }

    # Cached reverse map from irregular verb forms ('went', 'taken', 'led') -> base lemma
    _IRREGULAR_SURFACE_TO_BASE: Optional[Dict[str, str]] = None

    # High-register academic subordination, pied-piped relative, and discourse framing markers
    _CEFR_ACADEMIC_SYNTACTIC_MARKERS = re.compile(
        r"\b(?:whilst|whereas|whereby|wherein|in\s+which|on\s+which|to\s+which|by\s+which|for\s+which|"
        r"prior\s+to|so\s+as\s+to|not\s+only|in\s+this\s+respect|provided\s+that|as\s+well\s+as|"
        r"despite\s+this|rather\s+than|accompanied\s+by|confronted\s+with|facilitated\s+by|"
        r"classified\s+under|characterized\s+by|attributed\s+to|associated\s+with|regardless\s+of|"
        r"notwithstanding|subsequent\s+to|albeit|thereby|moreover|furthermore|nevertheless|nonetheless|"
        r"consequently|on\s+the\s+other\s+hand|in\s+particular)\b",
        re.I,
    )

    @classmethod
    def _fast_cefr_lemma_and_score(cls, w: str, analyzer: Any) -> Tuple[str, Optional[float]]:
        """
        Zero-spaCy (<0.01ms) morphological de-inflection for passage CEFR calculation.
        Maps inflected surface forms ('electrodes', 'diodes', 'emitting', 'compared') to their
        canonical base lemma without invoking spaCy pipelines.
        """
        orig_w = w
        if cls._IRREGULAR_SURFACE_TO_BASE is None:
            cls._IRREGULAR_SURFACE_TO_BASE = {
                f: base
                for base, forms in cls._IRREGULAR_VERB_FORMS.items()
                for f in forms
                if f
            }
        if w in cls._IRREGULAR_SURFACE_TO_BASE:
            base = cls._IRREGULAR_SURFACE_TO_BASE[w]
            w, w_lvl = base, analyzer.get_average_word_level_float(base)
        else:
            cands = cls._headword_candidates(w)
            w_lvl = analyzer.get_average_word_level_float(w)
            # Do not downgrade a standalone C1/C2 dictionary headword (e.g. 'cowed' vs 'cow') to a stem.
            keep_headword = bool(
                w_lvl is not None
                and w_lvl >= 5.0
                and not cls._is_ldoce_disabled()
                and cls.get_ldoce_entry(orig_w)
            )
            if len(cands) > 1 and not keep_headword:
                best_lem: Optional[str] = None
                best_lvl: Optional[float] = None
                for c in cands[1:]:
                    if len(c) < 3:
                        continue
                    if c in cls._CEFR_FUNCTION_WORDS:
                        return c, 1.0
                    clvl = analyzer.get_average_word_level_float(c)
                    if clvl is not None and (best_lvl is None or clvl < best_lvl):
                        best_lem = c
                        best_lvl = clvl

                if best_lem is not None and best_lvl is not None:
                    if w_lvl is None or best_lvl <= w_lvl:
                        w, w_lvl = best_lem, best_lvl
                    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")) and best_lvl <= 5.95:
                        w, w_lvl = best_lem, best_lvl

            # Compositional derivational prefix-base monotonicity guard:
            # Productive negative/degree prefixes ('dis-', 'under-', 'over-', 'mis-', 'counter-', 'non-')
            # attached to an attested B1+ stem ('dissimilarity' <- 'similarity', 'disproportionate' <-
            # 'proportionate', 'underperforming' <- 'performing') cannot have a lower CEFR level than
            # their simpler morphological base.
            for pref in ("dis", "under", "over", "mis", "counter", "non"):
                if w.startswith(pref) and len(w) - len(pref) >= 6:
                    stem = w[len(pref):]
                    b_lvl = analyzer.get_average_word_level_float(stem)
                    if b_lvl is None and stem.endswith("ing") and len(stem) >= 6:
                        b_lvl = analyzer.get_average_word_level_float(stem[:-3])
                    if b_lvl is not None and b_lvl <= 5.5 and (
                        (w_lvl is None and b_lvl >= 1.5)
                        or (b_lvl >= 3.0 and w_lvl is not None and w_lvl <= b_lvl)
                    ):
                        bonus = 1.5 if w.endswith(("ity", "tion", "sion", "ment", "ance", "ence", "ate")) else 1.0
                        w_lvl = min(5.3, max(4.0 if w_lvl is None else w_lvl, b_lvl + bonus))
                        break

        return w, w_lvl

    @classmethod
    def _calibrated_word_cefr_float(cls, word: str, fallback_rank: float) -> float:
        """Return pure-`pedlex.db` float CEFR score, falling back to `fallback_rank` when unknown."""
        analyzer = cls.get_cefr_analyzer()
        raw = (
            analyzer.get_average_word_level_float(word)
            if analyzer is not None and hasattr(analyzer, "get_average_word_level_float")
            else None
        )
        return float(raw) if raw is not None else float(fallback_rank)

    @classmethod
    def _compute_syntactic_complexity_bonus(cls, text: str) -> float:
        """
        Computes a zero-spaCy (<0.5ms) sentence & syntactic complexity bonus (0.00..0.35)
        for passage CEFR calibration, combining:
        1. Mean sentence length (`avg_sent_len >= 18.0`)
        2. Multi-clause long-sentence tail ratio (`% of sentences >= 22 words`)
        3. Formal academic subordination / discourse framing density (`_CEFR_ACADEMIC_SYNTACTIC_MARKERS`)
        4. Intra-sentence clausal punctuation embedding depth (commas, semicolons, colons, parentheses, dashes)
        """
        text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text or "", count=1, flags=re.DOTALL)
        prose_body = re.split(r"\n#+\s*(?:Word\s*List|Vocabulary|New\s*Words)", text, flags=re.I)[0]
        sents = [
            s.strip()
            for s in re.split(r"[.!?]+(?:\s+|$)", prose_body)
            if len(re.findall(r"[A-Za-z]+", s)) >= 4
        ]
        if len(sents) < 3:
            return 0.0

        sent_lens = [len(re.findall(r"[A-Za-z]+", s)) for s in sents]
        n_sents = len(sents)
        avg_sl = sum(sent_lens) / n_sents
        long22_ratio = sum(1 for ln in sent_lens if ln >= 22) / n_sents
        punct_per_sent = sum(len(re.findall(r"[,;:()\u2014\u2013-]", s)) for s in sents) / n_sents
        marker_rate = len(cls._CEFR_ACADEMIC_SYNTACTIC_MARKERS.findall(prose_body)) / n_sents * 10.0

        bonus = 0.0
        if avg_sl >= 18.0:
            bonus += min(0.10, (avg_sl - 18.0) * 0.015)
        if long22_ratio >= 0.25:
            bonus += min(0.08, (long22_ratio - 0.25) * 0.25)
        if marker_rate >= 0.8:
            bonus += min(0.12, (marker_rate - 0.5) * 0.04)
        if punct_per_sent >= 1.25:
            bonus += min(0.05, (punct_per_sent - 1.20) * 0.06)
        return bonus

    @classmethod
    def calculate_text_cefr(
        cls,
        text_or_words: Union[str, List[str]],
        default: str = "B1",
        *,
        mode: str = "written",
    ) -> str:
        """
        Statistically computes the authentic, objective CEFR level ('A1'..'C2') of a passage
        or word collection using pure-`pedlex.db` 4-layer CEFR (OALD 10 + Oxford Topics +
        Longman S1–S3/W1–W3 + OPAL) combined with sentence and syntactic complexity (<5ms, zero token cost).

        Key Psychometric & Corpus Calibration Principles:
        1. Function-Word Exclusion (`_CEFR_FUNCTION_WORDS`):
           Excludes closed-class grammatical stopwords ('the', 'is', 'of', 'to', 'and', pronouns,
           prepositions, auxiliaries) which account for ~55-60% of English running text at score 1.0
           and would otherwise mathematically crush simple-syntax/high-terminology C1 passages (e.g. IELTS
           science/history texts) down to ~1.9-2.0.
        2. Proper-Noun & Unit Filtering:
           Excludes mid-sentence capitalized proper nouns (person/place names like 'Beijing', 'Rosetta',
           'Bonaparte'), contractions, and measurement units/initialisms ('cm', 'kg', 'bc', 'led', 'cfl')
           so beginner texts are never falsely inflated by recurring proper names.
        3. Lemma-Normalized Content-Word Type Distribution (`typ_vals`) + Syntactic Complexity (`syn_bonus`):
           Evaluates unique content-word lemmas via mean (`typ_avg`), 80th/90th percentiles (`p80`, `p90`),
           advanced lexical type ratios (`B2+ >= 3.5`, `C1+ >= 4.5`, `C2 >= 5.3`), and sentence/syntactic
           complexity (`_compute_syntactic_complexity_bonus`). When an academic passage combines sustained
           multi-clause syntactic complexity (`syn_bonus >= 0.14`) with a dense C2 lexical spike
           (`c2_cnt >= 14`, `c2_typ >= 5%`) and `eff_avg >= 2.68`, it resolves to C1 even when concrete
           illustrative examples keep the raw 90th percentile around `4.0`.
        """
        analyzer = cls.get_cefr_analyzer()
        if not analyzer:
            return default

        type_scores: Dict[str, List[float]] = {}
        fallback_scores: List[float] = []
        syn_bonus = 0.0
        used_spacy_pos = False

        if isinstance(text_or_words, str):
            text_or_words = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text_or_words, count=1, flags=re.DOTALL)
            text_or_words = re.split(
                r"\n#+\s*(?:Syllabus\s*Vocabulary|Word\s*List|Vocabulary|New\s*Words)",
                text_or_words,
                flags=re.I,
            )[0]
            text_or_words = re.sub(r"(?m)^#+\s+.*$", "", text_or_words)
            syn_bonus = cls._compute_syntactic_complexity_bonus(text_or_words)
            _oald_pos_cefr_float = {
                "A1": 1.0,
                "A2": 2.0,
                "B1": 3.0,
                "B2": 4.0,
                "C1": 5.0,
                "C2": 5.6,
            }
            _spacy_content_pos = {
                "NOUN": "noun",
                "VERB": "verb",
                "ADJ": "adjective",
                "ADV": "adverb",
            }
            if (
                not cls._is_ldoce_disabled()
                and hasattr(cls, "get_spacy")
                and hasattr(cls, "get_oald_pos_cefr_info")
                and len(re.findall(r"[A-Za-z]+", text_or_words)) >= 30
            ):
                try:
                    doc = cls.get_spacy()(text_or_words)
                    for i, tok in enumerate(doc):
                        if not tok.is_alpha or len(tok.text) <= 2:
                            continue
                        if (
                            tok.text.lower() in ("self", "non", "pre", "sub", "anti", "semi", "multi", "mid")
                            and i + 1 < len(doc)
                            and doc[i + 1].text == "-"
                        ):
                            continue
                        w = tok.text.lower()
                        lvl = analyzer.get_average_word_level_float(w)
                        if lvl is not None:
                            fallback_scores.append(lvl)
                        oald_pos = _spacy_content_pos.get(tok.pos_)
                        if not oald_pos:
                            continue
                        lem = tok.lemma_.lower() if tok.lemma_.isalpha() else w
                        if (
                            w in cls._CEFR_FUNCTION_WORDS
                            or lem in cls._CEFR_FUNCTION_WORDS
                            or w in cls._CEFR_NOISE_ABBREVS
                        ):
                            continue
                        hit_surf = False
                        min_cefr = None
                        if mode == "spoken":
                            sp_target = w if (oald_pos == "adjective" and w.endswith(("ed", "ing"))) else lem
                            sp_c = cls._pure_pedlex_word_cefr(sp_target, pos=oald_pos, mode="spoken")
                            if sp_c in _oald_pos_cefr_float:
                                min_cefr = sp_c
                                hit_surf = (sp_target == w)
                        else:
                            if (oald_pos == "adjective" and w.endswith(("ed", "ing"))) or (
                                oald_pos == "noun" and w != lem
                            ):
                                s_info = cls.get_oald_pos_cefr_info(w, oald_pos)
                                if s_info and s_info[0] in _oald_pos_cefr_float:
                                    min_cefr = s_info[0]
                                    hit_surf = True
                            if min_cefr is None:
                                l_info = cls.get_oald_pos_cefr_info(lem, oald_pos)
                                if l_info and l_info[0] in _oald_pos_cefr_float:
                                    min_cefr = l_info[0]
                        if min_cefr is not None:
                            key = f"{w if hit_surf else lem}:{oald_pos}"
                            type_scores.setdefault(key, []).append(_oald_pos_cefr_float[min_cefr])
                        else:
                            lem_fb, score = cls._fast_cefr_lemma_and_score(w, analyzer)
                            if (
                                lem_fb in cls._CEFR_FUNCTION_WORDS
                                or lem_fb in cls._CEFR_NOISE_ABBREVS
                                or score is None
                            ):
                                continue
                            type_scores.setdefault(f"{lem_fb}:{oald_pos}", []).append(score)
                    used_spacy_pos = True
                except Exception:
                    type_scores.clear()
                    fallback_scores.clear()
                    used_spacy_pos = False

            if not used_spacy_pos:
                for m in re.finditer(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*", text_or_words):
                    raw_tok = m.group(0)
                    start = m.start()
                    if raw_tok.lower().endswith(("'s", "\u2019s")):
                        raw_tok = raw_tok[:-2]
                    if not raw_tok or "'" in raw_tok or "\u2019" in raw_tok:
                        continue
                    w = raw_tok.lower()
                    lvl = analyzer.get_average_word_level_float(w)
                    if lvl is not None:
                        fallback_scores.append(lvl)
                    if len(w) <= 2 or w in cls._CEFR_FUNCTION_WORDS or w in cls._CEFR_NOISE_ABBREVS:
                        continue

                    prefix = text_or_words[max(0, start - 4):start]
                    is_sent_start = (start == 0) or bool(re.search(r"[.!?:\n\r\"'\u201c\u2018(\[]\s*$", prefix))
                    if not is_sent_start and raw_tok[0].isupper():
                        continue

                    lem, score = cls._fast_cefr_lemma_and_score(w, analyzer)
                    if mode == "spoken":
                        sp_c = cls._pure_pedlex_word_cefr(lem if lem not in cls._CEFR_FUNCTION_WORDS else w, mode="spoken")
                        if sp_c in _CEFR_TO_FLOAT:
                            score = _CEFR_TO_FLOAT[sp_c]
                    if lem in cls._CEFR_FUNCTION_WORDS or lem in cls._CEFR_NOISE_ABBREVS or score is None:
                        continue
                    type_scores.setdefault(lem, []).append(score)
        else:
            for item in text_or_words:
                if not item:
                    continue
                w = re.sub(r"[^a-zA-Z]", "", str(item)).lower()
                if not w:
                    continue
                lvl = analyzer.get_average_word_level_float(w)
                if lvl is not None:
                    fallback_scores.append(lvl)
                if len(w) <= 2 or w in cls._CEFR_FUNCTION_WORDS or w in cls._CEFR_NOISE_ABBREVS:
                    continue
                lem, score = cls._fast_cefr_lemma_and_score(w, analyzer)
                if lem in cls._CEFR_FUNCTION_WORDS or lem in cls._CEFR_NOISE_ABBREVS or score is None:
                    continue
                type_scores.setdefault(lem, []).append(score)

        if not type_scores:
            if not fallback_scores:
                return default
            avg_fb = sum(fallback_scores) / len(fallback_scores)
            if avg_fb <= 1.60:
                return "A1"
            elif avg_fb <= 2.10:
                return "A2"
            elif avg_fb <= 2.75:
                return "B1"
            elif avg_fb <= 3.50:
                return "B2"
            elif avg_fb <= 4.35:
                return "C1"
            return "C2"

        typ_vals = sorted(sum(v) / len(v) for v in type_scores.values())
        n_typ = len(typ_vals)
        typ_avg = sum(typ_vals) / n_typ

        # Short sentence / small wordlist fast path (< 8 unique content lemmas)
        if n_typ < 8:
            if typ_avg <= 1.80:
                return "A1"
            elif typ_avg <= 2.25:
                return "A2"
            elif typ_avg <= 2.85:
                return "B1"
            elif typ_avg <= 3.60:
                return "B2"
            elif typ_avg <= 4.50:
                return "C1"
            return "C2"

        p80 = typ_vals[int(n_typ * 0.80)]
        p90 = typ_vals[int(n_typ * 0.90)]
        b2_typ = sum(1 for s in typ_vals if s >= 3.5) / n_typ
        c1_typ = sum(1 for s in typ_vals if s >= 4.5) / n_typ
        c2_cnt = sum(1 for s in typ_vals if s >= 5.3)
        c2_typ = c2_cnt / n_typ

        eff_avg = typ_avg + syn_bonus
        c1_syntactic_bridge = (
            syn_bonus >= 0.14
            and eff_avg >= 2.68
            and p90 >= 4.0
            and c2_cnt >= 14
            and c2_typ >= 0.05
        )

        # Content-Word Type + Smooth Continuous Coverage Calibration across CEFR A1..C2:
        if used_spacy_pos:
            b2_pct = b2_typ * 100.0
            c1_pct = c1_typ * 100.0
            cont_idx = typ_avg + 0.025 * b2_pct + 0.025 * c1_pct + syn_bonus
            if syn_bonus >= 0.14 and cont_idx >= 3.85 and c1_pct >= 11.5:
                return "C1"
            if cont_idx < 1.95:
                return "A1"
            elif cont_idx < 2.85:
                return "A2"
            elif cont_idx < 3.70:
                return "B1"
            elif cont_idx < 4.35:
                return "B2"
            elif cont_idx < 5.10:
                return "C1"
            else:
                return "C2"
        else:
            if typ_avg <= 1.82 and p80 <= 2.5 and b2_typ < 0.05:
                return "A1"
            elif typ_avg <= 2.14 and p80 <= 3.0 and p90 <= 3.6 and b2_typ < 0.13 and c1_typ < 0.04:
                return "A2"
            elif (typ_avg <= 2.47 and eff_avg <= 2.58) and p80 <= 3.5 and p90 <= 4.1 and c1_typ < 0.082:
                return "B1"
            elif not c1_syntactic_bridge and (typ_avg < 2.55 or p90 < 4.35 or c1_typ < 0.095):
                return "B2"
            elif eff_avg <= 3.40 and c1_typ < 0.25:
                return "C1"
            else:
                return "C2"

    @classmethod
    def is_pedagogical_target(cls, word: str, ent_type: Optional[str] = None) -> bool:
        """
        Single source of truth gate determining whether a candidate headword is a pedagogically
        sound vocabulary target for both extraction and assessment.
        Excludes:
        1. Demonyms / Nationalities / Regional descriptors (NORP: Thai, Spanish, American, Chinese, Australian).
        2. Geopolitical entities, Countries, Cities, Continents (GPE/LOC: Colombia, France, London).
        3. Proper personal names (PERSON).
        4. Ultra-basic A1/A2 function words / pronouns ('but', 'and', 'he', 'they').

        WordNet canonical truth:
        True proper nouns, demonyms, and geopolitical entities (Thai, Spanish, Colombia, Chinese)
        have their canonical lemma forms capitalized in WordNet (e.g. ['Thai', 'Thai']),
        whereas academic and standard content words ('foundation', 'correlate', 'custom')
        have lowercase lemmas (e.g. ['foundation', 'foundation']).
        """
        if ent_type and ent_type in ("NORP", "GPE", "LOC", "PERSON"):
            return False

        w_clean = word.strip()
        if not w_clean:
            return False
        # Exclude numbers, digits, decades, years, or temporal numerical tokens
        if re.search(r"\d", w_clean):
            return False
        w_lower = w_clean.lower()

        # Cardinal number words
        _CARDINAL_NUMBERS = {
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
            "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
            "hundred", "thousand", "million", "billion", "trillion",
        }
        if w_lower in _CARDINAL_NUMBERS or w_lower.rstrip("s") in _CARDINAL_NUMBERS:
            return False

        # Ultra-Basic Function Words & Low-SLA Trivia / Commodity / Mineral Filter
        ultra_basic_or_non_pedagogical_words = {
            "but", "and", "or", "so", "if", "because", "then", "than", "too",
            "very", "also", "just", "now", "not", "no", "yes", "oh", "ah",
            "he", "she", "it", "they", "we", "you", "i", "me", "him", "her", "us", "them",
            # Everyday food / toiletry / household trivia nouns (inflated by low academic Zipf frequency)
            "toothpaste", "toothbrush", "shampoo", "soap", "lotion", "cosmetics", "toiletries",
            "popcorn", "chocolate", "candy", "cookie", "biscuit", "pizza", "burger", "soda",
            "groceries", "refreshments", "goody", "goodies", "trash", "housewares",
            # Pure encyclopedic geological rocks / chemical elements / compounds (no SLA collocation value)
            "basalt", "granite", "limestone", "sandstone", "tungsten", "dioxide", "monoxide",
        }
        if w_lower in ultra_basic_or_non_pedagogical_words:
            return False

        wn = cls.get_wordnet()
        wn_lemmas = [x.lemma() for x in wn.words(w_lower)]
        if wn_lemmas and all(lem[0].isupper() for lem in wn_lemmas):
            return False

        # Fallback check if capitalized word is flagged by spaCy as GPE/LOC/PERSON/NORP
        if w_clean[0].isupper() and not wn_lemmas:
            nlp = cls.get_spacy()
            doc_orig = nlp(w_clean)
            if doc_orig and doc_orig[0].ent_type_ in ("NORP", "GPE", "LOC", "PERSON"):
                return False

        return True

    @classmethod
    def is_pedagogical_expression(cls, phrase: str, definition: Optional[str] = None) -> bool:
        """
        Gating function to ensure candidate multi-word expressions, collocations, phrasal verbs,
        and idioms are pedagogically sound SLA vocabulary targets.
        Excludes:
        1. Any phrase containing digits, decades, or years (e.g. 'the early 1980s', 'in 1985', '2 percent').
        2. Transparent quantifier/partitive phrases of quantity or currency (e.g. 'millions of dollars',
           'thousands of people', 'hundreds of years').
        3. Phrases mapped to pure cardinal number definitions (e.g. 'the number 1,000,000').
        """
        p_clean = re.sub(r'\[.*?\]|\(.*?\)', '', str(phrase or '')).strip()
        if not p_clean:
            return False
        p_low = p_clean.lower()

        # 1. Reject digits or temporal decade/year patterns
        if re.search(r"\d", p_clean):
            return False

        # 2. Reject transparent quantifier / numeral + of + noun expressions
        if re.search(
            r"^(?:millions?|billions?|thousands?|hundreds?|dozens?|scores?)\s+of\s+(?:dollars?|pounds?|euros?|cents?|money|cash|currency|people|person|man|men|woman|women|child|children|students?|workers?|years?|months?|weeks?|days?|hours?|minutes?|seconds?|miles?|tons?)\b",
            p_low,
        ):
            return False

        # 3. Reject if definition indicates a cardinal number
        if definition:
            d_low = str(definition).strip().lower()
            if re.match(r"^the number [\d,]+", d_low) or d_low.startswith("the number "):
                return False

        return True

    @classmethod
    def _lexicon_profile(cls, form: str) -> Tuple[bool, bool, Optional[str], str]:
        """
        What the PedLex lexicon and CEFR analyzer say about a surface form.

        An inflected form is not itself a headword - 'attaches', 'children' and 'buses'
        appear in neither PedLex nor the CEFR headword list even though 'attach', 'child' and
        'bus' appear in both - so a gate that reads the surface literally treats every
        inflected distractor as obscure and rejects it for A1/A2/B1 targets. An empty
        literal lookup is therefore retried through the lemma. The retry is lazy: the
        ordinary single-word path never pays a spaCy call for it.

        Returns (in_pedlex, is_academic_cefr, cefr_level_or_None, form_the_lookup_resolved_to).
        """
        f = (form or "").strip().lower()
        if not f:
            return (False, False, None, "")
        pedlex_on = not cls._is_ldoce_disabled()
        return _cached_lexicon_profile(cls, f, pedlex_on)

    @classmethod
    def _compute_lexicon_profile_uncached(cls, f: str) -> Tuple[bool, bool, Optional[str], str]:
        in_pedlex = cls.is_exact_pedlex_headword(f)
        level = cls.get_word_cefr(f)
        resolved = f
        analyzer = cls.get_cefr_analyzer()
        literal_listed = bool(analyzer and analyzer.get_average_word_level_CEFR(f))
        if not in_pedlex and not literal_listed:
            lemma = cls._surface_lemma(f)
            if lemma and lemma != f:
                resolved = lemma
                in_pedlex = cls.is_exact_pedlex_headword(lemma)
                level = cls.get_word_cefr(lemma) or level
        elif not (in_pedlex or level):
            lemma = cls._surface_lemma(f)
            if lemma:
                resolved = lemma
                in_pedlex = cls.is_exact_pedlex_headword(lemma)
                level = cls.get_word_cefr(lemma)
        is_acad = level in ("B2", "C1")
        return (in_pedlex, is_acad, level, resolved)

    @classmethod
    def _obscure_affix_forms(cls, form: str) -> List[str]:
        """
        Forms the obscure-affix gate has to look at. Plural casting hides the suffix the
        gate is hunting for: 'costliness' -> 'costlinesses' slips past an
        endswith('lessness') test unless the singular is examined as well, while the length
        gate still judges the plural spelling the student actually reads.
        """
        f = (form or "").strip().lower()
        if not f:
            return []
        out = [f]
        for cand in cls._headword_candidates(f):
            if cand and cand != f and cand not in out:
                out.append(cand)
        return out[:5]

    @classmethod
    def get_current_passage_cefr(cls) -> Optional[str]:
        """Returns the currently active passage CEFR level from context."""
        return _CURRENT_PASSAGE_CEFR.get()

    @classmethod
    def set_current_passage_cefr(cls, level: Optional[str]) -> Any:
        """Sets the active passage CEFR level in context. Returns reset token."""
        lvl = str(level).strip().upper() if level else None
        if lvl and lvl not in cls.CEFR_ORDER:
            lvl = None
        return _CURRENT_PASSAGE_CEFR.set(lvl)

    @classmethod
    def reset_current_passage_cefr(cls, token: Any) -> None:
        """Resets the active passage CEFR level using the token returned by set_current_passage_cefr."""
        if token is not None:
            _CURRENT_PASSAGE_CEFR.reset(token)

    @classmethod
    def _pedlex_accessibility_profile(
        cls, word: str, resolved: Optional[str] = None
    ) -> Tuple[int, bool, bool, int]:
        """Return (core_level, has_freq_tags, is_awl, example_count) from PedLex."""
        if cls._is_ldoce_disabled():
            return (0, False, False, 0)
        w = (word or "").strip().lower()
        c_entry = cls.get_ldoce_entry(w)
        c_core = int(c_entry.get("core_level") or 0) if c_entry else 0
        c_freq = bool(c_entry.get("freq_tags")) if c_entry else False
        c_awl = bool(c_entry.get("is_awl")) if c_entry else False
        c_exs = sum(len(s.get("examples") or []) for s in (c_entry.get("senses") or [])) if c_entry else 0

        if not (c_core >= 1 or c_freq):
            lem_cands = set(cls._headword_candidates(w))
            s_lem = cls._surface_lemma(w)
            if s_lem:
                lem_cands.add(s_lem)
            if resolved and resolved != w:
                lem_cands.add(resolved)
            for lem in lem_cands:
                if not lem or lem == w:
                    continue
                lem_entry = cls.get_ldoce_entry(lem)
                if lem_entry:
                    lem_core = int(lem_entry.get("core_level") or 0)
                    lem_freq = bool(lem_entry.get("freq_tags"))
                    lem_awl = bool(lem_entry.get("is_awl"))
                    lem_exs = sum(len(s.get("examples") or []) for s in (lem_entry.get("senses") or []))
                    c_exs = max(c_exs, lem_exs)
                    if lem_core or lem_freq or lem_awl:
                        c_core = max(c_core, lem_core)
                        c_freq = c_freq or lem_freq
                        c_awl = c_awl or lem_awl
                        break

        if "-" in w and " " not in w and c_entry is not None and c_core == 0 and not c_freq:
            _comp_stop = {"a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with", "up", "out", "off"}
            parts = [p for p in w.split("-") if p and p not in _comp_stop] or [p for p in w.split("-") if p]
            if parts:
                part_profiles = [cls._pedlex_accessibility_profile(p) for p in parts]
                c_core = min(p[0] for p in part_profiles)
                c_freq = all((p[0] >= 2 or p[1]) for p in part_profiles)
                c_awl = any(p[2] for p in part_profiles)
        return (c_core, c_freq, c_awl, c_exs)

    @classmethod
    def is_cefr_compliant_distractor(
        cls,
        candidate: str,
        target_word: str,
        passage_level: Optional[str] = None,
        pos: Optional[str] = None,
    ) -> bool:
        """
        Enforces the SLA Lexical Accessibility Matrix & Dual-Track Distractor Ceiling Principle:
        1. Distractor must NOT be significantly harder than either the target word or the passage context:
           effective_ceiling = min(Ceiling(Target_CEFR), Global_Ceiling(Passage_CEFR))
           - For A1/A2 context: distractor hard ceiling is B1 (never B2, C1, C2, or obscure unlisted).
           - For B1 context: distractor hard ceiling is B2 (never C1, C2, or obscure unlisted).
           - For B2 context: distractor hard ceiling is C1.
        2. SLA Foundational Gates across CEFR tiers:
           - A1 contexts: Distractor must belong to LDOCE core 1000/2000/3000 defining lexicon or high-frequency
             (core_level in (1, 2, 3) or freq_tags). Academic Word List (AWL) terms strictly banned.
             B1+ distractors must have high spoken/written frequency tags.
           - A2 contexts: Distractor must belong to core defining lexicon or high-frequency; AWL terms require high frequency.
           - B1 contexts: Distractor must belong to core 3000, high-frequency, or recognized AWL vocabulary.
             Rejects rare/obscure non-core non-AWL intruders.
        3. Lexicon Filter: candidate must exist in PedLex or CEFR database.
        4. Morphological Anomaly Gate:
           - Max length <= max(11, len(target) + 4) (rejects 14+ letter monsters like 'conceivableness').
           - Rejects obscure multi-affix formations ('-ableness', '-lessness', '-icalness', '-fulness').
        5. Applied to the surface form the student reads.
        """
        c_clean = candidate.lower().strip()
        t_clean = target_word.lower().strip()
        if not c_clean or c_clean == t_clean:
            return False

        # Physical / Morphological Anomaly Filter, judged on the inflected surface.
        if len(c_clean) > max(11, len(t_clean) + 4):
            return False
        for probe in cls._obscure_affix_forms(c_clean):
            for bad_suffix in ("ableness", "lessness", "icalness", "fulness"):
                if probe.endswith(bad_suffix):
                    return False
        # Register Gate: Filter out slang, informal, archaic, or fantasy/fairy-tale words
        if c_clean in cls._REGISTER_BANNED_WORDS:
            return False

        # Empty / generic nouns, stop words, and indefinite placeholders
        # (e.g. 'thing', 'things', 'stuff', 'item', 'items', 'someone', 'something')
        # must never be offered as test options/distractors.
        if c_clean in cls._ANCHOR_STOPWORDS:
            return False

        # Lexicon Filter: must be recognized in PedLex or CEFR (through the lemma when the
        # candidate is an inflection rather than a headword).
        in_pedlex, is_acad, c_lvl_str, resolved = cls._lexicon_profile(c_clean)

        analyzer = cls.get_cefr_analyzer()
        if not analyzer:
            return in_pedlex or is_acad

        t_lvl_str = (
            (cls.get_word_pos_cefr(t_clean, pos) if pos else None)
            or cls._lexicon_profile(t_clean)[2]
            or "B2"
        )
        t_rank = cls.CEFR_ORDER.get(t_lvl_str, 4)

        # Passage-Anchored Ceiling Resolution (SSOT):
        # When `passage_level` is provided, anchor the distractor ceiling and floor directly on the
        # macro passage level (matching the proposer's batch Allowed Distractor Band) so low-CEFR
        # polysemous headwords inside higher-level passages (e.g. A2 `evidence` in B2 text) do not
        # falsely reject B2/C1 peers. Fall back to target word CEFR only when `passage_level` is absent.
        effective_passage = (passage_level or cls.get_current_passage_cefr() or "").strip().upper()
        p_rank = cls.CEFR_ORDER.get(effective_passage) if effective_passage in cls.CEFR_ORDER else None

        if p_rank is not None:
            ceiling_rank = cls._ceiling_rank(p_rank, "support")
            effective_base_rank = p_rank
        else:
            ceiling_rank = cls._ceiling_rank(t_rank, "support")
            effective_base_rank = t_rank

        is_paronym_peer = (
            len(t_clean) >= 5
            and not cls.are_same_word_family(t_clean, c_clean)
            and (
                cls._common_prefix_len(t_clean, c_clean) >= 4
                or cls._common_suffix_len(t_clean, c_clean) >= 4
            )
        )

        if not c_lvl_str:
            # Candidate is unlisted in CEFR database!
            # If target or passage is A1, A2, or B1, completely reject unlisted candidates (e.g. 'conceivableness')
            if effective_base_rank <= 3:
                return False
            if not in_pedlex:
                return False
            if not cls._is_ldoce_disabled():
                c_core, c_freq, c_awl, c_exs = cls._pedlex_accessibility_profile(c_clean, resolved=resolved)
                if effective_base_rank == 4:
                    return bool(c_core >= 1 or c_freq or c_awl)
                return bool(c_core >= 1 or c_freq or c_awl or (is_paronym_peer and c_exs >= 1))
            return True

        c_rank = cls.CEFR_ORDER.get(c_lvl_str, 4)

        # Distractor Ceiling Gate: a distractor may never sit above the ceiling
        # its target/passage band licenses (A1/A2 -> B1, B1 -> B2, B2 -> C1, C1+ -> C2).
        # Exception: Direct morphological negative antonyms (e.g. unpunctual from punctual, imperfect from perfect)
        # share the exact base lemma and are transparently understood by learners, exempting them from CEFR ceiling.
        _polar_duals = (
            ("on", "off"), ("off", "on"),
            ("in", "out"), ("out", "in"),
            ("in", "de"), ("de", "in"),
            ("up", "down"), ("down", "up"),
            ("over", "under"), ("under", "over"),
        )
        is_direct_negation = (
            any(
                c_clean.startswith(p) and c_clean[len(p):] == t_clean
                for p in ("un", "in", "im", "ir", "il", "non", "dis")
            )
            or any(
                t_clean.startswith(p1) and len(t_clean) - len(p1) >= 4 and c_clean == p2 + t_clean[len(p1):]
                for p1, p2 in _polar_duals
            )
        )
        if c_rank > ceiling_rank and not is_direct_negation:
            return False

        # Distractor Floor Gate: a distractor may not sit excessively below the target
        # floor_rank = max(1, effective_base_rank - 2)
        # Prevents high-level items (C1, C2) from being overwhelmed by trivial elementary distractors (A1, A2)
        # e.g., C2 target (rank 6) -> floor rank 4 (B2) (blocks A1, A2, B1 like 'accident' for 'proliferation')
        # e.g., C1 target (rank 5) -> floor rank 3 (B1) (blocks A1, A2)
        # e.g., B2 target (rank 4) -> floor rank 2 (A2) (blocks A1)
        # e.g., B1 target (rank 3) -> floor rank 1 (A1) (allows A1..B2)
        # e.g., A2 target (rank 2) -> floor rank 1 (A1) (allows A1..B1)
        # e.g., A1 target (rank 1) -> floor rank 1 (A1) (allows A1..B1)
        floor_base_rank = min(t_rank, p_rank) if p_rank is not None else t_rank
        floor_rank = max(1, floor_base_rank - 2)
        if c_rank < floor_rank and not is_direct_negation and not is_paronym_peer:
            return False

        # SLA & Psychometric Ceiling Gate for Foundational Levels (A1, A2, B1) and C2 Accessibility:
        # 1. Foundational Levels (effective_base_rank <= 3):
        #    A distractor must come from the foundational core vocabulary:
        #    (LDOCE 3000 defining lexicon: core_level >= 1 or non-empty freq_tags, or is_awl, or inflection of such).
        #    Rejects obscure/C1/C2 words lacking core vocabulary, everyday frequency, or AWL grounding.
        # 2. C2 Accessibility Gate (c_rank >= 6):
        #    Any C2 distractor candidate must be grounded in everyday frequency (freq_tags), AWL, or LDOCE core vocabulary.
        #    Rejects obscure, literary, or domain-bound C2 words (e.g. 'ascendant', 'supererogation') while
        #    preserving attested, high-utility C2 terms.
        if not is_direct_negation and not cls._is_ldoce_disabled():
            c_core, c_freq, c_awl, c_exs = cls._pedlex_accessibility_profile(c_clean, resolved=resolved)

            # Reject ungrounded obscure C2 distractors across all target levels (unless paronym peer)
            if c_rank >= 6 and not (c_core >= 1 or c_freq or c_awl or is_paronym_peer):
                return False

            if effective_base_rank == 1:
                # A1 foundational gate:
                # 1. Distractor must belong to LDOCE core defining lexicon (1000/2000/3000) or high-frequency
                if not (c_core >= 1 or c_freq):
                    return False
                # 2. Academic Word List (AWL) abstract terms strictly barred in A1 (except core high-frequency terms like 'task'/'equipment')
                if c_awl and not (c_freq and c_core >= 1):
                    return False
                # 3. B1+ distractors barred unless bearing high spoken/written frequency tags
                if c_rank >= 3 and not c_freq:
                    return False
            elif effective_base_rank == 2:
                # A2 foundational gate:
                if not (c_core >= 1 or c_freq):
                    return False
                if c_awl and not c_freq:
                    return False
                # +1 Band Frequency Lock: B1+ distractors in A2 must bear everyday spoken/written frequency tags
                # (blocks low-frequency cultural/domain words like 'choir'/'orchestra' lacking S1..S3/W1..W3).
                if c_rank > 2 and not c_freq:
                    return False
            elif effective_base_rank == 3:
                # B1 intermediate gate:
                # 1. Any candidate claiming to be A1 or A2 (c_rank <= 2) that lacks LDOCE defining core vocabulary (core_level >= 1),
                #    everyday spoken/written frequency tags, or AWL is treated as an ungrounded low-level artifact
                #    (e.g., 'transfix'/'transfixed' -> 'fix' [A2], 'pretext' -> 'text' [A2], 'impasse' -> 'pass' [A2])
                #    and must be barred from foundational B1 assessments.
                if c_rank <= 2 and not (c_core >= 1 or c_freq or c_awl):
                    return False
                # 2. If distractor sits above B1 (i.e. c_rank > 3, B2 ceiling), it must be grounded in
                #    everyday frequency, AWL, or LDOCE 1000/2000 core vocabulary (core_level >= 2).
                if c_rank > 3 and not (c_freq or c_awl or c_core >= 2):
                    return False
            elif effective_base_rank == 4:
                # B2 intermediate-upper gate:
                # Untagged PedLex entries (core=0, no freq_tags, not AWL) must have >= 2 authentic LDOCE examples
                # to block obscure/literary intruders (e.g. 'clamorous' exs=0, 'circuitous' exs=1).
                # Attested hyphenated peers targeting hyphenated compounds require >= 1 example.
                is_hyphen_peer = "-" in t_clean and "-" in c_clean
                if not (c_core >= 1 or c_freq or c_awl or is_paronym_peer):
                    if c_exs < (1 if is_hyphen_peer else 2):
                        return False
            elif effective_base_rank >= 5:
                # C1/C2 advanced gate:
                # Zero-example dead entries (exs=0 without core/freq/awl) are barred even at C1/C2.
                if not (c_core >= 1 or c_freq or c_awl or is_paronym_peer) and c_exs < 1:
                    return False

        return in_pedlex or is_acad or analyzer.is_word_in_database(resolved) or is_direct_negation

    @classmethod
    def is_bounded_antonym_cefr_compliant(
        cls,
        candidate: str,
        target_word: str,
        passage_level: Optional[str] = None,
    ) -> bool:
        """Bounded +1 CEFR exemption for authoritative dictionary antonyms in B2/C1 contexts.

        Permits an antonym 1 CEFR band above the B2/C1 context ceiling ONLY when it belongs
        to the LDOCE 3000 defining core (`core_level >= 1`), barring unstarred C2/GRE words
        (e.g. 'benignity', 'prepense', 'inveigle').
        """
        if cls.is_cefr_compliant_distractor(candidate, target_word, passage_level=passage_level):
            return True

        c_clean = (candidate or "").lower().strip()
        t_clean = (target_word or "").lower().strip()
        if not c_clean or c_clean == t_clean:
            return False
        if len(c_clean) > max(11, len(t_clean) + 4):
            return False
        for probe in cls._obscure_affix_forms(c_clean):
            if any(probe.endswith(bad) for bad in ("ableness", "lessness", "icalness", "fulness")):
                return False
        if c_clean in cls._REGISTER_BANNED_WORDS or c_clean in cls._ANCHOR_STOPWORDS:
            return False

        in_pedlex, is_acad, c_lvl_str, resolved = cls._lexicon_profile(c_clean)
        if not (in_pedlex or is_acad):
            return False

        t_lvl_str = cls._lexicon_profile(t_clean)[2] or "B2"
        effective_passage = (passage_level or cls.get_current_passage_cefr() or "").strip().upper()
        ctx_rank = (
            cls.CEFR_ORDER[effective_passage]
            if effective_passage in cls.CEFR_ORDER
            else cls.CEFR_ORDER.get(t_lvl_str, 4)
        )
        # Strictly B2 (4) or C1 (5) contexts only
        if ctx_rank not in (4, 5):
            return False

        c_rank = cls.CEFR_ORDER.get(c_lvl_str, 6)
        if c_rank > ctx_rank + 1:
            return False

        if not cls._is_ldoce_disabled():
            c_core, _, _, _ = cls._pedlex_accessibility_profile(c_clean, resolved=resolved)
            if c_core < 1:
                return False

        return True

    @classmethod
    def distractor_familiarity_key(
        cls,
        word: str,
        target_word: str = "",
        passage_level: Optional[str] = None,
    ) -> Tuple[int, int, int, int]:
        """Sort key (ascending = more familiar) prioritizing base-level, high-frequency, core-1000/2000 words."""
        w_clean = (word or "").strip().lower()
        t_clean = (target_word or "").strip().lower()
        _, _, c_lvl_str, _ = cls._lexicon_profile(w_clean)
        c_rank = cls.CEFR_ORDER.get(c_lvl_str or "", 4)

        t_lvl_str = cls._lexicon_profile(t_clean)[2] if t_clean else None
        t_rank = cls.CEFR_ORDER.get(t_lvl_str or "", 3)
        eff_p = (passage_level or cls.get_current_passage_cefr() or "").strip().upper()
        p_rank = cls.CEFR_ORDER.get(eff_p) if eff_p in cls.CEFR_ORDER else None
        base_rank = min(t_rank, p_rank) if p_rank is not None else t_rank

        entry = cls.get_ldoce_entry(w_clean) if not cls._is_ldoce_disabled() else None
        core_lvl = (entry.get("core_level") or 0) if entry else 0
        freq_tags = (entry.get("freq_tags") or []) if entry else []
        # Score S1/W1=3, S2/W2=2, S3/W3=1, none=0 (summed across spoken & written)
        freq_score = 0
        for tag in freq_tags:
            t_s = str(tag).upper()
            if t_s in ("S1", "W1"):
                freq_score += 3
            elif t_s in ("S2", "W2"):
                freq_score += 2
            elif t_s in ("S3", "W3"):
                freq_score += 1

        is_above_base = 1 if c_rank > base_rank else 0
        return (is_above_base, -freq_score, -core_lvl, c_rank)

    CEFR_CEILING_BY_LEVEL = {
        "A1": "B1", "A2": "B1", "B1": "B2", "B2": "C1", "C1": "C2", "C2": "C2",
    }
    CEFR_TEXT_CEILING_BY_LEVEL = {
        "A1": "B2", "A2": "B2", "B1": "C1", "B2": "C2", "C1": "C2", "C2": "C2",
    }

    @classmethod
    def cefr_ceiling(cls, passage_level: Optional[str], mode: str = "support") -> str:
        """
        the hardest CEFR band that vocabulary may carry in a task
        built on a passage rated `passage_level`.

        mode='support'  a distractor or option competing with the target: one band
                        above the passage (A1/A2 -> B1, B1 -> B2, B2 -> C1).
        mode='text'     a word inside a sentence the student reads (quiz stem,
                        quiz option, 'example_usage', 'imitation_example'):
                        A1/A2 -> B2, B1 -> C1, B2 and above -> unbounded.

        An unrecognised level is read as B1, the middle of the syllabus.
        """
        key = str(passage_level or "").strip().upper()
        table = cls.CEFR_TEXT_CEILING_BY_LEVEL if mode in ("text", "spoken") else cls.CEFR_CEILING_BY_LEVEL
        return table.get(key, table["B1"])

    @classmethod
    def _ceiling_rank(cls, passage_rank: int, mode: str = "support") -> int:
        """`cefr_ceiling` for callers that already hold a CEFR rank instead of a label."""
        level_by_rank = {rank: level for level, rank in cls.CEFR_ORDER.items()}
        return cls.CEFR_ORDER[cls.cefr_ceiling(level_by_rank.get(passage_rank, "B1"), mode)]

    @classmethod
    def over_ceiling_tokens(
        cls,
        text: str,
        passage_level: Optional[str],
        mode: str = "support",
        allow: Optional[Iterable[str]] = None,
        min_len: int = 4,
    ) -> List[Tuple[str, str]]:

        ceiling_rank = cls.CEFR_ORDER[cls.cefr_ceiling(passage_level, mode)]
        if ceiling_rank >= cls.CEFR_ORDER["C2"]:
            return []  # nothing on the scale is above C2 - skip the lookups entirely
        allowed = {str(w).strip().lower() for w in (allow or ()) if w}
        # A frequency list that was built by splitting on punctuation carries the
        # pieces of contractions as if they were words ('dont' C2, 'doesn' C2).
        # Tokenise so an apostrophe stays inside its word, then skip those words:
        # a contraction is grammar the student already has, not new vocabulary.
        word_re = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*")
        floor = max(1, int(min_len))
        found: Dict[str, str] = {}
        seen: Set[str] = set()
        doc = None

        def _get_doc():
            nonlocal doc
            if doc is None:
                try:
                    doc = cls.get_spacy()(text or "")
                except Exception:
                    return None
            return doc

        def _is_name_or_pos_ok(word: str) -> bool:
            """True when every occurrence of `word` in `text` is a PROPN or has contextual OALD POS/verb-lemma CEFR <= ceiling."""
            d = _get_doc()
            if d is None:
                return False
            matches = [tok for tok in d if tok.text.lower() == word]
            if not matches:
                return False
            _pos_map = {"VERB": "verb", "AUX": "verb", "NOUN": "noun", "ADJ": "adjective", "ADV": "adverb"}
            for tok in matches:
                if tok.pos_ == "PROPN":
                    # Sentence-initial capitalized common nouns (e.g. 'Arachnids') are often mis-tagged
                    # as PROPN by spaCy; do not exempt them when attested in PedLex and not a named entity.
                    if (tok.i == 0 or tok.is_sent_start) and tok.ent_type_ not in (
                        "PERSON", "GPE", "LOC", "ORG", "NORP", "FAC", "EVENT", "WORK_OF_ART", "PRODUCT"
                    ):
                        _lem_c = (
                            (cls.lemma_of(word) if hasattr(cls, "lemma_of") else "")
                            or (cls._surface_lemma(word) if hasattr(cls, "_surface_lemma") else "")
                            or word
                        )
                        _is_dict_word = bool(
                            hasattr(cls, "get_ldoce_entry")
                            and (cls.get_ldoce_entry(word) or (_lem_c != word and cls.get_ldoce_entry(_lem_c)))
                        )
                        if _is_dict_word:
                            return False
                    continue
                oald_pos = _pos_map.get(tok.pos_)
                if oald_pos == "verb" and tok.dep_ in ("amod", "acomp") and word.endswith(("ed", "ing")):
                    oald_pos = "adjective"
                if not oald_pos:
                    return False
                lem = tok.lemma_.lower() if tok.lemma_.isalpha() else word
                lookup_w = word if (oald_pos == "adjective" and word.endswith(("ed", "ing"))) else lem
                ctx_lvl = None
                if hasattr(cls, "get_oald_pos_cefr_info"):
                    info = cls.get_oald_pos_cefr_info(lookup_w, oald_pos)
                    if info is not None and info[0] in cls.CEFR_ORDER:
                        ctx_lvl = info[0]
                if ctx_lvl and cls.CEFR_ORDER.get(ctx_lvl, 0) <= ceiling_rank:
                    continue
                if oald_pos == "verb" and lem != word:
                    v_lvl = cls.get_word_cefr(lem)
                    if v_lvl and cls.CEFR_ORDER.get(v_lvl, 0) <= ceiling_rank:
                        continue
                return False
            return True

        for raw in word_re.findall(text or ""):
            token = raw.lower()
            if (
                len(token) < floor
                or token in allowed
                or token in cls._CEFR_FUNCTION_WORDS
                or token in cls._CEFR_NOISE_ABBREVS
                or token in seen
            ):
                continue
            seen.add(token)
            if any(mark in token for mark in ("'", "\u2019")):
                continue
            _in_pedlex, _in_awl, level, resolved = cls._lexicon_profile(token)
            if level and cls.CEFR_ORDER.get(level, 0) > ceiling_rank:
                # The graded list carries inflected spellings too ('rescheduled' C2).
                # When the word behind the surface form is one the passage or the
                # headword already licenses, the surface form is not new vocabulary.
                if resolved in allowed or cls._surface_lemma(token) in allowed:
                    continue
                if mode == "spoken":
                    _sp_ent = cls.get_ldoce_entry(token) or (cls.get_ldoce_entry(resolved) if resolved else None)
                    if isinstance(_sp_ent, dict):
                        _sp_tags = set(_sp_ent.get("freq_tags") or [])
                        _sp_opal = set(_sp_ent.get("opal") or [])
                        _sp_core = int(_sp_ent.get("core_level") or 0)
                        _lvl_tag = str(passage_level or "").strip().upper()
                        if (
                            (_sp_tags & {"S1", "S2"})
                            or ("S3" in _sp_tags and (_sp_core >= 3 or _lvl_tag not in ("A1", "A2")))
                            or ("S" in _sp_opal and _lvl_tag not in ("A1", "A2"))
                        ):
                            continue
                if _is_name_or_pos_ok(token):
                    continue
                found[token] = level
        return sorted(found.items(), key=lambda kv: (-cls.CEFR_ORDER.get(kv[1], 0), kv[0]))


@lru_cache(maxsize=16384)
def _cached_get_word_cefr(cls: Any, clean: str, pedlex_on: bool) -> Optional[str]:
    return cls._compute_word_cefr_uncached(clean)


@lru_cache(maxsize=16384)
def _cached_lexicon_profile(
    cls: Any, f: str, pedlex_on: bool
) -> Tuple[bool, bool, Optional[str], str]:
    return cls._compute_lexicon_profile_uncached(f)

