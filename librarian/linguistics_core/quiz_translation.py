"""
Translation micro-task blueprints, minimal pairs, and lexical/syntactic traps.
"""

import datetime
import hashlib
import json
import os
import re
import sqlite3
import threading
import zlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union


# -----------------------------------------------------------------------------
# High-Yield L1 False Collocation & Delexical Calque Catalog (Chinese -> English)
# Grounded in Contrastive SLA Error Taxonomies & PedLex Collocations
# -----------------------------------------------------------------------------
L1_FALSE_COLLOCATION_CATALOG: Dict[str, Dict[str, Any]] = {
    "within": {
        "correct_frame": "within [time limit]",
        "wrong_frame": "*during / inside [time limit]*",
        "pedagogical_note": "In English, use 'within' to denote a time limit (e.g. 'within 24 hours'); avoid Chinglish calques '*during / inside*' for Chinese '在……之内'.",
        "model_example": "We should have the test results back within 24 hours.",
        "zh_cue": "在……之内 / 在……内",
        "valid_sense_keywords": ["time", "period", "pass", "hour", "day", "duration", "limit"],
        "cefr_levels": ["A1", "A2", "B1"],
    },
    "knowledge": {
        "correct_frame": "acquire / gain knowledge",
        "wrong_frame": "*learn knowledge*",
        "pedagogical_note": "In English, 'knowledge' collocates with 'acquire' or 'gain', never '*learn knowledge*' (a direct calque of Chinese '学知识').",
        "model_example": "Interdisciplinary collaboration helps young scholars acquire broader specialized knowledge.",
        "zh_cue": "学/汲取知识",
    },
    "acquire": {
        "correct_frame": "acquire knowledge",
        "wrong_frame": "*learn knowledge*",
        "pedagogical_note": "Pair 'acquire' with abstract nouns like 'knowledge' or 'skills'; avoid literal L1 translation '*learn knowledge*'.",
        "model_example": "Young researchers must acquire specialized knowledge through empirical practice.",
        "zh_cue": "汲取/学到知识",
    },
    "suggestion": {
        "correct_frame": "make a suggestion",
        "wrong_frame": "*raise / propose suggestions*",
        "pedagogical_note": "English conventionally uses the delexical verb 'make a suggestion'; '*raise suggestions*' is an unidiomatic literal transfer of Chinese '提建议'.",
        "model_example": "During the review meeting, the consultant made several viable suggestions regarding cost reduction.",
        "zh_cue": "提建议",
    },
    "effort": {
        "correct_frame": "make an effort",
        "wrong_frame": "*pay effort / take effort*",
        "pedagogical_note": "In English, one 'makes an effort'; '*pay effort*' is an unidiomatic literal transfer of Chinese '付出努力'.",
        "model_example": "Both departments made a concerted effort to meet the project deadline.",
        "zh_cue": "做出/付出努力",
    },
    "role": {
        "correct_frame": "play a role in",
        "wrong_frame": "*act a role in / take a role in*",
        "pedagogical_note": "Use 'play a role in' (or 'play a part in'); '*act a role*' is an unidiomatic calque of Chinese '扮演/起角色作用'.",
        "model_example": "Early childhood education plays a crucial role in cognitive development.",
        "zh_cue": "起……作用 / 扮演……角色",
    },
    "measure": {
        "correct_frame": "take measures to",
        "wrong_frame": "*adopt measures / make measures*",
        "pedagogical_note": "English conventionally uses 'take measures'; '*adopt measures*' or '*make measures*' is an unidiomatic transfer of Chinese '采取措施'.",
        "model_example": "The municipal authority took decisive measures to curb traffic congestion.",
        "zh_cue": "采取措施",
    },
    "progress": {
        "correct_frame": "make progress",
        "wrong_frame": "*get progress / gain progress*",
        "pedagogical_note": "'Progress' is uncountable and pairs with 'make' ('make significant progress'); avoid '*get / gain progress*' (transfer of Chinese '取得进步').",
        "model_example": "The research team has made substantial progress in renewable battery storage.",
        "zh_cue": "取得进步",
    },
    "contribution": {
        "correct_frame": "make a contribution to",
        "wrong_frame": "*do a contribution to / give a contribution to*",
        "pedagogical_note": "Use the delexical verb 'make a contribution'; '*do / give a contribution*' is an unidiomatic calque of Chinese '做贡献'.",
        "model_example": "Pioneering scientists made an enduring contribution to theoretical physics.",
        "zh_cue": "做贡献",
    },
    "damage": {
        "correct_frame": "cause / do damage to",
        "wrong_frame": "*make damage to*",
        "pedagogical_note": "In English, one 'causes damage' or 'does damage to'; '*make damage*' is an unidiomatic transfer of Chinese '造成/制造破坏'.",
        "model_example": "Severe coastal storms caused extensive damage to public infrastructure.",
        "zh_cue": "造成破坏/损害",
    },
    "decision": {
        "correct_frame": "make a decision",
        "wrong_frame": "*do a decision*",
        "pedagogical_note": "English uses 'make a decision'; '*do a decision*' is a literal transfer of Chinese '做决定'.",
        "model_example": "The executive committee made a prudent decision after reviewing the quarterly audit.",
        "zh_cue": "做决定",
    },
    "mistake": {
        "correct_frame": "make a mistake",
        "wrong_frame": "*do a mistake / commit a mistake*",
        "pedagogical_note": "Pair 'mistake' with 'make' ('make a careless mistake'); avoid '*do a mistake*'.",
        "model_example": "Even experienced translators can make a subtle mistake in register.",
        "zh_cue": "犯错误",
    },
    "price": {
        "correct_frame": "high / low price",
        "wrong_frame": "*expensive / cheap price*",
        "pedagogical_note": "In English, goods are 'expensive/cheap', but prices are 'high/low'; '*expensive price*' is a direct calque of Chinese '价格贵'.",
        "model_example": "Commodity goods remained at a relatively high price throughout the winter quarter.",
        "zh_cue": "价格高/昂贵",
    },
    "traffic": {
        "correct_frame": "heavy / light traffic",
        "wrong_frame": "*big / crowded / many traffic*",
        "pedagogical_note": "Traffic volume is described as 'heavy' or 'light'; '*big / crowded traffic*' is an unidiomatic calque of Chinese '交通大/拥挤'.",
        "model_example": "Urban commuters encountered exceptionally heavy traffic during morning rush hour.",
        "zh_cue": "交通拥堵/车流量大",
    },
    "attention": {
        "correct_frame": "pay attention to",
        "wrong_frame": "*give attention to / take attention to*",
        "pedagogical_note": "English idiom requires 'pay attention to'; avoid '*give / take attention to*' (transfer of Chinese '给予注意').",
        "model_example": "Engineers must pay close attention to structural tolerances under thermal stress.",
        "zh_cue": "注意/予以关注",
    },
    "importance": {
        "correct_frame": "attach importance to",
        "wrong_frame": "*pay importance to / give importance to*",
        "pedagogical_note": "Use 'attach importance to' (or 'place importance on'); '*pay importance*' is an unidiomatic transfer of Chinese '给予/重视'.",
        "model_example": "Leading universities attach great importance to interdisciplinary research ethics.",
        "zh_cue": "重视/予以高度重视",
    },
    "research": {
        "correct_frame": "conduct / carry out research",
        "wrong_frame": "*make research / do research*",
        "pedagogical_note": "In formal English, one 'conducts' or 'carries out research'; avoid informal or unidiomatic '*make research*'.",
        "model_example": "Independent laboratories conducted extensive research on the environmental impact.",
        "zh_cue": "开展/进行研究",
    },
    "habit": {
        "correct_frame": "develop / form a habit",
        "wrong_frame": "*keep a habit / raise a habit*",
        "pedagogical_note": "In English, one 'develops' or 'forms' a habit; '*raise a habit*' is a calque of Chinese '养成习惯'.",
        "model_example": "Early reading programs help children develop a lifelong reading habit.",
        "zh_cue": "养成习惯",
    },
    "problem": {
        "correct_frame": "solve / address a problem",
        "wrong_frame": "*resolve a question / answer a problem*",
        "pedagogical_note": "Pair 'solve / address' with 'problem', and 'answer' with 'question'; avoid confusing 'problem' and 'question'.",
        "model_example": "Multilateral diplomacy helped address the cross-border environmental problem.",
        "zh_cue": "解决问题",
    },
}


class QuizTranslationMixin:
    # =========================================================================
    # SYMBOLIC TRANSLATION MICRO-TASK BLUEPRINTS (translation_quiz)
    # =========================================================================

    @classmethod
    def _classify_vocab_register(cls, word: str, pos: str = "", definition: str = "") -> str:
        """
        Deterministically classifies a vocabulary item's pragmatic register into
        'formal', 'informal', or 'neutral' using PedLex register_tags, definition labels,
        phrasal verb morphology, and CEFR/Latinate profile.
        """
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip().lower()
        w_clean = re.sub(r"\s+", " ", w_clean)
        def_low = str(definition or "").lower()
        pos_low = str(pos or "").lower()

        # 1. Explicit bracketed register tags in definition
        if any(t in def_low for t in ("[spoken]", "[informal]", "[slang]", "[colloquial]", "spoken,", "informal]")):
            return "informal"
        if any(t in def_low for t in ("[formal]", "[written]", "[technical]", "[literary]", "[law]", "[medical]")):
            return "formal"

        # 2. PedLex entry & sense register_tags lookup
        entry = cls.get_ldoce_entry(w_clean) or (cls.get_ldoce_entry(w_clean.split()[0]) if " " in w_clean else None)
        if isinstance(entry, dict):
            senses = entry.get("senses") or []
            matched_sense = None
            if def_low:
                norm_target = re.sub(r"[^a-z0-9 ]", "", def_low).strip()
                for s in senses:
                    s_def = re.sub(r"[^a-z0-9 ]", "", str(s.get("definition") or "").lower()).strip()
                    if norm_target and s_def and (norm_target in s_def or s_def in norm_target):
                        matched_sense = s
                        break
            target_senses = [matched_sense] if matched_sense else senses[:2]
            for s in target_senses:
                if not isinstance(s, dict):
                    continue
                reg_tags = [str(r).lower() for r in (s.get("register_tags") or [])]
                dom_tags = [str(d).lower() for d in (s.get("domain_tags") or [])]
                s_def_txt = str(s.get("definition") or "").lower()
                if any(r in reg_tags for r in ("spoken", "informal", "slang", "colloquial", "everyday")) or "[spoken]" in s_def_txt or "[informal]" in s_def_txt:
                    return "informal"
                if any(r in reg_tags for r in ("formal", "written", "technical", "literary", "academic")) or any(d in dom_tags for d in ("law", "science", "medicine", "economics")) or "[formal]" in s_def_txt:
                    return "formal"

        # 3. Multi-word phrasal verbs with conversational particles default to informal
        conversational_particles = {"up", "out", "off", "down", "around", "away", "back", "over", "along", "in", "through"}
        tokens = w_clean.split()
        if pos_low == "phrasal verb" or (len(tokens) == 2 and tokens[1] in conversational_particles):
            # Exclude formal prepositional verbs like "originate in", "comply with", "consist of", "result in"
            formal_prep_verbs = {"originate", "comply", "consist", "culminate", "pertain", "adhere", "concur", "abstain", "deviate", "reside", "prevail"}
            if tokens[0] not in formal_prep_verbs:
                return "informal"

        # 4. Formal academic / Latinate headwords
        formal_academic_roots = {
            "originate", "regulatory", "comply", "subsequent", "consequently", "notwithstanding",
            "constitute", "implement", "predominant", "facilitate", "mandate", "jurisdiction",
            "stipulate", "commence", "endeavor", "ascertain", "proliferate", "mitigate",
            "exacerbate", "unprecedented", "indispensable", "autonomous", "empirical", "paradigm",
        }
        if w_clean in formal_academic_roots:
            return "formal"

        if " " not in w_clean and len(w_clean) >= 8:
            cefr_lvl = cls.get_word_cefr(w_clean)
            if cefr_lvl in ("C1", "C2") and w_clean.endswith(("ate", "ory", "tion", "ive", "ity", "ence", "ance", "ous")):
                return "formal"

        return "neutral"

    @classmethod
    def _classify_grammar_register(cls, name: str, formula: str = "", pedagogical_function: str = "") -> str:
        """
        Deterministically classifies a grammar pattern's stylistic register into
        'formal', 'informal', or 'neutral'.
        """
        combined = f"{name or ''} {formula or ''} {pedagogical_function or ''}".lower()

        # Check informal / conversational markers first
        if any(k in combined for k in (
            "[spoken]", "[informal]", "conversational", "spoken", "informal",
            "question tag", "ellipsis", "get-passive", "everyday coordination",
            "simple coordination", "colloquial", "casual"
        )):
            return "informal"

        # Check formal / elevated academic syntax
        if any(k in combined for k in (
            "inversion", "not only", "seldom", "rarely", "never ", "little + aux",
            "only when", "only by", "only after", "participial", "participle",
            "adjunct", "having +", "v-ing,", "v-ed,", "shell noun", "appositive",
            "cleft", "nominalization", "extraposition", "preposition + which",
            "preposition + whom", "formal", "academic", "elevated"
        )):
            return "formal"

        return "neutral"

    @staticmethod
    def _distill_common_error_note(note: str, max_len: int = 360) -> str:
        """Strip usage-box essays and quoted example sentences while preserving rule contrast."""
        if not note:
            return ""
        text = re.split(
            r"(?:^|\s+)(?:[A-Z]{2,}(?:\s*[·/]\s*[A-Z]{2,}){1,}|Choosing the right word:|Using numbers\b|Avoiding sexism\b|Note also:)",
            note,
            maxsplit=1,
        )[0].strip()
        text = re.sub(r"(?<!\w)'(?:[^']|(?<=\w)'(?=\w)){10,}[.!?]'(?!\w)", "", text)
        text = re.sub(r"‘(?:[^’]|(?<=\w)’(?=\w)){10,}[.!?]’", "", text)
        text = re.sub(r"\s*:\s*(?=[.,;]|$)", "", text)
        text = re.sub(r"\s*,\s*(?=[.,;]|$)", "", text)
        text = re.sub(r"\s*:\s*(?=[A-Z])", ". ", text)
        text = re.sub(r"\bSee\s+(?:also\s+)?(?:note\s+at\s+)?[^.;]*⇨.*$", "", text, flags=re.I)
        text = re.sub(r"\bCompare\s*[:.]?\s*$", "", text)
        text = re.sub(r"\s+", " ", text).strip(" .;,:")
        if len(text) > max_len:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
            kept: list[str] = []
            total = 0
            for s in sents:
                add = len(s) + (1 if kept else 0)
                if total + add <= max_len:
                    kept.append(s)
                    total += add
                elif not kept:
                    pref = next((x for x in sents if re.search(r"\b(?:use|without|not|instead|avoid)\b", x, re.I)), s)
                    kept.append(pref[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "..." if len(pref) > max_len else pref)
                    break
                else:
                    break
            text = " ".join(kept)
        return text

    @staticmethod
    def _format_diff_pair(diff_pair: str) -> tuple[str, str]:
        """Convert `wrong -> right` diff_pair into clear (label_tag, corruption_action)."""
        raw = str(diff_pair or "").strip()
        if not raw or "->" not in raw:
            return ("", "")
        labels: list[str] = []
        actions: list[str] = []
        for clause in raw.split(";"):
            clause = clause.strip()
            if "->" not in clause:
                continue
            wrong, right = (p.strip() for p in clause.split("->", 1))
            if wrong == "∅" and right:
                labels.append(f"missing `{right}`")
                actions.append(f"omitting `{right}`")
            elif right == "∅" and wrong:
                labels.append(f"erroneous extra `{wrong}`")
                actions.append(f"adding erroneous `{wrong}`")
            elif wrong and right:
                labels.append(f"use `{right}`, NOT `{wrong}`")
                actions.append(f"replacing `{right}` with erroneous `{wrong}` (keeping tense/inflection grammatical for the clause)")
        return ("; ".join(labels), "; ".join(actions))

    @classmethod
    def _resolve_translation_lexical_trap(
        cls,
        word: str,
        pos: str = "",
        definition: str = "",
        quote: str = "",
        example_usage: str = "",
        cefr_level: str = "B2",
    ) -> Dict[str, Any]:
        """
        Resolves the target keyword's Required Lexical Frame, Model Example, and
        optional single-point Lexical Error Trap from `pedlex_error_traps` (with
        deterministic symbolic fallback when pedlex.db is absent or unindexed).
        Enforces strict POS, `sense_idx`, and CEFR isolation.
        """
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip()
        w_clean = re.sub(r"\s+", " ", w_clean)
        def_str = str(definition or "").strip()
        pos_str = str(pos or "").strip()

        # 1. Query atomic pattern bundle for canonical pattern & authentic example
        locked_sense = None
        s_idx: Optional[int] = None
        entry = cls.get_ldoce_entry(w_clean)
        if entry and entry.get("senses"):
            s_idx = cls._lock_sense(
                entry,
                definition=def_str,
                quote=quote,
                target_pos=pos_str or None,
            )
            if s_idx is not None and 0 <= s_idx < len(entry["senses"]):
                locked_sense = entry["senses"][s_idx]

        atomic_bundle = (
            cls.pick_atomic_pattern_bundle(locked_sense, w_clean, quote=quote)
            if locked_sense
            else None
        )
        bundle_pat = str((atomic_bundle.get("pattern") if isinstance(atomic_bundle, dict) else "") or "").strip()
        bundle_ex = str((atomic_bundle.get("example") if isinstance(atomic_bundle, dict) else "") or "").strip()
        if bundle_pat:
            bundle_pat = re.sub(r"\s+\betc\.?(?:\s+.*)?$", "", bundle_pat).strip()

        if not bundle_pat and isinstance(locked_sense, dict):
            sense_pats = [
                re.sub(r"\s+\betc\.?(?:\s+.*)?$", "", str(p)).strip()
                for p in (locked_sense.get("patterns") or [])
                if str(p).strip()
            ]
            if sense_pats:
                q_low = f"{quote} {example_usage}".lower()
                matched_pats = [p for p in sense_pats if p.lower() in q_low]
                bundle_pat = matched_pats[0] if matched_pats else sense_pats[0]

        # Filter out conversational speech-act formulas, personal deictic phrases,
        # or noisy proper-noun exemplar strings so narrative sentences are clean.
        _dialogic_deictic_re = re.compile(
            r"\b(?:thanks|thank\s+you|hello|hi|sorry|please|excuse\s+me|pardon|your|my|our|you're|i'm|i\s+am|don't\s+worry|having\s+us)\b",
            re.IGNORECASE,
        )
        if bundle_pat and (
            _dialogic_deictic_re.search(bundle_pat)
            or "/" in bundle_pat and any(c.isupper() for c in bundle_pat)
            or len(bundle_pat.split()) > 5
        ):
            bundle_pat = ""

        # Dynamically harvest authentic model examples anchored to the locked sense & passage
        first_tok = w_clean.split()[0].lower() if w_clean.split() else w_clean.lower()
        w_stem = first_tok[: max(3, min(len(first_tok), 5))]
        candidate_examples: List[str] = []
        if quote and w_stem in quote.lower() and not _dialogic_deictic_re.search(quote):
            candidate_examples.append(quote.strip())
        if example_usage and w_stem in example_usage.lower() and not _dialogic_deictic_re.search(example_usage):
            candidate_examples.append(example_usage.strip())
        if bundle_ex and w_stem in bundle_ex.lower() and not _dialogic_deictic_re.search(bundle_ex):
            candidate_examples.append(bundle_ex.strip())
        if isinstance(locked_sense, dict):
            for ex in (locked_sense.get("examples") or []):
                ex_s = str(ex).strip()
                if ex_s and w_stem in ex_s.lower() and not _dialogic_deictic_re.search(ex_s):
                    candidate_examples.append(ex_s)

        model_example = candidate_examples[0] if candidate_examples else ""

        # For nouns, do not force a bare generic genitive 'Noun + of' frame (e.g. 'emblem of', 'population of')
        # as Required Lexical Frame, since standalone modified nouns ('its official emblem', 'the growing population')
        # would otherwise force the LLM to invent tautological 'of + NP' tails ('population of residents').
        _generic_noun_of_re = re.compile(
            rf"^{re.escape(w_clean)}\s+of$",
            re.IGNORECASE,
        )
        if pos_str.lower() in ("noun", "n") and bundle_pat and _generic_noun_of_re.match(bundle_pat.strip()):
            bundle_pat = ""

        if not bundle_pat:
            ctx_sample = f"{model_example} {quote} {definition}"
            if pos_str.lower() == "noun" and re.search(rf"\bthe\s+{re.escape(w_clean)}\s+of\b", ctx_sample, re.IGNORECASE):
                bundle_pat = f"the {w_clean} of [sth]"
            elif pos_str.lower() == "verb":
                m_vp = re.search(rf"\b{re.escape(w_clean)}(?:s|ed|ing|med|ming)?\s+(into|in|on|to|with|from|for|of)\b", ctx_sample, re.IGNORECASE)
                if m_vp:
                    bundle_pat = f"{w_clean} {m_vp.group(1).lower()} [sth]"
        required_frame = bundle_pat or w_clean

        # 1.5 Check L1 False Collocation Catalog (direct SLA contrastive catalog)
        best_trap: Optional[Dict[str, Any]] = None
        w_low = w_clean.lower()
        cat_key = None
        if w_low in L1_FALSE_COLLOCATION_CATALOG:
            cat_key = w_low
        else:
            for tok in w_low.split():
                if tok in L1_FALSE_COLLOCATION_CATALOG:
                    cat_key = tok
                    break

        if cat_key:
            cat_entry = L1_FALSE_COLLOCATION_CATALOG[cat_key]
            allowed_cefr = cat_entry.get("cefr_levels")
            allowed_kw = cat_entry.get("valid_sense_keywords")
            sense_def_low = (def_str or (locked_sense.get("definition") if isinstance(locked_sense, dict) else "") or "").lower()
            cefr_ok = not allowed_cefr or cefr_level.upper() in [c.upper() for c in allowed_cefr]
            sense_ok = not allowed_kw or any(kw in sense_def_low for kw in allowed_kw)

            if cefr_ok and sense_ok:
                best_trap = {
                    "trap_type": "L1_COLLOC_FALSE_FRIEND",
                    "correct_frame": cat_entry["correct_frame"],
                    "wrong_frame": cat_entry["wrong_frame"],
                    "pedagogical_note": cat_entry["pedagogical_note"],
                    "model_example": model_example or cat_entry.get("model_example", ""),
                    "zh_cue": cat_entry.get("zh_cue", ""),
                }
                required_frame = cat_entry["correct_frame"]
                if not model_example or not re.search(r"[a-z]", model_example):
                    model_example = cat_entry.get("model_example", "")

        # 2. Query pedlex_error_traps with strict POS and sense_idx isolation
        # Focus strictly on high-diagnostic collocation, dependent preposition, and authentic usage traps
        # (Exclude morphological trivia like uncountable noun pluralization '*packagings*' which degrade translation into spelling checks)
        if not best_trap:
            traps = cls.get_word_error_traps(w_clean, pos=pos_str or None, sense_idx=s_idx)
            if traps:
                priority_order = {
                    "GRAM_BOX_DONTSAY": 0,
                    "GRAMBOX_BADEXA": 0,
                    "GRAMBOX_RULE_TRAP": 1,
                    "COMMON_ERROR_CORPUS": 1,
                    "PREP_COLLOC_TRAP": 2,
                    "SYNTAX_COMP_TRAP": 3,
                    "LEXICAL_VALENCY_FRAME": 4,
                }
                def _is_invalid_prep_or_dialogic_trap(t_obj: Dict[str, Any]) -> bool:
                    t_type = str(t_obj.get("trap_type") or "")
                    _is_authentic_sentence_trap = t_type in (
                        "GRAM_BOX_DONTSAY",
                        "GRAMBOX_BADEXA",
                        "GRAMBOX_RULE_TRAP",
                        "COMMON_ERROR_CORPUS",
                    )
                    if _is_authentic_sentence_trap and "translation_ready" in t_obj:
                        return not bool(t_obj.get("translation_ready"))

                    cf = str(t_obj.get("correct_frame") or "").strip()
                    cf_low = cf.lower()
                    wf_low = str(t_obj.get("wrong_frame") or "").strip().lower()
                    ge_low = str(t_obj.get("good_example") or "").strip().lower()
                    if not _is_authentic_sentence_trap:
                        if _dialogic_deictic_re.search(cf) or _dialogic_deictic_re.search(wf_low) or _dialogic_deictic_re.search(ge_low):
                            return True
                    if "?" in ge_low or "?" in wf_low:
                        return True
                    if "wrong preposition/complement" in wf_low or len(cf.split()) > 6:
                        return True
                    if not _is_authentic_sentence_trap and (
                        len(wf_low.split()) > 6 or any(p in wf_low for p in (".", "!", "?", ";"))
                    ):
                        return True
                    if t_type == "COMMON_ERROR_CORPUS":
                        good_ex = str(t_obj.get("good_example") or "").lower()
                        if w_clean not in good_ex:
                            return True
                    if t_type != "PREP_COLLOC_TRAP":
                        return False
                    # Reject PREP_COLLOC_TRAP whose bound preposition contradicts the locked required_frame
                    # (e.g., targeting 'convert something into something' must never pair with 'convert from something').
                    if required_frame and required_frame.lower() != w_clean.lower():
                        _bound_preps = {
                            "into", "from", "to", "with", "on", "in", "for", "of",
                            "at", "about", "by", "as", "against", "over", "through",
                            "upon", "between", "under",
                        }
                        req_preps = set(re.findall(r"\b[a-z]+\b", required_frame.lower())) & _bound_preps
                        cf_preps = set(re.findall(r"\b[a-z]+\b", cf_low)) & _bound_preps
                        if req_preps and cf_preps and not (req_preps & cf_preps):
                            return True
                    # Reject generic nominal 'Noun + of' preposition traps (e.g. 'emblem of' vs '*emblem from*',
                    # 'population of' vs '*population from*'), which force artificial tautologies on standalone nouns.
                    if pos_str.lower() in ("noun", "n") and _generic_noun_of_re.match(cf):
                        return True
                    if not re.search(r"\bto\b", cf_low):
                        return False
                    # If 'to' is at the end of the frame (e.g. 'Is it possible to', 'able to') or followed by a bare verb ('to do', 'to be'),
                    # it is an infinitive marker rather than a preposition governing a noun phrase.
                    if re.search(r"\bto\s*$", cf_low) or re.search(r"\bto\s+(?:do|be|have|get|make|take|go|see|find|say|know)\b", cf_low):
                        return True
                    if ("for/with" in wf_low or "for" in wf_low) and pos_str.lower() in ("adjective", "adj") and not re.search(r"\bto\s+(?:somebody|something|sb|sth|\[)", cf_low):
                        return True
                    return False

                valid_traps = [
                    t for t in traps
                    if str(t.get("trap_type") or "") in priority_order and not _is_invalid_prep_or_dialogic_trap(t)
                ]
                if valid_traps:
                    sorted_traps = sorted(
                        valid_traps,
                        key=lambda t: priority_order.get(str(t.get("trap_type") or ""), 99)
                    )
                    best_trap = dict(sorted_traps[0])
                    c_f = str(best_trap.get("correct_frame") or "").strip()
                    t_type_sel = str(best_trap.get("trap_type") or "")
                    if (
                        t_type_sel in ("GRAM_BOX_DONTSAY", "GRAMBOX_BADEXA", "GRAMBOX_RULE_TRAP", "COMMON_ERROR_CORPUS")
                        and required_frame != w_clean
                    ):
                        good_ex_low = str(best_trap.get("good_example") or "").lower()
                        req_low = required_frame.lower()
                        if req_low not in good_ex_low and req_low not in c_f.lower():
                            required_frame = w_clean
                    if (
                        c_f
                        and required_frame == w_clean
                        and t_type_sel in ("PREP_COLLOC_TRAP", "SYNTAX_COMP_TRAP")
                        and "[" not in c_f
                        and not c_f.endswith((".", "!", "?"))
                        and not _dialogic_deictic_re.search(c_f)
                        and not (pos_str.lower() in ("noun", "n") and _generic_noun_of_re.match(c_f))
                        and len(c_f.split()) <= 6
                    ):
                        required_frame = c_f
                    trap_mod_ex = str(best_trap.get("model_example") or "").strip()
                    if t_type_sel == "COMMON_ERROR_CORPUS" and best_trap.get("good_example"):
                        model_example = ""
                    elif trap_mod_ex and not model_example and not _dialogic_deictic_re.search(trap_mod_ex):
                        model_example = trap_mod_ex

        # 3. Deterministic fallback for common bound-preposition collocation frames
        # Only use pre-compiled high-certainty bound prepositions (e.g. rely on, depend on);
        # NEVER mechanically synthesize fake preposition distractors for arbitrary words!
        if not best_trap:
            prep_fallbacks = {
                "comply": ("comply with [rule/law]", "*comply to / comply by*", "All companies must comply with the new safety regulations."),
                "depend": ("depend on [sb/sth]", "*depend of / depend from*", "Our success depends on everyone's cooperation."),
                "rely": ("rely on [sb/sth]", "*rely in / rely at*", "Many rural communities rely on public transport."),
                "consist": ("consist of [parts]", "*be consisted of / consist in*", "The committee consists of ten senior members."),
                "result": ("result in [outcome]", "*result to*", "The policy change resulted in a sharp drop in emissions."),
                "contribute": ("contribute to [sth/V-ing]", "*contribute for*", "Regular exercise contributes to better mental health."),
                "adapt": ("adapt to [new situation]", "*adapt with*", "Species must adapt to changing environments."),
                "participate": ("participate in [activity]", "*participate on / participate to*", "Students are encouraged to participate in seminar discussions."),
                "succeed": ("succeed in [sth/V-ing]", "*succeed to do*", "She succeeded in persuading the board."),
                "insist": ("insist on [sth/V-ing]", "*insist to do*", "He insisted on paying for the meal."),
            }
            w_low = w_clean.lower()
            if w_low in prep_fallbacks:
                c_frame, w_frame, mod_ex = prep_fallbacks[w_low]
                if required_frame == w_clean or required_frame.startswith(f"{w_low} "):
                    required_frame = c_frame
                if not model_example:
                    model_example = mod_ex
                best_trap = {
                    "trap_type": "PREP_COLLOC_TRAP",
                    "correct_frame": c_frame,
                    "wrong_frame": w_frame,
                    "pedagogical_note": f"Use the collocation '{c_frame}', not {w_frame}.",
                }

        # Format human-readable lexical flaw label and corruption instruction
        lex_flaw_label = ""
        lex_corruption_step = ""
        if best_trap:
            t_type = str(best_trap.get("trap_type") or "")
            c_frame = str(best_trap.get("correct_frame") or required_frame).strip()
            w_frame = str(best_trap.get("wrong_frame") or "").strip()
            dont_say = str(best_trap.get("dont_say") or best_trap.get("bad_example") or "").strip()
            if t_type == "L1_COLLOC_FALSE_FRIEND":
                lex_flaw_label = f"L1 False Collocation / Calque Trap (`{c_frame}` vs `{w_frame}`)"
                lex_corruption_step = f"using the literal L1 calque `{w_frame}` instead of `{c_frame}`"
            elif t_type == "PREP_COLLOC_TRAP":
                lex_flaw_label = f"Lexical Valency / Preposition Trap (`{c_frame}` vs `{w_frame}`)"
                lex_corruption_step = f"substituting the wrong preposition `{w_frame}` instead of `{c_frame}`"
            elif t_type == "SYNTAX_COMP_TRAP":
                lex_flaw_label = f"Subcategorization Complement Trap (`{c_frame}` vs `{w_frame}`)"
                lex_corruption_step = f"replacing the required complement frame `{c_frame}` with `{w_frame}`"
            elif t_type in ("GRAM_BOX_DONTSAY", "GRAMBOX_BADEXA", "GRAMBOX_RULE_TRAP", "COMMON_ERROR_CORPUS"):
                _forb = str(best_trap.get("forbidden_frame") or "").strip()
                if _forb.lower() in ("learner_error", "common_error", "none", "n/a"):
                    _forb = ""
                _rnote = str(best_trap.get("rule_note") or "").strip()
                _diff_p = str(best_trap.get("diff_pair") or "").strip()
                diff_label, diff_corrupt = cls._format_diff_pair(_diff_p)
                if diff_label:
                    contrast_tag = f" ({diff_label})"
                elif dont_say:
                    contrast_tag = f" (Do NOT say: {dont_say})"
                else:
                    contrast_tag = f" (`{w_frame}`)"
                source_tag = "[LDOCE Common Error] " if t_type == "COMMON_ERROR_CORPUS" else "[LDOCE Grammar Warning] "
                lex_flaw_label = f"{source_tag}Usage Trap on `{w_clean}`{contrast_tag}"
                good_ex = str(best_trap.get("good_example") or c_frame).strip()
                bad_ex = str(w_frame or dont_say).strip()
                pair_ex = f" (e.g. Flawed: `{bad_ex}` vs Idiomatic: `{good_ex}`)" if bad_ex and good_ex else ""
                if diff_corrupt:
                    lex_corruption_step = f"{diff_corrupt}{pair_ex}"
                elif _forb:
                    lex_corruption_step = f"using the forbidden `{_forb}` pattern on `{w_clean}`{pair_ex}"
                else:
                    lex_corruption_step = f"introducing the learner error `{bad_ex}` instead of `{good_ex}`"
                if _rnote:
                    _compact = cls._distill_common_error_note(_rnote)
                    if _compact and _compact not in lex_flaw_label:
                        lex_flaw_label += f" — {_compact}"
            elif t_type == "LEXICAL_VALENCY_FRAME":
                lex_flaw_label = f"Lexical Valency / Subcategorization Frame Trap (`{c_frame}` vs `{w_frame}`)"
                lex_corruption_step = f"violating the required valency frame `{c_frame}` by using `{w_frame}`"

        return {
            "required_frame": required_frame,
            "model_example": model_example,
            "trap": best_trap,
            "flaw_label": lex_flaw_label,
            "corruption_step": lex_corruption_step,
            "zh_cue": best_trap.get("zh_cue", "") if best_trap else "",
        }

    @classmethod
    def _is_punctuation_only_mistake(cls, mistakes: str) -> bool:
        """Return True if a grammar item's common_mistakes describes only a punctuation/style choice."""
        text = str(mistakes or "").strip().lower()
        if not text:
            return False
        has_punct = bool(re.search(r"\b(comma|commas|dash|dashes|em-?dash|emdash|semicolon|colon|punctuation)\b", text))
        has_punct_pattern = bool(
            re.search(r"(instead of|punctuation confusion|omitting the comma|using commas|rather than dashes|replacing .* with .*comma)", text)
        )
        if not (has_punct and has_punct_pattern):
            return False
        has_word_level = bool(
            re.search(
                r"\b(verb|participle|conjunction|connector|clause|tense|mood|subject|object|preposition|pronoun|auxiliary|word order|comma splice|agreement|gerund|infinitive|inversion)\b",
                text,
            )
        )
        return not has_word_level

    @classmethod
    def _resolve_translation_syntactic_trap(cls, gram_item: Dict[str, str]) -> Dict[str, str]:
        """
        Deterministically extracts a Single-Point Syntactic L1 Negative-Transfer Trap
        from a grammar pattern and its `Grammar Warning (<TOPIC>)` common mistake.
        Matches strictly against the pattern name, formula, and warning topic header
        (never matching incidental prose words inside the explanation body).
        """
        name = str(gram_item.get("name") or "Target Grammar Pattern").strip()
        formula = str(gram_item.get("formula") or name).strip()
        mistakes = str(gram_item.get("common_mistakes") or "").strip()
        prof_id = str(gram_item.get("profile_id") or gram_item.get("profile_key") or "").strip()

        # Tier 1: O(1) Profile ID lookup from declarative grammar_profiles.json (zero cross-talk)
        profiles = cls.get_grammar_profiles_data().get("profiles", {})
        if prof_id and prof_id in profiles:
            t_trap = profiles[prof_id].get("translation_trap")
            if isinstance(t_trap, dict) and t_trap.get("flaw_label") and t_trap.get("corruption_step"):
                return dict(t_trap)

        # Tier 2: Exact canonical profile name lookup (backward-compatible for legacy grammar.md)
        name_low_exact = name.lower()
        for _pid, _prof in profiles.items():
            if str(_prof.get("name") or "").strip().lower() == name_low_exact:
                t_trap = _prof.get("translation_trap")
                if isinstance(t_trap, dict) and t_trap.get("flaw_label") and t_trap.get("corruption_step"):
                    return dict(t_trap)

        m_topic = re.match(r"^(?:Grammar\s+Warning\s*)?\(([^)]+)\)", mistakes, re.IGNORECASE)
        warn_topic = m_topic.group(1).strip() if m_topic else ""
        header_low = f"{name} {formula} {warn_topic}".lower()
        name_form_low = f"{name} {formula}".lower()
        form_low = formula.lower()

        if (
            "contrastive" in header_low
            and ("while" in header_low or "whereas" in header_low)
            and "although" not in header_low
            and "concessive" not in header_low
        ):
            return {
                "flaw_label": "Contrastive 'While / Whereas' Parallelism Trap (omitting the contrasting subject or collapsing the second clause into a dangling 'while + V-ing' fragment)",
                "corruption_step": "omitting the contrasting subject in the 'while / whereas' clause (e.g., '*, while preferring to stay*' instead of ', while their parents prefer to stay') or inserting a redundant coordinating conjunction ('*, while ... but ...*'), NEVER merely dropping a comma",
                "constraint_note": "use ', while / whereas + [Subject] + [Finite Verb]' with two complete parallel clauses",
                "zh_cue": "……，而……",
            }
        if "as if" in header_low or "as though" in header_low:
            return {
                "flaw_label": "Manner / Analogy Clause Trap ('as if / as though' tense or '*like* + finite clause' clash)",
                "corruption_step": "replacing 'as if / as though' with informal '*like*' before a formal counterfactual clause or using an ungrammatical present indicative where past subjunctive 'were' is required (e.g., '*as if he is the boss*' in a counterfactual context)",
                "constraint_note": "use 'as if / as though + [Subject] + [Subjunctive/Past Verb]' for counterfactual manner",
                "zh_cue": "仿佛/好像……一样",
            }
        if (
            any(k in name_form_low for k in ("although", "even though"))
            or (
                any(k in header_low for k in ("although", "even though", "though"))
                and "as though" not in header_low
                and "despite" not in name_form_low
            )
        ):
            return {
                "flaw_label": "L1 Conjunction Redundancy (`Although ... but ...` double conjunction)",
                "corruption_step": "adding redundant `but` before the main clause in an `Although / Even though` sentence",
                "constraint_note": "NO 'but' in main clause",
                "zh_cue": "虽然...，但...",
            }
        if (
            any(k in header_low for k in ("because", "since", "as a result of", "causal", "cause and effect", "reason clause", "explanatory causal"))
            and "because of" not in header_low
        ):
            return {
                "flaw_label": "L1 Conjunction Redundancy (`Because / Since ... so ...` double conjunction)",
                "corruption_step": "adding redundant `so` before the main clause in a `Because / Since` causal sentence (e.g., `*Because ..., so ...*`)",
                "constraint_note": "NO 'so' in main clause",
                "zh_cue": "因为...，所以...",
            }
        if (
            any(k in header_low for k in ("inanimate", "enablement", "propositional packaging"))
            or "enable" in form_low
            or ("demonstrate" in form_low and "that" in form_low)
            or ("reveal" in form_low and "that" in form_low)
        ):
            if "enable" in form_low or "allow" in form_low or "permit" in form_low or "causation" in header_low or "enablement" in header_low:
                return {
                    "flaw_label": "Inanimate Causation vs. Instrumental Prepositional Fronting Trap (`With / By + [Tool], [Subject] can...` instead of `[Tool] enables [Object] to do`)",
                    "corruption_step": "reverting the inanimate causal subject to literal Chinese circumstantial fronting (e.g. `With / By + [NP], people / doctors can ...` instead of `[NP] enables / allows ... to ...`)",
                    "constraint_note": "use an Inanimate Subject + enable/allow + [Object] + to-do (NO 'With ..., [Subject] can ...')",
                    "zh_cue": "凭借/借助……，人们能够……",
                }
            return {
                "flaw_label": "Inanimate Subject Packaging vs. Circumstantial Personal Fronting Trap (`Through + [Study/Data], we / researchers found...` instead of Inanimate Subject)",
                "corruption_step": "reverting the inanimate reporting subject to literal Chinese circumstantial personal fronting (e.g. `Through + [Study/Data], we / researchers found that ...` instead of `The study reveals / demonstrates that ...`)",
                "constraint_note": "deploy the Inanimate Research / Data Subject as the main clause subject (NO 'Through ..., researchers found ...')",
                "zh_cue": "通过……，研究人员发现……",
            }
        if (
            any(k in header_low for k in ("parataxis", "verb-stack", "verb stack", "serial verb", "verb stacking", "hierarchical particip", "subordination vs. coordination"))
            or ("particip" in header_low and ("stack" in header_low or "serial" in header_low or "hierarchy" in header_low or "hierarchical" in header_low))
            or "and [v3]" in form_low
            or "and v3" in form_low
        ):
            return {
                "flaw_label": "Parataxis Verb-Stack Trap (flat coordinate verb chain instead of participial subordination)",
                "corruption_step": "flattening the hierarchical participial clause into a mechanical coordinate verb chain (e.g., 'Subject + V1, V2 and V3' or 'Subject + V1 and V2 and V3' instead of 'V-ing..., Subject + V2 and V3')",
                "constraint_note": "subordinate the first action into a fronted participial clause 'V-ing / Having V-ed..., Subject + V2 and V3' (NO flat coordinate verb stacking 'Subject + V1 and V2 and V3')",
                "zh_cue": "……（动作一），……（动作二）并……（动作三）",
            }
        if any(k in header_low for k in ("despite", "in spite of")):
            return {
                "flaw_label": "Clause-Preposition Confusion (`Despite / In spite of + *finite clause*`)",
                "corruption_step": "placing a bare finite clause directly after `Despite / In spite of` instead of a noun phrase, `-ing` gerund, or `the fact that`",
                "constraint_note": "followed by NP / V-ing / the fact that, NOT a bare finite clause",
                "zh_cue": "尽管...，...",
            }
        if "nominative absolute" in name_form_low or (
            "absolute" in name_form_low and "with" not in name_form_low
        ):
            return {
                "flaw_label": "Nominative Absolute Finite-Verb / Voice Trap ('[NP] + *finite verb*, [Main Clause]' comma splice)",
                "corruption_step": "replacing the non-finite participle in '[NP] + [V-ing/V-ed], [Main Clause]' with a finite verb creating a comma splice (e.g., '*Weather permits, ...*' or '*The work was finished, ...*')",
                "constraint_note": "use '[NP] + [V-ing / V-ed], [Main Subject] + [Main VP]' with a non-finite participle",
                "zh_cue": "……之后/在……的情况下，……",
            }
        if (
            "resultative particip" in name_form_low
            or "post-positioned present particip" in name_form_low
            or "comma splice" in header_low
            or bool(re.search(r"\[vp\]\s*,\s*\[v-ing", form_low))
        ):
            return {
                "flaw_label": "Resultative Participle vs. Comma Splice / Voice Trap (replacing `, [V-ing]` with passive `*, V-ed*` or an uncoordinated finite verb)",
                "corruption_step": "replacing the post-positioned present participle `, [V-ing]` with a passive participle `*, V-ed*` or a bare finite verb (comma splice)",
                "constraint_note": "attach `, [V-ing Phrase]` directly after the main clause without a conjunction",
                "zh_cue": "……，从而造成了/象征着……",
            }
        if (
            "passive" in name_form_low
            or "unaccusative" in name_form_low
            or "be/modal be" in form_low
            or bool(re.search(r"\[be[^\]]*\]\s*\+\s*\[v(?:-ed|3)\]", form_low))
        ):
            return {
                "flaw_label": "Passive Voice / Unaccusative Verb Trap (malformed passive auxiliary/participle or passivized intransitive verb)",
                "corruption_step": "corrupting the passive verb form (`[be] + [V-ed]` -> active/base verb or missing `be`) or passivizing an intransitive verb",
                "constraint_note": "use `[be/modal be] + past participle [V-ed]`",
                "zh_cue": "被……/由……",
            }
        if (
            "causative" in header_low
            or "bare infinitive" in header_low
            or "bare verb" in header_low
            or (
                bool(re.search(r"\b(?:let|make|have)\s*\+\s*\[", form_low))
                and "object complement" not in name_form_low
                and "[noun" not in form_low
                and "[adj" not in form_low
            )
        ):
            return {
                "flaw_label": "Causative Infinitive Trap (`let/make/have + Object + *to do*` instead of bare infinitive)",
                "corruption_step": "inserting ungrammatical `*to*` before the infinitive verb after causative `let / make / have` (e.g., `*let sb. to do*`)",
                "constraint_note": "use a bare infinitive (NO 'to') after `let / make / have + Object`",
                "zh_cue": "让/使某人做……",
            }
        if (
            ("so + [" in form_low or "such + [" in form_low)
            and "that" in form_low
            and not ("aux" in form_low or form_low.startswith("such + [be]"))
        ):
            return {
                "flaw_label": "Syntactic Structure Trap (So vs. Such before Noun Phrases / Adjectives)",
                "corruption_step": "confusing `so + [Adj/Adv] + that` with `such + [NP] + that` (or dropping `a/an` before a singular countable noun)",
                "constraint_note": "use `so + Adj/Adv + that` and `such + (a/an) + Adj + Noun + that`",
                "zh_cue": "如此……以至于……",
            }
        if "inverted conditional" in name_form_low or form_low.startswith("had/were/should"):
            return {
                "flaw_label": "Inverted Conditional Subjunctive Trap (keeping redundant '*If*' with inverted auxiliary or failing to invert 'Had / Were / Should + [Subject]')",
                "corruption_step": "retaining redundant '*If*' before the inverted auxiliary (e.g., '*If had we known...*') or failing to invert 'Had / Were / Should + [Subject]' (e.g., '*We had known, we would have...')",
                "constraint_note": "omit 'If' and invert 'Had / Were / Should + [Subject] + [VP], [Main Clause]'",
                "zh_cue": "倘若/要是……，就会……",
            }
        if (
            (
                any(k in header_low for k in ("inversion", "negative adv", "seldom", "rarely", "little", "only when", "only by", "only after"))
                or bool(re.search(r"\bnever\b", header_low))
            )
            and "nevertheless" not in header_low
            or ("not only" in header_low and "correlative" not in header_low and "aux" in form_low)
        ):
            return {
                "flaw_label": "Failed Subject-Auxiliary Inversion (keeping declarative Subject + Verb order)",
                "corruption_step": "failing to invert the auxiliary verb and subject after the fronted negative/restrictive adverbial",
                "constraint_note": "invert Auxiliary + Subject in the main/fronted clause",
                "zh_cue": "不仅/很少/只有...",
            }
        if (
            "as + [adj/adv] + as" in form_low
            or "equative" in name_form_low
            or "more ... than" in name_form_low
        ):
            return {
                "flaw_label": "Equative & Comparative Correlative Trap (corrupting `as + [Adj/Adv] + as` into comparative or mismatched `than`)",
                "corruption_step": "using a comparative adjective/adverb inside `as ... as` (e.g. `*as more/larger as*`) or pairing `as` with `*than*`",
                "constraint_note": "use base-form `as + [Adj/Adv] + as` for equative comparison",
                "zh_cue": "和……一样……",
            }
        if (
            ("correlative" in header_low and "equative" not in name_form_low and "comparative" not in name_form_low)
            or ("not only" in header_low and "but also" in header_low)
        ):
            return {
                "flaw_label": "Correlative Parallelism Misplacement (`not only ... but also` unbalanced constituent slots)",
                "corruption_step": (
                    "misplacing `not only` before the subject instead of the parallel verb phrase "
                    "(e.g., `*Not only the policy improves efficiency, but also reduces costs.*` instead of "
                    "`The policy not only improves efficiency, but also reduces costs.`). "
                    "NEVER merely add or remove a comma before `but also`"
                ),
                "constraint_note": "place parallel grammatical constituents immediately after `not only` and `but also` (same syntactic category on both sides)",
                "zh_cue": "不仅……，而且……",
            }
        if (
            "past particip" in name_form_low
            or bool(re.search(r"\[v(?:-ed|3)\s+phrase\]", form_low))
        ):
            return {
                "flaw_label": "Participle Voice Trap in Post-Positioned Adjunct (using active `*, [V-ing]*` instead of passive `, [V-ed]`)",
                "corruption_step": (
                    "replacing the past participle `, [V-ed]` in the post-positioned adjunct with an ungrammatical active present participle "
                    "`*, [V-ing]*` (e.g., `*following by*` instead of `followed by`, or `*organizing by*` instead of `organized by`)"
                ),
                "constraint_note": (
                    "attach a passive past participial phrase `, [V-ed Phrase]` directly after a comma (e.g., `, followed by ...`, `, organized by ...`, `, held at ...`) "
                    "— NEVER an active `-ing` phrase or nominative absolute (`*each person bringing*`)"
                ),
                "zh_cue": "……，由……组织 / 随后是……",
            }
        if (
            "gerundial subject" in name_form_low
            or "gerund subject" in name_form_low
            or "[v-ing / gerund phrase] + [predicate verb]" in form_low
        ):
            return {
                "flaw_label": "Gerund Subject Nominalization Trap (using a bare base verb as subject instead of a V-ing gerund or mismatching verb agreement)",
                "corruption_step": "replacing the V-ing gerund subject with a bare base verb (e.g., `*Preserve your capital... is*` instead of `Preserving your capital... is`) or mismatching predicate agreement",
                "constraint_note": "use V-ing gerund phrase(s) as the grammatical subject with matching singular/compound verb agreement",
                "zh_cue": "做某事是……（动名词作主语）",
            }
        if "with" in name_form_low and ("absolute" in name_form_low or "with + [np]" in form_low):
            return {
                "flaw_label": "With-Absolute Finite-Verb / Participle Voice Trap (`with + [NP] + *finite verb*` instead of participle)",
                "corruption_step": (
                    "replacing the non-finite participle in the `with + [NP] + [Participle]` absolute phrase with a finite verb "
                    "(e.g., `*With prices are rising rapidly, ...*` instead of `With prices rising rapidly, ...`, or "
                    "`*With all the work finishing, ...*` instead of `With all the work finished, ...`). "
                    "Do NOT merely insert `, and` or use awkward `were forced to be` phrasing"
                ),
                "constraint_note": "use `with + [NP] + [V-ing / V-ed]` (NEVER a finite verb like `is/are/was/were` inside the `with`-phrase)",
                "zh_cue": "随着…… / 在……的情况下，……",
            }
        if "purpose" in name_form_low and (
            "infinitive" in name_form_low or "in order to" in form_low or "so as to" in form_low
        ):
            return {
                "flaw_label": "Purpose Infinitive Trap ('*for + V-ing*' or '*in order to + finite clause*' instead of 'in order to / so as to + [Base Verb]')",
                "corruption_step": "replacing 'in order to / so as to + [Base Verb]' with ungrammatical '*in order to + [Subject] + [Verb]*' or '*so as to not + [Verb]*' (misplaced 'not' after 'to')",
                "constraint_note": "use 'in order (not) to / so as (not) to + [Base Verb]'",
                "zh_cue": "为了（不）……",
            }
        if ("means" in name_form_low and "by" in name_form_low) or "by + [v-ing]" in form_low:
            return {
                "flaw_label": "Prepositional Means Gerund Trap ('*by + [Base Verb / to-V]*' instead of 'by + [V-ing]')",
                "corruption_step": "using a bare base verb or 'to'-infinitive after the preposition 'by' (e.g., '*by reduce costs*' or '*by to reduce costs*' instead of 'by reducing costs')",
                "constraint_note": "use gerund 'by + [V-ing]' (NEVER bare verb or 'to'-infinitive after 'by')",
                "zh_cue": "通过做……",
            }
        if any(k in header_low for k in ("particip", "v-ing", "v-ed", "adjunct", "having +")):
            return {
                "flaw_label": "Non-Finite Participial Adjunct Trap (ungrammatical finite verb or passive-agent voice clash)",
                "corruption_step": (
                    "introducing an unmistakably ungrammatical error in the fronted participial clause: either using a bare finite verb "
                    "(e.g., `*Face strong opposition, ...*` instead of `Facing strong opposition, ...`) or reversing `V-ing`/`V-ed` before an explicit `by`-agent "
                    "(e.g., `*Encouraging by the results, ...*` instead of `Encouraged by the results, ...`). "
                    "NEVER contrast two valid idiomatic options such as `Facing X` vs `Faced with X`"
                ),
                "constraint_note": "use a grammatically valid non-finite participle (`V-ing` or `V-ed`) aligned with the main-clause subject without redundant conjunctions",
                "zh_cue": "面对/受到……，……",
            }
        if any(k in header_low for k in ("shell noun", "appositive")):
            return {
                "flaw_label": "Appositive Clause Connector Trap (using `*which*` instead of appositive `that`)",
                "corruption_step": "replacing the appositive complementizer `that` with `*which*` after the shell noun",
                "constraint_note": "use appositive `that` + complete clause",
                "zh_cue": "……这一事实/观点",
            }
        if any(k in header_low for k in (", which", "non-restrictive", "anaphoric", "sentential relative")):
            return {
                "flaw_label": "Non-Restrictive Relative Clause Trap (`*, that*` or comma splice)",
                "corruption_step": "replacing `, which` with ungrammatical `*, that*` or omitting the relative pronoun in a comma splice",
                "constraint_note": "use `, which` + singular verb",
                "zh_cue": "……，这意味着/表明……",
            }
        if (
            "restrictive relative" in name_form_low
            or "relative clause" in name_form_low
            or bool(re.search(r"\[np\]\s*\+\s*(?:that|who|which)\s*\+\s*\[vp\]", form_low))
        ):
            return {
                "flaw_label": "Relative Clause Verb Agreement Trap (mismatching verb number agreement with the antecedent `[NP]` inside the `that/who/which` clause)",
                "corruption_step": "mismatching singular/plural verb agreement inside the relative clause (`that/who/which + *singular/plural verb mismatch*`) against the antecedent `[NP]`",
                "constraint_note": "strictly match relative-clause verb number agreement to the antecedent `[NP]` in `[NP] + that/who/which + [VP]`",
                "zh_cue": "……的（定语从句）",
            }
        if any(k in header_low for k in ("conditional", "unless", "as long as", "provided that", "stipulative")) or form_low.startswith("if "):
            return {
                "flaw_label": "Conditional Tense / Modal Trap (inserting modal `*will / would*` inside the conditional clause)",
                "corruption_step": "inserting modal `*will*` or `*would*` inside the conditional subordinate clause",
                "constraint_note": "use present/past indicative tense (NOT 'will/would') inside the conditional clause",
                "zh_cue": "如果/除非……，就……",
            }
        if any(k in header_low for k in ("cleft", "extraposition", "dummy-it", "it + [be]", "it is")):
            if "cleft" in header_low:
                return {
                    "flaw_label": "Cleft Structure Connector / Agreement Trap (replacing 'that/who' with 'what/when/where/which' or verb-number mismatch)",
                    "corruption_step": "replacing the required cleft connector 'that/who' with 'what/when/where/which' (or mismatching the verb number) while keeping 'It is/was ...' intact",
                    "constraint_note": "preserve `It is/was ... that/who` frame",
                    "zh_cue": "正是/是……使得……",
                }
            return {
                "flaw_label": "Dummy-It Extraposition Trap (wrong 'of/for' preposition, finite verb after 'to', or tense/mood slip in 'that'-clause)",
                "corruption_step": "replacing 'for' with 'of' (or using an ungrammatical finite/bare verb form in the extraposed 'to/that'-clause) while keeping 'It is/was ...' intact",
                "constraint_note": "preserve `It is ... that/to` frame",
                "zh_cue": "……是必要的/重要的是……",
            }
        if (
            "object complement" in name_form_low
            or "complex transitive" in name_form_low
            or "complex-transitive" in name_form_low
        ) and ("[noun" in form_low or "noun phrase" in name_form_low):
            return {
                "flaw_label": "Nominal Object Complement Trap (inserting redundant '*as*' or '*to be*' after 'elect / name / make / call + [Object] + [Noun]')",
                "corruption_step": "inserting redundant '*as*' or '*to be*' before the bare nominal object complement (e.g., '*elected her as the chairperson*' or '*called him as a pioneer*' instead of 'elected her chairperson')",
                "constraint_note": "place the nominal complement directly after 'elect/name/make/call + [Object]' without redundant 'as'",
                "zh_cue": "选举/任命/称呼某人为……",
            }
        if (
            any(k in header_low for k in ("preparatory", "object complement", "complex-transitive", "complex transitive"))
            or bool(re.search(r"\b(?:find|make|keep|consider|think|deem)\s*\+\s*\[(?:np|it|object)\]\s*\+\s*\[adj", form_low))
        ):
            return {
                "flaw_label": "Complex-Transitive / Preparatory-It Trap (omitting dummy object `it` before `[adj] + to-V` or using an `*-ly*` adverb instead of `[adj]`)",
                "corruption_step": "omitting dummy object `it` in `find/make it + [adj] + to do` (e.g., `*find hard to do*`) or replacing the object-complement adjective `[adj]` with an `*-ly*` adverb",
                "constraint_note": "keep `find/make + [NP / dummy it] + [adj]` intact",
                "zh_cue": "觉得/发现……是……的",
            }
        if any(
            k in header_low
            for k in (
                "conjunctive adverb",
                "transition adverb",
                "discourse stance",
                "however,",
                "therefore,",
                "nevertheless,",
                "consequently,",
                "moreover,",
            )
        ):
            return {
                "flaw_label": "Conjunctive Adverb Comma Splice (using a comma instead of `;` or `.` before `however / therefore / nevertheless` when joining two independent clauses)",
                "corruption_step": "joining two independent clauses with only a comma before `however / therefore / nevertheless` (comma splice) or adding a redundant conjunction (`*However, ... but ...*`)",
                "constraint_note": "use a period or semicolon before `However, / Therefore,` when linking two independent clauses",
                "zh_cue": "然而/因此，……",
            }
        if "epistemic" in name_form_low or ("stance" in name_form_low and "that" in form_low):
            return {
                "flaw_label": "Reporting / Stance Verb Complementation Trap ('*suggest / insist / argue + [Object] + to-V*' instead of 'that'-clause)",
                "corruption_step": "using ungrammatical '[Object] + to-infinitive' after 'suggest / insist / argue / explain' (e.g., '*suggest the committee to adopt*' instead of 'suggest that the committee adopt')",
                "constraint_note": "follow 'suggest / indicate / argue / insist' with a 'that'-clause (NEVER '[Object] + to-do')",
                "zh_cue": "研究表明/建议……",
            }
        if "proportional" in name_form_low or "the + [comparative]" in form_low:
            return {
                "flaw_label": "Proportional Comparative Word-Order & Tense Trap ('The + [Comparative] ..., the + [Comparative] ...')",
                "corruption_step": "inserting '*will*' in the first 'The more ...' arm or breaking fronted comparative word order (e.g., '*The more you will practice, ...*' or '*The more you work hard, ...*' instead of 'The harder you work, ...')",
                "constraint_note": "front both comparatives in 'The + [Comparative] + [S] + [V], the + [Comparative] + [S] + [V]' without 'will' in the first arm",
                "zh_cue": "越……，就越……",
            }
        if "antithesis" in name_form_low or ("not [" in form_low and "but [" in form_low):
            return {
                "flaw_label": "Antithesis Parallelism Trap ('not [A], but [B]' mismatched grammatical categories)",
                "corruption_step": "breaking parallel constituent structure across 'not [A], but [B]' (e.g., mixing a prepositional phrase with a bare NP or dropping the repeated preposition/clause marker across 'not ... but ...')",
                "constraint_note": "keep identical syntactic categories on both sides of 'not [A], but [B]'",
                "zh_cue": "不是……，而是……",
            }

        clean_warn = re.sub(r"^(?:Grammar\s+Warning\s*)?\([^)]*\)\s*:?\s*", "", mistakes, flags=re.IGNORECASE).strip()
        if clean_warn:
            # Split at sentence boundary, colon+quote example, or example markers without splitting on 'sb.', 'sth.', 'vs.', 'e.g.'
            parts = re.split(
                r"(?<!\bvs)(?<!\bsb)(?<!\bsth)(?<!\be\.g)(?<!\bi\.e)\.\s+|:\s*[\"'\u201c\u2018]|\s+;\s+|\n|\[INCORRECT:|✗",
                clean_warn,
            )
            short_warn = parts[0].strip().rstrip(":;,./ ")
            # Strip trailing ', or ...' clause if it pushes the label past 120 chars
            if len(short_warn) > 120 and ", or " in short_warn:
                short_warn = short_warn.split(", or ")[0].strip()
            topic_label = (
                f"{warn_topic}: {short_warn}"
                if warn_topic and warn_topic.lower() not in short_warn.lower()
                else short_warn
            )
            if len(topic_label) > 160 and len(short_warn) <= 140:
                topic_label = short_warn
            if len(topic_label) > 160:
                topic_label = topic_label[:160].rsplit(" ", 1)[0].rstrip(",;:./ ")
            # Balance or strip any unclosed quotes and parentheses
            if topic_label.count("'") % 2 == 1:
                topic_label = topic_label.rstrip("'/ ") + "'"
            if topic_label.count('"') % 2 == 1:
                topic_label = topic_label.rstrip('"/ ') + '"'
            if topic_label.count("(") > topic_label.count(")"):
                topic_label += ")" * (topic_label.count("(") - topic_label.count(")"))
            return {
                "flaw_label": f"Syntactic Structure Trap ({topic_label})",
                "corruption_step": f"violating the `{name}` rule ({topic_label})",
                "constraint_note": f"strictly follow `{formula}`",
                "zh_cue": "",
            }

        return {
            "flaw_label": f"Syntactic Formula Breakdown (`{name}`)",
            "corruption_step": f"distorting the required syntactic formula `{formula}` while keeping all other words identical",
            "constraint_note": f"strictly follow `{formula}`",
            "zh_cue": "",
        }

    @classmethod
    def calculate_minimal_pair_similarity(cls, idiomatic: str, flawed: str) -> float:
        """
        Computes the word-level overlap similarity (0.0 to 1.0) between
        `idiomatic_translation` and `flawed_translation` to verify the Minimal-Pair
        corruption contract (≥85% shared non-target wording).
        """
        import difflib
        from collections import Counter

        t1 = re.findall(r"[a-z0-9']+", str(idiomatic or "").lower())
        t2 = re.findall(r"[a-z0-9']+", str(flawed or "").lower())
        if not t1 or not t2:
            return 0.0

        c1, c2 = Counter(t1), Counter(t2)
        shared = sum((c1 & c2).values())
        max_len = max(len(t1), len(t2))
        min_len = min(len(t1), len(t2))
        # If one sentence is a pure prefix/suffix extension of the other by >= 2 tokens
        # (e.g. tacking 'at the church' onto the end of an untouched sentence), normalize by max_len
        if min_len >= 4 and (max_len - min_len) >= 2 and (t2[:min_len] == t1[:min_len] or t2[-min_len:] == t1[-min_len:]):
            denom = max(max_len, 1)
        else:
            denom = max(min_len, 1)
        multiset_overlap = shared / denom
        seq_ratio = difflib.SequenceMatcher(None, t1, t2).ratio()
        raw_sim = round(min(1.0, max(multiset_overlap, seq_ratio)), 4)
        # In short A1/A2 sentences (4-7 words), a strict single-locus minimal-pair edit
        # (e.g. 5/6 shared = 0.8333, or passive 'be found' -> active '*find*') is a valid Minimal Pair.
        if min_len >= 4 and abs(len(t1) - len(t2)) <= 1:
            if (max_len - shared) <= 1:
                return max(0.86, raw_sim)
            if min_len <= 7 and (max_len - shared) <= 2:
                return max(0.86, raw_sim)

        # Single-constituent minimal-pair recognition for complex/academic sentences (B2-C2):
        # If all non-matching tokens are concentrated in a single contiguous edit locus
        # (bracketed by identical prefix and/or suffix) and shared wording >= 72%,
        # it is a verified single-constituent Minimal Pair (e.g. nominalization 'the effective utilization of'
        # vs clause 'how to effectively utilize' sharing 14/18 = 77.8% words).
        blocks = [b for b in difflib.SequenceMatcher(None, t1, t2).get_matching_blocks() if b.size > 0]
        is_single_locus = False
        if len(blocks) == 1:
            b = blocks[0]
            if (b.a == 0 and b.b == 0) or (b.a + b.size == len(t1) and b.b + b.size == len(t2)):
                is_single_locus = True
        elif len(blocks) == 2:
            b1, b2 = blocks[0], blocks[1]
            if (b1.a == 0 and b1.b == 0) and (b2.a + b2.size == len(t1) and b2.b + b2.size == len(t2)):
                is_single_locus = True

        if is_single_locus and raw_sim >= 0.72 and min_len >= 8:
            return max(0.86, raw_sim)

        return raw_sim

    @classmethod
    def detect_comparative_translation_defect(
        cls,
        idiomatic: str,
        flawed: str,
        target_grammar: str = "",
    ) -> Optional[str]:
        """
        Deterministically detects structural / syntactic minimal-pair defects in
        Comparative Translation Appraisal (`idiomatic_translation` vs `flawed_translation`):
        1. Pure Tail / Prefix Phrase Padding (`t2` leaves `t1` 100% intact and merely appends/drops
           a >=2-word prepositional/adverbial tail like 'at the church').
        2. Stacked Preposition + To-Infinitive Collision (e.g. '*volunteered with to help*' where a
           preposition is stacked directly in front of 'to + verb').
        3. Post-Positioned Past Participial Adjunct Mismatch (`[V-ed Phrase]` required by `target_grammar`,
           yet the post-comma adjunct in `idiomatic_translation` uses an active `-ing` clause like
           'each person bringing a dish' with no past participle).
        """
        id_str = str(idiomatic or "").strip()
        fl_str = str(flawed or "").strip()
        if not id_str or not fl_str:
            return None

        t1 = re.findall(r"[a-z0-9']+", id_str.lower())
        t2 = re.findall(r"[a-z0-9']+", fl_str.lower())
        if not t1 or not t2:
            return None

        # 0. Punctuation-only contrast (identical words differing only by an optional comma)
        if t1 == t2:
            has_semicolon_diff = (";" in id_str) != (";" in fl_str)
            has_sent_split_diff = len(re.findall(r"[.!?]", id_str)) != len(re.findall(r"[.!?]", fl_str))
            if not has_semicolon_diff and not has_sent_split_diff:
                return (
                    "punctuation-only contrast (idiomatic_translation and flawed_translation have identical words "
                    "and differ only by an optional comma, not a grammatical error)"
                )

        # 1. Pure Tail Padding: flawed_translation starts with the exact tokens of idiomatic_translation
        #    and merely appends >= 2 trailing tokens (e.g. 'at the church'), or vice versa.
        min_l = min(len(t1), len(t2))
        max_l = max(len(t1), len(t2))
        if min_l >= 4 and (max_l - min_l) >= 2:
            if t2[:min_l] == t1[:min_l]:
                extra_tail = " ".join(t2[min_l:] if len(t2) > len(t1) else t1[min_l:])
                return (
                    f"pure tail/head padding in flawed_translation ('{extra_tail}' appended/dropped at end of sentence "
                    f"without introducing a minimal-pair grammatical error inside the sentence)"
                )

        # 2. Stacked Preposition + To-Infinitive Collision (e.g. '*volunteered with to help*')
        _prep_to_verb_re = re.compile(
            r"\b(with|for|in|on|at|of|from|by|into|over)\s+to\s+([a-z]{2,})\b",
            re.IGNORECASE,
        )
        m_stack = _prep_to_verb_re.search(fl_str)
        if m_stack and not _prep_to_verb_re.search(id_str):
            return (
                f"stacked preposition + to-infinitive collision '*{m_stack.group(0)}*' in flawed_translation "
                f"(replace 'to {m_stack.group(2)}' with an '-ing' gerund or a single wrong preposition instead of stacking both)"
            )

        # 3. Post-Positioned Past Participial Adjunct (`[V-ed Phrase]`) Voice Verification
        g_low = str(target_grammar or "").lower()
        if "past particip" in g_low or bool(re.search(r"\bv(?:-ed|3)\s+phrase\b", g_low)):
            post_seg = id_str.rsplit(",", 1)[1].strip() if "," in id_str else id_str
            nlp = cls.get_spacy()
            has_past_part = False
            has_ing_part = False
            if nlp is not None:
                doc = nlp(id_str)
                comma_idx = id_str.rfind(",")
                post_doc_toks = [t for t in doc if t.idx > comma_idx] if comma_idx != -1 else list(doc)
                has_past_part = any(
                    t.tag_ == "VBN"
                    or (t.pos_ == "VERB" and t.tag_ == "VBD" and t.dep_ in ("advcl", "acl"))
                    for t in post_doc_toks
                )
                has_ing_part = any(
                    t.tag_ == "VBG" and t.pos_ == "VERB"
                    for t in post_doc_toks
                )
            else:
                post_toks = re.findall(r"[a-z]+", post_seg.lower())
                has_past_part = any(
                    w.endswith("ed") and cls._is_base_verb_lemma(cls.lemma_of(w))
                    for w in post_toks
                )
                has_ing_part = any(
                    w.endswith("ing") and cls._is_base_verb_lemma(cls.lemma_of(w))
                    for w in post_toks
                )
            if not has_past_part and has_ing_part:
                return (
                    f"post-comma adjunct must use a passive past participle '[V-ed Phrase]' (e.g. ', followed by...', ', organized by...'), "
                    f"not an active '-ing' phrase ('{post_seg}')"
                )

        return None

    @classmethod
    def build_translation_micro_task_blueprints(
        cls,
        vocab_content: Any,
        grammar_content: Any = None,
        target_count: int = 5,
        target_language: str = "Chinese",
        cefr_level: str = "B2",
    ) -> List[Dict[str, Any]]:
        """
        Builds Symbolic Translation Micro-Task Blueprints (`translation_quiz`):
        1. Step 1 — Register-Aligned Lexical & Syntactic Pairing (`Symbolic Pair Matching`):
           Pairs each `Target Keyword` with a register-compatible `Target Grammar Pattern`
           (preventing awkward forced marriages like `[spoken]` phrasal verbs with formal inversions).
        2. Step 2 — Single-Point Minimal-Pair Corruption Operator (`pedlex_error_traps` & `Grammar Warning`):
           Assigns a deterministic single-point flaw operator and CRC32-balanced `correct_answer_index` (0 or 1).
        3. Step 3 — Formats the canonical `### Item N Specification ###` with `🎯 Micro-Task for LLM`.
        """
        # 1. Parse vocabulary items (structured list or Markdown string)
        vocab_items: List[Dict[str, str]] = []
        for norm_it in cls._normalize_vocab_items_input(vocab_content):
            vocab_items.append({
                "word": norm_it.get("word") or "",
                "pos": norm_it.get("part_of_speech") or "word",
                "definition": norm_it.get("definition") or "",
                "quote": norm_it.get("quote") or "",
                "example_usage": norm_it.get("example_usage") or "",
            })

        if not vocab_items:
            return []

        # 2. Parse grammar items (structured list or Markdown string)
        grammar_items: List[Dict[str, str]] = []
        if isinstance(grammar_content, (list, tuple)):
            for git in grammar_content:
                if isinstance(git, dict):
                    explicit_topic = str(git.get("syntax_topic") or git.get("name") or "").strip()
                    raw_f = str(git.get("pattern_formula") or explicit_topic or "").strip()
                    explicit_form = str(git.get("formula") or git.get("pattern_formula") or "").strip()
                    ped_f = str(git.get("pedagogical_function") or "").strip()
                    mist = str(git.get("common_mistakes") or git.get("mistakes") or "").strip()
                    prof_id = str(git.get("profile_id") or git.get("profile_key") or "").strip()
                else:
                    explicit_topic = str(getattr(git, "syntax_topic", "") or getattr(git, "name", "") or "").strip()
                    raw_f = str(getattr(git, "pattern_formula", "") or explicit_topic or "").strip()
                    explicit_form = str(getattr(git, "formula", "") or getattr(git, "pattern_formula", "") or "").strip()
                    ped_f = str(getattr(git, "pedagogical_function", "") or "").strip()
                    mist = str(getattr(git, "common_mistakes", "") or getattr(git, "mistakes", "") or "").strip()
                    prof_id = str(getattr(git, "profile_id", "") or getattr(git, "profile_key", "") or "").strip()
                if not raw_f:
                    continue
                if explicit_topic and explicit_form and explicit_topic != explicit_form:
                    g_name, g_form = explicit_topic, explicit_form
                elif ":" in raw_f:
                    g_name, g_form = [p.strip() for p in raw_f.split(":", 1)]
                else:
                    g_name, g_form = raw_f, explicit_form or raw_f
                grammar_items.append({
                    "name": g_name,
                    "formula": g_form,
                    "pedagogical_function": ped_f,
                    "common_mistakes": mist,
                    "profile_id": prof_id,
                })
        elif isinstance(grammar_content, str) and grammar_content.strip():
            g_blocks = re.split(r"(?=^##\s*\[\[)", grammar_content.strip(), flags=re.MULTILINE)
            for gb in g_blocks:
                m_gn = re.search(r"^##\s*\[\[(.*)\]\]\s*$", gb, re.MULTILINE)
                if not m_gn:
                    continue
                g_name = m_gn.group(1).strip()
                m_gf = re.search(r"-\s*\*\*Pattern Formula\*\*:\s*(.*)", gb, re.IGNORECASE)
                g_form = m_gf.group(1).strip() if m_gf else g_name
                m_gp = re.search(r"-\s*\*\*Pedagogical Function\*\*:\s*(.*)", gb, re.IGNORECASE)
                ped_f = m_gp.group(1).strip() if m_gp else ""
                m_gm = re.search(r"-\s*\*\*Common Mistakes\*\*:\s*(.*)", gb, re.IGNORECASE)
                mist = m_gm.group(1).strip() if m_gm else ""
                m_pid = re.search(r"-\s*\*\*Profile\s+ID\*\*:\s*`?([a-z0-9_]+)`?", gb, re.IGNORECASE)
                prof_id = m_pid.group(1).strip() if m_pid else ""
                grammar_items.append({
                    "name": g_name,
                    "formula": g_form,
                    "pedagogical_function": ped_f,
                    "common_mistakes": mist,
                    "profile_id": prof_id,
                })

        # Prioritize formal profiles with curated translation_trap ahead of custom_syntax/unmapped items
        if grammar_items:
            _profiles_map = cls.get_grammar_profiles_data().get("profiles", {})
            _curated_names = {
                str(_prof.get("name") or "").strip().lower(): _prof
                for _prof in _profiles_map.values()
                if isinstance(_prof, dict)
            }

            def _gram_trap_rank(g_it: Dict[str, str]) -> int:
                _pid = str(g_it.get("profile_id") or "").strip()
                if _pid and _pid in _profiles_map:
                    _tr = _profiles_map[_pid].get("translation_trap")
                    if isinstance(_tr, dict) and _tr.get("flaw_label") and _tr.get("corruption_step"):
                        return 0
                    return 1
                _name_low = str(g_it.get("name") or "").strip().lower()
                if _name_low in _curated_names:
                    _tr = _curated_names[_name_low].get("translation_trap")
                    if isinstance(_tr, dict) and _tr.get("flaw_label") and _tr.get("corruption_step"):
                        return 0
                if cls._is_punctuation_only_mistake(str(g_it.get("common_mistakes") or "")):
                    return 3
                return 2

            grammar_items.sort(key=_gram_trap_rank)
            _non_punct = [g_it for g_it in grammar_items if _gram_trap_rank(g_it) < 3]
            if _non_punct:
                grammar_items = _non_punct

        # Fallback grammar pool if none provided
        if not grammar_items:
            grammar_items = [
                {
                    "name": "Concessive Clause",
                    "formula": "Although / Even though + Subject + Verb, Main Clause",
                    "pedagogical_function": "Frames a contrast between an obstacle and an outcome.",
                    "common_mistakes": "Grammar Warning (CONCESSIVE CONNECTIVES): Never pair 'Although / Even though' with 'but' in the same sentence.",
                    "profile_id": "subordinate_concessive",
                },
                {
                    "name": "Explanatory Causal Clause",
                    "formula": "Because / Since + [Cause Clause], [Main Clause]",
                    "pedagogical_function": "Connects an empirical justification to an outcome without correlative conjunctions.",
                    "common_mistakes": "Grammar Warning (L1 Double Conjunction Calque): Never pair 'Because' or 'Since' with 'so' in the same sentence.",
                    "profile_id": "explanatory_causal_clause",
                },
                {
                    "name": "Inanimate Subject Propositional Packaging",
                    "formula": "[Inanimate/Abstract Subject] + [reveal/demonstrate/show] + that + [Clause]",
                    "pedagogical_function": "Packages empirical findings into an authoritative inanimate subject.",
                    "common_mistakes": "Grammar Warning (Inanimate Subject vs. Circumstantial Fronting): Do NOT revert to 'Through [study], researchers found...'.",
                    "profile_id": "inanimate_subject_packaging",
                },
                {
                    "name": "Inanimate Causation and Enablement",
                    "formula": "[Inanimate Subject] + enable/allow/permit + [Object] + to + [VP]",
                    "pedagogical_function": "Expresses causal enablement with an inanimate instrument as grammatical subject.",
                    "common_mistakes": "Grammar Warning (Instrumental Fronting vs. Inanimate Causation): Do NOT use 'With [Tool], people can...'.",
                    "profile_id": "inanimate_causation_enablement",
                },
                {
                    "name": "Hierarchical Participial Subordination",
                    "formula": "[V-ing / Having V-ed Phrase], [Subject] + [V2] and [V3]",
                    "pedagogical_function": "Subordinates the initial sequential action into a fronted participial adjunct ('V-ing... / Having V-ed...'), creating a two-tier syntactic hierarchy instead of flat Chinese parataxis.",
                    "common_mistakes": "Grammar Warning (Parataxis Verb-Stacking vs. Hierarchical Participle): Learners frequently produce literal L1 transfer by chaining coordinate verbs flatly: '[INCORRECT: The researchers entered the lab, sanitized their equipment, and commenced the experiment -> CORRECT: Entering the lab, the researchers sanitized their equipment and commenced the experiment].' (Note: Subordinate the preparatory action into a fronted participle 'V-ing...' to establish hypotactic hierarchy).",
                    "profile_id": "parataxis_verb_stacking",
                },
            ]

        # 3. Step 1: Discover valid Lexical Collocation / Valency Traps and Syntactic Traps
        valid_lex_items: List[Dict[str, Any]] = []
        for v_it in vocab_items:
            w = v_it["word"]
            p = v_it["pos"]
            d = v_it["definition"]
            v_it["register"] = cls._classify_vocab_register(w, p, d)
            lex_info = cls._resolve_translation_lexical_trap(
                w, pos=p, definition=d, quote=v_it.get("quote", ""), example_usage=v_it.get("example_usage", ""), cefr_level=cefr_level
            )
            trap = lex_info.get("trap")
            trap_type = str(trap.get("trap_type") or "") if isinstance(trap, dict) else ""
            if trap and lex_info.get("flaw_label") and trap_type in (
                "L1_COLLOC_FALSE_FRIEND",
                "PREP_COLLOC_TRAP",
                "SYNTAX_COMP_TRAP",
                "LEXICAL_VALENCY_FRAME",
                "GRAM_BOX_DONTSAY",
                "GRAMBOX_BADEXA",
                "GRAMBOX_RULE_TRAP",
                "COMMON_ERROR_CORPUS",
            ):
                v_copy = dict(v_it)
                v_copy["lex_info"] = lex_info
                valid_lex_items.append(v_copy)

        valid_syn_items: List[Dict[str, Any]] = []
        for g_it in grammar_items:
            g_it["register"] = cls._classify_grammar_register(g_it["name"], g_it["formula"], g_it["pedagogical_function"])
            syn_info = cls._resolve_translation_syntactic_trap(g_it)
            g_copy = dict(g_it)
            g_copy["syn_info"] = syn_info
            valid_syn_items.append(g_copy)

        # 4. Decouple Word & Syntax: Balance Syntactic L1 items and Lexical Collocation items
        # Dynamic Quota Allocation + Lexical/Syntactic deduplication:
        # Never test a lexical error-trap word that is already a syntactic trigger in the selected grammar items.
        _GRAMMAR_TRIGGER_WORDS = frozenset({
            "although", "though", "whereas", "while", "despite", "because", "since",
            "unless", "suggest", "insist", "argue", "explain", "enable", "allow",
            "permit", "make", "let", "have", "such", "however", "therefore",
            "nevertheless", "which", "that", "not", "only", "neither", "nor",
            "both", "too", "elect", "call", "name",
        })
        effective_count = max(1, target_count)
        max_lex_quota = max(0, effective_count // 2)
        deduped_lex_items = list(valid_lex_items)
        for _ in range(2):
            est_syn_count = effective_count - min(len(deduped_lex_items), max_lex_quota)
            syn_triggers: Set[str] = set()
            for g_it in valid_syn_items[:est_syn_count]:
                syn_blob = " ".join([
                    str(g_it.get("formula") or ""),
                    str((g_it.get("syn_info") or {}).get("constraint_note") or ""),
                    str((g_it.get("syn_info") or {}).get("flaw_label") or ""),
                ]).lower()
                syn_triggers.update(set(re.findall(r"\b[a-z]{3,}\b", syn_blob)) & _GRAMMAR_TRIGGER_WORDS)
            deduped_lex_items = [
                v_it for v_it in valid_lex_items
                if v_it["word"].strip().lower() not in syn_triggers
                and cls.lemma_of(v_it["word"].strip().lower()) not in syn_triggers
            ]

        target_lex_count = min(len(deduped_lex_items), max_lex_quota)
        target_syn_count = effective_count - target_lex_count

        final_items: List[Dict[str, Any]] = []
        s_i = 0
        l_i = 0
        for step in range(effective_count):
            if s_i < target_syn_count and (l_i >= target_lex_count or (step + 1) % 2 != 0 or s_i == 0):
                g_cand = valid_syn_items[s_i % len(valid_syn_items)]
                s_i += 1
                final_items.append({"type": "syntactic", "grammar_item": g_cand})
            elif l_i < target_lex_count:
                v_cand = deduped_lex_items[l_i % len(deduped_lex_items)]
                l_i += 1
                final_items.append({"type": "lexical", "vocab_item": v_cand})
            else:
                g_cand = valid_syn_items[s_i % len(valid_syn_items)]
                s_i += 1
                final_items.append({"type": "syntactic", "grammar_item": g_cand})

        # 5. Compute deterministic CRC32-balanced 2-option slots (0 vs 1, 50/50 split)
        n_items = len(final_items)
        slot_0_count = n_items // 2 + (n_items % 2)
        slot_1_count = n_items // 2
        balanced_slots = [0] * slot_0_count + [1] * slot_1_count
        seed_str = "|".join(
            it["grammar_item"]["name"] if it["type"] == "syntactic" else it["vocab_item"]["word"]
            for it in final_items
        )
        rng_state = zlib.crc32(seed_str.encode("utf-8"))
        for i in range(len(balanced_slots) - 1, 0, -1):
            rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
            j = rng_state % (i + 1)
            balanced_slots[i], balanced_slots[j] = balanced_slots[j], balanced_slots[i]

        # 6. Build Single-Point Minimal-Pair Corruption Operator & Micro-Task Blueprint
        blueprints: List[Dict[str, Any]] = []

        for idx, it in enumerate(final_items, 1):
            corr_slot = balanced_slots[idx - 1]

            if it["type"] == "syntactic":
                g_it = it["grammar_item"]
                g_name = g_it["name"]
                g_formula = g_it["formula"]
                g_reg = g_it.get("register", "neutral")
                syn_info = g_it["syn_info"]
                target_grammar_display = (
                    f"{g_name} (`{g_formula}`)"
                    if g_formula and g_formula.lower() != g_name.lower()
                    else g_name
                )
                prescribed_flaw_type = syn_info["flaw_label"]
                primary_corruption = syn_info["corruption_step"]
                gram_constraint = f" ({syn_info['constraint_note']})" if syn_info.get("constraint_note") else ""

                zh_cue_str = syn_info.get("zh_cue", "")
                zh_cue_part = f' (cue: "{zh_cue_str}")' if zh_cue_str else ""

                micro_task_lines = [
                    f"### Item {idx} Specification ###",
                    f"- Focus: Syntactic | Pattern: `{g_formula}`{gram_constraint} ({g_name}){zh_cue_part}",
                    "- Minimal Pair Flaw (`flawed_translation`): Design ONE realistic Chinese-learner syntactic error targeting this pattern (genuinely ungrammatical; NEVER a valid alternative phrasing).",
                ]
                micro_task_block = "\n".join(micro_task_lines)

                blueprints.append({
                    "item_index": idx,
                    "focus_type": "syntactic",
                    "target_keyword": "",
                    "part_of_speech": "",
                    "definition": "",
                    "vocab_register": "",
                    "required_lexical_frame": "",
                    "model_example": "",
                    "target_grammar": f"{g_name}: {g_formula}" if g_formula and g_formula.lower() != g_name.lower() else g_name,
                    "target_grammar_name": g_name,
                    "target_grammar_formula": g_formula,
                    "grammar_register": g_reg,
                    "flaw_type": prescribed_flaw_type,
                    "flaw_category": "syntactic",
                    "lexical_trap": None,
                    "syntactic_trap": syn_info,
                    "correct_answer_index": corr_slot,
                    "micro_task_block": micro_task_block,
                })
            else:
                v_it = it["vocab_item"]
                word = v_it["word"]
                pos = v_it["pos"]
                defn = v_it["definition"]
                v_reg = v_it.get("register", "neutral")
                lex_info = v_it["lex_info"]
                lex_trap = lex_info.get("trap")
                req_frame = lex_info["required_frame"] or word
                model_ex = lex_info["model_example"]
                frame_line = f"{req_frame} (Model: \"{model_ex}\")" if model_ex else req_frame

                prescribed_flaw_type = lex_info["flaw_label"]
                primary_corruption = lex_info["corruption_step"]

                lex_zh_cue = (lex_trap.get("zh_cue") or lex_info.get("zh_cue") or "") if isinstance(lex_trap, dict) else (lex_info.get("zh_cue") or "")
                zh_cue_part = f' (cue: "{lex_zh_cue}")' if lex_zh_cue else ""

                if lex_trap:
                    micro_task_lines = [
                        f"### Item {idx} Specification ###",
                        f"- Focus: Lexical | Target: `{word}` ({pos}) — \"{defn}\" -> `{frame_line}`{zh_cue_part}",
                        f"- Trap: {prescribed_flaw_type}",
                        f"- Minimal Pair Flaw (`flawed_translation`): Introduce ONLY {primary_corruption}.",
                    ]
                else:
                    micro_task_lines = [
                        f"### Item {idx} Specification ###",
                        f"- Focus: Lexical | Target: `{word}` ({pos}) — \"{defn}\" -> `{frame_line}`{zh_cue_part}",
                        f"- Minimal Pair Flaw (`flawed_translation`): Design ONE realistic Chinese-learner lexical, collocation, or valency error targeting `{word}` that is genuinely ungrammatical or unidiomatic (NEVER a valid synonymous paraphrase or artificial 'redundancy' error).",
                    ]
                micro_task_block = "\n".join(micro_task_lines)

                blueprints.append({
                    "item_index": idx,
                    "focus_type": "lexical",
                    "target_keyword": word,
                    "part_of_speech": pos,
                    "definition": defn,
                    "vocab_register": v_reg,
                    "required_lexical_frame": req_frame,
                    "model_example": model_ex,
                    "target_grammar": "",
                    "target_grammar_name": "",
                    "target_grammar_formula": "",
                    "grammar_register": "",
                    "flaw_type": prescribed_flaw_type,
                    "flaw_category": "lexical",
                    "lexical_trap": lex_trap,
                    "syntactic_trap": None,
                    "correct_answer_index": corr_slot,
                    "micro_task_block": micro_task_block,
                })

        return blueprints
