"""
Atomic OALD 10 sense pattern bundle extraction and example hygiene guards
supporting the 3-stage selector pipeline in `quiz_example_selector.py`.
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

from .quiz_example_selector import QuizExampleSelectorMixin


class QuizPatternsMixin(QuizExampleSelectorMixin):
    # Glued double-surname corpus artifacts (e.g. 'DornanSanchez'): both glued parts are full capitalized
    # words (>= 4 and >= 3 letters), so legitimate Mc-/Mac-/De- names (McKinsey, MacDonald, DeVito) never match.
    _GLUED_NAME_RE = re.compile(r"\b[A-Z][a-z]{3,}[A-Z][a-z]{2,}\b")
    _SPEAKER_HEADER_RE = re.compile(r"^(?:male|female|unidentified)\s+speaker\b", re.IGNORECASE)
    _UNSAFE_CLASSROOM_RE = re.compile(
        r"\b(?:making\s+bombs?|build(?:ing)?\s+a?\s*bombs?|sexual\s+harassment|sexual\s+assault|child\s+abuse|commit(?:ted|ting)?\s+suicide|burned?\s+alive|buried\s+alive)\b",
        re.IGNORECASE,
    )
    _MAX_EXAMPLE_WORDS = 45

    @classmethod
    def get_oald_ed_adj_entry(cls, word: str) -> Optional[Dict[str, Any]]:
        """Read-only 0ms lookup for standalone OALD 10 `-ed` adjectives missing from LDOCE."""
        w = (word or "").strip().lower()
        if not w or " " in w or not w.endswith("ed"):
            return None
        cache = getattr(cls, "_oald_ed_adj_cache", None)
        if cache is None:
            cache = {}
            cls._oald_ed_adj_cache = cache
        if w in cache:
            return cache[w]
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        res: Optional[Dict[str, Any]] = None
        if cls._ldoce_conn and cls._ldoce_table_exists("pedlex_oald_ed_adj"):
            try:
                cur = cls._ldoce_conn.cursor()
                cur.execute(
                    "SELECT definition, grammar, examples_json FROM pedlex_oald_ed_adj WHERE word = ? LIMIT 1",
                    (w,),
                )
                row = cur.fetchone()
                if row:
                    res = {
                        "definition": str(row[0] or ""),
                        "grammar": str(row[1] or ""),
                        "examples": json.loads(row[2] or "[]"),
                    }
            except Exception:
                res = None
        cache[w] = res
        return res

    @classmethod
    def _is_dirty_example(cls, text: Optional[str]) -> bool:
        """
        Universal corpus-hygiene gate for candidate examples drawn from any PedLex compartment
        (phrases[].examples, collocations, cross-entry corpus, upstream fallbacks):
        glued proper-noun artifacts, BNC spoken-transcript headers, and over-long run-on sentences.
        """
        if not text or not isinstance(text, str):
            return False
        ex_s = text.strip()
        if cls._GLUED_NAME_RE.search(ex_s):
            return True
        if cls._SPEAKER_HEADER_RE.match(ex_s):
            return True
        if cls._UNSAFE_CLASSROOM_RE.search(ex_s):
            return True
        if len(re.findall(r"[A-Za-z]+", ex_s)) > cls._MAX_EXAMPLE_WORDS:
            return True
        return False

    @classmethod
    def _is_complete_finite_sentence(cls, text: Optional[str]) -> bool:
        """
        Determines whether a candidate dictionary example is a complete finite clause/sentence
        (ending in `.?!`, containing >= 5 alphabetic words and a finite verb/predication)
        rather than a verbless NP/PP fragment (e.g., 'the rise of fascism', 'a team of experts').
        """
        if not text or not isinstance(text, str):
            return False
        ex_s = re.sub(r"\s*\(=[^)]*\)", "", text).strip().strip('"').strip()
        if not ex_s or ex_s[-1:] not in ".?!":
            return False
        if cls._is_dirty_example(ex_s):
            return False
        nlp = cls.get_spacy()
        if not nlp:
            return len(re.findall(r"[A-Za-z]+", ex_s)) >= 5
        try:
            doc = nlp(ex_s)
        except Exception:
            return len(re.findall(r"[A-Za-z]+", ex_s)) >= 5
        alpha_toks = [t for t in doc if t.is_alpha]
        if len(alpha_toks) < 5:
            return False
        root_tok = next((t for t in doc if t.dep_ == "ROOT"), None)
        if (
            root_tok is not None
            and root_tok.pos_ in ("VERB", "AUX")
            and root_tok.tag_ in ("VBD", "VBZ", "VBP", "MD")
            and not any(
                c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj", "csubjpass")
                for c in root_tok.children
            )
        ):
            return False
        return any(
            (
                t.pos_ in ("VERB", "AUX")
                and (t.dep_ in ("ROOT", "relcl", "ccomp", "advcl", "conj") or t.tag_ in ("VBD", "VBP", "VBZ", "MD"))
            )
            or (
                t.dep_ == "ROOT" and any(c.dep_ in ("nsubj", "nsubjpass") for c in t.children)
            )
            or (
                t.dep_ == "amod"
                and t.head.dep_ == "ROOT"
                and t.head.pos_ in ("NOUN", "PROPN")
                and t.i > t.head.i
                and any(c.dep_ in ("prep", "advmod", "npadvmod") for c in t.children)
            )
            for t in doc
        )

    @classmethod
    def _example_attests_prep_valency(
        cls,
        ex_text: Optional[str],
        target_word: str,
        prep: Optional[str],
        prep_dir: str = "post",
    ) -> bool:
        """
        Directionally verifies that `ex_text` attests `prep` attached to `target_word`:
        - `prep_dir == "pre"`: `prep` governs `target_word` on the left (`in distress`, `on the staff`).
        - `prep_dir == "post"`: `prep` immediately follows `target_word` (`rise to`, `donation to`, `downturn in`)
          or attaches as a post-nominal `prep` child of `target_word` without another preposition intervening
          immediately after `target_word` (preventing 'rise to the top of ...' from falsely matching 'rise of').
        """
        if not ex_text or not target_word or not prep:
            return False
        tw_l = target_word.strip().lower()
        p_l = prep.strip().lower()
        ex_l = ex_text.strip().lower()
        last_t = tw_l.split()[-1] if tw_l else tw_l
        t_forms = {tw_l, last_t} | set(cls.inflected_forms(last_t))
        if prep_dir == "pre":
            return any(
                bool(re.search(rf"\b{re.escape(p_l)}\b(?:\s+(?:a|an|the|his|her|their|its|our|my|your|[a-z]+)){{0,2}}\s+\b{re.escape(tf)}\b", ex_l))
                for tf in t_forms if tf
            )
        # Post-head preposition check (`target + prep`)
        _other_preps = {"to", "of", "in", "for", "on", "with", "from", "by", "at", "into", "over", "between", "against", "towards", "upon", "about", "under"} - {p_l}
        for tf in t_forms:
            if not tf:
                continue
            if re.search(rf"\b{re.escape(tf)}\s+{re.escape(p_l)}\b", ex_l):
                return True
            if re.search(rf"\b{re.escape(tf)}\s+and\s+[a-z]+\s+{re.escape(p_l)}\b", ex_l):
                return True
        nlp = cls.get_spacy()
        if nlp:
            try:
                doc = nlp(ex_text)
                for tok in doc:
                    if tok.text.lower() in t_forms or tok.lemma_.lower() == last_t:
                        # Reject if another preposition immediately follows `tok` (`rise to the top of`)
                        if tok.i + 1 < len(doc) and doc[tok.i + 1].text.lower() in _other_preps:
                            continue
                        for ch in tok.children:
                            if ch.dep_ == "prep" and ch.i > tok.i and ch.text.lower() == p_l:
                                return True
            except Exception:
                pass
        return False

    @classmethod
    def _find_target_span_in_doc(
        cls,
        doc: Any,
        target_str: str,
        base_str: Optional[str] = None,
        t_forms: Optional[Set[str]] = None,
    ) -> Tuple[Optional[int], Optional[int], Optional[Any]]:
        """
        Locates `target_str` (either a single token or a hyphenated compound like `brand-new`,
        `world-class`, `in-person`, `real-life`) inside a spaCy `Doc`.
        Returns `(start_i, end_i, head_tok)` where `doc[start_i:end_i]` is the full surface span
        and `head_tok` is the syntactic head token of the target in `doc`.
        """
        if doc is None or not target_str:
            return None, None, None
        ft_low = target_str.strip().lower()
        bw_low = (base_str or ft_low).strip().lower()
        forms = set(t_forms or set()) | {ft_low, bw_low}

        if "-" in ft_low or "-" in bw_low:
            for tok in doc:
                if tok.text.lower() in (ft_low, bw_low) or tok.lemma_.lower() in (ft_low, bw_low):
                    return tok.i, tok.i + 1, tok
            hyph_str = ft_low if "-" in ft_low else bw_low
            parts = [p for p in hyph_str.split("-") if p]
            if len(parts) >= 2:
                span_len = 2 * len(parts) - 1
                for i in range(len(doc) - span_len + 1):
                    matched = True
                    for k, part in enumerate(parts):
                        tok_k = doc[i + 2 * k]
                        if tok_k.text.lower() != part and tok_k.lemma_.lower() != part:
                            matched = False
                            break
                        if k + 1 < len(parts):
                            sep_tok = doc[i + 2 * k + 1]
                            if sep_tok.text not in ("-", "–", "—"):
                                matched = False
                                break
                    if matched:
                        end_i = i + span_len
                        head_tok = doc[end_i - 1]
                        for sub_t in doc[i:end_i]:
                            if sub_t.dep_ == "amod" and sub_t.head.pos_ in ("NOUN", "PROPN"):
                                head_tok = sub_t
                                break
                        return i, end_i, head_tok
            return None, None, None

        for tok in doc:
            if (tok.i > 0 and doc[tok.i - 1].text == "-" and not doc[tok.i - 1].whitespace_) or (
                tok.i + 1 < len(doc) and doc[tok.i + 1].text == "-" and not tok.whitespace_
            ):
                continue
            if tok.text.lower() == ft_low:
                return tok.i, tok.i + 1, tok
        for tok in doc:
            if (tok.i > 0 and doc[tok.i - 1].text == "-" and not doc[tok.i - 1].whitespace_) or (
                tok.i + 1 < len(doc) and doc[tok.i + 1].text == "-" and not tok.whitespace_
            ):
                continue
            if tok.text.lower() in forms or tok.lemma_.lower() == bw_low:
                return tok.i, tok.i + 1, tok
        return None, None, None

    @classmethod
    def extract_sense_pattern_bundles(cls, sense: Dict[str, Any], target_word: str, quote: str = "") -> List[Dict[str, Any]]:
        """
        Extracts atomic (pattern, example, bound_prep) bundles from a locked PedLex sense.
        Prioritizes native atomic pattern_bundles directly extracted from PedLex DOM.
        Falls back to parsing raw patterns while strictly preventing pattern-example desynchronization.
        """
        if not sense:
            return []

        verb_colloc_bundles = cls.extract_sense_verified_noun_verb_collocations(sense, target_word, quote=quote)

        # 1. Native Atomic Bundles (Directly from updated PedLex DB schema)
        native_bundles = list(sense.get("pattern_bundles") or [])
        sense_examples = sense.get("examples") or []
        sense_units = [
            u for u in (sense.get("units") or [])
            if isinstance(u, str) and " " in u.strip()
        ]
        if native_bundles:
            existing_pats_low = {str(nb.get("pattern") or "").strip().lower() for nb in native_bundles}
            for u_str in sense_units:
                if u_str.strip().lower() not in existing_pats_low:
                    native_bundles.append({"pattern": u_str.strip(), "example": None, "source": "sense_unit"})
        if native_bundles:
            out: List[Dict[str, Any]] = []
            t_low = (target_word or "").strip().lower()
            t_vars = cls.orthographic_variants(t_low) if (t_low and hasattr(cls, "orthographic_variants")) else ([t_low] if t_low else [])
            t_low_esc = "(?:" + "|".join(re.escape(v) for v in (t_vars or [t_low])) + ")" if t_low else ""
            for nb in native_bundles:
                raw_pat = (nb.get("pattern") or "").strip()
                if not raw_pat:
                    continue
                m_emb = re.search(r"^(.*?)\s+([A-Z][\w\W]*\b[\.\?!])$", raw_pat)
                if not m_emb:
                    m_etc = re.search(r"^(.*?\betc)\s+([A-Za-z].*\s+.*)$", raw_pat)
                    if m_etc:
                        m_emb = m_etc
                if m_emb:
                    pat = m_emb.group(1).strip()
                    emb_ex = m_emb.group(2).strip()
                else:
                    pat = raw_pat
                    emb_ex = None
                if not pat:
                    continue
                p_clean_search = re.sub(r"\[.*?\]|\(.*?\)", "", pat).strip().lower()
                # Skip bare-NP British/idiomatic prepositional frames (`member of <target>`, `on <target>`,
                # e.g. `member of staff`, `on staff`) when the sense has full-clause examples, because
                # `member of ____` / `on ____` forces an articleless prepositional slot that clashes
                # syntactically with collective noun distractors (`a member of the crew`, `on the committee`).
                if (
                    t_low_esc
                    and re.match(rf"^(?:(?:a\s+)?members?\s+of|on)\s+{t_low_esc}$", p_clean_search)
                    and len(sense_examples) > 0
                ):
                    continue
                inf_valency = bool(re.search(r"\bto\s+do(?:\s+(?:something|somebody|sth|sb))?\b", pat.lower()))
                gerund_valency = bool(re.search(r"\bdoing(?:\s+(?:something|somebody|sth|sb))?\b", pat.lower()))
                p_for_prep = re.sub(r"\bto\s+(?:do(?:\s+something|\s+sth)?|\w+ing)\b", "", p_clean_search)
                _is_adj_sense_p = "adj" in str(sense.get("pos") or "").lower()
                if t_low_esc:
                    p_for_prep = re.sub(rf"\bto\s+{t_low_esc}\b", t_low, p_for_prep)
                    if "verb" in str(sense.get("pos") or "").lower():
                        m_t_pos = re.search(rf"\b{t_low_esc}\b", p_for_prep)
                        if m_t_pos:
                            p_for_prep = p_for_prep[m_t_pos.end():]
                    elif _is_adj_sense_p:
                        # For adjectives, only extract prepositions that immediately follow the target adjective
                        # (or its slash alternative), NEVER prepositions before the NP ('on an unprecedented scale')
                        # or after a modified noun ('in the unlikely event of something', 'a compulsory course of'),
                        # nor 'for'/'of' inside 'it is <adj> (for/of sb) to do', nor tough-movement infinitives ('simple to use').
                        if re.search(rf"\bit\s+is\s+{t_low_esc}\b.*\bto\b", p_clean_search):
                            p_for_prep = ""
                            inf_valency = True
                        else:
                            m_t_adj = re.search(rf"\b{t_low_esc}(?:\s*/\s*[a-z]+)*\b", p_for_prep)
                            if m_t_adj:
                                tail_after_adj = p_for_prep[m_t_adj.end():].strip()
                                m_to_inf_adj = re.match(r"^to\s+([a-z]+)\b", tail_after_adj)
                                if m_to_inf_adj:
                                    w_after_to = m_to_inf_adj.group(1)
                                    if w_after_to not in (
                                        "somebody", "someone", "something", "sb", "sth", "oneself", "one",
                                        "a", "an", "the", "this", "that", "these", "those", "my", "your",
                                        "his", "her", "its", "our", "their", "all", "any", "each", "every",
                                        "other", "others", "another", "most", "many", "much", "few", "both",
                                        "men", "women", "people", "children", "life", "death", "work", "school",
                                    ) and (
                                        w_after_to in ("do", "be", "use", "make", "get", "have", "see", "find", "understand", "learn", "read", "write", "follow", "operate", "manage", "control", "handle", "reach", "remember", "forget", "imagine", "believe", "explain", "solve", "fix", "build", "create", "achieve", "attain", "bear", "tolerate", "resist", "avoid", "prevent", "predict", "measure", "detect", "spot", "hear", "watch", "listen", "eat", "drink", "digest", "swallow", "carry", "lift", "move", "open", "close", "clean", "wash", "wear", "afford", "buy", "sell", "pay", "please", "satisfy", "convince", "persuade", "deal", "live", "talk")
                                        or ("v" in cls._wordnet_pos(w_after_to) and "n" not in cls._wordnet_pos(w_after_to))
                                    ):
                                        inf_valency = True
                                        tail_after_adj = ""
                                m_imm_p = re.match(
                                    r"^((?:(?:on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon)(?:\s*/\s*)?)+)\b",
                                    tail_after_adj,
                                )
                                p_for_prep = m_imm_p.group(1) if m_imm_p else ""
                            else:
                                p_for_prep = ""
                if _is_adj_sense_p:
                    all_preps = re.findall(r"\b(on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon)\b", p_for_prep)
                else:
                    all_preps = re.findall(r"\b(on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon|as)\b", p_for_prep)
                cand_preps: List[str] = []
                for cp in all_preps:
                    if cp not in cand_preps:
                        cand_preps.append(cp)
                bound_prep = cand_preps[0] if cand_preps else None
                prep_dir = "post"
                if bound_prep and t_low_esc and not _is_adj_sense_p:
                    m_tw_p = re.search(rf"\b{t_low_esc}\w*\b", p_for_prep)
                    m_bp_p = re.search(rf"\b{re.escape(bound_prep)}\b", p_for_prep)
                    if m_tw_p and m_bp_p and m_bp_p.start() < m_tw_p.start():
                        prep_dir = "pre"
                matched_nb_ex = nb.get("example") or emb_ex or None
                # If `matched_nb_ex` is missing OR is a verbless NP/PP fragment ('the rise of fascism',
                # 'our only chance of escape'), search `sense_examples` for a complete finite sentence
                # that directionally attests the pattern.
                if (not matched_nb_ex or not cls._is_complete_finite_sentence(matched_nb_ex)) and sense_examples:
                    full_sent_match = None
                    any_sent_match = None
                    for s_ex in sense_examples:
                        s_ex_str = s_ex.get("text") if isinstance(s_ex, dict) else str(s_ex or "")
                        if not s_ex_str or not cls.text_contains_form(s_ex_str, t_low):
                            continue
                        s_ex_l = s_ex_str.lower()
                        attests_pat = False
                        if inf_valency and t_low:
                            attests_pat = bool(re.search(rf"\b{t_low_esc}\w*\b(?:\s+[a-z]+){{0,3}}\s+to\s+[a-z]{{2,}}\b", s_ex_l))
                        elif gerund_valency and t_low:
                            lead_p = bound_prep or "of"
                            attests_pat = bool(re.search(rf"\b{t_low_esc}\w*\b(?:\s+[a-z]+){{0,2}}\s+{re.escape(lead_p)}\s+[a-z]{{2,}}ing\b", s_ex_l))
                        elif cand_preps:
                            attests_pat = any(
                                cls._example_attests_prep_valency(s_ex_str, t_low, cp, prep_dir=prep_dir)
                                for cp in cand_preps
                            )
                        else:
                            branches = cls.clean_and_expand_pattern_slashes(pat) or [pat]
                            for br in branches:
                                br_words = [
                                    w for w in re.split(r"\W+", br.lower())
                                    if w and w not in ("something", "somebody", "someone", "sb", "sth", "etc", "doing", "do")
                                ]
                                if br_words and all(
                                    re.search(rf"\b{re.escape(w)}\b", s_ex_l)
                                    or cls.form_matches(w, s_ex_l)
                                    or any(re.search(rf"\b{re.escape(inf)}\b", s_ex_l) for inf in cls.inflected_forms(w))
                                    for w in br_words
                                ):
                                    attests_pat = True
                                    break
                        if attests_pat:
                            if any_sent_match is None:
                                any_sent_match = s_ex_str
                            if cls._is_complete_finite_sentence(s_ex_str):
                                full_sent_match = s_ex_str
                                break
                    if full_sent_match:
                        matched_nb_ex = full_sent_match
                    elif not matched_nb_ex and any_sent_match:
                        matched_nb_ex = any_sent_match
                if matched_nb_ex and len(cand_preps) > 1:
                    for cp in cand_preps:
                        if cls._example_attests_prep_valency(matched_nb_ex, t_low, cp, prep_dir=prep_dir):
                            bound_prep = cp
                            break
                out.append({
                    "pattern": pat,
                    "example": matched_nb_ex,
                    "prep": bound_prep,
                    "preps": cand_preps,
                    "prep_dir": prep_dir,
                    "inf_valency": inf_valency,
                    "gerund_valency": gerund_valency,
                    "source": nb.get("source", "native_bundle")
                })
            return out + verb_colloc_bundles

        # 2. Fallback for older DB versions: parse flat patterns with exact scoring
        raw_patterns = list(sense.get("patterns") or []) + [
            u for u in sense_units if u not in (sense.get("patterns") or [])
        ]
        examples = sense.get("examples") or []
        bundles: List[Dict[str, Any]] = []
        seen_patterns = set()

        for raw in raw_patterns:
            raw_s = raw.strip()
            if not raw_s:
                continue
            m_emb = re.search(r"^(.*?)\s+([A-Z][\w\W]*\b[\.\?!])$", raw_s)
            if not m_emb:
                m_etc = re.search(r"^(.*?\betc)\s+([A-Za-z].*\s+.*)$", raw_s)
                if m_etc:
                    m_emb = m_etc
            if m_emb:
                clean_pat = m_emb.group(1).strip()
                emb_ex = m_emb.group(2).strip()
            else:
                clean_pat = raw_s
                emb_ex = None

            if clean_pat in seen_patterns:
                continue
            seen_patterns.add(clean_pat)

            p_clean_search = re.sub(r"\[.*?\]|\(.*?\)", "", clean_pat).strip().lower()
            p_for_prep = re.sub(r"\bto\s+(?:do\s+something|\w+ing)\b", "", p_clean_search)
            if "adj" in str(sense.get("pos") or "").lower() and target_word:
                tw_low_fb = target_word.strip().lower()
                tw_vars_fb = cls.orthographic_variants(tw_low_fb) if hasattr(cls, "orthographic_variants") else [tw_low_fb]
                tw_esc_fb = "(?:" + "|".join(re.escape(v) for v in (tw_vars_fb or [tw_low_fb])) + ")"
                if re.search(rf"\bit\s+is\s+{tw_esc_fb}\b.*\bto\b", p_clean_search):
                    p_for_prep = ""
                else:
                    m_t_adj_fb = re.search(rf"\b{tw_esc_fb}(?:\s*/\s*[a-z]+)*\b", p_for_prep)
                    if m_t_adj_fb:
                        tail_fb = p_for_prep[m_t_adj_fb.end():].strip()
                        m_imm_fb = re.match(
                            r"^((?:(?:on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon)(?:\s*/\s*)?)+)\b",
                            tail_fb,
                        )
                        p_for_prep = m_imm_fb.group(1) if m_imm_fb else ""
                    else:
                        p_for_prep = ""
            if "adj" in str(sense.get("pos") or "").lower():
                all_preps = re.findall(r"\b(on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon)\b", p_for_prep)
            else:
                all_preps = re.findall(r"\b(on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon|as)\b", p_for_prep)
            # Deduplicate while preserving order
            cand_preps: List[str] = []
            for cp in all_preps:
                if cp not in cand_preps:
                    cand_preps.append(cp)
            bound_prep = cand_preps[0] if cand_preps else None

            matched_ex = emb_ex
            if not matched_ex:
                # 1. Match 'it [verb] somebody when/how/that'
                m_it = re.search(r"^it\s+(\w+)\s+somebody\s+(when|how|that)", clean_pat.lower())
                if m_it:
                    v_stem = m_it.group(1)
                    conj = m_it.group(2)
                    for ex in examples:
                        if re.search(r"\bit\b", ex.lower()) and v_stem in ex.lower() and re.search(rf"\b{conj}\b", ex.lower()):
                            matched_ex = ex
                            break
                # 2. Direct exact or branch/keyword match of clean_pat
                if not matched_ex:
                    branches = cls.clean_and_expand_pattern_slashes(clean_pat) or [clean_pat]
                    best_ex = None
                    best_match_count = 0
                    for ex in examples:
                        ex_l = ex.lower()
                        if clean_pat.lower() in ex_l:
                            matched_ex = ex
                            break
                        for br in branches:
                            br_words = [w for w in re.split(r"\W+", br.lower()) if w and w not in ("something", "somebody", "sb", "sth", "etc", "doing")]
                            if br_words:
                                matched_words = sum(1 for w in br_words if re.search(rf"\b{re.escape(w)}\b", ex_l) or cls.form_matches(w, ex_l))
                                # Also check morphological inflections of target word in example
                                if matched_words < len(br_words):
                                    matched_words = sum(
                                        1 for w in br_words
                                        if re.search(rf"\b{re.escape(w)}\b", ex_l)
                                        or any(re.search(rf"\b{re.escape(inf)}\b", ex_l) for inf in cls.inflected_forms(w))
                                    )
                                if matched_words == len(br_words) and matched_words > best_match_count:
                                    best_match_count = matched_words
                                    best_ex = ex
                    if not matched_ex and best_ex:
                        matched_ex = best_ex

                # 3. Match gerund 'doing something'
                if not matched_ex and "doing something" in clean_pat.lower():
                    prefix = clean_pat.lower().replace("doing something", "").strip()
                    for ex in examples:
                        if prefix in ex.lower() and re.search(r"\b\w+ing\b", ex.lower()):
                            matched_ex = ex
                            break
                # 4. Match infinitive 'to do something'
                if not matched_ex and "to do something" in clean_pat.lower():
                    prefix = clean_pat.lower().replace("to do something", "").strip()
                    for ex in examples:
                        if prefix in ex.lower() and re.search(r"\bto\s+\w+\b", ex.lower()):
                            matched_ex = ex
                            break

            # Synchronize bound_prep with the preposition actually attested in matched_ex if slash alternatives exist
            if matched_ex and len(cand_preps) > 1:
                ex_l = matched_ex.lower()
                for cp in cand_preps:
                    if re.search(rf"\b{re.escape(cp)}\b", ex_l):
                        bound_prep = cp
                        break

            bundles.append({
                "pattern": clean_pat,
                "example": matched_ex,
                "prep": bound_prep,
                "preps": cand_preps,
                "inf_valency": "to do something" in clean_pat.lower(),
                "gerund_valency": "doing something" in clean_pat.lower(),
            })
        return bundles + verb_colloc_bundles

    @classmethod
    def pick_atomic_pattern_bundle(
        cls,
        sense: Optional[Dict[str, Any]],
        target_word: str,
        quote: str = "",
        preferred_anchor: Optional[str] = None,
        preferred_pattern: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Selects the single best atomic (pattern, example, prep) bundle from a locked sense.
        Guarantees that the pattern and its illustrative example are 100% harmonized from
        the exact same dictionary sense.
        """
        if not sense:
            return None
        bundles = cls.extract_sense_pattern_bundles(sense, target_word, quote=quote)
        if not bundles:
            return None

        tw_l = target_word.lower()
        q_l = (quote or "").lower()
        pref_pat_norm = re.sub(r"[\*\s]+", " ", str(preferred_pattern or "")).strip().lower()
        is_verb_sense = "verb" in str(sense.get("pos") or "").lower()
        is_adj_sense = "adj" in str(sense.get("pos") or "").lower()
        is_noun_sense = "noun" in str(sense.get("pos") or "").lower()
        quote_has_dobj_v = False
        quote_verb_preps: Set[str] = set()
        quote_adj_is_attributive = "only before noun" in str(sense.get("grammar") or "").lower()
        if is_verb_sense and quote and " " not in tw_l:
            try:
                nlp = cls.get_spacy()
                if nlp:
                    doc_q_pat = nlp(quote)
                    t_inf_set = {tw_l} | set(cls.inflected_forms(tw_l))
                    for tok_q in doc_q_pat:
                        if tok_q.text.lower() in t_inf_set or tok_q.lemma_.lower() == tw_l:
                            for ch in tok_q.children:
                                if ch.dep_ in ("dobj", "obj", "nsubjpass", "auxpass"):
                                    quote_has_dobj_v = True
                                elif ch.dep_ == "prep" and ch.i > tok_q.i:
                                    quote_verb_preps.add(ch.text.lower())
                            if not quote_has_dobj_v and tok_q.tag_ == "VBN" and tok_q.dep_ in ("acl", "amod"):
                                quote_has_dobj_v = True
                            if quote_has_dobj_v or quote_verb_preps:
                                break
            except Exception:
                pass
        elif is_adj_sense and quote and not quote_adj_is_attributive:
            try:
                nlp = cls.get_spacy()
                if nlp:
                    doc_q_pat = nlp(quote)
                    _, _, t_q_tok = cls._find_target_span_in_doc(doc_q_pat, tw_l)
                    if t_q_tok is not None:
                        has_q_prep_a = any(ch.dep_ == "prep" and ch.i > t_q_tok.i for ch in t_q_tok.children)
                        if t_q_tok.dep_ == "amod" and t_q_tok.head.pos_ in ("NOUN", "PROPN") and not has_q_prep_a:
                            quote_adj_is_attributive = True
            except Exception:
                pass

        has_explicit_gramexa_prep = any(
            str(bx.get("source") or "") == "gramexa" and bool(bx.get("prep") or bx.get("preps"))
            for bx in bundles
        )
        scored: List[Tuple[int, int, Dict[str, Any]]] = []
        for b_idx, b in enumerate(bundles):
            pat = b["pattern"]
            ex = b["example"]
            if ex and cls._is_dirty_example(ex):
                ex = ""
            prep = b.get("prep")
            cand_preps = b.get("preps") or ([prep] if prep else [])
            b_src = str(b.get("source") or "")
            score = 0

            # Absolute filter / priority: Target word presence
            # Genuine valency patterns contain the target headword or its inflections.
            # Idioms like 'got on his nerves' under 'annoy' do NOT contain 'annoy' and must not hijack the item!
            has_tw = bool(re.search(rf"\b{re.escape(tw_l)}\w*\b", pat.lower()))
            if " " in tw_l and not has_tw:
                tw_parts = [
                    p for p in re.findall(r"[a-z]+", tw_l)
                    if p not in ("s", "sb", "sth", "somebody", "something", "one", "ones", "oneself", "your", "his", "her", "their", "my", "our", "its")
                ]
                if not all(cls.text_contains_form(pat, p) for p in tw_parts):
                    continue
                if len(tw_parts) >= 2:
                    p_toks = re.findall(r"[a-z]+", pat.lower())
                    f_set = {tw_parts[0]} | set(cls.inflected_forms(tw_parts[0]))
                    l_set = {tw_parts[-1]} | set(cls.inflected_forms(tw_parts[-1]))
                    _valid_mw_pat = False
                    _extra_particles = {
                        "out", "in", "up", "down", "off", "on", "away", "back", "over", "into",
                        "from", "with", "for", "to", "of", "at", "by", "about", "against", "through", "around", "aside", "apart"
                    } - set(tw_parts)
                    for i_f, tk_f in enumerate(p_toks):
                        if tk_f in f_set:
                            for i_l in range(i_f + 1, min(len(p_toks), i_f + len(tw_parts) + 3)):
                                if p_toks[i_l] in l_set:
                                    mid_w = set(p_toks[i_f + 1 : i_l]) - set(tw_parts)
                                    if not (mid_w & _extra_particles):
                                        _valid_mw_pat = True
                                        break
                        if _valid_mw_pat:
                            break
                    if not _valid_mw_pat:
                        continue
            if has_tw:
                score += 50
            else:
                score -= 30

            # Source tier bonus/guard: `gramexa` is the explicit syntactic valency frame;
            # `colloinexa` coordinate binomials (`weird and wonderful`) without quote attestation or example must not hijack general items.
            if b_src in ("gramexa", "sense_unit"):
                score += 25 + max(0, 18 - b_idx * 6)
            elif b_src == "colloinexa":
                m_coord = re.match(rf"^(?:{re.escape(tw_l)}\w*\s+and\s+([a-z]+)|([a-z]+)\s+and\s+{re.escape(tw_l)}\w*)$", pat.strip().lower())
                if m_coord:
                    partner_w = m_coord.group(1) or m_coord.group(2)
                    if partner_w and not re.search(rf"\b{re.escape(partner_w)}\b", q_l) and not ex:
                        score -= 90

            # Check if the passage quote directly attests `target_word + prep` (e.g. 'masquerading as')
            quote_adj_preps = [
                cp for cp in cand_preps
                if cp and re.search(rf"\b{re.escape(tw_l)}\w*\s+{re.escape(cp.lower())}\b", q_l)
            ]

            # Instance-Level Transitivity Alignment Guard:
            # If the quote uses a verb transitively with a direct object (`riding a car`, `impacts some human needs`)
            # and does NOT attest `target_word + prep`, penalize bare intransitive `V + prep` bundles (`ride in/on`, `impact on/upon`)
            # that have no object slot between the verb and preposition.
            if quote_has_dobj_v and cand_preps and not quote_adj_preps:
                pat_no_opt = re.sub(r"\[.*?\]|\(.*?\)", "", pat).strip().lower()
                _is_bare_intrans_prep_pat = any(
                    bool(re.search(rf"\b{re.escape(tw_l)}\w*\s+(?:[a-z]+/)*{re.escape(cp.lower())}\b", pat_no_opt))
                    for cp in cand_preps if cp
                )
                _attested_in_quote_v_preps = any(cp and cp.lower() in quote_verb_preps for cp in cand_preps)
                if (
                    _is_bare_intrans_prep_pat
                    and not _attested_in_quote_v_preps
                    and not (preferred_anchor and any(cp.lower() == preferred_anchor.lower() for cp in cand_preps))
                ):
                    score -= 55
                elif (
                    any(tok_o in pat_no_opt for tok_o in ("something", "somebody", "someone", "sb", "sth", "importance", "significance", "attention"))
                    and (not cand_preps or any(re.search(rf"\b{re.escape(cp)}\b", q_l) for cp in cand_preps if cp))
                ):
                    score += 30
            elif is_adj_sense and quote_adj_is_attributive and not quote_adj_preps:
                # If the passage quote uses the adjective attributively (`a diplomatic move`, `identical rooms`, `invaluable experience`, `simple methods`, `a beloved national hero`)
                # without a governed preposition, skip predicative preposition/infinitive patterns (`identical in`, `invaluable in`, `simple to use`, `beloved of`)
                # unless `preferred_anchor` explicitly requests that preposition, and boost `Adj + Noun` collocation patterns (`earnest voice/request`).
                if cand_preps or b.get("inf_valency") or b.get("gerund_valency"):
                    if not (preferred_anchor and any(cp.lower() == preferred_anchor.lower() for cp in cand_preps)):
                        continue
                else:
                    score += 35

            # Massive bonus if bundle contains an authentic illustrative example (especially a complete finite sentence)
            if ex:
                if cls._is_complete_finite_sentence(ex):
                    score += 55
                else:
                    score -= 20
            elif quote_adj_preps:
                # Directly attested immediately after target word in passage quote: do NOT penalize
                score += 20
            elif cand_preps:
                # If pattern claims a bound preposition (e.g. 'identical in') but has NO matching example in the sense,
                # penalize heavily so it doesn't pair with a non-prepositional fallback sentence ('four identical houses')!
                score -= 35

            # Infinitive / Gerund shell-noun or verb valency alignment with quote / preferred_anchor
            b_prep_dir = b.get("prep_dir", "post")
            if b.get("inf_valency"):
                if (
                    (preferred_anchor and preferred_anchor.lower() == "to")
                    or re.search(rf"\b{re.escape(tw_l)}\w*\b(?:\s+[a-z]+){{0,3}}\s+to\s+[a-z]{{2,}}\b", q_l)
                ):
                    score += 65
            elif b.get("gerund_valency"):
                lead_p = prep or "of"
                if re.search(rf"\b{re.escape(tw_l)}\w*\b(?:\s+[a-z]+){{0,2}}\s+{re.escape(lead_p)}\s+[a-z]{{2,}}ing\b", q_l):
                    score += 65

            # Generic post-nominal `noun + of` (e.g. `reminder of something`) is the weakest genitive frame
            # and prone to semantic double-keys (`reminder of` vs `memory of`). When the same noun sense
            # also offers a stronger construction (`reminder that...`, `to [verb]`, or a non-`of` prep),
            # gently deprioritize bare `of` unless `quote` or `preferred_anchor` explicitly attests `of`.
            if (
                is_noun_sense
                and b_prep_dir == "post"
                and cand_preps == ["of"]
                and not b.get("gerund_valency")
                and not quote_adj_preps
                and not (preferred_anchor and preferred_anchor.lower() == "of")
            ):
                score -= 25

            # Quote / preferred_anchor alignment: if curriculum quote or anchor uses one of the bundle's prepositions
            if preferred_anchor and any(cp.lower() == preferred_anchor.lower() for cp in cand_preps):
                if not ex or cls._example_attests_prep_valency(ex, tw_l, preferred_anchor.lower(), prep_dir=b_prep_dir):
                    score += 40
                    b = dict(b, prep=preferred_anchor.lower())
                    prep = b["prep"]
                else:
                    score -= 25
            elif quote_adj_preps:
                for cp in quote_adj_preps:
                    if not ex or cls._example_attests_prep_valency(ex, tw_l, cp.lower(), prep_dir=b_prep_dir):
                        score += 55
                        b = dict(b, prep=cp.lower())
                        prep = b["prep"]
                        break
            elif quote_verb_preps and any(cp and cp.lower() in quote_verb_preps for cp in cand_preps):
                for cp in cand_preps:
                    if cp and cp.lower() in quote_verb_preps and (
                        not ex or cls._example_attests_prep_valency(ex, tw_l, cp.lower(), prep_dir=b_prep_dir)
                    ):
                        score += 55
                        b = dict(b, prep=cp.lower())
                        prep = b["prep"]
                        break
            elif any(re.search(rf"\b{re.escape(cp)}\b", q_l) for cp in cand_preps):
                for cp in cand_preps:
                    if re.search(rf"\b{re.escape(cp)}\b", q_l) and (
                        not ex or cls._example_attests_prep_valency(ex, tw_l, cp.lower(), prep_dir=b_prep_dir)
                    ):
                        score += 35
                        b = dict(b, prep=cp)
                        prep = cp
                        break
            # General prepositional valency bonus
            if prep:
                score += 10
            # Optional trailing particle in parentheses (e.g. `join (A and B) (up)`):
            # prefer canonical unconditional patterns (`join A to/onto B`, `join A and B together`).
            if re.search(r"\((?:up|down|out|in|on|off|away|back)\)", pat, re.IGNORECASE):
                score -= 35
            # Sense-verified `Verb + a/an + <noun>` collocation bonus (beats bare `noun + of` frames like `loan of`),
            # EXCEPT when the dictionary already provides an explicit `gramexa` prepositional pattern (e.g. `stranger to somebody`)
            # so example-derived left-verb frames (`remain a stranger`) do not drop the core preposition.
            if b.get("verb_anchor"):
                if b.get("from_quote_verb") or (preferred_anchor and b["verb_anchor"].lower() == preferred_anchor.lower()):
                    score += 55 if not has_explicit_gramexa_prep else 10
                elif b.get("from_sense_example"):
                    score += 40 if not has_explicit_gramexa_prep else -15
                else:
                    score += 5
                if ex and not has_explicit_gramexa_prep and re.search(rf"\b(?:a|an)\b[^.?!;]*\b{re.escape(tw_l)}\b", ex.lower()):
                    score += 10
            # Curriculum Pattern alignment & canonical dictionary order priority
            if pref_pat_norm and re.sub(r"[\*\s]+", " ", pat).strip().lower() == pref_pat_norm:
                score += 25
            if b_idx == 0:
                score += 10
            elif b_idx == 1:
                score += 5
            # Syntactic valency frames (gerunds, infinitives, complement clauses)
            if any(v in pat.lower() for v in ("doing something", "to do something", "somebody when", "somebody that", "somebody how")):
                score += 20 if b_idx < 5 else 8
            # Clean length preference (compact, high-utility frames)
            p_len = len(re.sub(r"\[.*?\]|\(.*?\)", "", pat).strip())
            if 5 <= p_len <= 35:
                score += 5

            # Adjective Collocation Pattern Head Noun CEFR Gate:
            # If an adjective pattern bundle modifies an overly difficult noun (e.g. 'compulsory redundancies' C2 vs B2),
            # penalize it so familiar/accessible collocations (e.g. 'compulsory education' A2) take precedence.
            if is_adj_sense and not cand_preps:
                _non_t_words = [w for w in re.findall(r"[a-z]+", pat.lower()) if w != tw_l and w not in cls._ANCHOR_STOPWORDS]
                if _non_t_words:
                    _cefr_rank_map = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
                    _t_cefr_rank = _cefr_rank_map.get(cls.get_word_cefr(tw_l) or "B1", 3)
                    _min_w_rank = min((_cefr_rank_map.get(cls.get_word_cefr(w) or "B1", 3) for w in _non_t_words), default=_t_cefr_rank)
                    _max_w_rank = max((_cefr_rank_map.get(cls.get_word_cefr(w) or "B1", 3) for w in _non_t_words), default=_t_cefr_rank)
                    if _min_w_rank <= _t_cefr_rank:
                        score += 35
                    elif _max_w_rank > _t_cefr_rank:
                        score -= 50

            scored.append((score, b_idx, b))

        scored.sort(key=lambda x: (x[0], -x[1], -len(x[2]["pattern"])), reverse=True)
        if not scored or scored[0][0] < 0:
            return None
        best_b = scored[0][2]
        # Do not return a preposition-claiming pattern that lacks any example AND is not attested in the quote
        if best_b.get("prep") and not best_b.get("example"):
            if not any(re.search(rf"\b{re.escape(cp)}\b", q_l) for cp in (best_b.get("preps") or [best_b["prep"]])):
                return None
        return best_b
