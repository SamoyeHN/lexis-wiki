"""
Deterministic vocabulary extraction pipeline, verbatim surface matching, and video vocabulary.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from librarian.config import config

logger = logging.getLogger("librarian.linguistics")


class ExtractionVocabExtractorMixin:
    @classmethod
    def _rerank_vocab_candidates_via_llm(
        cls,
        text: str,
        candidates: List[Dict[str, Any]],
        target_count: int,
        *,
        passage_cefr: Optional[str] = None,
        enable_llm_selection: Optional[bool] = None,
        syllabus_priority: bool = False,
        syllabus_expressions: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Select the most pedagogically valuable targets from a symbolic recall pool via 1 batched LLM call."""
        if not candidates or len(candidates) <= target_count:
            return candidates
        if enable_llm_selection is False:
            return candidates
        if enable_llm_selection is None:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                return candidates
            if not bool(config.get("enable_llm_vocab_selection", True)):
                return candidates

        eff_cefr = str(passage_cefr or cls.get_current_passage_cefr() or "").strip().upper() or "B1"
        want_n = min(len(candidates), target_count + 5)
        _, sent_pool_rr = cls.tokenize_and_index_sentences(text)
        if sent_pool_rr:
            numbered_passage = "\n".join(f"[{sid_p}] {s_txt}" for sid_p, s_txt in sent_pool_rr.items())
        else:
            numbered_passage = text or ""

        syllabus_block = ""
        syllabus_rule = ""
        if syllabus_priority:
            syl_words = [
                str(c.get("word") or "").strip()
                for c in candidates
                if c.get("is_syllabus") and str(c.get("word") or "").strip()
            ]
            clean_se = [str(x).strip() for x in (syllabus_expressions or []) if str(x).strip()]
            parts_s = []
            if syl_words:
                parts_s.append("SYLLABUS WORDS:\n" + ", ".join(syl_words))
            if clean_se:
                parts_s.append("SYLLABUS EXPRESSIONS:\n" + "\n".join(f"- {se}" for se in clean_se))
            if parts_s:
                syllabus_block = "\n\n" + "\n\n".join(parts_s)
                syllabus_rule = (
                    "- Prioritize SYLLABUS WORDS and SYLLABUS EXPRESSIONS in your classification, assigning \"testable\" only when suitable for CEFR "
                    f"{eff_cefr} proficiency MCQ and \"domain\" for passage-specific technical terms or proper nouns.\n"
                )

        sys_prompt = (
            "You are an experienced ESL curriculum designer curating vocabulary from a reading passage for BOTH a study Wiki and a proficiency Quiz.\n"
            f"Classify up to {want_n + 6} high-value items verbatim from the passage using overlapping role tags from [\"pedagogical\", \"testable\", \"domain\"]:\n"
            "- \"pedagogical\": worth teaching and explaining in the study Wiki for this passage.\n"
            f"- \"testable\": suitable for a CEFR {eff_cefr} vocabulary multiple-choice quiz (contextual semantic or collocational discrimination appropriate for {eff_cefr} learners, up to i+1; avoid trivial concrete nouns, obscure jargon, and advanced/literary words well above {eff_cefr}, tagging those \"pedagogical\" instead).\n"
            "- \"domain\": passage-specific technical term, specialized concept, or proper noun needed to understand the topic (provide a concise contextual \"gloss\").\n"
            "- Overlap among \"pedagogical\", \"testable\", and \"domain\" is allowed whenever an item genuinely serves multiple roles (1, 2, or all 3 tags).\n"
            "- For each item, give \"item\" (verbatim from the passage), \"sid\" (the [S-#] sentence ID where it appears), \"roles\" (non-empty array), and \"gloss\" (empty string unless specialized/domain).\n"
            f"{syllabus_rule}"
            "- NEVER invent words or phrases that do not appear in the passage.\n"
            'Return ONLY valid JSON: {"items": [{"item": "...", "sid": "S-1", "roles": ["pedagogical", "testable"], "gloss": ""}]}'
        )
        user_prompt = f"PASSAGE:\n{numbered_passage[:8000]}{syllabus_block}"
        try:
            from librarian.llm import LLMClient

            llm = LLMClient()
            resp = llm.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                task_name="vocab_selection_rerank",
                json_mode=True,
            )
            if isinstance(resp, str):
                resp = json.loads(resp)
        except Exception as exc:
            logger.warning(f"LLM vocab selection rerank skipped (fallback to symbolic): {exc}")
            return candidates

        if not isinstance(resp, dict):
            return candidates

        raw_items_v3 = resp.get("items")
        raw_core = resp.get("core_testable")
        raw_legacy = resp.get("selected")
        raw_domain = resp.get("domain_glossary")
        used_three_class = isinstance(raw_items_v3, list)
        if used_three_class:
            valid_roles = {"pedagogical", "testable", "domain"}
            parsed_core_v3: List[Dict[str, Any]] = []
            parsed_domain_v3: List[Dict[str, Any]] = []
            for entry_v3 in raw_items_v3:
                if not isinstance(entry_v3, dict):
                    continue
                item_txt = str(entry_v3.get("item") or entry_v3.get("word") or "").strip()
                if not item_txt:
                    continue
                raw_roles = entry_v3.get("roles")
                if isinstance(raw_roles, list):
                    norm_roles = [str(r).strip().lower() for r in raw_roles if str(r).strip().lower() in valid_roles]
                elif isinstance(raw_roles, str) and raw_roles.strip().lower() in valid_roles:
                    norm_roles = [raw_roles.strip().lower()]
                else:
                    norm_roles = []
                # Deduplicate while preserving order
                norm_roles = list(dict.fromkeys(norm_roles))
                if not norm_roles:
                    norm_roles = ["pedagogical"]
                role_set = set(norm_roles)
                gloss_txt = str(entry_v3.get("gloss") or entry_v3.get("definition") or "").strip()
                if "domain" in role_set and "testable" not in role_set:
                    parsed_domain_v3.append({"term": item_txt, "gloss": gloss_txt})
                else:
                    mapped_tier = "core_testable" if "testable" in role_set else "pedagogical_only"
                    e_copy = dict(entry_v3)
                    e_copy["_quiz_tier"] = mapped_tier
                    e_copy["_vocab_roles"] = norm_roles
                    parsed_core_v3.append(e_copy)
            raw_core = parsed_core_v3
            if isinstance(raw_domain, list):
                raw_domain = parsed_domain_v3 + raw_domain
            else:
                raw_domain = parsed_domain_v3
        elif not isinstance(raw_core, list) and not isinstance(raw_legacy, list):
            return candidates

        by_word: Dict[str, Dict[str, Any]] = {}
        for c in candidates:
            wl = str(c.get("word") or "").strip().lower()
            if wl and wl not in by_word:
                by_word[wl] = c

        def _locate_quote_for_term(term_str: str) -> Tuple[str, str]:
            t_low = re.sub(r"\s*\.\.\.\s*|\s*\[.*?\]\s*", " ", term_str.lower()).strip()
            t_low = re.sub(r"\s+\b(?:something|somebody|sth|sb)\b\s*$", "", t_low, flags=re.IGNORECASE).strip()
            _loc_skip = {"something", "somebody", "sth", "sb", "yourself", "oneself"}
            toks = [t for t in re.findall(r"[a-z]+", t_low) if len(t) >= 3 and t not in _loc_skip]
            if len(toks) == 1:
                forms_1 = cls.inflected_forms(toks[0]) | {toks[0]}
                for sid_s, sent_s in sent_pool_rr.items():
                    if any(re.search(rf"\b{re.escape(f)}\b", sent_s, re.IGNORECASE) for f in forms_1):
                        return sid_s, sent_s
            for sid_s, sent_s in sent_pool_rr.items():
                s_low = sent_s.lower()
                if t_low and t_low in s_low:
                    return sid_s, sent_s
                if toks and all(
                    any(re.search(rf"\b{re.escape(f)}\b", s_low) for f in (cls.inflected_forms(tk) | {tk}))
                    for tk in toks[:3]
                ):
                    return sid_s, sent_s
            return "", ""

        def _resolve_sid_quote(raw_sid: str, term_str: str, headword: str = "") -> Tuple[str, str]:
            sid_norm = str(raw_sid or "").strip().strip("[]").upper()
            if sid_norm.isdigit():
                sid_norm = f"S-{sid_norm}" if f"S-{sid_norm}" in sent_pool_rr else f"S{sid_norm}"
            elif sid_norm not in sent_pool_rr:
                m_snum = re.match(r"^S-?(\d+)$", sid_norm)
                if m_snum:
                    for _alt_sid in (f"S-{m_snum.group(1)}", f"S{m_snum.group(1)}"):
                        if _alt_sid in sent_pool_rr:
                            sid_norm = _alt_sid
                            break
            if sid_norm and sid_norm in sent_pool_rr:
                cand_sent = sent_pool_rr[sid_norm]
                cand_low = cand_sent.lower()
                _skip_sid = {"something", "somebody", "sth", "sb", "yourself", "oneself"}
                _check_words = []
                for _src_s in (term_str, headword):
                    for _tk in re.findall(r"[a-z]+", str(_src_s or "").lower()):
                        if len(_tk) >= 3 and _tk not in _skip_sid and _tk not in _check_words:
                            _check_words.append(_tk)
                if term_str and term_str.lower() in cand_low:
                    return sid_norm, cand_sent
                if _check_words and any(
                    any(re.search(rf"\b{re.escape(f)}\b", cand_low) for f in (cls.inflected_forms(_w) | {_w}))
                    for _w in _check_words[:3]
                ):
                    return sid_norm, cand_sent
            return _locate_quote_for_term(term_str)

        def _validated_llm_pos(raw_pos: str, word_str: str) -> Optional[str]:
            p_raw = str(raw_pos or "").strip().lower()
            if not p_raw:
                return None
            p_map = {
                "n": "noun", "noun": "noun",
                "v": "verb", "verb": "verb",
                "a": "adjective", "adj": "adjective", "adjective": "adjective",
                "adv": "adverb", "adverb": "adverb",
                "prep": "preposition", "preposition": "preposition",
                "conj": "conjunction", "conjunction": "conjunction",
                "phrasal verb": "phrasal verb", "phrasal_verb": "phrasal verb",
                "idiom": "idiom",
                "set phrase": "set phrase", "phrase": "phrase",
            }
            p_norm = p_map.get(p_raw)
            if not p_norm or " " in word_str or p_norm in ("phrasal verb", "idiom", "set phrase", "phrase"):
                return None
            ent = cls.get_ldoce_entry(word_str.lower()) or {}
            if not ent:
                return None
            pos_pool: List[str] = []
            if ent.get("pos"):
                pos_pool.append(str(ent.get("pos")).lower())
            if isinstance(ent.get("pos_all"), list):
                pos_pool.extend(str(p).lower() for p in ent.get("pos_all") if p)
            elif isinstance(ent.get("pos_all"), str):
                pos_pool.extend(str(p).lower() for p in re.split(r"[|,;/]", ent.get("pos_all")) if p.strip())
            if isinstance(ent.get("all_poses"), list):
                pos_pool.extend(str(p).lower() for p in ent.get("all_poses") if p)
            for _s in (ent.get("senses") or []):
                if _s.get("pos"):
                    pos_pool.append(str(_s.get("pos")).lower())
            if p_norm == "verb":
                return "verb" if any("verb" in p and "adverb" not in p for p in pos_pool) else None
            if p_norm == "adjective":
                return "adjective" if any("adj" in p for p in pos_pool) else None
            if p_norm == "adverb":
                return "adverb" if any("adv" in p for p in pos_pool) else None
            return p_norm if any(p.startswith(p_norm[:4]) for p in pos_pool) else None

        def _match_pedlex_subblock(blocks: List[Dict[str, Any]], query_pat: str, fallback_item: str) -> Optional[Dict[str, Any]]:
            if not blocks:
                return None
            _stop_m = {"somebody", "something", "yourself", "oneself", "sb", "sth", "your", "one's", "a", "an", "the"}
            q_raw = re.sub(r"[’']", "'", f"{query_pat} {fallback_item}".lower())
            q_toks = {t for t in re.findall(r"[a-z]+", q_raw) if t not in _stop_m and len(t) >= 2}
            best_b, best_ov = None, 0
            for blk in blocks:
                if not isinstance(blk, dict) or not blk.get("senses"):
                    continue
                b_ph = re.sub(r"[’']", "'", str(blk.get("phrase") or "").lower())
                b_toks = {t for t in re.findall(r"[a-z]+", b_ph) if t not in _stop_m and len(t) >= 2}
                if not b_toks:
                    continue
                ov = len(q_toks & b_toks)
                if ov >= len(b_toks) and ov > best_ov:
                    best_ov = ov
                    best_b = blk
                elif ov > best_ov and ov >= max(2, len(b_toks) - 1):
                    best_ov = ov
                    best_b = blk
            return best_b

        def _canonicalize_oald_phrase(raw_ph: str, passage_item: str) -> str:
            ph = re.sub(r"[’]", "'", str(raw_ph or "")).strip()
            p_low = passage_item.lower()
            if "|" in ph:
                branches: List[str] = []
                for b in ph.split("|"):
                    bc = re.sub(r"\([^)]*\)", " ", b)
                    bc = re.sub(r"^(?:…|\.{2,}|[,;:])+\s*|\s*(?:…|\.{2,}|[,;:])+$", "", bc).strip()
                    bc = re.sub(r"\s+\b(?:something|somebody|sth|sb)\b\s*$", "", bc, flags=re.IGNORECASE).strip()
                    bc = re.sub(r"\s+", " ", bc).strip()
                    if bc:
                        branches.append(bc)
                if branches:
                    matched_b = next(
                        (b for b in branches if re.search(rf"\b{re.escape(b.lower())}\b", p_low)),
                        None,
                    )
                    ph = matched_b if matched_b else min(branches, key=len)
            ph = re.sub(r"\([^)]*\)", " ", ph).strip()
            ph = re.sub(r"\b(?:your|my|his|her|their)/(?:somebody's|someone's|one's)\b", "one's", ph, flags=re.IGNORECASE)
            ph = re.sub(r"\b(?:somebody's|someone's)/(?:your|my|his|her|their)\b", "one's", ph, flags=re.IGNORECASE)
            ph = re.sub(r"\b(?:somebody's|someone's|your)\b", "one's", ph, flags=re.IGNORECASE)

            def _pick_slash(m: re.Match) -> str:
                opts = [o.strip() for o in m.group(0).split("/") if o.strip()]
                for o in opts:
                    if re.search(rf"\b{re.escape(o.lower())}\b", p_low):
                        return o
                return opts[0] if opts else ""

            ph = re.sub(r"\b[a-zA-Z]+(?:/[a-zA-Z]+)+\b", _pick_slash, ph)
            # Strip leading/trailing OALD ellipsis ('…' / '...') and trailing clause punctuation
            ph = re.sub(r"^(?:…|\.{2,}|[,;:])+\s*|\s*(?:…|\.{2,}|[,;:])+$", "", ph).strip()
            # Strip trailing bare object placeholders (e.g. 'by means of something' -> 'by means of')
            ph = re.sub(r"\s+\b(?:something|somebody|sth|sb)\b\s*$", "", ph, flags=re.IGNORECASE)
            ph = re.sub(r"^(?:…|\.{2,}|[,;:])+\s*|\s*(?:…|\.{2,}|[,;:])+$", "", ph).strip()
            return re.sub(r"\s+", " ", ph).strip()

        def _canonicalize_single_headword(term: str, headword_hint: str = "") -> str:
            t_str = str(term or "").strip()
            if not t_str or " " in t_str or not t_str.islower():
                return t_str
            hw_l = str(headword_hint or "").strip().lower()
            if hw_l and " " not in hw_l and cls.get_ldoce_entry(hw_l):
                return hw_l
            lem = (cls.lemma_of(t_str) or "").strip().lower()
            if lem and lem != t_str:
                ent_t = cls.get_ldoce_entry(t_str)
                is_plural_only = bool(
                    isinstance(ent_t, dict)
                    and any(
                        "plural" in str(s.get("grammar") or "").lower() or "plural" in str(s.get("pos") or "").lower()
                        for s in (ent_t.get("senses") or [])
                        if isinstance(s, dict)
                    )
                )
                if not is_plural_only and (cls.get_ldoce_entry(lem) or ent_t):
                    return lem
            return t_str

        phrase_index = cls._get_phrase_index() if hasattr(cls, "_get_phrase_index") else {}
        _SEP_PRONS = {"it", "them", "him", "her", "me", "us", "you", "one", "oneself", "yourself", "myself", "himself", "herself", "themselves"}
        _PATTERN_PREPS = {"to", "with", "of", "as", "for", "in", "on", "from", "at", "about", "into", "by", "upon", "against", "over"}

        reordered: List[Dict[str, Any]] = []
        picked_lows: Set[str] = set()
        picked_head_atoms: Set[str] = set()
        core_list = raw_core if isinstance(raw_core, list) else raw_legacy
        prev_len = 0
        prev_tier = "core_testable"
        prev_roles: List[str] = []
        for entry in core_list:
            for _it_prev in reordered[prev_len:]:
                _it_prev["quiz_tier"] = prev_tier
                if prev_roles:
                    _it_prev["vocab_roles"] = list(prev_roles)
            prev_len = len(reordered)
            prev_tier = "core_testable"
            prev_roles = []
            if isinstance(entry, dict):
                raw_w = str(entry.get("item") or entry.get("word") or "").strip()
                raw_hw = str(entry.get("headword") or "").strip()
                channel = str(entry.get("channel") or "").strip().lower()
                dict_pat = str(entry.get("dict_pattern") or "").strip()
                raw_sid = str(entry.get("sid") or "").strip()
                raw_llm_pos = str(entry.get("pos") or "").strip()
                prev_tier = str(entry.get("_quiz_tier") or "core_testable").strip()
                if isinstance(entry.get("_vocab_roles"), list):
                    prev_roles = list(entry.get("_vocab_roles"))
            else:
                raw_w = str(entry or "").strip()
                raw_hw = ""
                channel = ""
                dict_pat = ""
                raw_sid = ""
                raw_llm_pos = ""
            wl = raw_w.lower()
            hwl = raw_hw.lower()
            if not wl:
                continue

            if channel == "idiom" and hwl:
                hw_ent = cls.get_ldoce_entry(hwl) or {}
                id_blk = _match_pedlex_subblock(hw_ent.get("idioms") or [], dict_pat, wl)
                if id_blk:
                    id_ph = _canonicalize_oald_phrase(str(id_blk.get("phrase") or wl), wl)
                    id_low = id_ph.lower()
                    if id_low not in picked_lows:
                        m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, hwl)
                        if m_quote:
                            picked_lows.add(id_low)
                            picked_lows.add(hwl)
                            picked_head_atoms.add(hwl)
                            reordered.append({
                                "sid": m_sid,
                                "quote": m_quote,
                                "word": id_ph,
                                "part_of_speech": "idiom",
                                "prelocked_sense": (id_blk.get("senses") or [None])[0],
                                "quiz_tier": "core_testable",
                            })
                            continue

            if channel == "phrasal_verb" and (hwl or (" " in wl)):
                eff_hwl = hwl or wl.split()[0]
                hw_ent = cls.get_ldoce_entry(eff_hwl) or {}
                pv_match_wl = wl
                if not (hw_ent.get("phrasal_verbs") or []):
                    lem_hw = (cls.lemma_of(eff_hwl) or "").strip().lower()
                    if lem_hw and lem_hw != eff_hwl:
                        lem_ent = cls.get_ldoce_entry(lem_hw) or {}
                        if lem_ent.get("phrasal_verbs"):
                            hw_ent = lem_ent
                            eff_hwl = lem_hw
                            w_toks_pv = wl.split()
                            if w_toks_pv:
                                pv_match_wl = f"{lem_hw} {' '.join(w_toks_pv[1:])}".strip()
                pv_blk = _match_pedlex_subblock(hw_ent.get("phrasal_verbs") or [], dict_pat, pv_match_wl)
                if pv_blk:
                    pv_ph = _canonicalize_oald_phrase(str(pv_blk.get("phrase") or pv_match_wl), pv_match_wl)
                    pv_low = pv_ph.lower()
                    if pv_low not in picked_lows:
                        m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, eff_hwl)
                        if m_quote:
                            picked_lows.add(pv_low)
                            picked_head_atoms.add(eff_hwl)
                            _pv_toks = pv_low.split()
                            if _pv_toks:
                                picked_head_atoms.add(_pv_toks[0])
                            reordered.append({
                                "sid": m_sid,
                                "quote": m_quote,
                                "word": pv_ph,
                                "part_of_speech": "phrasal verb",
                                "prelocked_sense": (pv_blk.get("senses") or [None])[0],
                                "quiz_tier": "core_testable",
                            })
                            continue

            if channel == "free_collocation":
                w_norm_fc = re.sub(r"\bone's\b", "somebody's", wl)
                if not (cls.get_ldoce_entry(wl) or cls.get_ldoce_entry(w_norm_fc)):
                    if hwl and cls.get_ldoce_entry(hwl) and (dict_pat or hwl in by_word):
                        if not dict_pat:
                            dict_pat = raw_w
                    else:
                        continue

            if (
                wl in by_word
                and wl not in picked_lows
                and wl not in picked_head_atoms
                and not any(cls.are_same_word_family(wl, pw) for pw in picked_lows)
            ):
                picked_lows.add(wl)
                c_copy = dict(by_word[wl])
                c_copy["quiz_tier"] = "core_testable"
                if raw_sid:
                    _s_id, _s_q = _resolve_sid_quote(raw_sid, wl, hwl or wl)
                    if _s_q:
                        c_copy["sid"] = _s_id
                        c_copy["quote"] = _s_q
                _v_pos = _validated_llm_pos(raw_llm_pos, wl)
                if _v_pos:
                    c_copy["part_of_speech"] = _v_pos
                if dict_pat:
                    c_copy["hint_pattern"] = dict_pat
                reordered.append(c_copy)
                continue

            # For single words not directly in by_word (e.g. inflected 'manipulated'), prefer headword / lemma in by_word
            # before creating a new entry from a PedLex alias.
            if " " not in wl:
                _lem_wl = (cls.lemma_of(wl) or "").strip().lower()
                for _cand_base in (hwl, _lem_wl):
                    if (
                        _cand_base
                        and _cand_base in by_word
                        and _cand_base not in picked_lows
                        and _cand_base not in picked_head_atoms
                        and not any(cls.are_same_word_family(_cand_base, pw) for pw in picked_lows)
                    ):
                        picked_lows.add(_cand_base)
                        c_copy = dict(by_word[_cand_base])
                        c_copy["quiz_tier"] = "core_testable"
                        if raw_sid:
                            _s_id, _s_q = _resolve_sid_quote(raw_sid, wl, _cand_base)
                            if _s_q:
                                c_copy["sid"] = _s_id
                                c_copy["quote"] = _s_q
                        _v_pos = _validated_llm_pos(raw_llm_pos, _cand_base)
                        if _v_pos:
                            c_copy["part_of_speech"] = _v_pos
                        if dict_pat:
                            c_copy["hint_pattern"] = dict_pat
                        reordered.append(c_copy)
                        wl = ""
                        break
                if not wl:
                    continue

            # Check if LLM spotted a multi-word phrase/collocation in the passage backed by PedLex
            w_norm = re.sub(r"\bone's\b", "somebody's", wl)
            w_ent = cls.get_ldoce_entry(wl) or cls.get_ldoce_entry(w_norm)
            if w_ent:
                if " " in wl:
                    w_canon = _canonicalize_oald_phrase(wl, wl).lower()
                else:
                    _ent_hw = str(w_ent.get("word") or w_ent.get("base_word") or "").strip().lower()
                    w_canon = _canonicalize_single_headword(wl, hwl or (_ent_hw if _ent_hw != wl else "")).lower()
                if (
                    w_canon
                    and w_canon not in picked_lows
                    and w_canon not in picked_head_atoms
                    and not any(cls.are_same_word_family(w_canon, pw) for pw in picked_lows)
                ):
                    m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, hwl)
                    if m_quote:
                        picked_lows.add(w_canon)
                        if " " in w_canon:
                            _cw_toks = w_canon.split()
                            if _cw_toks:
                                picked_head_atoms.add(_cw_toks[0])
                            if hwl:
                                picked_head_atoms.add(hwl)
                        _new_pos = _validated_llm_pos(raw_llm_pos, w_canon) or (
                            cls.classify_expression_type(w_canon) or "collocation"
                            if " " in w_canon
                            else str(w_ent.get("pos") or "noun")
                        )
                        reordered.append({
                            "sid": m_sid,
                            "quote": m_quote,
                            "word": w_canon,
                            "part_of_speech": _new_pos,
                            "is_awl": bool(w_ent.get("is_awl")),
                            "quiz_tier": "core_testable",
                        })
                        continue

            # 0-token symbolic phrase/pattern grounding when LLM emits a multi-word span not directly keyed in pedlex.db
            _wl_toks = wl.split()
            if " " in wl and not w_ent and not channel:
                # (a) Separable phrasal verb: 'passed it on' -> 'pass on'
                if len(_wl_toks) == 3 and _wl_toks[1] in _SEP_PRONS:
                    _pv_head = (cls.lemma_of(_wl_toks[0]) or _wl_toks[0]).strip().lower()
                    _pv_cand = f"{_pv_head} {_wl_toks[2]}"
                    if (_pv_cand in phrase_index or cls.get_ldoce_entry(_pv_cand)) and _pv_cand not in picked_lows:
                        m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, _pv_cand)
                        if m_quote:
                            picked_lows.add(_pv_cand)
                            picked_head_atoms.add(_pv_head)
                            reordered.append({
                                "sid": m_sid,
                                "quote": m_quote,
                                "word": _pv_cand,
                                "part_of_speech": "phrasal verb",
                                "quiz_tier": "core_testable",
                            })
                            continue
                # (b) Attested sub-phrase convergence: 'by far the more' -> 'by far', 'within the confines of' -> attested phrase
                #     Require exact `phrase_index` membership (never fuzzy `get_ldoce_entry` redirects like 'make to' / 'nothing to').
                def _pidx_to_pos(pidx_kind: Optional[str]) -> str:
                    if pidx_kind == "phrasal_verb":
                        return "phrasal verb"
                    if pidx_kind in ("idiom", "phrase", "phrase_row", "sense_unit"):
                        return "idiom"
                    return "collocation"

                _matched_sub = ""
                _matched_pos = "phrase"
                for _n_len in range(min(4, len(_wl_toks)), 1, -1):
                    for _s_i in range(0, len(_wl_toks) - _n_len + 1):
                        _sub_toks = _wl_toks[_s_i : _s_i + _n_len]
                        _sub_raw = " ".join(_sub_toks)
                        _sub_lem_h = (cls.lemma_of(_sub_toks[0]) or _sub_toks[0]).strip().lower()
                        _sub_lem = " ".join([_sub_lem_h] + _sub_toks[1:])
                        for _cand_sub in (_sub_raw, _sub_lem):
                            if _cand_sub in phrase_index:
                                _pk = phrase_index.get(_cand_sub)
                                if (
                                    len(_sub_toks) == 2
                                    and _sub_toks[-1] == "to"
                                    and (_s_i + _n_len) < len(_wl_toks)
                                    and _pk != "phrasal_verb"
                                ):
                                    continue
                                _matched_sub = _cand_sub
                                _matched_pos = _pidx_to_pos(_pk)
                                break
                        if _matched_sub:
                            break
                    if _matched_sub:
                        break
                # (b2) 1-modifier-skip phrase recovery: 'depend entirely on' -> 'depend on'
                if not _matched_sub and 3 <= len(_wl_toks) <= 4:
                    for _skip_i in range(1, len(_wl_toks) - 1):
                        _omit_toks = _wl_toks[:_skip_i] + _wl_toks[_skip_i + 1 :]
                        _omit_raw = " ".join(_omit_toks)
                        _omit_lem_h = (cls.lemma_of(_omit_toks[0]) or _omit_toks[0]).strip().lower()
                        _omit_lem = " ".join([_omit_lem_h] + _omit_toks[1:])
                        for _cand_skip in (_omit_raw, _omit_lem):
                            if _cand_skip in phrase_index:
                                _pk = phrase_index.get(_cand_skip)
                                if (
                                    len(_omit_toks) == 2
                                    and _omit_toks[-1] == "to"
                                    and _pk != "phrasal_verb"
                                ):
                                    continue
                                _matched_sub = _cand_skip
                                _matched_pos = _pidx_to_pos(_pk)
                                break
                        if _matched_sub:
                            break
                if _matched_sub and _matched_sub not in picked_lows:
                    m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, _matched_sub)
                    if m_quote:
                        picked_lows.add(_matched_sub)
                        picked_head_atoms.add(_matched_sub.split()[0])
                        reordered.append({
                            "sid": m_sid,
                            "quote": m_quote,
                            "word": _matched_sub,
                            "part_of_speech": _matched_pos,
                            "quiz_tier": "core_testable",
                        })
                        continue
                # (c) word_pattern verb/adj/noun + prep: 'susceptible to' -> 'susceptible', 'regarded as' -> 'regard'
                #     For light-verb frames ('giving any consideration to'), promote the content head noun
                #     ('consideration') instead of downgrading to a bare A1 light verb ('giving').
                _LIGHT_VERBS = {"give", "make", "take", "have", "do", "get", "put", "pay", "set", "keep"}
                _MOD_STOPS = {"a", "an", "the", "any", "no", "some", "much", "many", "more", "most", "little", "few", "great", "full", "close", "due", "such"}
                if 2 <= len(_wl_toks) <= 4 and _wl_toks[-1] in _PATTERN_PREPS:
                    _h0_raw = _wl_toks[0]
                    _h0 = (cls.lemma_of(_h0_raw) or _h0_raw).strip().lower()
                    if _h0 in _LIGHT_VERBS and len(_wl_toks) >= 3:
                        _promoted_lv = False
                        for _mid_tok in _wl_toks[1:-1]:
                            _mt_low = _mid_tok.lower()
                            if _mt_low in _MOD_STOPS or len(_mt_low) < 4:
                                continue
                            _mt_lem = (cls.lemma_of(_mt_low) or _mt_low).strip().lower()
                            for _mt_cand in (_mt_low, _mt_lem):
                                if (
                                    _mt_cand
                                    and _mt_cand not in picked_lows
                                    and _mt_cand not in picked_head_atoms
                                    and not any(cls.are_same_word_family(_mt_cand, pw) for pw in picked_lows)
                                ):
                                    if _mt_cand in by_word:
                                        picked_lows.add(_mt_cand)
                                        c_copy = dict(by_word[_mt_cand])
                                        c_copy["quiz_tier"] = "core_testable"
                                        c_copy["hint_pattern"] = raw_w
                                        _s_id, _s_q = _resolve_sid_quote(raw_sid, wl, _mt_cand)
                                        if _s_q:
                                            c_copy["sid"] = _s_id
                                            c_copy["quote"] = _s_q
                                        reordered.append(c_copy)
                                        _promoted_lv = True
                                        break
                                    _mt_ent = cls.get_ldoce_entry(_mt_cand)
                                    if _mt_ent:
                                        m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, _mt_cand)
                                        if m_quote:
                                            picked_lows.add(_mt_cand)
                                            reordered.append({
                                                "sid": m_sid,
                                                "quote": m_quote,
                                                "word": _mt_cand,
                                                "part_of_speech": str(_mt_ent.get("pos") or "noun"),
                                                "hint_pattern": raw_w,
                                                "quiz_tier": "core_testable",
                                            })
                                            _promoted_lv = True
                                            break
                            if _promoted_lv:
                                break
                        continue
                    _hb_done = False
                    for _hb in (_h0_raw, _h0):
                        if (
                            _hb
                            and _hb not in picked_lows
                            and _hb not in picked_head_atoms
                            and not any(cls.are_same_word_family(_hb, pw) for pw in picked_lows)
                        ):
                            if _hb in by_word:
                                picked_lows.add(_hb)
                                c_copy = dict(by_word[_hb])
                                c_copy["quiz_tier"] = "core_testable"
                                c_copy["hint_pattern"] = raw_w
                                _s_id, _s_q = _resolve_sid_quote(raw_sid, wl, _hb)
                                if _s_q:
                                    c_copy["sid"] = _s_id
                                    c_copy["quote"] = _s_q
                                reordered.append(c_copy)
                                _hb_done = True
                                break
                            _hb_ent = cls.get_ldoce_entry(_hb)
                            if _hb_ent:
                                m_sid, m_quote = _resolve_sid_quote(raw_sid, wl, _hb)
                                if m_quote:
                                    picked_lows.add(_hb)
                                    reordered.append({
                                        "sid": m_sid,
                                        "quote": m_quote,
                                        "word": _hb,
                                        "part_of_speech": str(_hb_ent.get("pos") or ""),
                                        "hint_pattern": raw_w,
                                        "quiz_tier": "core_testable",
                                    })
                                    _hb_done = True
                                    break
                    if _hb_done:
                        continue
                # (d) Drop over-broad unattested multi-word fragments (e.g. 'on a day one month away')
                continue

            # Only fall back to headword when the item is a single word, word_pattern, or 2-word verb/adj+prep
            _hw_pos = str((by_word.get(hwl) or {}).get("part_of_speech") or "").lower()
            _allow_hw_fallback = (
                len(_wl_toks) == 1
                or channel in ("word_pattern", "free_collocation")
                or (len(_wl_toks) == 2 and _hw_pos in ("verb", "adjective"))
            )
            if (
                _allow_hw_fallback
                and hwl
                and hwl not in picked_lows
                and hwl not in picked_head_atoms
                and not any(cls.are_same_word_family(hwl, pw) for pw in picked_lows)
            ):
                if hwl in by_word:
                    picked_lows.add(hwl)
                    c_copy = dict(by_word[hwl])
                    c_copy["quiz_tier"] = "core_testable"
                    if dict_pat:
                        c_copy["hint_pattern"] = dict_pat
                    reordered.append(c_copy)
                elif channel == "word_pattern":
                    hw_ent_wp = cls.get_ldoce_entry(hwl) or {}
                    if hw_ent_wp:
                        m_sid, m_quote = _locate_quote_for_term(hwl)
                        if m_quote:
                            picked_lows.add(hwl)
                            reordered.append({
                                "sid": m_sid,
                                "quote": m_quote,
                                "word": hwl,
                                "part_of_speech": str(hw_ent_wp.get("pos") or ""),
                                "hint_pattern": dict_pat,
                                "quiz_tier": "core_testable",
                            })

        for _it_prev in reordered[prev_len:]:
            _it_prev["quiz_tier"] = prev_tier
            if prev_roles:
                _it_prev["vocab_roles"] = list(prev_roles)

        if not reordered:
            return candidates

        # Stably order core_testable before pedagogical_only when 3-class mode is active
        if used_three_class:
            reordered = (
                [r for r in reordered if r.get("quiz_tier") == "core_testable"]
                + [r for r in reordered if r.get("quiz_tier") != "core_testable"]
            )

        # Lock domain_glossary entries BEFORE tail symbolic backfill so unpicked filler
        # can never steal domain terms (e.g. 'liner', 'lifeboat') into pedagogical_only.
        domain_entries: List[Dict[str, Any]] = []
        if isinstance(raw_domain, list):
            for dg in raw_domain[:8]:
                if not isinstance(dg, dict):
                    continue
                d_term_raw = str(dg.get("term") or dg.get("word") or "").strip()
                d_gloss = str(dg.get("gloss") or dg.get("definition") or "").strip()
                if not d_term_raw:
                    continue
                d_term = _canonicalize_single_headword(d_term_raw)
                d_low = d_term.lower()
                if d_low in picked_lows:
                    continue
                m_sid, m_quote = _locate_quote_for_term(d_term_raw)
                if not m_quote and d_term != d_term_raw:
                    m_sid, m_quote = _locate_quote_for_term(d_term)
                if not m_quote:
                    continue
                picked_lows.add(d_low)
                domain_entries.append({
                    "sid": m_sid,
                    "quote": m_quote,
                    "word": d_term,
                    "part_of_speech": "domain term",
                    "gloss_fallback": d_gloss,
                    "quiz_tier": "domain_glossary",
                })

        # Under 3-class mode, decide backfill purely on non-domain count so domain_glossary
        # terms cannot starve short science passages of a pedagogical_only quiz safety buffer.
        min_non_domain = min(target_count, 10)
        need_backfill = (not used_three_class) or (len(reordered) < min_non_domain)
        if need_backfill:
            tail_default_tier = "pedagogical_only" if used_three_class else "core_testable"
            max_backfill = max(0, min_non_domain + 2 - len(reordered)) if used_three_class else None
            added_backfill = 0
            for c in candidates:
                if max_backfill is not None and added_backfill >= max_backfill:
                    break
                wl = str(c.get("word") or "").strip().lower()
                if (
                    wl not in picked_lows
                    and wl not in picked_head_atoms
                    and not any(cls.are_same_word_family(wl, pw) for pw in picked_lows)
                    and not any(pw.startswith(f"{wl} ") for pw in picked_lows if " " in pw)
                ):
                    c_copy = dict(c)
                    c_copy.setdefault("quiz_tier", tail_default_tier)
                    reordered.append(c_copy)
                    added_backfill += 1

        reordered.extend(domain_entries)
        return reordered

    @classmethod
    def extract_deterministic_vocabulary(
        cls,
        text: str,
        syllabus_vocab: Optional[List[str]] = None,
        syllabus_expressions: Optional[List[str]] = None,
        target_count: int = 20,
        enable_llm_disambiguation: bool = True,
        exclude_words: Optional[Set[str]] = None,
        unit_name: str = "",
        passage_cefr: Optional[str] = None,
        prior_words: Optional[Set[str]] = None,
        prior_word_pos: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Pure Computational Linguistic & Lexicographic Extractor (0 Tokens, 100% Deterministic).
        Extracts academic target vocabulary, locates authentic quoted sentences with Sentence IDs,
        tags contextual Part of Speech via spaCy, and hydrates authoritative definitions & authentic
        corpus examples from PedLex 6th Edition.
        """
        with cls.wsd_log_session(unit_name or "vocabulary"):
            _, pool = cls.tokenize_and_index_sentences(text)
            if not pool:
                return []

            excl_set: Set[str] = {
                re.sub(r'\[.*?\]|\(.*?\)', '', str(ew)).strip().lower()
                for ew in (exclude_words or set())
                if ew
            }
            excl_set.discard("")

            # 1. Determine target words (Syllabus primary + Passage reserve pool for Gate 2 backfill)
            target_candidates: List[Dict[str, Any]] = []
            if syllabus_vocab:
                cleaned_syllabus: List[str] = []
                seen_clean = set(excl_set)
                for w in syllabus_vocab:
                    w_clean = re.sub(r'\[.*?\]|\(.*?\)', '', str(w)).strip().lower()
                    if w_clean and w_clean not in seen_clean:
                        seen_clean.add(w_clean)
                        cleaned_syllabus.append(w_clean)

                # Verbatim Compound Resolution (Passage = Ground Truth):
                # If a bare syllabus word (e.g. 'indulgent', 'confidence', 'prone', 'reflective', 'balance')
                # has zero standalone occurrences in the passage, check if it only appears as a sub-token
                # of a hyphenated compound in the passage (e.g. 'self-indulgent', 'self-confidence', 'waste-prone').
                # Promote the candidate to the verbatim passage compound so Gate 1 & Gate 2 evaluate the true
                # passage word (accepting attested dictionary compounds like 'self-indulgent' / 'self-confidence'
                # and cleanly dropping unattested coinages like 'waste-prone' / 'self-reflective' / 'self-balance').
                if cleaned_syllabus and pool:
                    passage_hyphen_compounds: List[str] = []
                    seen_hyph: Set[str] = set()
                    for _sid, sent in pool.items():
                        for m_hc in re.finditer(r"\b([a-zA-Z]+(?:-[a-zA-Z]+)+)\b", sent):
                            hc = m_hc.group(1).lower()
                            if hc not in seen_hyph:
                                seen_hyph.add(hc)
                                passage_hyphen_compounds.append(hc)
                    if passage_hyphen_compounds:
                        resolved_syllabus: List[str] = []
                        seen_resolved: Set[str] = set()
                        for sw in cleaned_syllabus:
                            resolved_w = sw
                            if "-" not in sw and not any(cls.text_contains_form(sent, sw) for sent in pool.values()):
                                for hc in passage_hyphen_compounds:
                                    parts = hc.split("-")
                                    if any(cls.form_matches(p, sw) for p in parts):
                                        # Normalize plural hyphenated noun head to singular if attested in dictionary
                                        hc_norm = hc
                                        if not cls.get_ldoce_entry(hc) and len(parts) >= 2:
                                            last_lem = cls._surface_lemma(parts[-1])
                                            if last_lem and last_lem != parts[-1]:
                                                cand_sing = "-".join(parts[:-1] + [last_lem])
                                                if cls.get_ldoce_entry(cand_sing):
                                                    hc_norm = cand_sing
                                        resolved_w = hc_norm
                                        break
                            if resolved_w not in seen_resolved:
                                seen_resolved.add(resolved_w)
                                resolved_syllabus.append(resolved_w)
                        cleaned_syllabus = resolved_syllabus
                        seen_clean = set(cleaned_syllabus) | excl_set

                # Pre-filter same-word-family syllabus pairs (e.g. 'intrigue' + 'intrigued', 'predominant' + 'predominantly'):
                # If a syllabus word has a same-family sibling in the syllabus, drop any member that:
                #   (a) is completely unattested via text_contains_form while a sibling IS attested (e.g. 'predominant' vs 'predominantly'), OR
                #   (b) only matches passage sentences where the exact surface token is another syllabus sibling (e.g. 'intrigue' in "feeling intrigued")
                #       AND that sibling has a valid dictionary sense + example (otherwise retain the base headword).
                if len(cleaned_syllabus) > 1 and pool:
                    syl_shown_map: Dict[str, List[Tuple[str, str]]] = {
                        sw: [(sid, sent) for sid, sent in pool.items() if cls.text_contains_form(sent, sw)]
                        for sw in cleaned_syllabus
                    }
                    filtered_syllabus: List[str] = []
                    for sw in cleaned_syllabus:
                        siblings = [
                            other for other in cleaned_syllabus
                            if other != sw and cls.are_same_word_family(sw, other)
                        ]
                        if not siblings:
                            filtered_syllabus.append(sw)
                            continue
                        sw_shown = syl_shown_map.get(sw, [])
                        # Case (a): sw is not attested by any valid morphological form, while a sibling is attested
                        if not sw_shown and any(syl_shown_map.get(sib) for sib in siblings):
                            continue
                        # Case (b): sw has no exact surface match in its attested sentences, while a longer/derived sibling
                        # appears verbatim in those exact sentences AND has complete lexicon evidence (sense + example)
                        sw_has_exact = any(
                            bool(re.search(rf"\b{re.escape(sw)}\b", sent, flags=re.IGNORECASE))
                            for _sid, sent in sw_shown
                        )
                        if not sw_has_exact and sw_shown:
                            superseded = False
                            for sib in siblings:
                                sib_exact_sents = [
                                    sent for _sid, sent in sw_shown
                                    if re.search(rf"\b{re.escape(sib)}\b", sent, flags=re.IGNORECASE)
                                ]
                                if sib_exact_sents:
                                    sib_cands = cls.build_top_k_vocab_candidates(sib, sib_exact_sents[0], k=2)
                                    sib_ok = False
                                    if sib_cands:
                                        top_c = sib_cands[0]
                                        sib_def = top_c.get("definition", "")
                                        sib_ex = (top_c.get("examples") or [""])[0]
                                        sib_ex = cls.ensure_distinct_example(
                                            sib, str(top_c.get("pos") or "adjective"), sib_ex,
                                            sib_exact_sents[0], sense=top_c.get("raw_sense")
                                        )
                                        if sib_def and not cls.is_boilerplate_definition(sib_def) and sib_ex:
                                            sib_ok = True
                                    if sib_ok:
                                        superseded = True
                                        break
                            if superseded:
                                continue
                        filtered_syllabus.append(sw)
                    cleaned_syllabus = filtered_syllabus

                for w in cleaned_syllabus:
                    target_candidates.append({
                        "word": w,
                        "sid": "",
                        "quote": "",
                        "is_syllabus": True,
                        "cefr": cls.get_word_cefr(w) or "",
                    })
                # Reserve passage candidates to replace any syllabus item dropped by Gate 2 (Evidence-Completeness)
                reserve_skels = cls.mine_vocabulary_skeletons(
                    text,
                    target_count=max(target_count, 20) + 15,
                    passage_cefr=passage_cefr,
                    prior_words=prior_words,
                    prior_word_pos=prior_word_pos,
                )
                for sk in reserve_skels:
                    rw = sk.get("word", "").strip().lower()
                    if rw and rw not in seen_clean:
                        seen_clean.add(rw)
                        sk_copy = dict(sk)
                        sk_copy["is_syllabus"] = False
                        target_candidates.append(sk_copy)
                # Unified 2-bucket + 4-channel LLM curation for over-budget textbook syllabi
                if enable_llm_disambiguation and len(cleaned_syllabus) > target_count:
                    target_candidates = cls._rerank_vocab_candidates_via_llm(
                        text,
                        target_candidates,
                        target_count=target_count,
                        passage_cefr=passage_cefr,
                        syllabus_priority=True,
                        syllabus_expressions=syllabus_expressions,
                    )
            else:
                pool_size = max(target_count * 3, 50) if enable_llm_disambiguation else (target_count + 15)
                skels = cls.mine_vocabulary_skeletons(
                    text,
                    target_count=pool_size,
                    passage_cefr=passage_cefr,
                    prior_words=prior_words,
                    prior_word_pos=prior_word_pos,
                )
                if enable_llm_disambiguation:
                    skels = cls._rerank_vocab_candidates_via_llm(
                        text,
                        skels,
                        target_count=target_count,
                        passage_cefr=passage_cefr,
                    )
                target_candidates = skels

            results: List[Dict[str, Any]] = []
            seen_words: Set[str] = set()
            seen_defs: Set[str] = set()
            seen_word_quotes: List[Tuple[str, str]] = []

            core_candidates = [c for c in target_candidates if c.get("quiz_tier") != "domain_glossary"]
            domain_candidates = [c for c in target_candidates if c.get("quiz_tier") == "domain_glossary"]

            for cand in core_candidates:
                if len(results) >= target_count:
                    break
                w = cand["word"].strip().lower()
                if not w or w in seen_words or w in excl_set:
                    continue
                if "-" in w and " " not in w:
                    _ld_canon_ent = cls.get_ldoce_entry(w)
                    _ld_canon_w = str((_ld_canon_ent or {}).get("word") or "").strip().lower()
                    if _ld_canon_w and _ld_canon_w != w and _ld_canon_w == w.replace("-", ""):
                        w = _ld_canon_w
                        if w in seen_words or w in excl_set:
                            continue
                if not cand.get("is_syllabus"):
                    base_adj = cls.deinflect_comparative_superlative(w)
                    cand_quote = cand.get("quote", "")
                    if base_adj and cand_quote and cls.determine_contextual_pos(w, cand_quote) == "adjective":
                        w = base_adj
                        if w in seen_words or w in excl_set:
                            continue
                if not cls.is_pedagogical_target(w):
                    continue
                w_ld_check = cls.get_ldoce_entry(w)
                if not cand.get("is_syllabus") and w_ld_check and w_ld_check.get("kind") == "derived":
                    _has_own_sense = any(
                        str(s.get("definition") or "").strip()
                        for s in (w_ld_check.get("senses") or [])
                        if isinstance(s, dict)
                    )
                    if not _has_own_sense:
                        continue
                if not cand.get("is_syllabus") and any(cls.are_same_word_family(w, sw) for sw in seen_words):
                    continue

                matching_sent = cand.get("quote", "")
                matching_sid = cand.get("sid", "")

                # If sentence not already matched, search in sentence pool
                anchor_quality = "quote" if matching_sent else "syllabus"
                shown: List[Tuple[str, str]] = []
                if not matching_sent and pool:
                    w_clean = re.sub(r'[^a-z0-9]', '', w)
                    shown = [(sid, sent) for sid, sent in pool.items() if cls.text_contains_form(sent, w)]
                    # Filter out sentences where a lowercase common-noun/adj target ONLY appears as a mid-sentence capitalized proper noun / acronym expansion (e.g., 'Placement' in 'AP (Advanced Placement)')
                    if shown and w.islower():
                        non_propn_shown = []
                        for sid_s, sent_s in shown:
                            # Fast check: if any lowercase occurrence (or lowercase hyphenated equivalent) exists, keep immediately
                            if any(re.search(rf"(?<![a-zA-Z-]){re.escape(f)}(?![a-zA-Z-])", sent_s) for f in ({w} | cls.inflected_forms(w))) or (
                                "-" in sent_s and any(tok.replace("-", "") == w for tok in re.findall(r"\b[a-z]+(?:-[a-z]+)+\b", sent_s))
                            ):
                                non_propn_shown.append((sid_s, sent_s))
                                continue
                            # Otherwise check via spaCy whether all occurrences are mid-sentence PROPN / capitalized title-case compounds
                            _nlp = cls.get_spacy()
                            doc_s = _nlp(cls._strip_lexical_quotes(sent_s))
                            alpha_s = [t_a for t_a in doc_s if t_a.is_alpha]
                            is_title_heading = bool(alpha_s) and all(
                                t_a.text[0].isupper() or t_a.pos_ in ("ADP", "DET", "CCONJ", "PART", "TO")
                                for t_a in alpha_s
                            )
                            has_valid_tok = False
                            for t_s in doc_s:
                                if cls.form_matches(t_s.text, w) or cls.form_matches(t_s.lemma_, w):
                                    is_mid_cap = (
                                        not is_title_heading
                                        and t_s.text and t_s.text[0].isupper() and t_s.i > 0
                                        and t_s.pos_ != "VERB"
                                        and doc_s[t_s.i - 1].text not in (".", "!", "?", ":", ";", '"', "\u201c", "'", "\u2018", "\u2014", "--")
                                        and (t_s.pos_ == "PROPN" or doc_s[t_s.i - 1].text == "(" or (t_s.i - 1 > 0 and doc_s[t_s.i - 1].text[0].isupper()))
                                    )
                                    if not is_mid_cap:
                                        has_valid_tok = True
                                        break
                            if has_valid_tok:
                                non_propn_shown.append((sid_s, sent_s))
                        shown = non_propn_shown
                    # Avoid sentences already claimed by a same-word-family item
                    if len(shown) > 1 and seen_word_quotes:
                        non_clash_shown = [
                            (sid, sent) for sid, sent in shown
                            if not any(cls.are_same_word_family(w, sw) and sent == sq for sw, sq in seen_word_quotes)
                        ]
                        if non_clash_shown:
                            shown = non_clash_shown
                    # For deverbal prepositions/participial adjectives (e.g. 'given', 'provided', 'considering'),
                    # prefer sentences where the word is NOT preceded by an auxiliary ('have/has/had/be/been')
                    if w in ("given", "provided", "considering", "regarding", "concerning", "following", "including", "granted") and len(shown) > 1:
                        non_aux_shown = [
                            (sid, sent) for sid, sent in shown
                            if not re.search(rf"\b(?:have|has|had|am|is|are|was|were|be|been|being)\s+(?:\w+\s+)?{re.escape(w)}\b", sent, flags=re.IGNORECASE)
                        ]
                        if non_aux_shown:
                            shown = non_aux_shown
                    valid_shown = [(sid, sent) for sid, sent in shown if cls.anchor_evidence_ok(sent, w)]
                    best_sent, _best_rich = cls.pick_anchor_sentence(w, [s for _sid, s in shown])
                    if best_sent:
                        matching_sent = best_sent
                        matching_sid = cls.get_sentence_id(best_sent, pool) or matching_sid
                        anchor_quality = "clause"
                    elif valid_shown:
                        matching_sid, matching_sent = valid_shown[0]
                        anchor_quality = "unqualified"
                    elif shown:
                        matching_sid, matching_sent = shown[0]
                        anchor_quality = "attested"

                # Ground-Truth Passage Gate: Never extract a word that is unattested as an independent word/inflection
                # in the passage (no blind substring hijacking of hyphenated compounds like 'waste-prone' -> 'prone'
                # or closed compounds like 'toothpaste' -> 'paste', 'microorganisms' -> 'organism').
                if not matching_sent:
                    continue

                if any(cls.are_same_word_family(w, sw) and matching_sent == sq for sw, sq in seen_word_quotes):
                    continue

                # Infer contextual POS (if hint_pattern from word_pattern matches a specific PedLex sense, prefer its POS)
                hint_pat = str(cand.get("hint_pattern") or "").strip().lower()
                pos = cand.get("part_of_speech")
                if hint_pat:
                    _hp_ent = cls.get_ldoce_entry(w) or {}
                    _hp_toks = {t for t in re.findall(r"[a-z]+", hint_pat) if t not in {"somebody", "something", "yourself", "sb", "sth"} and len(t) >= 2}
                    for _hs in (_hp_ent.get("senses") or []):
                        for _sp in (_hs.get("patterns") or []):
                            _sp_toks = {t for t in re.findall(r"[a-z]+", str(_sp).lower()) if t not in {"somebody", "something", "yourself", "sb", "sth"} and len(t) >= 2}
                            if _sp_toks and _hp_toks and len(_sp_toks & _hp_toks) >= len(_sp_toks):
                                if _hs.get("pos"):
                                    pos = str(_hs["pos"])
                                break
                        if pos != cand.get("part_of_speech"):
                            break
                if (not pos or pos == "function_word") and matching_sent:
                    ctx_pos = cls.determine_contextual_pos(w, matching_sent)
                    if ctx_pos and ctx_pos != "function_word":
                        pos = ctx_pos
                if not pos or pos == "function_word":
                    ld_w = cls.get_ldoce_entry(w)
                    pos = (ld_w.get("pos") if ld_w else "") or "adverb"

                # Gate 1: Hydrate authoritative PedLex definition and authentic example via Top-K Candidate Pool + WSD
                definition = ""
                example = ""
                lock_confidence = "high"
                lock_score = 0.0
                lock_margin = 0.0
                locked_raw_sense = None

                discourse_ctx = ""
                if matching_sid and pool:
                    m_sid_num = re.match(r"S-(\d+)", str(matching_sid))
                    if m_sid_num:
                        s_num = int(m_sid_num.group(1))
                        prev_s = str(pool.get(f"S-{s_num - 1}") or "").strip()
                        next_s = str(pool.get(f"S-{s_num + 1}") or "").strip()
                        if prev_s or next_s:
                            discourse_ctx = " ".join(p for p in (prev_s, f">> {matching_sent} <<", next_s) if p)

                if isinstance(cand.get("prelocked_sense"), dict):
                    ps = cand["prelocked_sense"]
                    definition = cls.format_ldoce_definition(ps) or str(ps.get("definition") or "").strip()
                    ex_list_ps = [str(e).strip() for e in (ps.get("examples") or []) if str(e).strip()]
                    if ex_list_ps:
                        example = cls.ensure_distinct_example(w, pos, ex_list_ps[0], matching_sent, sense=ps)
                    locked_raw_sense = ps
                    cand_pool = []
                else:
                    cand_pool = cls.build_top_k_vocab_candidates(
                        w, matching_sent, pos=pos, k=12, discourse_context=discourse_ctx
                    ) if matching_sent else []
                surf_toks_h = (
                    [
                        t for t in re.findall(r"\b[a-z]+(?:-[a-z]+)*\b", matching_sent.lower())
                        if t == w or cls.form_matches(t, w)
                    ]
                    if matching_sent
                    else []
                )
                np_forms = sorted({w} | set(surf_toks_h), key=len, reverse=True)
                np_alt = "|".join(re.escape(f) for f in np_forms)
                is_locked_np = (
                    str(pos or "").strip().lower() == "noun"
                    and bool(
                        matching_sent
                        and re.search(
                            rf"\b(?:from|of|in|on|at|with|by|for|into|between|among|the|a|an|this|that|these|those|my|your|his|her|its|our|their)\s+(?:{np_alt})\b",
                            matching_sent.lower(),
                        )
                    )
                )
                if is_locked_np:
                    try:
                        doc_np = cls.get_spacy()(cls._strip_lexical_quotes(matching_sent))
                        m_np = [t for t in doc_np if t.text.lower() == w or t.lemma_.lower() == w]
                        if m_np and all(t.dep_ in ("amod", "compound") for t in m_np):
                            is_locked_np = False
                    except Exception:
                        pass
                if (
                    cand_pool
                    and enable_llm_disambiguation
                    and pos
                    and matching_sent
                    and not is_locked_np
                    and surf_toks_h
                ):
                    ld_ent_h = cls.get_ldoce_entry(w)
                    dict_poses_h = cls._extract_dict_poses(ld_ent_h) if ld_ent_h else set()
                    if len(dict_poses_h) > 1:
                        if w in surf_toks_h:
                            compat_alt_pos_codes = {cls._pos_code(p) for p in dict_poses_h if p}
                            if (
                                cls._pos_code(pos) == "adj"
                                and not w.endswith(("ed", "ing"))
                                and matching_sent
                            ):
                                try:
                                    doc_adj = cls.get_spacy()(cls._strip_lexical_quotes(matching_sent))
                                    if any(
                                        t.text.lower() == w
                                        and t.pos_ == "ADJ"
                                        and t.dep_ == "amod"
                                        and t.head.pos_ in ("NOUN", "PROPN")
                                        and t.i < t.head.i
                                        for t in doc_adj
                                    ):
                                        compat_alt_pos_codes = {"adj"}
                                except Exception:
                                    pass
                        else:
                            compat_alt_pos_codes = set()
                            for st_h in surf_toks_h:
                                if st_h.endswith(("ed", "ing")):
                                    compat_alt_pos_codes.update({"v", "adj"})
                                elif st_h.endswith("s"):
                                    compat_alt_pos_codes.update({"n", "v"})
                                elif st_h.endswith(("er", "est")):
                                    compat_alt_pos_codes.update({"adj", "adv"})
                        seen_sigs = {
                            (str(c.get("pos") or "").strip().lower(), str(c.get("definition") or "").strip().lower())
                            for c in cand_pool
                        }
                        cross_cands = []
                        for alt_p in sorted(dict_poses_h):
                            alt_p_code = cls._pos_code(alt_p)
                            if alt_p_code == cls._pos_code(pos) or alt_p_code not in compat_alt_pos_codes:
                                continue
                            is_participle_verb_alt = (
                                alt_p_code == "v"
                                and w.endswith(("ing", "ed"))
                                and " " not in w
                            )
                            alt_k = 3 if is_participle_verb_alt else 1
                            base_v_alt = ""
                            if is_participle_verb_alt:
                                _bv_cand = (cls.lemma_of(w) or "").strip().lower()
                                if _bv_cand and _bv_cand != w and cls.get_pedlex_entry(_bv_cand):
                                    base_v_alt = _bv_cand
                            alt_top = cls.build_top_k_vocab_candidates(
                                w, matching_sent, pos=alt_p, k=alt_k, discourse_context=discourse_ctx
                            )
                            for ac in alt_top:
                                sig = (str(ac.get("pos") or "").strip().lower(), str(ac.get("definition") or "").strip().lower())
                                if sig not in seen_sigs:
                                    seen_sigs.add(sig)
                                    if base_v_alt and not ac.get("_promoted_headword"):
                                        ac = dict(ac, _promoted_headword=base_v_alt)
                                    cross_cands.append(ac)
                        if cross_cands:
                            cand_pool = cand_pool[:8] + cross_cands
                if cand_pool:
                    if (
                        len(cand_pool) == 1
                        and enable_llm_disambiguation
                        and w.endswith("ing")
                        and str(pos or "").strip().lower().startswith("adj")
                        and matching_sent
                    ):
                        base_v = cls.lemma_of(w)
                        if base_v and base_v != w:
                            base_cands = cls.build_top_k_vocab_candidates(
                                base_v, matching_sent, pos="verb", k=3, discourse_context=discourse_ctx
                            )
                            if base_cands:
                                cand_pool = list(cand_pool) + [
                                    dict(bc, _promoted_headword=base_v) for bc in base_cands
                                ]
                    if (
                        w.endswith("s")
                        and " " not in w
                        and "-" not in w
                        and len(w) >= 4
                        and matching_sent
                    ):
                        base_s = (cls.lemma_of(w) or "").strip().lower()
                        if base_s and base_s != w and cls.get_pedlex_entry(base_s):
                            base_s_cands = cls.build_top_k_vocab_candidates(
                                base_s, matching_sent, pos=pos, k=4, discourse_context=discourse_ctx
                            )
                            if base_s_cands:
                                seen_sigs_s = {
                                    (str(c.get("pos") or "").strip().lower(), str(c.get("definition") or "").strip().lower())
                                    for c in cand_pool
                                }
                                extra_base_cands = []
                                for bc in base_s_cands:
                                    sig_s = (str(bc.get("pos") or "").strip().lower(), str(bc.get("definition") or "").strip().lower())
                                    if sig_s not in seen_sigs_s:
                                        seen_sigs_s.add(sig_s)
                                        extra_base_cands.append(dict(bc, _promoted_headword=base_s))
                                if extra_base_cands:
                                    cand_pool = list(cand_pool) + extra_base_cands
                    if (
                        " " not in w
                        and "-" not in w
                        and pos
                        and not any(cls._pos_code(c.get("pos")) == cls._pos_code(pos) for c in cand_pool)
                        and hasattr(cls, "get_uk_spelling")
                    ):
                        _uk_wsd = cls.get_uk_spelling(w)
                        if _uk_wsd and _uk_wsd != w:
                            _uk_cands = cls.build_top_k_vocab_candidates(
                                _uk_wsd, matching_sent, pos=pos, k=4, discourse_context=discourse_ctx
                            )
                            if _uk_cands:
                                cand_pool = [dict(uc, _promoted_headword=_uk_wsd) for uc in _uk_cands]
                    chosen = None
                    if len(cand_pool) > 1 and enable_llm_disambiguation:
                        pool_has_multi_pos = len({cls._pos_code(c.get("pos")) for c in cand_pool if c.get("pos")}) > 1
                        chosen_idx = cls.disambiguate_via_llm(
                            w,
                            matching_sent,
                            cand_pool,
                            discourse_context=discourse_ctx,
                            target_pos=None if pool_has_multi_pos else pos,
                        )
                        if 0 <= chosen_idx < len(cand_pool):
                            chosen = cand_pool[chosen_idx]
                        elif pos and re.search(rf"\b{re.escape(w)}\b", matching_sent.lower()):
                            # Cross-POS retry is only permitted when the surface token is in base uninflected form
                            # and not syntactically locked to a prepositional/determiner noun phrase ('from drones')
                            if not is_locked_np:
                                cand_pool_all = cls.build_top_k_vocab_candidates(
                                    w, matching_sent, pos=None, k=8, discourse_context=discourse_ctx
                                )
                                alt_pool = [
                                    c for c in cand_pool_all
                                    if str(c.get("pos") or "").strip().lower() != str(pos).strip().lower()
                                ] or cand_pool_all
                                if alt_pool and alt_pool != cand_pool:
                                    if len(alt_pool) == 1:
                                        chosen = alt_pool[0]
                                    else:
                                        retry_idx = cls.disambiguate_via_llm(
                                            w, matching_sent, alt_pool, discourse_context=discourse_ctx
                                        )
                                        if 0 <= retry_idx < len(alt_pool):
                                            chosen = alt_pool[retry_idx]
                        if chosen is None:
                            logger.info(
                                f"  [DROP_WSD_REJECTED] '{w}' rejected by WSD arbitration in [{matching_sid}], advancing to next candidate."
                            )
                            continue
                    else:
                        chosen = cand_pool[0]
                    if chosen.get("_promoted_headword"):
                        w = str(chosen["_promoted_headword"]).strip().lower()
                        if w in seen_words or (not cand.get("is_syllabus") and any(cls.are_same_word_family(w, sw) for sw in seen_words)):
                            continue
                    definition = chosen.get("definition", "")
                    locked_raw_sense = chosen.get("raw_sense")
                    chosen_pos = str(chosen.get("pos") or "").strip().lower()
                    if chosen_pos:
                        for k_p, v_p in (("adv", "adverb"), ("noun", "noun"), ("verb", "verb"), ("adj", "adjective"), ("prep", "preposition"), ("conj", "conjunction")):
                            if k_p in chosen_pos:
                                pos = v_p
                                break
                    exs = chosen.get("examples") or []
                    if exs:
                        example = exs[0]
                    lock_score = chosen.get("score", 0.0)
                    lock_margin = chosen.get("margin", 0.0)
                    lock_confidence = chosen.get("confidence", "high")

                if not definition and not (matching_sent and cls.get_pedlex_entry(w) and not cand_pool):
                    definition, example = cls.get_ldoce_definition_and_example(
                        w, target_pos=pos, context_sentence=matching_sent,
                        require_sense_confidence=False
                    )

                if pos == "adjective" and definition and re.match(r"^to\s+be\s+", definition.strip(), flags=re.IGNORECASE):
                    definition = re.sub(r"^to\s+be\s+", "", definition.strip(), flags=re.IGNORECASE)
                if definition and re.match(r"^to\s+[a-z]+\b", definition.strip().lower()) and pos in ("noun", "adjective", "adverb", "function_word"):
                    if not locked_raw_sense or not locked_raw_sense.get("pos"):
                        pos = "verb"
                if pos == "function_word":
                    pos = "adverb"
                # Dictionary-First Canonical Headword Normalization:
                # If a participial/inflected word (e.g. 'absorbed', 'condensed') has no standalone adjective entry
                # in the dictionary and resolves to its base verb entry (pos == 'verb'), normalize the headword
                # to the dictionary's canonical base verb ('absorb', 'condense') so headword and verb POS/definition agree.
                if pos == "verb" and " " not in w and "-" not in w:
                    ld_e = cls.get_ldoce_entry(w)
                    if ld_e:
                        dict_hw = str(ld_e.get("word") or "").strip().lower()
                        if (
                            dict_hw
                            and dict_hw != w
                            and cls.are_same_word_family(w, dict_hw)
                            and not cls.are_spelling_variants(w, dict_hw)
                        ):
                            w = dict_hw
                    _lem_v = (cls.lemma_of(w) or "").strip().lower()
                    if _lem_v and _lem_v != w and cls.get_ldoce_entry(_lem_v):
                        w = _lem_v
                # Canonicalize inflected phrasal-verb headwords (e.g. 'carried out' -> 'carry out'),
                # preserving standalone participial adjectives (e.g. 'engaged in').
                if pos in ("phrasal verb", "verb", "phrase") and " " in w:
                    _pv_parts = w.split()
                    _v0 = _pv_parts[0]
                    _v0_lem = (cls.lemma_of(_v0) or "").strip().lower()
                    if _v0_lem and _v0_lem != _v0:
                        _v0_ent = cls.get_ldoce_entry(_v0) or {}
                        _is_adj_entry = str(_v0_ent.get("pos") or "").strip().lower() == "adjective"
                        _cand_pv = f"{_v0_lem} {' '.join(_pv_parts[1:])}".strip()
                        if not _is_adj_entry and cls._unit_blocks(_cand_pv):
                            w = _cand_pv
                # Reject truncated '<verb> to' infinitive-marker stubs (e.g. 'make to' from 'be made to feel')
                if " " in w and pos in ("phrasal verb", "phrase", "collocation"):
                    _w_bare_chk = re.sub(r"\s*\([^)]*\)|\s*\[[^\]]*\]", "", w).strip().lower()
                    _w_toks_chk = _w_bare_chk.split()
                    if len(_w_toks_chk) == 2 and _w_toks_chk[1] == "to":
                        _pidx_chk = cls._get_phrase_index() if hasattr(cls, "_get_phrase_index") else {}
                        if not cls._unit_blocks(_w_bare_chk) and _w_bare_chk not in _pidx_chk:
                            continue
                # Enforce Scheme A: 3 canonical OALD-aligned MWU labels ('phrasal verb', 'idiom', 'collocation').
                if " " in w:
                    _w_bare_pos = re.sub(r"\s*\([^)]*\)|\s*\[[^\]]*\]", "", w).strip().lower()
                    if pos not in ("phrasal verb", "idiom", "collocation") or (
                        pos == "phrasal verb" and not cls._unit_blocks(_w_bare_pos)
                    ):
                        pos = cls.classify_expression_type(w) or "collocation"
                if w in seen_words or (not cand.get("is_syllabus") and any(cls.are_same_word_family(w, sw) for sw in seen_words)):
                    continue
                if not example and not locked_raw_sense:
                    example = cls.ldoce_sense_example(w, pos=pos, quote=matching_sent)
                example = cls.ensure_distinct_example(w, pos, example, matching_sent, sense=locked_raw_sense)

                # If the passage contains multiple attested sentences for `w` (`len(shown) > 1`) and the first picked sentence
                # maps to an example-less sub-sense (e.g. 'log out' vs 'log in'), evaluate alternate attested sentences in `shown`
                # before dropping the word at Gate 2.
                if (not definition or cls.is_boilerplate_definition(definition) or not example) and len(shown) > 1:
                    for alt_sid, alt_sent in shown:
                        if alt_sent == matching_sent:
                            continue
                        if any(cls.are_same_word_family(w, sw) and alt_sent == sq for sw, sq in seen_word_quotes):
                            continue
                        alt_disc = ""
                        if alt_sid and pool:
                            m_alt_num = re.match(r"S-(\d+)", str(alt_sid))
                            if m_alt_num:
                                a_num = int(m_alt_num.group(1))
                                alt_disc = " ".join(pool[f"S-{a_num + d}"] for d in (-2, -1, 1, 2) if f"S-{a_num + d}" in pool)
                        alt_pool = cls.build_top_k_vocab_candidates(w, alt_sent, pos=cand.get("part_of_speech") or pos, k=16, discourse_context=alt_disc)
                        if not alt_pool:
                            continue
                        alt_chosen = alt_pool[cls.disambiguate_via_llm(w, alt_sent, alt_pool, discourse_context=alt_disc)] if (len(alt_pool) > 1 and enable_llm_disambiguation) else alt_pool[0]
                        alt_def = alt_chosen.get("definition", "")
                        alt_raw = alt_chosen.get("raw_sense")
                        alt_pos = pos
                        alt_cpos = str(alt_chosen.get("pos") or "").strip().lower()
                        for k_p, v_p in (("adv", "adverb"), ("noun", "noun"), ("verb", "verb"), ("adj", "adjective"), ("prep", "preposition"), ("conj", "conjunction")):
                            if k_p in alt_cpos:
                                alt_pos = v_p
                                break
                        alt_exs = alt_chosen.get("examples") or []
                        alt_ex = cls.ensure_distinct_example(w, alt_pos, alt_exs[0] if alt_exs else "", alt_sent, sense=alt_raw)
                        if alt_def and not cls.is_boilerplate_definition(alt_def) and alt_ex:
                            matching_sent = alt_sent
                            matching_sid = alt_sid
                            definition = alt_def
                            pos = alt_pos
                            example = alt_ex
                            locked_raw_sense = alt_raw
                            lock_score = alt_chosen.get("score", 0.0)
                            lock_margin = alt_chosen.get("margin", 0.0)
                            lock_confidence = alt_chosen.get("confidence", "high")
                            break

                # Gate 2 (Evidence-Completeness Gate - 宁缺勿滥):
                # Drop any candidate lacking a valid definition OR an authentic, non-duplicate dictionary example
                # for its locked sense, allowing a fully attested reserve candidate to take its slot.
                # If a mandated syllabus item lacks a distinct dictionary example, use the authentic passage sentence.
                if not definition or cls.is_boilerplate_definition(definition) or not example:
                    if cand.get("is_syllabus") and definition and not cls.is_boilerplate_definition(definition) and matching_sent and cls.text_contains_form(matching_sent, w):
                        example = matching_sent
                    else:
                        continue
                # Gate 2b (Sense-Level Pedagogical Filter):
                # Drop single-word nouns locked to:
                # (1) Phrase-bound bare noun senses ('odds' -> "if two statements... are at odds", 'sake' -> "in order to help...")
                # (2) Everyday [plural] commodity aggregate senses ('electronics' -> "[plural] electronic equipment, or equipment with electronic parts")
                if pos == "noun" and " " not in w:
                    _def_s_low = definition.strip().lower()
                    _locked_gram_low = str((locked_raw_sense or {}).get("grammar") or "").lower()
                    if _def_s_low.startswith(("if two ", "if people ", "in order to help ", "used to say ")):
                        continue
                    if "[plural]" in _locked_gram_low and "[uncountable]" not in _locked_gram_low:
                        if any(
                            _def_s_low.startswith(p)
                            for p in (
                                "electronic equipment",
                                "food and other goods",
                                "substances that you put on your face",
                                "things such as soap",
                                "drinks and small amounts of food",
                            )
                        ):
                            continue
                def_norm_key = re.sub(r"[^a-z0-9]+", " ", definition.lower()).strip()
                if def_norm_key in seen_defs:
                    continue

                locked_sense_idx: Optional[int] = None
                if " " not in w and isinstance(locked_raw_sense, dict):
                    _ld_ent_idx = cls.get_ldoce_entry(w)
                    _senses_idx = (_ld_ent_idx or {}).get("senses") or []
                    for _si, _s_obj in enumerate(_senses_idx):
                        if _s_obj is locked_raw_sense:
                            locked_sense_idx = _si
                            break
                    if locked_sense_idx is None:
                        _target_sn = str(locked_raw_sense.get("sensenum") or "")
                        _target_df = str(locked_raw_sense.get("definition") or "").strip().lower()
                        for _si, _s_obj in enumerate(_senses_idx):
                            if (
                                str(_s_obj.get("sensenum") or "") == _target_sn
                                and str(_s_obj.get("definition") or "").strip().lower() == _target_df
                            ):
                                locked_sense_idx = _si
                                break

                eff_tier = cand.get("quiz_tier", "core_testable")
                # Extreme-CEFR overshoot guardrail: keep full Wiki card in main section,
                # but demote far-above-level single words from default MCQ pool.
                if eff_tier == "core_testable" and " " not in w and passage_cefr:
                    _p_cefr = str(passage_cefr).strip().upper()
                    _w_cefr = ""
                    if isinstance(locked_raw_sense, dict):
                        _w_cefr = str(locked_raw_sense.get("cefr") or "").strip().upper()
                    if not _w_cefr:
                        _ld_cefr_ent = cls.get_ldoce_entry(w) or {}
                        _w_cefr = str(_ld_cefr_ent.get("cefr_level") or _ld_cefr_ent.get("cefr") or "").strip().upper()
                    if (_p_cefr in ("A1", "A2") and _w_cefr in ("C1", "C2")) or (_p_cefr == "B1" and _w_cefr == "C2"):
                        eff_tier = "pedagogical_only"

                audit_sid = f"[{matching_sid}]" if matching_sid else "[S-1]"
                results.append({
                    "word": w,
                    "part_of_speech": pos,
                    "definition": definition,
                    "quoted_sentence": matching_sent,
                    "example_usage": example,
                    "anchor_quality": anchor_quality,
                    "sense_confidence": lock_confidence,
                    "sense_lock_score": lock_score,
                    "sense_lock_margin": lock_margin,
                    "quiz_tier": eff_tier,
                    "sense_idx": locked_sense_idx,
                    "design_audit": f"AUDIT: {audit_sid} -> [{w}] -> [VERBATIM_CONFIRMED]"
                })
                seen_words.add(w)
                seen_defs.add(def_norm_key)
                if matching_sent:
                    seen_word_quotes.append((w, matching_sent))

            for d_cand in domain_candidates[:6]:
                dw_orig = str(d_cand.get("word") or "").strip()
                dw = dw_orig.lower()
                if not dw or dw in seen_words or dw in excl_set:
                    continue
                if " " not in dw:
                    _d_ent = cls.get_ldoce_entry(dw)
                    if not _d_ent:
                        _d_lem = (cls.lemma_of(dw) or "").strip().lower()
                        if _d_lem and _d_lem != dw:
                            _d_ent = cls.get_ldoce_entry(_d_lem)
                    if _d_ent:
                        _d_hw = str(_d_ent.get("word") or "").strip()
                        if _d_hw:
                            if not (dw_orig[0].isupper() and _d_hw[0].isupper()):
                                dw_orig = _d_hw.lower()
                                dw = dw_orig
                if dw in seen_words or dw in excl_set:
                    continue
                d_sent = str(d_cand.get("quote") or "").strip()
                d_sid = str(d_cand.get("sid") or "S-1").strip()
                d_gloss = str(d_cand.get("gloss_fallback") or "").strip()
                d_def = ""
                d_ex = ""
                d_pos = "domain term"
                d_top = cls.build_top_k_vocab_candidates(dw, d_sent, k=4) if d_sent else []
                if d_top:
                    tc = d_top[0]
                    if len(d_top) > 1 and d_gloss:
                        _g_stop = {
                            "the", "and", "for", "with", "that", "from", "into", "used", "very",
                            "such", "this", "they", "their", "them", "have", "has", "been", "are",
                            "was", "were", "who", "which", "when", "where", "what", "how", "any",
                        }
                        _g_toks = {
                            tok for tok in re.findall(r"[a-z]{3,}", d_gloss.lower())
                            if tok not in _g_stop
                        }
                        _g_lems = set(_g_toks) | {
                            (cls.lemma_of(tok) or tok).lower() for tok in _g_toks
                        }
                        if _g_lems:
                            _best_tc = tc
                            _best_ov = 0
                            for _cand_tc in d_top:
                                _c_def_toks = {
                                    tok for tok in re.findall(r"[a-z]{3,}", str(_cand_tc.get("definition") or "").lower())
                                    if tok not in _g_stop
                                }
                                _c_def_lems = set(_c_def_toks) | {
                                    (cls.lemma_of(tok) or tok).lower() for tok in _c_def_toks
                                }
                                _c_ex_toks = {
                                    tok for tok in re.findall(r"[a-z]{3,}", " ".join(str(x) for x in (_cand_tc.get("examples") or [])).lower())
                                    if tok not in _g_stop
                                }
                                _c_ex_lems = set(_c_ex_toks) | {
                                    (cls.lemma_of(tok) or tok).lower() for tok in _c_ex_toks
                                }
                                _ov = len(_g_lems & _c_def_lems) * 3 + len(_g_lems & _c_ex_lems)
                                if _ov > _best_ov:
                                    _best_ov = _ov
                                    _best_tc = _cand_tc
                            if _best_ov > 0:
                                tc = _best_tc
                    cand_def_d = str(tc.get("definition") or "").strip()
                    cand_ex_d = str((tc.get("examples") or [""])[0] or "").strip()
                    if cand_def_d and not cls.is_boilerplate_definition(cand_def_d):
                        d_def = cand_def_d
                        d_pos = str(tc.get("pos") or "noun").strip()
                        d_ex = cand_ex_d or cls.ensure_distinct_example(dw_orig, d_pos, "", d_sent)
                        if d_ex and d_sent and d_ex.strip().lower() == d_sent.strip().lower():
                            d_ex = ""
                if not d_def:
                    if not d_gloss or not d_sent:
                        continue
                    d_def = d_gloss
                    d_ex = cls.ensure_distinct_example(dw_orig, d_pos, "", d_sent)
                    if d_ex and d_sent and d_ex.strip().lower() == d_sent.strip().lower():
                        d_ex = ""
                if not d_sent:
                    continue
                d_def_norm_key = re.sub(r"[^a-z0-9]+", " ", d_def.lower()).strip()
                if d_def_norm_key in seen_defs:
                    continue
                results.append({
                    "word": dw_orig,
                    "part_of_speech": d_pos,
                    "definition": d_def,
                    "quoted_sentence": d_sent,
                    "example_usage": d_ex,
                    "anchor_quality": "domain_glossary",
                    "sense_confidence": 1.0,
                    "sense_lock_score": 1.0,
                    "sense_lock_margin": 0.0,
                    "quiz_tier": "domain_glossary",
                    "sense_idx": None,
                    "design_audit": f"AUDIT: [{d_sid}] -> [{dw_orig}] -> [DOMAIN_GLOSSARY]",
                })
                seen_words.add(dw)
                seen_defs.add(d_def_norm_key)

            return results

    @classmethod
    def _find_surface_span_in_quote(cls, headword: str, quote: str) -> str:
        """
        Deterministically resolves the exact verbatim surface substring inside `quote`
        corresponding to `headword` (handling inflections, `be` copula forms, and `[sth]`/`[sb]` slots).
        """
        if not headword or not quote:
            return headword or ""
        # Preserve internal possessive slots ([one's] -> one's) while stripping object placeholders ([sth], [sb])
        clean_hw = re.sub(r"\[(one's|someone's|somebody's)\]", "one's", headword, flags=re.IGNORECASE)
        clean_hw = re.sub(r"\[(?:sth|sb|something|somebody|[^\]]+)\]", "", clean_hw).strip()
        clean_hw = re.sub(r"\s+", " ", clean_hw).strip()
        if not clean_hw:
            return headword

        # Direct case-insensitive substring check first (with word boundaries)
        m_direct = re.search(rf"\b{re.escape(clean_hw)}\b", quote, flags=re.IGNORECASE)
        if m_direct:
            return m_direct.group(0)

        nlp = cls.get_spacy()
        if not nlp:
            return clean_hw

        hw_toks = [t.lower() for t in re.findall(r"[A-Za-z']+", clean_hw)]
        if not hw_toks:
            return clean_hw

        BE_FORMS = {"be", "am", "is", "are", "was", "were", "been", "being", "'m", "'s", "'re"}
        HAVE_FORMS = {"have", "has", "had", "having", "'ve", "'d"}
        ONES_FORMS = {"one's", "my", "your", "his", "her", "its", "our", "their"}

        q_doc = nlp(quote)
        q_words = [t for t in q_doc if not t.is_punct and not t.is_space]
        if not q_words:
            return clean_hw

        def _tok_matches(hw_t: str, doc_tok) -> bool:
            surf = doc_tok.text.lower()
            lem = doc_tok.lemma_.lower()
            if hw_t == surf or hw_t == lem:
                return True
            if hw_t == "be" and (surf in BE_FORMS or lem == "be"):
                return True
            if hw_t == "have" and (surf in HAVE_FORMS or lem == "have"):
                return True
            if hw_t in ("one's", "someone's", "somebody's") and surf in ONES_FORMS:
                return True
            if len(hw_t) >= 4 and (surf.startswith(hw_t[:4]) or lem.startswith(hw_t[:4])):
                return True
            return False

        n_hw = len(hw_toks)
        # 1. Contiguous token window match
        if n_hw == 1:
            for wt in q_words:
                if _tok_matches(hw_toks[0], wt):
                    return wt.text
        else:
            for i in range(len(q_words) - n_hw + 1):
                if all(_tok_matches(hw_toks[j], q_words[i + j]) for j in range(n_hw)):
                    start_char = q_words[i].idx
                    end_char = q_words[i + n_hw - 1].idx + len(q_words[i + n_hw - 1].text)
                    # Include contractions attached to the first word (e.g. "She's made up of" -> "'s made up of" or "is made up of")
                    return quote[start_char:end_char]
            # Allow 1 intervening modifier/adverb token inside multi-word expressions
            for i in range(len(q_words)):
                if not _tok_matches(hw_toks[0], q_words[i]):
                    continue
                cur_q = i
                matched_all = True
                for j in range(1, n_hw):
                    found_next = False
                    for step in (1, 2):
                        if cur_q + step < len(q_words) and _tok_matches(hw_toks[j], q_words[cur_q + step]):
                            cur_q = cur_q + step
                            found_next = True
                            break
                    if not found_next:
                        matched_all = False
                        break
                if matched_all:
                    start_char = q_words[i].idx
                    end_char = q_words[cur_q].idx + len(q_words[cur_q].text)
                    return quote[start_char:end_char]

        return clean_hw

    @classmethod
    def extract_video_vocabulary(
        cls,
        transcript_text: str,
        target_count: int = 12,
        enable_llm_disambiguation: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Deterministically extracts contextual single-word vocabulary and multi-word expressions
        from a timestamped video transcript after sentence-level reflow (`VideoService.reflow_transcript_lines`).
        Returns chronologically sorted items with timestamp, seconds, verbatim surface match,
        definition, example_usage, pattern, and collocations (strictly without IPA or CEFR).
        """
        if not transcript_text or not transcript_text.strip():
            return []

        try:
            from ..video import VideoService
            reflowed = VideoService.reflow_transcript_lines(transcript_text)
        except Exception:
            reflowed = transcript_text

        ts_line_re = re.compile(r"^\s*\[(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d{1,3})?)\]\s*(.+)$")
        ts_sentences: List[Tuple[str, float, str]] = []
        for raw_line in reflowed.splitlines():
            m = ts_line_re.match(raw_line)
            if m:
                raw_ts = m.group(1).strip()
                sent_txt = m.group(2).strip()
                if not sent_txt:
                    continue
                # Parse seconds
                parts = raw_ts.split(":")
                try:
                    if len(parts) == 3:
                        sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                    else:
                        sec = int(parts[0]) * 60 + float(parts[1])
                except ValueError:
                    sec = 0.0
                mm = int(sec // 60)
                ss = int(sec % 60)
                display_ts = f"{mm:02d}:{ss:02d}"
                ts_sentences.append((display_ts, round(sec, 2), sent_txt))

        if not ts_sentences:
            return []

        clean_passage = "\n".join(s[2] for s in ts_sentences)
        expr_quota = max(4, target_count // 2)
        expr_items = cls.extract_deterministic_expressions(
            clean_passage,
            target_count=expr_quota,
            enable_llm_disambiguation=enable_llm_disambiguation,
        )

        # Exclude content words already covered by extracted expressions
        covered_lemmas = set()
        for ex_it in expr_items:
            w_clean = re.sub(r"\[[^\]]+\]", "", ex_it.get("word", "")).lower()
            for tok in re.findall(r"[a-z]{4,}", w_clean):
                covered_lemmas.add(tok)

        vocab_quota = max(4, target_count - len(expr_items))
        vocab_items = cls.extract_deterministic_vocabulary(
            clean_passage,
            target_count=vocab_quota,
            exclude_words=covered_lemmas,
            enable_llm_disambiguation=enable_llm_disambiguation,
        )

        combined = list(expr_items) + list(vocab_items)
        enriched_list: List[Dict[str, Any]] = []

        for item in combined:
            word = str(item.get("word") or "").strip()
            pos = str(item.get("part_of_speech") or "").strip()
            defn = str(item.get("definition") or "").strip()
            quote = str(item.get("quoted_sentence") or "").strip()
            ex_usage = str(item.get("example_usage") or "").strip()
            if not word or not defn or not quote:
                continue

            # Match quote back to timestamped sentence
            matched_ts = "00:00"
            matched_sec = 0.0
            norm_q = re.sub(r"\s+", " ", quote).strip().lower()
            for d_ts, d_sec, s_txt in ts_sentences:
                norm_s = re.sub(r"\s+", " ", s_txt).strip().lower()
                if norm_q == norm_s or norm_q in norm_s or norm_s in norm_q:
                    matched_ts = d_ts
                    matched_sec = d_sec
                    break

            surface_match = cls._find_surface_span_in_quote(word, quote)
            enrichment = {}
            try:
                enrichment = cls.get_vocab_card_enrichment(word, pos, defn, quote) or {}
            except Exception:
                enrichment = {}

            pattern_str = str(enrichment.get("pattern_note") or "").strip()
            collocs_raw = enrichment.get("collocations") or []
            if isinstance(collocs_raw, str):
                collocs_list = [c.strip() for c in collocs_raw.split(";") if c.strip()][:3]
            elif isinstance(collocs_raw, list):
                collocs_list = [str(c).strip() for c in collocs_raw if str(c).strip()][:3]
            else:
                collocs_list = []

            enriched_list.append({
                "word": word,
                "surface_match": surface_match,
                "part_of_speech": pos,
                "timestamp": matched_ts,
                "seconds": matched_sec,
                "definition": defn,
                "quoted_sentence": quote,
                "example_usage": ex_usage,
                "pattern": pattern_str,
                "collocations": collocs_list,
            })

        enriched_list.sort(key=lambda x: (x["seconds"], x["word"]))
        return enriched_list

    # =========================================================================

