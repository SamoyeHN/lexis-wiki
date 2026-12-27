"""
PedLex authentic corpus example search, grammar alerts, and LDOCE/Oxford thesaurus integration.
"""

import datetime
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import zlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple, Union

logger = logging.getLogger("librarian.linguistics")


class PedlexThesaurusMixin:
    _exact_headword_set: Optional[FrozenSet[str]] = None
    _exact_headword_conn_id: Optional[int] = None
    _CAUSATIVE_PSYCH_VERB_CACHE: Optional[List[Tuple[str, int, str]]] = None
    _HYPHENATED_ADJ_CACHE: Optional[List[Tuple[str, int, str, str, str]]] = None
    _HYPHENATED_NOUN_CACHE: Optional[List[Tuple[str, int, str, str, str]]] = None
    _CAUSATIVE_PSYCH_DEF_RE = re.compile(
        r"^(?:to\s+)?(?:make|cause)\s+(?:someone|somebody)\s+(?:to\s+)?(?:feel|become|want|happy|sad|angry|satisfied|upset|bored|worried|excited|proud|ashamed)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _adverb_frame_from_quote(cls, word: str, quote: Optional[str]) -> Optional[str]:
        """
        Syntactically determines whether an adverb modifies an adjective/adverb (modifies_adj)
        or a verb (modifies_verb) from authentic quote evidence using spaCy dependency parse.
        """
        nlp = cls.get_spacy()
        if not nlp or not quote:
            return None
        try:
            doc = nlp(quote)
            w_clean = word.strip().lower()
            for tok in doc:
                if tok.lemma_.lower() != w_clean and tok.text.lower() != w_clean:
                    continue
                head = tok.head
                if head.pos_ in ("ADJ", "ADV"):
                    return "modifies_adj"
                if head.pos_ == "VERB":
                    return "modifies_verb"
        except Exception:
            pass
        return None

    @classmethod
    def search_corpus_examples(
        cls,
        query: str,
        category: Optional[str] = None,
        limit: int = 3
    ) -> List[str]:
        """
        Retrieves authentic PedLex corpus examples directly from entry data_json at 0-token cost.
        Scans own headword entries plus indexed cross-entries (ldoce_phrase_index & ldoce_sense_cue_index).
        """
        if not query or not query.strip():
            return []

        clean_q = query.strip()
        near_match = re.search(r'NEAR\(\s*([a-zA-Z0-9_-]+)\s+([a-zA-Z0-9_-]+)', clean_q, re.IGNORECASE)
        key_tokens = [t.lower() for t in re.findall(r'[a-zA-Z0-9_-]{2,}', clean_q) if t.lower() not in ("near", "and", "or", "category")]
        if not key_tokens:
            return []

        is_multi = len(key_tokens) >= 2 and "-" not in clean_q
        u_key = cls._unit_key(clean_q)

        # 1. Primary anchor words (own headword entries + hyphen sub-parts for derived hyphenated compounds)
        anchor_words: List[str] = []
        sub_parts: List[str] = []
        if "-" in clean_q:
            sub_parts = [p.lower() for p in clean_q.split("-") if len(p) >= 3 and p.lower() not in ("self", "non", "pre", "sub", "anti", "counter")]
        for aw in ([near_match.group(1).lower()] if near_match else [clean_q.lower()] + key_tokens[:3] + sub_parts):
            if aw and aw not in anchor_words:
                anchor_words.append(aw)

        # 2. Cross-entry host lookups via in-memory ldoce_phrase_index and SQLite ldoce_sense_cue_index (<0.5ms indexed lookup)
        if is_multi and u_key and cls._ensure_in_memory_phrase_index() and cls._phrase_by_key_cache:
            added_hw = 0
            for hw, _sidx, _tier, _raw in cls._phrase_by_key_cache.get(u_key, ()):
                if hw and hw not in anchor_words:
                    anchor_words.append(hw)
                    added_hw += 1
                    if added_hw >= 20:
                        break
        if cls._ensure_ldoce_conn() and cls._ldoce_conn is not None:
            try:
                cur = cls._ldoce_conn.cursor()
                if is_multi and (clean_q.lower() != u_key or any(t.endswith("ed") for t in key_tokens)):
                    cur.execute(
                        "SELECT word FROM ldoce WHERE data_json LIKE ? LIMIT 15",
                        (f"%{clean_q.lower()}%",),
                    )
                    for (hw,) in cur.fetchall():
                        if hw and hw not in anchor_words:
                            anchor_words.insert(0, hw)
                for tok in (key_tokens[:2] + sub_parts[:2]):
                    cur.execute(
                        "SELECT DISTINCT host_word FROM ldoce_sense_cue_index WHERE cue_word = ? ORDER BY weight DESC LIMIT 20",
                        (tok,)
                    )
                    for (hw,) in cur.fetchall():
                        if hw and hw not in anchor_words:
                            anchor_words.append(hw)
            except Exception:
                pass

        entries = []
        for aw in anchor_words[:30]:
            ent = cls.get_ldoce_entry(aw)
            if ent and ent not in entries:
                entries.append(ent)
        if not entries:
            return []

        pool: List[str] = []
        for entry in entries:
            for s in entry.get("senses", []):
                pool.extend(s.get("examples", []) or [])
                for pb in (s.get("pattern_bundles") or []):
                    if isinstance(pb, dict) and pb.get("example"):
                        pool.append(pb["example"])
                for u_obj in (s.get("units") or []):
                    if isinstance(u_obj, dict):
                        pool.extend(u_obj.get("examples", []) or [])
            for pv in entry.get("phrasal_verbs", []):
                if isinstance(pv, dict):
                    for pvs in (pv.get("senses") or []):
                        if isinstance(pvs, dict):
                            pool.extend(pvs.get("examples", []) or [])
                            for pb in (pvs.get("pattern_bundles") or []):
                                if isinstance(pb, dict) and pb.get("example"):
                                    pool.append(pb["example"])
            for ph in entry.get("phrases", []):
                if isinstance(ph, dict):
                    for phs in (ph.get("senses") or []):
                        if isinstance(phs, dict):
                            pool.extend(phs.get("examples", []) or [])
            for gb in entry.get("grammar_boxes", []):
                pool.extend(gb.get("examples", []) or [])
            for _cat_k, items in entry.get("collocations", {}).items():
                for it in items:
                    if isinstance(it, dict) and it.get("example"):
                        pool.append(it["example"])
            for cc in entry.get("cross_collocations", []):
                if isinstance(cc, dict) and cc.get("example"):
                    pool.append(cc["example"])
            for th in entry.get("thesaurus", []):
                if isinstance(th, dict):
                    pool.extend(th.get("examples", []) or [])
                    if th.get("example"):
                        pool.append(th["example"])

        res: List[str] = []
        for cand in pool:
            if not cand or not isinstance(cand, str):
                continue
            cand_clean = re.sub(r'^(?:(?:Male|Female)\s+speaker|S\b)[\s:]*', '', cand, flags=re.IGNORECASE)
            cand_clean = re.sub(r'\s*\(=[^)]*\)', '', cand_clean)
            cand_clean = re.sub(r'\s+', ' ', cand_clean).strip()
            if not cand_clean or len(cand_clean) <= 8 or cand_clean in res:
                continue
            cand_low = cand_clean.lower()
            if is_multi:
                if cls._unit_example(u_key, [cand_clean], allow_modifier=True) or all(tok in cand_low for tok in key_tokens):
                    res.append(cand_clean)
            else:
                if cls.text_contains_form(cand_clean, clean_q) or all(tok in cand_low for tok in key_tokens):
                    res.append(cand_clean)
            if len(res) >= max(limit * 3, 15):
                break

        def _pedagogical_ex_rank(ex: str) -> tuple:
            ex_l = ex.lower()
            exact_surf_miss = 0 if (is_multi and clean_q.lower() in ex_l) else 1
            gritty_penalty = 1 if re.search(
                r"\b(?:sleazy|corpse|murder|sex|sexy|bastard|damn|hell|suicide|prostitute|whore|bitch|shit|fuck|piss|rape|cocaine|heroin)\b",
                ex_l,
            ) else 0
            q_penalty = 1 if ex.endswith("?") or not ex.endswith((".", "!", "\"", "'")) else 0
            len_dist = 0 if 40 <= len(ex) <= 135 else abs(len(ex) - 85)
            return (exact_surf_miss, gritty_penalty, q_penalty, len_dist)

        unit_matches = sorted(
            [c for c in res if cls._unit_example(u_key or clean_q, [c], allow_modifier=True)],
            key=_pedagogical_ex_rank,
        )
        other_matches = sorted(
            [c for c in res if c not in unit_matches],
            key=_pedagogical_ex_rank,
        )
        return (unit_matches + other_matches)[:limit]

    @classmethod
    def get_ldoce_grammar_alert(
        cls,
        word: str,
        quote: str = "",
        sense_index: Optional[int] = None,
        pos: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieves authentic grammar error diagnostics (Don't say / ✗) directly from PedLex Grammar Boxes in data_json.
        When `sense_index` or `pos` is provided, filters out boxes explicitly restricted to other senses or POS categories.
        Returns dict with keys: 'word', 'title', 'content', 'rules', 'comparison_peers', 'syntactic_constraints', etc. or None.
        """
        if not word:
            return None
        w_clean = word.strip().lower()
        entry = cls.get_ldoce_entry(w_clean)
        if not entry and " " in w_clean:
            entry = cls.get_ldoce_entry(w_clean.split()[0])
        if not entry:
            return None

        boxes = entry.get("grammar_boxes", [])
        if not boxes:
            return None

        p_norm = (pos or "").strip().lower()
        if "phrasal" in p_norm:
            p_norm = "verb"
        elif p_norm.startswith("n"):
            p_norm = "noun"
        elif p_norm.startswith("v"):
            p_norm = "verb"
        elif p_norm.startswith("adj") or p_norm == "a":
            p_norm = "adjective"
        elif p_norm.startswith("adv") or p_norm == "r":
            p_norm = "adverb"

        all_senses = entry.get("senses") or []
        best_box = None
        for b in boxes:
            b_pv = (b.get("phrasal_verb") or "").strip().lower()
            if b_pv:
                if " " not in w_clean and b_pv != w_clean:
                    continue
                if " " in w_clean and b_pv != w_clean and not w_clean.startswith(b_pv):
                    continue
            elif " " in w_clean:
                continue
            gb_senses = b.get("sense_indices")
            if sense_index is not None and gb_senses and sense_index not in gb_senses:
                continue
            if sense_index is not None and not gb_senses and 0 <= sense_index < len(all_senses):
                s_hom = all_senses[sense_index].get("homograph_num")
                b_hom = b.get("homograph_num")
                if s_hom and b_hom and s_hom != b_hom:
                    continue
            title = b.get("title", "")
            content = b.get("content", "")
            bad_exs = b.get("bad_examples", [])
            rules = b.get("rules", [])
            has_alert = bool(bad_exs) or bool(rules) or "Don't say" in content or "✗" in content or "grammar" in title.lower()
            if not has_alert:
                continue

            if p_norm:
                b_pos = (b.get("pos") or "").strip().lower()
                if b_pos and b_pos != "other":
                    b_pos_norm = (
                        "noun" if b_pos.startswith("n")
                        else "verb" if b_pos.startswith("v")
                        else "adjective" if (b_pos.startswith("adj") or b_pos == "a")
                        else "adverb" if (b_pos.startswith("adv") or b_pos == "r")
                        else b_pos
                    )
                    if b_pos_norm != p_norm:
                        # Also verify whether any linked sense matches p_norm
                        linked_match = False
                        for s_i in (gb_senses or []):
                            if 0 <= s_i < len(all_senses):
                                sp = (all_senses[s_i].get("pos") or "").lower()
                                if sp.startswith(p_norm[:3]):
                                    linked_match = True
                                    break
                        if not linked_match:
                            continue

            if p_norm in ("noun", "verb"):
                c_low = content.lower()
                forb = (b.get("syntactic_constraints") or {}).get("forbidden_frames") or []
                is_noun_box = bool(
                    "countable_use" in forb
                    or re.search(rf"\b{re.escape(w_clean)}\s+is\s+(?:always\s+)?an?\s+(?:uncountable|countable|singular|plural)\s+noun\b", c_low)
                )
                is_verb_box = bool(
                    not is_noun_box
                    and re.search(rf"\b(?:you|he|she|we|they)\s+{re.escape(w_clean)}(?:s|es|ed)?\s+(?:in|at|for|on|as|with|to)\b", c_low)
                )
                if p_norm == "noun" and is_verb_box:
                    continue
                if p_norm == "verb" and is_noun_box:
                    continue

            box_res = {
                "word": w_clean,
                "title": title or "GRAMMAR ALERT",
                "content": content,
                "bad_examples": bad_exs,
                "examples": b.get("examples", []),
                "rules": rules,
                "comparison_peers": b.get("comparison_peers", []),
                "peer_details": b.get("peer_details", []),
                "syntactic_constraints": b.get("syntactic_constraints", {}),
                "sense_indices": gb_senses or [],
            }
            if quote and any(tok in content.lower() for tok in quote.lower().split() if len(tok) > 4):
                return box_res
            if not best_box:
                best_box = box_res
        return best_box

    @classmethod
    def get_ldoce_thesaurus(
        cls,
        word: str,
        sense_idx: Optional[int] = None,
        pos: Optional[str] = None,
    ) -> List[Dict[str, Any]]:

        """
        Retrieves near-synonym clusters with exact distinctions from PedLex v3.

        Combines:
        1. Legacy entry-level `thesaurus` / `language_activator` (kept for compatibility with mocks / v2 entries).
        2. OALD 10 sense-level `senses[i]["synonym_groups"]` (10,664 senses / 30,615 Oxford synonym records),
           optionally filtered by `sense_idx` and `pos` for strict sense/POS isolation.
        """
        entry = cls.get_ldoce_entry(word)
        if not entry:
            return []

        def _norm_pos(p_val: Any) -> str:
            pv = str(p_val or "").strip().lower()
            if pv.startswith("v"):
                return "verb"
            if pv.startswith("n"):
                return "noun"
            if pv.startswith("adj"):
                return "adj"
            if pv.startswith("adv"):
                return "adv"
            return pv

        target_low = str(word or "").strip().lower()
        target_pos_norm = _norm_pos(pos) if pos else ""

        out = list(entry.get("thesaurus") or [])
        seen = {(str(t.get("word", "")).strip().lower(),
                 str(t.get("distinction", "")).strip().lower()) for t in out}

        for i, s in enumerate(entry.get("senses") or []):
            if not isinstance(s, dict):
                continue
            if sense_idx is not None and i != sense_idx:
                continue
            s_pos_raw = str(s.get("pos") or "").strip().lower()
            s_pos_norm = _norm_pos(s_pos_raw)
            if target_pos_norm and s_pos_norm and s_pos_norm != target_pos_norm:
                continue
            for sg in s.get("synonym_groups") or []:
                if not isinstance(sg, dict):
                    continue
                group_hw = str(sg.get("group_headword") or "").strip()
                group_def = str(sg.get("group_def") or "").strip()
                group_reg = str(sg.get("register") or "").strip()
                candidates = list(sg.get("siblings") or [])
                if group_hw and group_hw.lower() not in {str(c).strip().lower() for c in candidates}:
                    candidates.append(group_hw)
                for raw_w in candidates:
                    w_txt = str(raw_w or "").strip()
                    w_low = w_txt.lower()
                    if not w_txt or w_low == target_low:
                        continue
                    marker = (w_low, group_def.lower())
                    if marker in seen:
                        continue
                    seen.add(marker)
                    out.append({
                        "word": w_txt,
                        "form": "phrase" if " " in w_txt else "word",
                        "distinction": group_def,
                        "example": "",
                        "grammar": "",
                        "register": group_reg,
                        "concept": group_hw,
                        "sense_idx": i,
                        "pos": s_pos_raw,
                        "source": "oald_synonym_group",
                    })
        if not out:
            for rec in cls._get_oxford_thesaurus_rows(target_low):
                r_pos_raw = str(rec.get("pos") or "").strip().lower()
                r_pos_norm = _norm_pos(r_pos_raw)
                if target_pos_norm and r_pos_norm and r_pos_norm != target_pos_norm:
                    continue
                group_hw = str(rec.get("group_headword") or "").strip()
                group_def = str(rec.get("group_def") or "").strip()
                group_reg = str(rec.get("register") or "").strip()
                candidates = list(rec.get("siblings") or [])
                if group_hw and group_hw.lower() not in {str(c).strip().lower() for c in candidates}:
                    candidates.append(group_hw)
                for raw_w in candidates:
                    w_txt = str(raw_w or "").strip()
                    w_low = w_txt.lower()
                    if not w_txt or w_low == target_low:
                        continue
                    marker = (w_low, group_def.lower())
                    if marker in seen:
                        continue
                    seen.add(marker)
                    out.append({
                        "word": w_txt,
                        "form": "phrase" if " " in w_txt else "word",
                        "distinction": group_def,
                        "example": "",
                        "grammar": "",
                        "register": group_reg,
                        "concept": group_hw,
                        "pos": r_pos_raw,
                        "source": "oxford_thesaurus_table",
                    })
        return out

    @classmethod
    def _get_oxford_thesaurus_rows(cls, word: str) -> List[Dict[str, Any]]:
        """Cached lookup in `oxford_thesaurus` (Oxford Synonyms Learner's Dictionary 2nd)."""
        w_clean = str(word or "").strip().lower()
        if not w_clean or cls._is_ldoce_disabled():
            return []
        cache = getattr(cls, "_oxford_thesaurus_rows_cache", None)
        if cache is None:
            cache = {}
            cls._oxford_thesaurus_rows_cache = cache
        if w_clean in cache:
            return cache[w_clean]
        if not cls._ensure_ldoce_conn() or cls._ldoce_conn is None:
            return []
        try:
            row = cls._ldoce_conn.execute(
                "SELECT data_json FROM oxford_thesaurus WHERE word = ?", (w_clean,)
            ).fetchone()
            parsed = json.loads(row[0]) if row and row[0] else []
            if not isinstance(parsed, list):
                parsed = []
        except Exception:
            parsed = []
        cache[w_clean] = parsed
        return parsed

    @classmethod
    def _get_ote_thesaurus_entries(cls, word: str) -> List[Dict[str, Any]]:
        """Cached lookup in `pedlex_ote_thesaurus` (Oxford Thesaurus of English)."""
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip().lower()
        if not w_clean or cls._is_ldoce_disabled():
            return []
        cache = getattr(cls, "_ote_thesaurus_cache", None)
        if cache is None:
            cache = {}
            cls._ote_thesaurus_cache = cache
        if w_clean in cache:
            return cache[w_clean]
        if not cls._ensure_ldoce_conn() or cls._ldoce_conn is None:
            return []
        if not cls._ldoce_table_exists("pedlex_ote_thesaurus"):
            return []
        by_pos_merged: Dict[str, List[Dict[str, Any]]] = {}
        try:
            for q_var in sorted(set(cls.orthographic_variants(w_clean))):
                row = cls._ldoce_conn.execute(
                    "SELECT data_json FROM pedlex_ote_thesaurus WHERE word = ?",
                    (q_var,),
                ).fetchone()
                if not row or not row[0]:
                    continue
                parsed = json.loads(row[0])
                if not isinstance(parsed, list):
                    continue
                for pb in parsed:
                    if not isinstance(pb, dict):
                        continue
                    p = str(pb.get("pos") or "other").strip().lower()
                    for s_blk in (pb.get("senses") or []):
                        if isinstance(s_blk, dict):
                            by_pos_merged.setdefault(p, []).append(s_blk)
        except Exception:
            pass
        out = [{"pos": p, "senses": blks} for p, blks in by_pos_merged.items()]
        cache[w_clean] = out
        return out

    @classmethod
    def get_ote_phrase_synonyms(cls, phrase: str) -> Set[str]:
        """Return normalized OTE synonyms for a multi-word phrase (from `pedlex_ote_thesaurus`)."""
        p_clean = re.sub(r"\s+", " ", re.sub(r"\[.*?\]|\(.*?\)", "", str(phrase or ""))).strip().lower()
        if not p_clean:
            return set()
        entries = cls._get_ote_thesaurus_entries(p_clean)
        if not entries:
            return set()
        syns: Set[str] = set()
        for pb in entries:
            for s_blk in (pb.get("senses") or []):
                if not isinstance(s_blk, dict):
                    continue
                for tok in (s_blk.get("core_synonyms") or []) + (s_blk.get("synonyms") or []):
                    t_norm = re.sub(r"\s+", " ", str(tok or "")).strip().lower()
                    if t_norm and t_norm != p_clean:
                        syns.add(t_norm)
        return syns

    @classmethod
    def get_ote_phrase_antonyms(cls, phrase: str) -> List[str]:
        """Return normalized multi-word OTE/LPV antonyms for a phrase (from `pedlex_ote_thesaurus`)."""
        p_clean = re.sub(r"\s+", " ", re.sub(r"\[.*?\]|\(.*?\)", "", str(phrase or ""))).strip().lower()
        if not p_clean:
            return []
        entries = cls._get_ote_thesaurus_entries(p_clean)
        if not entries:
            return []
        ants: List[str] = []
        for pb in entries:
            for s_blk in (pb.get("senses") or []):
                if not isinstance(s_blk, dict):
                    continue
                for tok in (s_blk.get("antonyms") or []):
                    t_norm = re.sub(r"\s+", " ", str(tok or "")).strip().lower()
                    if t_norm and " " in t_norm and t_norm != p_clean and t_norm not in ants:
                        ants.append(t_norm)
        return ants

    @classmethod
    def get_oxford_opposites(
        cls,
        word: str,
        pos: Optional[str] = None,
        sense_idx: Optional[int] = None,
    ) -> List[str]:
        """Return deduplicated Oxford Synonyms 2nd `OPP` opposites for `word` (filtered by POS and optional `sense_idx` group_headword)."""
        def _norm_pos(p_val: Any) -> str:
            pv = str(p_val or "").strip().lower()
            if pv.startswith("v"):
                return "verb"
            if pv.startswith("n"):
                return "noun"
            if pv.startswith("adj"):
                return "adj"
            if pv.startswith("adv"):
                return "adv"
            return pv

        w_low = str(word or "").strip().lower()
        target_pos_norm = _norm_pos(pos) if pos else ""

        sense_ghws: Set[str] = set()
        if sense_idx is not None:
            entry = cls.get_ldoce_entry(w_low)
            senses = (entry or {}).get("senses") or []
            if 0 <= sense_idx < len(senses):
                for sg in senses[sense_idx].get("synonym_groups") or []:
                    if isinstance(sg, dict):
                        gh = str(sg.get("group_headword") or "").strip().lower()
                        if gh:
                            sense_ghws.add(gh)

        opps: List[str] = []
        seen: Set[str] = {w_low}
        for rec in cls._get_oxford_thesaurus_rows(w_low):
            if sense_ghws:
                r_gh = str(rec.get("group_headword") or "").strip().lower()
                if r_gh not in sense_ghws:
                    continue
            else:
                r_pos_norm = _norm_pos(rec.get("pos"))
                if target_pos_norm and r_pos_norm and r_pos_norm != target_pos_norm:
                    continue
            for raw_o in rec.get("opposites") or []:
                o_low = str(raw_o or "").strip().lower()
                if o_low and o_low.isascii() and o_low not in seen:
                    seen.add(o_low)
                    opps.append(o_low)
        return opps

    @classmethod
    def is_exact_pedlex_headword(cls, word: str) -> bool:
        """
        Returns True if `word` exists in pedlex.db as an exact base headword
        (not merely resolved via suffix-stripping fallback like 'posses' -> 'posse'
        or 'fooling' -> 'fool').
        """
        if not word:
            return False
        w_clean = word.strip().lower()
        if not w_clean:
            return False

        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if conn is not None:
            conn_id = id(conn)
            if cls._exact_headword_set is None or cls._exact_headword_conn_id != conn_id:
                try:
                    rows = conn.execute("SELECT word FROM ldoce").fetchall()
                    hw_set: Set[str] = set()
                    for (raw_w,) in rows:
                        if raw_w:
                            wl = str(raw_w).strip().lower()
                            if wl:
                                hw_set.add(wl)
                                hw_set.add(re.sub(r"_\d+$", "", wl))
                    cls._exact_headword_set = frozenset(hw_set)
                    cls._exact_headword_conn_id = conn_id
                except Exception:
                    cls._exact_headword_set = None
            if cls._exact_headword_set is not None:
                return w_clean in cls._exact_headword_set

        if cls._ldoce_raw_row(w_clean) is not None:
            return True
        if cls._ldoce_raw_row(f"{w_clean}_1") is not None:
            return True
        entry = cls.get_ldoce_entry(w_clean)
        if entry and str(entry.get("word", "")).strip().lower() == w_clean:
            return True
        return False

    @classmethod
    def get_oxford_thesaurus_entries(cls, word: str) -> List[Dict[str, Any]]:
        """
        Retrieves all POS entries for `word` from the `oxford_thesaurus` table in `pedlex.db`.
        Each entry has keys: 'word', 'pos', 'senses' (where each sense has 'sense_num',
        'core_synonyms', 'example', 'synonyms', 'antonyms').
        """
        if not word:
            return []
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word)).strip().lower()
        if not w_clean:
            return []
        if w_clean in cls._oxford_thesaurus_cache:
            return cls._oxford_thesaurus_cache[w_clean]

        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if not conn:
            return []

        if not cls._ldoce_table_exists("oxford_thesaurus"):
            return []

        out: List[Dict[str, Any]] = []
        by_pos_merged: Dict[str, List[Dict[str, Any]]] = {}
        seen_sense_sigs: Set[Tuple[str, str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = set()
        try:
            for q_var in sorted(set(cls.orthographic_variants(w_clean))):
                cur = conn.execute(
                    "SELECT data_json FROM oxford_thesaurus WHERE word = ?",
                    (q_var,),
                )
                rows = cur.fetchall()
                if not rows:
                    continue
                for (data_str,) in rows:
                    try:
                        data = json.loads(data_str)
                        blks_to_add: List[Dict[str, Any]] = []
                        if isinstance(data, list):
                            blks_to_add = [b for b in data if isinstance(b, dict)]
                        elif isinstance(data, dict):
                            p_top = str(data.get("pos", "other") or "other").strip().lower()
                            for b in (data.get("senses") or []):
                                if isinstance(b, dict):
                                    b_copy = dict(b)
                                    b_copy.setdefault("pos", p_top)
                                    blks_to_add.append(b_copy)
                        for blk in blks_to_add:
                            p = str(blk.get("pos", "other") or "other").strip().lower()
                            gh_sig = str(blk.get("group_headword") or "").strip().lower()
                            sib_sig = tuple(str(x).lower() for x in (blk.get("siblings") or [])[:5])
                            core_sig = tuple(str(x).lower() for x in (blk.get("core_synonyms") or []))
                            syn_sig = tuple(str(x).lower() for x in (blk.get("synonyms") or [])[:5])
                            sig = (p, gh_sig, sib_sig, core_sig, syn_sig)
                            if sig not in seen_sense_sigs:
                                seen_sense_sigs.add(sig)
                                by_pos_merged.setdefault(p, []).append(blk)
                    except Exception:
                        pass
            for p, blks in by_pos_merged.items():
                out.append({"pos": p, "senses": blks})
        except Exception:
            pass

        cls._oxford_thesaurus_cache[w_clean] = out
        return out

    @classmethod
    def get_oxford_topic_peers(
        cls,
        word: str,
        pos: str,
        max_cefr: str = "B1",
        limit: int = 12,
        quote: Optional[str] = None,
        definition: Optional[str] = None,
        target_synsets: Optional[List[Any]] = None,
        anchor: Optional[str] = None,
        signpost: Optional[str] = None,
        sense_topics: Optional[List[Any]] = None,
    ) -> List[str]:
        """
        Retrieves same-POS, CEFR-bounded thematic co-hyponym peers from `pedlex_oxford_topics`.

        Applies sense-gating when the target word has multiple topic slugs, filtering to the
        topics best matching contextual quote, definition, target synsets, or anchor.
        Eliminates alphabetical A-Z bias by sorting candidates by CEFR distance, core defining
        lexicon priority, and deterministic hash.
        """
        import zlib
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip().lower()
        if not w_clean or cls._is_ldoce_disabled():
            return []

        pos_low = (pos or "").strip().lower()
        norm_pos = (
            "noun" if pos_low.startswith("n")
            else "verb" if pos_low.startswith("v")
            else "adjective" if pos_low.startswith("a") or pos_low == "j"
            else "adverb" if pos_low.startswith("r") or pos_low == "adv"
            else ""
        )
        if not norm_pos:
            return []

        cefr_order = getattr(cls, "CEFR_ORDER", {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6})
        max_rank = cefr_order.get((max_cefr or "B1").strip().upper(), 3)
        allowed_cefrs = tuple(k for k, v in cefr_order.items() if v <= max_rank)
        if not allowed_cefrs:
            return []

        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if not conn or not cls._ldoce_table_exists("pedlex_oxford_topics"):
            return []

        try:
            # 1. Prefer sense-level `locked_sense["topics"]` when available (zero cross-sense bleed)
            cand_slugs: List[str] = []
            if sense_topics:
                for st in sense_topics:
                    sl = str(st.get("slug") if isinstance(st, dict) else st or "").strip().lower()
                    if sl and sl not in cand_slugs:
                        cand_slugs.append(sl)
            if not cand_slugs:
                cur = conn.execute(
                    "SELECT DISTINCT topic_slug FROM pedlex_oxford_topics WHERE word = ? AND pos = ?",
                    (w_clean, norm_pos),
                )
                cand_slugs = [r[0] for r in cur.fetchall() if r and r[0]]
                if not cand_slugs:
                    lem = cls.lemma_of(w_clean)
                    if lem and lem != w_clean:
                        cur = conn.execute(
                            "SELECT DISTINCT topic_slug FROM pedlex_oxford_topics WHERE word = ? AND pos = ?",
                            (lem, norm_pos),
                        )
                        cand_slugs = [r[0] for r in cur.fetchall() if r and r[0]]
            if not cand_slugs:
                return []

            # 2. Sense-gating: If multiple candidate topics exist, score against context/definition/synsets
            winning_slugs = cand_slugs
            has_context = bool(quote or definition or target_synsets or anchor or signpost)
            if len(cand_slugs) > 1:
                # Niche sports topic pruning: if non-sports topics exist and context lacks sports cues,
                # prune domain-skewed sports topics (e.g. 'sports-ball-and-racket-sports' for 'advantage' in tennis).
                _niche_sports = {"sports-ball-and-racket-sports", "sports-other-sports", "sports-water-sports", "games-and-toys"}
                non_sports_slugs = [s for s in cand_slugs if s not in _niche_sports]
                if non_sports_slugs and any(s in _niche_sports for s in cand_slugs):
                    all_text = f"{quote or ''} {definition or ''} {anchor or ''} {signpost or ''}".lower()
                    sports_cues = {"sport", "sports", "game", "match", "tennis", "ball", "racket", "tournament", "race", "team", "player", "athlete", "championship"}
                    if not any(sc in all_text for sc in sports_cues):
                        cand_slugs = non_sports_slugs
                        winning_slugs = non_sports_slugs

            if len(cand_slugs) == 1 and has_context:
                _spec_single_domains = {
                    "cooking-and-eating", "food", "drinks",
                    "sports-ball-and-racket-sports", "sports-other-sports", "sports-water-sports",
                    "games-and-toys", "music", "art", "film-and-theatre",
                    "religion-and-festivals", "farming", "computers",
                    "biology", "physics-and-chemistry", "maths-and-measurement", "engineering",
                }
                if cand_slugs[0] in _spec_single_domains:
                    _t_ent_ox = cls.get_ldoce_entry(w_clean) or {}
                    _t_pos_senses = [
                        _s for _s in (_t_ent_ox.get("senses") or [])
                        if not _s.get("pos") or norm_pos in str(_s.get("pos")).lower()
                    ]
                    if len(_t_pos_senses) >= 2:
                        _ctx_txt = f"{quote or ''} {definition or ''} {anchor or ''} {signpost or ''}"
                        _raw_toks = set(re.findall(r"[a-zA-Z]{3,}", _ctx_txt.lower()))
                        _t_lem_ox = cls.lemma_of(w_clean)
                        _raw_toks.discard(w_clean)
                        if _t_lem_ox:
                            _raw_toks.discard(_t_lem_ox)
                        _ctx_lems = {cls.lemma_of(t) for t in _raw_toks} | _raw_toks
                        _ctx_lems.discard("")
                        if _ctx_lems:
                            _slug0 = cand_slugs[0]
                            _sws = ({cls.lemma_of(sw) for sw in _slug0.split("-")} | set(_slug0.split("-"))) - {"and", "the", "etc"}
                            _hit = bool(_sws & _ctx_lems)
                            if not _hit:
                                _ph = ",".join("?" for _ in _ctx_lems)
                                _cnt = conn.execute(
                                    f"SELECT count(DISTINCT word) FROM pedlex_oxford_topics WHERE topic_slug = ? AND word IN ({_ph})",
                                    (_slug0, *_ctx_lems),
                                ).fetchone()[0]
                                _hit = _cnt >= 3
                            if not _hit:
                                return []

            if len(cand_slugs) > 1 and has_context:
                context_text = f"{quote or ''} {definition or ''} {anchor or ''} {signpost or ''}"
                if target_synsets:
                    for s in target_synsets[:2]:
                        try:
                            context_text += f" {s.definition()} " + " ".join(s.examples())
                        except Exception:
                            pass

                raw_toks = set(re.findall(r"[a-zA-Z]{3,}", context_text.lower()))
                t_lem = cls.lemma_of(w_clean)
                raw_toks.discard(w_clean)
                if t_lem:
                    raw_toks.discard(t_lem)
                context_lemmas = {cls.lemma_of(t) for t in raw_toks} | raw_toks
                context_lemmas.discard("")

                if context_lemmas:
                    scored_slugs = []
                    for slug in cand_slugs:
                        score = 0
                        slug_raw_words = set(slug.split("-"))
                        slug_words = {cls.lemma_of(sw) for sw in slug_raw_words} | slug_raw_words
                        slug_words.discard("and")
                        slug_words.discard("the")
                        slug_words.discard("etc")

                        # Direct slug match in context
                        slug_overlap = slug_words & context_lemmas
                        score += len(slug_overlap) * 10

                        # Context words belonging to this topic
                        placeholders_ctx = ",".join("?" for _ in context_lemmas)
                        q_ctx = f"SELECT count(DISTINCT word) FROM pedlex_oxford_topics WHERE topic_slug = ? AND word IN ({placeholders_ctx})"
                        cnt = conn.execute(q_ctx, (slug, *context_lemmas)).fetchone()[0]
                        score += cnt * 2
                        scored_slugs.append((score, slug))

                    scored_slugs.sort(key=lambda x: x[0], reverse=True)
                    if scored_slugs[0][0] > 0:
                        best_score = scored_slugs[0][0]
                        winning_slugs = [s for sc, s in scored_slugs if sc >= max(1, int(best_score * 0.7))]

            # 3. Fetch candidate words from winning topics
            slug_placeholders = ",".join("?" for _ in winning_slugs)
            cefr_placeholders = ",".join("?" for _ in allowed_cefrs)
            query = f"""
                SELECT word, cefr
                FROM pedlex_oxford_topics
                WHERE topic_slug IN ({slug_placeholders})
                  AND pos = ?
                  AND word != ?
                  AND cefr IN ({cefr_placeholders})
            """
            cur = conn.execute(query, (*winning_slugs, norm_pos, w_clean, *allowed_cefrs))
            rows = cur.fetchall()
            if not rows:
                return []

            # 4. Target CEFR reference for optimal distance ranking
            t_lvl = cls.get_word_cefr(w_clean) or max_cefr
            t_rank = cefr_order.get(t_lvl, max_rank)

            seen_words: Dict[str, str] = {}
            for w, cefr in rows:
                if not w or w == w_clean or not w.isalpha():
                    continue
                if w not in seen_words:
                    seen_words[w] = cefr
                else:
                    old_dist = abs(cefr_order.get(seen_words[w], 1) - t_rank)
                    new_dist = abs(cefr_order.get(cefr, 1) - t_rank)
                    if new_dist < old_dist:
                        seen_words[w] = cefr

            # 5. Semantic relevance scoring: candidates whose definitions/examples match context cues
            # (e.g. 'endangered' matching 'animal'/'exist') rank higher than unrelated topic peers (e.g. 'furry').
            cand_rel_scores: Dict[str, int] = {}
            ctx_text_for_rel = f"{quote or ''} {definition or ''} {anchor or ''}".lower()
            if target_synsets:
                for s in target_synsets[:2]:
                    try:
                        ctx_text_for_rel += f" {s.definition()} " + " ".join(s.examples())
                    except Exception:
                        pass
            ctx_raw_toks = set(re.findall(r"[a-z]{3,}", ctx_text_for_rel)) - {w_clean, cls.lemma_of(w_clean)}
            _stopwords = {"the", "and", "for", "with", "from", "that", "this", "type", "something", "someone", "very", "have", "been"}
            ctx_content_toks = ctx_raw_toks - _stopwords

            if ctx_content_toks:
                for cand in seen_words:
                    cand_ent = cls.get_ldoce_entry(cand) if hasattr(cls, "get_ldoce_entry") else None
                    if cand_ent:
                        cand_senses = cand_ent.get("senses") or []
                        cand_def_text = " ".join(str(s.get("definition") or "") for s in cand_senses).lower()
                        cand_def_toks = set(re.findall(r"[a-z]{3,}", cand_def_text))
                        score = len(cand_def_toks & ctx_content_toks) * 2
                        cand_stems = {t[:4] for t in cand_def_toks if len(t) >= 4}
                        ctx_stems = {t[:4] for t in ctx_content_toks if len(t) >= 4}
                        score += len(cand_stems & ctx_stems)
                        if score > 0:
                            cand_rel_scores[cand] = score

            def _sort_key(item: Tuple[str, str]) -> Tuple[int, int, int, int]:
                cand, cefr = item
                cefr_dist = abs(cefr_order.get(cefr, 1) - t_rank)
                rel_score = cand_rel_scores.get(cand, 0)
                is_def = cls._lexicon_profile(cand)[0] if hasattr(cls, "_lexicon_profile") else False
                def_rank = 0 if is_def else 1
                h = zlib.crc32(f"{w_clean}:{cand}".encode("utf-8"))
                return (cefr_dist, -rel_score, def_rank, h)

            sorted_candidates = sorted(seen_words.items(), key=_sort_key)
            return [cand for cand, _ in sorted_candidates[:int(limit)]]
        except Exception:
            return []

    @classmethod
    def is_causative_psych_verb(
        cls,
        word: str,
        definition: Optional[str] = None,
        target_synsets: Optional[List[Any]] = None,
    ) -> bool:
        """
        Detects Object-Experiencer (OE) causative psych verbs (`[Stimulus] V [Experiencer]`,
        e.g. `annoy`, `surprise`, `frighten`, `confuse`, `impress`, `interest`) using LDOCE
        causative definitions plus WordNet `verb.emotion` domain confirmation.
        """
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip().lower()
        if not w_clean or not w_clean.isalpha():
            return False

        has_causative_def = bool(definition and cls._CAUSATIVE_PSYCH_DEF_RE.search(definition.strip()))
        if not has_causative_def:
            ent = cls.get_ldoce_entry(w_clean) if hasattr(cls, "get_ldoce_entry") else None
            if ent:
                v_checked = 0
                for s in ent.get("senses") or []:
                    s_pos = str(s.get("pos") or ent.get("pos") or "").lower()
                    if "verb" not in s_pos:
                        continue
                    v_checked += 1
                    s_def = str(s.get("definition") or "").strip()
                    if cls._CAUSATIVE_PSYCH_DEF_RE.search(s_def):
                        has_causative_def = True
                        break
                    if v_checked >= 2:
                        break
        if not has_causative_def:
            return False

        if target_synsets:
            return any(getattr(s, "lexfile", lambda: "")() == "verb.emotion" for s in target_synsets)

        wn = cls.get_wordnet() if hasattr(cls, "get_wordnet") else None
        if wn:
            try:
                return any(s.lexfile() == "verb.emotion" for s in wn.synsets(w_clean, "v"))
            except Exception:
                return False
        return True

    @classmethod
    def _get_causative_psych_verb_index(cls) -> List[Tuple[str, int, str]]:
        """Builds and caches `(word, core_level, cefr)` for OE causative psych verbs in `pedlex.db`."""
        if cls._CAUSATIVE_PSYCH_VERB_CACHE is not None:
            return cls._CAUSATIVE_PSYCH_VERB_CACHE
        if cls._is_ldoce_disabled():
            return []
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if not conn:
            return []

        cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        wn = cls.get_wordnet() if hasattr(cls, "get_wordnet") else None
        entries: List[Tuple[str, int, str]] = []
        seen_w: Set[str] = set()
        try:
            cur = conn.execute(
                """
                SELECT word, data_json
                FROM ldoce
                WHERE (pos LIKE '%verb%' OR pos_all LIKE '%verb%')
                  AND (
                    data_json LIKE '%make someone%'
                    OR data_json LIKE '%make somebody%'
                    OR data_json LIKE '%cause someone%'
                    OR data_json LIKE '%cause somebody%'
                  )
                """
            )
            for w, dj in cur.fetchall():
                if not w or not w.isalpha() or not w.islower() or w in seen_w:
                    continue
                try:
                    data = json.loads(dj)
                except Exception:
                    continue
                v_checked = 0
                matched = False
                for s in data.get("senses") or []:
                    s_pos = str(s.get("pos") or data.get("pos") or "").lower()
                    if "verb" not in s_pos:
                        continue
                    v_checked += 1
                    if cls._CAUSATIVE_PSYCH_DEF_RE.search(str(s.get("definition") or "").strip()):
                        matched = True
                        break
                    if v_checked >= 2:
                        break
                if not matched:
                    continue
                if wn:
                    try:
                        if not any(syn.lexfile() == "verb.emotion" for syn in wn.synsets(w, "v")):
                            continue
                    except Exception:
                        continue
                core_lvl = int(data.get("core_level") or 0)
                cefr = (cls.get_word_cefr(w) or "C2").upper()
                seen_w.add(w)
                entries.append((w, core_lvl, cefr))
        except Exception:
            return []

        entries.sort(key=lambda item: (-item[1], cefr_order.get(item[2], 6), item[0]))
        cls._CAUSATIVE_PSYCH_VERB_CACHE = entries
        return entries

    @classmethod
    def get_causative_psych_verb_peers(
        cls,
        target_word: str,
        max_cefr: str = "C2",
        exclude_words: Optional[Set[str]] = None,
        limit: int = 20,
    ) -> List[str]:
        """Retrieves CEFR-bounded OE causative psych verb peers from the cached LDOCE index."""
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(target_word or "")).strip().lower()
        if not w_clean:
            return []
        cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        max_rank = cefr_order.get((max_cefr or "C2").strip().upper(), 6)
        t_cefr = (cls.get_word_cefr(w_clean) or max_cefr or "B1").upper()
        t_rank = cefr_order.get(t_cefr, max_rank)
        excl = {str(x).strip().lower() for x in (exclude_words or set())} | {w_clean}

        pool = [
            (w, core_lvl, cefr)
            for w, core_lvl, cefr in cls._get_causative_psych_verb_index()
            if w not in excl and cefr_order.get(cefr, 6) <= max_rank
        ]
        pool.sort(
            key=lambda item: (
                -item[1],
                abs(cefr_order.get(item[2], 6) - t_rank),
                zlib.crc32(f"{w_clean}:{item[0]}".encode("utf-8")),
            )
        )
        return [w for w, _, _ in pool[:int(limit)]]

    @classmethod
    def _hyphen_adj_suffix_tag(cls, second_part: str) -> str:
        s = (second_part or "").lower()
        if s.endswith("ed"):
            return "ed"
        if s.endswith("ing"):
            return "ing"
        if s.endswith(("en", "wn", "pt", "lt", "nt", "de", "ne")):
            return "vpp"
        return "other"

    @classmethod
    def _get_hyphenated_adj_index(cls) -> List[Tuple[str, int, str, str, str]]:
        """Builds and caches `(word, core_level, cefr, prefix, suffix_tag)` for 2-part hyphenated adjectives."""
        if cls._HYPHENATED_ADJ_CACHE is not None:
            return cls._HYPHENATED_ADJ_CACHE
        if cls._is_ldoce_disabled():
            return []
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if not conn:
            return []

        cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        entries: List[Tuple[str, int, str, str, str]] = []
        seen_w: Set[str] = set()
        try:
            cur = conn.execute(
                """
                SELECT word, data_json
                FROM ldoce
                WHERE word LIKE '%-%'
                  AND (pos LIKE '%adjective%' OR pos_all LIKE '%adjective%')
                """
            )
            for w, dj in cur.fetchall():
                if not w or w in seen_w or not re.fullmatch(r"[a-z]+-[a-z]+", w):
                    continue
                try:
                    data = json.loads(dj)
                except Exception:
                    continue
                core_lvl = int(data.get("core_level") or 0)
                if hasattr(cls, "_pedlex_accessibility_profile"):
                    core_lvl = max(core_lvl, cls._pedlex_accessibility_profile(w)[0])
                cefr = (cls.get_word_cefr(w) or "C2").upper()
                p1, p2 = w.split("-", 1)
                seen_w.add(w)
                entries.append((w, core_lvl, cefr, p1, cls._hyphen_adj_suffix_tag(p2)))
        except Exception:
            return []

        entries.sort(key=lambda item: (-item[1], cefr_order.get(item[2], 6), item[0]))
        cls._HYPHENATED_ADJ_CACHE = entries
        return entries

    @classmethod
    def get_hyphenated_compound_adj_peers(
        cls,
        target_word: str,
        max_cefr: str = "C2",
        exclude_words: Optional[Set[str]] = None,
        limit: int = 20,
    ) -> List[str]:
        """Retrieves morphologically symmetric hyphenated compound adjective peers from `pedlex.db`."""
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(target_word or "")).strip().lower()
        if not w_clean or "-" not in w_clean:
            return []
        parts = w_clean.split("-")
        t_prefix = parts[0]
        t_suffix_tag = cls._hyphen_adj_suffix_tag(parts[-1])
        cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        max_rank = cefr_order.get((max_cefr or "C2").strip().upper(), 6)
        t_cefr = (cls.get_word_cefr(w_clean) or max_cefr or "B1").upper()
        t_rank = cefr_order.get(t_cefr, max_rank)
        excl = {str(x).strip().lower() for x in (exclude_words or set())} | {w_clean}

        pool = [
            item for item in cls._get_hyphenated_adj_index()
            if item[0] not in excl and cefr_order.get(item[2], 6) <= max_rank
        ]
        pool.sort(
            key=lambda item: (
                0 if item[3] == t_prefix else 1,
                0 if item[4] == t_suffix_tag else 1,
                -item[1],
                abs(cefr_order.get(item[2], 6) - t_rank),
                zlib.crc32(f"{w_clean}:{item[0]}".encode("utf-8")),
            )
        )
        return [w for w, _, _, _, _ in pool[:int(limit)]]

    @classmethod
    def _get_hyphenated_noun_index(cls) -> List[Tuple[str, int, str, str, str]]:
        """Builds and caches `(word, core_level, cefr, first_part, second_part)` for 2-part hyphenated nouns."""
        if cls._HYPHENATED_NOUN_CACHE is not None:
            return cls._HYPHENATED_NOUN_CACHE
        if cls._is_ldoce_disabled():
            return []
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if not conn:
            return []

        cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        entries: List[Tuple[str, int, str, str, str]] = []
        seen_w: Set[str] = set()
        try:
            cur = conn.execute(
                """
                SELECT word, data_json
                FROM ldoce
                WHERE word LIKE '%-%'
                  AND (pos LIKE '%noun%' OR pos_all LIKE '%noun%')
                """
            )
            for w, dj in cur.fetchall():
                if not w or w in seen_w or not re.fullmatch(r"[a-z]+-[a-z]+", w):
                    continue
                try:
                    data = json.loads(dj)
                except Exception:
                    continue
                core_lvl = int(data.get("core_level") or 0)
                if hasattr(cls, "_pedlex_accessibility_profile"):
                    core_lvl = max(core_lvl, cls._pedlex_accessibility_profile(w)[0])
                cefr = (cls.get_word_cefr(w) or "C2").upper()
                p1, p2 = w.split("-", 1)
                seen_w.add(w)
                entries.append((w, core_lvl, cefr, p1, p2))
        except Exception:
            return []

        entries.sort(key=lambda item: (-item[1], cefr_order.get(item[2], 6), item[0]))
        cls._HYPHENATED_NOUN_CACHE = entries
        return entries

    @classmethod
    def get_hyphenated_compound_noun_peers(
        cls,
        target_word: str,
        max_cefr: str = "C2",
        exclude_words: Optional[Set[str]] = None,
        limit: int = 20,
    ) -> List[str]:
        """Retrieves morphologically symmetric hyphenated compound noun peers from `pedlex.db`."""
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(target_word or "")).strip().lower()
        if not w_clean or "-" not in w_clean:
            return []
        parts = w_clean.split("-")
        t_first, t_second = parts[0], parts[-1]
        cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
        max_rank = cefr_order.get((max_cefr or "C2").strip().upper(), 6)
        t_cefr = (cls.get_word_cefr(w_clean) or max_cefr or "B1").upper()
        t_rank = cefr_order.get(t_cefr, max_rank)
        excl = {str(x).strip().lower() for x in (exclude_words or set())} | {w_clean}

        pool = [
            item for item in cls._get_hyphenated_noun_index()
            if item[0] not in excl and cefr_order.get(item[2], 6) <= max_rank
        ]
        pool.sort(
            key=lambda item: (
                0 if item[4] == t_second else 1,
                0 if item[3] == t_first else 1,
                -item[1],
                abs(cefr_order.get(item[2], 6) - t_rank),
                zlib.crc32(f"{w_clean}:{item[0]}".encode("utf-8")),
            )
        )
        return [w for w, _, _, _, _ in pool[:int(limit)]]

    @classmethod
    def get_collocation_graph_peers(
        cls,
        word: str,
        pos: str,
        limit: int = 30,
    ) -> List[str]:
        """Retrieves same-POS distributional semantic-field peers from `pedlex_collocation_peers`."""
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip().lower()
        if not w_clean or cls._is_ldoce_disabled():
            return []

        pos_low = (pos or "").strip().lower()
        norm_pos = (
            "noun" if pos_low.startswith("n")
            else "verb" if pos_low.startswith("v")
            else "adjective" if pos_low.startswith("a") or pos_low == "j"
            else ""
        )
        if not norm_pos:
            return []

        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        conn = cls._ldoce_conn
        if not conn or not cls._ldoce_table_exists("pedlex_collocation_peers"):
            return []

        try:
            cur = conn.execute(
                """
                SELECT peer
                FROM pedlex_collocation_peers
                WHERE word = ? AND pos = ?
                ORDER BY score DESC, peer ASC
                LIMIT ?
                """,
                (w_clean, norm_pos, int(limit)),
            )
            return [r[0] for r in cur.fetchall() if r and r[0]]
        except Exception:
            return []

    _pedlex_ox_syn_ant_cache: Dict[Tuple[str, str, str, str], Tuple[FrozenSet[str], Tuple[str, ...]]] = {}

    @classmethod
    def get_pedlex_and_oxford_synonyms_antonyms(
        cls,
        word: str,
        pos: Optional[str] = None,
        definition: Optional[str] = None,
        quote: Optional[str] = None,
    ) -> Tuple[Set[str], List[str]]:
        """
        Unified retrieval of synonyms (for double-key exclusion) and antonyms (for Tier 1
        polar contrast distractors) combining:
          1. PedLex `senses[].synonym`, `senses[].opposite`, `thesaurus`, and `language_activator`
          2. Oxford Thesaurus of English (`oxford_thesaurus` table: `core_synonyms`, `synonyms`, `antonyms`)

        When `definition` or `quote` is provided, sense blocks in `oxford_thesaurus` are scored
        by lexical/synonym overlap with the locked sense so polysemous words prioritize the
        matching sense's antonyms while unioning core synonyms and matched-sense synonyms.
        Returns `(synonyms_set, ordered_antonyms_list)`.
        """
        synonyms: Set[str] = set()
        antonyms: List[str] = []
        seen_ant: Set[str] = set()

        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word or "")).strip().lower()
        if not w_clean:
            return synonyms, antonyms

        norm_pos = str(pos or "").strip().lower()
        if norm_pos.startswith("v"):
            norm_pos = "verb"
        elif norm_pos.startswith("n"):
            norm_pos = "noun"
        elif norm_pos.startswith("adj") or norm_pos == "a":
            norm_pos = "adjective"
        elif norm_pos.startswith("adv") or norm_pos == "r":
            norm_pos = "adverb"

        def_key = re.sub(r"^\[.*?\]\s*", "", str(definition or "").strip().lower())
        quote_key = str(quote or "").strip().lower()[:120]
        cache_key = (w_clean, norm_pos, def_key, quote_key)
        cached_sa = cls._pedlex_ox_syn_ant_cache.get(cache_key)
        if cached_sa is not None:
            return set(cached_sa[0]), list(cached_sa[1])

        w_lemma = cls.lemma_of(w_clean) if " " not in w_clean else w_clean
        w_ortho_set: Set[str] = set(cls.orthographic_variants(w_clean)) | set(cls.orthographic_variants(w_lemma))

        _EXPLICIT_POS_MAP = {
            "verb": "verb",
            "noun": "noun",
            "adj": "adjective",
            "adjective": "adjective",
            "adv": "adverb",
            "adverb": "adverb",
        }
        _PLACEHOLDER_ONLY = {"sb", "sth", "somebody", "something", "someone"}
        _PLACEHOLDER_TOK_RE = re.compile(r"\b(?:sb|sth)\b")
        _TRAIL_POS_RE = re.compile(r"\s+(verb|noun|adjective|adj\.?|adverb|adv\.?)$")
        _TRAIL_NUM_RE = re.compile(r"\s+\d+$")

        def _extract_explicit_pos_and_clean(raw_t: str) -> Tuple[str, str]:
            t = re.sub(r"\[.*?\]|\(.*?\)", "", str(raw_t or "")).strip().lower()
            t = re.sub(r"^to\s+", "", t).strip()
            exp_pos = ""
            m_pos = _TRAIL_POS_RE.search(t)
            if m_pos:
                exp_pos = _EXPLICIT_POS_MAP.get(m_pos.group(1).rstrip("."), "")
                t = t[: m_pos.start()].strip()
            t = _TRAIL_NUM_RE.sub("", t).strip()
            if not t or t in _PLACEHOLDER_ONLY or _PLACEHOLDER_TOK_RE.search(t):
                return ("", "")
            return (t, exp_pos)

        def _clean_term(raw_t: str) -> str:
            return _extract_explicit_pos_and_clean(raw_t)[0]

        def _add_syn(raw_t: str) -> None:
            raw_s = str(raw_t or "")
            if "/" in raw_s and any(" " in seg.strip() for seg in raw_s.split("/")):
                t = _clean_term(raw_s)
                if t and t not in w_ortho_set and "/" not in t:
                    synonyms.add(t)
                return
            for part in re.split(r"[,;/]", raw_s):
                t = _clean_term(part)
                if t and t not in w_ortho_set:
                    synonyms.add(t)

        def _add_ant(raw_t: str) -> None:
            raw_s = str(raw_t or "")
            if "/" in raw_s and any(" " in seg.strip() for seg in raw_s.split("/")):
                t, exp_p = _extract_explicit_pos_and_clean(raw_s)
                if t and "/" not in t and t not in w_ortho_set and t not in seen_ant:
                    if not (exp_p and norm_pos and exp_p != norm_pos):
                        seen_ant.add(t)
                        antonyms.append(t)
                return
            for part in re.split(r"[,;/]", raw_s):
                t, exp_p = _extract_explicit_pos_and_clean(part)
                if t and t not in w_ortho_set and t not in seen_ant:
                    if not (exp_p and norm_pos and exp_p != norm_pos):
                        seen_ant.add(t)
                        antonyms.append(t)

        # 1. PedLex native entry (senses, thesaurus, language_activator)
        entry = cls.get_ldoce_entry(w_clean) or (cls.get_ldoce_entry(w_lemma) if w_lemma != w_clean else None)
        def_low = re.sub(r"^\[.*?\]\s*", "", str(definition or "").strip().lower())
        def_tokens = {
            tok for tok in re.findall(r"[a-z]{3,}", def_low)
            if tok not in {"something", "somebody", "someone", "person", "people", "thing", "things", "make", "have", "give", "used", "very", "that", "with", "from", "into", "the", "and", "for", "you", "your", "want", "not", "act"}
        }
        def_lemmas = set(def_tokens) | {cls.lemma_of(tok) for tok in def_tokens}
        quote_tokens = {
            tok for tok in re.findall(r"[a-z]{4,}", str(quote or "").lower())
            if tok not in w_ortho_set
        }
        matched_sense_syns: Set[str] = set()
        any_sense_matched_def = False
        unmatched_opps: Set[str] = set()

        if entry:
            # Bare gloss extraction (e.g. "[formal] lunch" -> "lunch" is a direct synonym)
            if def_low and len(def_low.split()) <= 2 and re.match(r"^[a-z-]+$", def_low):
                _add_syn(def_low)
                matched_sense_syns.add(def_low)

            ped_senses = entry.get("senses", [])
            _norm_d = lambda text: re.sub(r"[\s\-]+", "", re.sub(r"^\[.*?\]\s*", "", str(text or "")).strip().lower())
            norm_def_low = _norm_d(def_low)
            any_sense_matched_def = any(
                bool(
                    def_low
                    and (
                        _norm_d(s.get("definition", "")) == norm_def_low
                        or (len(norm_def_low) >= 10 and norm_def_low in _norm_d(s.get("definition", "")))
                        or (len(_norm_d(s.get("definition", ""))) >= 10 and _norm_d(s.get("definition", "")) in norm_def_low)
                    )
                )
                for s in ped_senses
            )
            unmatched_opps: Set[str] = set()
            sense_compare_raw: List[str] = []
            _target_pcode_cmp = cls._pos_code(norm_pos) if norm_pos else ""
            for s in ped_senses:
                s_def = re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower())
                norm_s_def = _norm_d(s.get("definition", ""))
                is_matched_sense = bool(
                    def_low
                    and (
                        norm_s_def == norm_def_low
                        or (len(norm_def_low) >= 10 and norm_def_low in norm_s_def)
                        or (len(norm_s_def) >= 10 and norm_s_def in norm_def_low)
                    )
                )
                s_def_toks = set(re.findall(r"[a-z]{3,}", s_def))
                allow_sense_syn = (
                    not any_sense_matched_def
                    or is_matched_sense
                    or len(s_def_toks & def_tokens) >= 2
                )
                if s_def and len(s_def.split()) <= 2 and re.match(r"^[a-z-]+$", s_def) and allow_sense_syn:
                    _add_syn(s_def)
                    if is_matched_sense or not def_low:
                        matched_sense_syns.add(s_def)
                raw_syns = s.get("synonym") or []
                for syn in ([raw_syns] if isinstance(raw_syns, str) else raw_syns):
                    if allow_sense_syn:
                        _add_syn(syn)
                    if is_matched_sense or not def_low:
                        ct = _clean_term(syn)
                        if ct:
                            matched_sense_syns.add(ct)
                raw_opps = s.get("opposite") or []
                for opp in ([raw_opps] if isinstance(raw_opps, str) else raw_opps):
                    if is_matched_sense or not def_low:
                        _add_ant(opp)
                    else:
                        ct_opp = _clean_term(opp)
                        if ct_opp:
                            unmatched_opps.add(ct_opp)
                if is_matched_sense or not def_low:
                    s_pos_cmp = cls._pos_code(s.get("pos")) if s.get("pos") else ""
                    if not (_target_pcode_cmp and s_pos_cmp and s_pos_cmp != _target_pcode_cmp):
                        raw_cmps = s.get("compare") or []
                        for cmp_it in ([raw_cmps] if isinstance(raw_cmps, str) else raw_cmps):
                            if cmp_it:
                                sense_compare_raw.append(str(cmp_it))
            # Second pass for any remaining opposites on the entry ONLY when no specific sense matched def_low
            if not any_sense_matched_def:
                _FALLBACK_DEF_STOP = {
                    "longer", "more", "less", "very", "used", "being", "having",
                    "about", "into", "from", "with", "that", "this", "some", "many", "most",
                }
                for _s_idx, s in enumerate(ped_senses):
                    if def_low and len(ped_senses) > 1 and _s_idx > 0:
                        _fb_def = re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower())
                        _fb_toks = set(re.findall(r"[a-z]{3,}", _fb_def)) - _FALLBACK_DEF_STOP
                        if not (_fb_toks & (def_tokens | quote_tokens)):
                            continue
                    raw_opps = s.get("opposite") or []
                    for opp in ([raw_opps] if isinstance(raw_opps, str) else raw_opps):
                        _add_ant(opp)
                    s_pos_cmp = cls._pos_code(s.get("pos")) if s.get("pos") else ""
                    if not (_target_pcode_cmp and s_pos_cmp and s_pos_cmp != _target_pcode_cmp):
                        raw_cmps = s.get("compare") or []
                        for cmp_it in ([raw_cmps] if isinstance(raw_cmps, str) else raw_cmps):
                            if cmp_it:
                                sense_compare_raw.append(str(cmp_it))

            thes_sections: Dict[Any, List[Dict[str, Any]]] = {}
            for th in entry.get("thesaurus", []):
                if isinstance(th, dict) and th.get("word"):
                    _add_syn(th["word"])
                    sec_k = th.get("section_index", 0)
                    thes_sections.setdefault(sec_k, []).append(th)
            if def_tokens and thes_sections:
                for _sec_k, sec_items in thes_sections.items():
                    self_dists = [
                        str(it.get("distinction", "")).lower()
                        for it in sec_items
                        if _clean_term(it.get("word", "")) in w_ortho_set
                    ]
                    if len(thes_sections) == 1 or any(
                        set(re.findall(r"[a-z]{3,}", sd)) & def_tokens for sd in self_dists
                    ):
                        for it in sec_items:
                            ct_th = _clean_term(it.get("word", ""))
                            if ct_th and ct_th not in w_ortho_set:
                                matched_sense_syns.add(ct_th)

        # 2. Oxford Thesaurus of English / Oxford Synonyms 2nd
        # Collect group_headwords from any matched OALD 10 sense's synonym_groups for sense-locked OPP selection
        matched_oald_ghws: Set[str] = set()
        if entry:
            for s in entry.get("senses") or []:
                if not isinstance(s, dict):
                    continue
                s_def_l = re.sub(r"^\s*(?:\[[^\]]+\]\s*)+", "", str(s.get("definition") or "")).strip().lower()
                if def_low and s_def_l and (s_def_l == def_low or s_def_l in def_low or def_low in s_def_l):
                    for sg in s.get("synonym_groups") or []:
                        if isinstance(sg, dict) and sg.get("group_headword"):
                            matched_oald_ghws.add(str(sg["group_headword"]).strip().lower())
        ox2_rows = list(cls._get_oxford_thesaurus_rows(w_clean))
        if w_lemma != w_clean and not ox2_rows:
            ox2_rows = list(cls._get_oxford_thesaurus_rows(w_lemma))
        ox2_candidates: List[Tuple[int, int, Dict[str, Any]]] = []
        for idx_ox, ox in enumerate(ox2_rows):
            if not isinstance(ox, dict) or not ("siblings" in ox or "opposites" in ox):
                continue
            ox_pos = str(ox.get("pos", "")).strip().lower()
            ox_gh = str(ox.get("group_headword") or "").strip().lower()
            gh_matched = bool(matched_oald_ghws and ox_gh in matched_oald_ghws)
            if not gh_matched and norm_pos and ox_pos and norm_pos in {"verb", "noun", "adjective", "adverb"}:
                if ox_pos != norm_pos:
                    continue
            ox_sibs = {_clean_term(x) for x in (ox.get("siblings") or []) if _clean_term(x)}
            ox_def_toks = set(re.findall(r"[a-z]{3,}", f"{ox.get('word_def', '')} {ox.get('group_def', '')}".lower()))
            sc2 = 20 if gh_matched else 0
            if def_lemmas:
                sc2 += len(def_lemmas & ox_def_toks) * 2 + len(def_lemmas & ox_sibs) * 4
            if matched_sense_syns:
                sc2 += len(matched_sense_syns & ox_sibs) * 3
            if quote_tokens:
                sc2 += len(quote_tokens & ox_def_toks) * 2
            ox2_candidates.append((sc2, idx_ox, ox))
        ox_entries: List[Dict[str, Any]] = []
        if not ox2_candidates:
            ox_entries = list(cls.get_oxford_thesaurus_entries(w_clean))
            if w_lemma != w_clean and not ox_entries:
                ox_entries = list(cls.get_oxford_thesaurus_entries(w_lemma))
        for ox in ox_entries:
            ox_pos = str(ox.get("pos", "")).strip().lower()
            if norm_pos and ox_pos and norm_pos in {"verb", "noun", "adjective", "adverb"}:
                if ox_pos != norm_pos:
                    continue

            senses = ox.get("senses") or []
            scored_senses = []
            for idx, s_blk in enumerate(senses):
                core_syns = [_clean_term(x) for x in (s_blk.get("core_synonyms") or []) if _clean_term(x)]
                reg_syns_map = s_blk.get("register_synonyms") or {}
                reg_syns_flat = [
                    _clean_term(x)
                    for r_list in (reg_syns_map.values() if isinstance(reg_syns_map, dict) else [])
                    for x in (r_list if isinstance(r_list, list) else [])
                    if _clean_term(x)
                ]
                all_syns = [_clean_term(x) for x in (s_blk.get("synonyms") or []) if _clean_term(x)] + reg_syns_flat
                s_ants = {_clean_term(x) for x in (s_blk.get("antonyms") or []) if _clean_term(x)}
                ex_str = str(s_blk.get("example", "")).lower()
                score = 0
                if len(senses) == 1:
                    score += 10
                else:
                    syn_set = set(all_syns) | set(core_syns)
                    overlap_def = len(def_lemmas & syn_set)
                    overlap_existing = len(matched_sense_syns & syn_set)
                    ex_tokens = set(re.findall(r"[a-z]{3,}", ex_str))
                    overlap_ex = len((def_lemmas | quote_tokens) & ex_tokens)
                    score += overlap_def * 4 + overlap_existing * 3 + overlap_ex * 2
                    if any_sense_matched_def and unmatched_opps and (s_ants & unmatched_opps):
                        score -= 5
                    if idx == 0:
                        score += 1
                scored_senses.append((score, idx, s_blk, all_syns, core_syns))

            for _sc, _idx, _s_blk, _all_syns, core_syns in scored_senses:
                # Always include core synonyms across all valid POS senses to block obvious double-keys
                for cs in core_syns:
                    _add_syn(cs)

            scored_senses.sort(key=lambda item: (-item[0], item[1]))
            has_context_signal = bool(def_lemmas or quote_tokens or matched_sense_syns) and scored_senses and scored_senses[0][0] > 1
            for rank, (sc, _idx, s_blk, all_syns, _core_syns) in enumerate(scored_senses):
                # Include full synonym/antonym list from the best-matching sense(s); only fall back to <= 2 senses when no context signal disambiguates them
                if rank == 0 or sc >= 4 or (not has_context_signal and len(scored_senses) <= 2):
                    for syn_w in all_syns:
                        _add_syn(syn_w)
                    for ant_w in (s_blk.get("antonyms") or []):
                        _add_ant(ant_w)

            # Append antonyms from remaining senses only when no context signal disambiguated a primary sense
            # (or when the primary sense had no antonyms at all, fall back to other senses of the same headword)
            if not has_context_signal or not antonyms:
                for _sc, _idx, s_blk, _all_syns, _core_syns in scored_senses:
                    for ant_w in (s_blk.get("antonyms") or []):
                        _add_ant(ant_w)

            # 1-hop Core Synonym Antonym Resolution (disabled for verbs because action/injury verbs
            # like 'scar' -> 'blemish' hop into appearance-verb antonyms like 'beautify'/'embellish'):
            # In Oxford Thesaurus, specialized headwords (e.g. 'autonomy', 'precision', 'polar', 'compulsion', 'threat')
            # often point to a core/immediate synonym ('independence', 'exactness', 'opposite', 'coercion', 'danger') where the
            # reciprocal antonym block ('dependence', 'inaccuracy', 'identical', 'persuasion', 'safety') is stored.
            if not antonyms and scored_senses and norm_pos != "verb":
                viable_s_blks = (
                    [
                        item[2]
                        for rank, item in enumerate(scored_senses)
                        if rank == 0
                        or (item[0] >= 2 if has_context_signal else item[0] >= 1)
                        or (not has_context_signal and len(scored_senses) <= 3)
                    ]
                    if norm_pos == "noun"
                    else [scored_senses[0][2]]
                )
                top_syns = {
                    _clean_term(x)
                    for sb in viable_s_blks
                    for x in ((sb.get("synonyms") or []) + (sb.get("core_synonyms") or []))
                    if _clean_term(x)
                }
                hop_candidates: List[str] = []
                if entry:
                    for s in entry.get("senses", []):
                        s_def = re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower())
                        if def_low and (s_def == def_low or def_low in s_def or s_def in def_low):
                            raw_syns = s.get("synonym") or []
                            for syn in ([raw_syns] if isinstance(raw_syns, str) else raw_syns):
                                ct = _clean_term(syn)
                                if ct and " " not in ct and ct not in hop_candidates:
                                    hop_candidates.append(ct)
                for sb in viable_s_blks:
                    for x in (sb.get("core_synonyms") or []):
                        ct = _clean_term(x)
                        if ct and " " not in ct and ct not in hop_candidates:
                            hop_candidates.append(ct)
                for sb in viable_s_blks:
                    for x in (sb.get("synonyms") or [])[:6]:
                        ct = _clean_term(x)
                        if ct and " " not in ct and ct not in hop_candidates:
                            hop_candidates.append(ct)
                max_hops = 10 if norm_pos == "noun" else 6
                # Pass 1: Strict reciprocal membership (target appears in hop candidate's synonym/core_synonym list)
                for cs in hop_candidates[:max_hops]:
                    for cs_ox in cls.get_oxford_thesaurus_entries(cs):
                        cs_pos = str(cs_ox.get("pos", "")).strip().lower()
                        if norm_pos and cs_pos and norm_pos in {"verb", "noun", "adjective", "adverb"}:
                            if cs_pos != norm_pos:
                                continue
                        for cs_blk in (cs_ox.get("senses") or []):
                            cs_syns = {_clean_term(x) for x in (cs_blk.get("synonyms") or []) if _clean_term(x)}
                            cs_core = {_clean_term(x) for x in (cs_blk.get("core_synonyms") or []) if _clean_term(x)}
                            if bool(w_ortho_set & cs_syns) or bool(w_ortho_set & cs_core):
                                for ant_w in (cs_blk.get("antonyms") or []):
                                    _add_ant(ant_w)
                # Pass 2: Fallback shared-synonym overlap only if strict reciprocal hop found no antonyms
                if not antonyms:
                    for cs in hop_candidates[:max_hops]:
                        for cs_ox in cls.get_oxford_thesaurus_entries(cs):
                            cs_pos = str(cs_ox.get("pos", "")).strip().lower()
                            if norm_pos and cs_pos and norm_pos in {"verb", "noun", "adjective", "adverb"}:
                                if cs_pos != norm_pos:
                                    continue
                            for cs_blk in (cs_ox.get("senses") or []):
                                cs_syns = {_clean_term(x) for x in (cs_blk.get("synonyms") or []) if _clean_term(x)}
                                if len(cs_syns & top_syns) >= 2:
                                    for ant_w in (cs_blk.get("antonyms") or []):
                                        _add_ant(ant_w)

            # 1-hop Reciprocal Antonym Cluster Expansion for Nouns:
            # In Oxford Thesaurus, nouns often list only 1 headword antonym (e.g., consensus -> disagreement,
            # shortage -> abundance, threat -> safety, recession -> boom). Expand verified direct noun antonyms
            # into the reciprocal opposite sense's core_synonyms so multiple distinct opposite-polarity nouns
            # are available when slots or cross-item deduplication require them.
            if norm_pos == "noun" and antonyms:
                reciprocal_targets = set(w_ortho_set) | matched_sense_syns
                if scored_senses:
                    for _sc, _idx, _sb, _asyns, _csyns in scored_senses[:2]:
                        reciprocal_targets.update(_csyns)
                seed_ants = list(antonyms)[:2]
                for ant_seed in seed_ants:
                    if " " in ant_seed:
                        continue
                    for a_ox in cls.get_oxford_thesaurus_entries(ant_seed):
                        if str(a_ox.get("pos", "")).strip().lower() != "noun":
                            continue
                        a_senses = a_ox.get("senses") or []
                        for a_blk in a_senses:
                            a_ants = {_clean_term(x) for x in (a_blk.get("antonyms") or []) if _clean_term(x)}
                            if (a_ants & reciprocal_targets) or (len(a_senses) == 1 and not a_ants):
                                for ac in (a_blk.get("core_synonyms") or []):
                                    ct_ac = _clean_term(ac)
                                    if ct_ac and " " not in ct_ac and ct_ac not in synonyms:
                                        _add_ant(ct_ac)
                                for asyn in (a_blk.get("synonyms") or [])[:4]:
                                    ct_as = _clean_term(asyn)
                                    if ct_as and " " not in ct_as and ct_as not in synonyms:
                                        _add_ant(ct_as)

        if ox2_candidates:
            ox2_candidates.sort(key=lambda item: (-item[0], item[1]))
            top_sc2 = ox2_candidates[0][0]
            has_sig2 = bool(top_sc2 > 0)
            for rank2, (sc2, _i2, ox2) in enumerate(ox2_candidates):
                if len(ox2_candidates) == 1 or rank2 == 0 or (has_sig2 and sc2 >= max(4, top_sc2 - 2)) or not has_sig2:
                    gh2 = str(ox2.get("group_headword") or "").strip()
                    if gh2:
                        _add_syn(gh2)
                    for sib2 in (ox2.get("siblings") or []):
                        _add_syn(sib2)
                    if rank2 == 0 or (has_sig2 and sc2 >= 20) or not has_sig2:
                        for opp2 in (ox2.get("opposites") or []):
                            _add_ant(opp2)

        def _shares_target_pos(cand: str) -> bool:
            if norm_pos not in {"verb", "noun", "adjective", "adverb"}:
                return True
            t_code = cls._pos_code(norm_pos)
            if not t_code:
                return True
            c_ent = cls.get_ldoce_entry(cand)
            if not c_ent:
                return False
            if norm_pos == "adjective" and str(c_ent.get("pos") or "").strip().lower() in {
                "preposition",
                "conjunction",
                "pronoun",
                "determiner",
            }:
                return False
            c_pcodes = {
                cls._pos_code(p)
                for p in (
                    list(c_ent.get("all_poses") or [])
                    + list(c_ent.get("pos_all") or [])
                    + ([c_ent.get("pos")] if c_ent.get("pos") else [])
                )
                if p
            }
            return t_code in c_pcodes

        # A. OTE (Oxford Thesaurus of English) sense-matched antonyms (+ core_synonyms when ox2 absent)
        ox2_locked_sibs: Set[str] = set()
        if ox2_candidates and (
            ox2_candidates[0][0] >= 20
            or (
                ox2_candidates[0][0] > 0
                and bool(def_lemmas or quote_tokens)
                and bool(ox2_candidates[0][2].get("opposites"))
            )
        ):
            _top_ox2 = ox2_candidates[0][2]
            ox2_locked_sibs = {
                _clean_term(x)
                for x in ([_top_ox2.get("group_headword")] + list(_top_ox2.get("siblings") or []))
                if _clean_term(x)
            } - w_ortho_set
        ote_entries = list(cls._get_ote_thesaurus_entries(w_clean))
        if w_lemma != w_clean and not ote_entries:
            ote_entries = list(cls._get_ote_thesaurus_entries(w_lemma))
        for ote in ote_entries:
            ote_pos = str(ote.get("pos") or "").strip().lower()
            if norm_pos and ote_pos and norm_pos in {"verb", "noun", "adjective", "adverb"}:
                if ote_pos != norm_pos:
                    continue
            ote_senses = ote.get("senses") or []
            scored_ote: List[Tuple[int, int, Dict[str, Any], List[str]]] = []
            for o_idx, o_blk in enumerate(ote_senses):
                o_core = [_clean_term(x) for x in (o_blk.get("core_synonyms") or []) if _clean_term(x)]
                o_syns = [_clean_term(x) for x in (o_blk.get("synonyms") or []) if _clean_term(x)]
                o_ants = {_clean_term(x) for x in (o_blk.get("antonyms") or []) if _clean_term(x)}
                o_ex = str(o_blk.get("example") or "").lower()
                o_score = 0
                if len(ote_senses) == 1:
                    o_score += 10
                else:
                    o_syn_set = set(o_core) | set(o_syns)
                    o_ex_toks = set(re.findall(r"[a-z]{3,}", o_ex))
                    o_score += (
                        len(def_lemmas & o_syn_set) * 4
                        + len(matched_sense_syns & o_syn_set) * 3
                        + len((def_lemmas | quote_tokens) & o_ex_toks) * 2
                    )
                    if any_sense_matched_def and unmatched_opps and (o_ants & unmatched_opps):
                        o_score -= 10
                    if o_idx == 0:
                        o_score += 1
                scored_ote.append((o_score, o_idx, o_blk, o_core))
            scored_ote.sort(key=lambda item: (-item[0], item[1]))
            has_sense_query = bool(def_lemmas or quote_tokens)
            has_ote_ctx = (
                bool(def_lemmas or quote_tokens or matched_sense_syns)
                and bool(scored_ote)
                and scored_ote[0][0] >= 2
            )
            if len(ote_senses) > 1 and has_sense_query and not has_ote_ctx and antonyms:
                continue
            for o_rank, (o_sc, _o_i, o_blk, o_core) in enumerate(scored_ote):
                if ox2_locked_sibs and len(ote_senses) > 1:
                    o_blk_syns = {
                        _clean_term(x)
                        for x in ((o_blk.get("core_synonyms") or []) + (o_blk.get("synonyms") or []))
                        if _clean_term(x)
                    }
                    if not (o_blk_syns & ox2_locked_sibs):
                        continue
                o_blk_ants = {_clean_term(x) for x in (o_blk.get("antonyms") or []) if _clean_term(x)}
                if any_sense_matched_def and unmatched_opps and (o_blk_ants & unmatched_opps):
                    continue
                if has_ote_ctx:
                    allow_sense = o_sc >= 2 and (o_rank == 0 or o_sc >= 4)
                elif has_sense_query and len(ote_senses) > 1:
                    allow_sense = o_rank == 0
                else:
                    allow_sense = o_rank == 0 or len(scored_ote) <= 2
                if o_rank == 0 and allow_sense and not ox2_candidates:
                    for cs_ote in o_core:
                        _add_syn(cs_ote)
                    for syn_ote in (o_blk.get("synonyms") or [])[:8]:
                        syn_clean = _clean_term(syn_ote)
                        if syn_clean and " " not in syn_clean:
                            _add_syn(syn_clean)
                if allow_sense:
                    for ant_ote in (o_blk.get("antonyms") or []):
                        ant_clean = _clean_term(ant_ote)
                        if (
                            not ant_clean
                            or " " in ant_clean
                            or ant_clean in synonyms
                            or ant_clean in w_ortho_set
                            or (any_sense_matched_def and ant_clean in unmatched_opps)
                        ):
                            continue
                        if not _shares_target_pos(ant_clean):
                            continue
                        _add_ant(ant_clean)

        # B. Oxford Synonyms 2nd `group_opposites` & `opp_groups` expansion when antonyms < 3
        if len(antonyms) < 3 and ox2_candidates:
            top_ox2 = ox2_candidates[0][2]
            for g_opp in (top_ox2.get("group_opposites") or []):
                g_clean = _clean_term(g_opp)
                if (
                    not g_clean
                    or " " in g_clean
                    or g_clean in synonyms
                    or g_clean in w_ortho_set
                    or (any_sense_matched_def and g_clean in unmatched_opps)
                ):
                    continue
                if not _shares_target_pos(g_clean):
                    continue
                _add_ant(g_clean)
            if len(antonyms) < 3:
                for og_hw in (top_ox2.get("opp_groups") or [])[:2]:
                    og_key = str(og_hw or "").strip().lower()
                    if not og_key:
                        continue
                    for og_row in cls._get_oxford_thesaurus_rows(og_key):
                        if not isinstance(og_row, dict):
                            continue
                        if str(og_row.get("group_headword") or "").strip().lower() != og_key:
                            continue
                        og_pos = str(og_row.get("pos") or "").strip().lower()
                        if norm_pos and og_pos and norm_pos in {"verb", "noun", "adjective", "adverb"}:
                            if og_pos != norm_pos:
                                continue
                        for og_sib in (og_row.get("siblings") or []):
                            s_clean = _clean_term(og_sib)
                            if (
                                not s_clean
                                or " " in s_clean
                                or s_clean in synonyms
                                or s_clean in w_ortho_set
                                or (any_sense_matched_def and s_clean in unmatched_opps)
                            ):
                                continue
                            if not _shares_target_pos(s_clean):
                                continue
                            _add_ant(s_clean)

        # 1-hop bidirectional Oxford Thesaurus synonym -> opposite rescue:
        # When direct antonyms are sparse (<2), borrow `opposites` from a synonym's
        # `oxford_thesaurus` group ONLY when that group explicitly lists the target word
        # back inside its `siblings` (prevents cross-sense drift).
        if len(antonyms) < 2 and synonyms and cls._ensure_ldoce_conn() and cls._ldoce_table_exists("oxford_thesaurus"):
            _conn_hop = cls._ldoce_conn
            _target_pos_code = cls._pos_code(norm_pos) if norm_pos else ""
            for _sw in sorted(synonyms)[:12]:
                if " " in _sw:
                    continue
                try:
                    _hrow = _conn_hop.execute(
                        "SELECT data_json FROM oxford_thesaurus WHERE word = ?",
                        (_sw,),
                    ).fetchone()
                    if not _hrow or not _hrow[0]:
                        continue
                    _hod = json.loads(_hrow[0])
                    _h_senses = _hod if isinstance(_hod, list) else (_hod.get("senses") or [])
                    for _hsn in _h_senses:
                        if not isinstance(_hsn, dict):
                            continue
                        if _target_pos_code and _hsn.get("pos"):
                            if cls._pos_code(_hsn.get("pos")) != _target_pos_code:
                                continue
                        _hsibs = {
                            _clean_term(x)
                            for x in (_hsn.get("siblings") or _hsn.get("synonyms") or [])
                            if _clean_term(x)
                        }
                        if not (_hsibs & w_ortho_set):
                            continue
                        for _hopp in (_hsn.get("opposites") or _hsn.get("antonyms") or []):
                            _ct_hopp = _clean_term(_hopp)
                            if _ct_hopp and not (any_sense_matched_def and _ct_hopp in unmatched_opps):
                                _add_ant(_hopp)
                except Exception:
                    continue

        # Sense-level OALD 10 `compare` contrast candidates (same-POS + bidirectional 1-hop synonym gate)
        if entry and sense_compare_raw:
            _cmp_target_pcode = cls._pos_code(norm_pos) if norm_pos else ""
            _has_ox_table = bool(cls._ensure_ldoce_conn() and cls._ldoce_table_exists("oxford_thesaurus"))
            _conn_cmp = cls._ldoce_conn if _has_ox_table else None
            for _raw_cmp in sense_compare_raw:
                _cmp_parts = (
                    [_raw_cmp]
                    if ("/" in _raw_cmp and any(" " in seg.strip() for seg in _raw_cmp.split("/")))
                    else re.split(r"[,;/]", _raw_cmp)
                )
                for _cpart in _cmp_parts:
                    _ct, _exp_p = _extract_explicit_pos_and_clean(_cpart)
                    if (
                        not _ct
                        or " " in _ct
                        or len(_ct) < 2
                        or _ct in w_ortho_set
                        or _ct in seen_ant
                        or (_exp_p and norm_pos and _exp_p != norm_pos)
                    ):
                        continue
                    # Gate 1: Same-POS in pedlex.db
                    _cmp_ent = cls.get_ldoce_entry(_ct)
                    if not _cmp_ent:
                        continue
                    if norm_pos in {"verb", "noun", "adjective", "adverb"} and _cmp_target_pcode:
                        _cmp_pcodes = {
                            cls._pos_code(p)
                            for p in (
                                list(_cmp_ent.get("all_poses") or [])
                                + list(_cmp_ent.get("pos_all") or [])
                                + ([_cmp_ent.get("pos")] if _cmp_ent.get("pos") else [])
                            )
                            if p
                        }
                        if _cmp_target_pcode not in _cmp_pcodes:
                            continue
                    # Gate 2: Bidirectional 1-hop synonym collision gate
                    # (a) Forward: reject if already known as a synonym/sibling of target
                    if _ct in synonyms:
                        continue
                    # (b) Reverse OALD: reject if candidate's sense synonyms or bare gloss link back to target
                    _rev_collision = False
                    for _cs in (_cmp_ent.get("senses") or []):
                        if not isinstance(_cs, dict):
                            continue
                        _cs_pcode = cls._pos_code(_cs.get("pos")) if _cs.get("pos") else ""
                        if _cmp_target_pcode and _cs_pcode and _cs_pcode != _cmp_target_pcode:
                            continue
                        _cs_syns = _cs.get("synonym") or []
                        for _csyn in ([_cs_syns] if isinstance(_cs_syns, str) else _cs_syns):
                            if _clean_term(_csyn) in w_ortho_set:
                                _rev_collision = True
                                break
                        if _rev_collision:
                            break
                        _cs_def = re.sub(r"^\[.*?\]\s*", "", str(_cs.get("definition") or "")).strip().lower()
                        if _cs_def and len(_cs_def.split()) <= 2 and re.match(r"^[a-z-]+$", _cs_def) and _cs_def in w_ortho_set:
                            _rev_collision = True
                            break
                    if _rev_collision:
                        continue
                    # (c) Reverse Oxford Thesaurus: reject if candidate's sibling/synonym group lists target back
                    if _has_ox_table and _conn_cmp is not None:
                        try:
                            _crow = _conn_cmp.execute(
                                "SELECT data_json FROM oxford_thesaurus WHERE word = ?",
                                (_ct,),
                            ).fetchone()
                            if _crow and _crow[0]:
                                _cod = json.loads(_crow[0])
                                _c_senses = _cod if isinstance(_cod, list) else (_cod.get("senses") or [])
                                for _csn in _c_senses:
                                    if not isinstance(_csn, dict):
                                        continue
                                    if _cmp_target_pcode and _csn.get("pos"):
                                        if cls._pos_code(_csn.get("pos")) != _cmp_target_pcode:
                                            continue
                                    _csibs = {
                                        _clean_term(x)
                                        for x in (_csn.get("siblings") or _csn.get("synonyms") or [])
                                        if _clean_term(x)
                                    }
                                    if _csibs & w_ortho_set:
                                        _rev_collision = True
                                        break
                        except Exception:
                            pass
                    if _rev_collision:
                        continue
                    _add_ant(_ct)

        # 0-token `-ly` adverb -> base adjective antonym bridge (e.g. rapidly -> rapid -> slow -> slowly)
        if norm_pos == "adverb" and not antonyms and w_clean.endswith("ly") and len(w_clean) >= 5 and " " not in w_clean:
            _adj_stems: List[str] = [w_clean[:-2], w_clean[:-1] + "e"]
            if w_clean.endswith("ily"):
                _adj_stems.insert(0, w_clean[:-3] + "y")
            elif w_clean.endswith("ally"):
                _adj_stems.extend([w_clean[:-4] + "al", w_clean[:-4]])
            _base_adj = None
            for _st in _adj_stems:
                if not _st or len(_st) < 3:
                    continue
                _st_ent = cls.get_ldoce_entry(_st)
                if _st_ent:
                    _st_poses = {str(p).lower() for p in (_st_ent.get("all_poses") or _st_ent.get("pos_all") or [])}
                    if _st_ent.get("pos"):
                        _st_poses.add(str(_st_ent["pos"]).lower())
                    if "adjective" in _st_poses or "adj" in _st_poses:
                        _base_adj = _st
                        break
            if _base_adj:
                _, _adj_ants = cls.get_pedlex_and_oxford_synonyms_antonyms(_base_adj, pos="a")
                for _aa in _adj_ants[:8]:
                    if not _aa or " " in _aa or not _aa.isalpha():
                        continue
                    if _aa.endswith("y") and len(_aa) > 3:
                        _adv_c = _aa[:-1] + "ily"
                    elif _aa.endswith("ic"):
                        _adv_c = _aa + "ally"
                    elif _aa.endswith("le") and len(_aa) > 3:
                        _adv_c = _aa[:-1] + "y"
                    else:
                        _adv_c = _aa + "ly"
                    _adv_ent = cls.get_ldoce_entry(_adv_c)
                    if _adv_ent:
                        _adv_poses = {str(p).lower() for p in (_adv_ent.get("all_poses") or _adv_ent.get("pos_all") or [])}
                        if _adv_ent.get("pos"):
                            _adv_poses.add(str(_adv_ent["pos"]).lower())
                        if "adverb" in _adv_poses or "adv" in _adv_poses:
                            _add_ant(_adv_c)

        # Antonyms take precedence: never classify an attested antonym as a synonym
        synonyms -= seen_ant
        cls._pedlex_ox_syn_ant_cache[cache_key] = (frozenset(synonyms), tuple(antonyms))
        return synonyms, antonyms

    @classmethod
    def get_strict_pedlex_and_oxford_synonyms(
        cls,
        word: str,
        pos: Optional[str] = None,
        definition: Optional[str] = None,
        quote: Optional[str] = None,
    ) -> Set[str]:
        """Return strict lexical synonyms from PedLex (`senses[].synonym` + bare-gloss definitions)
        and `oxford_thesaurus` (`core_synonyms` + sense-matched `synonyms`), excluding broad contrastive
        `ldoce` `thesaurus` / `language_activator` clusters."""
        w_clean = (word or "").strip().lower()
        if not w_clean:
            return set()
        norm_pos = str(pos or "").strip().lower()
        if norm_pos.startswith("v"):
            norm_pos = "verb"
        elif norm_pos.startswith("n"):
            norm_pos = "noun"
        elif norm_pos.startswith("adj") or norm_pos == "a":
            norm_pos = "adjective"
        elif norm_pos.startswith("adv") or norm_pos == "r":
            norm_pos = "adverb"
        def_low = re.sub(r"^\[.*?\]\s*", "", (definition or "").strip().lower())
        def_tokens = set(re.findall(r"[a-z]{3,}", def_low)) - {
            "the", "and", "for", "that", "with", "from", "into", "someone", "something",
            "somebody", "person", "people", "thing", "things", "way", "time", "part", "place",
            "used", "make", "have", "give", "take", "very", "more", "most", "much", "many",
        }
        w_lemma = cls.lemma_of(w_clean) if hasattr(cls, "lemma_of") and " " not in w_clean else w_clean
        w_ortho_set: Set[str] = set(cls.orthographic_variants(w_clean)) | set(cls.orthographic_variants(w_lemma))
        strict_syns: Set[str] = set()

        def _clean_t(t: str) -> str:
            t = re.sub(r"\(.*?\)|\[.*?\]", "", str(t or "")).strip().lower()
            t = re.sub(r"\b(?:something|somebody|someone|sth|sb)\b", "", t).strip()
            return re.sub(r"\s+", " ", t).strip()

        def_lemmas = set(def_tokens) | (
            {cls.lemma_of(tok) for tok in def_tokens} if hasattr(cls, "lemma_of") else set()
        )
        quote_tokens = {
            tok for tok in re.findall(r"[a-z]{4,}", str(quote or "").lower())
            if tok not in w_ortho_set
        }
        entry = cls.get_ldoce_entry(w_clean) or (cls.get_ldoce_entry(w_lemma) if w_lemma != w_clean else None)
        if entry:
            ped_senses = entry.get("senses", [])
            any_strict_sense_matched = any(
                bool(
                    def_low
                    and (
                        re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower()) == def_low
                        or def_low in re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower())
                        or (
                            len(re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower())) >= 10
                            and re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower()) in def_low
                        )
                    )
                )
                for s in ped_senses
            )
            for s in ped_senses:
                s_pos = str(s.get("pos", "")).strip().lower()
                if s_pos.startswith("v"):
                    s_pos = "verb"
                elif s_pos.startswith("n"):
                    s_pos = "noun"
                elif s_pos.startswith("adj") or s_pos == "a":
                    s_pos = "adjective"
                elif s_pos.startswith("adv") or s_pos == "r":
                    s_pos = "adverb"
                if norm_pos and s_pos and norm_pos in {"verb", "noun", "adjective", "adverb"} and s_pos != norm_pos:
                    continue
                s_def = re.sub(r"^\[.*?\]\s*", "", str(s.get("definition", "")).strip().lower())
                is_matched_sense = bool(
                    def_low
                    and (
                        s_def == def_low
                        or def_low in s_def
                        or (len(s_def) >= 10 and s_def in def_low)
                    )
                )
                s_def_toks = set(re.findall(r"[a-z]{3,}", s_def))
                if any_strict_sense_matched and not is_matched_sense and len(s_def_toks & def_tokens) < 2:
                    continue
                if s_def and len(s_def.split()) <= 2 and re.match(r"^[a-z-]+$", s_def) and s_def not in w_ortho_set:
                    strict_syns.add(s_def)
                for syn in ([s.get("synonym")] if isinstance(s.get("synonym"), str) else (s.get("synonym") or [])):
                    ct = _clean_t(syn)
                    if ct and ct not in w_ortho_set:
                        strict_syns.add(ct)

        ox_entries = list(cls.get_oxford_thesaurus_entries(w_clean))
        if w_lemma != w_clean and not ox_entries:
            ox_entries = list(cls.get_oxford_thesaurus_entries(w_lemma))
        for ox in ox_entries:
            ox_pos = str(ox.get("pos", "")).strip().lower()
            if norm_pos and ox_pos and norm_pos in {"verb", "noun", "adjective", "adverb"} and ox_pos != norm_pos:
                continue
            senses = ox.get("senses") or []
            scored = []
            for idx, s_blk in enumerate(senses):
                core_s = [_clean_t(x) for x in (s_blk.get("core_synonyms") or []) if _clean_t(x)]
                all_s = [_clean_t(x) for x in (s_blk.get("synonyms") or []) if _clean_t(x)]
                ex_tokens = set(re.findall(r"[a-z]{3,}", str(s_blk.get("example", "")).lower()))
                ov = (
                    len(def_lemmas & (set(core_s) | set(all_s))) * 4
                    + len((def_lemmas | quote_tokens) & ex_tokens) * 2
                    + (1 if idx == 0 else 0)
                )
                scored.append((ov, idx, core_s, all_s))
            scored.sort(key=lambda x: (-x[0], x[1]))
            has_sig = bool(def_tokens) and scored and scored[0][0] > 1
            for rank, (sc, _idx, core_s, all_s) in enumerate(scored):
                if rank == 0 or sc >= 4 or (not has_sig and len(scored) <= 2):
                    for cs in core_s:
                        if cs not in w_ortho_set:
                            strict_syns.add(cs)
                    for sw in all_s:
                        if sw not in w_ortho_set:
                            strict_syns.add(sw)

        _, ants = cls.get_pedlex_and_oxford_synonyms_antonyms(word, pos=pos, definition=definition, quote=quote)
        strict_syns -= set(ants)
        return strict_syns

