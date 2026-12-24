"""Build SQLite tables and derived indexes for PedLex v3."""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_WORD_RE = re.compile(r"[a-z]{3,}")
_STOP_CUES = {
    "the", "and", "for", "that", "with", "this", "from", "you", "your", "are",
    "was", "were", "have", "has", "had", "not", "but", "they", "their", "she",
    "her", "his", "him", "its", "one", "two", "all", "any", "can", "will",
    "would", "could", "should", "into", "onto", "about", "over", "under",
    "something", "somebody", "someone", "used", "especially", "often",
}
_CEFR_ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE pedlex_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE ldoce (
            word TEXT PRIMARY KEY,
            pos TEXT,
            pos_all TEXT,
            kind TEXT NOT NULL,
            base_word TEXT,
            data_json TEXT
        );
        CREATE TABLE ldoce_phrase_index (
            phrase_key TEXT NOT NULL,
            tier TEXT NOT NULL,
            host_word TEXT NOT NULL,
            sense_idx INTEGER,
            raw_phrase TEXT NOT NULL,
            PRIMARY KEY (phrase_key, tier, host_word, sense_idx, raw_phrase)
        );
        CREATE TABLE oxford_thesaurus (
            word TEXT PRIMARY KEY,
            data_json TEXT
        );
        CREATE TABLE pedlex_ote_thesaurus (
            word TEXT PRIMARY KEY,
            data_json TEXT
        );
        CREATE TABLE ldoce_sense_cue_index (
            host_word TEXT NOT NULL,
            cue_word TEXT NOT NULL,
            sense_idx INTEGER NOT NULL,
            weight INTEGER NOT NULL,
            PRIMARY KEY (host_word, cue_word, sense_idx)
        ) WITHOUT ROWID;
        CREATE TABLE pedlex_oxford_topics (
            topic_slug TEXT NOT NULL,
            pos TEXT NOT NULL,
            cefr TEXT NOT NULL,
            word TEXT NOT NULL,
            PRIMARY KEY (topic_slug, pos, word)
        );
        CREATE TABLE pedlex_collocation_peers (
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            peer TEXT NOT NULL,
            score REAL NOT NULL,
            PRIMARY KEY (word, pos, peer)
        );
        CREATE TABLE pedlex_oald_pos_cefr (
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            min_cefr TEXT,
            max_cefr TEXT,
            has_ox5000 INTEGER NOT NULL DEFAULT 0,
            sense_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (word, pos)
        );
        CREATE TABLE pedlex_bbi_valency (
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            verb_codes TEXT NOT NULL DEFAULT '[]',
            prep_patterns TEXT NOT NULL DEFAULT '[]',
            tr_prep_patterns TEXT NOT NULL DEFAULT '[]',
            comp_patterns TEXT NOT NULL DEFAULT '[]',
            verb_collocs TEXT NOT NULL DEFAULT '[]',
            adj_collocs TEXT NOT NULL DEFAULT '[]',
            raw_snippet TEXT NOT NULL DEFAULT '',
            sense_blocks TEXT NOT NULL DEFAULT '[]',
            usage_note TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (word, pos)
        );
        CREATE TABLE pedlex_cxn_index (
            subcat_group TEXT NOT NULL,
            family_id TEXT NOT NULL,
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            sense_idx INTEGER NOT NULL DEFAULT -1,
            cefr_int INTEGER NOT NULL DEFAULT 3,
            zipf_score REAL NOT NULL DEFAULT 4.0,
            canonical_pattern TEXT NOT NULL DEFAULT '',
            canonical_blank TEXT NOT NULL DEFAULT '',
            cloze_frame TEXT NOT NULL DEFAULT '',
            contrast_groups TEXT NOT NULL DEFAULT '',
            ban_groups TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (subcat_group, word, sense_idx, canonical_pattern)
        );
        CREATE TABLE pedlex_error_traps (
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            sense_idx INTEGER NOT NULL DEFAULT -1,
            trap_type TEXT NOT NULL,
            forbidden_frame TEXT NOT NULL DEFAULT '',
            bad_example TEXT NOT NULL DEFAULT '',
            good_example TEXT NOT NULL DEFAULT '',
            rule_note TEXT NOT NULL DEFAULT '',
            diff_pair TEXT NOT NULL DEFAULT '',
            translation_ready INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (word, sense_idx, trap_type, forbidden_frame, bad_example)
        );
        """
    )


def _norm_phrase_key(raw: str) -> str:
    s = re.sub(r"\([^)]*\)", "", raw.lower())
    s = re.sub(r"\b(?:sb|sth|somebody|something|one's|oneself)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:")
    return s


def populate_pedlex_v3(
    conn: sqlite3.Connection,
    entries: Dict[str, Dict[str, Any]],
    aliases: Dict[str, str],
    topic_rows: List[Tuple[str, str, str, str]],
    thesaurus_rows: List[Tuple[str, str]],
    error_trap_rows: List[Tuple[Any, ...]],
    extra_meta: Dict[str, Any],
    ote_rows: Optional[List[Tuple[str, str]]] = None,
    bbi_rows: Optional[List[Tuple[Any, ...]]] = None,
) -> Dict[str, int]:
    """Populate all tables & derived indexes in `pedlex_v3.db`."""
    counts: Dict[str, int] = {}

    # 1. Main `ldoce` compatible table (real entries + alias rows)
    entry_rows: List[Tuple[str, str, str, str, str, str]] = []
    for kl, data in entries.items():
        raw_pos_all = data.get("pos_all") or ["noun"]
        pos_all_str = ",".join(raw_pos_all) if isinstance(raw_pos_all, list) else str(raw_pos_all)
        entry_rows.append(
            (
                kl,
                data.get("pos") or "noun",
                pos_all_str,
                "article",
                "",
                json.dumps(data, ensure_ascii=False),
            )
        )
    for alias_k, target in aliases.items():
        if alias_k not in entries:
            entry_rows.append((alias_k, "", "", "alias", target, "{}"))
    conn.executemany("INSERT OR IGNORE INTO ldoce VALUES (?,?,?,?,?,?)", entry_rows)
    counts["ldoce"] = len(entry_rows)

    # 2. `oxford_thesaurus`, `pedlex_ote_thesaurus`, `pedlex_oxford_topics` & `pedlex_error_traps`
    conn.executemany("INSERT OR IGNORE INTO oxford_thesaurus VALUES (?,?)", thesaurus_rows)
    counts["oxford_thesaurus"] = len(thesaurus_rows)

    if ote_rows is not None:
        conn.executemany("INSERT OR IGNORE INTO pedlex_ote_thesaurus VALUES (?,?)", ote_rows)
        counts["pedlex_ote_thesaurus"] = len(ote_rows)

    if bbi_rows is not None:
        conn.executemany(
            "INSERT OR IGNORE INTO pedlex_bbi_valency "
            "(word, pos, verb_codes, prep_patterns, tr_prep_patterns, comp_patterns, "
            "verb_collocs, adj_collocs, raw_snippet, sense_blocks, usage_note) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            bbi_rows,
        )
        counts["pedlex_bbi_valency"] = len(bbi_rows)

    conn.executemany("INSERT OR IGNORE INTO pedlex_oxford_topics VALUES (?,?,?,?)", topic_rows)
    counts["pedlex_oxford_topics"] = len(topic_rows)

    conn.executemany("INSERT OR IGNORE INTO pedlex_error_traps VALUES (?,?,?,?,?,?,?,?,?,?)", error_trap_rows)
    counts["pedlex_error_traps"] = len(error_trap_rows)

    # 3. Derived: `pedlex_oald_pos_cefr`, `ldoce_phrase_index`, `ldoce_sense_cue_index`, `pedlex_collocation_peers`
    pos_cefr_rows: List[Tuple[str, str, str, str, int, int]] = []
    phrase_rows: List[Tuple[str, str, str, int, str]] = []
    cue_rows: List[Tuple[str, str, int, int]] = []
    # For collocation peers: map (pos, bucket, collocate) -> set of host words
    colloc_index: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
    word_collocs: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)

    for kl, data in entries.items():
        senses = data.get("senses") or []
        by_pos_cefr: Dict[str, List[str]] = defaultdict(list)
        by_pos_cnt: Counter = Counter()

        for s_idx, s in enumerate(senses):
            pos = s.get("pos") or "noun"
            by_pos_cnt[pos] += 1
            if s.get("cefr") in _CEFR_ORDER:
                by_pos_cefr[pos].append(s["cefr"])

            # Cue index from signpost, definition, examples, patterns, collocations, synonyms
            cues: Counter = Counter()
            for tok in _WORD_RE.findall((s.get("signpost") or "").lower()):
                if tok != kl and tok not in _STOP_CUES:
                    cues[tok] += 5
            for tok in _WORD_RE.findall((s.get("definition") or "").lower()):
                if tok != kl and tok not in _STOP_CUES:
                    cues[tok] += 3
            for ex in s.get("examples") or []:
                for tok in _WORD_RE.findall(ex.lower()):
                    if tok != kl and tok not in _STOP_CUES:
                        cues[tok] += 2
            for b_key, b_vals in (s.get("collocations") or {}).items():
                for val in b_vals:
                    vl = val.lower()
                    if b_key in ("adjective", "verb_obj", "subj_verb", "noun_mod", "adverb"):
                        colloc_index[(pos, b_key, vl)].add(kl)
                        word_collocs[(kl, pos)].append((b_key, vl))
                    for tok in _WORD_RE.findall(vl):
                        if tok != kl and tok not in _STOP_CUES:
                            cues[tok] += 2
            for sg in s.get("synonym_groups") or []:
                for sib in sg.get("siblings") or []:
                    if sib != kl:
                        cues[sib] += 4
            for cw, wgt in cues.most_common(40):
                cue_rows.append((kl, cw, s_idx, int(wgt)))

            for pat in s.get("patterns") or []:
                pk = _norm_phrase_key(pat)
                if " " in pk:
                    phrase_rows.append((pk, "pattern", kl, s_idx, pat))

        for pos, cnt in by_pos_cnt.items():
            cefrs = by_pos_cefr.get(pos) or []
            min_c = min(cefrs, key=lambda c: _CEFR_ORDER[c]) if cefrs else ""
            max_c = max(cefrs, key=lambda c: _CEFR_ORDER[c]) if cefrs else ""
            has_ox = 1 if (cefrs or data.get("opal")) else 0
            pos_cefr_rows.append((kl, pos, min_c, max_c, has_ox, cnt))

        for pv in data.get("phrasal_verbs") or []:
            raw_p = pv.get("phrase") or ""
            pk = _norm_phrase_key(raw_p)
            if pk:
                phrase_rows.append((pk, "phrasal_verb", kl, None, raw_p))
        for idm in data.get("idioms") or []:
            raw_i = idm.get("phrase") or ""
            pk = _norm_phrase_key(raw_i)
            if pk:
                phrase_rows.append((pk, "idiom", kl, None, raw_i))

    # Collocation peers (co-occurring collocates within same POS)
    peer_rows: List[Tuple[str, str, str, float]] = []
    for (kl, pos), pairs in word_collocs.items():
        if not pairs:
            continue
        peer_scores: Counter = Counter()
        for b_key, vl in pairs:
            for other in colloc_index.get((pos, b_key, vl), set()):
                if other != kl:
                    peer_scores[other] += 1.0
        denom = max(1.0, float(len(pairs)))
        for peer, raw_sc in peer_scores.most_common(25):
            if raw_sc >= 2.0 or len(pairs) <= 3:
                peer_rows.append((kl, pos, peer, round(raw_sc / denom, 4)))

    conn.executemany("INSERT OR IGNORE INTO pedlex_oald_pos_cefr VALUES (?,?,?,?,?,?)", pos_cefr_rows)
    conn.executemany("INSERT OR IGNORE INTO ldoce_phrase_index VALUES (?,?,?,?,?)", phrase_rows)
    conn.executemany("INSERT OR IGNORE INTO ldoce_sense_cue_index VALUES (?,?,?,?)", cue_rows)
    conn.executemany("INSERT OR IGNORE INTO pedlex_collocation_peers VALUES (?,?,?,?)", peer_rows)

    counts["pedlex_oald_pos_cefr"] = len(pos_cefr_rows)
    counts["ldoce_phrase_index"] = len(phrase_rows)
    counts["ldoce_sense_cue_index"] = len(cue_rows)
    counts["pedlex_collocation_peers"] = len(peer_rows)

    meta_rows = [
        ("schema_version", "3"),
        ("primary_backbone", "oaldpex.mdx (OALD 10)"),
        ("build_timestamp", datetime.datetime.now().isoformat(timespec="seconds")),
        ("counts", json.dumps({**counts, **extra_meta}, ensure_ascii=False)),
    ]
    conn.executemany("INSERT OR REPLACE INTO pedlex_meta VALUES (?,?)", meta_rows)
    return counts
