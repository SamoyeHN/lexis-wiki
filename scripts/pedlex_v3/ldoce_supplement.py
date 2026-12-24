"""Minimal LDOCE 6 supplemental merger (freq_tags, grammar_boxes, error_traps)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
V2_DB_PATH = PROJECT_ROOT / "librarian" / "data" / "pedlex.db"
V2_BAK_PATH = PROJECT_ROOT / "librarian" / "data" / "pedlex.db.bak"


def merge_ldoce_supplements(
    entries: Dict[str, Dict[str, Any]],
    v2_db: Path = V2_DB_PATH,
    only_words: Optional[Set[str]] = None,
) -> Dict[str, int]:
    """Attach LDOCE 6 `freq_tags` (`S1-S3`/`W1-W3`), `core_level` fallback, and `grammar_boxes`."""
    stats = {"freq_merged": 0, "grammar_boxes_merged": 0, "spoken_s1_s3": 0}
    if not v2_db.exists():
        return stats

    conn = sqlite3.connect(str(v2_db))
    try:
        cur = conn.cursor()
        if only_words:
            placeholders = ",".join("?" for _ in only_words)
            rows = cur.execute(
                f"SELECT word, data_json FROM ldoce WHERE lower(word) IN ({placeholders})",
                [w.lower() for w in only_words],
            ).fetchall()
        else:
            rows = cur.execute("SELECT word, data_json FROM ldoce").fetchall()

        for w, raw_json in rows:
            kl = str(w).strip().lower()
            entry = entries.get(kl)
            if not entry or not raw_json:
                continue
            try:
                d = json.loads(raw_json)
            except Exception:
                continue

            ft = d.get("freq_tags") or []
            if ft and not entry.get("freq_tags"):
                entry["freq_tags"] = list(ft)
                stats["freq_merged"] += 1
                if any(str(t).upper() in {"S1", "S2", "S3"} for t in ft):
                    stats["spoken_s1_s3"] += 1

            if not entry.get("core_level") and d.get("core_level"):
                cl = str(d["core_level"]).strip().upper()
                if cl in {"A1", "A2", "B1", "B2", "C1", "C2"}:
                    entry["core_level"] = cl
                elif cl in {"1", "2", "3"}:
                    entry["core_level"] = {"1": "A2", "2": "B2", "3": "C1"}[cl]

            if d.get("is_awl") and not entry.get("is_awl"):
                entry["is_awl"] = True

            gboxes = d.get("grammar_boxes") or []
            if gboxes:
                existing = entry.setdefault("grammar_boxes", [])
                seen = {json.dumps(x, sort_keys=True, ensure_ascii=False) for x in existing}
                for gb in gboxes:
                    sig = json.dumps(gb, sort_keys=True, ensure_ascii=False)
                    if sig not in seen:
                        existing.append(gb)
                        seen.add(sig)
                stats["grammar_boxes_merged"] += 1
    finally:
        conn.close()

    return stats


def collect_error_traps(
    entries: Dict[str, Dict[str, Any]],
    v2_db: Path = V2_DB_PATH,
    v2_bak: Path = V2_BAK_PATH,
    only_words: Optional[Set[str]] = None,
) -> List[Tuple[Any, ...]]:
    """Combine OALD grammar traps + LDOCE grammar_box traps + COMMON_ERROR_CORPUS (10 cols)."""
    seen_pk: Set[Tuple[str, int, str, str, str]] = set()
    rows_out: List[Tuple[Any, ...]] = []
    wanted = {w.lower() for w in only_words} if only_words else None

    def _add_row(row: Tuple[Any, ...]) -> None:
        w, pos, s_idx, t_type, forb, bad, good, note, diff_pair, ready = row
        if wanted is not None and str(w).lower() not in wanted:
            return
        pk = (str(w), int(s_idx), str(t_type), str(forb), str(bad))
        if pk in seen_pk:
            return
        seen_pk.add(pk)
        rows_out.append((str(w), str(pos), int(s_idx), str(t_type), str(forb), str(bad), str(good), str(note), str(diff_pair or ""), int(ready or 0)))

    # 1. COMMON_ERROR_CORPUS & GRAMBOX_RULE_TRAP (with diff_pair & translation_ready) from pedlex.db.bak
    if v2_bak.exists():
        conn = sqlite3.connect(str(v2_bak))
        try:
            cols = {c[1] for c in conn.execute("PRAGMA table_info(pedlex_error_traps)").fetchall()}
            if "diff_pair" in cols and "translation_ready" in cols:
                for r in conn.execute(
                    "SELECT word, pos, sense_idx, trap_type, forbidden_frame, bad_example, good_example, rule_note, diff_pair, translation_ready "
                    "FROM pedlex_error_traps WHERE trap_type IN ('COMMON_ERROR_CORPUS', 'GRAMBOX_RULE_TRAP')"
                ):
                    _add_row(r)
        finally:
            conn.close()

    # 2. GRAMBOX_RULE_TRAP fallback from pedlex.db (only if pedlex.db.bak was absent)
    if v2_db.exists() and not v2_bak.exists():
        conn = sqlite3.connect(str(v2_db))
        try:
            for r in conn.execute(
                "SELECT word, pos, sense_idx, trap_type, forbidden_frame, bad_example, good_example, rule_note "
                "FROM pedlex_error_traps WHERE trap_type IN ('GRAMBOX_RULE_TRAP', 'GRAMBOX_BADEXA')"
            ):
                _add_row((*r, "", 1 if r[3] == "GRAMBOX_BADEXA" and r[5] and r[6] else 0))
        finally:
            conn.close()

    # 3. Synthesize OALD-native grammar traps directly from OALD 10 normalized grammar tags
    for kl, entry in entries.items():
        for s_idx, s in enumerate(entry.get("senses") or []):
            pos = s.get("pos") or entry.get("pos") or "noun"
            gram = set(s.get("syntax_codes") or (s.get("grammar") if isinstance(s.get("grammar"), list) else []))
            if pos == "noun" and "U" in gram and "C" not in gram:
                _add_row((kl, "noun", s_idx, "GRAM_UNCOUNTABLE", f"a/an {kl}", "", "", "Uncountable noun in OALD 10", "", 0))
            if pos == "verb" and "I" in gram and "T" not in gram:
                _add_row((kl, "verb", s_idx, "GRAM_INTRANSITIVE", f"{kl} something", "", "", "Intransitive verb in OALD 10", "", 0))
            if pos == "adjective" and "only before noun" in gram:
                _add_row((kl, "adjective", s_idx, "GRAM_ONLY_BEFORE_NOUN", f"be {kl}", "", "", "Attributive-only adjective in OALD 10", "", 0))
            if pos == "adjective" and "not before noun" in gram:
                _add_row((kl, "adjective", s_idx, "GRAM_NOT_BEFORE_NOUN", f"{kl} noun", "", "", "Predicative-only adjective in OALD 10", "", 0))

    return rows_out


def copy_static_tables(
    src_db: Path,
    dst_conn: sqlite3.Connection,
    only_words: Optional[Set[str]] = None,
    skip_bbi: bool = False,
) -> Dict[str, int]:
    """Copy `pedlex_bbi_valency` (unless `skip_bbi=True`) and `pedlex_cxn_index` from v2 DB."""
    counts = {"pedlex_bbi_valency": 0, "pedlex_cxn_index": 0}
    if not src_db.exists():
        return counts
    src = sqlite3.connect(str(src_db))
    try:
        wanted = {w.lower() for w in only_words} if only_words else None

        if not skip_bbi:
            bbi_rows = src.execute(
                "SELECT word, pos, verb_codes, prep_patterns, tr_prep_patterns, comp_patterns, verb_collocs, adj_collocs, raw_snippet FROM pedlex_bbi_valency"
            ).fetchall()
            if wanted is not None:
                bbi_rows = [r for r in bbi_rows if str(r[0]).lower() in wanted]
            dst_conn.executemany(
                "INSERT OR IGNORE INTO pedlex_bbi_valency "
                "(word, pos, verb_codes, prep_patterns, tr_prep_patterns, comp_patterns, verb_collocs, adj_collocs, raw_snippet) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                bbi_rows,
            )
            counts["pedlex_bbi_valency"] = len(bbi_rows)

        cxn_rows = src.execute(
            "SELECT subcat_group, family_id, word, pos, sense_idx, cefr_int, zipf_score, canonical_pattern, canonical_blank, cloze_frame, contrast_groups, ban_groups FROM pedlex_cxn_index"
        ).fetchall()
        if wanted is not None:
            cxn_rows = [r for r in cxn_rows if str(r[2]).lower() in wanted]
        dst_conn.executemany(
            "INSERT OR IGNORE INTO pedlex_cxn_index VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            cxn_rows,
        )
        counts["pedlex_cxn_index"] = len(cxn_rows)
    finally:
        src.close()
    return counts
