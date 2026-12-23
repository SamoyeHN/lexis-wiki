#!/usr/bin/env python3
"""
One-time offline enrichment script: OALD 10 (word, pos) CEFR -> pedlex.db (`pedlex_oald_pos_cefr`).

Parses `<div class="entry">...<span class="pos">...</span>...<li class="sense" cefr="...">`
from OALD 10 MDX, normalizes POS ('noun', 'verb', 'adjective', 'adverb'), computes
(min_cefr, max_cefr, has_ox5000, sense_count) per (word, pos), filters to headwords
present in `ldoce`, and writes `pedlex_oald_pos_cefr` in a single SQLite transaction.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from mdict_utils.reader import MDX

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "librarian" / "data" / "pedlex.db"
OALD_MDX_PATH = Path("/mnt/d/English/Dictionary/mdx/Oxford/牛津高阶英汉双解词典第10版/oaldpex.mdx")

POS_MAP: Dict[str, str] = {
    "noun": "noun",
    "n": "noun",
    "verb": "verb",
    "v": "verb",
    "adjective": "adjective",
    "adj": "adjective",
    "adverb": "adverb",
    "adv": "adverb",
}
CEFR_RANK: Dict[str, int] = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}

_ENTRY_SPLIT_RE = re.compile(r'(?=<div[^>]*class="entry"|<entry\b)')
_POS_RE = re.compile(r'<span[^>]*class="pos"[^>]*>([^<]+)</span>', re.I)
_SENSE_ATTR_RE = re.compile(r'<li\b([^>]*class="sense"[^>]*)>', re.I)
_CEFR_ATTR_RE = re.compile(r'\bcefr="([a-c][12])"', re.I)
_FKCEFR_ATTR_RE = re.compile(r'\bfkcefr="([a-c][12])"', re.I)


def _normalize_pos(raw_pos: str) -> str:
    p = re.sub(r"[^a-z]", "", (raw_pos or "").strip().lower())
    return POS_MAP.get(p, "")


def _min_cefr(a: Optional[str], b: Optional[str]) -> Optional[str]:
    if not a:
        return b
    if not b:
        return a
    return a if CEFR_RANK[a] <= CEFR_RANK[b] else b


def _max_cefr(a: Optional[str], b: Optional[str]) -> Optional[str]:
    if not a:
        return b
    if not b:
        return a
    return a if CEFR_RANK[a] >= CEFR_RANK[b] else b


def main() -> None:
    if not OALD_MDX_PATH.exists():
        raise FileNotFoundError(f"OALD10 MDX not found: {OALD_MDX_PATH}")
    if not DB_PATH.exists():
        raise FileNotFoundError(f"pedlex.db not found: {DB_PATH}")

    conn = sqlite3.connect(str(DB_PATH))
    ldoce_words: Set[str] = {
        r[0].strip().lower()
        for r in conn.execute("SELECT word FROM ldoce").fetchall()
        if r and r[0]
    }
    print(f"Loaded {len(ldoce_words):,} ldoce headwords.")

    mdx = MDX(str(OALD_MDX_PATH))
    # (word, pos) -> [min_cefr, max_cefr, has_ox5000, sense_count]
    agg: Dict[Tuple[str, str], List] = {}
    scanned = 0

    for k_bytes, v_bytes in mdx.items():
        head = k_bytes.decode("utf-8", errors="ignore").strip().lower()
        if not head or head.startswith("@") or " " in head or head not in ldoce_words:
            continue
        html = v_bytes.decode("utf-8", errors="ignore")
        if not html or html.startswith("@@@LINK="):
            continue
        scanned += 1

        for blk in _ENTRY_SPLIT_RE.split(html):
            m_pos = _POS_RE.search(blk)
            if not m_pos:
                continue
            pos = _normalize_pos(m_pos.group(1))
            if not pos:
                continue
            sense_attrs = _SENSE_ATTR_RE.findall(blk)
            if not sense_attrs:
                continue
            cefrs: List[str] = []
            for attrs in sense_attrs:
                mc = _CEFR_ATTR_RE.search(attrs) or _FKCEFR_ATTR_RE.search(attrs)
                if mc:
                    c = mc.group(1).upper()
                    if c in CEFR_RANK:
                        cefrs.append(c)

            cur_min = min(cefrs, key=lambda x: CEFR_RANK[x]) if cefrs else None
            cur_max = max(cefrs, key=lambda x: CEFR_RANK[x]) if cefrs else None
            has_ox = 1 if cefrs else 0
            s_cnt = len(sense_attrs)

            key = (head, pos)
            if key not in agg:
                agg[key] = [cur_min, cur_max, has_ox, s_cnt]
            else:
                prev = agg[key]
                prev[0] = _min_cefr(prev[0], cur_min)
                prev[1] = _max_cefr(prev[1], cur_max)
                prev[2] = 1 if (prev[2] or has_ox) else 0
                prev[3] += s_cnt

    rows = [
        (w, pos, vals[0], vals[1], vals[2], vals[3])
        for (w, pos), vals in agg.items()
    ]
    print(f"Scanned {scanned:,} OALD10 entries -> {len(rows):,} (word, pos) rows.")

    with conn:
        conn.execute("DROP TABLE IF EXISTS pedlex_oald_pos_cefr")
        conn.execute(
            """
            CREATE TABLE pedlex_oald_pos_cefr (
                word TEXT NOT NULL,
                pos TEXT NOT NULL,
                min_cefr TEXT,
                max_cefr TEXT,
                has_ox5000 INTEGER NOT NULL DEFAULT 0,
                sense_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (word, pos)
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO pedlex_oald_pos_cefr (word, pos, min_cefr, max_cefr, has_ox5000, sense_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("CREATE INDEX idx_oald_pos_cefr_word ON pedlex_oald_pos_cefr (word)")

    for w in ("corner", "spring", "table", "frame", "screen", "weather", "process"):
        res = conn.execute(
            "SELECT pos, min_cefr, max_cefr, has_ox5000, sense_count FROM pedlex_oald_pos_cefr WHERE word = ?",
            (w,),
        ).fetchall()
        print(f"  {w:10s}: {res}")
    conn.close()


if __name__ == "__main__":
    main()
