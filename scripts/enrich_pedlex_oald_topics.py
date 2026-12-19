#!/usr/bin/env python3
"""
One-time offline enrichment script: OALD 10 Oxford Topics -> pedlex.db (`pedlex_oxford_topics`).

Extracts `@topic_<slug>_level=<cefr>` index entries from OALD 10 MDX, normalizes POS
('noun', 'verb', 'adjective', 'adverb') and CEFR ('A1'..'C2'), filters to headwords
present in `ldoce`, and writes `pedlex_oxford_topics` in a single SQLite transaction.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Set, Tuple

from bs4 import BeautifulSoup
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
VALID_CEFRS = {"A1", "A2", "B1", "B2", "C1", "C2"}


def _normalize_pos(raw_pos: str) -> str:
    p = re.sub(r"[^a-z]", "", (raw_pos or "").strip().lower())
    return POS_MAP.get(p, "")


def main() -> None:
    if not OALD_MDX_PATH.exists():
        raise FileNotFoundError(f"OALD10 MDX not found: {OALD_MDX_PATH}")
    if not DB_PATH.exists():
        raise FileNotFoundError(f"pedlex.db not found: {DB_PATH}")

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT word FROM ldoce WHERE kind IN ('article', 'derived')")
    known_words: Set[str] = {r[0].strip().lower() for r in cur.fetchall() if r[0]}
    print(f"Loaded {len(known_words)} known headwords from pedlex.db")

    mdx = MDX(str(OALD_MDX_PATH))
    topic_key_re = re.compile(r"^@topic_([a-z0-9-]+)_level=([a-c][12])$", re.I)

    rows_to_insert: Set[Tuple[str, str, str, str]] = set()
    topic_slugs: Set[str] = set()

    for k_bytes, v_bytes in mdx.items():
        k_str = k_bytes.decode("utf-8", "ignore").strip()
        m = topic_key_re.match(k_str)
        if not m:
            continue
        topic_slug = m.group(1).lower()
        key_cefr = m.group(2).upper()
        topic_slugs.add(topic_slug)

        html = v_bytes.decode("utf-8", "ignore")
        soup = BeautifulSoup(html, "html.parser")
        for li in soup.find_all("li"):
            a_tag = li.find("a", href=True)
            if not a_tag:
                continue
            word = a_tag.get_text(" ", strip=True).lower()
            if not word or " " in word or not re.match(r"^[a-z][a-z-]*$", word):
                continue
            if word not in known_words:
                continue

            pos_tag = li.find("span", class_="pos")
            norm_pos = _normalize_pos(pos_tag.get_text(" ", strip=True) if pos_tag else "")
            if not norm_pos:
                continue

            belong_tag = li.find("span", class_="belong-to")
            cefr = (belong_tag.get_text(" ", strip=True) if belong_tag else key_cefr).upper()
            if cefr not in VALID_CEFRS:
                cefr = key_cefr

            rows_to_insert.add((topic_slug, norm_pos, cefr, word))

    print(f"Parsed {len(topic_slugs)} topic-level buckets -> {len(rows_to_insert)} unique (topic, pos, cefr, word) rows")
    if len(rows_to_insert) < 100:
        raise RuntimeError(f"Unexpectedly few rows parsed ({len(rows_to_insert)}); aborting.")

    with conn:
        conn.execute("DROP TABLE IF EXISTS pedlex_oxford_topics")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pedlex_oxford_topics (
                topic_slug TEXT NOT NULL,
                pos TEXT NOT NULL,
                cefr TEXT NOT NULL,
                word TEXT NOT NULL,
                PRIMARY KEY (topic_slug, pos, word)
            )
            """
        )
        conn.executemany(
            "INSERT OR IGNORE INTO pedlex_oxford_topics (topic_slug, pos, cefr, word) VALUES (?, ?, ?, ?)",
            sorted(rows_to_insert),
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_oxford_topics_word_pos ON pedlex_oxford_topics (word, pos)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_oxford_topics_lookup ON pedlex_oxford_topics (topic_slug, pos, cefr)"
        )

    # Verification samples
    for probe_w, probe_p in [("hospital", "noun"), ("internet", "noun"), ("cook", "verb")]:
        cur.execute(
            """
            SELECT DISTINCT t2.word, t2.cefr, t2.topic_slug
            FROM pedlex_oxford_topics t1
            JOIN pedlex_oxford_topics t2
              ON t1.topic_slug = t2.topic_slug AND t1.pos = t2.pos
            WHERE t1.word = ? AND t1.pos = ? AND t2.word != ? AND t2.cefr IN ('A1', 'A2', 'B1')
            ORDER BY t2.cefr, t2.word
            LIMIT 10
            """,
            (probe_w, probe_p, probe_w),
        )
        print(f"Sample A1-B1 peers for {probe_w}#{probe_p}: {cur.fetchall()}")

    conn.close()
    print("Done: pedlex_oxford_topics populated successfully.")


if __name__ == "__main__":
    main()
