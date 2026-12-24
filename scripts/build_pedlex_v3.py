#!/usr/bin/env python3
"""Build PedLex v3 SQLite database (`librarian/data/pedlex_v3.db`).

Usage:
  .venv/bin/python scripts/build_pedlex_v3.py --smoke   # Fast 12-word + sample build
  .venv/bin/python scripts/build_pedlex_v3.py           # Full build
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path
from typing import Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pedlex_v3.build_indexes import create_schema, populate_pedlex_v3
from scripts.pedlex_v3.bbi_mdx_parser import BBI_MDX_PATH, build_bbi_rows, parse_bbi_mdx
from scripts.pedlex_v3.ldoce_supplement import (
    V2_BAK_PATH,
    V2_DB_PATH,
    collect_error_traps,
    copy_static_tables,
    merge_ldoce_supplements,
)
from scripts.pedlex_v3.oald_parser import OALD_MDX_PATH, load_oald_mdx
from scripts.pedlex_v3.ote_parser import OTE_MDX_PATH, build_ote_rows, parse_ote_mdx
from scripts.pedlex_v3.synonyms_linker import (
    SYNONYMS_MDX_PATH,
    build_thesaurus_rows,
    link_oxford_synonyms,
)

GOLDEN_WORDS: Set[str] = {
    "obligation",
    "celebration",
    "wilderness",
    "trap",
    "charge",
    "sharp",
    "imaginable",
    "duty",
    "standby",
    "stand-by",
    "put off",
    "put",
    "come across",
    "come",
    "take advantage of",
    "advantage",
    "groceries",
    "grocery",
    "test",
    "recycle",
    "restart",
    "abolish",
    "abandon",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PedLex v3 SQLite DB")
    parser.add_argument("--smoke", action="store_true", help="Build compact smoke DB for golden words")
    parser.add_argument("--out", type=str, default="", help="Override output DB path")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else (
        PROJECT_ROOT / "librarian" / "data" / ("pedlex_v3_smoke.db" if args.smoke else "pedlex_v3.db")
    )
    only_words = GOLDEN_WORDS if args.smoke else None

    t0 = time.time()
    print(f"[1/5] Parsing OALD 10 ({OALD_MDX_PATH.name}) {'[SMOKE]' if args.smoke else '[FULL]'}...")
    entries, aliases, topic_rows = load_oald_mdx(OALD_MDX_PATH, only_words=only_words)
    print(f"      -> entries={len(entries)}, aliases={len(aliases)}, topics={len(topic_rows)} ({time.time()-t0:.1f}s)")

    t1 = time.time()
    print(f"[2/6] Linking Official OLECT ({SYNONYMS_MDX_PATH.name})...")
    syn_records, syn_stats = link_oxford_synonyms(entries, SYNONYMS_MDX_PATH, only_words=only_words)
    thesaurus_rows = build_thesaurus_rows(syn_records)
    print(f"      -> {syn_stats}, thesaurus_rows={len(thesaurus_rows)} ({time.time()-t1:.1f}s)")

    t1b = time.time()
    print(f"[3/6] Parsing OTE ({OTE_MDX_PATH.name})...")
    ote_parsed = parse_ote_mdx(OTE_MDX_PATH, only_words=only_words)
    ote_rows = build_ote_rows(ote_parsed)
    print(f"      -> ote_rows={len(ote_rows)} ({time.time()-t1b:.1f}s)")

    bbi_rows = None
    if BBI_MDX_PATH.exists():
        t1c = time.time()
        print("[3c/6] Parsing BBI 3rd Ed. MDX...")
        bbi_parsed = parse_bbi_mdx(BBI_MDX_PATH, only_words=only_words)
        bbi_rows = build_bbi_rows(bbi_parsed)
        print(f"      -> bbi_rows={len(bbi_rows)} ({time.time()-t1c:.1f}s)")

    t2 = time.time()
    print("[4/6] Merging LDOCE 6 minimal supplements (freq_tags, grammar_boxes, error_traps)...")
    supp_stats = merge_ldoce_supplements(entries, v2_db=V2_DB_PATH, only_words=only_words)
    error_trap_rows = collect_error_traps(entries, v2_db=V2_DB_PATH, v2_bak=V2_BAK_PATH, only_words=only_words)
    print(f"      -> {supp_stats}, error_trap_rows={len(error_trap_rows)} ({time.time()-t2:.1f}s)")

    t3 = time.time()
    print(f"[5/6] Writing SQLite database -> {out_path}...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        create_schema(conn)
        counts = populate_pedlex_v3(
            conn,
            entries=entries,
            aliases=aliases,
            topic_rows=topic_rows,
            thesaurus_rows=thesaurus_rows,
            error_trap_rows=error_trap_rows,
            extra_meta={"syn_stats": syn_stats, "supp_stats": supp_stats, "smoke": bool(args.smoke)},
            ote_rows=ote_rows,
            bbi_rows=bbi_rows,
        )
        static_counts = copy_static_tables(
            V2_DB_PATH, conn, only_words=only_words, skip_bbi=(bbi_rows is not None)
        )
        if bbi_rows is not None:
            static_counts.pop("pedlex_bbi_valency", None)
        counts.update(static_counts)
        conn.commit()
        print("[6/6] Running ANALYZE & VACUUM...")
        conn.execute("ANALYZE")
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()

    if out_path.exists():
        out_path.unlink()
    tmp_path.rename(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done in {time.time()-t0:.1f}s! Output: {out_path} ({size_mb:.1f} MB)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
