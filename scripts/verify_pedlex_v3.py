#!/usr/bin/env python3
"""Automated quality & regression verification for PedLex v3 SQLite DB."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "librarian" / "data" / "pedlex_v3.db"

GOLDEN_CHECKLIST = [
    "obligation",
    "celebration",
    "wilderness",
    "trap",
    "charge",
    "sharp",
    "imaginable",
    "duty",
    "standby",
    "put off",
    "come across",
    "take advantage of",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PedLex v3 SQLite DB")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB))
    args = parser.parse_args()

    db_path = Path(args.db)
    assert db_path.exists(), f"Missing DB: {db_path}"
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    print(f"=== VERIFYING {db_path} ({db_path.stat().st_size / 1e6:.1f} MB) ===")
    for k, v in cur.execute("SELECT key, value FROM pedlex_meta ORDER BY key").fetchall():
        print(f"  meta[{k}]: {v[:200]}")

    # 1. Cleanliness scan over up to 5,000 examples
    rows = cur.execute("SELECT word, kind, base_word, data_json FROM ldoce WHERE kind='article'").fetchall()
    clean_stats = Counter()
    ex_checked = 0
    senses_total = 0
    senses_with_cefr = 0
    senses_with_snip = 0
    senses_shared_snip = 0
    senses_with_syn = 0
    entries_with_s1_s3 = 0
    entries_with_opal = 0

    for w, kind, base_w, raw_j in rows:
        d = json.loads(raw_j)
        if any(str(t).upper() in {"S1", "S2", "S3"} for t in (d.get("freq_tags") or [])):
            entries_with_s1_s3 += 1
        if d.get("opal"):
            entries_with_opal += 1
        for s in d.get("senses") or []:
            senses_total += 1
            if s.get("cefr"):
                senses_with_cefr += 1
            if s.get("collocations"):
                senses_with_snip += 1
            if s.get("is_shared_snippet"):
                senses_shared_snip += 1
            if s.get("synonym_groups"):
                senses_with_syn += 1
            for ex in s.get("examples") or []:
                if ex_checked >= 5000:
                    continue
                ex_checked += 1
                if re.search(r"[\u4e00-\u9fff]", ex):
                    clean_stats["leftover_cjk"] += 1
                if re.search(r"\s+[,.;:?!]", ex):
                    clean_stats["space_before_punct"] += 1
                if "(=" in ex:
                    clean_stats["leftover_gl"] += 1
                if re.search(r"[\u2009\u00a0\u202f]", ex):
                    clean_stats["leftover_thinspace"] += 1

    print("\n=== COVERAGE & CLEANLINESS ===")
    print(f"  articles={len(rows)}, senses={senses_total}, cefr_senses={senses_with_cefr}")
    print(f"  snippet_senses={senses_with_snip} (shared={senses_shared_snip}), synonym_linked_senses={senses_with_syn}")
    print(f"  entries_with_S1_S3={entries_with_s1_s3}, entries_with_OPAL={entries_with_opal}")
    print(f"  examples_checked={ex_checked}, cleanliness_defects={dict(clean_stats)}")

    trap_counts = cur.execute(
        "SELECT trap_type, COUNT(*), SUM(translation_ready) FROM pedlex_error_traps GROUP BY trap_type ORDER BY COUNT(*) DESC"
    ).fetchall()
    print("  error_traps:", trap_counts)

    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "oxford_thesaurus" in tables:
        ox_tot = cur.execute("SELECT COUNT(*) FROM oxford_thesaurus").fetchone()[0]
        ox_bad = cur.execute(
            "SELECT COUNT(*) FROM oxford_thesaurus WHERE word LIKE '% / %' OR word GLOB '*[^ -~]*'"
        ).fetchone()[0]
        print(f"  oxford_thesaurus: rows={ox_tot}, junk_or_non_ascii={ox_bad}")
    if "pedlex_ote_thesaurus" in tables:
        ote_tot = cur.execute("SELECT COUNT(*) FROM pedlex_ote_thesaurus").fetchone()[0]
        ote_ant_hw = 0
        for (dj,) in cur.execute("SELECT data_json FROM pedlex_ote_thesaurus"):
            if any(
                s.get("antonyms")
                for pb in json.loads(dj)
                for s in (pb.get("senses") or [])
            ):
                ote_ant_hw += 1
        print(f"  pedlex_ote_thesaurus: rows={ote_tot}, headwords_with_antonyms={ote_ant_hw}")
    if "pedlex_bbi_valency" in tables:
        bbi_tot = cur.execute("SELECT COUNT(*) FROM pedlex_bbi_valency").fetchone()[0]
        bbi_cols = {r[1] for r in cur.execute("PRAGMA table_info(pedlex_bbi_valency)").fetchall()}
        bbi_un = 0
        bbi_sb = 0
        if "usage_note" in bbi_cols:
            bbi_un = cur.execute("SELECT COUNT(*) FROM pedlex_bbi_valency WHERE usage_note != ''").fetchone()[0]
        if "sense_blocks" in bbi_cols:
            for (sb_j,) in cur.execute("SELECT sense_blocks FROM pedlex_bbi_valency"):
                sb = json.loads(sb_j or "[]")
                if len(sb) >= 2 or (sb and sb[0].get("gloss")):
                    bbi_sb += 1
        print(f"  pedlex_bbi_valency: rows={bbi_tot}, with_sense_blocks={bbi_sb}, with_usage_note={bbi_un}")

    # 2. Golden 12 audit
    print("\n=== GOLDEN 12 AUDIT ===")
    for target in GOLDEN_CHECKLIST:
        row = cur.execute("SELECT kind, base_word, data_json FROM ldoce WHERE word=?", (target,)).fetchone()
        if not row:
            print(f"  [MISSING] {target}")
            continue
        kind, base_w, raw_j = row
        if kind == "alias":
            # Check phrase index or parent entry
            ph_hits = cur.execute(
                "SELECT tier, host_word, raw_phrase FROM ldoce_phrase_index WHERE phrase_key LIKE ? LIMIT 3",
                (f"%{target}%",),
            ).fetchall()
            print(f"  [{target}] alias -> '{base_w}' | phrase_index_hits={ph_hits}")
            continue
        d = json.loads(raw_j)
        senses = d.get("senses") or []
        print(
            f"  [{target}] pos={d.get('all_poses')} cefr={d.get('core_level')} "
            f"freq={d.get('freq_tags')} opal={d.get('opal')} senses={len(senses)} "
            f"pvs={len(d.get('phrasal_verbs') or [])} idms={len(d.get('idioms') or [])}"
        )
        for i, s in enumerate(senses[:3]):
            print(
                f"    s[{i}] ({s.get('pos')}, cefr={s.get('cefr')}, gram={s.get('grammar')}): "
                f"pats={s.get('patterns')[:2]} | ex0={repr((s.get('examples') or [''])[0][:65])} "
                f"| snip_keys={list((s.get('collocations') or {}).keys())} (shared={s.get('is_shared_snippet')}) "
                f"| syn_grps={[g.get('group_headword') for g in (s.get('synonym_groups') or [])]}"
            )
    conn.close()


if __name__ == "__main__":
    main()
