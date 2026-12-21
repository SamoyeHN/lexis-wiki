# -*- coding: utf-8 -*-
"""0-token deterministic stress test suite for cross-lesson CEFR, vocab, expression, and grammar extraction."""

from __future__ import annotations

import glob
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from librarian.linguistics import LinguisticEngine as LE

PEDLEX_DB = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"
WIKI_DIR = Path(__file__).resolve().parent.parent / "wiki"

_SERIES_PREFIXES = ("Book_1_", "Book_2_", "Book_3_", "Book_4_", "NCE_Book_3_", "NCE_Book_4_")
_CEFR_RANK = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
_VALID_EXPR_TYPES = {"phrasal verb", "set phrase", "idiom", "collocation"}
_ORPHAN_POSS_RE = re.compile(r"(?:^|\s)[’']s\b")


def _strip_frontmatter(md_text: str) -> str:
    if md_text.startswith("---"):
        parts = md_text.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return md_text.strip()


def _load_stratified_passages() -> List[Tuple[str, str, str]]:
    """Return up to 12 deterministic (series, unit_name, passage_text) tuples."""
    all_paths = sorted(glob.glob(str(WIKI_DIR / "*" / "sources" / "*.md")))
    selected: List[Tuple[str, str, str]] = []
    for prefix in _SERIES_PREFIXES:
        matches = [p for p in all_paths if Path(p).parts[-3].startswith(prefix)]
        for p in matches[:2]:
            unit = Path(p).parts[-3]
            text = _strip_frontmatter(Path(p).read_text(encoding="utf-8", errors="ignore"))
            if len(text.split()) >= 80:
                selected.append((prefix.rstrip("_"), unit, text))
    return selected


_PASSAGES = _load_stratified_passages()

pytestmark = pytest.mark.skipif(
    not PEDLEX_DB.exists() or len(_PASSAGES) < 6,
    reason="pedlex.db or sufficient wiki/*/sources/*.md passages not available",
)


def _normalize_cefr_output(res) -> str:
    if isinstance(res, dict):
        return str(res.get("cefr_level") or res.get("level") or "").strip().upper()
    if isinstance(res, tuple):
        return str(res[0] or "").strip().upper()
    return str(res or "").strip().upper()


def test_stress_cross_book_cefr_calibration_monotonicity():
    ranks_by_series: Dict[str, List[int]] = defaultdict(list)
    bad_levels: List[str] = []

    for series, unit, text in _PASSAGES:
        w_lvl = _normalize_cefr_output(LE.calculate_text_cefr(text))
        s_lvl = _normalize_cefr_output(LE.calculate_text_cefr(text, mode="spoken"))
        if w_lvl not in _CEFR_RANK:
            bad_levels.append(f"{unit}: written={w_lvl!r}")
        else:
            ranks_by_series[series].append(_CEFR_RANK[w_lvl])
        if s_lvl not in _CEFR_RANK:
            bad_levels.append(f"{unit}: spoken={s_lvl!r}")

    assert not bad_levels, f"Invalid CEFR levels: {bad_levels}"

    low_ranks = ranks_by_series.get("Book_1", [])
    high_ranks = ranks_by_series.get("Book_4", []) + ranks_by_series.get("NCE_Book_4", [])
    if low_ranks and high_ranks:
        low_mean = sum(low_ranks) / len(low_ranks)
        high_mean = sum(high_ranks) / len(high_ranks)
        assert high_mean >= low_mean, (
            f"Expected Book_4/NCE_Book_4 CEFR >= Book_1, got high={high_mean:.2f} vs low={low_mean:.2f} "
            f"(by_series={dict(ranks_by_series)})"
        )


def test_stress_cross_lesson_vocab_and_expression_extraction():
    conn = sqlite3.connect(str(PEDLEX_DB))
    try:
        alias_words = {
            r[0].strip().lower()
            for r in conn.execute("SELECT word FROM ldoce WHERE kind = 'alias'")
            if r[0]
        }
    finally:
        conn.close()

    violations: Dict[str, List[str]] = defaultdict(list)

    for _series, unit, text in _PASSAGES:
        cands = LE.mine_vocabulary_skeletons(text, target_count=20)
        seen_w: set[str] = set()
        for c in cands:
            w = str(c.get("word") or "").strip().lower()
            pos = str(c.get("part_of_speech") or c.get("pos") or "").strip().lower()
            if w in seen_w:
                violations["DUPLICATE_VOCAB_LEMMA"].append(f"{unit}: {w!r}")
            seen_w.add(w)
            if (
                " " not in w
                and pos == "noun"
                and w.endswith("s")
                and not w.endswith(("ss", "us", "is", "as"))
                and w in alias_words
            ):
                violations["PLURAL_ALIAS_LEAK"].append(f"{unit}: {w!r}")

        exprs = LE.extract_deterministic_expressions(
            text, target_count=8, enable_llm_disambiguation=False
        )
        for ex in exprs:
            ew = str(ex.get("word") or "").strip()
            etype = str(ex.get("type") or ex.get("part_of_speech") or "").strip().lower()
            if etype not in _VALID_EXPR_TYPES:
                violations["INVALID_EXPRESSION_TYPE"].append(f"{unit}: {ew!r} type={etype!r}")
            elif etype == "collocation":
                clean_ew = re.sub(r"\[.*?\]|\(.*?\)", " ", ew).strip().lower()
                clean_ew = re.sub(r"\s+", " ", clean_ew)
                p_info = LE.lookup_ldoce_phrase(clean_ew)
                if p_info and len(p_info) >= 3 and p_info[2] == "idiom":
                    violations["IDIOM_LABELED_COLLOCATION"].append(f"{unit}: {ew!r} -> {p_info!r}")

            ew_no_slots = re.sub(r"\[[^\]]*\]", "", ew)
            if any(ch in ew_no_slots for ch in ("…", "+", "/")) or _ORPHAN_POSS_RE.search(ew_no_slots):
                violations["EXPRESSION_ARTIFACT"].append(f"{unit}: {ew!r}")
            if not str(ex.get("definition") or "").strip() or not str(ex.get("quoted_sentence") or "").strip():
                violations["EXPRESSION_EMPTY_FIELDS"].append(
                    f"{unit}: {ew!r} def={bool(ex.get('definition'))} quote={bool(ex.get('quoted_sentence'))}"
                )

    if violations:
        lines = [f"Cross-lesson vocab/expression stress test ({len(_PASSAGES)} passages) found violations:"]
        for kind, items in sorted(violations.items()):
            lines.append(f"  {kind}: {len(items)} violation(s)")
            for ex in items[:12]:
                lines.append(f"    - {ex}")
            if len(items) > 12:
                lines.append(f"    ... (+{len(items) - 12} more)")
        pytest.fail("\n".join(lines))


def test_stress_cross_lesson_grammar_extraction_and_dedup():
    violations: Dict[str, List[str]] = defaultdict(list)

    for _series, unit, text in _PASSAGES:
        items = LE.extract_deterministic_grammar(text, target_count=6)
        seen_pat: set[tuple[str, str]] = set()
        seen_fronted_part: int = 0

        for it in items:
            cat = str(it.get("category") or "").strip()
            pat = str(it.get("profile_id") or it.get("pattern_formula") or "").strip()
            topic = str(it.get("syntax_topic") or "").strip()
            quote = str(it.get("quoted_sentence") or it.get("quote") or "").strip()
            band = str(it.get("cefr_band") or it.get("cefr_level") or "").strip().upper()
            valid_bands = {"A1_A2", "B1_B2", "C1_C2"} | set(_CEFR_RANK)

            if not cat or not pat or not topic or not quote or (band and band not in valid_bands):
                violations["EMPTY_GRAMMAR_FIELDS"].append(
                    f"{unit}: cat={cat!r} pat={pat!r} topic={topic!r} band={band!r} quote={bool(quote)}"
                )

            key = (cat.lower(), pat.lower())
            if key in seen_pat:
                violations["DUPLICATE_GRAMMAR_PATTERN"].append(f"{unit}: {key!r}")
            seen_pat.add(key)

            pat_low = f"{pat} {topic}".lower()
            if "fronted" in pat_low and "participle" in pat_low:
                seen_fronted_part += 1
            if "parataxis_verb_stacking" in pat_low and not re.search(r"\band\b", quote, re.I):
                violations["PARATAXIS_MISSING_AND"].append(f"{unit}: {pat!r} quote={quote!r}")

        if seen_fronted_part > 1:
            violations["DUPLICATE_FRONTED_PARTICIPLE_FAMILY"].append(
                f"{unit}: {seen_fronted_part} fronted-participle items"
            )

    if violations:
        lines = [f"Cross-lesson grammar stress test ({len(_PASSAGES)} passages) found violations:"]
        for kind, items in sorted(violations.items()):
            lines.append(f"  {kind}: {len(items)} violation(s)")
            for ex in items[:12]:
                lines.append(f"    - {ex}")
            if len(items) > 12:
                lines.append(f"    ... (+{len(items) - 12} more)")
        pytest.fail("\n".join(lines))
