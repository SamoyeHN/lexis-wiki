#!/usr/bin/env python3
"""
One-time offline enrichment script: BBI Combinatory Dictionary of English (3rd Ed., 2010 PDF)
-> `pedlex.db` (`pedlex_bbi_valency` table).

Parses the InDesign-typeset 2-column PDF cleanly without OCR, extracts headword+POS
valency codes (`A`–`S`, `d`), governed prepositions, complement patterns (`to_inf`,
`that_clause`, `that_subj`, `cannot_stand_alone`, `doing`, `intr`/`tr`), and noun
lexical collocations (`verb_collocs`, `adj_collocs`), then populates `pedlex_bbi_valency`
without mutating `ldoce.data_json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF_PATH = Path("/mnt/d/Books/The BBICombinatory Dictionary of English.pdf")
DEFAULT_DB_PATH = PROJECT_ROOT / "librarian" / "data" / "pedlex.db"

BODY_START_PAGE = 43  # 0-based page index (PDF p. 44)

HYPHEN_KEEP_PREFIXES = {
    "self", "non", "anti", "co", "ex", "well", "ill", "all", "high", "low",
    "long", "short", "old", "new", "hard", "open", "half", "full", "clear",
    "foreign", "cross", "multi", "pre", "post", "re", "sub", "over", "under",
    "out", "up", "down", "off", "on", "in", "by", "mid", "two", "three",
    "four", "five", "six", "twenty", "eighteen", "nineteenth",
}

PREPOSITIONS = {
    "about", "above", "across", "after", "against", "along", "among", "around",
    "as", "at", "before", "behind", "below", "beneath", "beside", "between",
    "beyond", "by", "down", "during", "for", "from", "in", "into", "like",
    "near", "of", "off", "on", "onto", "out", "out of", "over", "past",
    "through", "throughout", "to", "toward", "towards", "under", "underneath",
    "until", "up", "upon", "with", "within", "without",
}

POS_MAP = {
    "v.": "verb",
    "n.": "noun",
    "adj.": "adjective",
    "adv.": "adverb",
}

VERB_CODE_RE = re.compile(r"\(\s*([A-S]|d)(?:\s*;([^)]*))?\s*\)")
PAGE_FOOTER_RE = re.compile(r"^\s*[–—-]\s*\d+\s*[–—-]\s*$")
ROMAN_SUFFIX_RE = re.compile(r"\s+(?:I|II|III|IV|V)$")
PAREN_LABEL_RE = re.compile(r"\([^)]*\)")
QUOTE_GLOSS_RE = re.compile(r'"[^"]*"')
SEGMENT_SPLIT_RE = re.compile(r"(?:^|\s)\d+\.\s+")


def _normalize_unicode(text: str) -> str:
    return (
        text.replace("\u2009", " ")
        .replace("\u200a", " ")
        .replace("\u00a0", " ")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00ac", " ")
    )


def _load_ldoce_vocab(db_path: Path) -> Tuple[Set[str], Set[str]]:
    """Load lowercase LDOCE headwords (full + core/high-freq) for hyphen & coverage checks."""
    all_words: Set[str] = set()
    core_words: Set[str] = set()
    if not db_path.exists():
        return all_words, core_words
    conn = sqlite3.connect(str(db_path))
    try:
        for w, raw in conn.execute("SELECT word, data_json FROM ldoce").fetchall():
            base = re.sub(r"_\d+$", "", w.strip().lower())
            if not base:
                continue
            all_words.add(base)
            try:
                d = json.loads(raw)
                if d.get("core_level") or d.get("freq_tags"):
                    core_words.add(base)
            except Exception:
                pass
    finally:
        conn.close()
    return all_words, core_words


def _join_lines(lines: List[str], ldoce_words: Set[str]) -> str:
    """Join continuation lines, resolving soft line-end hyphenation cleanly."""
    if not lines:
        return ""
    out = lines[0].rstrip()
    for nxt in lines[1:]:
        nxt_s = nxt.lstrip()
        if not nxt_s:
            continue
        if out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and nxt_s[0].islower():
            m_left = re.search(r"([A-Za-z]+)-$", out)
            m_right = re.match(r"^([a-z]+)", nxt_s)
            if m_left and m_right:
                w1 = m_left.group(1).lower()
                w2 = m_right.group(1).lower()
                hyphenated = f"{w1}-{w2}"
                solid = f"{w1}{w2}"
                if w1 in HYPHEN_KEEP_PREFIXES or (hyphenated in ldoce_words and solid not in ldoce_words):
                    out = out + nxt_s
                else:
                    out = out[:-1] + nxt_s
                continue
        out = out + " " + nxt_s
    return re.sub(r"\s+", " ", _normalize_unicode(out)).strip()


def extract_raw_entries(pdf_path: Path, ldoce_words: Set[str]) -> List[Tuple[str, str]]:
    """Extract linear `(headword_raw, full_entry_text)` pairs from the 2-column BBI PDF."""
    doc = pymupdf.open(str(pdf_path))
    entries: List[Tuple[str, str]] = []
    cur_hw: Optional[str] = None
    cur_lines: List[str] = []

    for page_idx in range(BODY_START_PAGE, len(doc)):
        page_lines: List[Tuple[int, float, bool, str, str]] = []
        for blk in doc[page_idx].get_text("dict").get("blocks", []):
            if blk["bbox"][1] < 55:
                continue
            for ln in blk.get("lines", []):
                spans = ln.get("spans", [])
                if not spans:
                    continue
                s0 = spans[0]
                if "MyriadPro" in s0.get("font", ""):
                    continue
                txt = "".join(s.get("text", "") for s in spans)
                txt_norm = _normalize_unicode(txt).strip()
                if not txt_norm or PAGE_FOOTER_RE.match(txt_norm):
                    continue
                x0 = s0["bbox"][0]
                y0 = s0["bbox"][1]
                col = 1 if x0 >= 200 else 0
                hw_cand = _normalize_unicode(s0.get("text", "")).strip()
                is_hw = (
                    s0.get("font") == "Times-Bold"
                    and 7.8 <= s0.get("size", 0.0) <= 9.0
                    and (x0 < 62 or 225 <= x0 <= 250)
                    and bool(hw_cand)
                    and not hw_cand[0].isdigit()
                )
                page_lines.append((col, y0, is_hw, hw_cand, txt))

        page_lines.sort(key=lambda r: (r[0], r[1]))
        for _, _, is_hw, hw_cand, txt in page_lines:
            if is_hw:
                if cur_hw is not None and cur_lines:
                    entries.append((cur_hw, _join_lines(cur_lines, ldoce_words)))
                cur_hw = hw_cand
                cur_lines = [txt]
            elif cur_hw is not None:
                cur_lines.append(txt)

    if cur_hw is not None and cur_lines:
        entries.append((cur_hw, _join_lines(cur_lines, ldoce_words)))
    return entries


def _clean_colloc_phrase(raw: str) -> str:
    s = PAREN_LABEL_RE.sub(" ", raw)
    s = QUOTE_GLOSS_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,:;!?-–—/")
    return s.lower()


def _extract_preps(body: str, pos: str = "") -> Set[str]:
    """Extract governed prepositions following `~` (e.g. `~ about, on`, `a ~ into`)."""
    preps: Set[str] = set()
    segments = SEGMENT_SPLIT_RE.split(body) if pos == "noun" else [body]
    for seg in segments:
        seg_s = seg.strip()
        if not seg_s:
            continue
        if pos == "noun":
            # Skip V+N collocation segments (`to display, show ~ ; to inflict ~ on`)
            # so verb-governed prepositions do not leak into the noun's own prep_patterns.
            before_tilde = seg_s.split("~", 1)[0] if "~" in seg_s else ""
            if before_tilde.lower().lstrip().startswith("to "):
                continue
        # Strip simile idioms (`as ~ as`) and infinitive formulas (`~ to + inf.`)
        seg_clean = re.sub(r"\bas\s+~\s+as\b", " ", seg_s, flags=re.IGNORECASE)
        seg_clean = re.sub(r"~\s*to\s*\+\s*inf\.?", " ", seg_clean, flags=re.IGNORECASE)
        for m in re.finditer(r"~\s+([a-z][a-z,\s;/]{0,45}?)(?=\s*(?:\(|\[|\d+\.|~|$|to\s*\+\s*inf|that\s*\+\s*clause))", seg_clean):
            chunk = m.group(1)
            for part in re.split(r"[,;/]", chunk):
                cand = part.strip().lower()
                if cand in PREPOSITIONS:
                    preps.add(cand)
                else:
                    toks = cand.split()
                    if toks and toks[0] in PREPOSITIONS:
                        preps.add(toks[0])
                    else:
                        break
    return preps


def _extract_noun_collocs(body: str) -> Tuple[Set[str], Set[str]]:
    """Extract V+N (`verb_collocs`) and ADJ+N (`adj_collocs`) from BBI noun numbered segments."""
    verb_collocs: Set[str] = set()
    adj_collocs: Set[str] = set()
    for seg in SEGMENT_SPLIT_RE.split(body):
        seg_clean = PAREN_LABEL_RE.sub(" ", seg)
        seg_clean = QUOTE_GLOSS_RE.sub(" ", seg_clean)
        seg_clean = re.sub(r"\s+", " ", seg_clean).strip()
        if "~" not in seg_clean:
            continue
        before_tilde = seg_clean.split("~", 1)[0].strip()
        if not before_tilde:
            continue
        # Verb + Noun pattern: starts with "to <verb> ..." and ends with optional det
        if before_tilde.lower().startswith("to "):
            v_part = re.sub(r"^to\s+", "", before_tilde, flags=re.IGNORECASE)
            v_part = re.sub(r"\b(?:a|an|the|one's|smb\.'s|somebody's)\s*$", "", v_part, flags=re.IGNORECASE).strip()
            for item in re.split(r"[,;]", v_part):
                phrase = _clean_colloc_phrase(item)
                phrase = re.sub(
                    r"\s+(?:smb|smt|sb|sth|someone|something|somebody|oneself)\b.*$",
                    "",
                    phrase,
                ).strip()
                words = phrase.split()
                if (
                    1 <= len(words) <= 4
                    and words[0] not in {"no", "gi", "be"}
                    and len(words[0]) >= 2
                    and all(re.match(r"^[a-z'-]+$", w) for w in words)
                ):
                    verb_collocs.add(phrase)
        # Adj + Noun pattern: starts with "a/an <adj>; <adj> ~" or bare "<adj>; <adj> ~"
        elif not re.search(r"\b(?:to\s*\+\s*inf|that\s*\+\s*clause)\b", seg_clean):
            a_part = re.sub(r"^(?:a|an|the)\s+", "", before_tilde, flags=re.IGNORECASE).strip()
            # Skip prepositional or grammatical frames like "a bit, piece of" or "in a ~"
            if re.search(r"\b(?:of|for|in|on|with|about|against|between|from|into|over)\s*$", a_part.lower()):
                continue
            _NON_ADJ_STARTERS = PREPOSITIONS | {
                "a", "an", "the", "my", "your", "his", "her", "its", "our", "their",
                "this", "that", "these", "those", "some", "any", "no", "tv",
            }
            for item in re.split(r"[,;]", a_part):
                phrase = _clean_colloc_phrase(item)
                phrase = re.sub(r"^(?:a|an|the)\s+", "", phrase).strip()
                words = phrase.split()
                if (
                    1 <= len(words) <= 2
                    and words[0] not in _NON_ADJ_STARTERS
                    and len(phrase) >= 3
                    and all(re.match(r"^[a-z'-]+$", w) for w in words)
                ):
                    adj_collocs.add(phrase)
    return verb_collocs, adj_collocs


def _parse_pos_section(pos: str, body: str) -> Dict[str, Any]:
    verb_codes: Set[str] = set()
    comp_patterns: Set[str] = set()
    prep_patterns: Set[str] = set()
    tr_prep_patterns: Set[str] = set()
    verb_collocs: Set[str] = set()
    adj_collocs: Set[str] = set()

    if pos == "verb":
        for seg in SEGMENT_SPLIT_RE.split(body):
            seg_s = seg.strip()
            if not seg_s:
                continue
            seg_has_intr = False
            seg_has_tr = False
            seg_has_d = False
            for m in VERB_CODE_RE.finditer(seg_s):
                code = m.group(1)
                quals = (m.group(2) or "").lower()
                verb_codes.add(code)
                if code in ("D", "d"):
                    seg_has_d = True
                if code == "L" and "subj" in quals:
                    verb_codes.add("L_subj")
                    comp_patterns.add("that_subj")
                if code in ("G", "K"):
                    comp_patterns.add("doing")
                if code == "L":
                    comp_patterns.add("that_clause")
                if code in ("E", "H"):
                    comp_patterns.add("to_inf")
                is_intr = bool(re.search(r"\bintr\b", quals))
                is_tr = bool(re.search(r"\btr\b", quals))
                if is_intr:
                    comp_patterns.add("intr")
                    if code in ("D", "d"):
                        seg_has_intr = True
                if is_tr:
                    comp_patterns.add("tr")
                    if code in ("D", "d"):
                        seg_has_tr = True
                if re.search(r"\brefl\b", quals):
                    comp_patterns.add("refl")
                if "must have an object" in quals:
                    comp_patterns.add("obj_req")
            if seg_has_d:
                seg_preps = _extract_preps(seg_s, pos="verb")
                if seg_has_intr or not seg_has_tr:
                    prep_patterns.update(seg_preps)
                if seg_has_tr:
                    tr_prep_patterns.update(seg_preps)
    else:
        prep_patterns = _extract_preps(body, pos=pos)
        if re.search(r"~\s*to\s*\+\s*inf", body):
            comp_patterns.add("to_inf")
        if re.search(r"~\s*that\s*\+\s*clause", body):
            comp_patterns.add("that_clause")
            if re.search(r"that\s*\+\s*clause[^()]*\bsubj\b", body):
                comp_patterns.add("that_subj")
        if "cannot stand alone" in body.lower():
            comp_patterns.add("cannot_stand_alone")
        if pos == "noun":
            verb_collocs, adj_collocs = _extract_noun_collocs(body)

    return {
        "verb_codes": verb_codes,
        "prep_patterns": prep_patterns,
        "tr_prep_patterns": tr_prep_patterns,
        "comp_patterns": comp_patterns,
        "verb_collocs": verb_collocs,
        "adj_collocs": adj_collocs,
        "raw_snippet": body[:400],
    }


def parse_entries(
    raw_entries: List[Tuple[str, str]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Parse raw `(headword, text)` entries into merged `(word, pos) -> record` map."""
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for hw_raw, full_txt in raw_entries:
        # Strip leading headword from full_txt to get the body
        body_start = full_txt
        if full_txt.startswith(hw_raw):
            body_start = full_txt[len(hw_raw):].strip()

        # Clean headword variants: strip Roman numeral I/II/III/IV, split comma variants
        hw_clean = ROMAN_SUFFIX_RE.sub("", hw_raw).strip()
        variants = [v.strip().lower() for v in hw_clean.split(",") if v.strip()]
        variants = [v for v in variants if re.match(r"^[a-z][a-z\s'-]*$", v)]
        if not variants:
            continue

        # Detect POS marker at start of body
        m_pos = re.match(r"^(?:(?:I|II|III)\s+)?(v\.|n\.|adj\.|adv\.)\s*(.*)$", body_start)
        if not m_pos:
            continue
        pos = POS_MAP.get(m_pos.group(1))
        if not pos:
            continue
        body = m_pos.group(2).strip()
        if not body or re.match(r"^\(?see\b", body.lower()):
            continue

        parsed = _parse_pos_section(pos, body)
        if not (
            parsed["verb_codes"]
            or parsed["prep_patterns"]
            or parsed["tr_prep_patterns"]
            or parsed["comp_patterns"]
            or parsed["verb_collocs"]
            or parsed["adj_collocs"]
        ):
            continue

        for w in variants:
            key = (w, pos)
            if key not in records:
                records[key] = {
                    "verb_codes": set(parsed["verb_codes"]),
                    "prep_patterns": set(parsed["prep_patterns"]),
                    "tr_prep_patterns": set(parsed["tr_prep_patterns"]),
                    "comp_patterns": set(parsed["comp_patterns"]),
                    "verb_collocs": set(parsed["verb_collocs"]),
                    "adj_collocs": set(parsed["adj_collocs"]),
                    "raw_snippet": parsed["raw_snippet"],
                }
            else:
                rec = records[key]
                rec["verb_codes"].update(parsed["verb_codes"])
                rec["prep_patterns"].update(parsed["prep_patterns"])
                rec["tr_prep_patterns"].update(parsed["tr_prep_patterns"])
                rec["comp_patterns"].update(parsed["comp_patterns"])
                rec["verb_collocs"].update(parsed["verb_collocs"])
                rec["adj_collocs"].update(parsed["adj_collocs"])

    return records


def write_to_db(db_path: Path, records: Dict[Tuple[str, str], Dict[str, Any]]) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        with conn:
            conn.execute("DROP TABLE IF EXISTS pedlex_bbi_valency")
            conn.execute(
                """
                CREATE TABLE pedlex_bbi_valency (
                    word             TEXT NOT NULL,
                    pos              TEXT NOT NULL,
                    verb_codes       TEXT NOT NULL DEFAULT '[]',
                    prep_patterns    TEXT NOT NULL DEFAULT '[]',
                    tr_prep_patterns TEXT NOT NULL DEFAULT '[]',
                    comp_patterns    TEXT NOT NULL DEFAULT '[]',
                    verb_collocs     TEXT NOT NULL DEFAULT '[]',
                    adj_collocs      TEXT NOT NULL DEFAULT '[]',
                    raw_snippet      TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (word, pos)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_bbi_word ON pedlex_bbi_valency(word)")
            rows = [
                (
                    w,
                    pos,
                    json.dumps(sorted(rec["verb_codes"]), ensure_ascii=False),
                    json.dumps(sorted(rec["prep_patterns"]), ensure_ascii=False),
                    json.dumps(sorted(rec["tr_prep_patterns"]), ensure_ascii=False),
                    json.dumps(sorted(rec["comp_patterns"]), ensure_ascii=False),
                    json.dumps(sorted(rec["verb_collocs"]), ensure_ascii=False),
                    json.dumps(sorted(rec["adj_collocs"]), ensure_ascii=False),
                    rec["raw_snippet"],
                )
                for (w, pos), rec in sorted(records.items())
            ]
            conn.executemany(
                """
                INSERT INTO pedlex_bbi_valency
                    (word, pos, verb_codes, prep_patterns, tr_prep_patterns, comp_patterns, verb_collocs, adj_collocs, raw_snippet)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest BBI 3rd Ed PDF into pedlex_bbi_valency.")
    parser.add_argument("--pdf-path", type=Path, default=DEFAULT_PDF_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Parse and print verification report without writing DB.")
    args = parser.parse_args()

    ldoce_words, core_words = _load_ldoce_vocab(args.db_path)
    raw_entries = extract_raw_entries(args.pdf_path, ldoce_words)
    records = parse_entries(raw_entries)

    pos_counts = Counter(pos for _, pos in records)
    bbi_words = {w for w, _ in records}
    print(f"Raw PDF entries extracted: {len(raw_entries)}")
    print(f"Structured (word, pos) records: {len(records)} | by POS: {dict(pos_counts)}")
    print(f"Unique BBI words: {len(bbi_words)} | LDOCE overlap: {len(bbi_words & ldoce_words)} | Core overlap: {len(bbi_words & core_words)}")

    spot_words = ["suggest", "insist", "avoid", "hard", "decision", "advice", "raid", "make"]
    print("\n--- Spot-Check ---")
    for sw in spot_words:
        for (w, pos), rec in sorted(records.items()):
            if w == sw:
                print(
                    f"[{w} | {pos}] vcodes={sorted(rec['verb_codes'])} "
                    f"preps={sorted(rec['prep_patterns'])} "
                    f"comps={sorted(rec['comp_patterns'])} "
                    f"v_collocs={sorted(rec['verb_collocs'])[:6]} "
                    f"adj_collocs={sorted(rec['adj_collocs'])[:6]}"
                )

    if not args.dry_run:
        inserted = write_to_db(args.db_path, records)
        print(f"\nWrote {inserted} rows to {args.db_path} (table: pedlex_bbi_valency).")
    else:
        print("\n[dry-run] No database changes made.")


if __name__ == "__main__":
    main()
