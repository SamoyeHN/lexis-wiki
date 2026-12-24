#!/usr/bin/env python3
"""
DOM-based parser for *The BBI Combinatory Dictionary of English, 3rd Ed.* MDX.

Replaces the legacy PDF coordinate scraper (`scripts/enrich_pedlex_bbi_valency.py`)
with exact HTML entry boundaries, fixing multi-word comma variants (`bruit about,
bruit abroad`), cross-reference mid-entry splits (`account`), `(AE)/(BE)` headers
(`airplane`), multi-POS headers (`adj., adv.`), `does not stand alone`, multi-letter
verb codes (`M and N`), adverb verb collocations (`abroad adv.`), and preserving
sense-level `["..."]` gloss blocks (`sense_blocks`) and `USAGE NOTE` (`usage_note`).
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple
import json

BBI_MDX_PATH = Path(
    "/mnt/d/English/Dictionary/mdx/The BBI Combinatory Dictionary of English, 3rd Ed/"
    "The BBI Combinatory Dictionary of English, 3rd Ed.mdx"
)
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "librarian" / "data" / "pedlex.db"

PREPOSITIONS: Set[str] = {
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

_FOOTER_RE = re.compile(r'<HR\s+color="Maroon"', re.IGNORECASE)
_SUBENTRY_SPLIT_RE = re.compile(
    r'<div><font size="5" color="#0000ff">(?:<br>)?<b>(.*?)</b></font></div>',
    re.IGNORECASE | re.DOTALL,
)
_POS_TAG_RE = re.compile(
    r'<font\s+color=["\']?#ca0000["\']?\s*>\s*<b>(.*?)</b>\s*</font>',
    re.IGNORECASE | re.DOTALL,
)
_USAGE_NOTE_RE = re.compile(
    r'<SPAN[^>]*>\s*(?:&nbsp;|\s)*USAGE\s+NOTE\s*:?\s*(?:&nbsp;|\s)*</SPAN>',
    re.IGNORECASE | re.DOTALL,
)
_SENSE_GLOSS_RE = re.compile(
    r'\[(?:\s*[“"\u201c]\s*<font[^>]*>(.*?)</font>\s*[”"\u201d]|\s*[“"\u201c]([^”"\u201d\]]+)[”"\u201d]|\s*(misc\.)\s*)\]',
    re.IGNORECASE | re.DOTALL,
)
_ROMAN_SUFFIX_RE = re.compile(r"\s+(?:I|II|III|IV|V)$")
_TAG_RE = re.compile(r"<[^>]+>")
_BLOCK_BREAK_RE = re.compile(r"<(?:br|/div|div)\b[^>]*>", re.IGNORECASE)
_PAREN_LABEL_RE = re.compile(r"\([^)]*\)")
_QUOTE_GLOSS_RE = re.compile(r'"[^"]*"')
_SEGMENT_SPLIT_RE = re.compile(r"(?:^|\s)\d+\.\s+")
_VERB_CODE_RE = re.compile(
    r"\(\s*([A-S]|d)(?:\s+(?:and|or)\s+([A-S]|d))?(?:\s*;([^)]*))?\s*\)"
)
_GLUED_ENTRY_RE = re.compile(
    r"(\))\s+([a-z][a-z\s'-]{1,25}?)\s+((?:n\.|v\.|adj\.|adv\.)(?:,\s*(?:n\.|v\.|adj\.|adv\.|prep\.|pronoun|determiner))*)<br><z>"
)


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


def _html_to_text(raw_html: str) -> str:
    s = _BLOCK_BREAK_RE.sub(" ", raw_html)
    s = _TAG_RE.sub("", s)
    s = html.unescape(s)
    s = _normalize_unicode(s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_colloc_phrase(raw: str) -> str:
    s = _PAREN_LABEL_RE.sub(" ", raw)
    s = _QUOTE_GLOSS_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,:;!?-–—/")
    return s.lower()


def _extract_headword_variants(hw_html: str) -> List[str]:
    hw_txt = _html_to_text(hw_html)
    hw_txt = _ROMAN_SUFFIX_RE.sub("", hw_txt).strip()
    hw_txt = _PAREN_LABEL_RE.sub(" ", hw_txt)
    parts = [re.sub(r"\s+", " ", p).strip().lower() for p in hw_txt.split(",")]
    parts = [p for p in parts if p and re.match(r"^[a-z][a-z\s'-]*$", p)]
    if not parts:
        return []
    out: List[str] = [parts[0]]
    first_toks = parts[0].split()
    for p in parts[1:]:
        # Guard against multi-word headword shorthand like "bruit about, abroad"
        if len(first_toks) >= 2 and " " not in p and p in (PREPOSITIONS | {"abroad", "around", "aside", "away", "back", "forth"}):
            out.append(f"{first_toks[0]} {p}")
        else:
            out.append(p)
    # Deduplicate preserving order
    seen: Set[str] = set()
    uniq: List[str] = []
    for w in out:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return uniq


def _strip_balanced_parens(text: str) -> str:
    """Replace balanced `(...)` spans (including nested parens like `('s)`) with ` | `."""
    out: List[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            if depth == 0:
                out.append(" | ")
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
            else:
                out.append(" ")
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _extract_preps(body: str, pos: str = "") -> Set[str]:
    """Extract governed prepositions following `~` (e.g. `~ about, on`, `a ~ into`)."""
    preps: Set[str] = set()
    segments = _SEGMENT_SPLIT_RE.split(body) if pos == "noun" else [body]
    for seg in segments:
        seg_s = seg.strip()
        if not seg_s:
            continue
        if pos == "noun":
            before_tilde = seg_s.split("~", 1)[0] if "~" in seg_s else ""
            if before_tilde.lower().lstrip().startswith("to "):
                continue
        seg_clean = re.sub(r"\bas\s+~\s+as\b", " ", seg_s, flags=re.IGNORECASE)
        seg_clean = re.sub(r"~\s*to\s*\+\s*inf\.?", " ", seg_clean, flags=re.IGNORECASE)
        seg_clean = _strip_balanced_parens(seg_clean)
        for m in re.finditer(
            r"~\s+([a-z][a-z,\s;/]{0,45}?)(?=\s*(?:\||\(|\[|\d+\.|~|$|to\s*\+\s*inf|that\s*\+\s*clause))",
            seg_clean,
        ):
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
    """Extract V+N (`verb_collocs`) and ADJ+N (`adj_collocs`) from noun numbered segments."""
    verb_collocs: Set[str] = set()
    adj_collocs: Set[str] = set()
    for seg in _SEGMENT_SPLIT_RE.split(body):
        seg_clean = _PAREN_LABEL_RE.sub(" ", seg)
        seg_clean = _QUOTE_GLOSS_RE.sub(" ", seg_clean)
        seg_clean = re.sub(r"\s+", " ", seg_clean).strip()
        if "~" not in seg_clean:
            continue
        before_tilde = seg_clean.split("~", 1)[0].strip()
        if not before_tilde:
            continue
        if before_tilde.lower().startswith("to "):
            v_part = re.sub(r"^to\s+", "", before_tilde, flags=re.IGNORECASE)
            v_part = re.sub(
                r"\b(?:a|an|the|one's|smb\.'s|somebody's)\s*$",
                "",
                v_part,
                flags=re.IGNORECASE,
            ).strip()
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
        elif not re.search(r"\b(?:to\s*\+\s*inf|that\s*\+\s*clause)\b", seg_clean):
            a_part = re.sub(r"^(?:a|an|the)\s+", "", before_tilde, flags=re.IGNORECASE).strip()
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


def _extract_adverb_verb_collocs(body: str) -> Set[str]:
    """Extract `to <v1>; <v2>; ... ~` verb collocates for adverb entries (e.g. `abroad`)."""
    verb_collocs: Set[str] = set()
    for seg in _SEGMENT_SPLIT_RE.split(body):
        seg_clean = _PAREN_LABEL_RE.sub(" ", seg)
        seg_clean = _QUOTE_GLOSS_RE.sub(" ", seg_clean)
        seg_clean = re.sub(r"\s+", " ", seg_clean).strip()
        if "~" not in seg_clean:
            continue
        before_tilde = seg_clean.split("~", 1)[0].strip()
        if not before_tilde.lower().startswith("to "):
            continue
        v_part = re.sub(r"^to\s+", "", before_tilde, flags=re.IGNORECASE).strip()
        for item in re.split(r"[,;]", v_part):
            phrase = _clean_colloc_phrase(item)
            phrase = re.sub(
                r"\s+(?:smb|smt|sb|sth|someone|something|somebody|oneself)\b.*$",
                "",
                phrase,
            ).strip()
            words = phrase.split()
            if (
                1 <= len(words) <= 3
                and words[0] not in {"no", "gi", "be", "smb", "smt", "sb", "sth", "it", "them", "him", "her", "one", "oneself"}
                and len(words[0]) >= 2
                and all(re.match(r"^[a-z'-]+$", w) for w in words)
            ):
                verb_collocs.add(phrase)
    return verb_collocs


def _parse_block(pos: str, body: str) -> Dict[str, Set[str]]:
    verb_codes: Set[str] = set()
    comp_patterns: Set[str] = set()
    prep_patterns: Set[str] = set()
    tr_prep_patterns: Set[str] = set()
    verb_collocs: Set[str] = set()
    adj_collocs: Set[str] = set()

    if pos == "verb":
        for seg in _SEGMENT_SPLIT_RE.split(body):
            seg_s = seg.strip()
            if not seg_s:
                continue
            seg_has_intr = False
            seg_has_tr = False
            seg_has_d = False
            for m in _VERB_CODE_RE.finditer(seg_s):
                codes = [m.group(1)]
                if m.group(2):
                    codes.append(m.group(2))
                quals = (m.group(3) or "").lower()
                for code in codes:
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
                    if seg_has_d:
                        seg_has_intr = True
                if is_tr:
                    comp_patterns.add("tr")
                    if seg_has_d:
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
        body_low = body.lower()
        if "cannot stand alone" in body_low or "does not stand alone" in body_low:
            comp_patterns.add("cannot_stand_alone")
        if pos == "noun":
            verb_collocs, adj_collocs = _extract_noun_collocs(body)
        elif pos == "adverb":
            verb_collocs = _extract_adverb_verb_collocs(body)

    return {
        "verb_codes": verb_codes,
        "prep_patterns": prep_patterns,
        "tr_prep_patterns": tr_prep_patterns,
        "comp_patterns": comp_patterns,
        "verb_collocs": verb_collocs,
        "adj_collocs": adj_collocs,
    }


def _split_sense_blocks(main_html: str) -> List[Tuple[str, str]]:
    """Split main entry HTML into merged `(gloss, plain_text)` sense blocks."""
    matches = list(_SENSE_GLOSS_RE.finditer(main_html))
    if not matches:
        return [("", _html_to_text(main_html))]

    raw_blocks: List[Tuple[str, str]] = []
    prefix_txt = _html_to_text(main_html[: matches[0].start()])
    if prefix_txt:
        raw_blocks.append(("", prefix_txt))

    for i, m in enumerate(matches):
        gloss = _html_to_text(m.group(1) or m.group(2) or m.group(3) or "")
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(main_html)
        seg_txt = _html_to_text(main_html[m.end() : end_pos])
        raw_blocks.append((gloss, seg_txt))

    # Merge consecutive gloss markers that have no content between them
    # (e.g. `["description"] ["report"] 1. to give, render an ~`).
    merged: List[Tuple[str, str]] = []
    pending_glosses: List[str] = []
    for gloss, seg_txt in raw_blocks:
        if gloss and not seg_txt:
            pending_glosses.append(gloss)
            continue
        if pending_glosses:
            combined_gloss = "; ".join(pending_glosses + ([gloss] if gloss else []))
            pending_glosses = []
            merged.append((combined_gloss, seg_txt))
        else:
            merged.append((gloss, seg_txt))
    if pending_glosses:
        merged.append(("; ".join(pending_glosses), ""))
    return merged


def _empty_record() -> Dict[str, Any]:
    return {
        "verb_codes": set(),
        "prep_patterns": set(),
        "tr_prep_patterns": set(),
        "comp_patterns": set(),
        "verb_collocs": set(),
        "adj_collocs": set(),
        "raw_snippet": "",
        "sense_blocks": [],
        "usage_note": "",
    }


def parse_bbi_mdx(
    mdx_path: Path = BBI_MDX_PATH,
    only_words: Optional[Set[str]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Parse BBI 3rd Ed. MDX into a `(word, pos) -> record` mapping."""
    from mdict_utils.reader import MDX

    wanted = {w.lower() for w in only_words} if only_words else None
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}

    mdx = MDX(str(mdx_path))
    for _raw_k, raw_v in mdx.items():
        val = raw_v.decode("utf-8", "replace")
        if val.startswith("@@@LINK="):
            continue
        body_no_footer = _FOOTER_RE.split(val, maxsplit=1)[0]
        body_no_footer = _GLUED_ENTRY_RE.sub(
            r'\1<div><font size="5" color="#0000ff"><b>\2</b></font></div><font color=#ca0000><b>\3</b></font><br><z>',
            body_no_footer,
        )
        parts = _SUBENTRY_SPLIT_RE.split(body_no_footer)
        if len(parts) < 3:
            continue

        for i in range(1, len(parts), 2):
            hw_html = parts[i]
            sec_html = parts[i + 1]
            variants = _extract_headword_variants(hw_html)
            if not variants:
                continue
            if wanted is not None and not any(w in wanted for w in variants):
                continue

            m_pos = _POS_TAG_RE.search(sec_html)
            if not m_pos:
                continue
            pos_str = _html_to_text(m_pos.group(1)).lower()
            pos_list: List[str] = []
            for p_tok in pos_str.split(","):
                mapped = POS_MAP.get(p_tok.strip())
                if mapped and mapped not in pos_list:
                    pos_list.append(mapped)
            if not pos_list:
                continue

            after_pos = sec_html[m_pos.end() :]
            un_parts = _USAGE_NOTE_RE.split(after_pos, maxsplit=1)
            main_html = un_parts[0]
            usage_note = _html_to_text(un_parts[1]) if len(un_parts) > 1 else ""

            main_plain = _html_to_text(main_html)
            if not main_plain or re.match(r"^\(?see\b", main_plain.lower()):
                continue

            raw_blocks = _split_sense_blocks(main_html)
            for pos in pos_list:
                parsed_blocks: List[Dict[str, Any]] = []
                agg = {
                    "verb_codes": set(),
                    "prep_patterns": set(),
                    "tr_prep_patterns": set(),
                    "comp_patterns": set(),
                    "verb_collocs": set(),
                    "adj_collocs": set(),
                }
                non_misc_blocks = 0
                agg_all = {k: set() for k in agg}

                for gloss, block_txt in raw_blocks:
                    if not block_txt:
                        continue
                    pb = _parse_block(pos, block_txt)
                    has_any = any(pb.values())
                    is_misc = "misc." in gloss.lower()
                    if has_any:
                        parsed_blocks.append(
                            {
                                "gloss": gloss,
                                "is_misc": is_misc,
                                "verb_codes": sorted(pb["verb_codes"]),
                                "prep_patterns": sorted(pb["prep_patterns"]),
                                "tr_prep_patterns": sorted(pb["tr_prep_patterns"]),
                                "comp_patterns": sorted(pb["comp_patterns"]),
                                "verb_collocs": sorted(pb["verb_collocs"]),
                                "adj_collocs": sorted(pb["adj_collocs"]),
                            }
                        )
                        for k in agg:
                            agg_all[k].update(pb[k])
                        if not is_misc:
                            non_misc_blocks += 1
                            for k in agg:
                                agg[k].update(pb[k])

                chosen_agg = agg if non_misc_blocks > 0 else agg_all
                if not any(chosen_agg.values()) and not usage_note:
                    continue

                snippet = main_plain[:400]
                for w in variants:
                    if wanted is not None and w not in wanted:
                        continue
                    key = (w, pos)
                    rec = records.setdefault(key, _empty_record())
                    for k in ("verb_codes", "prep_patterns", "tr_prep_patterns", "comp_patterns", "verb_collocs", "adj_collocs"):
                        rec[k].update(chosen_agg[k])
                    if not rec["raw_snippet"]:
                        rec["raw_snippet"] = snippet
                    rec["sense_blocks"].extend(parsed_blocks)
                    if usage_note and not rec["usage_note"]:
                        rec["usage_note"] = usage_note

    return records


def build_bbi_rows(
    records: Dict[Tuple[str, str], Dict[str, Any]],
) -> List[Tuple[str, str, str, str, str, str, str, str, str, str, str]]:
    """Convert parsed `(word, pos) -> record` map into 11-column SQLite tuples."""
    rows: List[Tuple[str, str, str, str, str, str, str, str, str, str, str]] = []
    for (w, pos) in sorted(records.keys()):
        rec = records[(w, pos)]
        rows.append(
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
                json.dumps(rec["sense_blocks"], ensure_ascii=False),
                rec["usage_note"],
            )
        )
    return rows


def write_bbi_table(
    db_path: Path,
    rows: List[Tuple[str, str, str, str, str, str, str, str, str, str, str]],
) -> int:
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
                    sense_blocks     TEXT NOT NULL DEFAULT '[]',
                    usage_note       TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (word, pos)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_bbi_word ON pedlex_bbi_valency(word)")
            conn.executemany(
                """
                INSERT INTO pedlex_bbi_valency
                (word, pos, verb_codes, prep_patterns, tr_prep_patterns, comp_patterns,
                 verb_collocs, adj_collocs, raw_snippet, sense_blocks, usage_note)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
    finally:
        conn.close()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest BBI 3rd Ed. MDX into pedlex_bbi_valency.")
    parser.add_argument("--mdx", type=Path, default=BBI_MDX_PATH)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    records = parse_bbi_mdx(args.mdx)
    rows = build_bbi_rows(records)
    inserted = write_bbi_table(args.db, rows)
    by_pos: Dict[str, int] = {}
    with_sb = 0
    with_un = 0
    for r in rows:
        by_pos[r[1]] = by_pos.get(r[1], 0) + 1
        sb = json.loads(r[9])
        if len(sb) >= 2 or (sb and sb[0].get("gloss")):
            with_sb += 1
        if r[10]:
            with_un += 1
    print(f"Wrote {inserted} rows to {args.db} (table: pedlex_bbi_valency).")
    print(f"  By POS: {by_pos}")
    print(f"  Rows with named/multi sense_blocks: {with_sb}")
    print(f"  Rows with usage_note: {with_un}")


if __name__ == "__main__":
    main()
