"""Offline cleaner, diff-pair extractor, and reverse-indexer for `pedlex_error_traps`.

Adds two lossless columns to `pedlex_error_traps` in `librarian/data/pedlex.db`:
  - `diff_pair` (`TEXT`): token-level minimal-pair diff (`"<bad> -> <good>"`)
  - `translation_ready` (`INTEGER`): 1 if clean, non-trivial, and aligned to `word`; 0 otherwise

For `COMMON_ERROR_CORPUS` rows (from *Longman Dictionary of Common Errors*) that were
indexed under the *wrong* word (e.g. `abandon` having `was abandoned -> was abolished`),
marks the original row `translation_ready = 0` and reverse-indexes a clean row under the
correct target headword (`abolish`, `forbidden_frame = "confused_with:abandon"`).

Run once:
    python3 scripts/clean_pedlex_error_traps.py
"""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import spacy

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from librarian.linguistics import LinguisticEngine  # noqa: E402

DB_PATH = ROOT / "librarian/data/pedlex.db"

_SPACY_TO_PEDLEX: Dict[str, str] = {
    "NOUN": "noun",
    "PROPN": "noun",
    "VERB": "verb",
    "AUX": "verb",
    "ADJ": "adjective",
    "ADV": "adverb",
    "ADP": "preposition",
    "SCONJ": "conjunction",
    "CCONJ": "conjunction",
    "DET": "determiner",
    "PRON": "pronoun",
}
_CORE_POS_PRIORITY: Tuple[str, ...] = (
    "noun",
    "verb",
    "adjective",
    "adverb",
    "preposition",
    "conjunction",
    "determiner",
    "pronoun",
)
_POS_NORM_MAP: Dict[str, str] = {
    "modal verb": "verb",
    "predeterminer": "determiner",
}

_SENTENCE_TRAP_TYPES = {
    "GRAMBOX_RULE_TRAP",
    "GRAMBOX_BADEXA",
    "GRAM_BOX_DONTSAY",
    "COMMON_ERROR_CORPUS",
}
_STOP_DIFF_WORDS = {
    "a", "an", "the", "to", "in", "on", "at", "of", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "am", "not", "no", "very",
    "do", "does", "did", "have", "has", "had", "it", "its", "this", "that",
    "my", "your", "his", "her", "their", "our", "i", "you", "he", "she", "we", "they",
}


def _compute_diff_pair(bad: str, good: str) -> Tuple[str, List[str], List[str], bool]:
    b_toks = re.findall(r"[a-zA-Z']+", (bad or "").strip())
    g_toks = re.findall(r"[a-zA-Z']+", (good or "").strip())
    b_low = [t.lower() for t in b_toks]
    g_low = [t.lower() for t in g_toks]
    sm = difflib.SequenceMatcher(None, b_low, g_low)
    spans: List[str] = []
    bad_diff: List[str] = []
    good_diff: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        bt = b_toks[i1:i2]
        gt = g_toks[j1:j2]
        bad_diff.extend(b_low[i1:i2])
        good_diff.extend(g_low[j1:j2])
        b_s = " ".join(bt) if bt else "∅"
        g_s = " ".join(gt) if gt else "∅"
        spans.append(f"{b_s} -> {g_s}")
    is_a_an_trivia = len(spans) == 1 and bool(bad_diff or good_diff) and set(bad_diff + good_diff) <= {"a", "an"}
    diff_str = " ; ".join(spans[:2])
    return diff_str, bad_diff, good_diff, is_a_an_trivia


def _word_in_text(word: str, text_low: str, forms_cache: Dict[str, Set[str]]) -> bool:
    wl = word.strip().lower()
    if not wl or not text_low:
        return False
    if wl not in forms_cache:
        forms = {wl}
        if " " not in wl:
            forms |= {f.lower() for f in LinguisticEngine.inflected_forms(wl)}
        forms_cache[wl] = forms
    for f in forms_cache[wl]:
        if re.search(rf"\b{re.escape(f)}\b", text_low):
            return True
    return False


def _split_pos_str(pos_val: str) -> Set[str]:
    out: Set[str] = set()
    if not pos_val:
        return out
    for part in str(pos_val).lower().split(","):
        p = part.strip()
        if p:
            out.add(p)
    return out


def _infer_pos_in_sentence(
    nlp: spacy.language.Language,
    sent: str,
    surface_tok: str,
    lemma_tok: str,
    oald_valid_poses: Dict[str, Set[str]],
    doc_cache: Dict[str, spacy.tokens.Doc],
) -> Optional[str]:
    sent_s = (sent or "").strip()
    if not sent_s:
        return None
    if sent_s not in doc_cache:
        doc_cache[sent_s] = nlp(sent_s)
    doc = doc_cache[sent_s]
    surf_low = (surface_tok or "").strip().lower()
    lem_low = (lemma_tok or "").strip().lower()
    candidates: List[str] = []
    for tok in doc:
        tl = tok.text.lower()
        t_lem = tok.lemma_.lower()
        if (surf_low and tl == surf_low) or (lem_low and (tl == lem_low or t_lem == lem_low)):
            mapped = _SPACY_TO_PEDLEX.get(tok.pos_)
            if (
                tok.pos_ == "VERB"
                and tok.dep_ in ("amod", "acomp")
                and "adjective" in oald_valid_poses.get(tl, set())
            ):
                mapped = "adjective"
            if mapped:
                if surf_low and tl == surf_low:
                    return mapped
                candidates.append(mapped)
    return candidates[0] if candidates else None


def _pick_valid_oald_pos(
    word_low: str,
    inferred: Optional[str],
    oald_valid_poses: Dict[str, Set[str]],
) -> str:
    valid = oald_valid_poses.get(word_low, set())
    if inferred and (not valid or inferred in valid):
        return inferred
    if len(valid) == 1:
        return next(iter(valid))
    if valid:
        for p in _CORE_POS_PRIORITY:
            if p in valid:
                return p
        return sorted(valid)[0]
    return inferred or ""


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"pedlex.db not found at {DB_PATH}")

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    doc_cache: Dict[str, spacy.tokens.Doc] = {}

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(pedlex_error_traps)")
    cols = {r[1] for r in cur.fetchall()}
    if "diff_pair" not in cols:
        conn.execute("ALTER TABLE pedlex_error_traps ADD COLUMN diff_pair TEXT DEFAULT ''")
    if "translation_ready" not in cols:
        conn.execute("ALTER TABLE pedlex_error_traps ADD COLUMN translation_ready INTEGER DEFAULT 0")

    # Remove any previously generated reverse-indexed rows so script is idempotent
    conn.execute("DELETE FROM pedlex_error_traps WHERE forbidden_frame LIKE 'confused_with:%'")
    conn.commit()

    cur.execute("SELECT word, pos, data_json FROM ldoce")
    oald_valid_poses: Dict[str, Set[str]] = {}
    for w, p, j in cur.fetchall():
        if not w:
            continue
        wl = w.strip().lower()
        vset = oald_valid_poses.setdefault(wl, set())
        vset |= _split_pos_str(p)
        if j:
            try:
                d = json.loads(j)
            except Exception:
                d = {}
            for se in (d.get("senses") or []):
                vset |= _split_pos_str(se.get("pos") or "")

    cur.execute(
        "SELECT rowid, word, pos, sense_idx, trap_type, forbidden_frame, bad_example, good_example, rule_note "
        "FROM pedlex_error_traps"
    )
    rows = cur.fetchall()

    existing_keys: Set[Tuple[str, str]] = {
        (str(w or "").strip().lower(), str(bad or "").strip().lower())
        for _rid, w, _pos, _sidx, _tt, _forb, bad, _good, _note in rows
    }

    updates: List[Tuple[str, str, int, int]] = []
    inserts: List[Tuple[str, str, int, str, str, str, str, str, str, int]] = []
    forms_cache: Dict[str, Set[str]] = {}
    ready_counts: Counter[str] = Counter()
    rescued_count = 0
    fixed_fwd_pos = 0

    for rowid, word, pos, _sidx, t_type, _forb, bad, good, note in rows:
        t_type_s = str(t_type or "").strip()
        pos_s = str(pos or "").strip().lower()
        if t_type_s not in _SENTENCE_TRAP_TYPES:
            updates.append((pos_s, "", 0, rowid))
            continue

        bad_s = str(bad or "").strip()
        good_s = str(good or "").strip()
        diff_pair, bad_diff, good_diff, is_a_an_trivia = _compute_diff_pair(bad_s, good_s)
        is_clean = bool(
            bad_s
            and good_s
            and diff_pair
            and bad_s.lower() != good_s.lower()
            and "?" not in bad_s
            and "?" not in good_s
            and not is_a_an_trivia
        )

        w_low = str(word or "").strip().lower()
        w_in_good = _word_in_text(w_low, good_s.lower(), forms_cache)

        # Fix invalid forward POS for COMMON_ERROR_CORPUS and GRAMBOX_RULE_TRAP
        new_pos_s = pos_s
        if t_type_s in ("COMMON_ERROR_CORPUS", "GRAMBOX_RULE_TRAP"):
            valid_w_poses = oald_valid_poses.get(w_low, set())
            norm_pos = _POS_NORM_MAP.get(pos_s, pos_s)
            if valid_w_poses and norm_pos and norm_pos not in valid_w_poses:
                inf_p = _infer_pos_in_sentence(
                    nlp, good_s, w_low, w_low, oald_valid_poses, doc_cache
                ) or _infer_pos_in_sentence(
                    nlp, bad_s, w_low, w_low, oald_valid_poses, doc_cache
                )
                if inf_p and inf_p in valid_w_poses:
                    new_pos_s = inf_p
                    fixed_fwd_pos += 1

        if t_type_s == "COMMON_ERROR_CORPUS" and is_clean and not w_in_good:
            updates.append((new_pos_s, diff_pair, 0, rowid))
            content_toks = [t for t in good_diff if t not in _STOP_DIFF_WORDS and len(t) >= 3]
            if 1 <= len(content_toks) <= 2:
                cand_tok = content_toks[0].lower()
                cand_lem = LinguisticEngine.lemma_of(cand_tok).lower()
                cand_ctx_pos = _infer_pos_in_sentence(
                    nlp, good_s, cand_tok, cand_lem, oald_valid_poses, doc_cache
                )
                tok_poses = oald_valid_poses.get(cand_tok, set())
                lem_poses = oald_valid_poses.get(cand_lem, set())
                if (
                    cand_tok != cand_lem
                    and tok_poses
                    and cand_ctx_pos
                    and cand_ctx_pos in tok_poses
                    and cand_ctx_pos not in lem_poses
                ):
                    cand_word = cand_tok
                elif cand_lem in oald_valid_poses:
                    cand_word = cand_lem
                elif cand_tok in oald_valid_poses:
                    cand_word = cand_tok
                else:
                    cand_word = ""

                if (
                    cand_word
                    and cand_word != w_low
                    and (cand_word, bad_s.lower()) not in existing_keys
                ):
                    existing_keys.add((cand_word, bad_s.lower()))
                    inferred_pos = _pick_valid_oald_pos(
                        cand_word, cand_ctx_pos, oald_valid_poses
                    )
                    # Determine confused_with:<wrong>: preserve standalone wrong word if POS matches
                    confused_label = w_low
                    bad_content_toks = [t for t in bad_diff if t not in _STOP_DIFF_WORDS and len(t) >= 3]
                    if len(bad_content_toks) == 1:
                        bt = bad_content_toks[0].lower()
                        bt_lem = LinguisticEngine.lemma_of(bt).lower()
                        bt_ctx_pos = _infer_pos_in_sentence(
                            nlp, bad_s, bt, bt_lem, oald_valid_poses, doc_cache
                        )
                        if (
                            bt != bt_lem
                            and inferred_pos
                            and inferred_pos in oald_valid_poses.get(bt, set())
                            and (bt_ctx_pos == inferred_pos or inferred_pos not in oald_valid_poses.get(bt_lem, set()))
                        ):
                            confused_label = bt
                    note_low = str(note or "").lower()
                    is_interchangeable = bool(
                        "interchangeable" in note_low
                        or re.search(
                            rf"(?<!not\s)\b(?:{re.escape(w_low)}\s*/\s*{re.escape(cand_word)}|{re.escape(cand_word)}\s*/\s*{re.escape(w_low)})\b",
                            note_low,
                        )
                        or re.search(
                            rf"\bboth\s+(?:{re.escape(w_low)}\s+and\s+{re.escape(cand_word)}|{re.escape(cand_word)}\s+and\s+{re.escape(w_low)})\b",
                            note_low,
                        )
                    )
                    ready_flag = 0 if is_interchangeable else 1
                    inserts.append((
                        cand_word,
                        inferred_pos,
                        -1,
                        "COMMON_ERROR_CORPUS",
                        f"confused_with:{confused_label}",
                        bad_s,
                        good_s,
                        str(note or ""),
                        diff_pair,
                        ready_flag,
                    ))
                    if ready_flag == 1:
                        rescued_count += 1
                        ready_counts["COMMON_ERROR_CORPUS_RESCUED"] += 1
        else:
            ready = 1 if (is_clean and (t_type_s != "COMMON_ERROR_CORPUS" or w_in_good)) else 0
            updates.append((new_pos_s, diff_pair, ready, rowid))
            if ready:
                ready_counts[t_type_s] += 1

    with conn:
        conn.executemany(
            "UPDATE pedlex_error_traps SET pos = ?, diff_pair = ?, translation_ready = ? WHERE rowid = ?",
            updates,
        )
        if inserts:
            conn.executemany(
                """
                INSERT OR IGNORE INTO pedlex_error_traps
                (word, pos, sense_idx, trap_type, forbidden_frame, bad_example, good_example, rule_note, diff_pair, translation_ready)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                inserts,
            )

    print("Cleaned pedlex_error_traps summary:")
    print("  translation_ready=1 counts:", dict(ready_counts))
    print(f"  reverse-indexed rescued rows: {rescued_count}")
    print(f"  fixed forward invalid pos rows: {fixed_fwd_pos}")
    for probe in ("remote", "abolish", "enable", "especially", "worried", "embarrassed", "clothes"):
        cur.execute(
            "SELECT pos, trap_type, forbidden_frame, diff_pair, translation_ready FROM pedlex_error_traps WHERE word = ? AND trap_type IN ('GRAMBOX_RULE_TRAP', 'COMMON_ERROR_CORPUS') LIMIT 4",
            (probe,),
        )
        print(f"  probe {probe!r}:", cur.fetchall())

    conn.close()


if __name__ == "__main__":
    main()
