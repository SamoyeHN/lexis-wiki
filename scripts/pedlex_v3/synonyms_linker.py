"""Oxford Synonyms Learner's Dictionary 2nd parser & deterministic OALD 10 sense linker."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from bs4 import BeautifulSoup, Tag
from mdict_utils.reader import MDX

from .oald_parser import POS_NORM

SYNONYMS_MDX_PATH = Path(
    "/mnt/d/English/Dictionary/mdx/Oxford/Oxford Synonyms Learner's Dictionary 2nd/"
    "Oxford Synonyms Learner's Dictionary 2nd.mdx"
)

_STOP = {
    "a", "an", "the", "of", "to", "in", "on", "for", "by", "with", "at", "from",
    "or", "and", "that", "which", "who", "is", "are", "be", "being", "something",
    "somebody", "used", "especially", "often", "usually",
}


def _clean_syn_text(el: Optional[Tag]) -> str:
    if el is None:
        return ""
    clone = BeautifulSoup(str(el), "html.parser")
    for bad in clone.select("chn, chnsep, span.chn, br"):
        bad.decompose()
    raw = clone.get_text("")
    raw = re.sub(r"[\u2009\u00a0\u202f\u200b\ufeff]", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"\s+([,.;:?!])", r"\1", raw)
    return raw.strip()


def _norm_for_match(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\bsth\b", "something", t)
    t = re.sub(r"\bsb\b", "somebody", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _content_tokens(norm_text: str) -> Set[str]:
    return {w for w in norm_text.split() if len(w) >= 2 and w not in _STOP}


def _infer_pos_from_sh(sh_g: Optional[Tag], fallback_pos: str) -> str:
    if sh_g is not None:
        gr_txt = " ".join(_clean_syn_text(g).lower() for g in sh_g.select("gr"))
        if "transitive" in gr_txt or "intransitive" in gr_txt:
            return "verb"
        if "countable" in gr_txt or "uncountable" in gr_txt:
            return "noun"
        if "before noun" in gr_txt or "comparative" in gr_txt:
            return "adjective"
    return fallback_pos


def _parse_synonym_record(word: str, html: str) -> Optional[Dict[str, Any]]:
    if not word or not word.isascii():
        return None
    soup = BeautifulSoup(html, "html.parser")
    ref = soup.select_one("div.ref")
    syn_g = soup.select_one("syn-g")

    # On main-headword <entry> records, multiple <sh-g> blocks exist; pick the one matching `word`.
    sh_candidates = soup.select("sh-g")
    sh_g: Optional[Tag] = None
    wl = word.lower()
    for cand in sh_candidates:
        sh_txt = _clean_syn_text(cand.select_one("sh")).lower()
        if sh_txt == wl:
            sh_g = cand
            break
    if sh_g is None and sh_candidates:
        sh_g = sh_candidates[0]

    if not ref and not syn_g and not sh_g:
        return None

    group_hw = (
        _clean_syn_text(ref.select_one("a.m"))
        if ref and ref.select_one("a.m")
        else _clean_syn_text(soup.select_one("entry > h"))
    )
    pos_node = (ref.select_one("p-blk > p") if ref else None) or soup.select_one("entry > p-blk > p")
    raw_pos = _clean_syn_text(pos_node).lower()
    base_pos = POS_NORM.get(raw_pos, raw_pos or "noun")
    pos = _infer_pos_from_sh(sh_g, base_pos)

    siblings: List[str] = []
    if syn_g:
        for a in syn_g.select("syn > a"):
            sib = _clean_syn_text(a).lower()
            if sib and sib not in siblings:
                siblings.append(sib)

    group_def = _clean_syn_text(syn_g.select_one("d")) if syn_g else ""
    word_def = _clean_syn_text(sh_g.select_one("d")) if sh_g else ""
    reg = _clean_syn_text(sh_g.select_one("r-blk")).strip("() ") if sh_g else ""

    examples: List[str] = []
    if sh_g:
        for x in sh_g.select("x-blk > x"):
            xt = _clean_syn_text(x)
            if xt and xt not in examples:
                examples.append(xt)

    shared_patterns: List[str] = []
    for cl_x in soup.select("cl-g > x-blk > x"):
        pt = _clean_syn_text(cl_x)
        if pt and pt not in shared_patterns:
            shared_patterns.append(pt)

    opposites: List[str] = []
    for blk in soup.select('xr-blk[xth="opp"]'):
        raw_opp = _clean_syn_text(blk)
        raw_opp = re.sub(r"^\s*OPP\b\s*", "", raw_opp, flags=re.IGNORECASE).strip()
        for part in re.split(r"[→,;/]+", raw_opp):
            tok = re.sub(r"\s+\d+$", "", part.strip()).strip().lower()
            if tok and tok.isascii() and tok != wl and tok not in opposites:
                opposites.append(tok)

    if not word_def and not group_def:
        return None

    return {
        "word": wl,
        "pos": pos,
        "group_headword": group_hw.lower() if group_hw else wl,
        "siblings": siblings,
        "opposites": opposites,
        "group_def": group_def,
        "word_def": word_def,
        "register": reg,
        "examples": examples,
        "shared_patterns": shared_patterns[:12],
    }


def _match_score(syn_def: str, oald_def: str) -> float:
    a = _norm_for_match(syn_def)
    b = _norm_for_match(oald_def)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # Handle semicolon-joined definitions in Oxford Synonyms 2nd
    for part in [p.strip() for p in re.split(r"[;]", syn_def) if p.strip()]:
        np = _norm_for_match(part)
        if np and (np == b or np in b or b in np):
            if min(len(np), len(b)) >= 12:
                return 0.92
    if (a in b or b in a) and min(len(a), len(b)) >= 15:
        return 0.88
    ta = _content_tokens(a)
    tb = _content_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    jacc = inter / union
    containment = inter / min(len(ta), len(tb))
    return max(jacc, containment * 0.85)


def link_oxford_synonyms(
    entries: Dict[str, Dict[str, Any]],
    mdx_path: Path = SYNONYMS_MDX_PATH,
    only_words: Optional[Set[str]] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Parse Oxford Synonyms 2nd (`defaultdict(list)`) and link into OALD senses."""
    mdx = MDX(str(mdx_path))
    wanted = {w.lower() for w in only_words} if only_words else None

    records_by_word: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    links: Dict[str, str] = {}
    raw_by_key: Dict[str, List[str]] = defaultdict(list)

    for kb, vb in mdx.items():
        k = kb.decode("utf-8", errors="ignore").strip()
        if not k:
            continue
        kl = k.lower()
        v = vb.decode("utf-8", errors="ignore")
        if v.startswith("@@@LINK="):
            if wanted is None or kl in wanted:
                links[kl] = v.split("=", 1)[1].strip().lower()
            continue
        if wanted is None or kl in wanted:
            raw_by_key[kl].append(v)

    if wanted is not None:
        missing = {t for t in links.values() if t not in raw_by_key}
        if missing:
            mdx2 = MDX(str(mdx_path))
            for kb, vb in mdx2.items():
                kl = kb.decode("utf-8", errors="ignore").strip().lower()
                if kl in missing:
                    v = vb.decode("utf-8", errors="ignore")
                    if not v.startswith("@@@LINK="):
                        raw_by_key[kl].append(v)

    for kl, html_list in raw_by_key.items():
        for html in html_list:
            rec = _parse_synonym_record(kl, html)
            if rec:
                records_by_word[kl].append(rec)

    if wanted is not None:
        for kl, target in links.items():
            if kl not in records_by_word and target in records_by_word:
                records_by_word[kl] = list(records_by_word[target])

    stats = {"total_records": 0, "matched_senses": 0, "unmatched_records": 0}
    for kl, recs in records_by_word.items():
        entry = entries.get(kl)
        for rec in recs:
            stats["total_records"] += 1
            if not entry or not entry.get("senses"):
                stats["unmatched_records"] += 1
                continue
            best_idx = -1
            best_score = 0.0
            for idx, s in enumerate(entry["senses"]):
                # Prefer same POS, allow slight cross-POS fallback only on near-exact def
                pos_match = (s.get("pos") == rec["pos"])
                sc = _match_score(rec["word_def"] or rec["group_def"], s.get("definition", ""))
                if not pos_match:
                    sc *= 0.75
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
            if best_idx >= 0 and best_score >= 0.48:
                payload = {
                    "group_headword": rec["group_headword"],
                    "siblings": [w for w in rec["siblings"] if w != kl],
                    "group_def": rec["group_def"],
                    "register": rec["register"],
                    "match_score": round(best_score, 3),
                }
                entry["senses"][best_idx].setdefault("synonym_groups", []).append(payload)
                stats["matched_senses"] += 1
            else:
                stats["unmatched_records"] += 1

    return dict(records_by_word), stats


def build_thesaurus_rows(
    records_by_word: Dict[str, List[Dict[str, Any]]]
) -> List[Tuple[str, str]]:
    """Format Oxford Synonyms 2nd records for the `oxford_thesaurus` compatibility table."""
    rows: List[Tuple[str, str]] = []
    for word, recs in sorted(records_by_word.items()):
        rows.append((word, json.dumps(recs, ensure_ascii=False)))
    return rows
