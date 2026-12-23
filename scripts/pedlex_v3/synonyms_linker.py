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
    "/mnt/d/English/Dictionary/mdx/Oxford/Oxford English-Chinese Dictionaries/"
    "Oxford-Learner-s-Thesaurus-English-Chinese-edition/"
    "Oxford-Learner-s-Thesaurus-English-Chinese-edition.mdx"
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
    for bad in clone.select("chn, chnsep, span.chn, .t-chn, .t-chnsep, br"):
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


_SYN_POS_NORM: Dict[str, str] = {
    **POS_NORM,
    "linking verb": "verb",
    "phrasal verb": "phrase",
}

_OPP_TRAILING_POS_RE = re.compile(
    r"\s+(?:adj\.|adv\.|noun|verb|n\.|v\.)$",
    re.IGNORECASE,
)


def _in_derivative(el: Tag) -> bool:
    if el.find_parent("dr-g-blk") is not None or el.find_parent("dr-g") is not None:
        return True
    return el.find_parent(class_="t-dr-g-blk") is not None or el.find_parent(class_="t-dr-g") is not None


def _extract_direct_pos_list(container: Tag) -> List[str]:
    """Extract normalized POS labels from `container`, excluding derivative blocks."""
    out: List[str] = []
    if container.name == "entry":
        nodes = container.select(":scope > p-blk > p")
    elif container.name == "div" and "t-entry" in (container.get("class") or []):
        nodes = container.select(":scope > .t-p-blk .t-p")
    else:
        nodes = [
            p
            for p in container.select("p-blk > p, .t-p-blk .t-p")
            if not _in_derivative(p)
        ]
    for node in nodes:
        raw = _clean_syn_text(node).lower()
        if not raw:
            continue
        norm = _SYN_POS_NORM.get(raw, raw)
        if norm and norm not in out:
            out.append(norm)
    return out


def _clean_opp_token(raw: str) -> str:
    tok = re.sub(r"\s+\d+$", "", raw.strip()).strip()
    tok = _OPP_TRAILING_POS_RE.sub("", tok).strip()
    return tok.lower()


def _extract_opposites_and_groups(
    container: Tag,
    exclude_word: str = "",
) -> Tuple[List[str], List[str]]:
    """Extract exact opposites and target opposite-group headwords, skipping derivatives."""
    opposites: List[str] = []
    opp_groups: List[str] = []
    excl = exclude_word.lower().strip()
    for blk in container.select('xr-blk[xth="opp"], .t-xr-blk[xth="opp"]'):
        if _in_derivative(blk):
            continue
        raw_opp = _clean_syn_text(blk)
        raw_opp = re.sub(r"^\s*OPP\b\s*", "", raw_opp, flags=re.IGNORECASE).strip()
        if not raw_opp:
            continue
        if "→" in raw_opp:
            left_raw, right_raw = raw_opp.split("→", 1)
            right_parts = [p.strip() for p in re.split(r"[→,;/]+", right_raw) if p.strip()]
            for rp in right_parts:
                gtok = _clean_opp_token(rp)
                if gtok and gtok.isascii():
                    if gtok not in opp_groups:
                        opp_groups.append(gtok)
                    if gtok != excl and gtok not in opposites:
                        opposites.append(gtok)
        else:
            left_raw = raw_opp
        for part in re.split(r"[,;/]+", left_raw):
            tok = _clean_opp_token(part)
            if tok and tok.isascii() and tok != excl and tok not in opposites:
                opposites.append(tok)
    return opposites, opp_groups


def _first_non_deriv_text(container: Tag, selector: str) -> str:
    if "," not in selector:
        direct = container.select_one(f":scope > {selector}")
        if direct is not None:
            return _clean_syn_text(direct)
    for node in container.select(selector):
        if not _in_derivative(node):
            return _clean_syn_text(node)
    return ""


def _parse_entry_records(html: str) -> List[Dict[str, Any]]:
    """Parse canonical OLECT `div.t-entry` (or legacy `<entry>`) blocks into per-`sh-g` records."""
    soup = BeautifulSoup(html, "html.parser")
    entries = soup.select('div.t-entry[data-hkoup-script-source="sc"]')
    is_olect = bool(entries)
    if not entries:
        entries = soup.select("entry")
    if not entries:
        return []

    records: List[Dict[str, Any]] = []
    for ent in entries:
        group_hw = _clean_syn_text(
            ent.select_one(":scope > .t-h" if is_olect else ":scope > h")
        ).lower()
        entry_pos_list = _extract_direct_pos_list(ent)
        syn_g = ent.select_one(".t-syn-g" if is_olect else "syn-g")

        siblings: List[str] = []
        if syn_g:
            for a in syn_g.select(".t-syn a" if is_olect else "syn > a"):
                sib = _clean_syn_text(a).lower()
                if sib and sib not in siblings:
                    siblings.append(sib)

        group_def = _clean_syn_text(syn_g.select_one(".t-d" if is_olect else "d")) if syn_g else ""
        shared_patterns: List[str] = []
        for cl_x in ent.select(".t-cl-g .t-x-blk .t-x" if is_olect else "cl-g > x-blk > x"):
            pt = _clean_syn_text(cl_x)
            if pt and pt not in shared_patterns:
                shared_patterns.append(pt)
        shared_patterns = shared_patterns[:12]

        group_opps: List[str] = []
        group_opp_groups: List[str] = []
        sh_blocks = ent.select(".t-sh-g" if is_olect else "sh-g")
        for sh_g in sh_blocks:
            sh_opps, sh_opp_groups = _extract_opposites_and_groups(sh_g)
            for o in sh_opps:
                if o not in group_opps:
                    group_opps.append(o)
            for g in sh_opp_groups:
                if g not in group_opp_groups:
                    group_opp_groups.append(g)

        for sh_g in sh_blocks:
            wl = _clean_syn_text(sh_g.select_one(".t-sh" if is_olect else "sh")).lower()
            if not wl or not wl.isascii():
                continue

            own_pos_list = _extract_direct_pos_list(sh_g)
            pos_candidates = own_pos_list or entry_pos_list
            if (
                len(pos_candidates) > 1
                and pos_candidates[0] == "determiner"
                and wl != group_hw
                and "adjective" in pos_candidates
            ):
                pos = "adjective"
            else:
                pos = pos_candidates[0] if pos_candidates else "noun"

            if pos == "phrase" and " " not in wl and not wl.endswith("-"):
                pos = "verb"

            word_def = _first_non_deriv_text(sh_g, ".t-d" if is_olect else "d")
            if not word_def and not group_def:
                continue
            reg = _first_non_deriv_text(sh_g, ".t-r-blk" if is_olect else "r-blk").strip("() ")

            examples: List[str] = []
            for x in sh_g.select(".t-x-blk .t-x" if is_olect else "x-blk > x"):
                if _in_derivative(x):
                    continue
                xt = _clean_syn_text(x)
                if xt and xt not in examples:
                    examples.append(xt)

            own_opps, own_opp_groups = _extract_opposites_and_groups(sh_g, exclude_word=wl)
            records.append(
                {
                    "word": wl,
                    "pos": pos,
                    "group_headword": group_hw or wl,
                    "siblings": siblings,
                    "opposites": own_opps,
                    "group_opposites": [o for o in group_opps if o != wl],
                    "opp_groups": own_opp_groups or group_opp_groups,
                    "group_def": group_def,
                    "word_def": word_def,
                    "register": reg,
                    "examples": examples,
                    "shared_patterns": shared_patterns,
                }
            )
    return records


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
    """Parse canonical `<entry>` blocks from Oxford Synonyms 2nd and link into OALD senses."""
    mdx = MDX(str(mdx_path))
    wanted = {w.lower() for w in only_words} if only_words else None

    records_by_word: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_by_word: Dict[str, Set[Tuple[str, str, str]]] = defaultdict(set)

    for _kb, vb in mdx.items():
        v = vb.decode("utf-8", errors="ignore")
        if not v or v.startswith("@@@LINK=") or ("t-entry" not in v and "<entry" not in v):
            continue
        for rec in _parse_entry_records(v):
            wl = rec["word"]
            if wanted is not None and wl not in wanted:
                continue
            dedup_key = (rec["pos"], rec["group_headword"], rec["word_def"])
            if dedup_key in seen_by_word[wl]:
                continue
            seen_by_word[wl].add(dedup_key)
            records_by_word[wl].append(rec)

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
