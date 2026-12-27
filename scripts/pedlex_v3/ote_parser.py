"""Oxford Thesaurus of English (OTE) MDX parser."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from bs4 import BeautifulSoup, Tag
from mdict_utils.reader import MDX

from .oald_parser import POS_NORM

OTE_MDX_PATH = Path(
    "/mnt/d/English/Dictionary/mdx/Oxford/Oxford-Thesaurus-of-English/"
    "Oxford-Thesaurus-of-English.mdx"
)

_OTE_POS_NORM: Dict[str, str] = {
    **POS_NORM,
    "linking verb": "verb",
    "phrasal verb": "phrase",
}

_PUNCT_CLEAN_RE = re.compile(r"[\u2009\u00a0\u202f\u200b\ufeff]")
_WS_RE = re.compile(r"\s+")
_TRAIL_PUNCT_RE = re.compile(r"[,.;:!?]+$")


def _clean_span_text(el: Tag) -> str:
    clone = BeautifulSoup(str(el), "html.parser")
    for punc in clone.select(".genpunc-syn, .genpunc-synGroup, .genpunc-ant"):
        punc.decompose()
    raw = clone.get_text(" ")
    raw = _PUNCT_CLEAN_RE.sub(" ", raw)
    raw = _WS_RE.sub(" ", raw).strip()
    raw = _TRAIL_PUNCT_RE.sub("", raw).strip()
    return raw.lower()


def _clean_example(el: Tag | None) -> str:
    if el is None:
        return ""
    raw = _PUNCT_CLEAN_RE.sub(" ", el.get_text(" "))
    raw = _WS_RE.sub(" ", raw).strip()
    raw = re.sub(r"\s*:\s*$", "", raw).strip()
    return raw


def parse_ote_entry(word: str, html: str) -> List[Dict[str, Any]]:
    """Parse one OTE MDX HTML entry into normalized `{"pos": ..., "senses": [...]}` dicts."""
    wl = word.strip().lower()
    if not wl or not wl.isascii() or not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    by_pos: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for se in soup.select(".se1"):
        pos_el = se.select_one(".pos")
        if pos_el is None:
            continue
        raw_pos = _WS_RE.sub(" ", pos_el.get_text(" ")).strip().lower()
        pos = _OTE_POS_NORM.get(raw_pos, raw_pos)
        if not pos:
            continue

        for ms in se.select(".msThes"):
            ex_txt = _clean_example(ms.select_one(".ex"))

            core_syns: List[str] = []
            for st in ms.select(".syn-true"):
                tok = _clean_span_text(st)
                if tok and tok.isascii() and tok != wl and tok not in core_syns:
                    core_syns.append(tok)

            synonyms: List[str] = []
            for sg in ms.select(".synGroup"):
                if sg.select_one(".reg") is not None:
                    continue
                for sp in sg.select(".syn-true, .syn"):
                    tok = _clean_span_text(sp)
                    if tok and tok.isascii() and tok != wl and tok not in synonyms:
                        synonyms.append(tok)
                        if len(synonyms) >= 12:
                            break
                if synonyms:
                    break

            antonyms: List[str] = []
            for ant_el in ms.select(".antList .ant"):
                raw_ant = _clean_span_text(ant_el)
                for part in re.split(r"[,;/]+", raw_ant):
                    tok = _TRAIL_PUNCT_RE.sub("", part.strip()).strip().lower()
                    if tok and tok.isascii() and tok != wl and tok not in antonyms:
                        antonyms.append(tok)

            if not antonyms and not core_syns and not synonyms:
                continue

            by_pos[pos].append(
                {
                    "sense_num": len(by_pos[pos]) + 1,
                    "example": ex_txt,
                    "core_synonyms": core_syns,
                    "synonyms": synonyms,
                    "antonyms": antonyms,
                }
            )

    return [{"pos": p, "senses": s_list} for p, s_list in by_pos.items() if s_list]


def parse_ote_subentries(html: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Parse OTE `span.subEntry` phrase/idiom subentries (e.g. `by virtue of`, `by means of`)."""
    if not html or "subEntry" not in html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    out: List[Tuple[str, Dict[str, Any]]] = []

    for sub in soup.select("span.subEntry"):
        l_el = sub.select_one("span.l")
        if l_el is None:
            continue
        raw_p = _PUNCT_CLEAN_RE.sub(" ", l_el.get_text(" "))
        phrase = _TRAIL_PUNCT_RE.sub("", _WS_RE.sub(" ", raw_p).strip()).strip().lower()
        if not phrase or not phrase.isascii():
            continue

        ms_nodes = sub.select(".msThes") or [sub]
        for ms in ms_nodes:
            ex_txt = _clean_example(ms.select_one(".ex"))

            core_syns: List[str] = []
            for st in ms.select(".syn-true"):
                tok = _clean_span_text(st)
                if tok and tok.isascii() and tok != phrase and tok not in core_syns:
                    core_syns.append(tok)

            synonyms: List[str] = []
            for sg in ms.select(".synGroup"):
                if sg.select_one(".reg") is not None:
                    continue
                for sp in sg.select(".syn-true, .syn"):
                    tok = _clean_span_text(sp)
                    if tok and tok.isascii() and tok != phrase and tok not in synonyms:
                        synonyms.append(tok)
                        if len(synonyms) >= 24:
                            break
                if len(synonyms) >= 24:
                    break

            antonyms: List[str] = []
            for ant_el in ms.select(".antList .ant"):
                raw_ant = _clean_span_text(ant_el)
                for part in re.split(r"[,;/]+", raw_ant):
                    tok = _TRAIL_PUNCT_RE.sub("", part.strip()).strip().lower()
                    if tok and tok.isascii() and tok != phrase and tok not in antonyms:
                        antonyms.append(tok)

            if not antonyms and not core_syns and not synonyms:
                continue

            out.append(
                (
                    phrase,
                    {
                        "example": ex_txt,
                        "core_synonyms": core_syns,
                        "synonyms": synonyms,
                        "antonyms": antonyms,
                    },
                )
            )

    return out


def parse_ote_mdx(
    mdx_path: Path = OTE_MDX_PATH,
    only_words: Optional[Set[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Parse the full OTE MDX archive, merging homographs by `(word, pos)`."""
    mdx = MDX(str(mdx_path))
    wanted = {w.lower() for w in only_words} if only_words else None
    merged: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    seen_sigs: Dict[Tuple[str, str], Set[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]] = defaultdict(set)

    for kb, vb in mdx.items():
        kl = kb.decode("utf-8", errors="ignore").strip().lower()
        if not kl or not kl.isascii():
            continue
        v = vb.decode("utf-8", errors="ignore")
        if not v or v.startswith("@@@LINK="):
            continue
        if wanted is None or kl in wanted:
            for pos_blk in parse_ote_entry(kl, v):
                p = pos_blk["pos"]
                for s in pos_blk["senses"]:
                    sig = (
                        s.get("example", ""),
                        tuple(s.get("core_synonyms") or ()),
                        tuple(s.get("antonyms") or ()),
                    )
                    if sig in seen_sigs[(kl, p)]:
                        continue
                    seen_sigs[(kl, p)].add(sig)
                    s_copy = dict(s)
                    s_copy["sense_num"] = len(merged[kl][p]) + 1
                    merged[kl][p].append(s_copy)
        if "subEntry" in v:
            for phrase, s in parse_ote_subentries(v):
                if wanted is not None and phrase not in wanted:
                    continue
                sig = (
                    s.get("example", ""),
                    tuple(s.get("core_synonyms") or ()),
                    tuple(s.get("antonyms") or ()),
                )
                if sig in seen_sigs[(phrase, "phrase")]:
                    continue
                seen_sigs[(phrase, "phrase")].add(sig)
                s_copy = dict(s)
                s_copy["sense_num"] = len(merged[phrase]["phrase"]) + 1
                merged[phrase]["phrase"].append(s_copy)

    out: Dict[str, List[Dict[str, Any]]] = {}
    for w, pos_map in sorted(merged.items()):
        out[w] = [{"pos": p, "senses": s_list} for p, s_list in pos_map.items() if s_list]
    return out


def build_ote_rows(
    parsed: Dict[str, List[Dict[str, Any]]],
) -> List[Tuple[str, str]]:
    """Format parsed OTE entries for the `pedlex_ote_thesaurus` SQLite table."""
    return [(w, json.dumps(blocks, ensure_ascii=False)) for w, blocks in sorted(parsed.items())]
