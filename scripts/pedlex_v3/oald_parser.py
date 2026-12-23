"""OALD 10 (oaldpex.mdx) parser for PedLex v3."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from bs4 import BeautifulSoup, Tag
from mdict_utils.reader import MDX

OALD_MDX_PATH = Path(
    "/mnt/d/English/Dictionary/mdx/Oxford/牛津高阶英汉双解词典第10版/oaldpex.mdx"
)

_ARG_PLACEHOLDER_RE = re.compile(
    r"\b(?:somebody|something|someone|oneself|yourself|myself|himself|herself|themselves|doing)\b",
    re.I,
)
_NP_DET_PREFIX_RE = re.compile(r"^(?:the|a|an|my|your|our|his|her|their)\s+", re.I)
_SYNTACTIC_VAR_HEAD_RE = re.compile(
    r"^(?:be|be/get|get|cannot|can't|couldn't|could not|can/could|will/would|not|never)\b",
    re.I,
)
_SYNTACTIC_VAR_TAIL_RE = re.compile(
    r"\b(?:not|nothing|no|from|to|with|of|in|on|at|about)(?:…|\.\.\.)?$",
    re.I,
)


def _is_syntactic_variant_pattern(text: str) -> bool:
    """Return True iff an OALD `div.variants[type=alt] > span.v` string encodes a real syntactic/valency pattern."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if " " not in t:
        return False
    alpha_toks = [tok for tok in t.split() if any(c.isalpha() for c in tok)]
    if alpha_toks and all(tok[0].isupper() for tok in alpha_toks):
        return False
    has_arg = bool(_ARG_PLACEHOLDER_RE.search(t))
    if _NP_DET_PREFIX_RE.match(t) and not has_arg:
        return False
    return bool(has_arg or _SYNTACTIC_VAR_HEAD_RE.match(t) or _SYNTACTIC_VAR_TAIL_RE.search(t))


POS_NORM: Dict[str, str] = {
    "noun": "noun",
    "n": "noun",
    "verb": "verb",
    "v": "verb",
    "adjective": "adjective",
    "adj": "adjective",
    "adverb": "adverb",
    "adv": "adverb",
    "preposition": "preposition",
    "prep": "preposition",
    "conjunction": "conjunction",
    "conj": "conjunction",
    "pronoun": "pronoun",
    "pron": "pronoun",
    "determiner": "determiner",
    "det": "determiner",
    "exclamation": "interjection",
    "interjection": "interjection",
    "modal verb": "verb",
    "auxiliary verb": "verb",
    "phrasal verb": "phrase",
}

OALD_GRAMMAR_MAP: Dict[str, Tuple[str, ...]] = {
    "countable": ("C",),
    "uncountable": ("U",),
    "countable, uncountable": ("C", "U"),
    "uncountable, countable": ("U", "C"),
    "singular": ("S",),
    "usually singular": ("usually singular",),
    "countable, usually singular": ("C", "usually singular"),
    "plural": ("P",),
    "usually plural": ("usually plural",),
    "countable, usually plural": ("C", "usually plural"),
    "transitive": ("T",),
    "intransitive": ("I",),
    "intransitive, transitive": ("I", "T"),
    "transitive, intransitive": ("T", "I"),
    "usually passive": ("usually passive",),
    "often passive": ("often passive",),
    "only before noun": ("only before noun",),
    "usually before noun": ("only before noun",),
    "not before noun": ("not before noun",),
    "not usually before noun": ("not before noun",),
}

_DECOMPOSE_SELECTORS = (
    "chn, deft, unxt, xt, labelx, unboxx, hanyl, "
    "span.chn, span.cl-chn, span.gl, gl, span.pvarr"
)
_PAREN_GLOSS_RE = re.compile(r"\s*\(=[^)]*\)")

_TOPIC_KEY_RE = re.compile(r"^@topic_([a-z0-9_-]+)_level=([a-z0-9]+)$", re.I)
_THIN_BETWEEN_DIGITS_RE = re.compile(r"(?<=\d)[\u2009\u00a0\u202f](?=\d)")
_THIN_ANY_RE = re.compile(r"[\u2009\u00a0\u202f\u200b\ufeff]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")
_TRAILING_SENT_PUNCT_RE = re.compile(r"[.?!\"'’”]$")


def clean_oald_text(el: Optional[Tag], *, strip_gl: bool = True) -> str:
    """Extract clean English text from an OALD HTML node without spurious spaces."""
    if el is None:
        return ""
    clone = BeautifulSoup(str(el), "html.parser")
    sel = _DECOMPOSE_SELECTORS if strip_gl else _DECOMPOSE_SELECTORS.replace(", span.gl", "")
    for bad in clone.select(sel):
        bad.decompose()
    raw = clone.get_text("")
    if strip_gl:
        raw = _PAREN_GLOSS_RE.sub("", raw)
    raw = _THIN_BETWEEN_DIGITS_RE.sub(",", raw)
    raw = _THIN_ANY_RE.sub(" ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", raw)
    return raw.strip()


def normalize_grammar_tags(raw_tags: List[str]) -> List[str]:
    """Normalize OALD grammar labels into canonical PedLex tags."""
    out: List[str] = []
    seen: Set[str] = set()
    for raw in raw_tags:
        inner = raw.strip().strip("[]").strip().lower()
        if not inner:
            continue
        mapped = OALD_GRAMMAR_MAP.get(inner)
        if mapped:
            for tok in mapped:
                if tok not in seen:
                    seen.add(tok)
                    out.append(tok)
        else:
            for part in [p.strip() for p in inner.split(",") if p.strip()]:
                sub = OALD_GRAMMAR_MAP.get(part, (part,))
                for tok in sub:
                    if tok not in seen:
                        seen.add(tok)
                        out.append(tok)
    return out


def _map_snippet_bucket(header_text: str, headword: str) -> str:
    h = header_text.lower().strip()
    hw = headword.lower().strip()
    if "used with these nouns as the object" in h:
        return "obj_nouns"
    if "used with these nouns as the subject" in h:
        return "subj_nouns"
    if "used before these nouns" in h:
        return "noun_mod"
    if "used after these nouns" in h:
        return "noun_after"
    if "used with these nouns" in h:
        return "with_nouns"
    if "used with these verbs" in h:
        return "verbs"
    if "used with these adjectives" in h:
        return "adjective"
    if "adjective" in h or h == "adj":
        return "adjective"
    if "adverb" in h or h == "adv":
        return "adverb"
    if "preposition" in h or h == "prep":
        return "preposition"
    if "phrase" in h:
        return "phrases"
    if f"verb + {hw}" in h or "verb +" in h:
        return "verb_obj"
    if f"{hw} + verb" in h or "+ verb" in h:
        return "subj_verb"
    if f"{hw} + noun" in h or "+ noun" in h:
        return "noun_mod"
    return h or "other"


def _parse_snippet_box(snip_el: Tag, headword: str) -> Dict[str, List[str]]:
    """Parse an OALD `unbox='snippet'` Oxford Collocations box into buckets (supports both Layout A and Layout B `span.p`)."""
    buckets: Dict[str, List[str]] = defaultdict(list)
    body = snip_el.select_one("span.body") or snip_el
    current_bucket = "other"
    for child in body.children:
        if not isinstance(child, Tag):
            continue
        cls = child.get("class") or []
        if child.name == "span" and "unbox" in cls:
            hdr = clean_oald_text(child)
            current_bucket = _map_snippet_bucket(hdr, headword)
        elif child.name == "ul" and "collocs_list" in cls:
            for li in child.select("li"):
                txt = clean_oald_text(li)
                if not txt or txt in ("…", "...", "etc."):
                    continue
                if txt not in buckets[current_bucket]:
                    buckets[current_bucket].append(txt)
        elif child.name == "span" and "p" in cls:
            ul_els = child.select("ul.collocs_list")
            if not ul_els:
                continue
            hdr_parts: List[str] = []
            for sub in child.children:
                if isinstance(sub, Tag) and sub.name == "ul" and "collocs_list" in (sub.get("class") or []):
                    continue
                if isinstance(sub, Tag):
                    hdr_parts.append(clean_oald_text(sub))
                else:
                    hdr_parts.append(str(sub))
            p_bucket = _map_snippet_bucket(" ".join(hdr_parts), headword)
            for ul_el in ul_els:
                for li in ul_el.select("li"):
                    txt = clean_oald_text(li)
                    if not txt or txt in ("…", "...", "etc."):
                        continue
                    if txt not in buckets[p_bucket]:
                        buckets[p_bucket].append(txt)
    return {k: v for k, v in buckets.items() if v}


def _extract_opal_tags(node: Tag) -> List[str]:
    tags: List[str] = []
    for sp in node.select("span.opal_symbol"):
        txt = clean_oald_text(sp).upper()
        if "OPAL W" in txt and "W" not in tags:
            tags.append("W")
        if "OPAL S" in txt and "S" not in tags:
            tags.append("S")
    return tags


def _split_example_or_fragment(
    ex_text: str, examples: List[str], fragments: List[str]
) -> None:
    if not ex_text:
        return
    has_slash = "/" in ex_text
    has_end_punct = bool(_TRAILING_SENT_PUNCT_RE.search(ex_text))
    if has_slash and not has_end_punct:
        if ex_text not in fragments:
            fragments.append(ex_text)
    else:
        if ex_text not in examples:
            examples.append(ex_text)


def _parse_sense_node(
    sense_el: Tag,
    pos: str,
    headword: str,
    sensenum: int,
    entry_opal: List[str],
    entry_grammar: Optional[List[str]] = None,
    exclude_nested_blocks: bool = True,
) -> Dict[str, Any]:
    """Parse a single OALD `li.sense` element."""
    cefr_raw = str(sense_el.get("cefr") or sense_el.get("fkcefr") or "").strip().upper()
    cefr = cefr_raw if cefr_raw in {"A1", "A2", "B1", "B2", "C1", "C2"} else None

    opal = list(entry_opal)
    for t in _extract_opal_tags(sense_el):
        if t not in opal:
            opal.append(t)

    # Definition
    def_el = None
    for d in sense_el.select("span.def"):
        if exclude_nested_blocks and d.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
            continue
        def_el = d
        break
    definition = clean_oald_text(def_el)

    # Grammar tags
    raw_gram: List[str] = []
    for g in sense_el.select("span.grammar"):
        if exclude_nested_blocks and g.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
            continue
        gt = clean_oald_text(g)
        if gt:
            raw_gram.append(gt)
    grammar = normalize_grammar_tags(raw_gram)
    if not grammar and entry_grammar:
        grammar = list(entry_grammar)

    # Register / labels (strictly sense-level: direct child of li.sense or li.sense > span.sensetop;
    # never leak labels from ul.examples or span.un usage notes)
    reg_parts: List[str] = []
    label_els: List[Tag] = list(sense_el.find_all("span", class_="labels", recursive=False))
    for st in sense_el.find_all("span", class_="sensetop", recursive=False):
        label_els.extend(st.find_all("span", class_="labels", recursive=False))
    for lb in label_els:
        lt = clean_oald_text(lb).strip("() ")
        if lt and lt not in reg_parts:
            reg_parts.append(lt)

    # Explicit valency patterns (span.cf direct child or inside span.sensetop — never mix snippet collocations)
    patterns: List[str] = []
    pattern_bundles: List[Dict[str, str]] = []
    for cf in sense_el.find_all("span", class_="cf", recursive=False):
        pt = clean_oald_text(cf)
        if pt and pt not in patterns:
            patterns.append(pt)
    for st in sense_el.find_all("span", class_="sensetop", recursive=False):
        for cf in st.find_all("span", class_="cf"):
            pt = clean_oald_text(cf)
            if pt and pt not in patterns:
                patterns.append(pt)
    for var_div in sense_el.find_all("div", class_="variants", recursive=False):
        if str(var_div.get("type") or "").strip().lower() == "alt":
            for v_el in var_div.find_all("span", class_="v"):
                vt = clean_oald_text(v_el)
                if vt and _is_syntactic_variant_pattern(vt) and vt not in patterns:
                    patterns.append(vt)

    examples: List[str] = []
    example_fragments: List[str] = []
    for li_ex in sense_el.select("ul.examples > li"):
        if exclude_nested_blocks and li_ex.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
            continue
        cf_el = li_ex.select_one("span.cf")
        pt = clean_oald_text(cf_el) if cf_el else ""
        if pt and pt not in patterns:
            patterns.append(pt)
        x_el = li_ex.select_one("span.x")
        if x_el:
            ex_txt = clean_oald_text(x_el)
            _split_example_or_fragment(ex_txt, examples, example_fragments)
            if pt and ex_txt and ex_txt in examples:
                pattern_bundles.append({"pattern": pt, "example": ex_txt, "source": "gramexa"})

    # Extra examples inside unbox="extra_examples"
    for ex_box in sense_el.select('[unbox="extra_examples"]'):
        if exclude_nested_blocks and ex_box.find_parent(class_=["idioms", "pv-g", "idm-g"]):
            continue
        for unx in ex_box.select("span.unx"):
            _split_example_or_fragment(clean_oald_text(unx), examples, example_fragments)

    # Sense-locked Oxford Collocations snippet
    collocations: Dict[str, List[str]] = {}
    for snip in sense_el.select('[unbox="snippet"]'):
        if exclude_nested_blocks and snip.find_parent(class_=["idioms", "pv-g", "idm-g"]):
            continue
        parsed_snip = _parse_snippet_box(snip, headword)
        for b_key, b_vals in parsed_snip.items():
            existing = collocations.setdefault(b_key, [])
            for v in b_vals:
                if v not in existing:
                    existing.append(v)

    _gram_labels = {"C": "countable", "U": "uncountable", "T": "transitive", "I": "intransitive", "S": "singular", "P": "plural"}
    grammar_str = f"[{', '.join(_gram_labels.get(g, g) for g in grammar)}]" if grammar else ""

    signpost = ""
    if exclude_nested_blocks:
        shcut_g = sense_el.find_parent(class_="shcut-g")
        if shcut_g is not None:
            shcut_el = shcut_g.select_one("h2.shcut, .shcut")
            if shcut_el is not None:
                signpost = clean_oald_text(shcut_el)

    # Sense-level topics (supports multiple topics per sense)
    topics: List[Dict[str, str]] = []
    seen_topics: Set[Tuple[str, str]] = set()
    for t_a in sense_el.select(".topic-g a.Ref[href]"):
        if exclude_nested_blocks and t_a.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
            continue
        href = str(t_a.get("href") or "").removeprefix("entry://")
        m_top = _TOPIC_KEY_RE.match(href)
        if m_top:
            slug, t_cefr = m_top.group(1).lower(), m_top.group(2).upper()
            tk = (slug, t_cefr)
            if tk not in seen_topics:
                seen_topics.add(tk)
                topics.append({"slug": slug, "cefr": t_cefr})

    # Sense-level cross-references: see_also (`xt="see"`), compare (`xt="cp"`),
    # synonym (`xt="syn"`), and opposite (`xt="opp"`) — strictly isolated to this sense.
    see_also: List[str] = []
    compare: List[str] = []
    syn_list: List[str] = []
    opp_list: List[str] = []
    _xr_buckets = {"see": see_also, "cp": compare, "syn": syn_list, "opp": opp_list}
    for xr_el in sense_el.select(".xrefs"):
        if exclude_nested_blocks and xr_el.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
            continue
        xt = str(xr_el.get("xt") or "").strip().lower()
        bucket = _xr_buckets.get(xt)
        if bucket is None:
            continue
        for x_sp in xr_el.select("span.xh, span.xref"):
            xw = clean_oald_text(x_sp)
            if xw and xw.lower() != headword.lower() and xw not in bucket:
                bucket.append(xw)

    synonym_val: Any = syn_list[0] if len(syn_list) == 1 else (syn_list if syn_list else "")
    opposite_val: Any = opp_list[0] if len(opp_list) == 1 else (opp_list if opp_list else "")

    # Sense-level Wordfinder associative word clusters
    wordfinder: List[str] = []
    for wf_box in sense_el.select('[unbox="wordfinder"]'):
        if exclude_nested_blocks and wf_box.find_parent(class_=["idioms", "pv-g", "idm-g"]):
            continue
        for x_sp in wf_box.select("li.li span.xref"):
            xw = clean_oald_text(x_sp)
            if xw and xw not in wordfinder:
                wordfinder.append(xw)

    return {
        "pos": pos,
        "sensenum": str(sensenum),
        "cefr": cefr,
        "opal": opal,
        "definition": definition,
        "grammar": grammar_str,
        "syntax_codes": grammar,
        "register": ", ".join(reg_parts),
        "patterns": patterns,
        "pattern_bundles": pattern_bundles,
        "units": [],
        "signpost": signpost,
        "variety": "",
        "synonym": synonym_val,
        "opposite": opposite_val,
        "examples": examples,
        "example_fragments": example_fragments,
        "collocations": collocations,
        "topics": topics,
        "see_also": see_also,
        "compare": compare,
        "wordfinder": wordfinder,
        "is_shared_snippet": False,
        "shared_sense_indices": [],
        "synonym_groups": [],
    }


def _parse_spelling_variants(entry_el: Tag, headword: str) -> List[Dict[str, Any]]:
    """Extract bidirectional US/UK spelling pairs from `div.top-container .v-g`."""
    hw = headword.strip().lower()
    if not hw or " " in hw or not hw.replace("-", "").isalpha():
        return []
    pairs: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for top in entry_el.select("div.top-container"):
        for vg in top.select(".v-g"):
            if vg.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
                continue
            lbl_el = vg.select_one("span.labels")
            v_el = vg.select_one("span.v")
            if lbl_el is None or v_el is None:
                continue
            lbl = clean_oald_text(lbl_el)
            v_word = clean_oald_text(v_el).lower()
            if not v_word or " " in v_word or not v_word.replace("-", "").isalpha() or v_word == hw:
                continue
            lbl_low = lbl.lower()
            is_also = "also" in lbl_low
            has_br = "british" in lbl_low
            has_us = ("us english" in lbl_low) or ("north american" in lbl_low)
            if has_br and not has_us:
                pair = (hw, v_word)
            elif has_us and not has_br:
                pair = (v_word, hw)
            else:
                continue
            if pair not in seen:
                seen.add(pair)
                pairs.append({"us": pair[0], "uk": pair[1], "also": is_also})
    return pairs


def _parse_verb_forms(entry_el: Tag) -> Dict[str, List[str]]:
    """Extract 5-form verb conjugation table from `[unbox='verbforms']`."""
    forms: Dict[str, List[str]] = {}
    _ALLOWED_FORMS = ("root", "thirdps", "past", "pastpart", "prespart")
    for vf_box in entry_el.select('[unbox="verbforms"]'):
        for tr in vf_box.select("table.verb_forms_table tr.verb_form"):
            fkey = str(tr.get("form") or "").strip().lower()
            if fkey not in _ALLOWED_FORMS:
                continue
            td = tr.select_one("td.verb_form")
            if td is None:
                continue
            td_clone = BeautifulSoup(str(td), "html.parser")
            pref_el = td_clone.select_one(".vf_prefix")
            pref_txt = pref_el.get_text(" ", strip=True).lower() if pref_el else ""
            for bad in td_clone.select(".vf_prefix, .labels, chn, labelx, unboxx"):
                bad.decompose()
            raw_txt = td_clone.get_text(" ", strip=True)
            # Strip leftover parenthetical regional labels such as "(US English )"
            raw_txt = re.sub(r"\([^)]*\)", "", raw_txt).replace("\u2019", "'")
            raw_txt = re.sub(r"\s+", " ", raw_txt).strip().lower()
            if not raw_txt or any(ch in raw_txt for ch in "/;"):
                continue
            target_key = fkey
            if fkey in ("past", "pastpart") and (
                "-ing" in pref_txt
                or (raw_txt.endswith("ing") and raw_txt != (forms.get("root") or [""])[0])
            ):
                target_key = "prespart"
            bucket = forms.setdefault(target_key, [])
            if raw_txt not in bucket:
                bucket.append(raw_txt)
    return forms


def _parse_which_word_boxes(entry_el: Tag) -> List[Dict[str, str]]:
    """Extract OALD `unbox='which_word'` usage-contrast boxes (English-only)."""
    out: List[Dict[str, str]] = []
    seen_titles: Set[str] = set()
    for ww_box in entry_el.select('[unbox="which_word"]'):
        title_el = ww_box.select_one("span.box_title span.closed") or ww_box.select_one("span.box_title")
        title = clean_oald_text(title_el)
        if not title or title.lower() in seen_titles:
            continue
        body_el = ww_box.select_one("span.body") or ww_box
        clone = BeautifulSoup(str(body_el), "html.parser")
        for bad in clone.select(_DECOMPOSE_SELECTORS):
            bad.decompose()
        for li in clone.select("li"):
            li.insert(0, "\n• ")
        body_txt = re.sub(r"[ \t]+", " ", clone.get_text(" ", strip=False))
        body_txt = re.sub(r"\n\s*\n+", "\n", body_txt).strip()
        # Strip any residual CJK characters defensively
        body_txt = re.sub(r"[\u4e00-\u9fff]+", "", body_txt)
        body_txt = re.sub(r"\s+", " ", body_txt).strip()
        if body_txt:
            seen_titles.add(title.lower())
            out.append({"title": title, "body": body_txt})
    return out


def _parse_homophones(entry_el: Tag, headword: str) -> List[str]:
    """Extract homophone pairs from `[unbox='homophone'] span.box_title > span.closed`."""
    hw = headword.strip().lower()
    out: List[str] = []
    for h_box in entry_el.select('[unbox="homophone"]'):
        closed = h_box.select_one("span.box_title span.closed")
        if closed is None:
            continue
        raw = clean_oald_text(closed)
        for part in raw.split("|"):
            pw = part.strip().lower()
            if pw and pw != hw and pw not in out:
                out.append(pw)
    return out


def _parse_oald_grammar_box(gbox: Tag) -> Optional[Dict[str, Any]]:
    """Parse an OALD `unbox="grammar"` node preserving `✗` wrong examples, bullets, and line breaks."""
    title = clean_oald_text(gbox.select_one("span.box_title"))
    body_el = gbox.select_one("span.body") or gbox
    clone = BeautifulSoup(str(body_el), "html.parser")
    for bad in clone.select(_DECOMPOSE_SELECTORS):
        bad.decompose()

    bad_examples: List[str] = []
    for wx in clone.select("span.wx"):
        wx_txt = clean_oald_text(wx)
        if wx_txt:
            bad_examples.append(wx_txt)
        wx.insert(0, "✗ ")

    for li in clone.select("li"):
        li.insert(0, "\n• ")
        li.append("\n")

    for blk in clone.select("p, span.p, span.heading"):
        blk.append("\n")

    raw = clone.get_text("")
    raw = _PAREN_GLOSS_RE.sub("", raw)
    raw = _THIN_BETWEEN_DIGITS_RE.sub(",", raw)
    raw = _THIN_ANY_RE.sub(" ", raw)

    clean_lines: List[str] = []
    for ln in raw.splitlines():
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        ln = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", ln).strip()
        if ln:
            clean_lines.append(ln)
    body_txt = "\n".join(clean_lines).strip()
    if not body_txt:
        return None
    res: Dict[str, Any] = {"title": title, "body": body_txt}
    if bad_examples:
        res["bad_examples"] = bad_examples
    return res


def _annotate_shared_snippets(senses: List[Dict[str, Any]]) -> None:
    """Detect identical collocation snippet payloads shared across senses of a word."""
    sig_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(senses):
        col = s.get("collocations") or {}
        if not col:
            continue
        sig = json.dumps(col, sort_keys=True, ensure_ascii=False)
        sig_to_indices[sig].append(idx)
    for indices in sig_to_indices.values():
        if len(indices) >= 2:
            for idx in indices:
                senses[idx]["is_shared_snippet"] = True
                senses[idx]["shared_sense_indices"] = list(indices)


def parse_oald_html_entry(word: str, html: str) -> Dict[str, Any]:
    """Parse one OALD 10 real HTML entry into a structured PedLex v3 word payload."""
    soup = BeautifulSoup(html, "html.parser")
    entries = soup.select("div.entry") or [soup]

    all_poses: List[str] = []
    pronunciations: List[str] = []
    senses: List[Dict[str, Any]] = []
    phrasal_verbs: List[Dict[str, Any]] = []
    idioms: List[Dict[str, Any]] = []
    oald_grammar_boxes: List[Dict[str, Any]] = []
    spelling_variants: List[Dict[str, Any]] = []
    verb_forms: Dict[str, List[str]] = {}
    which_word_boxes: List[Dict[str, str]] = []
    homophones: List[str] = []

    for entry in entries:
        for sv in _parse_spelling_variants(entry, word):
            if not any(x["us"] == sv["us"] and x["uk"] == sv["uk"] for x in spelling_variants):
                spelling_variants.append(sv)
        if not verb_forms:
            verb_forms = _parse_verb_forms(entry)
        else:
            for fk, fvals in _parse_verb_forms(entry).items():
                dest = verb_forms.setdefault(fk, [])
                for fv in fvals:
                    if fv not in dest:
                        dest.append(fv)
        for ww in _parse_which_word_boxes(entry):
            if not any(x["title"].lower() == ww["title"].lower() for x in which_word_boxes):
                which_word_boxes.append(ww)
        for hm in _parse_homophones(entry, word):
            if hm not in homophones:
                homophones.append(hm)
        raw_pos = clean_oald_text(entry.select_one("span.pos")).lower()
        pos = POS_NORM.get(raw_pos, raw_pos or ("phrase" if " " in word else "noun"))
        if pos and pos not in all_poses:
            all_poses.append(pos)

        for ph in entry.select("span.phon"):
            pt = clean_oald_text(ph)
            if pt and pt not in pronunciations:
                pronunciations.append(pt)

        entry_opal = _extract_opal_tags(entry.select_one("div.top-container") or entry)
        webtop_el = entry.select_one("div.webtop") or entry.select_one("div.top-container")
        raw_entry_gram: List[str] = []
        if webtop_el is not None:
            for g in webtop_el.select("span.grammar"):
                if g.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"]):
                    continue
                gt = clean_oald_text(g)
                if gt:
                    raw_entry_gram.append(gt)
        entry_grammar = normalize_grammar_tags(raw_entry_gram)

        main_senses = [
            s
            for s in entry.select("li.sense")
            if not s.find_parent(class_=["idioms", "pv-g", "idm-g", "unbox"])
        ]
        for s_idx, s_el in enumerate(main_senses, 1):
            parsed_s = _parse_sense_node(
                s_el,
                pos=pos,
                headword=word,
                sensenum=s_idx,
                entry_opal=entry_opal,
                entry_grammar=entry_grammar,
            )
            if parsed_s["definition"] or parsed_s["examples"]:
                senses.append(parsed_s)

        # Entry-level unbox="grammar" (deduplicated across sub-entries)
        for gbox in entry.select('[unbox="grammar"]'):
            parsed_gb = _parse_oald_grammar_box(gbox)
            if not parsed_gb:
                continue
            gb_key = (parsed_gb.get("title", "").lower(), parsed_gb.get("body", ""))
            if not any((x.get("title", "").lower(), x.get("body", "")) == gb_key for x in oald_grammar_boxes):
                oald_grammar_boxes.append(parsed_gb)

        # Phrasal verbs (.pv-g)
        for pv_blk in entry.select(".pv-g"):
            pv_hw = clean_oald_text(pv_blk.select_one("span.pv"))
            if not pv_hw:
                continue
            pv_senses = []
            for idx, ps in enumerate(pv_blk.select("li.sense") or [pv_blk], 1):
                parsed_ps = _parse_sense_node(
                    ps, pos="phrase", headword=pv_hw, sensenum=idx, entry_opal=[], exclude_nested_blocks=False
                )
                if parsed_ps["definition"] or parsed_ps["examples"]:
                    pv_senses.append(parsed_ps)
            if pv_senses:
                phrasal_verbs.append({"phrase": pv_hw, "senses": pv_senses})

        # Idioms (.idm-g)
        for idm_blk in entry.select(".idm-g"):
            idm_hw = clean_oald_text(idm_blk.select_one("span.idm"))
            if not idm_hw:
                continue
            idm_senses = []
            for idx, is_el in enumerate(idm_blk.select("li.sense") or [idm_blk], 1):
                parsed_is = _parse_sense_node(
                    is_el, pos="phrase", headword=idm_hw, sensenum=idx, entry_opal=[], exclude_nested_blocks=False
                )
                if parsed_is["definition"] or parsed_is["examples"]:
                    idm_senses.append(parsed_is)
            if idm_senses:
                idioms.append({"phrase": idm_hw, "senses": idm_senses})

    _annotate_shared_snippets(senses)

    all_opal: List[str] = []
    for s in senses:
        for t in s.get("opal") or []:
            if t not in all_opal:
                all_opal.append(t)

    cefr_rank = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
    graded = [s["cefr"] for s in senses if s.get("cefr") in cefr_rank]
    min_cefr = min(graded, key=lambda c: cefr_rank[c]) if graded else None
    pos_list = all_poses or (["phrase"] if " " in word else ["noun"])

    return {
        "word": word,
        "kind": "article",
        "base_word": None,
        "entry_status": "active",
        "payload_headword": word,
        "pos": pos_list[0],
        "all_poses": pos_list,
        "pos_all": pos_list,
        "pronunciations": pronunciations,
        "cefr": min_cefr,
        "core_level": {"A1": 1, "A2": 1, "B1": 2, "B2": 2, "C1": 3, "C2": 3}.get(min_cefr, 2) if min_cefr else None,
        "opal": all_opal,
        "is_awl": bool("W" in all_opal and min_cefr not in ("A1", "A2")),
        "freq_tags": [],
        "grammar_boxes": oald_grammar_boxes,
        "collocations": {},
        "senses": senses,
        "phrasal_verbs": phrasal_verbs,
        "idioms": idioms,
        "spelling_variants": spelling_variants,
        "verb_forms": verb_forms,
        "which_word": which_word_boxes,
        "homophones": homophones,
    }


def load_oald_mdx(
    mdx_path: Path = OALD_MDX_PATH,
    only_words: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], List[Tuple[str, str, str, str]]]:
    """Stream `oaldpex.mdx` into (entries_by_word, aliases_map, topic_rows)."""
    mdx = MDX(str(mdx_path))
    entries: Dict[str, Dict[str, Any]] = {}
    aliases: Dict[str, str] = {}
    topic_rows: List[Tuple[str, str, str, str]] = []
    wanted_lower = {w.lower() for w in only_words} if only_words else None

    pending_links: Dict[str, str] = {}
    raw_entries: Dict[str, str] = {}

    for kb, vb in mdx.items():
        k = kb.decode("utf-8", errors="ignore").strip()
        if not k:
            continue
        v = vb.decode("utf-8", errors="ignore")

        if k.startswith("@"):
            m = _TOPIC_KEY_RE.match(k)
            if m and not v.startswith("@@@LINK="):
                slug, cefr = m.group(1), m.group(2).upper()
                soup = BeautifulSoup(v, "html.parser")
                for a in soup.select("a"):
                    w_txt = clean_oald_text(a)
                    if not w_txt:
                        continue
                    pos_el = a.find_next_sibling("span", class_="pos")
                    pos_txt = POS_NORM.get(clean_oald_text(pos_el).lower(), "noun") if pos_el else "noun"
                    topic_rows.append((slug, pos_txt, cefr, w_txt.lower()))
            continue

        kl = k.lower()
        if v.startswith("@@@LINK="):
            target = v.split("=", 1)[1].strip()
            if wanted_lower is None or kl in wanted_lower:
                pending_links[kl] = target
            continue

        if wanted_lower is None or kl in wanted_lower:
            raw_entries[k] = v

    # If smoke-filtering, resolve any @@@LINK targets that weren't directly in wanted_lower
    if wanted_lower is not None:
        missing_targets = {
            t.lower()
            for t in pending_links.values()
            if t.lower() not in {rk.lower() for rk in raw_entries}
        }
        if missing_targets:
            mdx2 = MDX(str(mdx_path))
            for kb, vb in mdx2.items():
                k = kb.decode("utf-8", errors="ignore").strip()
                if k.lower() in missing_targets:
                    v = vb.decode("utf-8", errors="ignore")
                    if not v.startswith("@@@LINK="):
                        raw_entries[k] = v

    for k, v in raw_entries.items():
        kl = k.lower()
        parsed = parse_oald_html_entry(k, v)
        if kl in entries:
            # Merge duplicate-case headword entries cleanly
            entries[kl]["senses"].extend(parsed["senses"])
            entries[kl]["phrasal_verbs"].extend(parsed["phrasal_verbs"])
            entries[kl]["idioms"].extend(parsed["idioms"])
            for p in parsed["all_poses"]:
                if p not in entries[kl]["all_poses"]:
                    entries[kl]["all_poses"].append(p)
        else:
            entries[kl] = parsed

    for kl, target in pending_links.items():
        if kl not in entries:
            aliases[kl] = target.lower()

    return entries, aliases, topic_rows
