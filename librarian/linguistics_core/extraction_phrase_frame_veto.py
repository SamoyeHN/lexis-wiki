"""Symbolic frame-consistency veto for PedLex sense_unit expression matches."""

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple


_DET = frozenset({"a", "an", "the", "this", "that", "these", "those"})
_POSS = frozenset({"my", "your", "his", "her", "its", "our", "their", "one's"})
_PRED_DEPS = frozenset({"acomp", "attr", "oprd", "pcomp", "conj"})
_PREPS = frozenset({
    "of", "in", "for", "on", "to", "with", "at", "from", "about", "as",
    "by", "up", "into", "upon", "against", "behind", "over", "under",
    "between", "during",
})

# Cache `(su_only, su_by_word)` keyed by `id(by_key)` so it builds once per phrase index load.
_SU_INDEX_CACHE: Dict[int, Tuple[Dict[str, List[Tuple[str, int, str, str]]], Dict[str, Set[str]]]] = {}


_RAW_SENSE_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _get_raw_senses(engine_cls: Any, host: str) -> List[Dict[str, Any]]:
    """Return raw `ldoce.data_json['senses']` aligned 1:1 with `ldoce_phrase_index.sense_idx`."""
    cached = _RAW_SENSE_CACHE.get(host)
    if cached is not None:
        return cached
    senses: List[Dict[str, Any]] = []
    if hasattr(engine_cls, "_ldoce_raw_row") and engine_cls._ensure_ldoce_conn():
        fetched = engine_cls._ldoce_raw_row(host)
        if fetched and isinstance(fetched[0], dict):
            senses = fetched[0].get("senses") or []
    if not senses:
        entry = engine_cls.get_ldoce_entry(host)
        senses = (entry or {}).get("senses") or []
    if len(_RAW_SENSE_CACHE) > 2048:
        _RAW_SENSE_CACHE.clear()
    _RAW_SENSE_CACHE[host] = senses
    return senses


def get_su_word_index(
    by_key: Dict[str, List[Tuple[str, Optional[int], str, str]]],
) -> Tuple[Dict[str, List[Tuple[str, int, str, str]]], Dict[str, Set[str]]]:
    """Build or return cached `(su_only, su_by_word)` maps from `_phrase_by_key_cache`."""
    cache_id = id(by_key)
    cached = _SU_INDEX_CACHE.get(cache_id)
    if cached is not None:
        return cached
    su_only: Dict[str, List[Tuple[str, int, str, str]]] = {}
    su_by_word: Dict[str, Set[str]] = defaultdict(set)
    for key, rows in by_key.items():
        su_rows = [
            (str(r[0]), int(r[1]), str(r[2]), str(r[3] or ""))
            for r in rows
            if len(r) >= 4 and r[2] == "sense_unit" and isinstance(r[1], int)
        ]
        if su_rows:
            su_only[key] = su_rows
            for w in key.split():
                su_by_word[w].add(key)
    if len(_SU_INDEX_CACHE) > 4:
        _SU_INDEX_CACHE.clear()
    _SU_INDEX_CACHE[cache_id] = (su_only, su_by_word)
    return su_only, su_by_word


def has_determiner_sibling(key: str, by_key: Dict[str, List[Tuple[str, Optional[int], str, str]]]) -> bool:
    """True when `key` has a determiner-bearing (`a/an/the ...`) or bare `sense_unit` sibling."""
    su_only, _ = get_su_word_index(by_key)
    parts = key.split()
    if not parts:
        return False
    if parts[0] in _DET and len(parts) >= 2:
        return " ".join(parts[1:]) in su_only
    return any(f"{det} {key}" in su_only for det in ("a", "an", "the"))


def _clean_frame(frame: str) -> str:
    f = re.sub(r"\s+(=.*|e\.g\..*)$", "", str(frame).strip().lower())
    f = re.sub(r"[.!?]+$", "", f).replace("\u2019", "'")
    return f


def _stem_of(frame: str) -> str:
    """LDOCE glues example sentences onto patterns; stop before the first capitalized word."""
    s = str(frame)
    m = re.search(r"(?<![.!?]\s)\b[A-Z]", s)
    return (s[:m.start()] if m and m.start() > 0 else s).strip()


def _toks_of(frame: str) -> List[str]:
    f = _clean_frame(_stem_of(frame))
    f = re.sub(r"\((?:doing|to do|being|done|something|somebody|sth|sb|that)[^)]*\)", " ", f)
    f = re.sub(r"\b(?:something|somebody|sth|sb)\b", " ", f)
    return re.findall(r"[a-z0-9']+", f)


def _align_key(frame_toks: List[str], kt: List[str]) -> Optional[int]:
    j, pos = 0, -1
    for i, w in enumerate(frame_toks):
        if j < len(kt) and w == kt[j]:
            pos, j = i, j + 1
    return pos if j == len(kt) else None


def _slots_of(frame: str) -> Set[str]:
    fl = _clean_frame(_stem_of(frame))
    allow: Set[str] = set()
    for m in re.findall(r"\(([^)]*)\)|\b([a-z]+(?:/[a-z/]+)+)\b", fl):
        body = m[0] or m[1]
        for alt in re.split(r"[/,]|\s+", body):
            alt = alt.strip(".!?")
            if alt in ("doing", "being", "grunting"):
                allow.add("ing")
            elif alt == "done":
                allow.add("vbn")
            elif alt == "to do":
                allow.add("to_vb")
            elif alt in ("something", "somebody", "sth", "sb"):
                allow.add("np")
            elif alt == "that":
                allow.add("that")
            elif re.search(r"[a-z]+ed|over|dead|ruined|useless|fine|finished|true", alt):
                allow.add("adj")
    for w in re.findall(r"[a-z]+", fl):
        if w in ("something", "somebody", "sth", "sb"):
            allow.add("np")
        elif w in ("doing", "being"):
            allow.add("ing")
        elif w == "that":
            allow.add("that")
        elif w == "done":
            allow.add("vbn")
    return allow


def _oclass(tok: Any) -> Optional[str]:
    if tok is None:
        return None
    p, tag, dep = tok.pos_, tok.tag_, tok.dep_
    if dep in _PRED_DEPS and p in ("ADJ", "ADV", "NOUN", "PART", "VERB") and tag in ("JJ", "RB", "VBN", "NN"):
        return {"VBN": "adj", "RB": "adj", "JJ": "adj"}.get(tag, "np") if tag in ("JJ", "RB", "VBN") else "np"
    if tag == "TO" or (p == "PART" and tok.lower_ == "to"):
        return "to"
    if p == "VERB":
        if tag == "VBG" and dep in ("pobj", "pcomp", "xcomp", "dobj", "obj", "attr", "advcl", "amod"):
            return "ing"
        return {"VB": "to_vb", "VBN": "vbn", "MD": "fin"}.get(tag, "fin")
    if p in ("NOUN", "PROPN"):
        return "np"
    if p == "NUM" or tag == "CD":
        return "num"
    if p == "ADJ":
        return "adj"
    if p == "PRON":
        return "np" if dep in ("pobj", "dobj", "obj", "attr", "oprd") else "pron"
    if tok.lower_ == "that" and p in ("SCONJ", "ADP"):
        return "that"
    if p == "ADP":
        return "prep"
    if p == "DET":
        return "np"
    return p.lower()


def _count_only(sense: Dict[str, Any]) -> bool:
    g = str(sense.get("grammar") or "").lower()
    if "uncountable" in g:
        return False
    return "countable" in g or "singular" in g


def _frame_alignments(sense: Dict[str, Any], kt: List[str], host: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for f in [str(p) for p in (sense.get("patterns") or [])] + [str(u) for u in (sense.get("units") or [])]:
        if not f:
            continue
        ft, allow = _toks_of(f), _slots_of(f)
        pos = _align_key(ft, kt)
        lead = ft[:pos - len(kt) + 1] if pos is not None else []
        tail = ft[pos + 1:] if pos is not None else []
        exact = pos is not None
        if pos is None and host in ft:
            h = ft.index(host)
            after_host = kt[kt.index(host) + 1:] if host in kt else []
            if ft[h + 1:h + 1 + len(after_host)] != after_host or (not after_host and ft[h + 1:]):
                lead, tail, exact = ft[:h], ft[h + 1:], True
        out.append({"frame": f, "lead": lead, "tail": tail, "allow": allow, "exact": exact})
    return out


def _span_breaks(wt: List[Any]) -> List[bool]:
    out = [True]
    for j in range(1, len(wt)):
        out.append(any(t.is_punct for t in wt[j - 1].doc[wt[j - 1].i + 1 : wt[j].i]))
    return out


def _own_windows(
    aligns: List[Dict[str, Any]],
    obs: List[str],
    start: int,
    end: int,
    kt: List[str],
    bnd: List[bool],
) -> List[Tuple[int, int, str]]:
    win: List[Tuple[int, int, str]] = []
    for a in aligns:
        n = 0
        while n < len(a["tail"]) and end + n < len(obs) and obs[end + n] == a["tail"][n] and not bnd[end + n]:
            n += 1
        if n:
            win.append((start, end + n, " ".join(kt + a["tail"][:n])))
        m = 0
        while (
            m < len(a["lead"])
            and start - m - 1 >= 0
            and obs[start - m - 1] == a["lead"][len(a["lead"]) - 1 - m]
            and not bnd[start - m]
        ):
            m += 1
        if m:
            win.append((start - m, end, " ".join(a["lead"][-m:] + kt)))
    return win


def _continuation(wt: List[Any], end: int, span_doc: Set[int], bnd: List[bool]):
    if end >= len(wt) or bnd[end]:
        return None
    t = wt[end]
    if t.dep_ in ("advcl", "mark", "cc", "appos", "vocative", "punct", "case"):
        return None
    if t.tag_ in ("TO", "MD") or t.dep_ in ("aux", "auxpass"):
        nxt = wt[end + 1] if end + 1 < len(wt) and not bnd[end + 1] else None
        if nxt is not None and nxt.head.i in span_doc and nxt.pos_ == "VERB":
            return t, ("to_vb" if t.tag_ == "TO" else "fin")
        if nxt is not None and nxt.pos_ in ("NOUN", "PRON", "PROPN"):
            return t, ("to_np" if t.tag_ == "TO" else "np")
        return None
    if t.head.i not in span_doc:
        return None
    return t, _oclass(t)


def _is_passive_complement(wt: List[Any], start: int, end: int, tok: Any, frame_words: Set[str]) -> bool:
    if tok.lower_ in frame_words:
        return False
    vbn = next((i for i in range(start, end) if wt[i].tag_ == "VBN"), None)
    return (
        vbn is not None
        and wt[end].head.i == wt[vbn].i
        and any(c.dep_ == "auxpass" for c in wt[vbn].children)
    )


def vet_sense_unit_frame(
    engine_cls: Any,
    key: str,
    wt: List[Any],
    start: int,
    host: str,
    sense_idx: int,
    by_key: Dict[str, List[Tuple[str, Optional[int], str, str]]],
) -> Tuple[List[str], List[str]]:
    """Compare PedLex sense-declared frames against the observed spaCy span.

    Returns `(hard_reasons, soft_reasons)`.
    """
    senses = _get_raw_senses(engine_cls, host)
    if not (isinstance(sense_idx, int) and 0 <= sense_idx < len(senses)):
        return [], []
    sense = senses[sense_idx]

    su_only, su_by_word = get_su_word_index(by_key)
    hard: List[str] = []
    soft: List[str] = []
    kt = key.split()
    end = start + len(kt)
    if end > len(wt):
        return [], []
    obs = [t.lower_ for t in wt]
    bnd = _span_breaks(wt)
    host_i = max(
        (i for i in range(start, end) if wt[i].lower_ == host or wt[i].lemma_.lower() == host),
        default=end - 1,
    )
    frs = [str(p) for p in (sense.get("patterns") or [])] + [str(u) for u in (sense.get("units") or [])]

    # S0: missing required host headword before preposition-initial fragment (e.g. 'of a shock' from 'something of a shock')
    if kt and kt[0] in _PREPS and host not in kt:
        host_low = host.lower()
        host_prefixed = any(
            _clean_frame(r[3]).startswith(f"{host_low} ")
            for r in su_only.get(key, [])
            if r[0] == host and r[1] == sense_idx
        )
        if host_prefixed and not (start > 0 and obs[start - 1] == host_low):
            hard.append(f"S0 missing required host headword {host!r} before preposition-initial fragment {key!r}")

    # S1: corroboration check (key in sense's own patterns/units/examples)
    corrob = any(key in f.lower() or f.lower() in key for f in frs if f) or any(
        key in str(e).lower() for e in (sense.get("examples") or [])
    )
    if not corrob:
        det_sib = [k for k in su_only if k.split() and k.split()[0] in _DET and " ".join(k.split()[1:]) == key]
        raw_det = any(
            (_clean_frame(r[3]).split()[:1] or [""])[0] in _DET
            for r in su_only.get(key, [])
            if r[0] == host and r[1] == sense_idx
        )
        if det_sib and raw_det and _count_only(sense):
            hard.append(f"S1 uncorroborated fragment; dictionary writes {det_sib[0]!r}")
        else:
            soft.append("S1 units-only fragment")

    # R2: observed continuation vs sense-declared frames
    span_doc = {t.i for t in wt[start:end]}
    aligns = _frame_alignments(sense, kt, host)
    frame_words = {w for f in frs for w in re.findall(r"[a-z]+", _stem_of(f).lower())}
    lits = {a["tail"][0] for a in aligns if a["tail"]}
    allow = set().union(*[a["allow"] for a in aligns]) if aligns else set()
    det_frame = any(any(t in _DET for t in a["lead"]) for a in aligns)
    det_corpus = start > 0 and obs[start - 1] in _DET
    claims = any(a["tail"] or a["allow"] for a in aligns) and not (
        det_frame
        and det_corpus
        and not any(a["tail"] and not any(t in _DET for t in a["lead"]) for a in aligns)
    )
    ext = _own_windows(aligns, obs, start, end, kt, bnd)
    cont = _continuation(wt, end, span_doc, bnd)
    if cont is not None:
        tok, oc = cont
        if any(a["tail"] and tok.lower_ == a["tail"][0] for a in aligns):
            pass
        elif oc in allow:
            pass
        elif oc == "prep" and _is_passive_complement(wt, start, end, tok, frame_words):
            hard.append(f"R2 passive complement {tok.lower_!r} undeclared in {host}#{sense_idx}")
        elif oc == "prep" and (lits & _PREPS):
            soft.append(f"R2 soft {tok.lower_!r}: sense attests {sorted(lits & _PREPS)}")
        elif claims:
            hard.append(f"R2 continuation {tok.lower_!r}({oc}) not admitted by {host}#{sense_idx}")
        else:
            soft.append(f"R2 soft {tok.lower_!r}({oc}), no declared frame claim")
    if ext:
        soft.append(f"E re-anchor: {sorted({w[2] for w in ext})}")

    # R3: competing registered sense_unit of same host realizing a strictly longer window
    if not ext:
        content = {w for w in kt if w not in _DET and w not in _PREPS} | {host}
        for w in {wt[i].lemma_.lower() for i in range(start, end)}:
            hit3 = None
            for k2 in su_by_word.get(w, ()):
                if k2 == key:
                    continue
                rival = next((r for r in su_only[k2] if (r[0], r[1]) != (host, sense_idx)), None)
                if rival is None:
                    continue
                k2t = k2.split()
                if host not in k2t:
                    continue
                if not (set(k2t) & content) or [t for t in k2t if t not in _DET] == kt:
                    continue
                for s0 in range(max(0, start - len(k2t) + 1), min(end, len(obs) - len(k2t) + 1)):
                    e0 = s0 + len(k2t)
                    if obs[s0:e0] != k2t or any(bnd[j] for j in range(s0 + 1, e0)):
                        continue
                    overlap = min(end, e0) - max(start, s0)
                    if overlap >= 1 and (s0, e0) != (start, end) and max(end, e0) - min(start, s0) > len(kt):
                        hit3 = (k2, rival)
                        break
                if hit3:
                    break
            if hit3:
                k2, rival = hit3
                hard.append(f"R3 longer registered frame {k2!r} ({rival[0]}#{rival[1]})")
                break

    # R1: bare singular countable head noun in NP argument position without determiner
    if _count_only(sense) and str(sense.get("pos") or "").lower() == "noun" and wt[host_i].pos_ == "NOUN":
        head_final = host_i == end - 1
        modifier_ok = all(
            wt[i].tag_ in ("JJ", "JJR", "JJS", "NN", "NNP", "NNS", "VBG", "VBN")
            for i in range(start, end)
            if i != host_i
        )
        arg_pos = wt[host_i].dep_ in ("nsubj", "nsubjpass", "dobj", "obj", "attr", "oprd", "pobj", "appos")
        singular = wt[host_i].tag_ in ("NN", "NNP")
        j = start - 1
        while j >= 0 and wt[j].tag_ in ("JJ", "JJR", "JJS", "NN", "NNP", "NNS", "VBG", "VBN"):
            j -= 1
        pre_det = j >= 0 and (wt[j].lower_ in _DET or wt[j].lower_ in _POSS)
        inside_det = any(t.lower_ in _DET or t.lower_ in _POSS for t in wt[start:end])
        if head_final and modifier_ok and arg_pos and singular and not inside_det and not pre_det:
            hard.append(f"R1 bare singular countable head without determiner [{sense.get('grammar')}]")

    return hard, soft
