"""Stem-First + Abstract Distractor-Plan v2 pipeline for Vocabulary Quiz.

Unified 3-round execution for both single-word and multi-word phrase/idiom targets:
- Round 1 (`vocab_stem_and_plan`): given target + pos (+ grammar_tag for single words)
  + definition + 1 OALD reference example (NEVER the passage quote), craft a natural
  CEFR stem + 3 abstract, example-free exclusion angles (`opposite | orthogonal | valency_trap`)
  + `avoid_synonyms`. For multi-word phrases, each angle targets complete, self-contained,
  established English phrases/idioms.
- Round 2 (`vocab_plan_distractors`): given the finalized stem + plan, generate 2 candidates
  per angle, pass them through symbolic gates, and assemble 3 distractors round-robin
  (1 per angle bucket):
  - Single words: word family, leakage, `avoid_synonyms`, 1-hop synonym collision, CEFR
    compliance (allowing 1–2 word prepositions for preposition slots).
  - Multi-word phrases: 2–5 word shape, leakage, `avoid_synonyms`, target-substring
    containment, `_FRAME_PREP_SYNONYM_GROUPS`, inappropriateness, plus soft PedLex
    attestation prioritization inside each angle bucket (with upstream fallback backfill).
- Round 3 (`vocab_explanations`): generate concise 2-sentence contrastive explanations.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..linguistics import LinguisticEngine as LE

logger = logging.getLogger("librarian.linguistics.vocab_stem_first")

_VOWEL_INIT_RE = re.compile(r"^[aeiou]", re.IGNORECASE)
_CEFR_FLOOR: Dict[str, str] = {
    "A1": "A1",
    "A2": "A1",
    "B1": "A2",
    "B2": "B1",
    "C1": "B1",
    "C2": "B2",
}


def _extract_reference_examples(vocab_content: Any) -> Dict[str, str]:
    """Map lowercase headword -> OALD `Example Usage` (never `Quoted Sentence`)."""
    out: Dict[str, str] = {}
    if isinstance(vocab_content, list):
        for it in vocab_content:
            if not isinstance(it, dict):
                continue
            w = str(it.get("word") or it.get("headword") or "").strip().lower()
            ex = str(it.get("example_usage") or "").strip()
            if w and ex and w not in out:
                out[w] = ex
    elif isinstance(vocab_content, str) and vocab_content.strip():
        blocks = re.split(r"(?=^##\s+\[\[)", vocab_content, flags=re.MULTILINE)
        for blk in blocks:
            m_w = re.match(r"^##\s+\[\[([^\]]+)\]\]", blk.strip())
            if not m_w:
                continue
            w = m_w.group(1).strip().lower()
            m_ex = re.search(r"-\s*\*\*Example Usage\*\*:\s*([^\n]+)", blk)
            if m_ex:
                ex = m_ex.group(1).strip().strip('"“”')
                if w and ex and w not in out:
                    out[w] = ex
    return out


def _lookup_reference_example(
    word: str,
    ref_map: Dict[str, str],
    pos: str = "",
    definition: str = "",
) -> str:
    w_low = (word or "").strip().lower()
    if w_low in ref_map:
        return ref_map[w_low]
    lem = (LE.lemma_of(w_low) or "").strip().lower()
    if lem and lem in ref_map:
        return ref_map[lem]
    d_low = (definition or "").strip().lower()
    p_low = (pos or "").strip().lower()
    if not d_low:
        return ""
    try:
        entry = LE.get_ldoce_entry(w_low) or (LE.get_ldoce_entry(lem) if lem else None)
        if entry:
            senses = [s for s in (entry.get("senses") or []) if isinstance(s, dict)]
            pos_senses = [
                s for s in senses
                if not p_low or p_low[:3] in str(s.get("pos") or entry.get("pos") or "").lower()
            ] or senses
            for s in pos_senses:
                sd = str(s.get("definition") or "").strip().lower()
                if sd and (sd == d_low or sd[:40] in d_low or d_low[:40] in sd):
                    exs = s.get("examples") or []
                    if exs and str(exs[0]).strip():
                        return str(exs[0]).strip()
    except Exception:
        pass
    return ""


_VALENCY_PREP_RE = re.compile(
    r"\b(?:of|with|from|to|into|about|for|on|in|at|against|as|out\s+of)\b",
    re.IGNORECASE,
)


def _rank_valency_patterns(pats: List[str], limit: int = 3) -> List[str]:
    """Select up to `limit` diverse, high-information valency patterns (doing/to do > that > prep > bare)."""
    cleaned = [str(p).strip() for p in pats if str(p).strip()]
    if not cleaned:
        return []
    non_stub = [p for p in cleaned if p.lower() != "+ speech"]
    pool = non_stub or cleaned

    def _tier(pat: str) -> int:
        pl = pat.lower()
        if "doing" in pl or "to do" in pl:
            return 0
        if "that" in pl or any(k in pl for k in ("whether", "how/", "how,", "what/")):
            return 1
        if _VALENCY_PREP_RE.search(pl):
            return 2
        return 3

    def _norm_key(pat: str) -> str:
        # Collapse possessive duplicates like "somebody's/something's doing" vs "somebody/something doing".
        return re.sub(r"'s\b", "", pat.lower()).strip()

    buckets: Dict[int, List[str]] = {0: [], 1: [], 2: [], 3: []}
    seen_keys: Set[str] = set()
    for p in pool:
        nk = _norm_key(p)
        if nk in seen_keys:
            continue
        seen_keys.add(nk)
        buckets[_tier(p)].append(p)

    picked: List[str] = []
    # Pass 1: pick 1 from each distinct tier (0 -> 1 -> 2 -> 3) for maximum syntactic diversity.
    for t in (0, 1, 2, 3):
        if buckets[t] and len(picked) < limit:
            picked.append(buckets[t].pop(0))
    # Pass 2: backfill remaining slots from highest tiers first.
    for t in (0, 1, 2, 3):
        while buckets[t] and len(picked) < limit:
            picked.append(buckets[t].pop(0))
    return picked


def _extract_grammar_tag(word: str, pos: str, definition: str) -> str:
    """Pull concise OALD grammar & highest-value valency pattern tags from `pedlex.db`."""
    w_low = (word or "").strip().lower()
    p_low = (pos or "").strip().lower()
    d_low = (definition or "").strip().lower()
    try:
        entry = LE.get_ldoce_entry(w_low)
        if not entry:
            lem = (LE.lemma_of(w_low) or "").strip().lower()
            entry = LE.get_ldoce_entry(lem) if lem else None
        if not entry:
            return ""
        senses = [s for s in (entry.get("senses") or []) if isinstance(s, dict)]
        pos_senses = [
            s for s in senses
            if not p_low or p_low[:3] in str(s.get("pos") or entry.get("pos") or "").lower()
        ] or senses
        chosen = None
        if d_low:
            for s in pos_senses:
                sd = str(s.get("definition") or "").strip().lower()
                if sd and (sd == d_low or sd[:40] in d_low or d_low[:40] in sd):
                    chosen = s
                    break
        if chosen is None and pos_senses:
            chosen = pos_senses[0]
        if not chosen:
            return ""
        gram = str(chosen.get("grammar") or "").strip()
        pats = _rank_valency_patterns(list(chosen.get("patterns") or []), limit=3)
        return " | ".join(x for x in [gram, "; ".join(pats)] if x)
    except Exception:
        return ""


def _synonym_collision(target_word: str, cand_word: str) -> bool:
    tw = target_word.strip().lower()
    cw = cand_word.strip().lower()
    tw_lem = (LE.lemma_of(tw) or tw).lower()
    cw_lem = (LE.lemma_of(cw) or cw).lower()
    try:
        if LE.are_oald_synonym_group_peers(tw_lem, cw_lem):
            return True
    except Exception:
        pass
    try:
        strict_syns = LE.get_strict_pedlex_and_oxford_synonyms(tw_lem)
        if isinstance(strict_syns, (set, list, tuple)):
            syn_low = {str(s).strip().lower() for s in strict_syns}
            if cw in syn_low or cw_lem in syn_low:
                return True
    except Exception:
        pass
    return False


def _is_participial_surface_form(surface_form: str) -> bool:
    """True when `surface_form` is an -ed/-ing/-en participle or attested as an adjective in PedLex."""
    sf = (surface_form or "").strip().lower()
    if not sf or " " in sf:
        return False
    if sf.endswith(("ed", "ing", "en")):
        return True
    try:
        entry = LE.get_ldoce_entry(sf)
        if entry:
            ep = str(entry.get("pos") or "").strip().lower()
            if "adjective" in ep or "adj" == ep:
                return True
            for s in (entry.get("senses") or []):
                if isinstance(s, dict) and "adjective" in str(s.get("pos") or "").lower():
                    return True
    except Exception:
        pass
    return False


def _matches_target_pos(cand_word: str, target_pos: str, surface_form: str = "") -> bool:
    """Return True when candidate word is attested under the target's open-class POS in PedLex.

    Only enforces `noun`, `verb`, `adjective`, and `adverb` (allowing intentional cross-POS
    traps on `preposition`/`conjunction` items). For participial verb surface forms (e.g.
    `absorbed`, `obliged`, `immersed`), allows both `verb` and `adjective` distractors.
    Fails open if the candidate has no PedLex entry.
    """
    p_low = (target_pos or "").strip().lower()
    if p_low in ("noun", "n"):
        allowed_canons: Set[str] = {"noun"}
    elif p_low in ("verb", "v"):
        allowed_canons = {"verb", "adjective"} if _is_participial_surface_form(surface_form) else {"verb"}
    elif p_low in ("adjective", "adj"):
        allowed_canons = {"adjective"}
    elif p_low in ("adverb", "adv"):
        allowed_canons = {"adverb"}
    else:
        return True

    wl = (cand_word or "").strip().lower()
    if not wl or " " in wl:
        return True
    attested_pos: Set[str] = set()
    try:
        lem = (LE.lemma_of(wl) or wl).strip().lower()
        forms: Set[str] = {wl}
        if lem:
            forms.add(lem)
        if hasattr(LE, "get_uk_spelling"):
            for f in list(forms):
                uk_f = (LE.get_uk_spelling(f) or "").strip().lower()
                if uk_f:
                    forms.add(uk_f)
        for form in forms:
            entry = LE.get_ldoce_entry(form)
            if not entry:
                continue
            ep = str(entry.get("pos") or "").strip().lower()
            if ep:
                attested_pos.add(ep)
            for s in (entry.get("senses") or []):
                if isinstance(s, dict):
                    sp = str(s.get("pos") or ep).strip().lower()
                    if sp:
                        attested_pos.add(sp)
    except Exception:
        return True
    if not attested_pos:
        return True
    return any(c in p for p in attested_pos for c in allowed_canons)


def _normalize_article_before_blank(stem: str, options: List[str]) -> str:
    if not re.search(r"\b(?:a|an)\s+____\b", stem, re.IGNORECASE):
        return stem
    has_v = any(bool(_VOWEL_INIT_RE.match(o.strip())) for o in options if o.strip())
    has_c = any(not bool(_VOWEL_INIT_RE.match(o.strip())) for o in options if o.strip())
    if has_v and has_c:
        return re.sub(r"\b(?:a|an)(\s+____)\b", r"a(n)\1", stem, flags=re.IGNORECASE)
    return stem


def assemble_round_robin_distractors(
    target_word: str,
    surface_form: str,
    pos: str,
    stem: str,
    raw_distractors: List[Any],
    avoid_synonyms: Set[str],
    cefr_level: str,
    fallback_options: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Filter Round 2 candidates via symbolic gates and select 3 distractors round-robin by angle."""
    cefr = (cefr_level or "B2").strip().upper()
    floor = _CEFR_FLOOR.get(cefr, "B1")
    stem_no_blank = stem.replace("____", " ").lower()
    allow_two_word_prep = (pos or "").strip().lower().startswith("prep")
    seen: Set[str] = {surface_form.strip().lower(), target_word.strip().lower()}
    avoid_low = {s.strip().lower() for s in avoid_synonyms if s and s.strip()}
    gates = {
        "syn_rejected": 0,
        "pos_rejected": 0,
        "cefr_rejected": 0,
        "leak_rejected": 0,
        "family_rejected": 0,
        "soft_backfill": 0,
        "fallback_backfill": 0,
    }

    def _check_cand(d_item: Any) -> Optional[Tuple[str, bool]]:
        w = str(d_item.get("word") if isinstance(d_item, dict) else d_item).strip()
        if not w:
            return None
        if allow_two_word_prep:
            if len(w.split()) > 2 or not re.fullmatch(r"[A-Za-z-]+(?:\s+[A-Za-z-]+)?", w):
                return None
        else:
            if " " in w or not re.fullmatch(r"[A-Za-z-]+", w):
                return None
        wl = w.lower()
        if wl in seen or wl in avoid_low:
            return None
        seen.add(wl)
        if LE.are_same_word_family(target_word, w) or LE.are_same_word_family(surface_form, w):
            gates["family_rejected"] += 1
            return None
        if hasattr(LE, "are_spelling_variants") and (
            LE.are_spelling_variants(target_word, w) or LE.are_spelling_variants(surface_form, w)
        ):
            gates["family_rejected"] += 1
            return None
        if re.search(rf"\b{re.escape(wl)}\b", stem_no_blank):
            gates["leak_rejected"] += 1
            return None
        if _synonym_collision(target_word, w):
            gates["syn_rejected"] += 1
            return None
        if " " not in w and not _matches_target_pos(w, pos, surface_form=surface_form):
            gates["pos_rejected"] += 1
            return None
        if " " not in w:
            try:
                ok_cefr = LE.is_cefr_compliant_distractor(w, cefr, min_cefr=floor)
            except Exception:
                ok_cefr = True
        else:
            ok_cefr = True
        if not ok_cefr:
            gates["cefr_rejected"] += 1
        return (w, ok_cefr)

    # Group into angle buckets so Plan 3 (`opposite`) is never dropped by linear truncation.
    buckets: List[List[Any]] = []
    bucket_keys: Dict[str, int] = {}
    for d_item in raw_distractors or []:
        a_key = str((d_item.get("angle") if isinstance(d_item, dict) else "") or "").strip().lower()
        if a_key and a_key in bucket_keys:
            buckets[bucket_keys[a_key]].append(d_item)
        elif a_key and len(buckets) < 3:
            bucket_keys[a_key] = len(buckets)
            buckets.append([d_item])
        else:
            buckets.append([d_item])

    strict_buckets: List[List[str]] = [[] for _ in buckets]
    soft_pool: List[str] = []
    for b_i, b_items in enumerate(buckets):
        for d_item in b_items:
            checked = _check_cand(d_item)
            if checked is None:
                continue
            cand_w, ok_cefr = checked
            if ok_cefr:
                strict_buckets[b_i].append(cand_w)
            else:
                soft_pool.append(cand_w)

    picked: List[str] = []
    # Pass 1: 1 strict candidate per angle bucket (round-robin)
    for sb in strict_buckets:
        if sb and len(picked) < 3:
            picked.append(sb.pop(0))
    # Pass 2: remaining strict candidates round-robin
    while len(picked) < 3 and any(strict_buckets):
        for sb in strict_buckets:
            if sb and len(picked) < 3:
                picked.append(sb.pop(0))
    # Pass 3: soft CEFR backfill
    for sw in soft_pool:
        if len(picked) >= 3:
            break
        picked.append(sw)
        gates["soft_backfill"] += 1
    # Pass 4: upstream symbolic fallback (zero placeholder leakage)
    for fb in (fallback_options or []):
        if len(picked) >= 3:
            break
        fb_s = str(fb or "").strip()
        if not fb_s:
            continue
        fb_low = fb_s.lower()
        if fb_low in seen:
            continue
        seen.add(fb_low)
        picked.append(fb_s)
        gates["fallback_backfill"] += 1

    return picked[:3], gates


def _in_frame_prep_synonym_group(a: str, b: str) -> bool:
    """True when two multi-word phrases belong to the same `_FRAME_PREP_SYNONYM_GROUPS` cluster."""
    al, bl = (a or "").strip().lower(), (b or "").strip().lower()
    if not al or not bl:
        return False
    for grp in getattr(LE, "_FRAME_PREP_SYNONYM_GROUPS", ()):
        if al in grp and bl in grp:
            return True
    return False


def _is_pedlex_attested_phrase(phrase: str) -> bool:
    """Check whether a multi-word phrase is attested in PedLex phrase index or LDOCE entry."""
    pl = (phrase or "").strip().lower()
    if not pl:
        return False
    idx = getattr(LE, "_PHRASE_INDEX_CACHE", None)
    if not idx:
        try:
            if hasattr(LE, "_get_phrase_index"):
                idx = LE._get_phrase_index() or {}
            elif hasattr(LE, "_load_phrase_index"):
                LE._load_phrase_index()
                idx = getattr(LE, "_PHRASE_INDEX_CACHE", None) or {}
        except Exception:
            idx = getattr(LE, "_PHRASE_INDEX_CACHE", None) or {}
    if idx and pl in idx:
        return True
    try:
        if LE.get_ldoce_entry(pl):
            return True
    except Exception:
        pass
    return False


def assemble_phrase_round_robin_distractors(
    target_word: str,
    surface_form: str,
    stem: str,
    raw_distractors: List[Any],
    avoid_synonyms: Set[str],
    fallback_options: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Filter Round 2 multi-word phrase candidates via hard gates, softly prioritize PedLex-attested
    candidates within each angle bucket, and select 3 distractors round-robin by angle.
    """
    t_low = (target_word or "").strip().lower()
    sf_low = (surface_form or "").strip().lower()
    stem_no_blank = (stem or "").replace("____", " ").lower()
    seen: Set[str] = {t_low, sf_low}
    avoid_low = {s.strip().lower() for s in avoid_synonyms if s and s.strip()}
    gates = {
        "shape_rejected": 0,
        "avoid_rejected": 0,
        "substring_rejected": 0,
        "syn_group_rejected": 0,
        "leak_rejected": 0,
        "inappropriate_rejected": 0,
        "fallback_backfill": 0,
    }

    def _check_cand(d_item: Any) -> Optional[str]:
        w = str(d_item.get("word") if isinstance(d_item, dict) else d_item).strip()
        if not w:
            return None
        toks = w.split()
        if len(toks) < 2 or len(toks) > 5 or not re.fullmatch(r"[A-Za-z][A-Za-z'\- ]*", w):
            gates["shape_rejected"] += 1
            return None
        wl = w.lower()
        if wl in seen:
            return None
        if wl in avoid_low:
            gates["avoid_rejected"] += 1
            return None
        seen.add(wl)
        if (t_low and re.search(rf"\b{re.escape(t_low)}\b", wl)) or (
            sf_low and re.search(rf"\b{re.escape(sf_low)}\b", wl)
        ):
            gates["substring_rejected"] += 1
            return None
        if _in_frame_prep_synonym_group(target_word, w) or _in_frame_prep_synonym_group(surface_form, w):
            gates["syn_group_rejected"] += 1
            return None
        if re.search(rf"\b{re.escape(wl)}\b", stem_no_blank):
            gates["leak_rejected"] += 1
            return None
        try:
            if LE.is_inappropriate_phrase(w):
                gates["inappropriate_rejected"] += 1
                return None
        except Exception:
            pass
        return w

    buckets: List[List[str]] = []
    bucket_keys: Dict[str, int] = {}
    for d_item in raw_distractors or []:
        a_key = str((d_item.get("angle") if isinstance(d_item, dict) else "") or "").strip().lower()
        cand = _check_cand(d_item)
        if not cand:
            continue
        if a_key and a_key in bucket_keys:
            buckets[bucket_keys[a_key]].append(cand)
        elif a_key and len(buckets) < 3:
            bucket_keys[a_key] = len(buckets)
            buckets.append([cand])
        else:
            if not buckets:
                buckets.append([])
            buckets[-1].append(cand)

    # Soft PedLex prioritization inside each angle bucket (stable sort preserves LLM rank within tier).
    prioritized_buckets: List[List[str]] = [
        sorted(b, key=lambda w: (0 if _is_pedlex_attested_phrase(w) else 1))
        for b in buckets
    ]

    picked: List[str] = []
    # Pass 1: 1 candidate per angle bucket (round-robin)
    for b in prioritized_buckets:
        if b and len(picked) < 3:
            picked.append(b.pop(0))
    # Pass 2: remaining candidates round-robin
    while len(picked) < 3 and any(prioritized_buckets):
        for b in prioritized_buckets:
            if b and len(picked) < 3:
                picked.append(b.pop(0))
    # Pass 3: upstream symbolic fallback (still honoring hard collision/appropriateness gates)
    for fb in (fallback_options or []):
        if len(picked) >= 3:
            break
        fb_s = str(fb or "").strip()
        if not fb_s:
            continue
        fb_low = fb_s.lower()
        if fb_low in seen or fb_low in avoid_low:
            continue
        if _in_frame_prep_synonym_group(target_word, fb_s) or _in_frame_prep_synonym_group(surface_form, fb_s):
            continue
        try:
            if LE.is_inappropriate_phrase(fb_s):
                continue
        except Exception:
            pass
        seen.add(fb_low)
        picked.append(fb_s)
        gates["fallback_backfill"] += 1

    return picked[:3], gates


def _invoke_json(client: Any, system: str, user: str, task_name: str) -> Dict[str, Any]:
    resp = client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        task_name=task_name,
        json_mode=True,
    )
    if isinstance(resp, str):
        resp = json.loads(resp)
    return resp if isinstance(resp, dict) else {}


def generate_stem_first_vocab_quiz(
    blueprint_specs: List[Dict[str, Any]],
    cefr_level: str = "B2",
    vocab_content: Any = "",
    llm_client: Any = None,
) -> Optional[Dict[str, Any]]:
    """Execute the 3-round Stem-First + Abstract Distractor-Plan v2 vocabulary quiz pipeline.

    Updates `blueprint_specs` options/target_word in-place on success so downstream hydration
    and L1/L2 audits remain aligned. Returns None to trigger fallback to legacy `vocabulary_quiz.md`.
    """
    if not blueprint_specs:
        return None

    client = llm_client
    if client is None:
        from librarian.llm import llm as _default_llm

        client = _default_llm

    cefr = (cefr_level or "B2").strip().upper()
    floor = _CEFR_FLOOR.get(cefr, "B1")
    band = f"{floor}-{cefr}"
    ref_map = _extract_reference_examples(vocab_content)

    single_cards: List[Dict[str, Any]] = []
    phrase_cards: List[Dict[str, Any]] = []
    all_cards: List[Dict[str, Any]] = []

    for idx, sp in enumerate(blueprint_specs, 1):
        tw = str(sp.get("target_word") or "").strip()
        bw = str(sp.get("base_headword") or tw).strip()
        pos = str(sp.get("part_of_speech") or "word").strip()
        defn = str(sp.get("definition") or "").strip()
        # Restore full multi-word expression if legacy half-slicing reduced it to a single token
        if " " not in tw and " " in bw:
            tw = bw
            m_mwe = re.search(r"\b(phrasal verb|idiom|collocation)\b", pos, re.IGNORECASE)
            pos = m_mwe.group(1).lower() if m_mwe else "collocation"
        is_phrase = (" " in tw) or (pos.lower() in ("phrasal verb", "idiom", "collocation"))
        card: Dict[str, Any] = {
            "id": idx,
            "spec_idx": idx - 1,
            "target_word": tw,
            "base_headword": bw,
            "pos": pos,
            "definition": defn,
            "is_phrase": is_phrase,
            "fallback_options": [
                o for o in (sp.get("options") or [])
                if str(o or "").strip().lower() not in (tw.lower(), bw.lower())
            ],
            "prescribed_options": list(sp.get("options") or []),
            "correct_answer_index": int(sp.get("correct_answer_index") or 0) % 4,
            "cloze_slot_frame": str(sp.get("cloze_slot_frame") or "... ____ ..."),
        }
        card["reference_example"] = (
            str(sp.get("authentic_example") or "").strip()
            or _lookup_reference_example(bw, ref_map, pos=pos, definition=defn)
            or _lookup_reference_example(tw, ref_map, pos=pos, definition=defn)
        )
        if is_phrase:
            phrase_cards.append(card)
        else:
            card["grammar_tag"] = _extract_grammar_tag(bw, pos, defn)
            single_cards.append(card)
        all_cards.append(card)

    # Round 1: Write natural stems + abstract example-free distractor_plan (single words & phrases)
    r1_items_in: List[Dict[str, Any]] = []
    for c in all_cards:
        r1_tw = c["base_headword"] or c["target_word"]
        if c["is_phrase"]:
            r1_items_in.append(
                {
                    "id": c["id"],
                    "mode": "phrase_plan",
                    "target_word": r1_tw,
                    "pos": c["pos"],
                    "definition": c["definition"],
                    "reference_example": c["reference_example"],
                }
            )
        else:
            r1_items_in.append(
                {
                    "id": c["id"],
                    "mode": "single_word_plan",
                    "target_word": r1_tw,
                    "pos": c["pos"],
                    "grammar_tag": c["grammar_tag"],
                    "definition": c["definition"],
                    "reference_example": c["reference_example"],
                }
            )

    sys_r1 = (
        f"You are an expert ESL Assessment Architect crafting natural CEFR {cefr} "
        "vocabulary fill-in-the-blank stems and abstract distractor exclusion plans."
    )
    user_r1 = (
        f"Process ALL {len(r1_items_in)} items below:\n\n"
        "1. Stem (`question` & `surface_form`):\n"
        f"   - Write ONE natural, original CEFR {cefr} sentence `question` with clear contextual clues pointing uniquely to `surface_form` and a literal `____` in place of `surface_form` (exact inflected form of `target_word`; never leak `target_word` or `surface_form` in `question`).\n"
        "   - `reference_example` is for sense/grammar reference only; never copy 4+ consecutive words from it.\n\n"
        "2. Distractor Plan (`distractor_plan` — 3 distinct, abstract angles):\n"
        "   - Describe each `angle` abstractly without naming any concrete candidate word or phrase.\n"
        "   - Allowed `role` values:\n"
        "     * `opposite`: clear semantic/polarity opposite.\n"
        "     * `orthogonal`: plausible same-domain peer with a clearly different meaning (making `question` factually false or unidiomatic).\n"
        "     * `valency_trap` (optional — ONLY when the words outside `____` require a specific preposition, `to do`, or `doing`): a word/phrase that clashes grammatically with that external structure.\n\n"
        "3. `avoid_synonyms`:\n"
        "   - List 3–6 near-synonyms (or synonymous phrases) that could fit `question` and must NOT be used.\n\n"
        "Mode-specific rules:\n"
        "- `single_word_plan`: respect `grammar_tag`; for nouns, match countability/number (never plan countability-clash angles).\n"
        "- `phrase_plan`: choose `test_mode` = `whole_phrase` (blank the full inflected phrase, e.g. `carried out`, `at ease`, and target complete, self-contained, established English phrases/idioms in `distractor_plan`) OR `split_slot` (only when testing a single particle/collocator like `for` in `stands ____` or `terms` in `in ____ of` is cleaner and less ambiguous; set `surface_form` to that single word and keep the rest in `question`).\n\n"
        f"ITEMS:\n{json.dumps(r1_items_in, ensure_ascii=False, indent=2)}\n\n"
        'Return ONLY valid JSON: {"items": [{"id": 1, "test_mode": "whole_phrase|split_slot", "surface_form": "...", "question": "...", '
        '"distractor_plan": [{"role": "opposite|orthogonal|valency_trap", "angle": "..."}], '
        '"avoid_synonyms": ["..."]}]}'
    )
    try:
        r1_resp = _invoke_json(client, sys_r1, user_r1, "vocab_stem_and_plan")
    except Exception as exc:
        logger.warning(f"Round 1 vocab_stem_and_plan failed (falling back to legacy): {exc}")
        return None

    r1_by_id = {
        int(it["id"]): it
        for it in (r1_resp.get("items") or [])
        if isinstance(it, dict) and isinstance(it.get("id"), int)
    }
    if len(r1_by_id) < len(all_cards):
        logger.warning(
            f"Round 1 vocab_stem_and_plan incomplete ({len(r1_by_id)}/{len(all_cards)}); falling back to legacy."
        )
        return None

    def _resolve_split_slot_pos(sf_word: str, stem_text: str) -> str:
        sf_low = (sf_word or "").strip().lower()
        if LE.is_function_word(sf_low):
            return "preposition"
        try:
            res_p = LE.resolve_item_pos(sf_low, stem_text)
            if res_p in ("verb", "noun", "adjective", "adj", "adverb", "adv"):
                return "adjective" if res_p == "adj" else ("adverb" if res_p == "adv" else res_p)
        except Exception:
            pass
        return "word"

    # Round 2: Execute abstract distractor_plan on FULL stems (both single words and phrases)
    d_by_id: Dict[int, List[Any]] = {}
    if all_cards:
        r2_in: List[Dict[str, Any]] = []
        for c in all_cards:
            r1 = r1_by_id.get(c["id"], {})
            sf_r1 = str(r1.get("surface_form") or c["target_word"]).strip()
            stem_r1 = str(r1.get("question") or "").strip()
            is_split = bool(c["is_phrase"] and (" " not in sf_r1))
            r2_is_phrase = bool(c["is_phrase"] and not is_split)
            r2_pos = _resolve_split_slot_pos(sf_r1, stem_r1) if is_split else c["pos"]
            c["_resolved_is_phrase"] = r2_is_phrase
            c["_resolved_pos"] = r2_pos
            entry_r2: Dict[str, Any] = {
                "id": c["id"],
                "is_phrase": r2_is_phrase,
                "answer": sf_r1,
                "pos": r2_pos,
                "definition": c["definition"],
                "question": stem_r1,
                "distractor_plan": r1.get("distractor_plan") or [],
                "avoid_synonyms": r1.get("avoid_synonyms") or [],
            }
            if not c["is_phrase"]:
                entry_r2["grammar_tag"] = c["grammar_tag"]
            r2_in.append(entry_r2)
        sys_r2 = (
            f"You are an expert ESL Psychometrician executing an explicit distractor plan. "
            f"Output English distractors strictly in CEFR {band} for single words, "
            "and complete, self-contained, established English multi-word phrases/idioms for phrase items."
        )
        user_r2 = (
            "For each item, follow `distractor_plan` to output 6 ranked English distractors (2 per angle), matching the exact tense/inflection of `answer`.\n"
            "Strictly forbid any item in `avoid_synonyms`, any synonym/near-synonym that fits `question`, or any British/American variant of `answer`.\n\n"
            f"- `is_phrase: false` (single words, CEFR {band}): match `pos`, `grammar_tag`, and noun countability. Output single words only (1–2 word prepositions allowed for `preposition` items).\n"
            "- `is_phrase: true` (phrases/idioms): output complete, self-contained, established phrases/idioms (2–5 words) matching the grammatical role of `answer`, without forcing literal word-for-word templates.\n\n"
            f"ITEMS:\n{json.dumps(r2_in, ensure_ascii=False, indent=2)}\n\n"
            'Return ONLY valid JSON: {"items": [{"id": 1, "distractors": [{"word": "...", "angle": "..."}]}]}'
        )
        try:
            r2_resp = _invoke_json(client, sys_r2, user_r2, "vocab_plan_distractors")
            d_by_id = {
                int(it["id"]): (it.get("distractors") or [])
                for it in (r2_resp.get("items") or [])
                if isinstance(it, dict) and isinstance(it.get("id"), int)
            }
        except Exception as exc:
            logger.warning(f"Round 2 vocab_plan_distractors failed (using upstream symbolic fallbacks): {exc}")
            d_by_id = {}

    # Assemble options + run symbolic gates
    assembled: List[Dict[str, Any]] = []
    for c in all_cards:
        r1 = r1_by_id.get(c["id"], {})
        sf = str(r1.get("surface_form") or c["target_word"]).strip()
        stem = str(r1.get("question") or "").strip()
        if "____" not in stem:
            for form in (sf, c["target_word"]):
                if form and len(re.findall(rf"\b{re.escape(form)}\b", stem, re.IGNORECASE)) == 1:
                    stem = re.sub(rf"\b{re.escape(form)}\b", "____", stem, count=1, flags=re.IGNORECASE)
                    break
        if not stem or stem.count("____") != 1:
            logger.warning(f"Stem-First item #{c['id']} ('{c['target_word']}') invalid blank count; falling back to legacy.")
            return None

        ans_idx = c["correct_answer_index"]
        avoid_set = {
            str(s).strip().lower()
            for s in (r1.get("avoid_synonyms") or [])
            if str(s or "").strip()
        }
        if c.get("_resolved_is_phrase", c["is_phrase"]):
            distractors, _ = assemble_phrase_round_robin_distractors(
                target_word=c["target_word"],
                surface_form=sf,
                stem=stem,
                raw_distractors=d_by_id.get(c["id"], []),
                avoid_synonyms=avoid_set,
                fallback_options=c["fallback_options"],
            )
            if len(distractors) < 3:
                logger.warning(f"Stem-First phrase item #{c['id']} ('{c['target_word']}') yielded <3 distractors; falling back to legacy.")
                return None
            opts = list(distractors[:3])
            opts.insert(ans_idx, sf)
            stem = _normalize_article_before_blank(stem, opts)
        else:
            eff_tw = sf if c["is_phrase"] else c["target_word"]
            eff_pos = c.get("_resolved_pos") or c["pos"]
            eff_fb = (
                [fb for fb in c["fallback_options"] if " " not in str(fb or "").strip()]
                if c["is_phrase"]
                else c["fallback_options"]
            )
            distractors, _ = assemble_round_robin_distractors(
                target_word=eff_tw,
                surface_form=sf,
                pos=eff_pos,
                stem=stem,
                raw_distractors=d_by_id.get(c["id"], []),
                avoid_synonyms=avoid_set,
                cefr_level=cefr,
                fallback_options=eff_fb,
            )
            if len(distractors) < 3:
                logger.warning(f"Stem-First item #{c['id']} ('{c['target_word']}') yielded <3 distractors; falling back to legacy.")
                return None
            opts = list(distractors[:3])
            opts.insert(ans_idx, sf)
            stem = _normalize_article_before_blank(stem, opts)

        assembled.append(
            {
                "id": c["id"],
                "spec_idx": c["spec_idx"],
                "target_word": sf,
                "question": stem,
                "options": opts,
                "correct_answer_index": ans_idx,
                "definition": c["definition"],
            }
        )

    # Round 3: Concise contrastive explanations
    sys_r3 = (
        "You are an expert ESL instructor writing concise, authoritative answer explanations "
        "for finalized multiple-choice vocabulary questions."
    )
    user_r3 = (
        "For each item, write a 2-sentence `explanation` stating why `options[correct_answer_index]` fits "
        "the context and briefly contrasting why each of the other 3 options fails.\n\n"
        f"ITEMS:\n{json.dumps(assembled, ensure_ascii=False, indent=2)}\n\n"
        'Return ONLY valid JSON: {"items": [{"id": 1, "explanation": "..."}]}'
    )
    try:
        r3_resp = _invoke_json(client, sys_r3, user_r3, "vocab_explanations")
        exp_by_id = {
            int(it["id"]): str(it.get("explanation") or "").strip()
            for it in (r3_resp.get("items") or [])
            if isinstance(it, dict) and isinstance(it.get("id"), int)
        }
    except Exception as exc:
        logger.warning(f"Round 3 vocab_explanations failed (using minimal default): {exc}")
        exp_by_id = {}

    questions: List[Dict[str, Any]] = []
    for a in assembled:
        sp = blueprint_specs[a["spec_idx"]]
        sp["target_word"] = a["target_word"]
        sp["options"] = list(a["options"])
        sp["correct_answer_index"] = a["correct_answer_index"]
        questions.append(
            {
                "target_word": a["target_word"],
                "question": a["question"],
                "options": a["options"],
                "correct_answer_index": a["correct_answer_index"],
                "definition": a["definition"],
                "explanation": exp_by_id.get(a["id"], "Matches the sentence context and target definition."),
            }
        )

    return {
        "title": f"CEFR {cefr} Vocabulary Assessment",
        "questions": questions,
    }
