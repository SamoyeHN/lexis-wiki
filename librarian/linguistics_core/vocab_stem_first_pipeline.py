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


def _lookup_entry_with_headword_fallback(w_low: str) -> Optional[Dict[str, Any]]:
    """Look up `w_low` in PedLex, falling back to stripping trailing placeholder tokens if needed."""
    entry = LE.get_ldoce_entry(w_low)
    if entry:
        return entry
    lem = (LE.lemma_of(w_low) or "").strip().lower()
    if lem:
        entry = LE.get_ldoce_entry(lem)
        if entry:
            return entry
    if " " in w_low:
        _STRIP_NOISE = {
            "sth", "sb", "something", "somebody", "to", "for", "of", "over",
            "with", "in", "on", "at", "from", "by", "as", "about", "that",
        }
        toks = w_low.split()
        while len(toks) > 1 and toks[-1] in _STRIP_NOISE:
            toks.pop()
        if len(toks) == 1 and toks[0]:
            head = toks[0]
            return LE.get_ldoce_entry(head) or LE.get_ldoce_entry((LE.lemma_of(head) or "").strip().lower())
    return None


def _extract_spacy_valency_signals(reference_example: str, target_word: str) -> Optional[Dict[str, Any]]:
    """Extract direct syntactic child signals around `target_word` using spaCy."""
    try:
        nlp = LE.get_spacy()
    except Exception:
        nlp = None
    if not nlp or not reference_example:
        return None
    try:
        doc = nlp(reference_example)
    except Exception:
        return None
    tw_toks = [t for t in (target_word or "").strip().lower().split() if t not in {"sth", "sb", "something", "somebody"}]
    base_head = tw_toks[0] if tw_toks else ""
    base_lem = (LE.lemma_of(base_head) or base_head).lower() if base_head else ""
    target_tok = None
    if base_head:
        for tok in doc:
            if tok.lemma_.lower() == base_lem or tok.text.lower() == base_head:
                target_tok = tok
                break
    if target_tok is None:
        return None

    children = list(target_tok.children)
    has_dobj = any(ch.dep_ in ("dobj", "obj") for ch in children)
    has_part_to_xcomp = any(
        ch.dep_ in ("xcomp", "ccomp", "advcl")
        and any(gc.dep_ == "aux" and gc.tag_ == "TO" and gc.text.lower() == "to" for gc in ch.children)
        for ch in children
    )
    if not has_dobj:
        has_dobj = any(
            ch.dep_ == "ccomp"
            and any(gc.dep_ == "aux" and gc.tag_ == "TO" for gc in ch.children)
            and any(gc.dep_ in ("nsubj", "nsubjpass") for gc in ch.children)
            for ch in children
        )
    has_ing_xcomp = any(
        ch.dep_ == "xcomp" and (ch.tag_ == "VBG" or ch.text.lower().endswith("ing"))
        for ch in children
    ) or any(
        ch.dep_ == "prep"
        and any(gc.dep_ == "pcomp" and gc.tag_ == "VBG" for gc in ch.children)
        for ch in children
    )
    has_adj_comp = any(ch.dep_ in ("acomp", "ccomp", "oprd") and ch.pos_ == "ADJ" for ch in children)
    has_ccomp_that = any(
        ch.dep_ == "ccomp" and any(gc.text.lower() == "that" for gc in ch.children)
        for ch in children
    )
    _WH_WORDS = {"who", "what", "where", "when", "why", "how", "whether", "if"}
    has_wh_comp = any(
        ch.dep_ in ("ccomp", "xcomp")
        and any(gc.text.lower() in _WH_WORDS for gc in ch.children)
        for ch in children
    )
    prep_words = {ch.text.lower() for ch in children if ch.dep_ in ("prep", "agent")}
    if target_tok.dep_ in ("pobj", "pcomp") and target_tok.head.dep_ in ("prep", "agent"):
        prep_words.add(target_tok.head.text.lower())
    for ch in children:
        if ch.dep_ in ("dobj", "obj", "xcomp", "attr", "nsubj"):
            for gc in ch.children:
                if gc.dep_ == "prep":
                    prep_words.add(gc.text.lower())
    has_passive = any(ch.dep_ == "auxpass" for ch in children)
    return {
        "has_dobj": has_dobj,
        "has_part_to_xcomp": has_part_to_xcomp,
        "has_ing_xcomp": has_ing_xcomp,
        "has_adj_comp": has_adj_comp,
        "has_ccomp_that": has_ccomp_that,
        "has_wh_comp": has_wh_comp,
        "prep_words": prep_words,
        "has_passive": has_passive,
        "has_it_expletive": any(t.text.lower() == "it" and t.dep_ in ("nsubj", "expl") for t in doc),
        "has_any_ing": any(t.tag_ == "VBG" for t in doc),
    }


def _pick_pattern_for_example(
    ranked_patterns: List[str],
    reference_example: str,
    target_word: str = "",
) -> List[str]:
    """Select the single pattern best aligned with `reference_example` (preserving rank on ties)."""
    if not ranked_patterns:
        return []
    ex_low = (reference_example or "").strip().lower()
    if not ex_low:
        return ranked_patterns[:1]

    sig = _extract_spacy_valency_signals(reference_example, target_word)
    _PREPS = {"to", "over", "for", "with", "of", "in", "on", "at", "from", "by", "as", "against", "into"}
    if sig is not None:
        best_pat = ranked_patterns[0]
        best_score = -999
        for pat in ranked_patterns:
            pl = pat.lower()
            score = 0
            has_to_do = bool(re.search(r"\bto do\b", pl))
            has_doing = bool(re.search(r"\bdoing\b", pl))
            has_adj = "+ adj" in pl
            has_that = "that" in pl
            has_wh = any(k in pl for k in ("who,", "what,", "where,", "when,", "why,", "how,", "whether"))
            # `prefer somebody/something to do something` vs `prefer to do something`
            has_obj_before_to_do = bool(re.search(r"\b(?:somebody|something)\s+to do\b", pl))

            if has_to_do:
                score += 4 if sig["has_part_to_xcomp"] else -4
                if has_obj_before_to_do:
                    score += 3 if (sig["has_dobj"] and sig["has_part_to_xcomp"]) else -3
                elif sig["has_dobj"] and sig["has_part_to_xcomp"]:
                    score -= 2
            if has_doing:
                score += 4 if (sig["has_ing_xcomp"] or (sig["has_any_ing"] and not sig["has_dobj"])) else -3
            if has_adj:
                score += 4 if sig["has_adj_comp"] else -3
            if has_that:
                score += 4 if sig["has_ccomp_that"] else -3
            if has_wh:
                score += 5 if sig["has_wh_comp"] else -3
            if pl.startswith("it is "):
                score += 2 if sig["has_it_expletive"] else -3
            elif pl.startswith("be ") and not sig["has_passive"]:
                score -= 3

            pat_toks = re.findall(r"[a-z]+", pl)
            pat_preps = {t for t in pat_toks if t in _PREPS and not (has_to_do and t == "to")}
            for pr in pat_preps:
                score += 3 if pr in sig["prep_words"] else -2
            if not has_to_do and not has_doing and not has_adj and not has_that:
                if re.search(r"\b(?:somebody|something)\b", pl) and sig["has_dobj"]:
                    score += 2
            if score > best_score:
                best_score = score
                best_pat = pat
        return [best_pat]

    _GENERIC_TOKENS = {
        "somebody", "something", "somebody's", "something's", "somebody’s", "something’s",
        "sb", "sth", "oneself", "do", "etc", "etc…", "a", "an", "the", "one",
    }
    best_pat = ranked_patterns[0]
    best_score = -999
    has_ing = bool(re.search(r"\b(?!(?:something|anything|nothing|everything|during|morning|evening)\b)[a-z]{2,}ing\b", ex_low))
    has_passive_be = bool(re.search(r"\b(?:is|are|was|were|be|been|being)\b", ex_low))
    for pat in ranked_patterns:
        pl = pat.lower()
        score = 0
        if "doing" in pl:
            score += 2 if has_ing else -2
        if "to do" in pl and re.search(r"\bto\s+[a-z]{2,}\b", ex_low):
            score += 1
        if pl.startswith(("it is ", "be ")) and not has_passive_be:
            score -= 2
        for tok in re.findall(r"[a-z]+", pl):
            if tok in _GENERIC_TOKENS or tok == "doing":
                continue
            if re.search(rf"\b{re.escape(tok)}\b", ex_low):
                score += 1
        if score > best_score:
            best_score = score
            best_pat = pat
    return [best_pat]


def _extract_grammar_tag(
    word: str,
    pos: str,
    definition: str,
    *,
    reference_example: str = "",
    limit: int = 3,
) -> str:
    """Pull concise OALD grammar & highest-value valency pattern tags from `pedlex.db`."""
    w_low = (word or "").strip().lower()
    p_low = (pos or "").strip().lower()
    d_low = (definition or "").strip().lower()
    try:
        entry = _lookup_entry_with_headword_fallback(w_low)
        if not entry:
            return ""
        senses = [s for s in (entry.get("senses") or []) if isinstance(s, dict)]
        if "phrasal" in p_low:
            pos_senses = [
                s for s in senses
                if "verb" in str(s.get("pos") or entry.get("pos") or "").lower()
                or "phrasal" in str(s.get("pos") or entry.get("pos") or "").lower()
            ]
            if not pos_senses:
                return ""
        else:
            pos_senses = [
                s for s in senses
                if not p_low or p_low[:3] in str(s.get("pos") or entry.get("pos") or "").lower()
            ] or senses
        # Prevent space-separated phrasal verbs ("make up") from matching hyphenated noun entries ("make-up").
        if " " in w_low and "-" not in w_low:
            entry_hw = str(entry.get("headword") or "").strip().lower()
            if "-" in entry_hw:
                return ""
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
        raw_pats = list(chosen.get("patterns") or [])
        if limit == 1 and reference_example:
            ranked = _rank_valency_patterns(raw_pats, limit=max(len(raw_pats), 1))
            pats = _pick_pattern_for_example(ranked, reference_example, target_word=w_low)
        else:
            pats = _rank_valency_patterns(raw_pats, limit=limit)
        return " | ".join(x for x in [gram, "; ".join(pats)] if x)
    except Exception:
        return ""


def _extract_usage_contrast(
    word: str,
    pos: str,
    reference_example: str = "",
    categories: Tuple[str, ...] = ("valency_prep", "object_perspective"),
) -> str:
    """Fetch a concise 1-line usage contrast from `pedlex_usage_contrasts` when available."""
    w_low = (word or "").strip().lower()
    p_low = (pos or "").strip().lower()
    if not w_low:
        return ""
    pos_map = {"adj": "adjective", "adv": "adverb", "v": "verb", "n": "noun", "prep": "preposition"}
    norm_pos = pos_map.get(p_low, p_low)
    try:
        if not LE._ensure_ldoce_conn() or not LE._ldoce_table_exists("pedlex_usage_contrasts"):
            return ""
        conn = LE._ldoce_conn
        if conn is None:
            return ""
        q_words = [w_low]
        if " " in w_low:
            head = w_low.split()[0]
            if head and head not in q_words:
                q_words.append(head)
        lem = (LE.lemma_of(q_words[0]) or "").strip().lower()
        if lem and lem not in q_words:
            q_words.append(lem)

        placeholders = ",".join("?" for _ in categories)
        rows: List[Tuple[str, str, str]] = []
        for qw in q_words:
            if norm_pos and norm_pos not in ("collocation", "phrasal verb", "idiom", "phrase"):
                rows = conn.execute(
                    f"SELECT pos, category, usage_contrast FROM pedlex_usage_contrasts "
                    f"WHERE word = ? AND pos = ? AND category IN ({placeholders})",
                    (qw, norm_pos, *categories),
                ).fetchall()
            if not rows:
                rows = conn.execute(
                    f"SELECT pos, category, usage_contrast FROM pedlex_usage_contrasts "
                    f"WHERE word = ? AND category IN ({placeholders})",
                    (qw, *categories),
                ).fetchall()
            if rows:
                break
        if not rows:
            return ""
        if len(rows) == 1:
            return str(rows[0][2] or "").strip()

        ex_toks = set(re.findall(r"[a-z]+", (reference_example or "").lower()))
        best_uc = str(rows[0][2] or "").strip()
        best_score = -1
        for _, cat, uc in rows:
            uc_s = str(uc or "").strip()
            uc_toks = set(re.findall(r"[a-z]+", uc_s.lower()))
            score = len(ex_toks & uc_toks) * 2 + (1 if cat == "valency_prep" else 0)
            if score > best_score:
                best_score = score
                best_uc = uc_s
        return best_uc
    except Exception:
        return ""


_VALENCY_PAIR_PREPS: Set[str] = {
    "of", "with", "to", "for", "from", "on", "in", "at", "about", "into", "against", "as", "upon",
}


def _is_valency_prep_pair(target_a: str, target_b: str, cand: str) -> bool:
    """True when `cand` differs from `target_a`/`target_b` solely by adding or dropping one trailing preposition."""
    c_toks = (cand or "").strip().lower().split()
    if not c_toks or len(c_toks) > 2:
        return False
    for tgt in (target_a, target_b):
        t_toks = (tgt or "").strip().lower().split()
        if not t_toks or t_toks == c_toks:
            continue
        # Single-word target -> `<verb> <prep>` (e.g. `contact` -> `contact with`, `obey` -> `obey to`)
        if len(t_toks) == 1 and len(c_toks) == 2 and c_toks[0] == t_toks[0] and c_toks[1] in _VALENCY_PAIR_PREPS:
            return True
        # Two-word `<verb> <prep>` target -> `<verb>` (e.g. `approve of` -> `approve`)
        if len(t_toks) == 2 and len(c_toks) == 1 and t_toks[0] == c_toks[0] and t_toks[1] in _VALENCY_PAIR_PREPS:
            return True
    return False


def _has_valency_prep_contrast(word: str, pos: str = "", reference_example: str = "") -> bool:
    """True when `word` has a verified `valency_prep` row in `pedlex_usage_contrasts`."""
    return bool(
        _extract_usage_contrast(
            word, pos, reference_example=reference_example, categories=("valency_prep",)
        )
    )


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
    allow_valency_pair: bool = False,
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
        is_vp_pair = bool(allow_valency_pair and _is_valency_prep_pair(target_word, surface_form, w))
        if allow_two_word_prep or is_vp_pair:
            if len(w.split()) > 2 or not re.fullmatch(r"[A-Za-z-]+(?:\s+[A-Za-z-]+)?", w):
                return None
        else:
            if " " in w or not re.fullmatch(r"[A-Za-z-]+", w):
                return None
        wl = w.lower()
        if wl in seen or wl in avoid_low:
            return None
        seen.add(wl)
        if is_vp_pair:
            if re.search(rf"\b{re.escape(wl)}\b", stem_no_blank):
                gates["leak_rejected"] += 1
                return None
            return (w, True)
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
    allow_valency_pair: bool = False,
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

    def _same_token_form(a: str, b: str) -> bool:
        if a == b or LE.are_same_word_family(a, b):
            return True
        return b in LE.inflected_forms(a) or a in LE.inflected_forms(b)

    def _violates_target_overlap(cand_low: str) -> bool:
        """Block bidirectional word-boundary substring containment, single-word headword-family overlap,
        and same-length inflected/word-family variants of the target phrase (e.g. 'took advantage of' vs 'take advantage of')."""
        cand_toks = cand_low.split()
        for tgt in (t_low, sf_low):
            if not tgt:
                continue
            if re.search(rf"\b{re.escape(tgt)}\b", cand_low) or re.search(rf"\b{re.escape(cand_low)}\b", tgt):
                return True
            tgt_toks = tgt.split()
            if len(cand_toks) == len(tgt_toks) and len(cand_toks) >= 2:
                if all(_same_token_form(a, b) for a, b in zip(cand_toks, tgt_toks)):
                    return True
            if " " not in cand_low:
                for tok in tgt_toks:
                    if len(tok) >= 3 and LE.are_same_word_family(tok, cand_low):
                        return True
        return False

    _LEADING_MODAL_NEG = {
        "not", "never", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    }

    def _check_cand(d_item: Any) -> Optional[str]:
        w = str(d_item.get("word") if isinstance(d_item, dict) else d_item).strip()
        if not w:
            return None
        is_vp_pair = bool(allow_valency_pair and _is_valency_prep_pair(target_word, surface_form, w))
        toks = w.split()
        if is_vp_pair or (allow_valency_pair and len(toks) == 1):
            if not re.fullmatch(r"[A-Za-z-]+", w):
                gates["shape_rejected"] += 1
                return None
        else:
            if len(toks) < 2 or len(toks) > 5 or not re.fullmatch(r"[A-Za-z][A-Za-z'\- ]*", w):
                gates["shape_rejected"] += 1
                return None
            if toks[0].lower() in _LEADING_MODAL_NEG and not t_low.startswith(toks[0].lower() + " "):
                gates["shape_rejected"] += 1
                return None
        wl = w.lower()
        if wl in seen:
            return None
        if wl in avoid_low:
            gates["avoid_rejected"] += 1
            return None
        seen.add(wl)
        if not is_vp_pair and _violates_target_overlap(wl):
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
        if _violates_target_overlap(fb_low):
            gates["substring_rejected"] += 1
            continue
        if re.search(rf"\b{re.escape(fb_low)}\b", stem_no_blank):
            gates["leak_rejected"] += 1
            continue
        if _in_frame_prep_synonym_group(target_word, fb_s) or _in_frame_prep_synonym_group(surface_form, fb_s):
            gates["syn_group_rejected"] += 1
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
        card["grammar_tag"] = (
            _extract_grammar_tag(bw, pos, defn, reference_example=card["reference_example"], limit=1)
            or _extract_grammar_tag(tw, pos, defn, reference_example=card["reference_example"], limit=1)
        )
        card["usage_contrast"] = (
            _extract_usage_contrast(bw, pos, reference_example=card["reference_example"])
            or _extract_usage_contrast(tw, pos, reference_example=card["reference_example"])
        )
        card["_has_valency_prep"] = bool(
            _has_valency_prep_contrast(bw, pos, reference_example=card["reference_example"])
            or _has_valency_prep_contrast(tw, pos, reference_example=card["reference_example"])
        )
        if is_phrase:
            phrase_cards.append(card)
        else:
            single_cards.append(card)
        all_cards.append(card)

    # Round 1: Write natural stems + abstract example-free distractor_plan (single words & phrases)
    r1_items_in: List[Dict[str, Any]] = []
    for c in all_cards:
        r1_tw = c["base_headword"] or c["target_word"]
        r1_entry: Dict[str, Any] = {
            "id": c["id"],
            "mode": "phrase_plan" if c["is_phrase"] else "single_word_plan",
            "target_word": r1_tw,
            "pos": c["pos"],
            "definition": c["definition"],
        }
        if (not c["is_phrase"]) or c["grammar_tag"]:
            r1_entry["grammar_tag"] = c["grammar_tag"]
        r1_entry["reference_example"] = c["reference_example"]
        if c.get("usage_contrast"):
            r1_entry["usage_contrast"] = c["usage_contrast"]
        r1_items_in.append(r1_entry)

    sys_r1 = (
        f"You are an expert ESL Assessment Architect crafting natural CEFR {cefr} "
        "vocabulary fill-in-the-blank stems and abstract distractor exclusion plans. "
        "Ground every stem in standard learner-dictionary usage boundaries and attested "
        "L2 learner errors, avoiding prescriptivist or disputed traps."
    )
    user_r1 = (
        f"Process ALL {len(r1_items_in)} items below:\n\n"
        "1. Stem (`question` & `surface_form`):\n"
        f"   - Write ONE natural, original CEFR {cefr} sentence `question` testing standard learner-dictionary usage of `target_word`, with clear contextual clues pointing uniquely to `surface_form` and EXACTLY ONE literal blank `____` (never write two blanks) in place of `surface_form` (exact inflected form of `target_word`; never leak `target_word` or `surface_form` in `question`).\n"
        "   - `reference_example` is for sense/grammar reference only; never copy 4+ consecutive words from it.\n"
        "   - If `usage_contrast` is provided, anchor `question` cleanly to avoid the competing frame or object trap.\n\n"
        "2. Distractor Plan (`distractor_plan` — 3 distinct, abstract angles):\n"
        "   - Describe each `angle` abstractly without naming any concrete candidate word or phrase.\n"
        "   - Allowed `role` values:\n"
        "     * `opposite`: clear semantic/polarity opposite.\n"
        "     * `orthogonal`: plausible same-domain peer with a clearly different meaning (making `question` factually false or unidiomatic).\n"
        "     * `valency_trap` (optional — ONLY when the words outside `____` require a specific preposition, `to do`, or `doing`): a word/phrase that clashes grammatically with that external structure.\n\n"
        "3. `avoid_synonyms`:\n"
        "   - List 3–6 same-form near-synonyms that could fit `question` and must NOT be used (single words for `single_word_plan`/`split_slot`; multi-word phrases for `whole_phrase`).\n\n"
        "Mode-specific rules:\n"
        "- `single_word_plan`: respect `grammar_tag`; for nouns, match countability/number (never plan countability-clash angles).\n"
        "- `phrase_plan`: choose `test_mode` = `whole_phrase` (blank the full inflected phrase, e.g. `carried out`, `at ease`, and target complete, self-contained, established English phrases/idioms in `distractor_plan`) OR `split_slot` (only when testing a single particle/collocator like `for` in `stands ____` or `terms` in `in ____ of` is cleaner and less ambiguous; set `surface_form` to that single word and keep the rest in `question`).\n\n"
        f"ITEMS:\n{json.dumps(r1_items_in, ensure_ascii=False, indent=2)}\n\n"
        'Return ONLY valid JSON: {"items": [{"id": 1, "test_mode": "whole_phrase|split_slot", "question": "...", "surface_form": "...", '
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
            }
            if not c["is_phrase"]:
                entry_r2["grammar_tag"] = c["grammar_tag"]
            if c.get("_has_valency_prep"):
                entry_r2["valency_pair"] = True
            entry_r2["question"] = stem_r1
            entry_r2["distractor_plan"] = r1.get("distractor_plan") or []
            entry_r2["avoid_synonyms"] = r1.get("avoid_synonyms") or []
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
            "- `is_phrase: true` (phrases/idioms): output complete, self-contained, established phrases/idioms (2–5 words) matching the grammatical role of `answer`. "
            "Prefer a fixed-frame single-slot swap (keep the shared frame identical and swap one key word/particle/preposition, e.g. `gave rise to / gave way to / gave in to`, `in terms of / in light of / in spite of`; for metaphorical verb+noun idioms, swap the noun rather than the verb to avoid synonym double-keys). "
            "If swapping inside the same frame would create a near-synonym double-key or unnatural phrase, use distinct, established whole phrases of matching grammatical role.\n"
            "- `valency_pair: true` (optional whitelist): you MAY include one bare-vs-preposition contrast pair (e.g. `approve` vs `approve of`, `contact` vs `contact with`, `obey` vs `obey to`) when unambiguous in context; keep options morphologically balanced (e.g. 2 single words : 2 two-word phrases).\n\n"
            f"ITEMS:\n{json.dumps(r2_in, ensure_ascii=False, indent=2)}\n\n"
            'Return ONLY valid JSON: {"items": [{"id": 1, "distractors": [{"angle": "...", "word": "..."}]}]}'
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
            logger.warning(f"Stem-First item #{c['id']} ('{c['target_word']}') invalid blank count ({stem.count('____')}); skipping item.")
            continue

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
                allow_valency_pair=bool(c.get("_has_valency_prep")),
            )
            if len(distractors) < 3:
                logger.warning(f"Stem-First phrase item #{c['id']} ('{c['target_word']}') yielded <3 distractors; skipping item.")
                continue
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
                allow_valency_pair=bool(c.get("_has_valency_prep")),
            )
            if len(distractors) < 3:
                logger.warning(f"Stem-First item #{c['id']} ('{c['target_word']}') yielded <3 distractors; skipping item.")
                continue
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
