"""Unified single-source-of-truth valency profile and projection views."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, Optional, Set

STANDARD_PREPOSITIONS: FrozenSet[str] = frozenset(
    {
        "to",
        "with",
        "from",
        "on",
        "for",
        "in",
        "into",
        "of",
        "against",
        "at",
        "upon",
        "towards",
        "toward",
        "over",
        "under",
        "about",
        "among",
        "by",
        "between",
        "through",
    }
)

_INF_TO_PATTERN_RE = re.compile(r"\bto\s+[a-z]+(?:\s+something|\s+somebody|\s+sb|\s+sth)?\b")
_INF_PREFIX_RE = re.compile(r"^(?:be\s+[a-z]+(?:ed|en)|be\s+pleased|be\s+likely)\s+to\b")
_STD_PREP_PATTERNS = {
    prep: re.compile(rf"\b{re.escape(prep)}\b") for prep in STANDARD_PREPOSITIONS
}


def normalize_valency_pos(pos: Optional[str]) -> str:
    """Normalize POS tags/labels to canonical valency buckets."""
    p = str(pos or "").strip().lower()
    if not p:
        return ""
    if p in ("v", "verb") or p.startswith(("vb", "verb")):
        return "verb"
    if p in ("n", "noun") or p.startswith(("nn", "noun")):
        return "noun"
    if p in ("adv", "adverb", "r") or p.startswith(("rb", "adv")):
        return "adverb"
    if p in ("a", "adj", "adjective") or p.startswith(("jj", "adj")):
        return "adjective"
    return ""


def strip_infinitive_to(text: str) -> str:
    """Strip infinitive-marker `to` clauses before extracting governed prepositions."""
    cleaned = _INF_TO_PATTERN_RE.sub("", str(text or "").lower())
    return _INF_PREFIX_RE.sub("", cleaned)


@dataclass(frozen=True)
class ValencyProfile:
    """Immutable, source-bucketed valency snapshot for a `(word, pos)` pair."""

    word: str
    pos: str
    ldoce_post_preps: FrozenSet[str] = frozenset()
    oxford_preps: FrozenSet[str] = frozenset()
    bbi_post_preps: FrozenSet[str] = frozenset()
    bbi_noun_preps: FrozenSet[str] = frozenset()
    rule_adj_preps: FrozenSet[str] = frozenset()
    verb_codes: FrozenSet[str] = frozenset()
    comp_patterns: FrozenSet[str] = frozenset()
    tr_prep_patterns: FrozenSet[str] = frozenset()
    verb_collocs: FrozenSet[str] = frozenset()
    adj_collocs: FrozenSet[str] = frozenset()

    def post_head_preps(self, mode: str = "strict") -> Set[str]:
        """Project governed post-head prepositions for the requested precision/recall mode."""
        if mode == "ldoce":
            return set(self.ldoce_post_preps)
        if mode == "strict":
            return set(self.ldoce_post_preps | self.bbi_post_preps | self.rule_adj_preps)
        if mode == "recall":
            return set(
                self.ldoce_post_preps
                | self.oxford_preps
                | self.bbi_post_preps
                | self.bbi_noun_preps
                | self.rule_adj_preps
            )
        raise ValueError(f"Unknown valency mode: {mode!r}")

    def has_verb_code(self, code: str) -> bool:
        """Return True if BBI verb valency records `code`."""
        return code in self.verb_codes

    def has_comp_pattern(self, pattern: str) -> bool:
        """Return True if BBI complementation patterns record `pattern`."""
        return pattern in self.comp_patterns


class ValencyResolver:
    """Dependency-injected builder resolving a source-bucketed `ValencyProfile`."""

    def __init__(
        self,
        get_ldoce_entry: Callable[[str], Optional[Dict[str, Any]]],
        get_pedlex_collocations: Callable[..., Any],
        get_bbi_valency: Callable[[str, str], Optional[Dict[str, Any]]],
        adj_prep_valency_map: Optional[Dict[str, Iterable[str]]] = None,
        orthographic_variants: Optional[Callable[[str], Iterable[str]]] = None,
        pos_code: Optional[Callable[[Optional[str]], str]] = None,
    ) -> None:
        self._get_ldoce_entry = get_ldoce_entry
        self._get_pedlex_collocations = get_pedlex_collocations
        self._get_bbi_valency = get_bbi_valency
        self._adj_prep_valency_map = adj_prep_valency_map or {}
        self._orthographic_variants = orthographic_variants
        self._pos_code = pos_code

    def resolve(self, word: str, pos: Optional[str] = None) -> ValencyProfile:
        """Resolve a `ValencyProfile` for `(word, pos)` without duplicating parsing rules."""
        w_clean = (word or "").strip().lower()
        norm_pos = normalize_valency_pos(pos)
        if not w_clean:
            return ValencyProfile(word="", pos=norm_pos)

        ldoce_post_preps = self._collect_ldoce_post_preps(w_clean, norm_pos)
        oxford_preps = self._collect_oxford_preps(w_clean, norm_pos)
        (
            bbi_post_preps,
            bbi_noun_preps,
            verb_codes,
            comp_patterns,
            tr_prep_patterns,
            verb_collocs,
            adj_collocs,
        ) = self._collect_bbi_buckets(w_clean, norm_pos)
        rule_adj_preps = self._collect_rule_adj_preps(w_clean, norm_pos)

        return ValencyProfile(
            word=w_clean,
            pos=norm_pos,
            ldoce_post_preps=frozenset(ldoce_post_preps),
            oxford_preps=frozenset(oxford_preps),
            bbi_post_preps=frozenset(bbi_post_preps),
            bbi_noun_preps=frozenset(bbi_noun_preps),
            rule_adj_preps=frozenset(rule_adj_preps),
            verb_codes=frozenset(verb_codes),
            comp_patterns=frozenset(comp_patterns),
            tr_prep_patterns=frozenset(tr_prep_patterns),
            verb_collocs=frozenset(verb_collocs),
            adj_collocs=frozenset(adj_collocs),
        )

    def _collect_ldoce_post_preps(self, w_clean: str, norm_pos: str) -> Set[str]:
        entry = self._get_ldoce_entry(w_clean)
        if not entry:
            return set()

        preps: Set[str] = set()
        senses = entry.get("senses") or []

        for s in senses:
            if not isinstance(s, dict):
                continue
            if norm_pos:
                s_pos = normalize_valency_pos(s.get("pos") or entry.get("pos"))
                if s_pos and s_pos != norm_pos:
                    continue

            for code in s.get("syntax_codes") or []:
                if isinstance(code, str) and code.upper().startswith("F_"):
                    p_code = code[2:].strip().lower()
                    if p_code in STANDARD_PREPOSITIONS:
                        preps.add(p_code)

            sense_patterns = list(s.get("patterns") or []) + [
                b.get("pattern", "")
                for b in (s.get("pattern_bundles") or [])
                if isinstance(b, dict)
            ]
            for pat in sense_patterns:
                if not isinstance(pat, str) or not pat:
                    continue
                pat_clean = strip_infinitive_to(pat)
                for p, p_re in _STD_PREP_PATTERNS.items():
                    if p_re.search(pat_clean):
                        preps.add(p)

        # Preserve headword-adjacency requirement for phrases / phrasal verbs / units
        if self._pos_code is not None:
            sense_poses = {
                self._pos_code(s.get("pos") or entry.get("pos"))
                for s in senses
                if isinstance(s, dict) and self._pos_code(s.get("pos") or entry.get("pos"))
            }
        else:
            sense_poses = {
                normalize_valency_pos(s.get("pos") or entry.get("pos"))
                for s in senses
                if isinstance(s, dict) and normalize_valency_pos(s.get("pos") or entry.get("pos"))
            }
        is_multi_pos_entry = len(sense_poses) > 1

        base_word = str(entry.get("base_word") or w_clean).lower()
        if self._orthographic_variants is not None:
            variants = list(self._orthographic_variants(base_word) or []) or [base_word]
        else:
            variants = [base_word]
        head_alt_pat = "|".join(re.escape(hv) for hv in variants if hv)
        prep_alt_pat = "|".join(
            re.escape(p) for p in sorted(STANDARD_PREPOSITIONS, key=len, reverse=True)
        )
        head_prep_re = re.compile(
            rf"\b(?:{head_alt_pat})(?:s|es|ed|d|ing)?(?:\s+(?:somebody|something|someone|sb|sth|oneself|/|\.\.\.))*\s+"
            rf"({prep_alt_pat})\b"
        )

        # OALD 10 (PedLex v3) stores bound prepositions at sense-level `collocations["preposition"]` / `phrases`
        for s in senses:
            if not isinstance(s, dict):
                continue
            s_pos = normalize_valency_pos(s.get("pos") or entry.get("pos"))
            if norm_pos and s_pos and s_pos != norm_pos:
                continue
            s_col = s.get("collocations")
            if not isinstance(s_col, dict):
                continue
            for p_col in (s_col.get("preposition") or []) + (s_col.get("phrases") or []):
                p_text = p_col.get("collocation", "") if isinstance(p_col, dict) else str(p_col)
                p_clean = strip_infinitive_to(p_text)
                for m in head_prep_re.finditer(p_clean):
                    preps.add(m.group(1))

        collocs = entry.get("collocations") or {}
        if not (norm_pos and is_multi_pos_entry):
            for ph in collocs.get("phrases", []) or []:
                p_text = ph.get("collocation", "") if isinstance(ph, dict) else str(ph)
                p_clean = strip_infinitive_to(p_text)
                for m in head_prep_re.finditer(p_clean):
                    preps.add(m.group(1))

        if not norm_pos or norm_pos == "verb":
            for pv in entry.get("phrasal_verbs", []) or []:
                if not isinstance(pv, dict):
                    continue
                for m in head_prep_re.finditer(str(pv.get("phrase") or "").lower()):
                    preps.add(m.group(1))
                for pv_s in pv.get("senses") or []:
                    if isinstance(pv_s, dict):
                        for pat in pv_s.get("patterns") or []:
                            pat_c = strip_infinitive_to(str(pat))
                            for m in head_prep_re.finditer(pat_c):
                                preps.add(m.group(1))

        if not (norm_pos and is_multi_pos_entry):
            for u in entry.get("units", []) or []:
                if isinstance(u, dict):
                    u_c = strip_infinitive_to(str(u.get("phrase") or ""))
                    for m in head_prep_re.finditer(u_c):
                        preps.add(m.group(1))

        return preps

    def _collect_oxford_preps(self, w_clean: str, norm_pos: str) -> Set[str]:
        ped_pos = {
            "verb": "verb",
            "noun": "noun",
            "adjective": "adj",
            "adverb": "adv",
        }.get(norm_pos)
        ped_coll = self._get_pedlex_collocations(w_clean, pos=ped_pos)
        if not isinstance(ped_coll, dict):
            return set()
        preps: Set[str] = set()
        for raw in ped_coll.get("prep") or []:
            for tok in str(raw or "").split("/"):
                tok_clean = tok.strip().lower()
                if tok_clean in STANDARD_PREPOSITIONS:
                    preps.add(tok_clean)
        return preps

    def _collect_bbi_buckets(self, w_clean: str, norm_pos: str):
        bbi_post_preps: Set[str] = set()
        bbi_noun_preps: Set[str] = set()
        verb_codes: Set[str] = set()
        comp_patterns: Set[str] = set()
        tr_prep_patterns: Set[str] = set()
        verb_collocs: Set[str] = set()
        adj_collocs: Set[str] = set()

        bbi_poses = [norm_pos] if norm_pos else ["verb", "adjective", "noun"]
        for bp in bbi_poses:
            bbi = self._get_bbi_valency(w_clean, bp)
            if not isinstance(bbi, dict):
                continue

            bbi_vc = [str(x).strip() for x in (bbi.get("verb_codes") or []) if str(x).strip()]
            verb_codes.update(bbi_vc)
            comp_patterns.update(
                str(x).strip() for x in (bbi.get("comp_patterns") or []) if str(x).strip()
            )
            tr_prep_patterns.update(
                str(x).strip().lower()
                for x in (bbi.get("tr_prep_patterns") or [])
                if str(x).strip()
            )
            verb_collocs.update(
                str(x).strip().lower()
                for x in (bbi.get("verb_collocs") or [])
                if str(x).strip()
            )
            adj_collocs.update(
                str(x).strip().lower()
                for x in (bbi.get("adj_collocs") or [])
                if str(x).strip()
            )

            raw_preps = [
                str(x).strip().lower()
                for x in (bbi.get("prep_patterns") or [])
                if str(x).strip().lower() in STANDARD_PREPOSITIONS
            ]
            if not raw_preps:
                continue
            if bp == "noun":
                bbi_noun_preps.update(raw_preps)
            elif bp == "verb":
                if "D" in bbi_vc or "d" in bbi_vc:
                    bbi_post_preps.update(raw_preps)
            elif bp == "adjective":
                bbi_post_preps.update(raw_preps)

        return (
            bbi_post_preps,
            bbi_noun_preps,
            verb_codes,
            comp_patterns,
            tr_prep_patterns,
            verb_collocs,
            adj_collocs,
        )

    def _collect_rule_adj_preps(self, w_clean: str, norm_pos: str) -> Set[str]:
        if norm_pos not in ("", "adjective"):
            return set()
        preps: Set[str] = set()
        for prep, adjs in self._adj_prep_valency_map.items():
            p_low = str(prep or "").strip().lower()
            if p_low in STANDARD_PREPOSITIONS and w_clean in adjs:
                preps.add(p_low)
        return preps


__all__ = [
    "STANDARD_PREPOSITIONS",
    "ValencyProfile",
    "ValencyResolver",
    "normalize_valency_pos",
    "strip_infinitive_to",
]
