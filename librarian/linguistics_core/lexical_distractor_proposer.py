"""Pre-blueprint batched LLM lexical distractor proposer (noun, adj, adv, pure-semantic verb)."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from librarian.config import config

from .linguistic_rules_loader import (
    get_gradability_rules,
    get_negative_inversion_adverbs,
    get_predicative_only_adjs,
)
from .quiz_skeleton_context import CXN_ANCHOR_TYPES

logger = logging.getLogger("librarian.linguistics.lexical_distractor_proposer")

US_TO_UK_EXACT: Dict[str, str] = {
    "jewelry": "jewellery",
    "catalog": "catalogue",
    "armor": "armour",
    "harbor": "harbour",
    "center": "centre",
    "theater": "theatre",
    "fiber": "fibre",
    "flavor": "flavour",
    "color": "colour",
    "artifact": "artefact",
    "plow": "plough",
    "tire": "tyre",
}

ALLOWED_BAND_MAP: Dict[str, str] = {
    "A1": "A1-B1",
    "A2": "A1-B1",
    "B1": "A1-B2",
    "B2": "A2-C1",
    "C1": "B1-C1",
    "C2": "B2-C2",
}

_CEFR_RANK: Dict[str, int] = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}

_HYBRID_ELIGIBLE_ANCHOR_TYPES = frozenset({"gerund", "to_inf", "v_obj_pp"})

_PROTECTED_ANCHOR_TYPES = (
    (frozenset(CXN_ANCHOR_TYPES) - _HYBRID_ELIGIBLE_ANCHOR_TYPES)
    | frozenset({"partitive", "discourse", "correlative", "quantifier"})
)

_PROTECTED_MECHANISM_FRAGMENTS = (
    "phrase_slot_peer",
    "quantifier_collocation_contrast",
    "gradability",
    "negative_inversion",
    "noun_latin_root",
)

_HYBRID_SENSITIVE_MECHANISM_FRAGMENTS = (
    "cxn_contrast",
    "preposition_valency",
    "valency_clash",
)

_HYBRID_PREPS = ("to", "into", "upon", "against", "with", "from", "for", "of", "in", "on", "at", "over", "about", "by", "as")

_PREP_PHRASE_HEADS = frozenset({
    "in", "on", "at", "by", "for", "with", "from", "to", "of",
    "under", "over", "out", "beyond", "within", "without", "above",
    "below", "behind", "beside", "beneath", "through", "against",
    "after", "before",
})

_DANGLING_TAIL_PREPS = frozenset({
    "of", "to", "with", "from", "for", "in", "on", "at", "by",
    "about", "against", "into", "upon",
})

_ADJ_TO_INF_RE = re.compile(r"_{2,}\s+to\s+\[verb\]", re.IGNORECASE)

_POST_BLANK_PREP_ONLY_RE = re.compile(
    r"_{2,}\s+(to|into|upon|against|with|from|for|of|in|on|at|over|about|by|as)\b(?!\s+(?:\[verb\]|do\b))",
    re.IGNORECASE,
)

_POST_BLANK_OBJ_PREP_RE = re.compile(
    r"_{2,}\s+\[[^\]]+\]\s+(to|into|upon|against|with|from|for|of|in|on|at|over|about|by|as)\b(?!\s+(?:\[verb\]|do\b))",
    re.IGNORECASE,
)

_VERB_OBJ_OBJ_RE = re.compile(
    r"_{2,}\s+\[[^\]]+\]\s+\[[^\]]+\]",
    re.IGNORECASE,
)

_NON_NOUN_AFTER_ADJ = frozenset({
    "to", "of", "in", "on", "at", "for", "with", "from", "by", "about", "into",
    "onto", "upon", "against", "over", "under", "between", "among", "through",
    "toward", "towards", "than", "as", "that", "which", "who", "when", "where",
    "while", "if", "because", "although", "though", "unless", "until", "since",
    "and", "or", "but", "yet", "so", "nor", "enough", "too", "very", "not",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "can", "could", "shall", "should",
    "may", "might", "must",
})

_ADJ_NEXT_WORD_RE = re.compile(r"_{2,}\s+([a-z]{2,})\b", re.IGNORECASE)

_ADV_INVERSION_SLOT_RE = re.compile(
    r"_{2,}\s+(?:have|has|had|do|does|did|can|could|will|would|should|shall|may|might|must|is|are|was|were)\s+(?:i|you|we|they|he|she|it|there|the|a|an|[a-z]+)\b",
    re.IGNORECASE,
)

_VERB_OBJ_TO_INF_RE = re.compile(
    r"_{2,}\s+\[[^\]]+\]\s+to\s+(?:\[verb\]|do\b)",
    re.IGNORECASE,
)

_VERB_GERUND_RE = re.compile(r"_{2,}\s+\[doing\b", re.IGNORECASE)

_VERB_TO_INF_RE = re.compile(r"_{2,}\s+to\s+(?:\[verb\]|do\b)", re.IGNORECASE)

_VERB_PASSIVE_RE = re.compile(
    r"\b(?:be|been|being|is|are|was|were|get|got)\s+_{2,}",
    re.IGNORECASE,
)

_VERB_OBJ_AFTER_RE = re.compile(
    r"_{2,}\s+(?:(?:a|an|the|this|that|these|those|my|your|his|her|its|our|their|some|any|no|several|many|all)\s+[a-z]|\[[^\]]+\])",
    re.IGNORECASE,
)

_SG_DETERMINER_RE = re.compile(
    r"\b(?:a|an|a\(n\)|each|every|one)\s+_{2,}",
    re.IGNORECASE,
)

_COLLECTIVE_DEF_RE = re.compile(
    r"\b(?:all the workers|all the people|all the members|all the employees|"
    r"a group of people|a group of players|a group of workers|a group of officers|"
    r"considered as a group|a body of people)\b",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = (
    "You are an expert ESL lexicographer and psychometrician designing high-discrimination, "
    "zero-double-key lexical and function-word distractors calibrated strictly to CEFR bands, syntax, and sentence context."
)

_DISTINCTION_SELF_CONFESS_RE = re.compile(
    r"\b(?:synonym(?:ous)?|near[- ]?key|double[- ]?key|interchangeable|same\s+meaning|also\s+fits|fits\s+equally)\b",
    re.IGNORECASE,
)

_USER_PROMPT_TEMPLATE = """Passage Level: CEFR {passage_level} | Allowed Distractor Band: {batch_band}

For each item (`id`, `word`, `pos`, grammar attribute, `sense_gloss`, `slot_sentence`), propose up to {cand_count} (aim for 6-{cand_count}) single-word British English distractors of the same `pos` and thematic domain, ordered from best to weakest (quality over quantity — stop early if fewer genuinely distinct candidates exist).

Core Rules:
1. Form & Level: One single word only (no phrases, phrasal verbs, or hyphens unless `syntax_note` asks for hyphenated compounds), strictly within the Allowed Distractor Band above.
2. Grammar Match:
   - `noun`: match `countability` (`countable` / `uncountable` / `collective` = group/organization noun, never an individual). NEVER propose countability-clash distractors (e.g., never output countable nouns for an uncountable target or uncountable nouns for a plural target).
   - `adj`: match `position` (`attributive` must work before a noun; `predicative` must work after a linking verb).
   - `adv`: match adverbial class, slot position, and gradability (no ordinary degree adverbs with extreme adjectives).
   - `verb`: output BASE form (`VB`) only (even when `slot_sentence` shows an inflected slot), matching `transitivity`.
   - `prep`/`conj`: vary genuine logical or NP-vs-clause complement contrasts; avoid repeating generic defaults.
3. Zero Double-Key & Roles (label each `"opposite"`, `"orthogonal"`, or `"valency_trap"`; no fixed quotas):
   - Every distractor must fit the realistic scenario while making `slot_sentence` clearly false or ungrammatical — NO hypernyms, hyponyms, out-of-domain giveaways, or words that naturally complete the same slot collocation.
   - `"opposite"`: for evaluative/degree words, prefer clear polarity opposites (avoid same-polarity praises or criticisms); never force awkward opposites for neutral concepts.
   - `"orthogonal"`: plausible same-domain peers with a clearly different core meaning (NEVER synonyms or near-synonyms) that make `slot_sentence` factually false or unidiomatic.
   - `"valency_trap"` (optional): ONLY for a near-synonym that is genuinely ungrammatical with the required preposition/particle (directly or after `[something]`/`[somebody]`, e.g. `communicate with` -> `mention`; `explain [sth] to` -> `tell`), `to [verb]`, or `V-ing`. Words that CAN take the same preposition with a clearly different meaning belong under `"opposite"` or `"orthogonal"` — never output only `"valency_trap"` candidates; always include `"opposite"`/`"orthogonal"` peers first.

Items: {items_json}

Return ONLY valid JSON matching:
{{
  "items": [
    {{
      "id": 1,
      "word": "headword",
      "siblings": [
        {{"distinction": "3-6 word contrast in slot", "role": "opposite|orthogonal|valency_trap", "word": "single_word"}}
      ]
    }}
  ]
}}"""


class LexicalDistractorProposer:
    """Proposes context- and syntax-aligned lexical distractors in bounded batched LLM calls."""

    MAX_BATCH_SIZE: int = 10

    @staticmethod
    def _parse_or_salvage_json(raw: str) -> Dict[str, Any]:
        """Parse JSON normally; on truncated responses, salvage all complete objects inside `items`."""
        text = str(raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r'"items"\s*:\s*\[', text)
            if not m:
                raise
            decoder = json.JSONDecoder()
            idx = m.end()
            length = len(text)
            recovered: List[Dict[str, Any]] = []
            while idx < length:
                while idx < length and text[idx] in " \t\r\n,":
                    idx += 1
                if idx >= length or text[idx] == "]":
                    break
                try:
                    obj, end_idx = decoder.raw_decode(text, idx)
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict) and "id" in obj and isinstance(obj.get("siblings"), list):
                    recovered.append(obj)
                idx = end_idx
            if recovered:
                logger.warning(
                    "LexicalDistractorProposer salvaged %d complete item(s) from truncated JSON response.",
                    len(recovered),
                )
                return {"items": recovered}
            raise

    def __init__(
        self,
        engine: Any,
        llm_client: Optional[Callable[[List[Dict[str, str]]], Any]] = None,
    ) -> None:
        """Initialize with a LinguisticEngine-compatible symbolic engine and optional LLM callable."""
        self.engine = engine
        self.llm_client = llm_client
        self.last_stats: Dict[str, Any] = {}

    def _infer_countability(self, base_w: str, is_plural: bool, frame: str, definition: str) -> str:
        if is_plural:
            return "countable"
        if definition and _COLLECTIVE_DEF_RE.search(definition):
            return "collective"
        if frame and _SG_DETERMINER_RE.search(frame):
            return "countable"
        if self.engine._is_primarily_uncountable_noun(base_w):
            return "uncountable"
        return "countable"

    def _noun_allows_uncountable(self, base_w: str) -> bool:
        """Return True if `base_w` has any noun sense tagged uncountable in PedLex."""
        if self.engine._is_primarily_uncountable_noun(base_w):
            return True
        ent = self.engine.get_ldoce_entry(base_w) if hasattr(self.engine, "get_ldoce_entry") else None
        if not isinstance(ent, dict):
            return False
        for s in ent.get("senses") or []:
            if not isinstance(s, dict):
                continue
            s_pos = str(s.get("pos") or "").strip().lower()
            if s_pos and not s_pos.startswith("n"):
                continue
            if "uncountable" in str(s.get("grammar") or "").lower():
                return True
        return False

    @staticmethod
    def _infer_verb_transitivity(anc_type: str, vtag: str, frame: str) -> str:
        if anc_type == "object":
            return "transitive"
        if vtag == "VBN" and frame and _VERB_PASSIVE_RE.search(frame):
            return "transitive"
        if frame and _VERB_OBJ_AFTER_RE.search(frame):
            return "transitive"
        return "intransitive"

    @staticmethod
    def _infer_adj_position(anc_type: str, text: str) -> str:
        """Infer whether an adjective blank is attributive or predicative (frame-first)."""
        if text and "____" in text:
            m = _ADJ_NEXT_WORD_RE.search(text)
            if m and m.group(1).lower() not in _NON_NOUN_AFTER_ADJ:
                return "attributive"
            return "predicative"
        if anc_type == "modified_noun":
            return "attributive"
        return "predicative"

    @staticmethod
    def _build_slot_sentence(target_word: str, frame: str, quote: str, base_word: str = "") -> str:
        # Prefer the resolved non-bare Required Stem Frame so distractor nomination and quiz generation
        # share one single source of truth; fall back to masking `quote` only for empty/bare Free-LLM slots.
        f_clean = (frame or "").strip()
        if f_clean and "____" in f_clean and re.sub(r"[.\s_]+", "", f_clean):
            return f_clean
        if quote:
            candidates = [w for w in (target_word, base_word) if w]
            for cand in candidates:
                pat = re.compile(rf"\b{re.escape(cand)}\b", re.IGNORECASE)
                if pat.search(quote):
                    return pat.sub("____", quote, count=1)
            if base_word and " " not in base_word:
                pat_inf = re.compile(
                    rf"\b{re.escape(base_word)}(?:s|es|ed|d|ing)?\b",
                    re.IGNORECASE,
                )
                if pat_inf.search(quote):
                    return pat_inf.sub("____", quote, count=1)
        if f_clean and "____" in f_clean:
            return f_clean
        return "... ____ ..."

    @staticmethod
    def _entry_has_pos(ent: Optional[Dict[str, Any]], targets: Tuple[str, ...]) -> bool:
        if not isinstance(ent, dict):
            return False
        pos_val = str(ent.get("pos") or "").strip().lower()
        if pos_val in targets:
            return True
        pos_all_raw = ent.get("pos_all")
        if isinstance(pos_all_raw, list):
            pos_tokens = {str(p).strip().lower() for p in pos_all_raw if p}
        else:
            pos_tokens = set(re.findall(r"[a-z]+", str(pos_all_raw or "").lower()))
        if any(t in pos_tokens for t in targets if len(t) > 1):
            return True
        for s in ent.get("senses") or []:
            if isinstance(s, dict) and str(s.get("pos") or "").strip().lower() in targets:
                return True
        return False

    @classmethod
    def _entry_has_noun(cls, ent: Optional[Dict[str, Any]]) -> bool:
        return cls._entry_has_pos(ent, ("noun", "n"))

    def _is_ldoce_noun(self, w_clean: str) -> bool:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return True
        return self._entry_has_pos(self.engine.get_ldoce_entry(w_clean), ("noun", "n"))

    def _is_ldoce_adj(self, w_clean: str) -> bool:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return True
        if self._entry_has_pos(self.engine.get_ldoce_entry(w_clean), ("adj", "adjective")):
            return True
        # Support legitimate participial -ed/-ing adjectives stored under verb headwords in LDOCE.
        if len(w_clean) >= 5 and (w_clean.endswith("ed") or w_clean.endswith("ing")):
            stems: List[str] = []
            lem = str(self.engine.lemma_of(w_clean) or "").strip().lower()
            if lem and lem != w_clean:
                stems.append(lem)
            if w_clean.endswith("ied") and len(w_clean) > 4:
                stems.append(w_clean[:-3] + "y")
            if w_clean.endswith("ed"):
                base = w_clean[:-2]
                stems.extend([base, base + "e"])
                if len(base) >= 4 and base[-1] == base[-2]:
                    stems.append(base[:-1])
            elif w_clean.endswith("ing"):
                base = w_clean[:-3]
                stems.extend([base, base + "e"])
                if len(base) >= 4 and base[-1] == base[-2]:
                    stems.append(base[:-1])
            seen_s: Set[str] = set()
            for stem in stems:
                if not stem or stem in seen_s:
                    continue
                seen_s.add(stem)
                if self._entry_has_pos(self.engine.get_ldoce_entry(stem), ("verb", "v")):
                    return True
        return False

    def _is_ldoce_adv(self, w_clean: str) -> bool:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return True
        if self._entry_has_pos(self.engine.get_ldoce_entry(w_clean), ("adv", "adverb")):
            return True
        # Support standard -ly adverbs derived from attested LDOCE adjectives.
        if w_clean.endswith("ly") and len(w_clean) >= 5:
            stems = [w_clean[:-2], w_clean[:-1] + "e"]
            if w_clean.endswith("ily"):
                stems.append(w_clean[:-3] + "y")
            elif w_clean.endswith("ally"):
                stems.extend([w_clean[:-4] + "al", w_clean[:-4]])
            for stem in stems:
                if stem and self._entry_has_pos(self.engine.get_ldoce_entry(stem), ("adj", "adjective")):
                    return True
        return False

    def _is_ldoce_verb(self, w_clean: str) -> bool:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return True
        return self._entry_has_pos(self.engine.get_ldoce_entry(w_clean), ("verb", "v"))

    def _is_ldoce_prep_or_conj(self, w_clean: str) -> bool:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return True
        return self._entry_has_pos(
            self.engine.get_ldoce_entry(w_clean),
            ("preposition", "prep", "conjunction", "conj"),
        )

    def _is_noun_artifact(self, word: str) -> bool:
        """Return True when WordNet's primary noun sense is a physical/functional artifact."""
        wn = self.engine.get_wordnet() if hasattr(self.engine, "get_wordnet") else None
        if not wn:
            return False
        try:
            syns = wn.synsets(word, pos="n")
            return bool(syns and syns[0].lexfile() == "noun.artifact")
        except Exception:
            return False

    def _has_competing_valency(self, word: str, pos: str, syntax_prep: str) -> bool:
        """Return True when `word` attests a positive competing prep or `to_inf` complement."""
        if (
            not hasattr(self.engine, "get_valency_profile")
            or (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
        ):
            return True
        try:
            vp = self.engine.get_valency_profile(word, pos=pos)
            if not vp:
                return False
            other_preps = vp.post_head_preps(mode="strict") - {syntax_prep}
            return bool(other_preps or ("to_inf" in vp.comp_patterns))
        except Exception:
            return False

    _BARE_ADV_PREP_RE = re.compile(r"^\s*(?:\(\s*)?\+\s*adv\./prep\.", re.IGNORECASE)

    def _verb_has_adv_prep(self, word: str) -> bool:
        """Return True when OALD marks any verb sense with bare intransitive `(+ adv./prep.)`."""
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return False
        ent = self.engine.get_ldoce_entry(word)
        if not isinstance(ent, dict):
            return False
        for s in ent.get("senses") or []:
            if not isinstance(s, dict):
                continue
            s_pos = str(s.get("pos") or ent.get("pos") or "").lower()
            if s_pos and "verb" not in s_pos:
                continue
            if any(self._BARE_ADV_PREP_RE.match(str(p)) for p in (s.get("patterns") or [])):
                return True
        return False

    def _word_takes_prep(self, w_clean: str, pos: str, prep: str) -> bool:
        """Check symbolically whether `w_clean` governs `prep` via ValencyProfile, BBI, or LDOCE."""
        if not prep:
            return False
        prep_low = prep.lower()
        if (
            hasattr(self.engine, "get_valency_profile")
            and not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
        ):
            try:
                vp = self.engine.get_valency_profile(w_clean, pos=pos)
                if vp and prep_low in vp.post_head_preps(mode="recall"):
                    return True
            except Exception:
                pass
        prep_pat = re.compile(rf"\b{re.escape(prep)}\b", re.IGNORECASE)
        if hasattr(self.engine, "get_bbi_valency"):
            try:
                bbi_pos = "adjective" if pos == "adj" else pos
                row = self.engine.get_bbi_valency(w_clean, bbi_pos)
                if isinstance(row, dict):
                    pats = list(row.get("prep_patterns") or []) + list(row.get("tr_prep_patterns") or [])
                    if any(prep_pat.search(str(p or "")) for p in pats):
                        return True
            except Exception:
                pass
        if not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled()):
            ent = self.engine.get_ldoce_entry(w_clean)
            if isinstance(ent, dict):
                for s in ent.get("senses") or []:
                    if isinstance(s, dict):
                        for p in s.get("patterns") or []:
                            if prep_pat.search(str(p or "")):
                                return True
        return False

    def _verb_transitivity_flags(self, w_clean: str) -> Tuple[bool, bool]:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return (True, True)
        ent = self.engine.get_ldoce_entry(w_clean)
        if not isinstance(ent, dict):
            return (False, False)
        senses = [
            s for s in (ent.get("senses") or [])
            if isinstance(s, dict) and str(s.get("pos") or "").strip().lower() in ("verb", "v", "")
        ]
        can_t = False
        can_i = False
        saw_gram = False
        for s in senses:
            g = str(s.get("grammar") or "").lower()
            if re.search(r"\btransitive\b", g):
                can_t = True
                saw_gram = True
            if re.search(r"\bintransitive\b", g):
                can_i = True
                saw_gram = True
            if re.search(r"\bpassive\b", g):
                can_t = True
                saw_gram = True
            for pat in (s.get("patterns") or []):
                pat_s = str(pat or "")
                if re.search(
                    rf"\b{re.escape(w_clean)}\s+(?:something|somebody|sth|sb|that|what|how|whether)\b",
                    pat_s,
                    re.IGNORECASE,
                ):
                    can_t = True
                    saw_gram = True
        if not saw_gram:
            return (True, True)
        return (can_t, can_i)

    def _is_ldoce_pos(self, w_clean: str, pos: str) -> bool:
        if pos == "adj":
            return self._is_ldoce_adj(w_clean)
        if pos == "adv":
            return self._is_ldoce_adv(w_clean)
        if pos == "verb":
            return self._is_ldoce_verb(w_clean)
        if pos in ("prep", "conj"):
            return self._is_ldoce_prep_or_conj(w_clean)
        return self._is_ldoce_noun(w_clean)

    def _is_prep_conj_cefr_ok(self, cand: str, base_w: str, eff_passage: str) -> bool:
        cefr_order = getattr(self.engine, "CEFR_ORDER", None)
        if isinstance(cefr_order, dict) and hasattr(self.engine, "_lexicon_profile"):
            c_lvl = self.engine._lexicon_profile(cand)[2]
            t_lvl = self.engine._lexicon_profile(base_w)[2] or eff_passage or "B2"
            ceiling = min(6, cefr_order.get(str(t_lvl).upper(), 4) + 1)
            if not c_lvl:
                return hasattr(self.engine, "is_function_word") and bool(self.engine.is_function_word(cand))
            return cefr_order.get(str(c_lvl).upper(), 4) <= ceiling
        return bool(self.engine.is_cefr_compliant_distractor(cand, base_w, passage_level=eff_passage))

    def _normalize_uk_spelling(self, w_clean: str, pos: str = "noun") -> str:
        # 1. Prefer PedLex `pedlex_spelling_variants` (`variant_type='spelling'`, `is_also=0`).
        if hasattr(self.engine, "get_uk_spelling"):
            uk_db = self.engine.get_uk_spelling(w_clean)
            if uk_db and self._is_ldoce_pos(uk_db, pos):
                return uk_db
        # 2. Fallback exact map (for environments without pedlex_spelling_variants).
        if w_clean in US_TO_UK_EXACT:
            uk_exact = US_TO_UK_EXACT[w_clean]
            if self._is_ldoce_pos(uk_exact, pos):
                return uk_exact
        if self._is_ldoce_pos(w_clean, pos):
            return w_clean
        cands: List[str] = []
        if w_clean.endswith("ize"):
            cands.append(w_clean[:-3] + "ise")
        if w_clean.endswith("ized"):
            cands.append(w_clean[:-4] + "ised")
        if w_clean.endswith("izely"):
            cands.append(w_clean[:-5] + "isely")
        if w_clean.endswith("or") and len(w_clean) > 4:
            cands.append(w_clean[:-2] + "our")
        if w_clean.endswith("er") and len(w_clean) > 4:
            cands.append(w_clean[:-2] + "re")
        for uk in cands:
            if self._is_ldoce_pos(uk, pos):
                return uk
        return w_clean

    def _predicative_only_adjs(self) -> Set[str]:
        raw = getattr(self.engine, "_PREDICATIVE_ONLY_ADJS", None)
        if raw:
            return {str(x).strip().lower() for x in raw}
        return get_predicative_only_adjs()

    def _collect_eligible(
        self,
        skeletons: List[Dict[str, Any]],
        passage_level: Optional[str],
    ) -> List[Dict[str, Any]]:
        eligible: List[Dict[str, Any]] = []
        default_lvl = (passage_level or "B2").strip().upper()
        neg_inv_advs: Optional[Set[str]] = None

        for sk_idx, sk in enumerate(skeletons):
            tw = str(sk.get("target_word") or "").strip()
            mechs = sk.get("distractor_mechanisms") or {}
            raw_pos = str(sk.get("part_of_speech") or "").strip().lower()
            if raw_pos in ("adj", "adjective"):
                pos = "adj"
            elif raw_pos in ("adv", "adverb"):
                pos = "adv"
            elif raw_pos in ("verb", "v"):
                pos = "verb"
            elif raw_pos in ("prep", "preposition", "function_word"):
                pos = "prep"
            elif raw_pos in ("conj", "conjunction"):
                pos = "conj"
            elif raw_pos == "noun":
                pos = "noun"
            elif (
                tw
                and " " not in tw
                and any("half_slice_prepositional_verb_head" in str(m_val or "").lower() for m_val in mechs.values())
            ):
                pos = "verb"
            elif (
                tw
                and " " not in tw
                and any(
                    frag in str(m_val or "").lower()
                    for m_val in mechs.values()
                    for frag in ("half_slice_prep_all_noun", "half_slice_prep_the_noun_prep")
                )
            ):
                pos = "noun"
            elif (
                tw
                and " " not in tw
                and any("half_slice_compound_noun_modifier" in str(m_val or "").lower() for m_val in mechs.values())
            ):
                tw_low_probe = tw.lower()
                if self._is_ldoce_adj(tw_low_probe) or tw_low_probe.endswith(("ing", "ed")):
                    pos = "adj"
                elif self._is_ldoce_noun(tw_low_probe):
                    pos = "noun"
                else:
                    continue
            elif (
                raw_pos in ("phrase", "collocation", "set phrase", "expression", "idiom")
                and tw
                and " " in tw
            ):
                _tw_toks = tw.lower().split()
                if (
                    2 <= len(_tw_toks) <= 4
                    and _tw_toks[0] in _PREP_PHRASE_HEADS
                    and _tw_toks[-1] not in _DANGLING_TAIL_PREPS
                    and not (len(_tw_toks) == 3 and _tw_toks[1] in ("and", "or"))
                    and not any("phrase_slot_peer" in str(m_val or "").lower() for m_val in mechs.values())
                ):
                    pos = "prep_phrase"
                else:
                    continue
            else:
                continue

            if not tw or (" " in tw and pos != "prep_phrase"):
                continue

            frame = str(sk.get("cloze_slot_frame") or "").strip()
            anc_type = str(sk.get("anchor_type") or "").strip().lower()
            anc_str_low = str(sk.get("context_anchor") or "").strip().lower()
            is_appositive_of_noun = (
                pos == "noun"
                and anc_type == "partitive"
                and anc_str_low.endswith(" of")
                and bool(re.search(r"\bof\s+_{2,}\b", frame, re.I))
            )
            is_sparse_discourse_adv = (
                pos == "adv"
                and anc_type == "discourse"
                and len(sk.get("prescribed_options") or []) < 4
            )
            if pos != "prep_phrase" and anc_type in _PROTECTED_ANCHOR_TYPES and not is_appositive_of_noun and not is_sparse_discourse_adv:
                continue
            if pos == "adj" and anc_type == "gradability":
                continue
            if pos == "adv" and (
                anc_type in ("gradability", "negative_inversion")
                or (anc_type == "discourse" and not is_sparse_discourse_adv)
            ):
                continue
            if pos == "verb" and anc_type == "v_obj_to_inf":
                continue

            syntax_mode: Optional[str] = None
            syntax_prep: Optional[str] = None
            if pos == "noun":
                if frame and _VERB_TO_INF_RE.search(frame):
                    syntax_mode = "noun_to_inf"
                else:
                    m_prep = (
                        _POST_BLANK_PREP_ONLY_RE.search(frame)
                        or _POST_BLANK_OBJ_PREP_RE.search(frame)
                    ) if frame else None
                    if m_prep and m_prep.group(1).lower() != "of":
                        syntax_mode = "prep"
                        syntax_prep = m_prep.group(1).lower()
            elif pos == "adj":
                if frame and _ADJ_TO_INF_RE.search(frame):
                    continue
                m_prep = _POST_BLANK_PREP_ONLY_RE.search(frame) if frame else None
                if anc_type == "prep" or m_prep:
                    syntax_mode = "prep"
                    if m_prep:
                        syntax_prep = m_prep.group(1).lower()
                    else:
                        anc_cand = str(sk.get("context_anchor") or "").strip().lower()
                        if anc_cand in _HYBRID_PREPS:
                            syntax_prep = anc_cand
            elif pos == "verb":
                if frame and (
                    _VERB_OBJ_TO_INF_RE.search(frame)
                    or _VERB_OBJ_OBJ_RE.search(frame)
                ):
                    continue
                m_obj_prep = _POST_BLANK_OBJ_PREP_RE.search(frame) if frame else None
                if anc_type == "v_obj_pp" or m_obj_prep:
                    syntax_mode = "v_obj_pp"
                    if m_obj_prep:
                        syntax_prep = m_obj_prep.group(1).lower()
                    else:
                        anc_cand = str(sk.get("context_anchor") or "").strip().lower()
                        if anc_cand in _HYBRID_PREPS:
                            syntax_prep = anc_cand
                elif anc_type == "gerund" or (frame and _VERB_GERUND_RE.search(frame)):
                    syntax_mode = "gerund"
                elif anc_type == "to_inf":
                    syntax_mode = "to_inf"
                elif frame and _VERB_TO_INF_RE.search(frame):
                    if _VERB_PASSIVE_RE.search(frame):
                        continue
                    syntax_mode = "to_inf"
                else:
                    m_prep = _POST_BLANK_PREP_ONLY_RE.search(frame) if frame else None
                    if anc_type == "prep" or m_prep:
                        syntax_mode = "prep"
                        if m_prep:
                            syntax_prep = m_prep.group(1).lower()
                        else:
                            anc_cand = str(sk.get("context_anchor") or "").strip().lower()
                            if anc_cand in _HYBRID_PREPS:
                                syntax_prep = anc_cand

            mechs = sk.get("distractor_mechanisms") or {}
            is_hybrid_syntax = pos in ("verb", "adj") and syntax_mode in ("prep", "gerund", "to_inf", "v_obj_pp")
            prot_frags = (
                _PROTECTED_MECHANISM_FRAGMENTS
                if is_hybrid_syntax
                else _PROTECTED_MECHANISM_FRAGMENTS + _HYBRID_SENSITIVE_MECHANISM_FRAGMENTS
            )
            if any(
                any(frag in str(m_val or "").lower() for frag in prot_frags)
                for m_val in mechs.values()
            ):
                continue

            raw_base_w = str(sk.get("base_headword") or "").strip().lower()
            if pos == "prep_phrase":
                base_w = tw.strip().lower()
            else:
                base_w = (
                    self.engine.lemma_of(tw.lower())
                    if (not raw_base_w or " " in raw_base_w)
                    else raw_base_w
                )
            base_w = str(base_w).strip().lower()
            if pos in ("adv", "verb", "prep", "conj") and hasattr(self.engine, "is_function_word") and self.engine.is_function_word(base_w):
                continue
            if raw_pos == "function_word" and not (
                hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled()
            ):
                ent = self.engine.get_ldoce_entry(base_w)
                if self._entry_has_pos(ent, ("conjunction", "conj")) and not self._entry_has_pos(
                    ent, ("preposition", "prep")
                ):
                    pos = "conj"
            if pos == "adv":
                if neg_inv_advs is None:
                    neg_inv_advs = {str(x).strip().lower() for x in get_negative_inversion_adverbs()}
                if base_w in neg_inv_advs and frame and _ADV_INVERSION_SLOT_RE.search(frame):
                    continue

            tw_low_s = tw.strip().lower()
            is_plural = pos == "noun" and (
                bool(self.engine.is_morphological_plural_noun(tw))
                or (
                    bool(base_w)
                    and tw_low_s != base_w
                    and tw_low_s.endswith("s")
                    and not base_w.endswith("s")
                )
            )
            defn = str(sk.get("definition") or "").strip()
            defn = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", defn).strip()
            quote = str(sk.get("authentic_example") or "").strip()

            t_lvl = None
            if pos == "prep_phrase":
                t_lvl = default_lvl
            elif (
                pos in ("noun", "verb", "adj", "adv")
                and hasattr(self.engine, "get_word_pos_cefr")
                and not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
            ):
                t_lvl = self.engine.get_word_pos_cefr(base_w, pos)
            if not t_lvl:
                t_lvl = self.engine._lexicon_profile(base_w)[2] or default_lvl
            t_lvl = str(t_lvl).strip().upper()
            eff_lvl = t_lvl
            if passage_level and default_lvl in _CEFR_RANK and t_lvl in _CEFR_RANK:
                if _CEFR_RANK[t_lvl] > _CEFR_RANK[default_lvl]:
                    eff_lvl = default_lvl
            slot_sent = self._build_slot_sentence(tw, frame, quote, base_word=base_w)

            allowed_cefr_str = (
                "A2-C1 (prepositions/conjunctions only; no conjunctive adverbs)"
                if pos in ("prep", "conj")
                else ALLOWED_BAND_MAP.get(eff_lvl, ALLOWED_BAND_MAP["B2"])
            )
            entry: Dict[str, Any] = {
                "id": len(eligible) + 1,
                "sk_idx": sk_idx,
                "pos": pos,
                "target_word": tw,
                "base_w": base_w,
                "is_plural": is_plural,
                "cefr": t_lvl,
                "allowed_distractor_cefr": allowed_cefr_str,
                "sense_gloss": defn,
                "slot_sentence": slot_sent,
                "frame": frame,
                "anchor": sk.get("context_anchor"),
                "anchor_type": anc_type or "collocation",
                "quote": quote,
                "syntax_mode": syntax_mode,
                "syntax_prep": syntax_prep,
                "symbolic_valency_traps": [
                    str(o).strip()
                    for o in (sk.get("prescribed_options") or [])
                    if str(o).strip().lower() != tw_low_s
                    and any(
                        frag in str(mechs.get(o) or "").lower()
                        for frag in ("valency_clash", "preposition_valency", "cxn_contrast")
                    )
                ],
            }
            if pos == "noun":
                entry["countability"] = self._infer_countability(base_w, is_plural, frame, defn)
                entry["allows_uncountable"] = bool(
                    not is_plural
                    and not (frame and _SG_DETERMINER_RE.search(frame))
                    and self._noun_allows_uncountable(base_w)
                )
            elif pos == "adj":
                pos_text = frame if (frame and "____" in frame) else slot_sent
                adj_pos = self._infer_adj_position(anc_type, pos_text)
                entry["position"] = adj_pos
                if frame and "____" in frame and slot_sent != frame:
                    quote_pos = self._infer_adj_position("", slot_sent)
                    if quote_pos != adj_pos:
                        entry["slot_sentence"] = frame
            elif pos == "verb":
                vtag = str(sk.get("verb_form_tag") or "VB").upper()
                if vtag not in ("VBD", "VBG", "VBN", "VBZ") and tw_low_s != base_w:
                    try:
                        _mtag, _ = self.engine._analyse_word_form_cached(tw_low_s)
                        if _mtag in ("VBD", "VBG", "VBN", "VBZ"):
                            vtag = _mtag
                    except Exception:
                        pass
                    if vtag not in ("VBD", "VBG", "VBN", "VBZ"):
                        for _cand_tag in ("VBN", "VBD", "VBG", "VBZ"):
                            try:
                                if (self.engine._inflect_verb(base_w, _cand_tag) or "").lower() == tw_low_s:
                                    vtag = _cand_tag
                                    break
                            except Exception:
                                continue
                if vtag == "VBD" and frame and _VERB_PASSIVE_RE.search(frame):
                    vtag = "VBN"
                entry["vtag"] = vtag
                entry["transitivity"] = (
                    "transitive"
                    if syntax_mode in ("gerund", "to_inf")
                    else self._infer_verb_transitivity(anc_type, vtag, frame)
                )
            if pos == "prep_phrase":
                entry["word_count"] = len(tw.split())
            entry["is_hyphen_target"] = "-" in tw
            eligible.append(entry)
        return eligible

    def _call_llm(
        self,
        eligible: List[Dict[str, Any]],
        passage_level: Optional[str] = None,
        skip_log: bool = False,
        capture_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Any:
        eff_p_lvl = str(passage_level or "").strip().upper()
        if eff_p_lvl not in _CEFR_RANK:
            valid_lvls = [str(e.get("cefr") or "").strip().upper() for e in eligible if str(e.get("cefr") or "").strip().upper() in _CEFR_RANK]
            eff_p_lvl = min(valid_lvls, key=lambda c: _CEFR_RANK[c]) if valid_lvls else "B2"
        batch_band = ALLOWED_BAND_MAP.get(eff_p_lvl, ALLOWED_BAND_MAP["B2"])

        payload_items = []
        for e in eligible:
            item_d: Dict[str, Any] = {
                "id": e["id"],
                "word": e["base_w"],
                "pos": e["pos"],
                "sense_gloss": e["sense_gloss"],
                "slot_sentence": e["slot_sentence"],
            }
            if e["pos"] == "noun":
                item_d["countability"] = e["countability"]
            elif e["pos"] == "adj":
                item_d["position"] = e["position"]
            elif e["pos"] == "verb":
                item_d["transitivity"] = e["transitivity"]
                if e.get("syntax_mode") == "gerund":
                    _cxn_note = (
                        "Slot takes V-ing (gerund). For \"valency_trap\", propose verbs that take "
                        "ONLY \"to + verb\" (never V-ing), e.g. \"refuse\", \"decide\", \"manage\", \"fail\", \"promise\"."
                    )
                    item_d["syntax_note"] = f"{item_d['syntax_note']} {_cxn_note}" if item_d.get("syntax_note") else _cxn_note
                elif e.get("syntax_mode") == "to_inf":
                    _cxn_note = (
                        "Slot takes \"to + verb\" (infinitive). For \"valency_trap\", propose verbs that take "
                        "ONLY \"V-ing\" (never \"to + verb\"), e.g. \"avoid\", \"consider\", \"admit\", \"delay\", \"deny\", \"risk\"."
                    )
                    item_d["syntax_note"] = f"{item_d['syntax_note']} {_cxn_note}" if item_d.get("syntax_note") else _cxn_note
                elif e.get("syntax_mode") == "v_obj_pp" and e.get("syntax_prep"):
                    _vp = e["syntax_prep"]
                    _cxn_note = (
                        f"Slot is a 3-argument verb frame (V + [object] + '{_vp}'). Propose ONLY semantic opposites "
                        f"or same-domain verbs that take a DIFFERENT complement structure (e.g., V + [sb] + [sth], "
                        f"or V + [obj] + another preposition). Do NOT propose near-synonyms of '{e['base_w']}' and "
                        f"NEVER propose verbs that can take '{_vp}' after an object."
                    )
                    item_d["syntax_note"] = f"{item_d['syntax_note']} {_cxn_note}" if item_d.get("syntax_note") else _cxn_note
            elif e["pos"] in ("prep", "conj"):
                item_d["syntax_note"] = "Prepositions/conjunctions only (no conjunctive adverbs)."
            elif e["pos"] == "prep_phrase":
                item_d["pos"] = "phrase"
                wc = int(e.get("word_count") or len(str(e.get("base_w") or "").split()))
                item_d["syntax_note"] = (
                    f"Target is a {wc}-word preposition-headed English phrase/idiom. EVERY candidate 'word' MUST be a "
                    f"real, standard {wc}-word preposition-headed English phrase (starting with a preposition, NOT ending "
                    f"with a dangling preposition like 'of/to/with/for/in/on/at/by') that fits the EXACT syntactic slot "
                    f"in slot_sentence with a mutually exclusive meaning (never a synonym)."
                )
            if re.search(
                r"\b(?:cannot|can't|couldn't|could\s+not|not|never)\s+_{2,}",
                str(e.get("slot_sentence") or ""),
                re.I,
            ):
                neg_note = (
                    "Slot is directly negated; choose \"opposite\" candidates that invert the NEGATED "
                    "meaning in context (avoid words that flip into the same negative polarity)."
                )
                item_d["syntax_note"] = (
                    f"{item_d['syntax_note']} {neg_note}" if item_d.get("syntax_note") else neg_note
                )
            if e.get("is_hyphen_target"):
                hyphen_note = (
                    "Target is a hyphenated compound; EVERY proposed distractor MUST also be a real "
                    "hyphenated English compound matching pos (containing '-') to preserve morphological symmetry."
                )
                item_d["syntax_note"] = (
                    f"{item_d['syntax_note']} {hyphen_note}" if item_d.get("syntax_note") else hyphen_note
                )
            payload_items.append(item_d)

        items_json = (
            "[\n"
            + ",\n".join("  " + json.dumps(it, ensure_ascii=False) for it in payload_items)
            + "\n]"
        )
        cand_count = 8
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _USER_PROMPT_TEMPLATE.format(
                    passage_level=eff_p_lvl,
                    batch_band=batch_band,
                    items_json=items_json,
                    cand_count=cand_count,
                ),
            },
        ]
        if self.llm_client is not None:
            resp = self.llm_client(messages)
        else:
            from librarian.llm import LLMClient

            resp = LLMClient().chat(
                messages,
                task_name="lexical_distractor_propose",
                json_mode=True,
                skip_log=skip_log,
            )
        if isinstance(resp, str):
            resp = self._parse_or_salvage_json(resp)
        if capture_trace is not None:
            capture_trace.append(
                {
                    "payload_items": payload_items,
                    "response": resp,
                    "passage_level": eff_p_lvl,
                    "batch_band": batch_band,
                }
            )
        return resp

    def _soft_cefr_tier1_distance(
        self,
        surface: str,
        lookup_w: str,
        base_w: str,
        pos: str,
        eff_passage: Optional[str],
    ) -> Optional[int]:
        """Return CEFR distance for clean Tier-1 soft backfill candidates, or None if hard-rejected."""
        if pos in ("prep", "conj"):
            return None
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return None
        c_low = str(surface or "").strip().lower()
        t_low = str(base_w or "").strip().lower()
        if not c_low or len(c_low) > max(11, len(t_low) + 4):
            return None
        if c_low in getattr(self.engine, "_REGISTER_BANNED_WORDS", ()):
            return None
        if c_low in getattr(self.engine, "_ANCHOR_STOPWORDS", ()):
            return None
        if hasattr(self.engine, "_obscure_affix_forms"):
            for probe in self.engine._obscure_affix_forms(c_low):
                if probe.endswith(("ableness", "lessness", "icalness", "fulness")):
                    return None
        ent = self.engine.get_ldoce_entry(lookup_w) if hasattr(self.engine, "get_ldoce_entry") else None
        if not (isinstance(ent, dict) and (ent.get("core_level") or ent.get("freq_tags") or ent.get("is_awl"))):
            return None
        c_lvl = (
            self.engine.get_word_pos_cefr(lookup_w, pos)
            if hasattr(self.engine, "get_word_pos_cefr")
            else None
        )
        if not c_lvl and hasattr(self.engine, "_lexicon_profile"):
            c_lvl = self.engine._lexicon_profile(lookup_w)[2]
        c_lvl_u = str(c_lvl or "").strip().upper()
        if c_lvl_u not in _CEFR_RANK:
            return None
        base_rank = _CEFR_RANK.get(str(eff_passage or "B2").strip().upper(), 4)
        c_rank = _CEFR_RANK[c_lvl_u]
        if base_rank <= 2:
            if c_rank >= 5:
                return None
            if c_rank == 4 and not (ent.get("core_level") in (1, 2) or ent.get("freq_tags")):
                return None
        elif c_rank > min(6, base_rank + 2):
            return None
        return abs(c_rank - base_rank)

    def _filter_prep_phrase_candidates(
        self,
        raw_siblings: List[Any],
        entry: Dict[str, Any],
        banned: Set[str],
        passage_level: Optional[str],
    ) -> List[str]:
        tw_low = str(entry.get("target_word") or entry.get("base_w") or "").strip().lower()
        target_wc = int(entry.get("word_count") or len(tw_low.split()))
        quote = str(entry.get("quote") or entry.get("slot_sentence") or "")
        eff_passage = str(passage_level or entry.get("cefr") or "B2").strip().upper()
        p_rank = _CEFR_RANK.get(eff_passage, 4)
        phrase_index = (
            self.engine._get_phrase_index()
            if hasattr(self.engine, "_get_phrase_index")
            else {}
        )
        seen_norms: Set[str] = set()
        opp_survivors: List[str] = []
        orth_survivors: List[str] = []
        rejected_dk: Set[str] = set()

        for sib in raw_siblings:
            raw_w = sib.get("word", "") if isinstance(sib, dict) else str(sib)
            raw_role = str(sib.get("role") or "").strip().lower() if isinstance(sib, dict) else ""
            if isinstance(sib, dict) and _DISTINCTION_SELF_CONFESS_RE.search(str(sib.get("distinction") or "")):
                continue
            w_clean = re.sub(r"\s+", " ", str(raw_w).strip().lower())
            if not re.fullmatch(r"[a-z]+(?:[ '\-][a-z]+)+", w_clean):
                continue
            c_words = w_clean.split()
            if len(c_words) != target_wc:
                continue
            if w_clean in seen_norms or w_clean == tw_low or w_clean in banned:
                continue
            seen_norms.add(w_clean)

            # Head preposition symmetry + no dangling trailing preposition
            if c_words[0] not in _PREP_PHRASE_HEADS:
                continue
            if c_words[-1] in _DANGLING_TAIL_PREPS:
                continue

            # Dictionary attestation gate
            attested = bool(
                w_clean in phrase_index
                or (hasattr(self.engine, "is_attested_phrase") and self.engine.is_attested_phrase(w_clean))
                or (hasattr(self.engine, "get_ldoce_entry") and self.engine.get_ldoce_entry(w_clean) is not None)
                or (hasattr(self.engine, "_get_ote_thesaurus_entries") and bool(self.engine._get_ote_thesaurus_entries(w_clean)))
            )
            if not attested:
                continue

            if hasattr(self.engine, "is_inappropriate_phrase") and self.engine.is_inappropriate_phrase(w_clean):
                continue

            if p_rank <= 3 and hasattr(self.engine, "get_word_cefr"):
                if any(
                    cw.isalpha() and _CEFR_RANK.get(str(self.engine.get_word_cefr(cw) or "A1").upper(), 1) >= 5
                    for cw in c_words
                ):
                    continue

            if hasattr(self.engine, "double_key_collision"):
                hit, _reason = self.engine.double_key_collision(tw_low, w_clean, pos="phrase", quote=quote)
                if hit:
                    rejected_dk.add(w_clean)
                    continue

            if raw_role == "opposite":
                opp_survivors.append(w_clean)
            else:
                orth_survivors.append(w_clean)

        entry["_rejected_dk"] = rejected_dk
        return (opp_survivors + orth_survivors)[:3]

    def _filter_candidates(
        self,
        raw_siblings: List[Any],
        entry: Dict[str, Any],
        banned: Set[str],
        batch_used: Counter,
        passage_level: Optional[str],
        allow_soft_cefr: bool = True,
    ) -> List[str]:
        pos = entry["pos"]
        if pos == "prep_phrase":
            return self._filter_prep_phrase_candidates(raw_siblings, entry, banned, passage_level)
        base_w = entry["base_w"]
        tw_low = entry["target_word"].lower()
        is_plural = entry["is_plural"]
        anchor = entry["anchor"]
        anchor_type = entry["anchor_type"]
        quote = entry["quote"]
        eff_passage = passage_level or entry["cefr"]
        pred_only = self._predicative_only_adjs() if pos == "adj" else set()
        vtag = entry.get("vtag", "VB")

        scalar_advs: Set[str] = set()
        if pos == "adv":
            grad = get_gradability_rules() or {}
            extreme_adjs = {
                str(x).strip().lower()
                for x in (grad.get("extreme_limit_adjectives") or grad.get("non_gradable_extreme_adjs") or [])
            }
            slot_tokens = set(re.findall(r"[a-z]+", str(entry.get("frame") or "").lower()))
            if slot_tokens & extreme_adjs:
                scalar_advs = {str(x).strip().lower() for x in (grad.get("scalar_degree_adverbs") or [])}

        try:
            target_syns = {str(s).strip().lower() for s in (self.engine.get_synonyms(base_w, pos=pos) or ())}
        except TypeError:
            target_syns = {str(s).strip().lower() for s in (self.engine.get_synonyms(base_w) or ())}
        target_1hop_syns: Set[str] = set(target_syns)
        if (
            pos in ("noun", "verb", "adj", "adv")
            and hasattr(self.engine, "get_ldoce_thesaurus")
            and not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
        ):
            try:
                _t_th_pos = {"adj": "adj", "adv": "adv"}.get(pos, pos)
                for _th in (self.engine.get_ldoce_thesaurus(base_w, pos=_t_th_pos) or ()):
                    if isinstance(_th, dict):
                        _tw_s = str(_th.get("word") or "").strip().lower()
                        if _tw_s and " " not in _tw_s:
                            target_1hop_syns.add(_tw_s)
            except Exception:
                pass
        target_ants: Set[str] = set()
        if hasattr(self.engine, "get_antonyms"):
            try:
                target_ants.update(
                    str(a).strip().lower() for a in (self.engine.get_antonyms(base_w, pos=pos) or ()) if a
                )
            except Exception:
                pass
        if (
            hasattr(self.engine, "get_pedlex_and_oxford_synonyms_antonyms")
            and not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
        ):
            try:
                _ped_syns, _ped_ants = self.engine.get_pedlex_and_oxford_synonyms_antonyms(
                    base_w,
                    pos=pos,
                    definition=entry.get("sense_gloss") or entry.get("definition"),
                    quote=quote,
                )
                target_syns.update(str(s).strip().lower() for s in (_ped_syns or ()) if s)
                target_1hop_syns.update(str(s).strip().lower() for s in (_ped_syns or ()) if s)
                target_ants.update(str(a).strip().lower() for a in (_ped_ants or ()) if a)
            except Exception:
                pass
        fw_syn_groups = (
            getattr(self.engine, "_FUNCTION_WORD_SYNONYM_GROUPS", ())
            if pos in ("prep", "conj")
            else ()
        )

        syntax_mode = entry.get("syntax_mode")
        syntax_prep = entry.get("syntax_prep")
        target_is_adv_prep_verb = bool(
            pos == "verb" and syntax_mode == "prep" and self._verb_has_adv_prep(base_w)
        )
        entry["_target_is_adv_prep_verb"] = target_is_adv_prep_verb
        cxn_trap_set: Set[str] = set()
        if syntax_mode in ("gerund", "to_inf") and hasattr(self.engine, "get_cxn_banned_words"):
            try:
                grp = "V_INF_ONLY" if syntax_mode == "gerund" else "V_GERUND_ONLY"
                cxn_trap_set = {str(x).strip().lower() for x in (self.engine.get_cxn_banned_words([grp]) or ())}
            except Exception:
                cxn_trap_set = set()

        survivors: List[str] = []
        survivor_records: List[Tuple[str, str, str]] = []
        tier1_records: List[Tuple[int, int, str, str, str, Set[str]]] = []
        rejected_dk: Set[str] = set()
        has_explicit_roles = any(
            isinstance(sib, dict)
            and str(sib.get("role") or "").strip().lower() in ("opposite", "orthogonal", "valency_trap")
            for sib in raw_siblings
        )
        llm_roles = [
            str(sib.get("role") or "").strip().lower()
            for sib in raw_siblings
            if isinstance(sib, dict) and not sib.get("_symbolic_vi_trap") and not sib.get("_symbolic_prep_trap")
        ]
        all_llm_valency_trap = bool(llm_roles) and all(r == "valency_trap" for r in llm_roles)
        seen_norms: Set[str] = set()
        survivor_syns: Set[str] = set()

        frame_banned: Set[str] = set()
        if pos in ("noun", "verb", "adj", "adv") and entry.get("frame"):
            frame_raw = re.sub(r"\[[^\]]*\]", " ", str(entry.get("frame") or ""))
            for ft in re.findall(r"\b[a-z]{2,}\b", frame_raw.lower()):
                frame_banned.add(ft)
                lem_ft = (self.engine.lemma_of(ft) or "").strip().lower()
                if lem_ft and len(lem_ft) >= 2:
                    frame_banned.add(lem_ft)

        is_hyphen_target = bool(entry.get("is_hyphen_target"))
        for orig_idx, sib in enumerate(raw_siblings):
            raw_w = sib.get("word", "") if isinstance(sib, dict) else str(sib)
            raw_role = str(sib.get("role") or "").strip().lower() if isinstance(sib, dict) else ""
            is_sym_vi_trap = bool(isinstance(sib, dict) and sib.get("_symbolic_vi_trap"))
            is_sym_prep_trap = bool(isinstance(sib, dict) and sib.get("_symbolic_prep_trap"))
            if raw_role not in ("opposite", "orthogonal", "valency_trap"):
                raw_role = ""
            if (
                isinstance(sib, dict)
                and raw_role != "valency_trap"
                and _DISTINCTION_SELF_CONFESS_RE.search(str(sib.get("distinction") or ""))
            ):
                continue
            w_raw = str(raw_w).strip().lower()
            if is_hyphen_target:
                if not re.fullmatch(r"[a-z]+-[a-z]+(?:-[a-z]+)*", w_raw):
                    continue
                w_clean = w_raw
                lookup_w = (
                    w_clean
                    if self._is_ldoce_pos(w_clean, pos)
                    else (w_clean.replace("-", "") if self._is_ldoce_pos(w_clean.replace("-", ""), pos) else "")
                )
                if not lookup_w:
                    continue
            else:
                if not re.fullmatch(r"[a-z]+", w_raw):
                    continue
                w_clean = self._normalize_uk_spelling(w_raw, pos=pos)
                if not self._is_ldoce_pos(w_clean, pos):
                    continue
                lookup_w = w_clean

            if (
                w_clean in seen_norms
                or w_clean in (base_w, tw_low)
                or lookup_w in (base_w, tw_low)
                or w_clean in banned
                or lookup_w in banned
                or w_clean in frame_banned
                or lookup_w in frame_banned
            ):
                continue
            if (
                self.engine.are_same_word_family(base_w, lookup_w)
                or self.engine.shares_derivational_root(base_w, lookup_w)
            ):
                continue
            if target_is_adv_prep_verb and self._verb_has_adv_prep(lookup_w):
                continue
            if any(
                self.engine.are_same_word_family(lookup_w, prev_w)
                or self.engine.shares_derivational_root(lookup_w, prev_w)
                for prev_w in seen_norms
            ):
                continue

            if pos == "noun":
                countability = entry["countability"]
                is_u = bool(self.engine._is_primarily_uncountable_noun(lookup_w))
                is_c = bool(self.engine._is_primarily_countable_noun(lookup_w))
                if countability == "uncountable" and is_c and not is_u:
                    continue
                if countability == "countable" and not entry.get("allows_uncountable") and is_u and not is_c:
                    continue
                if is_plural and not self.engine.can_pluralize_noun_distractor(lookup_w):
                    continue
                if (
                    not is_plural
                    and hasattr(self.engine, "is_morphological_plural_noun")
                    and self.engine.is_morphological_plural_noun(lookup_w)
                ):
                    continue
                surface = self.engine.pluralize_noun(w_clean) if is_plural else w_clean
            elif pos == "adj":
                if entry.get("position") == "attributive" and lookup_w in pred_only:
                    continue
                surface = w_clean
            elif pos == "adv":
                if scalar_advs and lookup_w in scalar_advs:
                    continue
                surface = w_clean
            elif pos in ("prep", "conj"):
                surface = w_clean
            else:
                if syntax_mode != "prep" and not is_sym_vi_trap:
                    can_t, can_i = self._verb_transitivity_flags(lookup_w)
                    if entry.get("transitivity") == "transitive" and not can_t:
                        continue
                    if entry.get("transitivity") == "intransitive" and not can_i:
                        continue
                if vtag in ("VBD", "VBG", "VBN", "VBZ"):
                    base_cand = (
                        self.engine._surface_lemma(lookup_w)
                        if hasattr(self.engine, "_surface_lemma")
                        else lookup_w
                    )
                    if base_cand and base_cand != lookup_w:
                        re_inf = self.engine._inflect_verb(base_cand, vtag)
                        if (re_inf or "").lower() == lookup_w.lower():
                            inf_form = lookup_w
                        else:
                            inf_form = re_inf
                    else:
                        inf_form = self.engine._inflect_verb(lookup_w, vtag)
                    if tw_low.endswith(("ed", "ing", "s")) and (not inf_form or inf_form.lower() == (base_cand or lookup_w).lower()):
                        continue
                    surface = inf_form or w_clean
                    if surface.lower() != lookup_w.lower() and hasattr(self.engine, "is_attested_form"):
                        if not self.engine.is_attested_form(surface):
                            continue
                else:
                    surface = w_clean

            surf_low = surface.lower()
            if surf_low in (base_w, tw_low) or surf_low in banned or surf_low in frame_banned or batch_used[surf_low] >= 2:
                continue

            soft_dist: Optional[int] = None
            if pos in ("prep", "conj"):
                if not self._is_prep_conj_cefr_ok(surface, base_w, eff_passage):
                    continue
            else:
                try:
                    _cefr_ok = self.engine.is_cefr_compliant_distractor(
                        surface, base_w, passage_level=eff_passage, pos=pos
                    )
                except TypeError:
                    _cefr_ok = self.engine.is_cefr_compliant_distractor(
                        surface, base_w, passage_level=eff_passage
                    )
                if not _cefr_ok:
                    if not allow_soft_cefr:
                        continue
                    soft_dist = self._soft_cefr_tier1_distance(
                        surface, lookup_w, base_w, pos, eff_passage
                    )
                    if soft_dist is None:
                        continue

            if (
                pos == "verb"
                and syntax_mode == "v_obj_pp"
                and syntax_prep
                and (
                    (hasattr(self.engine, "is_ditransitive_prep_verb") and self.engine.is_ditransitive_prep_verb(lookup_w, syntax_prep))
                    or self._word_takes_prep(lookup_w, "verb", syntax_prep)
                )
            ):
                rejected_dk.add(lookup_w)
                rejected_dk.add(w_clean)
                rejected_dk.add(surf_low)
                continue

            is_verified_valency_trap = is_sym_vi_trap or is_sym_prep_trap
            if syntax_mode == "v_obj_pp":
                is_verified_valency_trap = False
            if not is_verified_valency_trap and syntax_mode == "prep" and syntax_prep:
                if target_is_adv_prep_verb:
                    can_t_vt, can_i_vt = self._verb_transitivity_flags(lookup_w)
                    is_verified_valency_trap = bool(
                        can_t_vt and not can_i_vt and not self._word_takes_prep(lookup_w, pos, syntax_prep)
                    )
                else:
                    is_verified_valency_trap = (
                        not self._word_takes_prep(lookup_w, pos, syntax_prep)
                        and self._has_competing_valency(lookup_w, pos, syntax_prep)
                        and not (pos == "verb" and self._verb_has_adv_prep(lookup_w))
                        and not (pos == "adj" and syntax_prep == "to")
                    )
            elif not is_verified_valency_trap and syntax_mode in ("gerund", "to_inf"):
                is_verified_valency_trap = lookup_w in cxn_trap_set
            elif not is_verified_valency_trap and syntax_mode == "noun_to_inf":
                _dk_fr = str(entry.get("frame") or "")
                _dk_q = (
                    re.sub(r"\[verb\]", "do", _dk_fr.replace("____", base_w), flags=re.I)
                    if _dk_fr and "____" in _dk_fr
                    else None
                ) or quote
                is_verified_valency_trap = not self.engine.double_key_collision(
                    base_w, lookup_w, "to_inf", "to_inf", pos="noun", quote=_dk_q
                )[0]
            # A candidate labeled 'valency_trap' is semantically near-synonymous by the LLM's own declaration;
            # if PedLex shows it actually takes the slot's preposition/construction (e.g. 'associate' on
            # 'interlink ... with'), it is a guaranteed double-key and must be dropped unconditionally.
            if raw_role == "valency_trap" and not is_verified_valency_trap:
                if all_llm_valency_trap:
                    raw_role = "orthogonal"
                else:
                    rejected_dk.add(lookup_w)
                    rejected_dk.add(w_clean)
                    rejected_dk.add(surf_low)
                    continue

            try:
                cand_syns = {str(s).strip().lower() for s in (self.engine.get_synonyms(lookup_w, pos=pos) or ())}
            except TypeError:
                cand_syns = {str(s).strip().lower() for s in (self.engine.get_synonyms(lookup_w) or ())}
            if is_sym_vi_trap:
                allow_syn_bypass = True
            elif is_verified_valency_trap:
                if (pos == "noun" and syntax_prep == "of") or (pos == "adj" and syntax_prep == "to"):
                    allow_syn_bypass = False
                elif pos == "noun" and syntax_prep == "for":
                    allow_syn_bypass = (
                        not self._is_noun_artifact(base_w)
                        and self._has_competing_valency(lookup_w, pos, syntax_prep)
                    )
                elif pos in ("noun", "adj", "verb") and syntax_prep:
                    allow_syn_bypass = self._has_competing_valency(lookup_w, pos, syntax_prep) and not (
                        pos == "verb" and self._verb_has_adv_prep(lookup_w)
                    )
                else:
                    allow_syn_bypass = True
            else:
                allow_syn_bypass = False
            if (lookup_w in target_syns or base_w in cand_syns) and not allow_syn_bypass:
                continue
            oald_peer_syns: Set[str] = set()
            if (
                hasattr(self.engine, "get_ldoce_thesaurus")
                and not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
            ):
                try:
                    _th_pos = {"adj": "adj", "adv": "adv"}.get(pos, pos)
                    for _th in (self.engine.get_ldoce_thesaurus(lookup_w, pos=_th_pos) or ()):
                        if isinstance(_th, dict):
                            _tw_s = str(_th.get("word") or "").strip().lower()
                            if _tw_s and " " not in _tw_s:
                                oald_peer_syns.add(_tw_s)
                except Exception:
                    pass
            if (
                pos in ("noun", "verb", "adj", "adv")
                and hasattr(self.engine, "_get_ote_thesaurus_entries")
                and not (hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled())
            ):
                try:
                    _ote_pos_target = {"adj": "adjective", "adv": "adverb"}.get(pos, pos)
                    for _ote_blk in (self.engine._get_ote_thesaurus_entries(lookup_w) or ()):
                        if not isinstance(_ote_blk, dict):
                            continue
                        _bp = str(_ote_blk.get("pos") or "").strip().lower()
                        if _bp and _bp != _ote_pos_target:
                            continue
                        _senses = _ote_blk.get("senses") or []
                        if not _senses or not isinstance(_senses[0], dict):
                            continue
                        _s0 = _senses[0]
                        for _sw in list(_s0.get("core_synonyms") or []) + list((_s0.get("synonyms") or [])[:8]):
                            _sw_c = str(_sw).strip().lower()
                            if _sw_c and " " not in _sw_c:
                                oald_peer_syns.add(_sw_c)
                except Exception:
                    pass
            sib_syns = cand_syns | oald_peer_syns
            if not is_sym_prep_trap and (lookup_w in survivor_syns or bool(sib_syns & seen_norms)):
                continue
            # 1-hop synonym overlap gate: block 2nd-degree near-synonyms (e.g. perspective <-> opinion via view).
            # For polysemous core words (POS-filtered len >= 15), require >= 2 shared bridges to avoid single secondary-sense false kills.
            if (
                pos in ("noun", "verb", "adj", "adv")
                and not is_verified_valency_trap
                and raw_role != "opposite"
                and lookup_w not in target_ants
                and w_clean not in target_ants
            ):
                _ov_1hop = (target_1hop_syns - {base_w, lookup_w}) & (sib_syns - {base_w, lookup_w})
                _min_ov = 2 if len(target_1hop_syns) >= 15 else 1
                if len(_ov_1hop) >= _min_ov:
                    continue

            dk_anchor = anchor
            dk_anchor_type = anchor_type
            frame_str = str(entry.get("frame") or "")
            if pos == "noun" and anchor_type != "to_inf" and frame_str and _VERB_TO_INF_RE.search(frame_str):
                dk_anchor = "to_inf"
                dk_anchor_type = "to_inf"
            dk_quote = (
                re.sub(r"\[verb\]", "do", frame_str.replace("____", base_w), flags=re.I)
                if frame_str and "____" in frame_str
                else None
            ) or quote
            if not is_sym_vi_trap and not is_sym_prep_trap:
                dk_def = entry.get("sense_gloss") or entry.get("definition")
                collides, dk_reason = self.engine.double_key_collision(
                    base_w,
                    lookup_w,
                    dk_anchor,
                    dk_anchor_type,
                    pos=pos,
                    quote=dk_quote,
                    definition=dk_def,
                )
                if collides:
                    _allow_cxn_share = (
                        syntax_mode in ("gerund", "to_inf")
                        and dk_reason == "double_key_pattern"
                        and (raw_role in ("opposite", "orthogonal") or lookup_w in target_ants or w_clean in target_ants)
                        and lookup_w not in target_syns
                        and base_w not in cand_syns
                    )
                    if not _allow_cxn_share:
                        rejected_dk.add(lookup_w)
                        rejected_dk.add(w_clean)
                        rejected_dk.add(surf_low)
                        continue

            if is_verified_valency_trap:
                eff_role = "valency_trap"
            elif lookup_w in target_ants or w_clean in target_ants:
                eff_role = "opposite"
            elif raw_role in ("opposite", "orthogonal"):
                eff_role = raw_role
            else:
                eff_role = "orthogonal" if (has_explicit_roles or syntax_mode) else ""

            if soft_dist is not None:
                tier1_records.append((soft_dist, orig_idx, w_clean, surface, eff_role, sib_syns))
                continue

            seen_norms.add(w_clean)
            survivor_syns.add(w_clean)
            survivor_syns.update(sib_syns)
            for _sg in fw_syn_groups:
                if w_clean in _sg:
                    survivor_syns.update(_sg)
            survivors.append(surface)
            survivor_records.append((w_clean, surface, eff_role))

        entry["_rejected_dk"] = rejected_dk

        def _append_tier1_backfill(result: List[str]) -> List[str]:
            if len(result) >= 3 or not tier1_records:
                return result[:3]
            if syntax_mode in ("prep", "gerund", "to_inf", "noun_to_inf"):
                have_roles = {r for _, s, r in survivor_records if s in result}
                def _role_prio(role: str) -> int:
                    if role == "valency_trap" and "valency_trap" not in have_roles:
                        return 0
                    if role == "opposite" and "opposite" not in have_roles:
                        return 0
                    if role == "valency_trap":
                        return 1
                    if role == "opposite":
                        return 2
                    return 3
                ordered_t1 = sorted(tier1_records, key=lambda item: (item[0], _role_prio(item[4]), item[1]))
            else:
                ordered_t1 = sorted(tier1_records, key=lambda item: (item[0], item[1]))
            used_res = {s.lower() for s in result}
            for _dist, _idx, w_c, surf, _r, s_syns in ordered_t1:
                if len(result) >= 3:
                    break
                if surf.lower() in used_res or w_c in seen_norms or w_c in survivor_syns:
                    continue
                if s_syns & seen_norms:
                    continue
                if any(
                    self.engine.are_same_word_family(w_c, prev_w)
                    or self.engine.shares_derivational_root(w_c, prev_w)
                    for prev_w in seen_norms
                ):
                    continue
                result.append(surf)
                used_res.add(surf.lower())
                seen_norms.add(w_c)
                survivor_syns.add(w_c)
                survivor_syns.update(s_syns)
            return result[:3]

        # Unified 1+2 Assembly
        # Branch A: Hard syntax/valency slots -> 1 opposite + 2 verified valency_trap (backfill orthogonal -> opposite)
        if syntax_mode in ("prep", "gerund", "to_inf", "noun_to_inf") and (survivors or tier1_records):
            traps = [s for _, s, r in survivor_records if r == "valency_trap"]
            opps = [s for _, s, r in survivor_records if r == "opposite"]
            if syntax_mode == "prep" and syntax_prep:
                orthos_safe = [
                    s for w_c, s, r in survivor_records
                    if r not in ("valency_trap", "opposite")
                    and not self._word_takes_prep(w_c, pos, syntax_prep)
                ]
                orthos_prep = [
                    s for w_c, s, r in survivor_records
                    if r not in ("valency_trap", "opposite")
                    and self._word_takes_prep(w_c, pos, syntax_prep)
                ]
                orthos = orthos_safe + orthos_prep
            else:
                orthos = [s for _, s, r in survivor_records if r not in ("valency_trap", "opposite")]
            if len(traps) < 2:
                used_surf_lows = {s.lower() for s in survivors}
                for sym_t in entry.get("symbolic_valency_traps") or ():
                    st_low = sym_t.lower()
                    if (
                        st_low not in used_surf_lows
                        and st_low not in seen_norms
                        and st_low not in banned
                        and st_low not in frame_banned
                        and not (target_is_adv_prep_verb and self._verb_has_adv_prep(st_low))
                    ):
                        traps.append(sym_t)
                        used_surf_lows.add(st_low)
                        if len(traps) >= 2:
                            break
            blended: List[str] = []
            if opps:
                blended.append(opps.pop(0))
            elif orthos:
                blended.append(orthos.pop(0))
            while traps and len(blended) < 3:
                blended.append(traps.pop(0))
            if target_is_adv_prep_verb:
                while opps and len(blended) < 3:
                    blended.append(opps.pop(0))
            while orthos and len(blended) < 3:
                blended.append(orthos.pop(0))
            while opps and len(blended) < 3:
                blended.append(opps.pop(0))
            return _append_tier1_backfill(blended[:3])

        # Branch B: Pure semantic slots -> preserve LLM best-to-weakest ranking, then Tier-1 soft CEFR backfill
        return _append_tier1_backfill(survivors[:3])

    def _collect_symbolic_branch_a_seeds(
        self,
        entry: Dict[str, Any],
        banned: Set[str],
        batch_used: Counter,
        passage_level: Optional[str],
    ) -> Tuple[List[str], Dict[str, str]]:
        """Pre-screen Branch A (`prep`, `gerund`, `to_inf`) symbolic pool: traps + `symbolic_antonym`."""
        if entry.get("pos") == "prep_phrase":
            return [], {}
        s_mode = entry.get("syntax_mode")
        if s_mode in ("gerund", "to_inf") and entry.get("pos") == "verb" and not entry.get("is_hyphen_target"):
            if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
                return [], {}
            base_w = entry["base_w"]
            sense_def = entry.get("sense_gloss") or entry.get("definition")
            quote = entry.get("quote") or ""
            ped_syns, ped_ants = (
                self.engine.get_pedlex_and_oxford_synonyms_antonyms(
                    base_w, pos="verb", definition=sense_def, quote=quote
                )
                if hasattr(self.engine, "get_pedlex_and_oxford_synonyms_antonyms")
                else ([], [])
            )
            rel_syns = {str(x).strip().lower() for x in (ped_syns or ()) if x}
            cxn_grp = "V_INF_ONLY" if s_mode == "gerund" else "V_GERUND_ONLY"
            cxn_trap_set = (
                {str(x).strip().lower() for x in (self.engine.get_cxn_banned_words([cxn_grp]) or ())}
                if hasattr(self.engine, "get_cxn_banned_words")
                else set()
            )
            raw_pool_cxn: List[Dict[str, Any]] = []
            raw_mech_cxn: Dict[str, str] = {}
            for _tw in sorted(rel_syns & cxn_trap_set):
                if _tw.isalpha() and _tw != base_w and " " not in _tw:
                    raw_pool_cxn.append({"word": _tw, "role": "valency_trap"})
                    raw_mech_cxn[_tw] = "symbolic_cxn_trap"
            for _aw in sorted({str(x).strip().lower() for x in (ped_ants or ()) if x}):
                if _aw.isalpha() and _aw != base_w and " " not in _aw and _aw not in raw_mech_cxn:
                    raw_pool_cxn.append({"word": _aw, "role": "opposite"})
                    raw_mech_cxn[_aw] = "symbolic_antonym"
            if not raw_pool_cxn:
                return [], {}
            joint_surv_cxn = self._filter_candidates(raw_pool_cxn, entry, banned, batch_used, passage_level, allow_soft_cefr=False)
            capped_cxn: List[str] = []
            capped_cxn_mechs: Dict[str, str] = {}
            seen_cxn_types: Set[str] = set()
            for sw in joint_surv_cxn:
                sl = sw.lower()
                s_lem = (self.engine.lemma_of(sl) or sl).strip().lower()
                mech = raw_mech_cxn.get(sl) or raw_mech_cxn.get(s_lem) or "symbolic_cxn_trap"
                m_bucket = "ant" if mech == "symbolic_antonym" else "trap"
                if m_bucket in seen_cxn_types:
                    continue
                seen_cxn_types.add(m_bucket)
                capped_cxn.append(sw)
                capped_cxn_mechs[sl] = mech
                if len(capped_cxn) >= 2:
                    break
            return capped_cxn, capped_cxn_mechs

        if s_mode != "prep" or entry.get("is_hyphen_target"):
            return [], {}
        syntax_prep = str(entry.get("syntax_prep") or "").strip().lower()
        pos = entry.get("pos")
        if not syntax_prep or pos not in ("noun", "adj", "verb"):
            return [], {}
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return [], {}
        if not hasattr(self.engine, "get_pedlex_and_oxford_synonyms_antonyms"):
            return [], {}

        base_w = entry["base_w"]
        sense_def = entry.get("sense_gloss") or entry.get("definition")
        quote = entry.get("quote") or ""
        try:
            _ped_syns, ped_ants = self.engine.get_pedlex_and_oxford_synonyms_antonyms(
                base_w, pos=pos, definition=sense_def, quote=quote
            )
        except Exception:
            return [], {}

        # Retire `symbolic_prep_trap` direct-synonym injection: dictionary preposition lists are
        # open-world and incomplete (e.g. `inadequate at`/`insufficient at`, `plea by`/`appeal by`),
        # so injecting direct synonyms on missing-prep evidence creates systematic double-keys.
        # Keep ONLY zero-double-key `symbolic_antonym` seeds (capped at <= 1) and keep
        # `_word_takes_prep()` strictly as a negative veto gate against LLM proposals.
        raw_pool: List[Dict[str, Any]] = []
        raw_mech_by_word: Dict[str, str] = {}
        for a in sorted({str(x).strip().lower() for x in (ped_ants or ()) if x}):
            if not a.isalpha() or a == base_w or " " in a or a in raw_mech_by_word:
                continue
            raw_pool.append({"word": a, "role": "opposite"})
            raw_mech_by_word[a] = "symbolic_antonym"

        if not raw_pool:
            return [], {}
        joint_surv = self._filter_candidates(raw_pool, entry, banned, batch_used, passage_level, allow_soft_cefr=False)
        if not joint_surv:
            return [], {}
        sw = joint_surv[0]
        return [sw], {sw.lower(): "symbolic_antonym"}

    def _collect_symbolic_branch_b_seeds(
        self,
        entry: Dict[str, Any],
        banned: Set[str],
        batch_used: Counter,
        passage_level: Optional[str],
    ) -> Tuple[List[str], Dict[str, str]]:
        """Pre-screen unified Branch B symbolic pool: platinum synform (<=1), vi-only traps (<=2), antonyms."""
        if entry.get("pos") == "prep_phrase" or entry.get("syntax_mode") or entry.get("is_hyphen_target"):
            return [], {}
        pos = entry.get("pos")
        if pos not in ("adj", "noun", "verb", "adv"):
            return [], {}
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return [], {}

        base_w = entry["base_w"]
        sense_def = entry.get("sense_gloss") or entry.get("definition")
        quote = entry.get("quote") or ""
        raw_pool: List[Dict[str, Any]] = []
        raw_mech_by_word: Dict[str, str] = {}

        # Source 1: Platinum same-POS homophone / IPA_d0-d1 synform (cap 1 survivor)
        if hasattr(self.engine, "get_platinum_synform_candidates"):
            try:
                syn_cands = self.engine.get_platinum_synform_candidates(
                    base_w, pos=pos, passage_level=passage_level, limit=3
                )
            except Exception:
                syn_cands = []
            if syn_cands:
                syn_surv = self._filter_candidates(
                    [{"word": s, "role": "orthogonal"} for s in syn_cands],
                    entry,
                    banned,
                    batch_used,
                    passage_level,
                    allow_soft_cefr=False,
                )[:1]
                for sw in syn_surv:
                    sw_lem = (self.engine.lemma_of(sw.lower()) or sw.lower()).strip().lower()
                    raw_pool.append({"word": sw, "role": "orthogonal"})
                    raw_mech_by_word[sw.lower()] = "symbolic_synform"
                    raw_mech_by_word[sw_lem] = "symbolic_synform"

        # Source 2: Active direct-object vt -> vi-only synonym valency traps (cap 2 survivors)
        frame = str(entry.get("frame") or "")
        is_passive_frame = bool(
            re.search(r"\b(?:be|am|is|are|was|were|been|being|get|got|gotten)\s+_{2,}\b", frame, re.I)
        )
        has_active_obj = bool(re.search(r"_{2,}\s+(?:\[|[a-z]+)", frame, re.I)) and not is_passive_frame
        if (
            pos == "verb"
            and entry.get("transitivity") == "transitive"
            and entry.get("vtag") != "VBN"
            and not entry.get("is_past_participle")
            and has_active_obj
        ):
            v_syns: Set[str] = set()
            if hasattr(self.engine, "get_pedlex_and_oxford_synonyms_antonyms"):
                try:
                    _syns, _ = self.engine.get_pedlex_and_oxford_synonyms_antonyms(
                        base_w, pos="v", definition=sense_def, quote=quote
                    )
                    v_syns.update(str(x).strip().lower() for x in (_syns or ()) if x)
                except Exception:
                    pass
            if hasattr(self.engine, "_get_ote_thesaurus_entries"):
                try:
                    for pb in (self.engine._get_ote_thesaurus_entries(base_w) or ()):
                        if pb.get("pos") == "verb":
                            for s_blk in (pb.get("senses") or ()):
                                for x in list(s_blk.get("core_synonyms") or ()) + list(s_blk.get("synonyms") or ())[:6]:
                                    xl = str(x).strip().lower()
                                    if xl.isalpha() and xl != base_w:
                                        v_syns.add(xl)
                except Exception:
                    pass
            vi_raw = []
            for sv in sorted(v_syns):
                if not sv.isalpha() or sv == base_w:
                    continue
                can_t, can_i = self._verb_transitivity_flags(sv)
                if can_i and not can_t:
                    vi_raw.append({"word": sv, "role": "valency_trap", "_symbolic_vi_trap": True})
            if vi_raw:
                vi_surv = self._filter_candidates(vi_raw, entry, banned, batch_used, passage_level, allow_soft_cefr=False)[:1]
                for vw in vi_surv:
                    vw_low = vw.lower()
                    vw_lem = (self.engine.lemma_of(vw_low) or vw_low).strip().lower()
                    if vw_low not in raw_mech_by_word:
                        # Map back to base lemma when inflected so _filter_candidates validates cleanly
                        cand_base = vw_lem if self._verb_transitivity_flags(vw_lem) == (False, True) else vw_low
                        raw_pool.append({"word": cand_base, "role": "valency_trap", "_symbolic_vi_trap": True})
                        raw_mech_by_word[vw_low] = "symbolic_vi_trap"
                        raw_mech_by_word[cand_base] = "symbolic_vi_trap"

        # Source 3: Symbolic antonyms (OALD + OLECT + OTE + opp_groups)
        if hasattr(self.engine, "get_pedlex_and_oxford_synonyms_antonyms"):
            try:
                _, ped_ants = self.engine.get_pedlex_and_oxford_synonyms_antonyms(
                    base_w, pos=pos, definition=sense_def, quote=quote
                )
            except Exception:
                ped_ants = []
            for a in (ped_ants or ()):
                al = str(a).strip().lower()
                if al and al not in raw_mech_by_word:
                    raw_pool.append({"word": al, "role": "opposite"})
                    raw_mech_by_word[al] = "symbolic_antonym"

        if not raw_pool:
            return [], {}
        joint_surv = self._filter_candidates(raw_pool, entry, banned, batch_used, passage_level, allow_soft_cefr=False)
        capped_seeds: List[str] = []
        seed_mech_map: Dict[str, str] = {}
        seen_mechs: Set[str] = set()
        for sw in joint_surv:
            sl = sw.lower()
            s_lem = (self.engine.lemma_of(sl) or sl).strip().lower()
            mech = raw_mech_by_word.get(sl) or raw_mech_by_word.get(s_lem) or "symbolic_antonym"
            if mech in seen_mechs:
                continue
            seen_mechs.add(mech)
            capped_seeds.append(sw)
            seed_mech_map[sl] = mech
            if len(capped_seeds) >= 2:
                break
        return capped_seeds, seed_mech_map

    def _collect_symbolic_antonym_seeds(
        self,
        entry: Dict[str, Any],
        banned: Set[str],
        batch_used: Counter,
        passage_level: Optional[str],
    ) -> List[str]:
        """Backward-compatible wrapper returning unified Branch B symbolic seed words."""
        seeds, _ = self._collect_symbolic_branch_b_seeds(entry, banned, batch_used, passage_level)
        return seeds

    @staticmethod
    def _apply_survivors(
        sk: Dict[str, Any],
        tw: str,
        pos: str,
        survivors: List[str],
        batch_used: Counter,
        rejected_dk: Optional[Set[str]] = None,
        symbolic_antonym_words: Optional[Set[str]] = None,
        symbolic_mech_map: Optional[Dict[str, str]] = None,
        skip_old_dist_fn: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[List[str], Dict[str, str]]:
        tw_low = tw.lower()
        old_dists = [
            str(o).strip()
            for o in (sk.get("prescribed_options") or [])
            if str(o).strip() and str(o).strip().lower() != tw_low
        ]
        for od in old_dists:
            od_low = od.lower()
            if batch_used[od_low] > 0:
                batch_used[od_low] -= 1

        old_mechs = sk.get("distractor_mechanisms") or {}
        final_dists: List[str] = list(survivors[:3])
        used_lows = {tw_low} | {d.lower() for d in final_dists}

        for od in old_dists:
            if len(final_dists) >= 3:
                break
            od_low = od.lower()
            if rejected_dk and od_low in rejected_dk:
                continue
            if skip_old_dist_fn and skip_old_dist_fn(od_low):
                continue
            if od_low not in used_lows:
                final_dists.append(od)
                used_lows.add(od_low)

        for d in final_dists:
            batch_used[d.lower()] += 1

        mech_tag = {
            "adj": "llm_adj_taxonomy",
            "adv": "llm_adv_taxonomy",
            "verb": "llm_verb_taxonomy",
            "prep": "llm_func_taxonomy",
            "conj": "llm_func_taxonomy",
            "prep_phrase": "llm_phrase_taxonomy",
        }.get(pos, "llm_noun_taxonomy")
        surv_lows = {s.lower() for s in survivors}
        sym_map = {k.lower(): v for k, v in (symbolic_mech_map or {}).items()}
        for s in (symbolic_antonym_words or ()):
            sym_map.setdefault(s.lower(), "symbolic_antonym")
        new_mechs = {
            d: (
                sym_map[d.lower()]
                if d.lower() in sym_map
                else (mech_tag if d.lower() in surv_lows else old_mechs.get(d, "symbolic_fallback"))
            )
            for d in final_dists
        }

        sk["prescribed_options"] = [tw] + final_dists
        sk["correct_answer_index"] = 0
        sk["distractor_mechanisms"] = new_mechs

        frame = str(sk.get("cloze_slot_frame") or "")
        if re.search(r"\b(?:a|an)\s+_{2,}\b", frame, re.I):
            all_4 = sk["prescribed_options"]
            has_v = any(str(w).strip()[:1].lower() in ("a", "e", "i", "o", "u") for w in all_4)
            has_c = any(str(w).strip()[:1].lower() not in ("a", "e", "i", "o", "u") for w in all_4)
            if has_v and has_c:
                frame = re.sub(r"\b(?:a|an)(\s+_{2,})\b", r"a(n)\1", frame, flags=re.I)
                sk["cloze_slot_frame"] = frame

        if isinstance(sk.get("micro_task"), str):
            mt = re.sub(
                r"(-\s*Prescribed Options:\s*)\[[^\]]*\]",
                rf"\1[{', '.join(sk['prescribed_options'])}]",
                sk["micro_task"],
            )
            if frame and sk.get("cloze_slot_frame"):
                mt = re.sub(
                    r"(-\s*Required Stem Frame:\s*).*",
                    rf"\1{sk['cloze_slot_frame']}",
                    mt,
                )
            sk["micro_task"] = mt

        return final_dists, new_mechs

    def _ensure_four_options(
        self,
        sk: Dict[str, Any],
        entry: Dict[str, Any],
        batch_used: Counter,
        rejected_dk: Optional[Set[str]] = None,
    ) -> None:
        """Backfill `sk['prescribed_options']` to 4 items if survivor/old filtering left < 3 distractors."""
        tw = str(entry.get("target_word") or sk.get("target_word") or "").strip()
        if not tw:
            return
        tw_low = tw.lower()
        opts = [str(o).strip() for o in (sk.get("prescribed_options") or [tw]) if str(o).strip()]
        final_dists = [o for o in opts if o.lower() != tw_low]
        if len(final_dists) >= 3:
            return
        if entry.get("pos") == "prep_phrase":
            if hasattr(self.engine, "generate_phrase_distractors"):
                used_lows = {tw_low} | {d.lower() for d in final_dists} | {str(x).lower() for x in (rejected_dk or ())}
                mechs = dict(sk.get("distractor_mechanisms") or {})
                for pd in self.engine.generate_phrase_distractors(tw, pos="phrase", count=6, exclude_words=used_lows):
                    if pd.lower() not in used_lows:
                        final_dists.append(pd)
                        used_lows.add(pd.lower())
                        mechs[pd] = "symbolic_phrase_fallback"
                        if len(final_dists) >= 3:
                            break
                sk["prescribed_options"] = [tw] + final_dists[:3]
                sk["correct_answer_index"] = 0
                sk["distractor_mechanisms"] = mechs
            return
        if not hasattr(self.engine, "get_corpus_fallback_candidates"):
            return

        pos = str(entry.get("pos") or "noun").strip().lower()
        base_w = str(entry.get("base_w") or tw_low).strip().lower()
        pos_ch = "v" if pos == "verb" else ("a" if pos == "adj" else ("r" if pos == "adv" else "n"))
        excl: Set[str] = (
            {tw_low, base_w}
            | {d.lower() for d in final_dists}
            | {str(x).lower() for x in (rejected_dk or ())}
            | {k for k, v in batch_used.items() if v > 0}
        )
        mechs = dict(sk.get("distractor_mechanisms") or {})
        fb_cands = self.engine.get_corpus_fallback_candidates(
            target_word=base_w,
            pos=pos_ch,
            target_count=16,
            exclude_words=excl,
            prefer_initial_vowel=None,
        )
        for cand in fb_cands:
            if len(final_dists) >= 3:
                break
            c_low = str(cand or "").strip().lower()
            if not c_low or c_low in excl:
                continue
            if entry.get("_target_is_adv_prep_verb") and self._verb_has_adv_prep(c_low):
                continue
            dk, _ = self.engine.double_key_collision(
                base_w,
                c_low,
                anchor=entry.get("anchor"),
                anchor_type=entry.get("anchor_type") or "collocation",
                pos=pos,
                quote=str(entry.get("quote") or ""),
            )
            if dk:
                continue
            surf = cand
            try:
                if pos == "verb":
                    v_tag = str(sk.get("verb_form_tag") or "").strip().upper()
                    if v_tag in ("VBD", "VBN", "VBG", "VBZ"):
                        surf = (
                            self.engine.verb_form_for_tag(c_low, v_tag)
                            or self.engine._inflect_verb(c_low, v_tag)
                            or cand
                        )
                    elif tw_low != base_w:
                        surf = self.engine.inflect_verb_like_target(c_low, tw, base_w) or cand
                elif pos == "noun" and tw_low != base_w:
                    surf = self.engine.pluralize_noun(c_low) or cand
            except Exception:
                surf = cand
            s_low = surf.lower()
            if not s_low or s_low in excl:
                continue
            final_dists.append(surf)
            excl.add(s_low)
            excl.add(c_low)
            batch_used[s_low] += 1
            mechs[surf] = "symbolic_fallback"

        sk["prescribed_options"] = [tw] + final_dists[:3]
        sk["correct_answer_index"] = 0
        sk["distractor_mechanisms"] = mechs
        if isinstance(sk.get("micro_task"), str):
            sk["micro_task"] = re.sub(
                r"(-\s*Prescribed Options:\s*)\[[^\]]*\]",
                rf"\1[{', '.join(sk['prescribed_options'])}]",
                sk["micro_task"],
            )

    def propose_for_skeletons(
        self,
        skeletons: List[Dict[str, Any]],
        *,
        passage_level: Optional[str] = None,
        batch_target_words: Optional[Set[str]] = None,
        enabled: Optional[bool] = None,
    ) -> int:
        """Populate top noun, adj, adv & pure-semantic verb distractors via one batched LLM proposal."""
        stats: Dict[str, Any] = {
            "status": "ok",
            "eligible_count": 0,
            "updated_count": 0,
            "full_llm_count": 0,
            "symbolic_fastpath_count": 0,
            "partial_fallback_words": [],
            "fallback_words": [],
            "error": None,
        }
        self.last_stats = stats

        if not skeletons:
            stats["status"] = "no_eligible"
            return 0
        if enabled is False:
            stats["status"] = "disabled"
            return 0
        if enabled is None:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                stats["status"] = "disabled"
                return 0
            if not bool(
                config.get(
                    "enable_llm_lexical_distractors",
                    config.get("enable_llm_noun_distractors", True),
                )
            ):
                stats["status"] = "disabled"
                logger.info("LexicalDistractorProposer disabled by config (using symbolic distractors).")
                return 0

        eligible = self._collect_eligible(skeletons, passage_level)
        stats["eligible_count"] = len(eligible)
        if not eligible:
            stats["status"] = "no_eligible"
            return 0

        banned = {str(w).strip().lower() for w in (batch_target_words or set()) if w}
        batch_used: Counter = Counter()
        for sk in skeletons:
            tw_low = str(sk.get("target_word") or "").strip().lower()
            for opt in sk.get("prescribed_options") or []:
                ol = str(opt).strip().lower()
                if ol and ol != tw_low:
                    batch_used[ol] += 1

        # Unified symbolic pre-screen: Branch A (`prep_trap` + `antonym`) vs Branch B (`synform` <=1, `vi_trap` <=2, `antonym`)
        updated = 0
        llm_needed: List[Dict[str, Any]] = []
        for entry in eligible:
            if entry.get("syntax_mode") in ("prep", "gerund", "to_inf"):
                sym_seeds, sym_mech_map = self._collect_symbolic_branch_a_seeds(
                    entry, banned, batch_used, passage_level
                )
            else:
                sym_seeds, sym_mech_map = self._collect_symbolic_branch_b_seeds(
                    entry, banned, batch_used, passage_level
                )
            entry["_sym_seeds"] = sym_seeds
            entry["_sym_mech_map"] = sym_mech_map
            llm_needed.append(entry)

        if not llm_needed:
            stats["updated_count"] = updated
            return updated

        by_id: Dict[int, List[Any]] = {}
        chunk_errors: List[str] = []
        chunk_traces: List[Dict[str, Any]] = []
        chunk_size = max(1, int(getattr(self, "MAX_BATCH_SIZE", 10)))
        chunks = [llm_needed[i : i + chunk_size] for i in range(0, len(llm_needed), chunk_size)]
        saw_dict = False
        t_start = datetime.datetime.now()
        for chunk in chunks:
            try:
                resp = self._call_llm(
                    chunk,
                    passage_level=passage_level,
                    skip_log=(self.llm_client is None),
                    capture_trace=chunk_traces,
                )
            except Exception as exc:
                chunk_errors.append(str(exc))
                continue
            if not isinstance(resp, dict):
                chunk_errors.append(f"expected dict, got {type(resp).__name__}")
                continue
            saw_dict = True
            for row in resp.get("items") or []:
                if isinstance(row, dict) and "id" in row:
                    try:
                        by_id[int(row["id"])] = list(row.get("siblings") or [])
                    except (TypeError, ValueError):
                        continue

        if self.llm_client is None and chunk_traces:
            t_end = datetime.datetime.now()
            try:
                from librarian.logger import log_task

                merged_payload = [
                    it for tr in chunk_traces for it in (tr.get("payload_items") or [])
                ]
                merged_items: List[Any] = []
                for tr in chunk_traces:
                    tr_resp = tr.get("response")
                    if isinstance(tr_resp, dict):
                        merged_items.extend(tr_resp.get("items") or [])
                tr0 = chunk_traces[0]
                items_json_merged = (
                    "[\n"
                    + ",\n".join("  " + json.dumps(it, ensure_ascii=False) for it in merged_payload)
                    + "\n]"
                )
                merged_user_prompt = _USER_PROMPT_TEMPLATE.format(
                    passage_level=tr0.get("passage_level") or "B2",
                    batch_band=tr0.get("batch_band") or ALLOWED_BAND_MAP["B2"],
                    items_json=items_json_merged,
                    cand_count=8,
                )
                log_task(
                    task_name="lexical_distractor_propose",
                    system_prompt=_SYSTEM_PROMPT,
                    user_prompt=merged_user_prompt,
                    response_text=json.dumps({"items": merged_items}, ensure_ascii=False, indent=2),
                    status="SUCCESS" if saw_dict else "FAILED",
                    mode="JSON_MODE",
                    duration=(t_end - t_start).total_seconds(),
                    start_time=t_start,
                    end_time=t_end,
                )
            except Exception as log_exc:
                logger.debug("Could not write consolidated lexical_distractor_propose log: %s", log_exc)

        if not saw_dict:
            fb_words = [str(e.get("target_word") or "") for e in llm_needed]
            err_msg = chunk_errors[0] if chunk_errors else "unknown error"
            is_invalid = err_msg.startswith("expected dict, got ")
            stats["status"] = "invalid_response" if is_invalid else "llm_error"
            stats["error"] = err_msg
            for e in llm_needed:
                sk = skeletons[e["sk_idx"]]
                sym_seeds = e.get("_sym_seeds") or []
                sym_mech_map = e.get("_sym_mech_map") or {}
                if sym_seeds:
                    self._apply_survivors(
                        sk,
                        e["target_word"],
                        e["pos"],
                        sym_seeds,
                        batch_used,
                        rejected_dk=e.get("_rejected_dk"),
                        symbolic_mech_map=sym_mech_map,
                    )
                    self._ensure_four_options(
                        sk, e, batch_used, rejected_dk=e.get("_rejected_dk")
                    )
                    stats["partial_fallback_words"].append(str(e.get("target_word") or ""))
                    sk["distractor_proposer_status"] = "llm_partial"
                    updated += 1
                else:
                    stats["fallback_words"].append(str(e.get("target_word") or ""))
                    sk["distractor_proposer_status"] = "symbolic_fallback"
            stats["updated_count"] = updated
            logger.warning(
                "LexicalDistractorProposer degraded to symbolic fallback (%s: %s) for %d/%d items: %s",
                stats["status"],
                err_msg,
                len(fb_words),
                len(eligible),
                fb_words,
            )
            return updated
        if chunk_errors:
            logger.warning(
                "LexicalDistractorProposer had %d/%d failing chunk(s): %s",
                len(chunk_errors),
                len(chunks),
                chunk_errors[0],
            )

        for entry in llm_needed:
            sk = skeletons[entry["sk_idx"]]
            tw = str(entry.get("target_word") or "")
            sym_seeds = entry.get("_sym_seeds") or []
            sym_mech_map = entry.get("_sym_mech_map") or {}
            raw_siblings = by_id.get(entry["id"]) or []
            if not raw_siblings and not sym_seeds:
                stats["fallback_words"].append(tw)
                sk["distractor_proposer_status"] = "symbolic_fallback"
                continue
            seed_dicts: List[Dict[str, Any]] = []
            for s in sym_seeds:
                sl = s.lower()
                mech = sym_mech_map.get(sl, "symbolic_antonym")
                if mech == "symbolic_vi_trap":
                    s_lem = (self.engine.lemma_of(sl) or sl).strip().lower()
                    cand_w = s_lem if self._verb_transitivity_flags(s_lem) == (False, True) else sl
                    seed_dicts.append({"word": cand_w, "role": "valency_trap", "_symbolic_vi_trap": True})
                elif mech == "symbolic_prep_trap":
                    seed_dicts.append({"word": sl, "role": "valency_trap", "_symbolic_prep_trap": True})
                elif mech == "symbolic_cxn_trap":
                    seed_dicts.append({"word": sl, "role": "valency_trap"})
                elif mech == "symbolic_synform":
                    seed_dicts.append({"word": sl, "role": "orthogonal"})
                else:
                    seed_dicts.append({"word": sl, "role": "opposite"})
            combined_raw: List[Any] = (
                seed_dicts + list(raw_siblings) if seed_dicts else raw_siblings
            )
            survivors = self._filter_candidates(
                combined_raw, entry, banned, batch_used, passage_level
            )
            if not survivors:
                stats["fallback_words"].append(tw)
                sk["distractor_proposer_status"] = "symbolic_fallback"
                continue
            _skip_old_fn = self._verb_has_adv_prep if entry.get("_target_is_adv_prep_verb") else None
            if len(survivors) < 3:
                _tw_l = entry["target_word"].lower()
                _surv_lows = {s.lower() for s in survivors}
                _old_cands = [
                    str(o).strip()
                    for o in (sk.get("prescribed_options") or [])
                    if str(o).strip() and str(o).strip().lower() not in (_surv_lows | {_tw_l})
                ]
                if _old_cands:
                    _old_payload = []
                    for _oc in _old_cands:
                        _oc_low = _oc.lower()
                        if entry["pos"] == "prep_phrase":
                            _old_payload.append({"word": _oc_low, "role": "orthogonal"})
                        else:
                            _oc_lem = (self.engine.lemma_of(_oc_low) or _oc_low).strip().lower()
                            _old_payload.append({"word": _oc_lem, "role": "orthogonal"})
                    _screened_old = {
                        s.lower()
                        for s in self._filter_candidates(
                            _old_payload,
                            entry,
                            banned,
                            batch_used,
                            passage_level,
                            allow_soft_cefr=False,
                        )
                    }
                    _prev_skip = _skip_old_fn
                    _skip_old_fn = lambda w_l, _ok=_screened_old, _prev=_prev_skip: (
                        (w_l not in _ok) or bool(_prev and _prev(w_l))
                    )
            _final_dists, new_mechs = self._apply_survivors(
                sk,
                entry["target_word"],
                entry["pos"],
                survivors,
                batch_used,
                rejected_dk=entry.get("_rejected_dk"),
                symbolic_mech_map=sym_mech_map if sym_mech_map else None,
                skip_old_dist_fn=_skip_old_fn,
            )
            self._ensure_four_options(
                sk, entry, batch_used, rejected_dk=entry.get("_rejected_dk")
            )
            clean_cnt = sum(
                1
                for m in new_mechs.values()
                if str(m).startswith("llm_")
                or m in ("symbolic_antonym", "symbolic_synform", "symbolic_vi_trap", "symbolic_prep_trap", "symbolic_cxn_trap")
            )
            if clean_cnt >= 3:
                stats["full_llm_count"] += 1
                sk["distractor_proposer_status"] = "llm_full"
            else:
                stats["partial_fallback_words"].append(tw)
                sk["distractor_proposer_status"] = "llm_partial"
            updated += 1

        stats["updated_count"] = updated
        if stats["fallback_words"] or stats["partial_fallback_words"]:
            stats["status"] = "degraded"
            logger.warning(
                "LexicalDistractorProposer degraded: updated %d/%d items (full_llm=%d, fastpath=%d, partial=%s, fallback=%s)",
                updated,
                len(eligible),
                stats["full_llm_count"],
                stats["symbolic_fastpath_count"],
                stats["partial_fallback_words"],
                stats["fallback_words"],
            )

        return updated
