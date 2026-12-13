"""Pre-blueprint batched LLM noun distractor proposer gated by 4 deterministic symbolic filters."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from librarian.config import config

from .quiz_skeleton_context import CXN_ANCHOR_TYPES

logger = logging.getLogger("librarian.linguistics.noun_distractor_proposer")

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
    "A1": "A1-B1 (core everyday words only; NO B2/C1/C2 words)",
    "A2": "A1-B1 (everyday core words only; NO B2/C1/C2 words)",
    "B1": "A1-B2 (standard A2-B2 exam words; NO C1/C2 rare words)",
    "B2": "A2-C1 (B1-C1 exam words; NO A1 elementary giveaways, NO C2 rare jargon)",
    "C1": "B1-C1 (B1-C1 formal/academic exam words; strictly NO A1/A2 basic words, NO obscure C2 jargon)",
    "C2": "B2-C2 (B2-C1 solid exam words; NO A1/A2/B1 basic words)",
}

_PROTECTED_ANCHOR_TYPES = frozenset(CXN_ANCHOR_TYPES) | frozenset(
    {"partitive", "discourse", "correlative", "quantifier", "prep"}
)

_PROTECTED_MECHANISM_FRAGMENTS = (
    "phrase_slot_peer",
    "cxn_contrast",
    "preposition_valency",
    "valency_clash",
    "quantifier_collocation_contrast",
    "noun_taxonomy_sibling",
    "noun_latin_root",
)

_POST_BLANK_PREP_RE = re.compile(
    r"_{2,}\s+(?:to\s+\[verb\]|(?:to|into|upon|against|with|from|for|of|in|on|at)\b)",
    re.IGNORECASE,
)

_SG_DETERMINER_RE = re.compile(
    r"\b(?:a|an|a\(n\)|each|every|one)\s+_{2,}",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = (
    "You are an expert ESL lexicographer and psychometrician designing high-discrimination, "
    "zero-double-key noun distractors calibrated strictly to CEFR bands, grammar slots, and sentence context."
)

_USER_PROMPT_TEMPLATE = """For each test item below (`id`, `word`, `cefr`, `allowed_distractor_cefr`, `countability`, `sense_gloss`, `slot_sentence`), propose EXACTLY 8 distractor nouns from the SAME thematic/discourse domain (ordered from best to weakest) that grammatically fit `____` in `slot_sentence` while producing a clearly FALSE, unintended meaning.

Hard rules for EVERY distractor:
1. Single-word English noun in standard British/LDOCE spelling (no spaces, hyphens, or obscure jargon).
2. CEFR CALIBRATION: Must stay strictly within `allowed_distractor_cefr`.
3. COUNTABILITY & SLOT GRAMMAR: Must strictly match `countability` (`"uncountable"` vs `"countable"`) and fit the syntax around `____` cleanly.
4. DOMAIN PLAUSIBILITY + ZERO DOUBLE-KEY SLOT TEST:
   - Belong to the same real-world domain as `slot_sentence` (never out-of-domain fillers like "guidance" for physical assets or "software" for travel luggage).
   - Mentally plug each candidate into `____` in `slot_sentence`; if it creates an ALSO-PLAUSIBLE or TRUE reading in context, REJECT IT.
   - NO synonyms, NO hypernyms, NO hyponyms.

Items: {items_json}

Return ONLY valid JSON matching:
{{
  "items": [
    {{
      "id": 1,
      "word": "noun",
      "siblings": [
        {{"word": "single_noun", "distinction": "3-6 word contrast in slot"}}
      ]
    }}
  ]
}}"""


class NounDistractorProposer:
    """Proposes context- and countability-aligned noun distractors in one batched LLM call."""

    def __init__(
        self,
        engine: Any,
        llm_client: Optional[Callable[[List[Dict[str, str]]], Any]] = None,
    ) -> None:
        """Initialize with a LinguisticEngine-compatible symbolic engine and optional LLM callable."""
        self.engine = engine
        self.llm_client = llm_client

    def _infer_countability(self, base_w: str, is_plural: bool, frame: str, definition: str) -> str:
        if is_plural or (frame and _SG_DETERMINER_RE.search(frame)):
            return "countable"
        if self.engine._is_primarily_uncountable_noun(base_w):
            return "uncountable"
        return "countable"

    @staticmethod
    def _build_slot_sentence(target_word: str, frame: str, quote: str) -> str:
        if quote and target_word:
            pat = re.compile(rf"\b{re.escape(target_word)}\b", re.IGNORECASE)
            if pat.search(quote):
                return pat.sub("____", quote, count=1)
        if frame and "____" in frame:
            return frame
        return "... ____ ..."

    @staticmethod
    def _entry_has_noun(ent: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(ent, dict):
            return False
        pos_val = str(ent.get("pos") or "").strip().lower()
        if pos_val in ("noun", "n"):
            return True
        pos_all = str(ent.get("pos_all") or "").lower()
        if "noun" in pos_all:
            return True
        for s in ent.get("senses") or []:
            if isinstance(s, dict) and str(s.get("pos") or "").strip().lower() in ("noun", "n"):
                return True
        return False

    def _is_ldoce_noun(self, w_clean: str) -> bool:
        if hasattr(self.engine, "_is_ldoce_disabled") and self.engine._is_ldoce_disabled():
            return True
        return self._entry_has_noun(self.engine.get_ldoce_entry(w_clean))

    def _normalize_uk_spelling(self, w_clean: str) -> str:
        if self._is_ldoce_noun(w_clean):
            return w_clean
        cands: List[str] = []
        if w_clean in US_TO_UK_EXACT:
            cands.append(US_TO_UK_EXACT[w_clean])
        if w_clean.endswith("ize"):
            cands.append(w_clean[:-3] + "ise")
        if w_clean.endswith("or") and len(w_clean) > 4:
            cands.append(w_clean[:-2] + "our")
        if w_clean.endswith("er") and len(w_clean) > 4:
            cands.append(w_clean[:-2] + "re")
        for uk in cands:
            if self._is_ldoce_noun(uk):
                return uk
        return w_clean

    def _collect_eligible(
        self,
        skeletons: List[Dict[str, Any]],
        passage_level: Optional[str],
    ) -> List[Dict[str, Any]]:
        eligible: List[Dict[str, Any]] = []
        default_lvl = (passage_level or "B2").strip().upper()

        for sk_idx, sk in enumerate(skeletons):
            pos = str(sk.get("part_of_speech") or "").strip().lower()
            tw = str(sk.get("target_word") or "").strip()
            if pos != "noun" or not tw or " " in tw:
                continue

            anc_type = str(sk.get("anchor_type") or "").strip().lower()
            if anc_type in _PROTECTED_ANCHOR_TYPES:
                continue

            mechs = sk.get("distractor_mechanisms") or {}
            if any(
                any(frag in str(m_val or "").lower() for frag in _PROTECTED_MECHANISM_FRAGMENTS)
                for m_val in mechs.values()
            ):
                continue

            frame = str(sk.get("cloze_slot_frame") or "").strip()
            if frame and _POST_BLANK_PREP_RE.search(frame):
                continue

            base_w = str(sk.get("base_headword") or self.engine.lemma_of(tw.lower())).strip().lower()
            is_plural = bool(self.engine.is_morphological_plural_noun(tw))
            defn = str(sk.get("definition") or "").strip()
            quote = str(
                sk.get("licensed_quote")
                or sk.get("authentic_example")
                or sk.get("candidate_quote")
                or ""
            ).strip()

            t_lvl = self.engine._lexicon_profile(base_w)[2] or default_lvl
            t_lvl = str(t_lvl).strip().upper()
            cnt = self._infer_countability(base_w, is_plural, frame, defn)
            slot_sent = self._build_slot_sentence(tw, frame, quote)

            eligible.append(
                {
                    "id": len(eligible) + 1,
                    "sk_idx": sk_idx,
                    "target_word": tw,
                    "base_w": base_w,
                    "is_plural": is_plural,
                    "cefr": t_lvl,
                    "allowed_distractor_cefr": ALLOWED_BAND_MAP.get(t_lvl, ALLOWED_BAND_MAP["B2"]),
                    "countability": cnt,
                    "sense_gloss": defn,
                    "slot_sentence": slot_sent,
                    "anchor": sk.get("context_anchor"),
                    "anchor_type": anc_type or "collocation",
                    "quote": quote,
                }
            )
        return eligible

    def _call_llm(self, eligible: List[Dict[str, Any]]) -> Any:
        payload_items = [
            {
                "id": e["id"],
                "word": e["base_w"],
                "cefr": e["cefr"],
                "allowed_distractor_cefr": e["allowed_distractor_cefr"],
                "countability": e["countability"],
                "sense_gloss": e["sense_gloss"],
                "slot_sentence": e["slot_sentence"],
            }
            for e in eligible
        ]
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_PROMPT_TEMPLATE.format(items_json=json.dumps(payload_items))},
        ]
        if self.llm_client is not None:
            resp = self.llm_client(messages)
        else:
            from librarian.llm import LLMClient

            resp = LLMClient().chat(
                messages,
                task_name="noun_distractor_propose",
                json_mode=True,
            )
        if isinstance(resp, str):
            resp = json.loads(resp)
        return resp

    def _filter_candidates(
        self,
        raw_siblings: List[Any],
        entry: Dict[str, Any],
        banned: Set[str],
        batch_used: Counter,
        passage_level: Optional[str],
    ) -> List[str]:
        base_w = entry["base_w"]
        tw_low = entry["target_word"].lower()
        is_plural = entry["is_plural"]
        countability = entry["countability"]
        anchor = entry["anchor"]
        anchor_type = entry["anchor_type"]
        quote = entry["quote"]
        eff_passage = passage_level or entry["cefr"]

        target_syns = {str(s).strip().lower() for s in (self.engine.get_synonyms(base_w) or ())}

        survivors: List[str] = []
        seen_norms: Set[str] = set()

        for sib in raw_siblings:
            if len(survivors) >= 3:
                break
            raw_w = sib.get("word", "") if isinstance(sib, dict) else str(sib)
            w_raw = str(raw_w).strip().lower()
            if not re.fullmatch(r"[a-z]+", w_raw):
                continue

            w_clean = self._normalize_uk_spelling(w_raw)
            if w_clean in seen_norms or w_clean in (base_w, tw_low) or w_clean in banned:
                continue
            if self.engine.are_same_word_family(base_w, w_clean) or self.engine.shares_derivational_root(base_w, w_clean):
                continue

            if not self._is_ldoce_noun(w_clean):
                continue

            is_u = bool(self.engine._is_primarily_uncountable_noun(w_clean))
            is_c = bool(self.engine._is_primarily_countable_noun(w_clean))
            if countability == "uncountable" and is_c and not is_u:
                continue
            if countability == "countable" and is_u and not is_c:
                continue
            if is_plural and not self.engine.can_pluralize_noun_distractor(w_clean):
                continue

            surface = self.engine.pluralize_noun(w_clean) if is_plural else w_clean
            surf_low = surface.lower()
            if surf_low in (base_w, tw_low) or surf_low in banned or batch_used[surf_low] >= 2:
                continue

            if not self.engine.is_cefr_compliant_distractor(surface, base_w, passage_level=eff_passage):
                continue

            cand_syns = {str(s).strip().lower() for s in (self.engine.get_synonyms(w_clean) or ())}
            if w_clean in target_syns or base_w in cand_syns:
                continue

            collides, _ = self.engine.double_key_collision(
                base_w,
                w_clean,
                anchor,
                anchor_type,
                pos="noun",
                quote=quote,
            )
            if collides:
                continue

            seen_norms.add(w_clean)
            survivors.append(surface)

        return survivors

    @staticmethod
    def _apply_survivors(
        sk: Dict[str, Any],
        tw: str,
        survivors: List[str],
        batch_used: Counter,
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
            if od.lower() not in used_lows:
                final_dists.append(od)
                used_lows.add(od.lower())

        for d in final_dists:
            batch_used[d.lower()] += 1

        surv_lows = {s.lower() for s in survivors}
        new_mechs = {
            d: ("llm_noun_taxonomy" if d.lower() in surv_lows else old_mechs.get(d, "symbolic_fallback"))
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

    def propose_for_skeletons(
        self,
        skeletons: List[Dict[str, Any]],
        *,
        passage_level: Optional[str] = None,
        batch_target_words: Optional[Set[str]] = None,
        enabled: Optional[bool] = None,
    ) -> int:
        """Populate top noun distractor slots via one batched LLM proposal + 4-gate funnel."""
        if not skeletons or enabled is False:
            return 0
        if enabled is None:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                return 0
            if not bool(config.get("enable_llm_noun_distractors", True)):
                return 0

        eligible = self._collect_eligible(skeletons, passage_level)
        if not eligible:
            return 0

        try:
            resp = self._call_llm(eligible)
        except Exception as exc:
            logger.warning("Batched noun distractor proposer skipped (fallback to symbolic): %s", exc)
            return 0

        if not isinstance(resp, dict):
            return 0

        by_id: Dict[int, List[Any]] = {}
        for row in resp.get("items") or []:
            if isinstance(row, dict) and "id" in row:
                try:
                    by_id[int(row["id"])] = list(row.get("siblings") or [])
                except (TypeError, ValueError):
                    continue

        banned = {str(w).strip().lower() for w in (batch_target_words or set()) if w}
        batch_used: Counter = Counter()
        for sk in skeletons:
            tw_low = str(sk.get("target_word") or "").strip().lower()
            for opt in sk.get("prescribed_options") or []:
                ol = str(opt).strip().lower()
                if ol and ol != tw_low:
                    batch_used[ol] += 1

        updated = 0
        for entry in eligible:
            raw_siblings = by_id.get(entry["id"]) or []
            if not raw_siblings:
                continue
            survivors = self._filter_candidates(
                raw_siblings, entry, banned, batch_used, passage_level
            )
            if not survivors:
                continue
            sk = skeletons[entry["sk_idx"]]
            self._apply_survivors(sk, entry["target_word"], survivors, batch_used)
            updated += 1

        return updated
