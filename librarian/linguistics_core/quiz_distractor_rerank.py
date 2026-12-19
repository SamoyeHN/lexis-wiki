"""Single-construct SEMANTIC_ANTONYM batched LLM distractor reranking with strict symbolic locks."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

from librarian.config import config

from .quiz_skeleton_context import CXN_ANCHOR_TYPES

logger = logging.getLogger("librarian.linguistics.distractor_rerank")

_PROTECTED_MECHANISM_FRAGMENTS = (
    "countability_contrast",
    "phrase_slot_peer",
    "cxn_contrast",
    "gradability",
    "quantifier_collocation_contrast",
    "preposition_valency",
    "valency_clash",
    "orthographic_paronym",
    "llm_noun_taxonomy",
    "llm_adj_taxonomy",
    "llm_adv_taxonomy",
    "llm_verb_taxonomy",
    "llm_func_taxonomy",
)

_PROTECTED_ANCHOR_TYPES = frozenset(CXN_ANCHOR_TYPES) | frozenset(
    {"partitive", "discourse", "correlative", "quantifier", "prep"}
)


class QuizDistractorRerankMixin:
    """Reranks eligible SEMANTIC_ANTONYM distractor pools in one batched LLM call per quiz."""

    @classmethod
    def _inflect_rerank_candidate(
        cls,
        cand: str,
        target_word: str,
        pos: str,
        verb_form_tag: Optional[str],
    ) -> str:
        c = (cand or "").strip().lower()
        if not c:
            return ""
        if pos == "noun" and cls.is_morphological_plural_noun(target_word):
            return cls.pluralize_noun(c)
        if pos == "verb" and verb_form_tag in ("VBD", "VBG", "VBN", "VBZ"):
            return cls._inflect_verb(c, verb_form_tag) or c
        return c

    @classmethod
    def _rerank_semantic_distractors_via_llm(
        cls,
        skeletons: List[Dict[str, Any]],
        *,
        passage_level: Optional[str] = None,
        batch_target_words: Optional[Set[str]] = None,
        enable_llm_rerank: Optional[bool] = None,
    ) -> int:
        """Select optimal 3 distractors per eligible SEMANTIC_ANTONYM skeleton from symbolic Top-10."""
        if not skeletons:
            return 0
        if enable_llm_rerank is False:
            return 0
        if enable_llm_rerank is None:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                return 0
            if not bool(config.get("enable_llm_distractor_rerank", True)):
                return 0

        banned = {str(w).strip().lower() for w in (batch_target_words or set()) if w}
        eligible_entries: List[Dict[str, Any]] = []

        for sk_idx, sk in enumerate(skeletons):
            pos = str(sk.get("part_of_speech") or "").strip().lower()
            tw = str(sk.get("target_word") or "").strip()
            if pos not in ("noun", "verb", "adj", "adv") or not tw or " " in tw:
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

            base_w = str(sk.get("base_headword") or cls.lemma_of(tw.lower())).strip().lower()
            anchor = sk.get("context_anchor")
            defn = str(sk.get("definition") or "").strip()
            quote = str(sk.get("licensed_quote") or sk.get("authentic_example") or sk.get("candidate_quote") or "").strip()
            frame = str(sk.get("cloze_slot_frame") or "").strip()
            v_tag = sk.get("verb_form_tag")

            if frame and re.search(
                r"_{2,}\s+(?:to\s+\[verb\]|(?:to|into|upon|against|with|from|for|of|in|on|at)\b)",
                frame,
                re.IGNORECASE,
            ):
                continue

            p10, meta = cls.generate_vocab_distractors(
                base_w,
                pos,
                context_anchor=anchor,
                anchor_type=anc_type or "collocation",
                target_count=10,
                exclude_words=banned,
                definition=defn,
                quote=quote,
                passage_level=passage_level,
                return_metadata=True,
            )

            cand_map: Dict[str, str] = {}
            ordered_cands: List[str] = []
            _needs_transitive_verb = bool(
                pos == "verb"
                and frame
                and re.search(
                    r"_{2,}\s+(?:(?:a|an|the|this|that|these|those|my|your|his|her|its|our|their|some|any|no|several|many|more|most|each|every)\s+[a-z]|\[(?:something|someone|someone's|something/someone|someone/something|sb|sth|sb/sth)\])",
                    frame,
                    re.IGNORECASE,
                )
            )
            _is_intrans_frame = bool(
                pos == "verb"
                and frame
                and not _needs_transitive_verb
                and not re.search(r"\b(?:is|are|was|were|be|been|being|get|got)\s+_{2,}", frame, re.IGNORECASE)
                and re.search(
                    r"_{2,}\s*(?:$|[,.;!?]|(?:off|away|down|up|out|rapidly|slowly|quickly|suddenly|gradually)\b)",
                    frame,
                    re.IGNORECASE,
                )
            )
            _is_sg_countable_noun_frame = bool(
                pos == "noun"
                and frame
                and re.search(r"\b(?:a|an|a\(n\)|each|every|one)\s+_{2,}", frame, re.IGNORECASE)
            )
            _is_attr_adj_frame = bool(
                pos == "adj"
                and frame
                and re.search(r"_{2,}\s+[a-z]{3,}", frame, re.IGNORECASE)
            )
            _is_pred_adj_frame = bool(
                pos == "adj"
                and frame
                and re.search(r"\b(?:is|are|was|were|be|seem|feel|very|too|quite)\s+_{2,}\s*$", frame, re.IGNORECASE)
            )

            def _is_pure_transitive_verb_clash(v_lem: str) -> bool:
                ent = cls.get_ldoce_entry(v_lem)
                if not ent:
                    return False
                v_senses = [
                    s for s in (ent.get("senses") or [])
                    if "verb" in str(s.get("pos") or ent.get("pos") or "").lower()
                ]
                if not v_senses:
                    return False
                has_trans = False
                for s in v_senses:
                    g = str(s.get("grammar") or "").lower()
                    if "intransitive" in g:
                        return False
                    if "transitive" in g:
                        has_trans = True
                return has_trans

            def _has_frame_grammar_clash(word_form: str) -> bool:
                w_lem = cls.lemma_of(word_form) if " " not in word_form else word_form
                gp = cls.get_word_gram_profile(w_lem, pos=pos) or {}
                if pos == "verb":
                    if _needs_transitive_verb and gp.get("pure_intransitive"):
                        return True
                    if _is_intrans_frame and _is_pure_transitive_verb_clash(w_lem):
                        return True
                elif pos == "noun":
                    if _is_sg_countable_noun_frame and gp.get("pure_uncountable"):
                        return True
                elif pos == "adj":
                    if _is_attr_adj_frame and gp.get("not_before_noun"):
                        return True
                    if _is_pred_adj_frame and gp.get("only_before_noun"):
                        return True
                return False

            def _try_add_cand(raw_w: str, tag: str) -> None:
                if "orthographic" in tag or "paronym" in tag:
                    return
                surf = cls._inflect_rerank_candidate(raw_w, tw, pos, v_tag)
                surf_low = surf.lower()
                if not surf or surf_low == tw.lower() or surf_low in banned or surf_low in cand_map:
                    return
                if _has_frame_grammar_clash(surf_low):
                    return
                if cls.evaluate_syntactic_slot_clash(
                    base_w,
                    surf,
                    anchor=anchor,
                    anchor_type=anc_type or "collocation",
                    pos=pos,
                    quote=quote,
                )[0]:
                    return
                if cls.double_key_collision(
                    tw,
                    surf,
                    anchor=anchor,
                    anchor_type=anc_type or "collocation",
                    pos=pos,
                    quote=quote,
                )[0]:
                    return
                cand_map[surf_low] = surf
                ordered_cands.append(surf)

            # Seed with current non-orthographic distractors so valid baseline options remain available
            for cur_opt in sk.get("prescribed_options") or []:
                cur_l = str(cur_opt).strip().lower()
                if cur_l == tw.lower():
                    continue
                cur_tag = str(mechs.get(cur_l) or mechs.get(cur_opt) or "").lower()
                if "orthographic" in cur_tag or "paronym" in cur_tag:
                    continue
                if _has_frame_grammar_clash(cur_l):
                    continue
                if cur_l not in banned and cur_l not in cand_map:
                    cand_map[cur_l] = str(cur_opt).strip()
                    ordered_cands.append(str(cur_opt).strip())

            # Pass 1: Curated non-fallback candidates up to 10
            for w in p10:
                if len(ordered_cands) >= 10:
                    break
                tag = str(meta.get(w, "")).lower()
                if "fallback" in tag:
                    continue
                _try_add_cand(w, tag)

            # Pass 2: Only top up to 5 with fallback candidates if curated pool < 5
            if len(ordered_cands) < 5:
                for w in p10:
                    if len(ordered_cands) >= 5:
                        break
                    tag = str(meta.get(w, "")).lower()
                    if "fallback" not in tag:
                        continue
                    _try_add_cand(w, tag)

            if len(ordered_cands) < 4:
                continue

            eligible_entries.append(
                {
                    "id": len(eligible_entries) + 1,
                    "sk_idx": sk_idx,
                    "target": tw,
                    "pos": pos,
                    "sense": defn,
                    "frame": frame or f"... ____ ({pos})",
                    "candidates": ordered_cands[:10],
                    "cand_map": cand_map,
                }
            )

        if not eligible_entries:
            return 0

        lvl_label = (passage_level or "B1").upper()
        sys_prompt = (
            f"You are an ESL psychometrician calibrating a CEFR {lvl_label} vocabulary quiz "
            "(PURE SEMANTIC / ANTONYM arena).\n"
            "For each numbered item, select EXACTLY 3 distractors STRICTLY from `candidates`.\n"
            "RULES:\n"
            "1. Keep strong logical polarity / antonym traps and semantically coherent same-domain peers.\n"
            "2. Reject absurd or domain-unrelated giveaways AND avoid near-synonym double-keys in `frame`.\n"
            "3. Avoid reusing the exact same distractor word across multiple items in this quiz.\n"
            "4. NEVER invent words outside `candidates`.\n"
            'Return ONLY JSON: {"items": [{"id": 1, "picked": ["w1", "w2", "w3"]}, ...]}'
        )
        user_lines = [
            f'{e["id"]}. target="{e["target"]}" ({e["pos"]}) | sense="{e["sense"]}" | '
            f'frame="{e["frame"]}" | candidates={json.dumps(e["candidates"])}'
            for e in eligible_entries
        ]

        try:
            from librarian.llm import LLMClient

            llm = LLMClient()
            resp = llm.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "\n".join(user_lines)},
                ],
                task_name="distractor_semantic_rerank",
                json_mode=True,
            )
            if isinstance(resp, str):
                resp = json.loads(resp)
        except Exception as exc:
            logger.warning(f"LLM semantic distractor rerank skipped (fallback to symbolic): {exc}")
            return 0

        if not isinstance(resp, dict):
            return 0
        by_id: Dict[int, List[str]] = {}
        for row in resp.get("items") or []:
            if isinstance(row, dict) and "id" in row:
                try:
                    by_id[int(row["id"])] = [str(w).strip().lower() for w in (row.get("picked") or [])]
                except (TypeError, ValueError):
                    continue

        batch_used: Counter = Counter()
        for sk in skeletons:
            tw_low = str(sk.get("target_word") or "").strip().lower()
            for opt in sk.get("prescribed_options") or []:
                ol = str(opt).strip().lower()
                if ol and ol != tw_low:
                    batch_used[ol] += 1

        reranked_count = 0
        for e in eligible_entries:
            raw_picked = by_id.get(e["id"], [])
            if len(raw_picked) != 3 or len(set(raw_picked)) != 3:
                continue
            cand_map = e["cand_map"]
            if not all(w in cand_map for w in raw_picked):
                continue

            sk = skeletons[e["sk_idx"]]
            tw = e["target"]
            tw_low = tw.lower()
            old_dists = [str(o).strip().lower() for o in (sk.get("prescribed_options") or []) if str(o).strip().lower() != tw_low]
            for od in old_dists:
                if batch_used[od] > 0:
                    batch_used[od] -= 1

            final_lows: List[str] = []
            for w in raw_picked:
                if batch_used[w] >= 2:
                    alt = next(
                        (
                            c.lower()
                            for c in e["candidates"]
                            if c.lower() not in final_lows and c.lower() not in raw_picked and batch_used[c.lower()] == 0
                        ),
                        w,
                    )
                    final_lows.append(alt)
                    batch_used[alt] += 1
                else:
                    final_lows.append(w)
                    batch_used[w] += 1

            final_dists = [cand_map[w] for w in final_lows]
            sk["prescribed_options"] = [tw] + final_dists
            sk["correct_answer_index"] = 0
            old_mechs = sk.get("distractor_mechanisms") or {}
            sk["distractor_mechanisms"] = {
                d: old_mechs.get(d, "semantic_rerank")
                for d in final_dists
            }

            # Lock 3: Sync `a(n)` in cloze_slot_frame if newly mixed vowel/consonant initials
            frame = str(sk.get("cloze_slot_frame") or "")
            if e["pos"] in ("noun", "adj") and re.search(r"\b(?:a|an)\s+_{2,}\b", frame, re.I):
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

            reranked_count += 1

        return reranked_count
