"""
Generative vocabulary quiz skeletons pipeline orchestrator.
Coordinates single-item blueprint stages and executes batch slot distribution balancing.
"""

import logging
import re
import zlib
from typing import Any, Dict, List, Optional, Set

from .lexical_distractor_proposer import LexicalDistractorProposer
from .quiz_skeleton_context import SkeletonContext


class QuizSkeletonBuilderMixin:
    @classmethod
    def _build_single_item_skeleton(
        cls,
        it: Dict[str, Any],
        single_word_targets: Set[str],
        batch_target_words: Set[str],
        used_distractors: Set[str],
        nlp: Any,
        has_multiple_candidates: bool = True,
        passage_level: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Coordinates the 4 stages for a single vocabulary target item:
        1. Target Preprocessing & Construction Decomposition
        2. Collocational Anchor Resolution
        3. Distractor Coordination & Collision Screening
        4. Authentic Example Selection & Micro-Task Assembly
        """
        ctx = cls._preprocess_skeleton_target(
            it,
            single_word_targets=single_word_targets,
            batch_target_words=batch_target_words,
            nlp=nlp,
            has_multiple_candidates=has_multiple_candidates,
            passage_level=passage_level,
        )
        if not ctx:
            return None

        cls._resolve_skeleton_anchors(ctx, batch_target_words=batch_target_words, nlp=nlp)
        cls._coordinate_skeleton_distractors(
            ctx,
            used_distractors=used_distractors,
            batch_target_words=batch_target_words,
            nlp=nlp,
        )
        return cls._assemble_skeleton_micro_task(
            ctx,
            used_distractors=used_distractors,
            batch_target_words=batch_target_words,
            nlp=nlp,
        )

    @classmethod
    def build_precomputed_target_skeletons(
        cls,
        vocab_content: Any,
        target_count: int = 10,
        multi_word_ratio: float = 0.0,
        passage_level: Optional[str] = None,
        enable_llm_rerank: Optional[bool] = None,
        skip_single_word_llm_distractors: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Track 2: Pre-Computed Generative Skeletons (Proficiency Testing / 语境迁移单选题)
        Accepts structured vocabulary items directly (or legacy markdown string for unit tests)
        and synthesizes authoritative collocational anchors (via PedLex 6th Edition) and
        collision-free distractors (via WordNet + PedLex).
        Produces pre-computed item skeletons to strictly constrain LLM generation, guaranteeing zero
        duplicate options, zero synonym pile double-keys, and perfect stem-option-explanation alignment.
        """
        if not vocab_content:
            return []

        # Resolve effective passage CEFR level from argument, markdown YAML frontmatter, or item dicts
        eff_passage = passage_level
        if not eff_passage:
            if isinstance(vocab_content, str):
                m_lvl = re.search(r'^(?:overall_cefr_level|cefr_level):\s*["\']?([A-Ca-c][12])["\']?', vocab_content, re.MULTILINE)
                if m_lvl:
                    eff_passage = m_lvl.group(1).upper()
            elif isinstance(vocab_content, list):
                for _elem in vocab_content:
                    if isinstance(_elem, dict):
                        _elem_lvl = _elem.get("passage_cefr") or _elem.get("overall_cefr_level") or _elem.get("cefr_level")
                        if _elem_lvl:
                            eff_passage = str(_elem_lvl).strip().upper()
                            break
        if not eff_passage:
            eff_passage = cls.get_current_passage_cefr()

        nlp = cls.get_spacy()
        parsed_items = cls._normalize_vocab_items_input(vocab_content, preserve_slash_slots=True)
        if len(parsed_items) > target_count:
            testable_items = [
                it for it in parsed_items
                if (it.get("quiz_tier") or "core_testable") == "core_testable"
            ]
            ped_items = [it for it in parsed_items if it.get("quiz_tier") == "pedagogical_only"]
            domain_items = [it for it in parsed_items if it.get("quiz_tier") == "domain_glossary"]
            if len(testable_items) >= target_count + 3:
                parsed_items = testable_items
            elif len(testable_items) + len(ped_items) >= target_count:
                parsed_items = testable_items + ped_items
            else:
                parsed_items = testable_items + ped_items + domain_items
        if len(parsed_items) > 1:
            testable_items = [
                it for it in parsed_items
                if not cls.is_untestable_quiz_target(
                    str(it.get("word") or ""),
                    pos=it.get("part_of_speech"),
                    definition=it.get("definition"),
                )
            ]
            if testable_items:
                parsed_items = testable_items
        if multi_word_ratio <= 0.0 and len(parsed_items) > target_count:
            # Vocabulary Quiz evaluates single lexical items exclusively; exclude multi-word collocations/phrases
            single_candidates = [
                it for it in parsed_items
                if not it.get("is_multi_word")
                and len(str(it.get("word") or "").split()) == 1
                and it.get("part_of_speech", "").lower() not in ("phrase", "collocation", "phrasal verb", "set phrase", "idiom")
            ]
            if len(single_candidates) >= target_count:
                parsed_items = single_candidates
            elif single_candidates:
                rem_needed = max(0, target_count - len(single_candidates))
                multi_candidates = [it for it in parsed_items if it not in single_candidates]
                parsed_items = single_candidates + multi_candidates[:rem_needed]

        # Mutual Collocation Partner Eviction:
        # If two candidates form an authentic collocational pair (e.g. 'closely' modifying 'follow'),
        # evict the partner from the target candidates so it does not get banned by the batch target leakage gate,
        # enabling anchor absorption ('淘汰一个，两个都测了') with zero target redundancy.
        if len(parsed_items) > target_count and nlp:
            kept_items: List[Dict[str, Any]] = []
            evicted_words: Set[str] = set()
            for _it in parsed_items:
                _w_lem = cls.lemma_of(str(_it.get("word") or "").strip().lower())
                if _w_lem in evicted_words:
                    continue
                kept_items.append(_it)
                _q_str = str(_it.get("quote") or "").strip()
                if _q_str:
                    try:
                        _q_doc = nlp(_q_str)
                        for _tk in _q_doc:
                            if _tk.lemma_.lower() == _w_lem:
                                _h_lem = _tk.head.lemma_.lower()
                                if _h_lem != _w_lem and len(_h_lem) >= 4 and _h_lem not in cls._ANCHOR_STOPWORDS:
                                    evicted_words.add(_h_lem)
                    except Exception:
                        pass
            if len(kept_items) >= target_count:
                parsed_items = kept_items

        pre_cut_count = target_count + 6
        if len(parsed_items) > pre_cut_count:
            parsed_items = cls._balance_single_and_multi_word(
                parsed_items, target_count=pre_cut_count, multi_word_ratio=multi_word_ratio
            )

        skeletons: List[Dict[str, Any]] = []
        used_distractors: Set[str] = set()

        batch_target_words: Set[str] = set()
        single_word_targets: Set[str] = set()
        for _it in parsed_items:
            _w = _it["word"].lower().strip()
            if not _w:
                continue
            batch_target_words.add(_w)
            if " " not in _w:
                single_word_targets.add(_w)
            else:
                for _tok in _w.split():
                    if len(_tok) >= 3 and _tok not in cls._ANCHOR_STOPWORDS:
                        batch_target_words.add(_tok)

        has_multiple_candidates = len(parsed_items) > 1

        # Bind active passage CEFR level across the skeleton generation run
        token = cls.set_current_passage_cefr(eff_passage)
        try:
            for it in parsed_items:
                try:
                    skel = cls._build_single_item_skeleton(
                        it,
                        single_word_targets=single_word_targets,
                        batch_target_words=batch_target_words,
                        used_distractors=used_distractors,
                        nlp=nlp,
                        has_multiple_candidates=has_multiple_candidates,
                        passage_level=eff_passage,
                    )
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "Skipping target '%s' due to skeleton build error: %s",
                        it.get("word"),
                        exc,
                    )
                    skel = None
                if skel:
                    skel["quiz_tier"] = it.get("quiz_tier", "core_testable")
                    skeletons.append(skel)
        finally:
            cls.reset_current_passage_cefr(token)

        # Batched LLM lexical distractor proposal (when Stem-First v2 handles both single words
        # and multi-word phrases downstream, skip upfront LLM proposal completely and keep only
        # 0-token symbolic PedLex distractors as fallback_options).
        proposer_skeletons = [] if skip_single_word_llm_distractors else skeletons
        if proposer_skeletons:
            LexicalDistractorProposer(cls).propose_for_skeletons(
                proposer_skeletons,
                passage_level=eff_passage,
                batch_target_words=batch_target_words,
                enabled=enable_llm_rerank,
            )

        # Gate 3 (Evidence & Distractor Completeness Gate): drop items that still remain predominantly
        # on fallback distractors even after LexicalDistractorProposer has had a chance to rescue them.
        if has_multiple_candidates and skeletons and not skip_single_word_llm_distractors:
            kept_skeletons: List[Dict[str, Any]] = []
            for sk in skeletons:
                drop_sk, fb_cnt, d_list = cls._is_fallback_heavy_skeleton(sk)
                if drop_sk:
                    logging.getLogger(__name__).info(
                        "🚫 Gate 3 (DROP_FALLBACK_HEAVY_ITEM): '%s' degraded to %d/%d fallback distractors (%s) — dropped.",
                        sk.get("target_word"),
                        fb_cnt,
                        len(d_list),
                        d_list,
                    )
                    continue
                kept_skeletons.append(sk)
            skeletons = kept_skeletons

        # Prefer core_testable items exclusively when sufficient; keep pedagogical_only/domain_glossary as deficit backfill.
        if skeletons:
            core_skels = [s for s in skeletons if (s.get("quiz_tier") or "core_testable") == "core_testable"]
            if len(core_skels) >= target_count:
                skeletons = core_skels

        # Balance single-word headwords vs multi-word expressions (e.g. 100% single words by default)
        skeletons = cls._balance_single_and_multi_word(skeletons, target_count=target_count, multi_word_ratio=multi_word_ratio)

        # Single-construct SEMANTIC_ANTONYM batched LLM distractor rerank (strict subset & anti-recycling locks)
        rerank_skeletons = [] if skip_single_word_llm_distractors else skeletons
        if rerank_skeletons:
            cls._rerank_semantic_distractors_via_llm(
                rerank_skeletons,
                passage_level=eff_passage,
                batch_target_words=batch_target_words,
                enable_llm_rerank=enable_llm_rerank,
            )

        # Balance Correct Answer Index Distribution evenly across 0, 1, 2, 3 (e.g. 3/3/2/2 for 10 items)
        if skeletons:
            n = len(skeletons)
            target_distribution = [n // 4 + (1 if i < (n % 4) else 0) for i in range(4)]
            balanced_slots = []
            for slot_idx, count in enumerate(target_distribution):
                balanced_slots.extend([slot_idx] * count)
            seed_hash = zlib.crc32("".join(s["target_word"] for s in skeletons).encode("utf-8"))
            rng_state = seed_hash
            for i in range(len(balanced_slots) - 1, 0, -1):
                rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
                j = rng_state % (i + 1)
                balanced_slots[i], balanced_slots[j] = balanced_slots[j], balanced_slots[i]

            for idx, skel in enumerate(skeletons):
                target_w = skel["target_word"]
                cur_opts = skel["prescribed_options"]
                new_slot = balanced_slots[idx]

                other_opts = [opt for opt in cur_opts if opt.lower() != target_w.lower()]
                if len(other_opts) < 3:
                    continue
                new_opts = other_opts[:new_slot] + [target_w] + other_opts[new_slot:]
                skel["prescribed_options"] = new_opts
                skel["correct_answer_index"] = new_slot

        return skeletons
