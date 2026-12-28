import re
import json
import logging
import dataclasses
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union

from .config import config
from .schemas import QuizQualityAuditReport, QuestionAuditItem, DistractorAuditItem
from .llm import LLMClient
from .prompts import Prompts

logger = logging.getLogger("librarian.expert_auditor")


class ExpertAuditor:
    """Level 2 Expert Model Quality Audit (LLM-as-a-Judge).
    
    Conducts high-reasoning semantic evaluation focusing on:
    - Blind Solver Test (independent solving without knowing declared answer)
    - Absolute Single-Fit Validity (verifying exactly one defensible answer)
    - Cognitive Distractor Trap Quality (ensuring distractors represent authentic educational traps)
    """

    @classmethod
    def get_judge_model(cls) -> str:
        """Determines the dedicated model to use for Level 2 judging.

        Never falls back to the active generation model (self-judging is disallowed).
        """
        return str(config.get("judge_model") or "").strip()

    @classmethod
    def resolve_available_judge_model(
        cls,
        active_gen_model: Optional[str] = None,
        judge_model: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Return (judge_model, None) if valid, distinct, and reachable; else (None, reason)."""
        cand = str(judge_model if judge_model is not None else cls.get_judge_model()).strip()
        if not cand:
            return None, "No dedicated judge_model configured; disabling Level 2 audit."
        active_str = str(active_gen_model or "").strip()
        if active_str and LLMClient._normalize_model_id(cand) == LLMClient._normalize_model_id(active_str):
            return (
                None,
                f"judge_model '{cand}' matches active generation model '{active_str}'; self-judging is disallowed, disabling Level 2 audit.",
            )
        health = LLMClient(model=cand).check_health(force=True, model_override=cand)
        if not health.get("online") or not health.get("model_ready"):
            return (
                None,
                f"Configured judge_model '{cand}' is unavailable on {health.get('api_url')}; disabling Level 2 audit.",
            )
        return cand, None

    @classmethod
    def format_quiz_for_blind_audit(
        cls,
        source_text: str,
        questions: List[Dict[str, Any]],
        is_translation: bool = False,
        include_source: bool = True,
        unit_headwords: Optional[List[str]] = None,
    ) -> str:
        """Formats quiz items for expert audit.
        
        For standard reading/vocab/listening quizzes, correct answers are stripped out
        so the expert judge must solve each item blindly.
        For translation quizzes, translation pedagogy requires evaluating the declared target
        translation directly; thus, the declared answer is explicitly presented.
        """
        lines = []
        if include_source and source_text and source_text.strip():
            lines.extend([
                "### SOURCE MATERIAL:",
                source_text.strip(),
                ""
            ])

        if is_translation:
            lines.append("### TRANSLATION QUIZ ITEMS FOR PEDAGOGICAL AUDIT:")
        else:
            lines.append("### QUIZ ITEMS FOR EVALUATION (BLIND SOLVER TEST):")
        
        for idx, q in enumerate(questions):
            raw_text = q.get("question") or q.get("translated_sentence") or f"Question {idx + 1}"
            options = q.get("options", [])
            declared_idx = q.get("correct_answer_index")
            
            # 1. Clean stem: strip markdown emphasis (**bold**, `code`) and accidental answer leaks, while strictly preserving '____' blanks
            clean_stem = str(raw_text)
            clean_stem = re.sub(
                r"(?i)\s*(?:[\(\[\{]\s*(?:correct\s+)?(?:answer|key|target)\s*[:\-]\s*[^)\]}]+[\)\]\}]|\b(?:correct\s+)?(?:answer|key|target)\s*:\s*[A-D]\b)",
                "",
                clean_stem,
            )
            clean_stem = re.sub(r"[*`]", "", clean_stem)
            # Strip standalone single underscore markdown italics (e.g. _word_) without touching multi-underscore blanks (____)
            clean_stem = re.sub(r"(?<!_)_(?!_)", "", clean_stem).strip()

            lines.append(f"Item #{idx + 1}:")
            category = q.get("category", "")
            if category:
                lines.append(f"Skill Category: {category}")
            tgt_word = q.get("target_word", "")
            if tgt_word and not is_translation:
                _BARE_PARTICLE_SET = frozenset({
                    "up", "down", "out", "off", "in", "on", "away", "back", "over",
                    "aside", "ahead", "behind", "through", "into", "around", "about",
                })
                _disp_tgt = tgt_word
                if str(tgt_word).strip().lower() in _BARE_PARTICLE_SET:
                    _bh_cand = str(q.get("base_headword") or "").strip()
                    if not _bh_cand and unit_headwords and idx < len(unit_headwords):
                        _uh = str(unit_headwords[idx] or "").strip()
                        if " " in _uh and str(tgt_word).strip().lower() in _uh.lower().split():
                            _bh_cand = _uh
                    if _bh_cand and " " in _bh_cand:
                        _disp_tgt = f"{_bh_cand} (blank: {tgt_word})"
                lines.append(f"Target Word to Assess: {_disp_tgt}")
                ctx_sense = q.get("contextual_sense", "")
                if ctx_sense:
                    lines.append(f"Intended Contextual Sense: {ctx_sense}")
            timestamp = q.get("timestamp", "")
            if timestamp:
                lines.append(f"Timestamp Segment: {timestamp}")
            lines.append(f"Stem: {clean_stem}")
            
            if is_translation:
                kw = q.get("target_keyword", "")
                grammar = q.get("target_grammar", "")
                flaw_type = q.get("flaw_type", "")
                skeleton = q.get("english_skeleton", "")
                audit_info = q.get("design_audit", "")
                if kw:
                    lines.append(f"Target Keyword: {kw}")
                if grammar:
                    lines.append(f"Target Grammar: {grammar}")
                if flaw_type:
                    lines.append(f"Declared Flaw Type: {flaw_type}")
                if skeleton:
                    lines.append(f"English Skeleton: {skeleton}")
                if audit_info and (not flaw_type or flaw_type not in audit_info):
                    lines.append(f"Design Intent & Grammar Trap Blueprint: {audit_info}")
                if isinstance(declared_idx, int) and 0 <= declared_idx < len(options):
                    declared_letter = chr(65 + declared_idx)
                    lines.append(f"Declared Target Translation: Option [{declared_letter}]")

            lines.append("Options:")
            for opt_idx, opt in enumerate(options):
                clean_opt = str(opt)
                # Strip accidental annotations like "(Correct Answer)", "[Key]", or "Correct Answer"
                # without stripping legitimate phrasal verb options like "answer back" or "key in"
                clean_opt = re.sub(
                    r"(?i)\s*(?:[\(\[\{]\s*(?:correct\s*)?(?:key|answer)\s*[\)\]\}]|\b(?:correct\s+(?:key|answer)|answer\s+key)\b)",
                    "",
                    clean_opt,
                )
                # Strip all markdown formatting to ensure identical plain presentation
                clean_opt = re.sub(r"[*_`]", "", clean_opt).strip()
                letter = chr(65 + opt_idx)
                if is_translation and opt_idx == declared_idx:
                    lines.append(f"  [{letter}] {clean_opt}  <-- [DECLARED TARGET TRANSLATION]")
                else:
                    lines.append(f"  [{letter}] {clean_opt}")
            lines.append("")

        return "\n".join(lines)

    @classmethod
    def audit_quiz(
        cls,
        source_text: str,
        quiz_data: Dict[str, Any],
        judge_model: Optional[str] = None,
        quiz_type: Optional[str] = None,
        target_language: Optional[str] = None,
        unit_headwords: Optional[List[str]] = None,
        unit_grammar_patterns: Optional[List[str]] = None,
        cefr_level: Optional[str] = None,
        unit_slug: Optional[str] = None,
        l1_defects: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Executes Level 2 semantic audit on a quiz payload."""
        questions = quiz_data.get("questions", [])
        if not questions:
            logger.warning("No questions found in quiz data to evaluate.")
            return None

        # Detect quiz modality
        is_video = (quiz_type == "video") or any("timestamp" in q for q in questions if isinstance(q, dict))
        is_translation = (quiz_type == "translation") or any("translated_sentence" in q for q in questions if isinstance(q, dict))
        is_listening = (quiz_type == "listening")
        is_grammar = (quiz_type == "grammar")
        is_vocab = (quiz_type in ("vocabulary", "cloze")) or (not is_translation and not is_video and not is_listening and not is_grammar and any("target_word" in q for q in questions if isinstance(q, dict)))
        is_reading = (quiz_type == "reading")

        # Select specialized prompt template by modality
        if is_video:
            template_name = "expert_audit_video"
        elif is_listening:
            template_name = "expert_audit_listening"
        elif is_translation:
            template_name = "expert_audit_translation"
        elif is_grammar:
            template_name = "expert_audit_grammar"
        elif is_vocab:
            template_name = "expert_audit_vocabulary"
        elif is_reading:
            template_name = "expert_audit_reading"
        else:
            template_name = "expert_audit"

        eval_model = judge_model or cls.get_judge_model()
        # For listening and video templates, {source_text} already has its own dedicated section
        # so we do not duplicate it inside {quiz_content}.
        has_separate_source_section = template_name in ("expert_audit_listening", "expert_audit_video")
        formatted_content = cls.format_quiz_for_blind_audit(
            source_text,
            questions,
            is_translation=is_translation,
            include_source=not has_separate_source_section,
            unit_headwords=unit_headwords,
        )
        if l1_defects:
            cleaned_defects = []
            for d in l1_defects:
                ds = str(d).strip()
                if not ds:
                    continue
                if is_reading and "Lexical leakage detected" in ds:
                    # Strip verbatim quoted key option so the blind test-solver is not spoiled
                    ds = re.sub(r'\):\s*"[^"]*"$', ')', ds)
                cleaned_defects.append(f"- {ds}")
            l1_lines = "\n".join(cleaned_defects)
            if l1_lines:
                if is_reading:
                    cure_hint = (
                        "Do NOT mark these items as PASS; triage each flagged item as REWRITE (or REPAIR) and provide a clean `cured_question` "
                        "that resolves the exact defect below while preserving passage grounding and staying within the target CEFR vocabulary ceiling "
                        "(e.g., for lexical leakage, lightly paraphrase using simple CEFR-appropriate words without introducing out-of-level vocabulary):"
                    )
                else:
                    cure_hint = (
                        "Do NOT mark these items as PASS; provide a non-null `cured_question` fixing each defect within the target CEFR ceiling "
                        "(Use `REPAIR` with `single_fit_valid = true`, true `blind_solved_index` — do NOT fabricate `-1` — for surface/echo defects; "
                        "`REWRITE` with `single_fit_valid = false` only for fatal defects):"
                    )
                formatted_content = (
                    f"{formatted_content}\n\n"
                    "### PRE-AUDIT LEVEL-1 DETERMINISTIC DEFECTS (MUST CURE):\n"
                    f"{cure_hint}\n"
                    f"{l1_lines}"
                )

        raw_prompt, schema_cls = Prompts.get(template_name)
        lang = target_language or "Simplified Chinese"
        
        # Build unit vocabulary list display if provided (deduplicated by canonical lemma)
        unit_vocab_str = ""
        if unit_headwords:
            try:
                from .linguistics import LinguisticEngine as _LE
            except Exception:
                _LE = None
            seen_lemmas = set()
            clean_hws = []
            for h in unit_headwords:
                hw = h.strip()
                if not hw:
                    continue
                low = hw.lower()
                if " " not in low and _LE is not None:
                    lem = (_LE.lemma_of(low) or low).lower()
                else:
                    lem = low
                if lem in seen_lemmas:
                    continue
                seen_lemmas.add(lem)
                clean_hws.append(hw)
            unit_vocab_str = "     " + json.dumps(clean_hws)
        else:
            unit_vocab_str = "     (No explicit unit vocabulary list supplied. Rely on declared target keywords.)"

        # Build unit grammar patterns display if provided
        unit_grammar_str = ""
        if unit_grammar_patterns:
            unit_grammar_str = "\n".join(f"     {p}" for p in unit_grammar_patterns if p.strip())
        else:
            unit_grammar_str = "     (No explicit unit grammar list supplied. Rely on declared target grammar.)"

        resolved_cefr = (cefr_level or quiz_data.get("cefr_level") or "B2").upper()

        resolved_source_text = ""
        if isinstance(source_text, list):
            resolved_source_text = "\n".join(
                f"{t.get('speaker', 'Speaker')}: {t.get('text', '')}" if isinstance(t, dict) else str(t)
                for t in source_text
            ).strip()
        elif isinstance(source_text, str):
            resolved_source_text = source_text.strip()
        elif source_text:
            resolved_source_text = str(source_text).strip()

        format_kwargs = {
            "target_language": lang,
            "content": formatted_content,
            "quiz_content": formatted_content,
            "source_text": resolved_source_text if resolved_source_text else "(No explicit source transcript/dialogue provided.)",
            "total_items": len(questions),
            "unit_vocabulary_list": unit_vocab_str,
            "vocabulary_list": unit_vocab_str,
            "unit_grammar_list": unit_grammar_str,
            "grammar_list": unit_grammar_str,
            "cefr_level": resolved_cefr
        }

        try:
            full_prompt = raw_prompt.format(**format_kwargs)
        except KeyError:
            # Fallback if template doesn't expect all keys
            full_prompt = raw_prompt
            for k, v in format_kwargs.items():
                full_prompt = full_prompt.replace(f"{{{k}}}", str(v))

        system_content = f"You are an elite Psychometrician and Lead Assessment Auditor specializing in standardized CEFR {resolved_cefr} language testing."
        user_content = full_prompt
        if "### SYSTEM ###" in full_prompt and "### USER ###" in full_prompt:
            parts = full_prompt.split("### USER ###", 1)
            system_content = parts[0].replace("### SYSTEM ###", "").strip()
            # If system_content contains {cefr_level}, replace it
            system_content = system_content.replace("{cefr_level}", resolved_cefr)
            user_content = parts[1].strip()

        # Resolve clean unit-first audit task name
        resolved_unit = (
            unit_slug
            or quiz_data.get("unit")
            or quiz_data.get("unit_slug")
            or ""
        )
        if not resolved_unit:
            m = re.search(r"(Book_\d+_Unit_\d+(?:_[A-Za-z0-9]+)?)", str(quiz_data.get("title", "")))
            if m:
                resolved_unit = m.group(1)

        task_unit_prefix = f"{resolved_unit}_" if resolved_unit else ""
        audit_modality = str(quiz_type or "quiz").lower()
        audit_task_name = f"{task_unit_prefix}audit_{audit_modality}"

        llm = LLMClient(model=eval_model)
        logger.info(f"Initiating Level 2 Expert Quality Audit via judge model: {eval_model}...")

        try:
            def _audit_structural_defect(rep_dict, expected_n: int):
                a_qs = (rep_dict.get("questions") or []) if isinstance(rep_dict, dict) else []
                if len(a_qs) < expected_n:
                    return f"cardinality deficit ({len(a_qs)}/{expected_n} items)"
                for qa in a_qs:
                    if not isinstance(qa, dict):
                        continue
                    triage = str(qa.get("triage_action") or "").strip().upper()
                    has_cure = isinstance(qa.get("cured_question"), dict) and bool(qa.get("cured_question"))
                    if qa.get("single_fit_valid") is False and triage == "PASS" and not has_cure:
                        return (
                            f"contradictory triage on Item #{qa.get('item_index')} "
                            f"(single_fit_valid=False with triage_action=PASS and cured_question=None)"
                        )
                    if triage in ("REPAIR", "REWRITE") and not has_cure:
                        return (
                            f"missing cured_question on Item #{qa.get('item_index')} "
                            f"(triage_action={triage})"
                        )
                return None

            report_dict = None
            best_defect = "empty"
            for _attempt in range(2):
                attempt_user_content = user_content
                if _attempt == 1 and best_defect:
                    attempt_user_content = (
                        f"{user_content}\n\n"
                        f"[PROTOCOL CORRECTION]: Previous audit failed validation ({best_defect}). "
                        f"Every REPAIR or REWRITE item MUST include a complete non-null cured_question object."
                    )
                report_obj = llm.chat(
                    [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": attempt_user_content}
                    ],
                    schema=schema_cls,
                    task_name=audit_task_name,
                    _disable_qa_retry=True # Avoid infinite recursive audits
                )
                if not report_obj:
                    continue
                cand_dict = dataclasses.asdict(report_obj) if dataclasses.is_dataclass(report_obj) else report_obj
                if not isinstance(cand_dict, dict):
                    continue
                defect = _audit_structural_defect(cand_dict, len(questions))
                if report_dict is None or defect is None or (
                    best_defect is not None
                    and len(cand_dict.get("questions", []) or []) > len(report_dict.get("questions", []) or [])
                ):
                    report_dict = cand_dict
                    best_defect = defect
                if defect is None:
                    break
                if _attempt == 0:
                    logger.warning(f"[AUDIT RETRY] {defect}. Retrying Level 2 audit once...")

            if not report_dict:
                logger.error("Expert auditor returned empty report.")
                return None

            report_dict.setdefault("quiz_title", quiz_data.get("title") or "Assessment Audit")

            # ------------------------------------------------------------------
            # Post-audit blind-solve cross-check.
            #
            # The LLM judge is authoritative on pass/fail (overall_quality_score
            # + single_fit_valid). This block does NOT hard-veto on a raw
            # agreement ratio -- that would penalise good items simply because a
            # possibly-less-capable judge guessed wrong. Instead it:
            #   * aligns report items to the source by `item_index` (fallback:
            #     position) so comparisons are never misaligned;
            #   * skips items whose declared key is missing/out-of-range so we
            #     never fabricate a "match" or a "divergence";
            #   * records every divergence as evidence in `diagnostic_feedback`;
            #   * downgrades `pass_audit` ONLY on a *confident* ("Definite")
            #     divergence, the genuine double-key / key-leak signal.
            # ------------------------------------------------------------------
            audit_questions = report_dict.get("questions", []) or []
            if len(audit_questions) < len(questions):
                logger.warning(
                    f"[CARDINALITY DEFICIT] Level 2 Expert Audit returned only {len(audit_questions)}/{len(questions)} items! "
                    f"Possible LLM early truncation."
                )
            by_index = {}
            positional = []
            for qa in audit_questions:
                if not isinstance(qa, dict):
                    continue
                positional.append(qa)
                ii = qa.get("item_index")
                if isinstance(ii, int) and not isinstance(ii, bool) and ii not in by_index:
                    by_index[ii] = qa

            raw_indices = [qa.get("item_index") for qa in audit_questions if isinstance(qa.get("item_index"), int) and not isinstance(qa.get("item_index"), bool)]
            is_one_based = bool(raw_indices and (0 not in raw_indices or max(raw_indices) == len(questions)))

            def _opt_letter(idx, n):
                if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < n:
                    return chr(65 + idx)
                return str(idx)

            comparable = 0
            confirmed = 0
            confident_divergences = 0
            unsolvable_count = 0
            for idx, q in enumerate(questions):
                declared_raw = q.get("correct_answer_index")
                # Only trust a declared key that is a valid option index.
                if not isinstance(declared_raw, int) or isinstance(declared_raw, bool):
                    continue
                n_opts = len(q.get("options", []) or [])
                if n_opts > 0 and not (0 <= declared_raw < n_opts):
                    continue

                # Match audit item using detected indexing base (1-based vs 0-based), fallback to positional
                target_key = (idx + 1) if is_one_based else idx
                q_audit = by_index.get(target_key)
                if q_audit is None and idx < len(positional):
                    q_audit = positional[idx]
                if q_audit is None:
                    continue

                blind_raw = q_audit.get("blind_solved_index")
                if not isinstance(blind_raw, int) or isinstance(blind_raw, bool):
                    continue

                # Sanitize distractor trap_type assignments against declared key
                distractors = q_audit.get("distractors", [])
                if isinstance(distractors, list):
                    for d_idx, d_item in enumerate(distractors):
                        if not isinstance(d_item, dict):
                            continue
                        t_type = str(d_item.get("trap_type", ""))
                        if d_idx == declared_raw:
                            d_item["trap_type"] = "None (Correct Answer)"
                        elif "correct" in t_type.lower():
                            d_item["trap_type"] = "Plausible Real-World Distractor"

                # Deterministic Countability-Agreement False Double-Key Guard:
                # If the judge solved the correct answer (blind_raw == declared_raw) but flagged a false double-key
                # on a strictly [uncountable] mass-noun distractor (e.g. 'equipment', 'machinery', 'furniture') when
                # the stem explicitly contains a countable-only determiner/quantifier ('many', 'several', 'various',
                # 'numerous', 'fewer', 'two', 'three', 'these', 'those', 'each', 'every', 'a', 'an', 'one', 'another')
                # or plural verb agreement, deterministically veto the false double-key alarm.
                if blind_raw == declared_raw and not q_audit.get("single_fit_valid", True) and isinstance(distractors, list):
                    stem_text = str(q.get("question") or "")
                    has_countable_det_before_blank = bool(
                        re.search(
                            r"\b(?:many|several|various|numerous|fewer|two|three|four|five|these|those|both|each|every|a|an|a\(n\)|one|another)\s+(?:[a-zA-Z\-]+\s+){0,2}_{2,}\b",
                            stem_text,
                            flags=re.IGNORECASE,
                        )
                        or re.search(r"\b_{2,}\s+(?:are|were|have)\b", stem_text, flags=re.IGNORECASE)
                    )
                    if has_countable_det_before_blank:
                        from .linguistics import LinguisticEngine
                        non_key_dks = [
                            (d_idx, d_item)
                            for d_idx, d_item in enumerate(distractors)
                            if isinstance(d_item, dict) and d_idx != declared_raw and d_item.get("is_double_key")
                        ]
                        if non_key_dks:
                            all_uncountable_clashes = True
                            for _, d_item in non_key_dks:
                                d_txt = str(d_item.get("option_text") or "").strip().lower()
                                d_prof = LinguisticEngine.get_word_gram_profile(d_txt)
                                if not (d_prof.get("uncountable") and not d_prof.get("countable")):
                                    all_uncountable_clashes = False
                                    break
                            if all_uncountable_clashes:
                                for d_idx, d_item in enumerate(distractors):
                                    if isinstance(d_item, dict):
                                        d_item["is_double_key"] = False
                                        if d_idx != declared_raw and "double" in str(d_item.get("trap_type", "")).lower():
                                            d_item["trap_type"] = "Morphological/Register Contrast"
                                q_audit["single_fit_valid"] = True
                                q_audit["confidence"] = "Definite"
                                q_audit["triage_action"] = "PASS"
                                q_audit["cured_question"] = None
                                q_audit["pedagogical_score"] = max(int(q_audit.get("pedagogical_score") or 92), 92)
                                q_audit["diagnostic_feedback"] = (
                                    "Valid item. The countable determiner before the blank grammatically requires a countable noun, "
                                    "disqualifying uncountable mass-noun distractors via determiner-number agreement."
                                )

                # Check for unsolvable / ambiguous item (-1)
                if blind_raw == -1:
                    unsolvable_count += 1
                    # Ensure single_fit_valid is marked False since no unique answer could be solved
                    q_audit["single_fit_valid"] = False
                    feedback = str(q_audit.get("diagnostic_feedback", ""))
                    ambig_msg = "[UNSOLVABLE: Blind solver found question ambiguous or structurally flawed (-1)]"
                    if ambig_msg not in feedback:
                        q_audit["diagnostic_feedback"] = f"{ambig_msg} {feedback}".strip()
                    logger.warning(f"Item #{idx + 1} blind solver deemed unsolvable (-1, ambiguous/flawed).")
                    continue

                comparable += 1

                if blind_raw == declared_raw:
                    confirmed += 1
                    continue

                # Divergence: blind solve disagrees with the declared key.
                confidence = str(q_audit.get("confidence", "")).strip()
                is_confident = confidence.lower() == "definite"
                if is_confident:
                    confident_divergences += 1

                declared_letter = _opt_letter(declared_raw, n_opts)
                blind_letter = _opt_letter(blind_raw, n_opts)
                raw_feedback = str(q_audit.get("diagnostic_feedback", "")).strip()
                feedback = raw_feedback
                if is_confident:
                    div_msg = f"[DIVERGENCE: Declared {declared_letter} vs Blind-Solved {blind_letter}, Confident (possible double-key)]"
                else:
                    div_msg = f"[DIVERGENCE: Declared {declared_letter} vs Blind-Solved {blind_letter}, Confidence={confidence or 'unknown'}]"
                if div_msg not in feedback:
                    q_audit["diagnostic_feedback"] = f"{div_msg} {feedback}".strip()
                logger.warning(
                    f"Item #{idx + 1} blind-solver divergence: declared [{declared_letter}] "
                    f"vs solved [{blind_letter}] (confidence={confidence or 'unknown'}); "
                    f"{'veto signal' if is_confident else 'evidence only'}."
                )

                if (
                    is_confident
                    and quiz_type in ("listening", "reading", "video")
                    and 0 <= blind_raw < n_opts
                    and q_audit.get("single_fit_valid", True)
                    and not q_audit.get("cured_question")
                ):
                    cured = dict(q)
                    cured["correct_answer_index"] = blind_raw
                    correct_opt_text = str((q.get("options") or [])[blind_raw]).strip()
                    if raw_feedback:
                        cured["explanation"] = f"The correct answer is '{correct_opt_text}'. {raw_feedback}"
                    else:
                        cured["explanation"] = f"The correct answer is '{correct_opt_text}' based on the source text."
                    q_audit["triage_action"] = "REPAIR"
                    q_audit["cured_question"] = cured
                    if isinstance(distractors, list):
                        for d_idx, d_item in enumerate(distractors):
                            if not isinstance(d_item, dict):
                                continue
                            if d_idx == blind_raw:
                                d_item["trap_type"] = "None (Correct Answer)"
                            elif d_idx == declared_raw:
                                d_item["trap_type"] = "Plausible Real-World Distractor"
                    logger.info(
                        f"Item #{idx + 1} blind-solver Definite divergence auto-synthesized REPAIR cure: "
                        f"key [{declared_letter}] -> [{blind_letter}]."
                    )

            # Accuracy is reported over all expected items so early truncation cannot claim 100% accuracy.
            expected_comparable = max(comparable, len(questions))
            blind_accuracy = round(confirmed / expected_comparable, 3) if expected_comparable > 0 else 1.0
            report_dict["blind_solve_accuracy"] = blind_accuracy
            report_dict["blind_solve_comparable"] = comparable
            report_dict["blind_solve_confident_divergences"] = confident_divergences
            report_dict["blind_solve_unsolvable_count"] = unsolvable_count

            # Run deterministic scoring reconciliation
            cls.reconcile_report_scores(
                report_dict,
                quiz_type=quiz_type,
                confident_divergences=confident_divergences,
                total_items=len(questions)
            )

            # Synchronize penalized score into the written task log file if needed
            try:
                penalized_score = report_dict.get("overall_quality_score", 100)
                base_avg = report_dict.get("base_quality_score", penalized_score)
                flawed_count = (
                    len(report_dict.get("flawed_item_indices", []))
                    + confident_divergences
                    + int(report_dict.get("missing_audit_items", 0) or 0)
                )
                latest_log = getattr(llm, "last_log_path", None)
                if not latest_log or not Path(latest_log).exists():
                    logs_dir = Path(config.project_root).resolve() / "logs"
                    matching_logs = sorted(
                        logs_dir.glob(f"*{audit_task_name}*.log"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True
                    )
                    if not matching_logs:
                        safe_prefix = re.sub(r'[\\/:*?"<>|\r\n]+', '_', f"expert_audit_{quiz_data.get('title', 'quiz')[:20]}").strip('_')
                        matching_logs = sorted(logs_dir.glob(f"*_{safe_prefix}*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if matching_logs:
                        latest_log = matching_logs[0]
                if latest_log and Path(latest_log).exists():
                    log_file = Path(latest_log)
                    log_txt = log_file.read_text(encoding="utf-8")
                    if "=== COMPOSITE_SCORE:" in log_txt:
                        log_txt = re.sub(
                            r"(?:=== L2_QUALITY_SCORE:\s*[\d\.]+%\s*===\n)?=== COMPOSITE_SCORE:\s*[\d\.]+%\s*===",
                            f"=== L2_QUALITY_SCORE: {penalized_score}.0% ===\n=== COMPOSITE_SCORE: {penalized_score}.0% ===\n=== L2_PENALTY: Capped from Base {base_avg}% due to {flawed_count} Flaw(s) ===",
                            log_txt
                        )
                        log_file.write_text(log_txt, encoding="utf-8")
            except Exception as log_sync_err:
                logger.debug(f"Could not sync penalized score to log file: {log_sync_err}")

            return report_dict

        except Exception as e:
            logger.error(f"Level 2 Expert Quality Audit failed with exception: {e}", exc_info=True)
            return None

    @classmethod
    def reconcile_report_scores(
        cls,
        report_dict: Dict[str, Any],
        quiz_type: str = "vocabulary",
        confident_divergences: int = 0,
        total_items: int = 0
    ) -> Dict[str, Any]:
        """Strict deterministic mathematical reconciliation of expert audit scores:
        1. Normalizes all boolean and string values.
        2. Detects fatal defects (double-keys, ungrammatical keys, reversed distractors, truncated items).
        3. Forces defective items to score 20.
        4. Calculates base average across all expected items (missing items score 0).
        5. Enforces hard cap at 70 (or 59 on truncation) if any fatal flaw exists, setting pass_audit = False.
        """
        if not report_dict or not isinstance(report_dict, dict):
            return report_dict

        report_dict.setdefault("quiz_title", "Assessment Audit")
        audit_questions = report_dict.get("questions", [])
        if not total_items and audit_questions:
            total_items = len(audit_questions)

        missing_items_count = max(0, total_items - len(audit_questions)) if total_items > 0 else 0
        report_dict["missing_audit_items"] = missing_items_count

        # 1. Deterministic Item Score Reconciliation & Robust Type Normalization
        for idx, qa in enumerate(audit_questions):
            if not isinstance(qa, dict):
                continue
            
            # Robust boolean normalization
            single_valid = qa.get("single_fit_valid", True)
            if isinstance(single_valid, str):
                single_valid = single_valid.strip().lower() in ("true", "yes", "1")
            elif not isinstance(single_valid, bool):
                single_valid = bool(single_valid)

            # Robust confidence normalization
            conf = qa.get("confidence")
            if isinstance(conf, str):
                conf = conf.strip().capitalize()
                qa["confidence"] = conf

            # Semantic fatality check in feedback (catch inverted keys or ungrammatical keys marked valid by accident)
            diag = str(qa.get("diagnostic_feedback", "")).lower()
            is_negated = any(neg in diag for neg in ["no double", "not a double", "avoids double", "neither double", "without double"])
            if not is_negated and any(kw in diag for kw in [
                "fatally flawed", "fatal flaw", "declared key is ungrammatical", "declared target translation is ungrammatical",
                "invalid double-key", "exhibits an invalid double", "presents a double-key", "is the to"
            ]):
                single_valid = False

            # Normalize triage_action
            triage = str(qa.get("triage_action", "PASS")).strip().upper()
            if triage not in ("PASS", "REPAIR", "REWRITE"):
                if not single_valid:
                    triage = "REWRITE"
                else:
                    triage = "PASS"
            # If item is fatally flawed but model declared PASS, elevate triage to REPAIR or REWRITE
            if not single_valid and triage == "PASS":
                triage = "REWRITE" if any(w in diag for w in ["fatal", "rewrite", "broken", "fidelity", "mismatch"]) else "REPAIR"
            qa["triage_action"] = triage

            qa["single_fit_valid"] = single_valid

            if not single_valid:
                # Fatal flaw penalty: 20 points
                qa["pedagogical_score"] = 20
            else:
                raw_ped = qa.get("pedagogical_score")
                if isinstance(raw_ped, (int, float)) and 0 <= raw_ped <= 100:
                    qa["pedagogical_score"] = int(round(raw_ped))
                else:
                    qa["pedagogical_score"] = 90

                # Enforce REPAIR triage when >= 2 non-key distractors are trivial giveaways
                flawed_distractor_count = 0
                for d in qa.get("distractors") or []:
                    if not isinstance(d, dict):
                        continue
                    trap_t = str(d.get("trap_type", "")).strip()
                    if trap_t == "None (Correct Answer)":
                        continue
                    rating = str(d.get("plausibility_rating", "")).strip()
                    if rating == "Low (Flawed)" or "trivial giveaway" in trap_t.lower():
                        flawed_distractor_count += 1
                if flawed_distractor_count >= 2:
                    qa["pedagogical_score"] = min(qa["pedagogical_score"], 75)
                    if qa["triage_action"] == "PASS":
                        qa["triage_action"] = "REPAIR"

        # Calculate translation accuracy or blind accuracy
        denom_items = max(len(audit_questions), total_items) if total_items else len(audit_questions)
        if quiz_type == "translation":
            raw_model_acc = report_dict.get("blind_solve_accuracy")
            if isinstance(raw_model_acc, (int, float)) and 0 <= raw_model_acc <= 100 and missing_items_count == 0:
                acc_val = raw_model_acc / 100.0 if raw_model_acc > 1.0 else raw_model_acc
                report_dict["blind_solve_accuracy"] = round(acc_val, 3)
            else:
                valid_items = sum(
                    1 for qa in audit_questions
                    if isinstance(qa, dict) and qa.get("single_fit_valid") is not False and qa.get("confidence") == "Definite"
                )
                report_dict["blind_solve_accuracy"] = round(valid_items / denom_items, 3) if denom_items else 1.0
        else:
            blind_acc = report_dict.get("blind_solve_accuracy")
            if isinstance(blind_acc, (int, float)):
                acc_val = blind_acc / 100.0 if blind_acc > 1.0 else blind_acc
                if missing_items_count > 0 and denom_items > 0 and len(audit_questions) > 0:
                    acc_val = min(acc_val, len(audit_questions) / denom_items)
                report_dict["blind_solve_accuracy"] = round(acc_val, 3)
            else:
                valid_items = sum(
                    1 for qa in audit_questions
                    if isinstance(qa, dict) and qa.get("single_fit_valid") is not False
                )
                report_dict["blind_solve_accuracy"] = round(valid_items / denom_items, 3) if denom_items else 1.0

        item_scores = [qa["pedagogical_score"] for qa in audit_questions if isinstance(qa, dict)]
        score_denom = max(len(item_scores), total_items) if total_items else len(item_scores)
        base_avg = round(sum(item_scores) / score_denom) if score_denom else 100
        report_dict["base_quality_score"] = base_avg

        flawed_items = [
            qa.get("item_index", idx + 1)
            for idx, qa in enumerate(audit_questions)
            if isinstance(qa, dict) and not qa.get("single_fit_valid")
        ]
        report_dict["flawed_item_indices"] = flawed_items
        total_fatal_flaws = confident_divergences + len(flawed_items) + missing_items_count

        if total_fatal_flaws > 0:
            report_dict["pass_audit"] = False
            cap_limit = 59 if missing_items_count > 0 else 70
            penalized_score = min(int(base_avg), cap_limit)
            report_dict["overall_quality_score"] = penalized_score

            # Reconcile summary verdict with transparent disclosure
            current_summary = str(report_dict.get("summary_verdict", ""))
            clean_summary = re.sub(
                r'^(?:\[REVIEW NEEDED:[^\]]*\]\.?\s*)+',
                '',
                current_summary
            ).strip()
            clean_summary = re.sub(
                r'(?i)(?:no\s+(?:fatal\s+flaws?|double[\-\s]*keys?)[^.\n]*[.\n]*)',
                '',
                clean_summary
            ).strip()

            flaw_details = []
            if missing_items_count > 0:
                flaw_details.append(f"audit truncated ({len(audit_questions)}/{total_items} items evaluated)")
            if confident_divergences > 0:
                flaw_details.append(f"{confident_divergences} blind-solve divergence(s)")
            if flawed_items:
                flawed_str = ", ".join(f"#{i}" for i in flawed_items)
                flaw_details.append(f"single-fit failed in Item {flawed_str}")
            
            flag_notice = f"[REVIEW NEEDED: Base Quality {base_avg}%, capped to {penalized_score}% due to {'; '.join(flaw_details)}]."
            report_dict["summary_verdict"] = f"{flag_notice} {clean_summary}".strip()
            logger.warning(
                f"Level 2 Audit flagged for review: base {base_avg}% capped to {penalized_score}% "
                f"due to {total_fatal_flaws} flaw(s) ({', '.join(flaw_details)})."
            )
        else:
            report_dict["overall_quality_score"] = base_avg
            report_dict["pass_audit"] = (base_avg >= 80)

        return report_dict

    @classmethod
    def get_defective_item_indices(cls, audit_report: Dict[str, Any]) -> List[int]:
        """Identifies 0-indexed positions of questions that failed psychometric audit gates.
        A question is marked defective if:
        - single_fit_valid is False
        - pedagogical_score < 75
        - blind-solve divergence was detected ([DIVERGENCE:)
        """
        if not audit_report or not audit_report.get("questions"):
            return []

        raw_questions = audit_report.get("questions", [])
        # Determine if LLM used 1-based indexing (e.g. indices 1..N instead of 0..N-1)
        raw_indices = [q.get("item_index") for q in raw_questions if isinstance(q.get("item_index"), int) and not isinstance(q.get("item_index"), bool)]
        is_one_based = bool(raw_indices and (0 not in raw_indices or max(raw_indices) == len(raw_questions)))

        defective = []
        for idx, q_audit in enumerate(raw_questions):
            item_raw = q_audit.get("item_index")
            if isinstance(item_raw, int) and not isinstance(item_raw, bool):
                item_idx = (item_raw - 1) if is_one_based else item_raw
            else:
                item_idx = idx

            single_valid = q_audit.get("single_fit_valid", True)
            if isinstance(single_valid, str):
                single_valid = single_valid.strip().lower() in ("true", "yes", "1")
            
            q_score = q_audit.get("pedagogical_score", 100)
            diag = q_audit.get("diagnostic_feedback", "")

            # Check if this item failed core quality gates
            has_divergence = "[DIVERGENCE:" in diag
            has_low_score = q_score < 75
            has_invalid_single_fit = not single_valid

            if has_invalid_single_fit or has_divergence or has_low_score:
                defective.append(item_idx)

        return sorted(list(set(defective)))

    @classmethod
    def generate_surgical_critique(
        cls,
        audit_report: Dict[str, Any],
        full_quiz_questions: List[Dict[str, Any]],
        defective_indices: List[int],
        target_language: Optional[str] = None,
        template_name: str = "vocabulary",
        unit_headwords: Optional[List[str]] = None
    ) -> str:
        """Constructs focused critique feedback instructing the LLM to rewrite ONLY the defective items.
        Passes the exact defect reasons for each flagged item while locking approved items.
        """
        audit_questions = audit_report.get("questions", [])
        audit_map = {}
        for q in audit_questions:
            idx = q.get("item_index")
            if isinstance(idx, int):
                # Account for potential 1-based indexing in report
                zero_idx = (idx - 1) if (idx > 0 and 0 not in [x.get("item_index") for x in audit_questions]) else idx
                audit_map[zero_idx] = q

        lang = target_language or "Simplified Chinese"
        
        # Differentiate surgical mandate title based on quiz template
        t_lower = str(template_name or "vocabulary").lower()
        if "translation" in t_lower:
            mandate_title = f"SURGICAL TRANSLATION ASSESSMENT REPAIR ({lang}-to-English)"
        elif "reading" in t_lower:
            mandate_title = "SURGICAL READING COMPREHENSION REPAIR"
        elif "grammar" in t_lower:
            mandate_title = "SURGICAL GRAMMAR ASSESSMENT REPAIR"
        elif "video" in t_lower or "listening" in t_lower:
            mandate_title = f"SURGICAL {t_lower.upper()} QUIZ REPAIR"
        else:
            mandate_title = "SURGICAL VOCABULARY ASSESSMENT REPAIR"

        feedback_lines = [
            f"## SECTION 1: AUDIT DIAGNOSTIC REPORT ({mandate_title})",
            f"The quality auditor verified your initial draft. Exactly {len(defective_indices)} defective item(s) require targeted repair.",
            "Review the specific defects and diagnostics below:\n"
        ]

        def _clean_diagnostic(raw_diag: str) -> str:
            """Strips internal auditor self-corrections, leaving only actionable defects."""
            text = str(raw_diag or "").strip()
            # Remove trailing CoT rumination like 'Wait, why... Let's re-evaluate...'
            text = re.sub(r'(?i)\b(?:wait[,\s]|let\'s\s+re-?evaluate|ah[,\s]|no[,\.\s]).*$', '', text)
            return text.strip() or raw_diag.strip()

        for def_idx in defective_indices:
            orig_q = full_quiz_questions[def_idx] if 0 <= def_idx < len(full_quiz_questions) else {}
            q_audit = audit_map.get(def_idx, {})

            item_display_num = def_idx + 1
            score = q_audit.get("pedagogical_score", 0)
            raw_diag = q_audit.get("diagnostic_feedback", "").strip()
            clean_diag = _clean_diagnostic(raw_diag)

            # Collect flawed distractor details
            flawed_reasons = []
            for d in q_audit.get("distractors", []):
                rating = d.get("plausibility_rating", "")
                rationale = d.get("elimination_rationale") or d.get("trap_type") or ""
                label = d.get("option_letter") or d.get("option_text") or ""
                is_flawed = (rating == "Low (Flawed)") or (d.get("is_plausible") is False)
                if is_flawed or "double" in rationale.lower() or "synonym" in rationale.lower():
                    flawed_reasons.append(f"Option [{label}]: {rationale}")

            defect_payload = {
                "item_index": item_display_num,
                "expert_audit_score": f"{score}/100",
                "expert_diagnostic": clean_diag,
                "flawed_distractors": flawed_reasons,
                "original_item_json": orig_q
            }

            feedback_lines.append(f"### [DEFECTIVE ITEM #{item_display_num}]")
            feedback_lines.append("```json")
            feedback_lines.append(json.dumps(defect_payload, ensure_ascii=False, indent=2))
            feedback_lines.append("```")

            # Concise item-specific repair directive
            if "translated_sentence" in orig_q:
                kw = orig_q.get("target_keyword", "")
                if "fidelity" in clean_diag.lower() or "mismatch" in clean_diag.lower() or "broken" in clean_diag.lower() or score <= 20:
                    feedback_lines.append(
                        f"👉 REQUIRED REVISION FOR ITEM #{item_display_num}: "
                        f"Rewrite a completely NEW, natural {lang} sentence that genuinely expresses '{kw}'. "
                        f"Create a matching English skeleton and 4 parallel options. DO NOT reuse the flawed original stem."
                    )
                else:
                    feedback_lines.append(
                        f"👉 REQUIRED REVISION FOR ITEM #{item_display_num}: "
                        f"Repair the flagged distractors for '{kw}'. Ensure the slot option seamlessly completes the sentence."
                    )
            else:
                target_w = orig_q.get("target_word", "") or orig_q.get("word", "")
                feedback_lines.append(
                    f"👉 REQUIRED REVISION FOR ITEM #{item_display_num} (Target Word: {target_w}): "
                    f"Keep target '{target_w}'. Sharpen stem context and provide 4 distinct options with exactly one valid key."
                )
            feedback_lines.append("")

        feedback_lines.append("🛑 MANDATE: Regenerate ONLY the defective items listed above into 'questions'. Keep all passed items untouched. Return the complete corrected JSON.")

        return "\n".join(feedback_lines)

    @classmethod
    def generate_critique_feedback(cls, audit_report: Dict[str, Any]) -> str:
        """Transforms a failed Level 2 Audit Report into surgical self-correction feedback for the LLM."""
        feedback_lines = [
            "### 🚨 LEVEL 2 QUALITY AUDIT DEFECT TICKET",
            "Fix ONLY the following defective item(s) while keeping all valid items completely intact:\n"
        ]

        for q_audit in audit_report.get("questions", []):
            item_num = q_audit.get("item_index", 0) + 1
            diag = q_audit.get("diagnostic_feedback", "").strip()
            single_valid = q_audit.get("single_fit_valid", True)
            q_score = q_audit.get("pedagogical_score", 100)

            flaws = []
            if not single_valid:
                flaws.append("Multiple defensible keys or missing single valid key")
            if "[DIVERGENCE:" in diag:
                flaws.append("Blind-solver picked different option; stem or evidence is ambiguous")

            # Check for low quality distractors
            for d in q_audit.get("distractors", []):
                if d.get("plausibility_rating") == "Low (Flawed)" or d.get("is_plausible") is False:
                    label = d.get("option_letter") or d.get("option_text") or ""
                    reason = d.get("elimination_rationale") or d.get("trap_type") or "Flawed distractor"
                    flaws.append(f"Option [{label}]: {reason}")

            if flaws or q_score < 80:
                feedback_lines.append(f"- [FIELD]: `questions[{item_num - 1}]`")
                if flaws:
                    feedback_lines.append(f"  [ERROR]: {'; '.join(flaws)}")
                elif diag:
                    feedback_lines.append(f"  [ERROR]: {diag}")
                feedback_lines.append("  [LOOKUP]: `### PASSAGE (WITH NUMBERED SENTENCES) ###` or `PASSAGE:`")

        feedback_lines.append("")
        feedback_lines.append("🛑 MANDATE: Ensure strictly ONE defensible key with unambiguous evidence. Align 'correct_answer_index' (0 for A, 1 for B, 2 for C, 3 for D). Return ONLY the complete corrected JSON object.")

        return "\n".join(feedback_lines)


