"""
Reading comprehension blueprint generation and 10 psychometric distractor fallacy operators.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from librarian.config import MAX_READING_QUESTIONS

from .quiz_reading_models import (
    CEFRDifficultyTier,
    DiscourseGraph,
    DiscourseItemBlueprint,
    DiscourseRelationType,
    DistractorFallacyOperator,
    EXPLICIT_CONTRAST_REGEX,
    PrescribedDistractor,
    ReadingDistractorSpec,
    ReadingItemBlueprint,
    STRONG_STANCE_REGEX,
)

from .reading_anchor_preselector import preselect_reading_anchors

logger = logging.getLogger("librarian.linguistics")


class QuizReadingBlueprintsMixin:
    """
    Mixin providing psychometrically audited reading micro-task blueprints.
    """

    @classmethod
    def build_discourse_blueprints(
        cls,
        text: str,
        count: int = 5,
        cefr_level: Optional[str] = None,
        enable_llm_preselect: Optional[bool] = None,
    ) -> List[ReadingItemBlueprint]:
        """
        Builds psychometrically audited reading micro-task blueprints with 3-tier difficulty calibration:
        - Foundational (A1, A2): Simple stems, near-paraphrase keys, accessible distractors.
        - Intermediate (B1, B2): Standard stems, defining paraphrase keys, balanced distractors.
        - Advanced (C1, C2): Academic stems, abstract synthesis keys, subtle fallacy operators.
        Supports up to 10 items:
        1. MACRO_GIST
        2. CAUSAL_CHAIN (or RHETORICAL_FUNCTION / FACTUAL_MECHANISM fallback)
        3. RHETORICAL_CONTRAST (or RHETORICAL_FUNCTION / FACTUAL_MECHANISM fallback)
        4. FACTUAL_MECHANISM
        5. MODALITY_HEDGING (or FACTUAL_MECHANISM fallback)
        6. PRAGMATIC_INFERENCE (when count >= 6)
        7-10. Additional FACTUAL_MECHANISM items distributed across paragraphs (up to MAX_READING_QUESTIONS)
        """
        count = max(1, min(int(count), MAX_READING_QUESTIONS))
        graph = cls.extract_discourse_graph(text)
        if not graph.sentence_pool:
            raise ValueError("Input text has no valid sentences for discourse analysis.")

        if not cefr_level:
            try:
                from librarian.linguistics import LinguisticEngine
                cefr_level = LinguisticEngine.calculate_text_cefr(text) or "B2"
            except Exception:
                cefr_level = "B2"

        tier = CEFRDifficultyTier.from_cefr(cefr_level)
        is_foundational = (tier == CEFRDifficultyTier.FOUNDATIONAL)
        is_intermediate = (tier == CEFRDifficultyTier.INTERMEDIATE)

        passage_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", text.lower()))
        blueprints: List[ReadingItemBlueprint] = []

        neuro_anchors = preselect_reading_anchors(
            graph,
            count=count,
            cefr_level=cefr_level or "B2",
            enable_llm_preselect=enable_llm_preselect,
        )
        extra_factual: List[Tuple[Tuple[int, str, str], str]] = list(
            neuro_anchors.pop("_extra_factual", [])
        )
        reserved_neuro_ids: Set[str] = {
            v[0][1] for v in neuro_anchors.values()
        } | {a[0][1] for a in extra_factual}

        def _pop_extra_factual() -> Optional[Tuple[Tuple[int, str, str], str]]:
            while extra_factual:
                cand = extra_factual.pop(0)
                if cand[0][1] not in used_anchors:
                    return cand
            return None

        def _append_focus_hint(para_target: str, focus_prop: str) -> str:
            if not focus_prop:
                return para_target
            cleaned = focus_prop.rstrip(". ")
            fp_toks = re.findall(r"[a-z]+", cleaned.lower())
            if len(fp_toks) >= 3:
                m_q = re.search(r"'([^']{12,})'", para_target)
                ref_text = m_q.group(1) if m_q else para_target
                ref_toks = re.findall(r"[a-z]+", ref_text.lower())
                if len(ref_toks) >= 3:
                    fp_3 = {tuple(fp_toks[i : i + 3]) for i in range(len(fp_toks) - 2)}
                    ref_3 = {tuple(ref_toks[i : i + 3]) for i in range(len(ref_toks) - 2)}
                    if fp_3 and (len(fp_3 & ref_3) / len(fp_3)) > 0.30:
                        return para_target
            base = para_target.rstrip()
            sep = " " if base.endswith((".", "!", "?")) else ". "
            return f"{base}{sep}Focus proposition: {cleaned}."

        # Helper: Keep paragraph-scoped stems topic-agnostic; let the LLM author natural
        # subject phrasing around the Anchor Sentence (Direct-over-Instruct principle).
        def get_topic_noun(s_text: str) -> str:
            return ""

        def format_topic_subject(raw_topic: str) -> str:
            return raw_topic.strip() if raw_topic else ""

        def score_sentence(s_text: str) -> int:
            score = 10
            words = s_text.split()
            w_len = len(words)
            if w_len < 6:
                score -= 10
            elif w_len < 10:
                score -= 4
            elif 12 <= w_len <= 35:
                score += 4

            # Penalize questions / rhetorical dialogic queries (assessments must test assertions, not questions)
            if s_text.endswith("?") or "?" in s_text:
                score -= 20

            # Penalize meta-announcements and framing
            if re.match(r"^(here\s+(?:is|are|'s)|let(?:\'s|\s+us|\s+me)|of course|in this section|for example|as (?:we|you) know)\b", s_text, re.I):
                score -= 8

            # Penalize dialogic interlocutor framing (e.g. 'you may say', 'you might think', 'warn him')
            if re.search(r"\b(?:you\s+may\s+say|you\s+might\s+say|you\s+may\s+ask|you\s+might\s+think|warn\s+(?:him|her|them))\b", s_text, re.I):
                score -= 10

            # Penalize quotes / direct speech fragments
            if re.match(r'^[“\"\'‘]', s_text) or re.search(r'[”\"\'’]$', s_text) or '"' in s_text or '“' in s_text:
                score -= 5

            # Penalize list bullets if any
            if s_text.startswith(('•', '-', '*')):
                score -= 2

            return score

        used_sections: Set[int] = set()
        used_anchors: Set[str] = set()
        used_distant_refs: Set[str] = set()
        used_rhetorical_function = False

        def extract_attribution_source(s_text: str) -> str:
            m = re.search(r"\baccording to\s+([^,.;:]{3,60}?)(?:,|\s+at least\b)", s_text, re.I)
            if m:
                src = re.sub(r"^(?:a\s+new|a\s+recent|the\s+latest)\s+", "the ", m.group(1).strip(), flags=re.I)
                src = re.sub(r"^(?:a|an)\s+", "the ", src, flags=re.I)
                words = src.split()
                if 1 <= len(words) <= 6 and src.lower() not in ("the text", "the passage", "the author"):
                    return src
            nlp = cls.get_spacy() if hasattr(cls, "get_spacy") else None
            if nlp:
                try:
                    doc = nlp(s_text)
                    _REP_VERBS = {
                        "think", "believe", "say", "argue", "claim", "find",
                        "suggest", "conclude", "note", "report", "point", "show",
                    }
                    _PRON = {"it", "they", "he", "she", "we", "you", "i", "this", "that", "these", "those", "one"}
                    for tok in doc:
                        if tok.lemma_.lower() in _REP_VERBS and tok.pos_ == "VERB":
                            subj = next((c for c in tok.children if c.dep_ == "nsubj"), None)
                            if subj is None or subj.text.lower() in _PRON:
                                continue
                            chunk_match = next((c for c in doc.noun_chunks if c.root == subj), None)
                            raw_src = chunk_match.text.strip() if chunk_match else subj.text.strip()
                            if re.match(r"^(?:no|neither|none|few|little)\b", raw_src, re.I):
                                continue
                            raw_src = re.sub(r"^(?:a\s+)?(new|recent)\s+", lambda _m: f"the {_m.group(1).lower()} ", raw_src, flags=re.I)
                            words = raw_src.split()
                            if 1 <= len(words) <= 5 and raw_src.lower() not in _PRON:
                                if raw_src[0].islower() and not raw_src.lower().startswith(("the ", "his ", "her ", "their ")):
                                    raw_src = f"the {raw_src}"
                                return raw_src
                except Exception:
                    pass
            return ""

        def build_rhetorical_function_blueprint(
            item_idx: int,
            anchor: Tuple[int, str, str],
            ref_id: str,
            ref_text: str,
            focus_prop: str = "",
        ) -> ReadingItemBlueprint:
            ex_title = get_sec_title(anchor[0])
            has_custom_ex = not bool(re.match(r"^Paragraph\s+\d+$", ex_title, re.IGNORECASE))
            ex_topic = format_topic_subject(get_topic_noun(anchor[2]))
            if is_foundational:
                if ex_topic:
                    ex_stem = (
                        f'In the "{ex_title}" section, why does the author mention {ex_topic}?'
                        if has_custom_ex
                        else f"In Paragraph {anchor[0]}, why does the author mention {ex_topic}?"
                    )
                else:
                    ex_stem = (
                        f'In the "{ex_title}" section, why does the author mention [the specific example from the anchor sentence]?'
                        if has_custom_ex
                        else f"In Paragraph {anchor[0]}, why does the author mention [the specific example from the anchor sentence]?"
                    )
                ex_para = (
                    f"State the point the author wants to show with the example in [{anchor[1]}]: '{anchor[2]}' "
                    "in simple words (5 to 10 words, zero 3-gram verbatim copying)."
                )
                opp_op = DistractorFallacyOperator.OPPOSITE_FACT
            elif is_intermediate:
                if ex_topic:
                    ex_stem = (
                        f'In the "{ex_title}" section, what does the author intend to illustrate by mentioning {ex_topic}?'
                        if has_custom_ex
                        else f"In Paragraph {anchor[0]}, what does the author intend to illustrate by mentioning {ex_topic}?"
                    )
                else:
                    ex_stem = (
                        f'In the "{ex_title}" section, what does the author intend to illustrate by mentioning [the specific example from the anchor sentence]?'
                        if has_custom_ex
                        else f"In Paragraph {anchor[0]}, what does the author intend to illustrate by mentioning [the specific example from the anchor sentence]?"
                    )
                ex_para = (
                    f"Explain the communicative purpose of the example in [{anchor[1]}]: '{anchor[2]}' "
                    "using functional verbs such as 'illustrate', 'demonstrate', or 'show' (8 to 14 words, zero 3-gram verbatim copying)."
                )
                opp_op = DistractorFallacyOperator.POLARITY_INVERSION
            else:
                if ex_topic:
                    ex_stem = (
                        f'In the "{ex_title}" section, what is the rhetorical purpose of citing {ex_topic}?'
                        if has_custom_ex
                        else f"In Paragraph {anchor[0]}, what is the rhetorical purpose of citing {ex_topic}?"
                    )
                else:
                    ex_stem = (
                        f'In the "{ex_title}" section, what is the rhetorical purpose of citing [the specific example from the anchor sentence]?'
                        if has_custom_ex
                        else f"In Paragraph {anchor[0]}, what is the rhetorical purpose of citing [the specific example from the anchor sentence]?"
                    )
                ex_para = (
                    f"Synthesize the rhetorical function of the example in [{anchor[1]}]: '{anchor[2]}' "
                    "using functional verbs such as 'demonstrate', 'substantiate', or 'qualify' (10 to 16 words, zero 3-gram verbatim copying)."
                )
                opp_op = DistractorFallacyOperator.POLARITY_INVERSION

            ex_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.LITERAL_BUT_OFF_PURPOSE,
                    blueprint_instruction="State a surface detail about the example that is literally plausible or true in isolation, but misses the broader point the author uses the example to illustrate.",
                    target_misconception="Mistaking a literal detail inside an example for the author's rhetorical purpose.",
                ),
                ReadingDistractorSpec(
                    operator=opp_op,
                    blueprint_instruction="Claim the author cites this example to contradict or undermine the argument rather than support it.",
                    target_misconception="Inverting the illustrative direction of the cited example.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Borrow an accurate detail from sentence [{ref_id}] in another paragraph that does not explain this example's purpose.",
                    source_reference=ref_id,
                    source_text=ref_text,
                    target_misconception="Selecting a true statement from another paragraph unrelated to the example's function.",
                ),
            ]
            return ReadingItemBlueprint(
                item_index=item_idx,
                skill_type=DiscourseRelationType.RHETORICAL_FUNCTION,
                target_paragraph_index=anchor[0],
                anchor_sentence_id=anchor[1],
                anchor_sentence_text=anchor[2],
                question_stem_prompt=ex_stem,
                paraphrase_target_instruction=_append_focus_hint(ex_para, focus_prop),
                distractors=ex_distractors,
                tier=tier,
                passage_words=passage_words,
                section_title=ex_title,
            )

        def build_factual_blueprint(
            item_idx: int,
            factual_anchor: Tuple[int, str, str],
            ref_id: str,
            ref_text: str,
            focus_prop: str = "",
        ) -> ReadingItemBlueprint:
            f_title = get_sec_title(factual_anchor[0])
            has_custom_f = not bool(re.match(r"^Paragraph\s+\d+$", f_title, re.IGNORECASE))
            f_topic = format_topic_subject(get_topic_noun(factual_anchor[2]))

            if is_foundational:
                if f_topic:
                    factual_stem = (
                        f'According to the "{f_title}" section, what fact or action is mentioned regarding {f_topic}?'
                        if has_custom_f
                        else f"According to Paragraph {factual_anchor[0]}, what fact or action is mentioned regarding {f_topic}?"
                    )
                else:
                    factual_stem = (
                        f'According to the "{f_title}" section, what fact or action is mentioned?'
                        if has_custom_f
                        else f"According to Paragraph {factual_anchor[0]}, what fact or action is mentioned?"
                    )
                factual_para_target = (
                    f"State the fact or action in anchor [{factual_anchor[1]}]: '{factual_anchor[2]}' "
                    "using simple words (5 to 10 words, zero 3-gram verbatim copying)."
                )
                factual_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OPPOSITE_FACT,
                        blueprint_instruction="State the opposite of the key fact or action using simple words.",
                        target_misconception="Contradicting explicit information mentioned in the paragraph.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXTREME_WORD,
                        blueprint_instruction="Narrow the scope or omit a condition so a secondary factor is framed as the primary cause.",
                        target_misconception="Exaggerating manageable facts into an urgent or absolute extreme.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"State a true detail from sentence [{ref_id}] found in another paragraph.",
                        source_reference=ref_id,
                        source_text=ref_text,
                        target_misconception="Selecting a true factoid that pertains to a different paragraph.",
                    ),
                ]
            elif is_intermediate:
                if f_topic:
                    factual_stem = (
                        f'According to the "{f_title}" section, which of the following is true regarding {f_topic}?'
                        if has_custom_f
                        else f"According to Paragraph {factual_anchor[0]}, which of the following is true regarding {f_topic}?"
                    )
                else:
                    factual_stem = (
                        f'According to the "{f_title}" section, what does the author explain about [the main subject of the anchor sentence]?'
                        if has_custom_f
                        else f"According to Paragraph {factual_anchor[0]}, what does the author explain about [the main subject of the anchor sentence]?"
                    )
                factual_para_target = (
                    f"Accurately paraphrase the concrete fact in [{factual_anchor[1]}]: '{factual_anchor[2]}' "
                    "(8 to 14 words, zero 3-gram verbatim copying)."
                )
                factual_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.POLARITY_INVERSION,
                        blueprint_instruction="Swap a key attribute or predicate with its direct opposite.",
                        target_misconception="Inverting a key factual attribute stated in the text.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXTREME_WORD,
                        blueprint_instruction="Extend a conditional or limited factual detail to a broader group or omit its stated scope condition.",
                        target_misconception="Unwarranted generalization from a specific case.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"Introduce a verifiable fact from sentence [{ref_id}] that answers a different question.",
                        source_reference=ref_id,
                        source_text=ref_text,
                        target_misconception="Selecting a true factoid that pertains to a different paragraph.",
                    ),
                ]
            else:
                if f_topic:
                    factual_stem = (
                        f'According to the "{f_title}" section, what specific development or requirement is noted regarding {f_topic}?'
                        if has_custom_f
                        else f"According to Paragraph {factual_anchor[0]}, what specific development or requirement is noted regarding {f_topic}?"
                    )
                else:
                    factual_stem = (
                        f'According to the "{f_title}" section, what does the author explain about [the main subject of the anchor sentence]?'
                        if has_custom_f
                        else f"According to Paragraph {factual_anchor[0]}, what does the author explain about [the main subject of the anchor sentence]?"
                    )
                factual_para_target = (
                    f"Provide a rigorous academic paraphrase of [{factual_anchor[1]}]: '{factual_anchor[2]}' "
                    "(10 to 16 words, zero 3-gram verbatim copying)."
                )
                factual_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.POLARITY_INVERSION,
                        blueprint_instruction="Invert the specific technical condition or constraint described in the text.",
                        target_misconception="Inverting the operational polarity of the factual constraint.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.MODALITY_ESCALATION,
                        blueprint_instruction="Distort the scope or condition of this finding (e.g., applying a narrow subset to a broader group or swapping primary vs. secondary factors) without using extreme absolutes.",
                        target_misconception="Sensationalizing a routine operational constraint.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"Paraphrase (without 3-gram verbatim copying) a factual detail from sentence [{ref_id}] located in an entirely different paragraph.",
                        source_reference=ref_id,
                        source_text=ref_text,
                        target_misconception="Selecting a true factoid that pertains to a different paragraph.",
                    ),
                ]

            return ReadingItemBlueprint(
                item_index=item_idx,
                skill_type=DiscourseRelationType.FACTUAL_MECHANISM,
                target_paragraph_index=factual_anchor[0],
                anchor_sentence_id=factual_anchor[1],
                anchor_sentence_text=factual_anchor[2],
                question_stem_prompt=factual_stem,
                paraphrase_target_instruction=_append_focus_hint(factual_para_target, focus_prop),
                distractors=factual_distractors,
                tier=tier,
                passage_words=passage_words,
                section_title=f_title,
            )

        def get_sec_title(sec_idx: int) -> str:
            for s in graph.sections:
                if s.section_index == sec_idx:
                    return s.title
            return f"Paragraph {sec_idx}"

        def pick_anchor(
            candidates: List[Tuple[int, str, str]],
            fallback_pool: Optional[List[Tuple[int, str, str]]] = None,
        ) -> Tuple[int, str, str]:
            scored_candidates = sorted(candidates, key=lambda c: score_sentence(c[2]), reverse=True)
            blocked_ids = used_anchors | reserved_neuro_ids

            # 1. Prefer candidate in an unused section with positive score
            for c in scored_candidates:
                if c[0] not in used_sections and c[1] not in blocked_ids and score_sentence(c[2]) >= 0:
                    return c

            # 2. Prefer unused section from fallback pool or sentence pool with highest sentence score
            unused_sec_indices = [s.section_index for s in graph.sections if s.section_index not in used_sections]
            for target_sec_idx in unused_sec_indices:
                sec_sentences = [
                    s for s in (fallback_pool or graph.sentence_pool)
                    if s[0] == target_sec_idx and s[1] not in blocked_ids
                ]
                if sec_sentences:
                    sec_sentences.sort(key=lambda s: score_sentence(s[2]), reverse=True)
                    if score_sentence(sec_sentences[0][2]) >= 0:
                        return sec_sentences[0]

            # 3. Candidate or fallback pool sentence not in used/reserved anchors with positive score
            for c in scored_candidates:
                if c[1] not in blocked_ids and score_sentence(c[2]) >= 0:
                    return c
            fallback_cands = sorted(
                fallback_pool or graph.sentence_pool,
                key=lambda c: score_sentence(c[2]),
                reverse=True,
            )
            for c in fallback_cands:
                if c[1] not in blocked_ids and score_sentence(c[2]) >= 0:
                    return c

            # 4. Any sentence not in used/reserved anchors with highest sentence score
            pool = [s for s in (fallback_pool or graph.sentence_pool) if s[1] not in blocked_ids]
            if not pool:
                pool = [s for s in (fallback_pool or graph.sentence_pool) if s[1] not in used_anchors]
            if pool:
                pool.sort(key=lambda s: score_sentence(s[2]), reverse=True)
                return pool[0]

            return graph.sentence_pool[0]

        _DISTANT_REF_STOPWORDS = frozenset({
            "about", "after", "again", "against", "almost", "already", "also", "although", "always",
            "among", "another", "because", "before", "being", "between", "both", "could", "does",
            "doing", "during", "each", "either", "even", "every", "from", "have", "having", "here",
            "however", "into", "just", "like", "many", "more", "most", "much", "must", "neither",
            "never", "often", "only", "other", "over", "same", "should", "since", "some", "such",
            "than", "that", "their", "them", "then", "there", "these", "they", "this", "those",
            "through", "under", "until", "very", "well", "were", "what", "when", "where", "which",
            "while", "will", "with", "within", "without", "would",
        })
        _DANGLING_ANAPHOR_RE = re.compile(
            r"^(?:(?:this|these|that|those|they|such|he|she)\s+|it\s+(?:is|was|will|may|can|could)\b)",
            re.IGNORECASE,
        )

        def _distant_content_words(txt: str) -> Set[str]:
            return {
                w for w in re.findall(r"[a-z]{4,}", (txt or "").lower())
                if w not in _DISTANT_REF_STOPWORDS
            }

        def get_distant_ref(target_sec_idx: int) -> Tuple[str, str]:
            # Rank candidate distant sentences by:
            # 1) self-contained opening (never dangling 'This ...' / 'It is ...'),
            # 2) minimal content-word overlap with the entire target paragraph (preventing thesis echoes),
            # 3) non-adjacent paragraph preference (`abs(para - target) >= 2`).
            target_para_toks: Set[str] = set()
            for s in graph.sentence_pool:
                if s[0] == target_sec_idx:
                    target_para_toks.update(_distant_content_words(s[2]))

            def _ref_rank(s: Tuple[int, str, str]) -> Tuple[bool, float, bool, int]:
                s_toks = _distant_content_words(s[2])
                overlap = (len(s_toks & target_para_toks) / max(1, len(s_toks))) if s_toks and target_para_toks else 0.0
                is_dangling = bool(_DANGLING_ANAPHOR_RE.match((s[2] or "").strip()))
                is_adjacent = abs(s[0] - target_sec_idx) < 2
                return (is_dangling, round(overlap, 3), is_adjacent, -len(s[2].split()))

            non_dangling = [
                s for s in graph.sentence_pool
                if s[0] != target_sec_idx
                and s[1] not in (used_anchors | reserved_neuro_ids)
                and (s[2] or "").strip()[:1].isupper()
                and not _DANGLING_ANAPHOR_RE.match((s[2] or "").strip())
                and len(s[2].split()) >= 6
            ]
            cands = [s for s in non_dangling if s[1] not in used_distant_refs]
            if not cands:
                cands = non_dangling
            if not cands:
                cands = [
                    s for s in graph.sentence_pool
                    if s[0] != target_sec_idx and s[1] not in used_distant_refs
                ]
            if not cands:
                cands = [s for s in graph.sentence_pool if s[0] != target_sec_idx]

            if cands:
                cands.sort(key=_ref_rank)
                chosen = cands[0]
            else:
                chosen = graph.sentence_pool[0] if graph.sentence_pool else (1, "S-1", "")
            used_distant_refs.add(chosen[1])
            return chosen[1], chosen[2]

        # -------------------------------------------------------------
        # Extract title from frontmatter (prefer text_title, title, unit_title, or top heading)
        # -------------------------------------------------------------
        passage_title = ""
        for key in ("text_title", "title", "unit_title"):
            m = re.search(rf"^---\s*[\s\S]*?^{key}:\s*[\"']?([^\"'\n]+)[\"']?", text, re.M)
            if m:
                passage_title = m.group(1).strip()
                break
        if not passage_title:
            if graph.top_heading_title:
                passage_title = graph.top_heading_title
            else:
                b_match = re.search(r"^\*\*([^*\n]+)\*\*", text, re.M)
                passage_title = b_match.group(1).strip() if b_match else "the passage"

        # -------------------------------------------------------------
        # ITEM 1: MACRO_GIST (Global Thesis with Dual-Pole RST Grounding)
        # -------------------------------------------------------------
        neuro_gist = neuro_anchors.get("macro_gist")
        if neuro_gist:
            gist_anchor, gist_focus = neuro_gist
        else:
            gist_focus = ""
            # Pole 1: Introductory Thesis Nucleus (Paragraph 1)
            gist_candidates = [s for s in graph.sentence_pool if s[0] == 1]
            gist_anchor = None
            thesis_marker_pattern = r"\b(yet|however|nevertheless|nonetheless|but|instead|true|essential|crucial|real|underlying|meaning)\b"
            for s in gist_candidates:
                if re.search(thesis_marker_pattern, s[2], re.IGNORECASE):
                    gist_anchor = s
                    break
            if not gist_anchor:
                # Standard expository thesis convention: closing sentence of introductory paragraph
                gist_anchor = gist_candidates[-1] if gist_candidates else (graph.sentence_pool[0] if graph.sentence_pool else (1, "S-1", "Passage thesis"))

        # Pole 2: Concluding Resolution Nucleus (Final Section)
        concl_anchor = None
        last_sec_idx = graph.sections[-1].section_index if graph.sections else 1
        if last_sec_idx > 1:
            concl_cands = [
                s for s in graph.sentence_pool
                if s[0] == last_sec_idx
                and not re.match(r"^\(?(?:Posted|Written|By|Date)\b", s[2], re.I)
                and len(s[2].split()) >= 4
            ]
            if not concl_cands and len(graph.sections) > 1:
                penult_idx = graph.sections[-2].section_index
                concl_cands = [s for s in graph.sentence_pool if s[0] == penult_idx and len(s[2].split()) >= 4]

            res_marker_pattern = r"\b(ultimately|finally|decision|choice|conclude|conclusion|future|growth|therefore|thus|resolution|build|learn|live|world|change|hope|forward)\b"
            for s in concl_cands:
                if re.search(res_marker_pattern, s[2], re.IGNORECASE):
                    concl_anchor = s
                    break
            if not concl_anchor and concl_cands:
                concl_anchor = concl_cands[-1]

        if concl_anchor and (concl_anchor[1] == gist_anchor[1] or concl_anchor[1] in reserved_neuro_ids):
            concl_anchor = None
        used_sections.add(gist_anchor[0])
        used_anchors.add(gist_anchor[1])
        if concl_anchor:
            used_anchors.add(concl_anchor[1])
        ref_id_1, ref_text_1 = get_distant_ref(gist_anchor[0])
        sec_title_1 = get_sec_title(gist_anchor[0])

        if is_foundational:
            gist_stem = "What is the main idea of this passage?"
            if concl_anchor and concl_anchor[1] != gist_anchor[1]:
                gist_para_target = (
                    f"State the overarching main idea of the entire passage, connecting the opening point in [{gist_anchor[1]}]: '{gist_anchor[2]}' "
                    f"with the concluding resolution in [{concl_anchor[1]}]: '{concl_anchor[2]}'. "
                    f"The correct option MUST align with the overarching topic of the passage title '{passage_title}' "
                    "in simple, clear words (5 to 10 words). Keep key topic words; do NOT copy 3 consecutive words. Must capture the overall thesis, not an isolated opening hook."
                )
            else:
                gist_para_target = (
                    f"State the overarching main idea of the entire passage, guided by [{gist_anchor[1]}]: '{gist_anchor[2]}'. "
                    f"The correct option MUST align with the overarching topic of the passage title '{passage_title}' "
                    "in simple, clear words (5 to 10 words). Keep key topic words; do NOT copy 3 consecutive words. Must capture the overall thesis, not an isolated opening hook."
                )
            gist_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.EXTREME_WORD,
                    blueprint_instruction="Overgeneralize the main idea by treating one supporting point or narrow group as the passage's broader focus, without using extreme absolutes.",
                    target_misconception="Falling for an overstatement that broadens a specific point into the main claim.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.OPPOSITE_FACT,
                    blueprint_instruction="State the opposite of the passage's main point using simple vocabulary.",
                    target_misconception="Reversing the main message of the passage.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Mention a true small detail from sentence [{ref_id_1}] instead of the main idea.",
                    source_reference=ref_id_1,
                    source_text=ref_text_1,
                    target_misconception="Mistaking an accurate supporting detail for the overarching thesis.",
                ),
            ]
        elif is_intermediate:
            gist_stem = "Which of the following best describes the main idea of this passage?"
            if concl_anchor and concl_anchor[1] != gist_anchor[1]:
                gist_para_target = (
                    f"Synthesize the overarching thesis of the ENTIRE passage by linking the introductory proposition in [{gist_anchor[1]}]: '{gist_anchor[2]}' "
                    f"with the concluding resolution in [{concl_anchor[1]}]: '{concl_anchor[2]}'. "
                    f"The correct key MUST directly govern the thematic domain defined by the passage title '{passage_title}' "
                    "using standard vocabulary (8 to 14 words, zero 3-gram verbatim copying). Must capture the comprehensive central takeaway across the whole article, strictly avoiding opening anecdotes or local paragraph details."
                )
            else:
                gist_para_target = (
                    f"Synthesize the overarching thesis of the ENTIRE passage (centering on [{gist_anchor[1]}]: '{gist_anchor[2]}'). "
                    f"The correct key MUST directly govern the thematic domain defined by the passage title '{passage_title}' "
                    "using standard vocabulary (8 to 14 words, zero 3-gram verbatim copying). Must capture the comprehensive central takeaway across the whole article, strictly avoiding opening anecdotes or local paragraph details."
                )
            gist_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.EXTREME_WORD,
                    blueprint_instruction="Extend a nuanced or conditional point to a broader group or drop its key condition while keeping a realistic tone.",
                    target_misconception="Selecting an overgeneralized statement with absolute scope.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.OPPOSITE_FACT,
                    blueprint_instruction="Invert the author's primary conclusion or stance.",
                    target_misconception="Confusing the author's central stance with its direct negation.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Draw an authentic factual claim from sentence [{ref_id_1}] that is accurate but merely a local detail.",
                    source_reference=ref_id_1,
                    source_text=ref_text_1,
                    target_misconception="Mistaking an accurate supporting detail for the overarching thesis.",
                ),
            ]
        else:
            gist_stem = "Which statement best encapsulates the author's primary thesis in this passage?"
            if concl_anchor and concl_anchor[1] != gist_anchor[1]:
                gist_para_target = (
                    f"Synthesize the macro-level thesis of the ENTIRE passage by bridging the initial problem/proposition in [{gist_anchor[1]}]: '{gist_anchor[2]}' "
                    f"with the final resolution in [{concl_anchor[1]}]: '{concl_anchor[2]}'. "
                    f"The correct key MUST govern the holistic thematic domain defined by the passage title '{passage_title}' "
                    "using academic abstraction (10 to 16 words, zero 3-gram verbatim copying). Formulate the core systemic argument of the whole article rather than an isolated premise."
                )
            else:
                gist_para_target = (
                    f"Synthesize the macro-level thesis of the ENTIRE passage (anchored in [{gist_anchor[1]}]: '{gist_anchor[2]}'). "
                    f"The correct key MUST govern the holistic thematic domain defined by the passage title '{passage_title}' "
                    "using academic abstraction (10 to 16 words, zero 3-gram verbatim copying). Formulate the core systemic argument of the whole article rather than an isolated premise."
                )
            gist_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Paraphrase (without 3-gram verbatim copying) a factual assertion from sentence [{ref_id_1}] that functions as a localized supporting argument rather than the macro-thesis.",
                    source_reference=ref_id_1,
                    source_text=ref_text_1,
                    target_misconception="Mistaking an accurate supporting detail for the overarching thesis.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.MODALITY_ESCALATION,
                    blueprint_instruction="Upgrade the author's hedged or conditional macro-argument into an established factual certainty or broader claim in a plausible academic register.",
                    target_misconception="Conflating conditional or hedged claims with categorical certainty.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.POLARITY_INVERSION,
                    blueprint_instruction="Craft an option that asserts the diametric opposite of the author's core thesis while preserving authentic topic terminology.",
                    target_misconception="Reversing the communicative intention of the passage.",
                ),
            ]

        blueprints.append(
            ReadingItemBlueprint(
                item_index=1,
                skill_type=DiscourseRelationType.MACRO_GIST,
                target_paragraph_index=gist_anchor[0],
                anchor_sentence_id=gist_anchor[1],
                anchor_sentence_text=gist_anchor[2],
                question_stem_prompt=gist_stem,
                paraphrase_target_instruction=_append_focus_hint(gist_para_target, gist_focus),
                distractors=gist_distractors,
                tier=tier,
                passage_words=passage_words,
                section_title=sec_title_1,
            )
        )

        # -------------------------------------------------------------
        # ITEM 2: CAUSAL_CHAIN (Cause & Effect), RHETORICAL_FUNCTION, or FACTUAL_MECHANISM Fallback
        # -------------------------------------------------------------
        neuro_causal = neuro_anchors.get("causal_chain")
        neuro_rf_2 = None if (neuro_causal or used_rhetorical_function) else neuro_anchors.get("rhetorical_function")
        downgraded_2 = (
            _pop_extra_factual()
            if (not neuro_causal and not neuro_rf_2 and neuro_anchors and extra_factual)
            else None
        )
        causal_focus = ""
        if neuro_rf_2:
            has_causal = False
            unused_examples_2 = []
        elif neuro_causal:
            causal_anchor, causal_focus = neuro_causal
            _causal_marker_re = re.compile(
                r"\b(?:because|since|so|therefore|thus|hence|consequently|due to|owing to|"
                r"as a result|result(?:s|ed|ing)? in|lead(?:s|ing)? to|led to|cause(?:s|d|ing)?|"
                r"that(?:'s| is) why|reason|effect|impact|factor|enable|allow|force|prevent)\b",
                re.IGNORECASE,
            )
            _ca_txt = causal_anchor[2]
            if re.search(r"\bwhen\b", _ca_txt, re.IGNORECASE) and not _causal_marker_re.search(_ca_txt):
                has_causal = False
            else:
                has_causal = True
            unused_examples_2 = []
        elif downgraded_2:
            causal_anchor, causal_focus = downgraded_2
            has_causal = False
            unused_examples_2 = []
        else:
            causal_anchor = pick_anchor(graph.causal_chains, fallback_pool=[s for s in graph.sentence_pool if s[0] > 1])
            has_causal = any(causal_anchor[1] == s[1] for s in graph.causal_chains)
            unused_examples_2 = [s for s in getattr(graph, "example_spans", []) if s[1] not in used_anchors]

        if neuro_rf_2 or (not downgraded_2 and not has_causal and not used_rhetorical_function and unused_examples_2):
            ex_anchor_2, rf_focus_2 = (
                neuro_rf_2
                if neuro_rf_2
                else (pick_anchor(unused_examples_2, fallback_pool=unused_examples_2), "")
            )
            used_sections.add(ex_anchor_2[0])
            used_anchors.add(ex_anchor_2[1])
            ref_id_2, ref_text_2 = get_distant_ref(ex_anchor_2[0])
            used_rhetorical_function = True
            blueprints.append(build_rhetorical_function_blueprint(2, ex_anchor_2, ref_id_2, ref_text_2, focus_prop=rf_focus_2))
        else:
            used_sections.add(causal_anchor[0])
            used_anchors.add(causal_anchor[1])
            ref_id_2, ref_text_2 = get_distant_ref(causal_anchor[0])
            c_title = get_sec_title(causal_anchor[0])
            has_custom_c = not bool(re.match(r"^Paragraph\s+\d+$", c_title, re.IGNORECASE))

            c_topic = format_topic_subject(get_topic_noun(causal_anchor[2]))
            skill_type_2 = DiscourseRelationType.CAUSAL_CHAIN if has_causal else DiscourseRelationType.FACTUAL_MECHANISM

            if not has_causal:
                skill_type_2 = DiscourseRelationType.FACTUAL_MECHANISM
                if c_topic:
                    causal_stem = (
                        f'In the "{c_title}" section, what specific detail is mentioned regarding {c_topic}?'
                        if has_custom_c
                        else f"According to Paragraph {causal_anchor[0]}, which of the following is true regarding {c_topic}?"
                    )
                else:
                    causal_stem = (
                        f'In the "{c_title}" section, what specific detail is stated about the key topic?'
                        if has_custom_c
                        else f"According to Paragraph {causal_anchor[0]}, what does the author explain about [the main subject of the anchor sentence]?"
                    )
                causal_para_target = (
                    f"Paraphrase the key factual detail in [{causal_anchor[1]}]: '{causal_anchor[2]}' "
                    "(8 to 14 words, zero 3-gram verbatim copying)."
                )
                causal_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OPPOSITE_FACT,
                        blueprint_instruction="State the opposite of the factual detail described in the anchor.",
                        target_misconception="Confusing a stated detail with its opposite.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXTREME_WORD,
                        blueprint_instruction="Distort the detail's scope or condition (e.g., broadening a specific case or overstating its certainty) without using extreme absolutes.",
                        target_misconception="Overgeneralizing a specific narrative detail.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"Include a true detail from sentence [{ref_id_2}] that answers a different point.",
                        source_reference=ref_id_2,
                        source_text=ref_text_2,
                        target_misconception="Selecting a true statement that does not address the question asked in the stem.",
                    ),
                ]
            elif is_foundational:
                skill_type_2 = DiscourseRelationType.CAUSAL_CHAIN
                if c_topic:
                    causal_stem = (
                        f'In the "{c_title}" section, what reason or result is explained regarding {c_topic}?'
                        if has_custom_c
                        else f"According to Paragraph {causal_anchor[0]}, what reason or result is explained regarding {c_topic}?"
                    )
                else:
                    causal_stem = (
                        f'In the "{c_title}" section, what reason or result is explained in the anchor sentence? (Name the specific subject/action from the anchor sentence and ask for either the reason OR the result, not both.)'
                        if has_custom_c
                        else f"According to Paragraph {causal_anchor[0]}, what reason or result is explained in the anchor sentence? (Name the specific subject/action from the anchor sentence and ask for either the reason OR the result, not both.)"
                    )
                causal_para_target = (
                    f"Simply explain the reason or result stated in anchor [{causal_anchor[1]}]: '{causal_anchor[2]}' "
                    "(5 to 10 words, zero 3-gram verbatim copying)."
                )
                causal_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OPPOSITE_FACT,
                        blueprint_instruction="Reverse the cause and effect using simple words (say it caused the opposite).",
                        target_misconception="Confusing a positive cause or outcome with its direct opposite.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXTREME_WORD,
                        blueprint_instruction="Overstate the outcome's certainty or scope (e.g., framing a partial effect as settled or widespread) without using extreme absolutes.",
                        target_misconception="Overgeneralizing a specific reason into an absolute rule.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"Include a true fact from sentence [{ref_id_2}] that does not explain this cause.",
                        source_reference=ref_id_2,
                        source_text=ref_text_2,
                        target_misconception="Selecting a true statement that does not address the question asked in the stem.",
                    ),
                ]
            elif is_intermediate:
                has_explicit_cause_marker = bool(
                    re.search(r"\b(?:because|since|due to|owing to|because of)\b", causal_anchor[2], re.IGNORECASE)
                )
                if has_explicit_cause_marker:
                    if c_topic:
                        causal_stem = (
                            f'Based on the "{c_title}" section, what is the main reason for {c_topic}?'
                            if has_custom_c
                            else f"According to Paragraph {causal_anchor[0]}, what is the main reason for {c_topic}?"
                        )
                    else:
                        causal_stem = (
                            f'Based on the "{c_title}" section, why does [the specific condition or result in the anchor sentence] occur?'
                            if has_custom_c
                            else f"According to Paragraph {causal_anchor[0]}, why does [the specific condition or result in the anchor sentence] occur?"
                        )
                else:
                    if c_topic:
                        causal_stem = (
                            f'Based on the "{c_title}" section, what is the direct result of {c_topic}?'
                            if has_custom_c
                            else f"According to Paragraph {causal_anchor[0]}, what is the direct result of {c_topic}?"
                        )
                    else:
                        causal_stem = (
                            f'Based on the "{c_title}" section, what direct outcome results from [the specific condition in the anchor sentence]?'
                            if has_custom_c
                            else f"According to Paragraph {causal_anchor[0]}, what direct outcome results from [the specific condition in the anchor sentence]?"
                        )
                causal_para_target = (
                    f"Accurately paraphrase the cause-and-effect relationship in [{causal_anchor[1]}]: '{causal_anchor[2]}' "
                    "(8 to 14 words, zero 3-gram verbatim copying)."
                )
                causal_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.CAUSAL_REVERSAL,
                        blueprint_instruction="Invert the causal direction: make the result appear as the cause or precondition.",
                        target_misconception="Reversing the causal relationship (treating the outcome as the root cause).",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXTREME_WORD,
                        blueprint_instruction="Frame this contributing factor as the primary or decisive driver of the outcome while omitting other stated conditions.",
                        target_misconception="Attributing an effect exclusively to a single factor when others exist.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"Introduce a true statement from sentence [{ref_id_2}] that is irrelevant to the causal chain.",
                        source_reference=ref_id_2,
                        source_text=ref_text_2,
                        target_misconception="Selecting a true statement that does not address the question asked in the stem.",
                    ),
                ]
            else:
                skill_type_2 = DiscourseRelationType.CAUSAL_CHAIN
                if c_topic:
                    causal_stem = (
                        f'In the "{c_title}" section, what key cause-and-effect relationship is described regarding {c_topic}?'
                        if has_custom_c
                        else f"According to Paragraph {causal_anchor[0]}, what key cause-and-effect relationship is described regarding {c_topic}?"
                    )
                else:
                    causal_stem = (
                        f'In the "{c_title}" section, what cause or outcome is explained regarding [the specific behavior, process, or outcome in the anchor sentence]?'
                        if has_custom_c
                        else f"According to Paragraph {causal_anchor[0]}, what cause or outcome is explained regarding [the specific behavior, process, or outcome in the anchor sentence]?"
                    )
                causal_para_target = (
                    f"Reformulate the precise cause-and-effect chain in [{causal_anchor[1]}]: '{causal_anchor[2]}' "
                    "(10 to 16 words, zero 3-gram verbatim copying)."
                )
                causal_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.CAUSAL_REVERSAL,
                        blueprint_instruction="Reverse the directionality of the causal link: assert that the outcome/effect serves as the generative antecedent.",
                        target_misconception="Reversing the causal relationship (treating the outcome as the root cause).",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.MODALITY_ESCALATION,
                        blueprint_instruction="Overstate a partial correlation or contributing factor as a direct, decisive causal mechanism while omitting stated conditions.",
                        target_misconception="Sensationalizing an empirical correlation into an unavoidable certainty.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                        blueprint_instruction=f"Incorporate a verified factual statement from sentence [{ref_id_2}] that answers a different question.",
                        source_reference=ref_id_2,
                        source_text=ref_text_2,
                        target_misconception="Selecting a true statement that does not address the question asked in the stem.",
                    ),
                ]

            blueprints.append(
                ReadingItemBlueprint(
                    item_index=2,
                    skill_type=skill_type_2,
                    target_paragraph_index=causal_anchor[0],
                    anchor_sentence_id=causal_anchor[1],
                    anchor_sentence_text=causal_anchor[2],
                    question_stem_prompt=causal_stem,
                    paraphrase_target_instruction=_append_focus_hint(causal_para_target, causal_focus),
                    distractors=causal_distractors,
                    tier=tier,
                    passage_words=passage_words,
                    section_title=c_title,
                )
            )

        # -------------------------------------------------------------
        # ITEM 3: RHETORICAL_CONTRAST (Contrast / Concession), RHETORICAL_FUNCTION, or FACTUAL_MECHANISM Fallback
        # -------------------------------------------------------------
        neuro_contrast = neuro_anchors.get("rhetorical_contrast")
        neuro_rf_3 = None if (neuro_contrast or used_rhetorical_function) else neuro_anchors.get("rhetorical_function")
        downgraded_3 = (
            _pop_extra_factual()
            if (not neuro_contrast and not neuro_rf_3 and neuro_anchors and extra_factual)
            else None
        )
        contrast_focus = ""
        if neuro_rf_3:
            is_genuine_contrast = False
            unused_examples_3 = []
        elif neuro_contrast:
            contrast_anchor, contrast_focus = neuro_contrast
            is_genuine_contrast = True
            unused_examples_3 = []
        elif downgraded_3:
            contrast_anchor, contrast_focus = downgraded_3
            is_genuine_contrast = False
            unused_examples_3 = []
        else:
            if not is_foundational:
                _seen_c: set = set()
                contrast_pool = []
                for _s in list(getattr(graph, "conventional_wisdom_spans", [])) + list(graph.contrast_spans):
                    if _s[1] not in _seen_c:
                        _seen_c.add(_s[1])
                        contrast_pool.append(_s)
            else:
                contrast_pool = list(graph.contrast_spans)
            contrast_anchor = pick_anchor(contrast_pool, fallback_pool=[s for s in graph.sentence_pool if s[1] not in used_anchors])
            is_genuine_contrast = any(contrast_anchor[1] == s[1] for s in contrast_pool)
            unused_examples_3 = [s for s in getattr(graph, "example_spans", []) if s[1] not in used_anchors]

        if neuro_rf_3 or (not downgraded_3 and not is_genuine_contrast and not used_rhetorical_function and unused_examples_3):
            ex_anchor_3, rf_focus_3 = (
                neuro_rf_3
                if neuro_rf_3
                else (pick_anchor(unused_examples_3, fallback_pool=unused_examples_3), "")
            )
            used_sections.add(ex_anchor_3[0])
            used_anchors.add(ex_anchor_3[1])
            ref_id_3, ref_text_3 = get_distant_ref(ex_anchor_3[0])
            used_rhetorical_function = True
            blueprints.append(build_rhetorical_function_blueprint(3, ex_anchor_3, ref_id_3, ref_text_3, focus_prop=rf_focus_3))
        else:
            used_sections.add(contrast_anchor[0])
            used_anchors.add(contrast_anchor[1])
            ref_id_3, ref_text_3 = get_distant_ref(contrast_anchor[0])
            cnt_title = get_sec_title(contrast_anchor[0])
            has_custom_cnt = not bool(re.match(r"^Paragraph\s+\d+$", cnt_title, re.IGNORECASE))
            cnt_topic = format_topic_subject(get_topic_noun(contrast_anchor[2]))

            if not is_genuine_contrast:
                item3_skill = DiscourseRelationType.FACTUAL_MECHANISM
                if is_foundational:
                    if cnt_topic:
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what action or detail is described regarding {cnt_topic}?'
                            if has_custom_cnt
                            else f"In Paragraph {contrast_anchor[0]}, what action or detail is described regarding {cnt_topic}?"
                        )
                    else:
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what action or detail is described?'
                            if has_custom_cnt
                            else f"In Paragraph {contrast_anchor[0]}, what action or detail is described?"
                        )
                    contrast_para_target = (
                        f"Express the action or detail in anchor [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                        "in simple words (5 to 10 words, zero 3-gram verbatim copying)."
                    )
                    contrast_distractors = [
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.OPPOSITE_FACT,
                            blueprint_instruction="State the opposite of what the author describes using simple words.",
                            target_misconception="Reversing the factual detail or action described in the text.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.EXTREME_WORD,
                            blueprint_instruction="Extend a specific detail to a broader group or misstate its limiting condition, keeping the tone plausible.",
                            target_misconception="Overgeneralizing a specific factual detail into an unqualified condition.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                            blueprint_instruction=f"Borrow familiar wording from sentence [{ref_id_3}] from another paragraph.",
                            source_reference=ref_id_3,
                            source_text=ref_text_3,
                            target_misconception="Recognizing familiar vocabulary from another part of the text.",
                        ),
                    ]
                elif is_intermediate:
                    if cnt_topic:
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what specific practice or detail is highlighted regarding {cnt_topic}?'
                            if has_custom_cnt
                            else f"In Paragraph {contrast_anchor[0]}, what specific practice or detail is highlighted regarding {cnt_topic}?"
                        )
                    else:
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what specific practice or detail is highlighted?'
                            if has_custom_cnt
                            else f"In Paragraph {contrast_anchor[0]}, what specific practice or detail is highlighted?"
                        )
                    contrast_para_target = (
                        f"Paraphrase the practice or detail described in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                        "(8 to 14 words, zero 3-gram verbatim copying)."
                    )
                    contrast_distractors = [
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.POLARITY_INVERSION,
                            blueprint_instruction="Invert the specific detail or claim stated in the text.",
                            target_misconception="Inverting a key factual attribute stated in the text.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.EXTREME_WORD,
                            blueprint_instruction="Drop the limiting context so a situational practice is presented as applying to a broader group or different metric.",
                            target_misconception="Unwarranted generalization from a specific case.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                            blueprint_instruction=f"Introduce an authentic fact from sentence [{ref_id_3}] that plays no part in this section.",
                            source_reference=ref_id_3,
                            source_text=ref_text_3,
                            target_misconception="Recognizing familiar vocabulary from another part of the text.",
                        ),
                    ]
                else:
                    if cnt_topic:
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what procedure or mechanism is detailed regarding {cnt_topic}?'
                            if has_custom_cnt
                            else f"According to Paragraph {contrast_anchor[0]}, what procedure or mechanism is detailed regarding {cnt_topic}?"
                        )
                    else:
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what procedure or mechanism is detailed?'
                            if has_custom_cnt
                            else f"According to Paragraph {contrast_anchor[0]}, what procedure or mechanism is detailed?"
                        )
                    contrast_para_target = (
                        f"Reformulate the procedure or mechanism in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                        "(10 to 16 words, zero 3-gram verbatim copying)."
                    )
                    contrast_distractors = [
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.POLARITY_INVERSION,
                            blueprint_instruction="Invert the specific technical condition or constraint described in the text.",
                            target_misconception="Inverting the operational polarity of the factual constraint.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.EXTREME_WORD,
                            blueprint_instruction="Drop the stated condition so a context-dependent mechanism is presented as applying beyond the cases described.",
                            target_misconception="Sensationalizing a routine operational detail.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                            blueprint_instruction=f"Paraphrase (without 3-gram verbatim copying) a factual detail from sentence [{ref_id_3}] located in an entirely different paragraph.",
                            source_reference=ref_id_3,
                            source_text=ref_text_3,
                            target_misconception="Selecting a true factoid that pertains to a different paragraph.",
                        ),
                    ]
            else:
                item3_skill = DiscourseRelationType.RHETORICAL_CONTRAST
                is_explicit_contrast = bool(EXPLICIT_CONTRAST_REGEX.search(contrast_anchor[2]))
                if is_foundational:
                    if is_explicit_contrast:
                        if cnt_topic:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what difference or contrast is pointed out concerning {cnt_topic}?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what difference or contrast is pointed out concerning {cnt_topic}?"
                            )
                        else:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what difference or contrast is pointed out regarding [the two compared items or views in the anchor sentence]?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what difference or contrast is pointed out regarding [the two compared items or views in the anchor sentence]?"
                            )
                        contrast_para_target = (
                            f"Express the difference or comparison in anchor [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                            "in simple words (5 to 10 words, zero 3-gram verbatim copying)."
                        )
                    else:
                        f_target = cnt_topic or "[the specific situation or claim in the anchor sentence]"
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what main point does the author make regarding {f_target}?'
                            if has_custom_cnt
                            else f"In Paragraph {contrast_anchor[0]}, what main point does the author make regarding {f_target}?"
                        )
                        contrast_para_target = (
                            f"State the main point the author emphasizes despite the concession/turn in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                            "in simple words (5 to 10 words, zero 3-gram verbatim copying)."
                        )
                    contrast_distractors = [
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.OPPOSITE_FACT,
                            blueprint_instruction="Reverse the contrast: say the two things are identical or emphasize the wrong side.",
                            target_misconception="Ignoring the contrastive qualification and reversing authorial emphasis.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.EXTREME_WORD,
                            blueprint_instruction="Broaden a limited comparison into a general rule applying beyond the specific context described.",
                            target_misconception="Confusing a mild contrast with an absolute extreme.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                            blueprint_instruction=f"Borrow familiar wording from sentence [{ref_id_3}] from Paragraph 1.",
                            source_reference=ref_id_3,
                            source_text=ref_text_3,
                            target_misconception="Recognizing familiar vocabulary from another part of the text.",
                        ),
                    ]
                elif is_intermediate:
                    if is_explicit_contrast:
                        if cnt_topic:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what contrast does the author draw concerning {cnt_topic}?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what contrast does the author draw concerning {cnt_topic}?"
                            )
                        else:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what contrast does the author draw between [the two compared items or views in the anchor sentence]?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what contrast does the author draw between [the two compared items or views in the anchor sentence]?"
                            )
                        contrast_para_target = (
                            f"Paraphrase the contrastive or concessive relationship established in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                            "(8 to 14 words, zero 3-gram verbatim copying)."
                        )
                    else:
                        i_target = cnt_topic or "[the specific claim or situation in the anchor sentence]"
                        if re.search(r"\b(?:must|have to|has to|will have to|cannot)\b", contrast_anchor[2], re.IGNORECASE):
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what must happen regarding {i_target}?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what must happen regarding {i_target}?"
                            )
                        else:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what specific claim does the author make regarding {i_target}?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what specific claim does the author make regarding {i_target}?"
                            )
                        contrast_para_target = (
                            f"Paraphrase the key point emphasized across the concessive turn in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                            "(8 to 14 words, zero 3-gram verbatim copying)."
                        )
                    contrast_distractors = [
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.POLARITY_INVERSION,
                            blueprint_instruction="Misidentify which element the author favors or emphasizes across the contrastive marker.",
                            target_misconception="Reversing the communicative weight across a concessive or contrastive junction.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.EXTREME_WORD,
                            blueprint_instruction="Overstate a qualified distinction or partial difference as a sharp boundary without the passage's nuances.",
                            target_misconception="Amplifying a nuanced comparative difference into total incompatibility.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                            blueprint_instruction=f"Introduce an authentic fact from sentence [{ref_id_3}] that plays no part in this comparison.",
                            source_reference=ref_id_3,
                            source_text=ref_text_3,
                            target_misconception="Recognizing familiar vocabulary from another part of the text.",
                        ),
                    ]
                else:
                    if is_explicit_contrast:
                        if cnt_topic:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what distinction or contrast does the author draw regarding {cnt_topic}?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what distinction or contrast does the author draw regarding {cnt_topic}?"
                            )
                        else:
                            contrast_stem = (
                                f'In the "{cnt_title}" section, what distinction or contrast does the author draw regarding [the two compared items or views in the anchor sentence]?'
                                if has_custom_cnt
                                else f"In Paragraph {contrast_anchor[0]}, what distinction or contrast does the author draw regarding [the two compared items or views in the anchor sentence]?"
                            )
                        contrast_para_target = (
                            f"Synthesize the concession/contrast in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                            "(10 to 16 words, zero 3-gram verbatim copying)."
                        )
                    else:
                        a_target = cnt_topic or "[the specific claim or situation in the anchor sentence]"
                        contrast_stem = (
                            f'In the "{cnt_title}" section, what central qualification or point does the author underscore regarding {a_target}?'
                            if has_custom_cnt
                            else f"In Paragraph {contrast_anchor[0]}, what central qualification or point does the author underscore regarding {a_target}?"
                        )
                        contrast_para_target = (
                            f"Synthesize the author's main point across the concessive qualification in [{contrast_anchor[1]}]: '{contrast_anchor[2]}' "
                            "(10 to 16 words, zero 3-gram verbatim copying)."
                        )
                    contrast_distractors = [
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.POLARITY_INVERSION,
                            blueprint_instruction="Reverse the comparative emphasis across the contrastive marker by claiming the author prioritizes or favors the conceded side over the main point.",
                            target_misconception="Reversing the author's comparative emphasis across a concessive or contrastive junction.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.MODALITY_ESCALATION,
                            blueprint_instruction="Escalate a nuanced tension or trade-off into a rigid barrier or decisive exclusion in a plausible academic register.",
                            target_misconception="Amplifying a nuanced comparative difference into total incompatibility.",
                        ),
                        ReadingDistractorSpec(
                            operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                            blueprint_instruction=f"Incorporate a verified factual claim from sentence [{ref_id_3}] outside this rhetorical boundary.",
                            source_reference=ref_id_3,
                            source_text=ref_text_3,
                            target_misconception="Recognizing familiar vocabulary from another part of the text.",
                        ),
                    ]

            blueprints.append(
                ReadingItemBlueprint(
                    item_index=3,
                    skill_type=item3_skill,
                    target_paragraph_index=contrast_anchor[0],
                    anchor_sentence_id=contrast_anchor[1],
                    anchor_sentence_text=contrast_anchor[2],
                    question_stem_prompt=contrast_stem,
                    paraphrase_target_instruction=_append_focus_hint(contrast_para_target, contrast_focus),
                    distractors=contrast_distractors,
                    tier=tier,
                    passage_words=passage_words,
                    section_title=cnt_title,
                )
            )

        # -------------------------------------------------------------
        # ITEM 4: FACTUAL_MECHANISM (Paraphrased Detail)
        # -------------------------------------------------------------
        neuro_factual = neuro_anchors.get("factual_mechanism")
        if neuro_factual:
            factual_anchor, factual_focus = neuro_factual
        else:
            factual_focus = ""
            factual_pool = [s for s in graph.sentence_pool if s[1] not in used_anchors and len(s[2]) >= 20]
            factual_anchor = pick_anchor([], fallback_pool=factual_pool)
        used_sections.add(factual_anchor[0])
        used_anchors.add(factual_anchor[1])
        ref_id_4, ref_text_4 = get_distant_ref(factual_anchor[0])
        blueprints.append(
            build_factual_blueprint(4, factual_anchor, ref_id_4, ref_text_4, focus_prop=factual_focus)
        )

        # -------------------------------------------------------------
        # ITEM 5: MODALITY_HEDGING (Stance / Recommendation) or FACTUAL_MECHANISM Fallback
        # -------------------------------------------------------------
        neuro_modality = neuro_anchors.get("modality_hedging")
        downgraded_5 = (
            _pop_extra_factual()
            if (not neuro_modality and neuro_anchors and extra_factual)
            else None
        )
        if neuro_modality:
            modality_anchor, modality_focus = neuro_modality
            has_modality = True
        elif downgraded_5:
            modality_anchor, modality_focus = downgraded_5
            has_modality = False
        else:
            modality_focus = ""
            if not is_foundational:
                _seen_m: set = set()
                modality_pool = []
                for _s in (
                    list(getattr(graph, "recommendation_spans", []))
                    + list(getattr(graph, "empirical_finding_spans", []))
                    + list(graph.modality_spans)
                ):
                    if _s[1] not in _seen_m:
                        _seen_m.add(_s[1])
                        modality_pool.append(_s)
            else:
                modality_pool = list(graph.modality_spans)
            modality_anchor = pick_anchor(modality_pool, fallback_pool=[s for s in graph.sentence_pool if s[1] not in used_anchors])
            has_modality = any(modality_anchor[1] == s[1] for s in modality_pool)
        used_sections.add(modality_anchor[0])
        used_anchors.add(modality_anchor[1])
        ref_id_5, ref_text_5 = get_distant_ref(modality_anchor[0])
        m_title = get_sec_title(modality_anchor[0])
        has_custom_m = not bool(re.match(r"^Paragraph\s+\d+$", m_title, re.IGNORECASE))
        m_topic = format_topic_subject(get_topic_noun(modality_anchor[2]))
        skill_type_5 = DiscourseRelationType.MODALITY_HEDGING if has_modality else DiscourseRelationType.FACTUAL_MECHANISM
        attr_source = extract_attribution_source(modality_anchor[2]) if has_modality else ""
        is_attributed_modality = bool(attr_source) or bool(
            re.search(
                r"\b(?:according to|research(?:ers?)?\s+(?:has|have|had)\s+found|"
                r"study\s+(?:found|shows?|suggests?)|survey\s+(?:found|shows?)|"
                r"experts?\s+(?:say|said|found|believe))\b",
                modality_anchor[2],
                re.I,
            )
        )
        is_strong_stance = bool(has_modality and STRONG_STANCE_REGEX.search(modality_anchor[2]))

        if not has_modality:
            skill_type_5 = DiscourseRelationType.FACTUAL_MECHANISM
            if m_topic:
                modality_stem = (
                    f'In the "{m_title}" section, what specific detail is described regarding {m_topic}?'
                    if has_custom_m
                    else f"According to Paragraph {modality_anchor[0]}, which of the following is true regarding {m_topic}?"
                )
            else:
                modality_stem = (
                    f'In the "{m_title}" section, what does the author describe about [the main subject of the anchor sentence]?'
                    if has_custom_m
                    else f"According to Paragraph {modality_anchor[0]}, what does the author describe about [the main subject of the anchor sentence]?"
                )
            modality_para_target = (
                f"Paraphrase the factual detail in [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                "(8 to 14 words, zero 3-gram verbatim copying)."
            )
            modality_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.OPPOSITE_FACT,
                    blueprint_instruction="Contradict or invert the action or detail stated in the anchor sentence.",
                    target_misconception="Misreading a factual statement as its opposite.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.EXTREME_WORD,
                    blueprint_instruction="Broaden a specific scope or remove a qualifying condition in a plausible way without relying on extreme absolutes.",
                    target_misconception="Overgeneralizing a specific detail into an absolute claim.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Incorporate a verified factual statement from sentence [{ref_id_5}] that answers a different point.",
                    source_reference=ref_id_5,
                    source_text=ref_text_5,
                    target_misconception="Selecting a true statement that does not address the question asked in the stem.",
                ),
            ]
        elif is_foundational:
            skill_type_5 = DiscourseRelationType.MODALITY_HEDGING
            if attr_source:
                if m_topic:
                    modality_stem = (
                        f'In the "{m_title}" section, what does {attr_source} suggest regarding {m_topic}?'
                        if has_custom_m
                        else f"In Paragraph {modality_anchor[0]}, what does {attr_source} suggest regarding {m_topic}?"
                    )
                else:
                    modality_stem = (
                        f'In the "{m_title}" section, what does {attr_source} suggest?'
                        if has_custom_m
                        else f"In Paragraph {modality_anchor[0]}, what does {attr_source} suggest?"
                    )
            elif is_attributed_modality:
                if m_topic:
                    modality_stem = (
                        f'In the "{m_title}" section, what view or finding is presented regarding {m_topic}?'
                        if has_custom_m
                        else f"In Paragraph {modality_anchor[0]}, what view or finding is presented regarding {m_topic}?"
                    )
                else:
                    modality_stem = (
                        f'In the "{m_title}" section, what view or finding is presented?'
                        if has_custom_m
                        else f"In Paragraph {modality_anchor[0]}, what view or finding is presented?"
                    )
            elif m_topic:
                modality_stem = (
                    f'In the "{m_title}" section, what is the author\'s view or perspective regarding {m_topic}?'
                    if has_custom_m
                    else f"In Paragraph {modality_anchor[0]}, what is the author\'s view or perspective regarding {m_topic}?"
                )
            else:
                modality_stem = (
                    f'In the "{m_title}" section, what is the author\'s view or main point?'
                    if has_custom_m
                    else f"In Paragraph {modality_anchor[0]}, what is the author\'s view or main point?"
                )
            modality_para_target = (
                f"State the view or finding attributed to {attr_source} in anchor [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                "using simple words (5 to 10 words, zero 3-gram verbatim copying)."
                if attr_source
                else f"State the author's suggestion or feeling in anchor [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                "using simple words (5 to 10 words, zero 3-gram verbatim copying)."
            )
            modality_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.EXTREME_WORD,
                    blueprint_instruction="Present a tentative recommendation or possibility as an established requirement or settled outcome, avoiding extreme absolutes.",
                    target_misconception="Turning a tentative recommendation into a mandatory rule or certainty.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.OPPOSITE_FACT,
                    blueprint_instruction="Suggest the opposite: claim the author strongly disapproves or advises against this, keeping the statement plausible.",
                    target_misconception="Promoting an attitude directly opposite to the author's perspective.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Include a factual detail from sentence [{ref_id_5}] from the start of the text.",
                    source_reference=ref_id_5,
                    source_text=ref_text_5,
                    target_misconception="Conflating factual context with the author's prescriptive stance.",
                ),
            ]
        elif is_intermediate:
            if attr_source:
                if m_topic:
                    modality_stem = (
                        f'According to {attr_source} in the "{m_title}" section, what is suggested regarding {m_topic}?'
                        if has_custom_m
                        else f"According to {attr_source} in Paragraph {modality_anchor[0]}, what is suggested regarding {m_topic}?"
                    )
                else:
                    modality_stem = (
                        f'According to {attr_source} in the "{m_title}" section, what view or finding is presented?'
                        if has_custom_m
                        else f"According to {attr_source} in Paragraph {modality_anchor[0]}, what view or finding is presented?"
                    )
            elif is_attributed_modality:
                if m_topic:
                    modality_stem = (
                        f'What view or finding is presented regarding {m_topic} in the "{m_title}" section?'
                        if has_custom_m
                        else f"What view or finding is presented regarding {m_topic} in Paragraph {modality_anchor[0]}?"
                    )
                else:
                    modality_stem = (
                        f'What view or finding is presented in the "{m_title}" section?'
                        if has_custom_m
                        else f"What view or finding is presented in Paragraph {modality_anchor[0]}?"
                    )
            elif m_topic:
                modality_stem = (
                    f'What is the author\'s perspective or assessment regarding {m_topic} in the "{m_title}" section?'
                    if has_custom_m
                    else f"What is the author\'s perspective or assessment regarding {m_topic} in Paragraph {modality_anchor[0]}?"
                )
            else:
                modality_stem = (
                    f'What is the author\'s perspective or outlook in the "{m_title}" section?'
                    if has_custom_m
                    else f"What is the author's perspective or outlook in Paragraph {modality_anchor[0]}?"
                )
            modality_para_target = (
                f"Paraphrase the view or finding attributed to {attr_source} in [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                "(8 to 14 words, zero 3-gram verbatim copying)."
                if attr_source
                else f"Paraphrase the hedged or prospective stance expressed in [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                "(8 to 14 words, zero 3-gram verbatim copying)."
            )
            modality_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.MODALITY_ESCALATION,
                    blueprint_instruction="Present a tentative or hedged prospect as an already observed trend or settled outcome without using extreme absolutes.",
                    target_misconception="Conflating tentative prospects with definitive guarantees.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.POLARITY_INVERSION,
                    blueprint_instruction="Assert that the author expresses skepticism or disapproval regarding this prospect.",
                    target_misconception="Misjudging authorial sentiment or alignment.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Incorporate a factual statement from sentence [{ref_id_5}] from Paragraph 1.",
                    source_reference=ref_id_5,
                    source_text=ref_text_5,
                    target_misconception="Conflating factual context with the author's prescriptive stance.",
                ),
            ]
        else:
            skill_type_5 = DiscourseRelationType.MODALITY_HEDGING
            if attr_source:
                if m_topic:
                    modality_stem = (
                        f'Which statement accurately reflects the view or finding attributed to {attr_source} regarding {m_topic} in the "{m_title}" section?'
                        if has_custom_m
                        else f"Which statement accurately reflects the view or finding attributed to {attr_source} regarding {m_topic} in Paragraph {modality_anchor[0]}?"
                    )
                else:
                    modality_stem = (
                        f'Which statement accurately reflects the view or finding attributed to {attr_source} in the "{m_title}" section?'
                        if has_custom_m
                        else f"Which statement accurately reflects the view or finding attributed to {attr_source} in Paragraph {modality_anchor[0]}?"
                    )
            elif is_attributed_modality:
                if m_topic:
                    modality_stem = (
                        f'Which statement accurately characterizes the view or finding presented regarding {m_topic} in the "{m_title}" section?'
                        if has_custom_m
                        else f"Which statement accurately characterizes the view or finding presented regarding {m_topic} in Paragraph {modality_anchor[0]}?"
                    )
                else:
                    modality_stem = (
                        f'Which statement accurately characterizes the view or finding presented in the "{m_title}" section?'
                        if has_custom_m
                        else f"Which statement accurately characterizes the view or finding presented in Paragraph {modality_anchor[0]}?"
                    )
            elif is_strong_stance:
                m_target = m_topic or "[the specific event or claim in the anchor sentence]"
                modality_stem = (
                    f'According to the "{m_title}" section, what attitude or evaluation does the author express regarding {m_target}?'
                    if has_custom_m
                    else f"According to Paragraph {modality_anchor[0]}, what attitude or evaluation does the author express regarding {m_target}?"
                )
            elif m_topic:
                modality_stem = (
                    f'According to the "{m_title}" section, what cautious view does the author express regarding {m_topic}?'
                    if has_custom_m
                    else f"According to Paragraph {modality_anchor[0]}, what cautious view does the author express regarding {m_topic}?"
                )
            else:
                modality_stem = (
                    f'According to the "{m_title}" section, what cautious view does the author express regarding [the specific topic or claim in the anchor sentence]?'
                    if has_custom_m
                    else f"According to Paragraph {modality_anchor[0]}, what cautious view does the author express regarding [the specific topic or claim in the anchor sentence]?"
                )
            if attr_source:
                modality_para_target = (
                    f"Synthesize the view or finding attributed to {attr_source} in [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                    "(10 to 16 words, zero 3-gram verbatim copying)."
                )
            elif is_strong_stance and not is_attributed_modality:
                modality_para_target = (
                    f"Synthesize the author's evaluative stance or conclusion in [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                    "(10 to 16 words, zero 3-gram verbatim copying)."
                )
            else:
                modality_para_target = (
                    f"Synthesize the author's hedged assessment in [{modality_anchor[1]}]: '{modality_anchor[2]}' "
                    "(10 to 16 words, zero 3-gram verbatim copying)."
                )
            mod_esc_instruction = (
                "Overstate the author's evaluation into an unqualified, broader claim unsupported by the limiting conditions in the text."
                if (not attr_source and not is_attributed_modality and is_strong_stance)
                else "Elevate the cautious hypothesis into a settled empirical finding or established causal link unsupported by the text."
            )
            modality_distractors = [
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.MODALITY_ESCALATION,
                    blueprint_instruction=mod_esc_instruction,
                    target_misconception="Treating speculative hypotheses as empirical verities.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.POLARITY_INVERSION,
                    blueprint_instruction="Claim that the author rejects or refutes the proposal under discussion.",
                    target_misconception="Inverting the author's evaluative stance.",
                ),
                ReadingDistractorSpec(
                    operator=DistractorFallacyOperator.TRUE_BUT_IRRELEVANT,
                    blueprint_instruction=f"Paraphrase (without 3-gram verbatim copying) a descriptive premise from sentence [{ref_id_5}] rather than a normative claim.",
                    source_reference=ref_id_5,
                    source_text=ref_text_5,
                    target_misconception="Conflating descriptive data with normative stance.",
                ),
            ]

        blueprints.append(
            ReadingItemBlueprint(
                item_index=5,
                skill_type=skill_type_5,
                target_paragraph_index=modality_anchor[0],
                anchor_sentence_id=modality_anchor[1],
                anchor_sentence_text=modality_anchor[2],
                question_stem_prompt=modality_stem,
                paraphrase_target_instruction=_append_focus_hint(modality_para_target, modality_focus),
                distractors=modality_distractors,
                tier=tier,
                passage_words=passage_words,
                section_title=m_title,
            )
        )

        # -------------------------------------------------------------
        # ITEM 6: PRAGMATIC_INFERENCE (Single-Step Logical Entailment)
        # -------------------------------------------------------------
        if count >= 6 and (
            neuro_anchors.get("pragmatic_inference")
            or any(s[1] not in used_anchors for s in graph.sentence_pool)
        ):
            neuro_inf = neuro_anchors.get("pragmatic_inference")
            if neuro_inf:
                inf_anchor, inf_focus = neuro_inf
            else:
                inf_focus = ""
                inf_anchor = pick_anchor(graph.inference_spans, fallback_pool=[s for s in graph.sentence_pool if s[1] not in used_anchors and len(s[2]) >= 20])
            used_sections.add(inf_anchor[0])
            used_anchors.add(inf_anchor[1])
            ref_id_6, ref_text_6 = get_distant_ref(inf_anchor[0])
            i_title = get_sec_title(inf_anchor[0])
            has_custom_i = not bool(re.match(r"^Paragraph\s+\d+$", i_title, re.IGNORECASE))
            raw_topic = get_topic_noun(inf_anchor[2])
            topic_subject = format_topic_subject(raw_topic) or "this topic"

            if is_foundational:
                inf_stem = (
                    f'In the "{i_title}" section, what is suggested about {topic_subject}?'
                    if has_custom_i
                    else f"In Paragraph {inf_anchor[0]}, what is suggested about {topic_subject}?"
                )
                inf_para_target = (
                    f"State what is implied or suggested about {topic_subject} in anchor [{inf_anchor[1]}]: '{inf_anchor[2]}' "
                    "(5 to 10 words, zero 3-gram verbatim copying)."
                )
                inf_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXPLICIT_RESTATEMENT,
                        blueprint_instruction="State a minor explicit detail from a DIFFERENT sentence or paragraph that is literally true in the text but does NOT answer the specific inference asked in the stem (NEVER restate the anchor sentence's own conclusion).",
                        target_misconception="Picking an explicitly stated fact instead of an implied conclusion.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OVER_EXTENSION,
                        blueprint_instruction="Make a wild leap or speculate about an extreme real-world consequence not mentioned in the text.",
                        target_misconception="Making an unsubstantiated real-world over-inference.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OPPOSITE_FACT,
                        blueprint_instruction="Draw an inference that is the opposite of what the text suggests.",
                        target_misconception="Drawing an inference directly opposite to the textual evidence.",
                    ),
                ]
            elif is_intermediate:
                inf_stem = (
                    f'What can be inferred from the "{i_title}" section regarding {topic_subject}?'
                    if has_custom_i
                    else f"What can be inferred from Paragraph {inf_anchor[0]} regarding {topic_subject}?"
                )
                inf_para_target = (
                    f"Articulate the unstated logical deduction or prerequisite implied by [{inf_anchor[1]}]: '{inf_anchor[2]}' "
                    "(8 to 14 words). Focus on what must necessarily be true based strictly on this premise."
                )
                inf_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXPLICIT_RESTATEMENT,
                        blueprint_instruction="Paraphrase an explicit surface detail from a DIFFERENT sentence or paragraph that is true in isolation but fails to answer the specific inference question in the stem (NEVER restate the anchor sentence's core claim).",
                        target_misconception="Confusing an explicit textual restatement with an implicit logical inference.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OVER_EXTENSION,
                        blueprint_instruction="Extrapolate an unsupported multi-step speculation or real-world assumption far beyond the anchor's logical scope.",
                        target_misconception="Extrapolating multi-step real-world speculation beyond the textual premise.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.REVERSE_ENTAILMENT,
                        blueprint_instruction="Reverse the direction of logical necessity (e.g. asserting that the consequence is a mandatory prerequisite).",
                        target_misconception="Reversing the direction of logical entailment or necessity.",
                    ),
                ]
            else:
                inf_stem = (
                    f'What does the "{i_title}" section implicitly presuppose or suggest regarding {topic_subject}?'
                    if has_custom_i
                    else f"What does Paragraph {inf_anchor[0]} implicitly presuppose or suggest regarding {topic_subject}?"
                )
                inf_para_target = (
                    f"Synthesize the single-step logical entailment (P -> Q) warranted by [{inf_anchor[1]}]: '{inf_anchor[2]}' "
                    "(10 to 16 words). Formulate the latent systemic condition that must hold for the statement to be valid."
                )
                inf_distractors = [
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.EXPLICIT_RESTATEMENT,
                        blueprint_instruction="Cite an explicit background fact from a DIFFERENT sentence or paragraph that is true in the text but does NOT address the specific unstated presupposition asked in the stem (NEVER restate the anchor sentence's core proposition).",
                        target_misconception="Confusing an explicit textual restatement with an implicit logical inference.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.OVER_EXTENSION,
                        blueprint_instruction="Project a speculative, normative, or remote multi-step geopolitical/technological consequence unsupported by textual logic.",
                        target_misconception="Extrapolating multi-step real-world speculation beyond the textual premise.",
                    ),
                    ReadingDistractorSpec(
                        operator=DistractorFallacyOperator.REVERSE_ENTAILMENT,
                        blueprint_instruction="Commit the fallacy of denying the antecedent or reversing logical sufficiency into absolute necessity.",
                        target_misconception="Reversing the direction of logical entailment or necessity.",
                    ),
                ]

            blueprints.append(
                ReadingItemBlueprint(
                    item_index=6,
                    skill_type=DiscourseRelationType.PRAGMATIC_INFERENCE,
                    target_paragraph_index=inf_anchor[0],
                    anchor_sentence_id=inf_anchor[1],
                    anchor_sentence_text=inf_anchor[2],
                    question_stem_prompt=inf_stem,
                    paraphrase_target_instruction=_append_focus_hint(inf_para_target, inf_focus),
                    distractors=inf_distractors,
                    tier=tier,
                    passage_words=passage_words,
                    section_title=i_title,
                )
            )

        # -------------------------------------------------------------
        # ITEMS 7-10: Additional FACTUAL_MECHANISM items (up to MAX_READING_QUESTIONS)
        # -------------------------------------------------------------
        while len(blueprints) < count:
            next_extra = _pop_extra_factual()
            if next_extra:
                extra_anchor, extra_focus = next_extra
            else:
                remaining = [
                    s for s in graph.sentence_pool
                    if s[1] not in used_anchors
                    and len(s[2].split()) >= 6
                    and "?" not in s[2]
                ]
                if not remaining:
                    break
                extra_focus = ""
                extra_anchor = pick_anchor([], fallback_pool=remaining)
            used_sections.add(extra_anchor[0])
            used_anchors.add(extra_anchor[1])
            ref_id_x, ref_text_x = get_distant_ref(extra_anchor[0])
            blueprints.append(
                build_factual_blueprint(
                    len(blueprints) + 1,
                    extra_anchor,
                    ref_id_x,
                    ref_text_x,
                    focus_prop=extra_focus,
                )
            )

        selected = blueprints[:count]
        if not selected:
            return selected

        # Sort items: Keep MACRO_GIST at Item 1, PRAGMATIC_INFERENCE at the end, sort middle paragraph-specific items chronologically by target_paragraph_index
        macro_items = [b for b in selected if b.skill_type == DiscourseRelationType.MACRO_GIST]
        inf_items = [b for b in selected if b.skill_type == DiscourseRelationType.PRAGMATIC_INFERENCE]
        local_items = [
            b for b in selected
            if b.skill_type not in (DiscourseRelationType.MACRO_GIST, DiscourseRelationType.PRAGMATIC_INFERENCE)
        ]
        local_items.sort(key=lambda b: b.target_paragraph_index)

        ordered = macro_items + local_items + inf_items
        for idx, item in enumerate(ordered, 1):
            item.item_index = idx

        return ordered

    @classmethod
    def format_reading_micro_task_blueprints(
        cls,
        blueprints: List[ReadingItemBlueprint],
    ) -> str:
        """
        Formats a list of ReadingItemBlueprint objects into structured markdown
        ready for injection into the reading_quiz LLM prompt.
        """
        blocks = []
        for bp in blueprints:
            task = bp.to_micro_task()
            d_lines = []
            for i, d in enumerate(task["prescribed_distractor_operators"], 1):
                if d["operator"] == DistractorFallacyOperator.TRUE_BUT_IRRELEVANT.value:
                    if task.get("skill_type") == "macro_gist":
                        d_lines.append(
                            f"     * Choice Trap {i} (`true_but_irrelevant`): State a minor local detail from one paragraph that does not capture the main idea of the whole passage."
                        )
                    else:
                        d_lines.append(
                            f"     * Choice Trap {i} (`true_but_irrelevant`): State an accurate detail from a DIFFERENT paragraph (NOT Paragraph {task['paragraph']}) that does not answer this question."
                        )
                elif d["operator"] == DistractorFallacyOperator.EXTREME_WORD.value:
                    clean_inst = re.sub(r"\s*\[S-\d+\]", "", str(d["instruction"])).strip()
                    d_lines.append(
                        f"     * Choice Trap {i} (`scope_overclaim`): {clean_inst} "
                        "Build a subtle CET-4/6-style micro-scope or condition slip (e.g., applying a narrow detail to a broader group, dropping an explicit condition, or treating a secondary factor as primary), with zero giveaway absolute modifiers."
                    )
                elif d["operator"] == DistractorFallacyOperator.MODALITY_ESCALATION.value:
                    clean_inst = re.sub(r"\s*\[S-\d+\]", "", str(d["instruction"])).strip()
                    d_lines.append(
                        f"     * Choice Trap {i} (`certainty_overclaim`): {clean_inst} "
                        "Frame as a subtle certainty/evidence slip (e.g., treating a tentative trend, hypothesis, or correlation as an established finding), with zero extreme certainty adverbs."
                    )
                else:
                    clean_inst = re.sub(r"\s*\[S-\d+\]", "", str(d["instruction"])).strip()
                    d_lines.append(f"     * Choice Trap {i} (`{d['operator']}`): {clean_inst}")
            distractor_block = "\n".join(d_lines)

            sec_title = task.get("section_title", "")
            has_custom_title = bool(sec_title and not re.match(r"^paragraph\s+\d+$", sec_title, re.IGNORECASE))
            sec_header = f' (Section: "{sec_title}")' if has_custom_title else ""
            clean_para_target = re.sub(r"\s*\[S-\d+\]", "", str(task["paraphrase_target"])).strip()
            anchor_txt = str(task.get("anchor_text") or "").strip()
            if anchor_txt:
                clean_para_target = re.sub(
                    rf":\s*['\"]{re.escape(anchor_txt)}['\"]",
                    lambda _m: " the above anchor sentence",
                    clean_para_target,
                )
                clean_para_target = re.sub(
                    rf"['\"]{re.escape(anchor_txt)}['\"]",
                    lambda _m: "the above anchor sentence",
                    clean_para_target,
                )
            clean_para_target = re.sub(
                r"\s*\([^)]*(?:3-gram|verbatim copying|\d+\s+to\s+\d+\s+words)[^)]*\)",
                "",
                clean_para_target,
                flags=re.IGNORECASE,
            )
            clean_para_target = re.sub(r" {2,}", " ", clean_para_target).strip()
            clean_para_target = re.sub(r"\s+\.", ".", clean_para_target).replace("..", ".")

            block = (
                f"### Item {task['item_index']} Specification ###\n"
                f"- **Discourse Skill**: `{task['skill_type']}` ({task['tier']} tier)\n"
                f"- **Target Paragraph**: Paragraph {task['paragraph']}{sec_header}\n"
                f"- **Anchor Sentence**: \"{task['anchor_text']}\"\n"
                f"- **Paraphrase Target**: {clean_para_target}\n"
                f"- **Prescribed Distractor Operators**:\n"
                f"{distractor_block}"
            )
            blocks.append(block)

        return "\n\n".join(blocks)


__all__ = [
    "QuizReadingBlueprintsMixin",
]
