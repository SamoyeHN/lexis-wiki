"""Slim Neuro-Symbolic Open Cloze proposer with unit-syllabus anchoring and strict symbolic gates."""

from __future__ import annotations

from collections import Counter
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("librarian.linguistics.cloze_llm_proposer")

_CLOSED_POS = frozenset({"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"})

_FIXED_EXPR_ADVS = frozenset({
    "only", "also", "together", "away", "back", "out", "up", "down", "off",
    "well", "as", "however", "therefore", "thus", "furthermore", "moreover",
    "nevertheless", "nonetheless", "instead", "otherwise", "hence", "yet",
    "still", "not", "even", "just", "too", "so", "such", "rather", "quite",
})

_PILLAR_MAP: Dict[str, Tuple[int, str]] = {
    "sentence linking": (1, "Sentence Linking"),
    "collocations": (2, "Collocations"),
    "grammar & usage": (3, "Grammar & Usage"),
}


def clean_passage_for_cloze(passage_text: str) -> str:
    """Strip YAML frontmatter and inline/standalone post metadata before span selection."""
    if not passage_text:
        return ""
    txt = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", passage_text, flags=re.DOTALL)
    txt = re.sub(r"\(Posted\s+(?:on\s+)?[^)]+\)", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def extract_syllabus_cloze_anchors(
    vocab_content: Any,
    grammar_content: Any = None,
) -> Tuple[Set[str], List[str], List[str]]:
    """Extract unit vocabulary lemmas, collocation prompts, and grammar pattern prompts."""
    unit_vocab_lemmas: Set[str] = set()
    unit_vocab_prompts: List[str] = []
    seen_prompts: Set[str] = set()

    def _add_vocab_entry(word: str, colloc: str = "", pattern: str = "") -> None:
        w_clean = re.sub(r"\s+", " ", word).strip()
        if not w_clean:
            return
        for tok in re.findall(r"[A-Za-z]+", w_clean.lower()):
            if len(tok) >= 2:
                unit_vocab_lemmas.add(tok)
        detail = colloc or pattern
        entry = f"{w_clean} ({detail})" if detail else w_clean
        key = entry.lower()
        if key not in seen_prompts and len(unit_vocab_prompts) < 20:
            seen_prompts.add(key)
            unit_vocab_prompts.append(entry)

    if isinstance(vocab_content, list):
        for item in vocab_content:
            if not isinstance(item, dict):
                continue
            w = str(item.get("word") or item.get("headword") or item.get("term") or "").strip()
            colloc = str(item.get("collocations") or "").split(";")[0].strip()
            pat = str(item.get("pattern") or "").strip()
            _add_vocab_entry(w, colloc=colloc, pattern=pat)
    elif isinstance(vocab_content, str) and vocab_content.strip():
        blocks = re.split(r"(?=^##\s+\[\[)", vocab_content, flags=re.MULTILINE)
        for blk in blocks:
            m_w = re.match(r"^##\s+\[\[([^\]]+)\]\]", blk.strip())
            if not m_w:
                continue
            w = m_w.group(1).strip()
            m_col = re.search(r"-\s*\*\*Collocations\*\*:\s*([^\n]+)", blk)
            m_pat = re.search(r"-\s*\*\*Pattern\*\*:\s*([^\n]+)", blk)
            colloc = m_col.group(1).split(";")[0].strip() if m_col else ""
            pat = m_pat.group(1).strip().strip("*") if m_pat else ""
            _add_vocab_entry(w, colloc=colloc, pattern=pat)

    unit_grammar_prompts: List[str] = []
    seen_gram: Set[str] = set()

    def _add_gram_entry(label: str) -> None:
        clean = re.sub(r"\s+", " ", label).strip().strip("*`")
        if clean and clean.lower() not in seen_gram and len(unit_grammar_prompts) < 8:
            seen_gram.add(clean.lower())
            unit_grammar_prompts.append(clean)

    if isinstance(grammar_content, list):
        for item in grammar_content:
            if not isinstance(item, dict):
                continue
            name = str(item.get("pattern") or item.get("title") or item.get("name") or "").strip()
            formula = str(item.get("formula") or "").strip()
            _add_gram_entry(f"{name}: {formula}" if name and formula else (name or formula))
    elif isinstance(grammar_content, str) and grammar_content.strip():
        for m_h in re.finditer(r"^##\s+(?:\[\[)?([^\]\n]+?)(?:\]\])?\s*$", grammar_content, re.MULTILINE):
            _add_gram_entry(m_h.group(1))

    return unit_vocab_lemmas, unit_vocab_prompts, unit_grammar_prompts


def compute_effective_cloze_target(
    sents: List[Any],
    lead_in_idx: int,
    lead_out_idx: int,
    requested_count: int,
) -> int:
    """Scale blank count down on short passages so inter-blank spacing stays natural."""
    if requested_count <= 0:
        return 0
    eligible_tokens = 0
    for idx, sent in enumerate(sents):
        if idx == lead_in_idx or idx == lead_out_idx:
            continue
        eligible_tokens += sum(1 for t in sent if getattr(t, "is_alpha", False))

    if eligible_tokens <= 0:
        return min(requested_count, 3)
    if eligible_tokens < 42:
        max_safe = max(2, eligible_tokens // 14)
    else:
        max_safe = max(3, eligible_tokens // 14)
    return min(requested_count, max_safe)


def _locate_token_in_sentence(sent_obj: Any, exact_phrase: str, target_word: str) -> Optional[Any]:
    """Locate target_word token inside sent_obj via exact_phrase or unique word match."""
    if not target_word:
        return None
    sent_text = sent_obj.text
    tw_pat = re.compile(rf"\b{re.escape(target_word)}\b", re.IGNORECASE)

    abs_char: Optional[int] = None
    if exact_phrase and exact_phrase in sent_text:
        m_tw = tw_pat.search(exact_phrase)
        if m_tw:
            ep_start = sent_text.find(exact_phrase)
            abs_char = sent_obj.start_char + ep_start + m_tw.start()

    if abs_char is None:
        matches = list(tw_pat.finditer(sent_text))
        if len(matches) == 1:
            abs_char = sent_obj.start_char + matches[0].start()

    if abs_char is None:
        return None

    for tok in sent_obj:
        if tok.idx <= abs_char < tok.idx + len(tok.text):
            return tok
    return None


def _sanitize_accepted_answers(raw_accepted: Any, verbatim_word: str) -> List[str]:
    """Keep only single alphabetic words, ensuring verbatim_word comes first."""
    out: List[str] = []
    seen: Set[str] = set()

    def _push(w: str) -> None:
        w_s = str(w or "").strip()
        if not re.fullmatch(r"[A-Za-z]+", w_s):
            return
        low = w_s.lower()
        if low not in seen:
            seen.add(low)
            out.append(w_s)

    _push(verbatim_word)
    if isinstance(raw_accepted, list):
        for item in raw_accepted:
            _push(str(item))
    return out


def _build_masked_passage_for_blind_fill(doc_text: str, ordered_cands: List[Any]) -> str:
    """Replace selected candidate spans with numbered blanks `[1] ____` hiding original words."""
    out: List[str] = []
    cursor = 0
    for idx, cand in enumerate(ordered_cands, 1):
        out.append(doc_text[cursor : cand.char_start])
        out.append(f"[{idx}] ____")
        cursor = cand.char_end
    out.append(doc_text[cursor:])
    return "".join(out)


class SlimClozeProposer:
    """Stateless 1-batch LLM Open Cloze proposer gated by deterministic Python invariants."""

    @classmethod
    def enrich_accepted_answers_blind_fill(
        cls,
        selected: List[Any],
        sents: List[Any],
        cefr_level: str,
        llm_caller: Optional[Callable[[str], Any]] = None,
    ) -> List[Any]:
        """Stage 2 masked blind-fill: hide target words and recall all natural single-word answers."""
        if not selected or not sents:
            return selected
        doc = getattr(sents[0], "doc", None)
        doc_text = getattr(doc, "text", "") if doc is not None else ""
        if not doc_text:
            return selected

        ordered = sorted(selected, key=lambda c: c.char_start)
        masked_passage = _build_masked_passage_for_blind_fill(doc_text, ordered)
        n_blanks = len(ordered)

        prompt = (
            f"You are an expert Cambridge Open Cloze solver. You ONLY see the masked passage below "
            f"(CEFR {cefr_level}, {n_blanks} numbered blanks).\n\n"
            f"MASKED PASSAGE:\n{masked_passage}\n\n"
            f"For each blank `index` (1 to {n_blanks}), list up to 6 genuinely natural, idiomatic, "
            "grammatically and contextually valid SINGLE alphabetic English words that fit that exact blank "
            "(no spaces, hyphens, contractions, or punctuation).\n"
            'Return ONLY valid JSON: {"blanks": [{"index": 1, "all_valid_single_words": ["..."]}]}'
        )

        try:
            if llm_caller is not None:
                raw_resp = llm_caller(prompt)
            else:
                from librarian.llm import llm

                raw_resp = llm.chat(
                    [
                        {
                            "role": "system",
                            "content": "You are an expert ESL Open Cloze lexicographer. Return strict JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    json_format=True,
                    task_name="cloze_blind_fill",
                    think=False,
                    temperature=0.2,
                )
            if isinstance(raw_resp, str):
                raw_resp = json.loads(raw_resp)
        except Exception as exc:
            logger.warning(f"Stage 2 cloze_blind_fill skipped (keeping Stage 1 accepted_answers): {exc}")
            return selected

        if not isinstance(raw_resp, dict) or not isinstance(raw_resp.get("blanks"), list):
            return selected

        by_idx: Dict[int, List[Any]] = {}
        for item in raw_resp["blanks"]:
            if isinstance(item, dict) and isinstance(item.get("index"), int):
                words = item.get("all_valid_single_words")
                if isinstance(words, list):
                    by_idx[item["index"]] = words

        for idx, cand in enumerate(ordered, 1):
            extra = by_idx.get(idx)
            if not extra:
                continue
            merged = list(cand.accepted_answers or [cand.raw_text]) + [str(w) for w in extra]
            cand.accepted_answers = _sanitize_accepted_answers(merged, cand.raw_text)[:6]

        return selected

    @classmethod
    def propose_and_filter(
        cls,
        sents: List[Any],
        lead_in_idx: int,
        lead_out_idx: int,
        effective_target: int,
        cefr_level: str,
        unit_vocab_lemmas: Set[str],
        unit_vocab_prompts: List[str],
        unit_grammar_prompts: List[str],
        candidate_cls: Any,
        enable_llm: bool = True,
        llm_caller: Optional[Callable[[str], Any]] = None,
        enable_blind_fill: bool = True,
        blind_fill_caller: Optional[Callable[[str], Any]] = None,
    ) -> List[Any]:
        """Request ranked Open Cloze blanks from 1 LLM call and filter via hard symbolic gates."""
        if not enable_llm or effective_target <= 0:
            return []
        if llm_caller is None and os.environ.get("PYTEST_CURRENT_TEST"):
            return []

        n_sents = len(sents)
        numbered_lines: List[str] = []
        for idx, s in enumerate(sents):
            is_locked = idx == lead_in_idx or idx == lead_out_idx
            lock_tag = " [LOCKED - DO NOT BLANK]" if is_locked else ""
            numbered_lines.append(f"[S{idx + 1}]{lock_tag} {s.text.strip()}")
        numbered_passage = "\n".join(numbered_lines)

        span_lower = numbered_passage.lower()
        relevant_vocab = [
            vp for vp in unit_vocab_prompts
            if any(tok in span_lower for tok in re.findall(r"[a-z]{3,}", vp.lower())[:1])
        ] or unit_vocab_prompts[:12]

        syllabus_block = ""
        if relevant_vocab or unit_grammar_prompts:
            parts: List[str] = ["UNIT SYLLABUS ANCHORS (prioritize these when they fit naturally):"]
            if relevant_vocab:
                parts.append("- Unit Vocabulary & Collocations: " + "; ".join(relevant_vocab[:15]))
            if unit_grammar_prompts:
                parts.append("- Unit Grammar Patterns: " + "; ".join(unit_grammar_prompts[:8]))
            syllabus_block = "\n".join(parts) + "\n\n"

        ask_count = min(effective_target + 5, 15)
        max_unit_open = min(3, max(1, effective_target // 3))

        prompt = (
            f"Design {ask_count} ranked single-word Pure Open Cloze candidates (Cambridge Part 2 + "
            f"classroom consolidation) for this CEFR {cefr_level} passage.\n\n"
            f"PASSAGE (sentences numbered [S1]..[S{n_sents}]):\n"
            f"{numbered_passage}\n\n"
            f"{syllabus_block}"
            "STRICT RULES:\n"
            f"1. NEVER blank locked sentences ([S1] or [S{n_sents}] when marked LOCKED).\n"
            "2. Each blank MUST be a SINGLE alphabetic word (`target_word`, no spaces, hyphens, or apostrophes like `you've`).\n"
            "3. MAIN TRACK (~75%): prioritize unit grammar structures, discourse linkers, relative pronouns, "
            "correlative pairs (`not only...but`, `neither...nor`), bound prepositions, phrasal particles, "
            "and auxiliaries/modals.\n"
            f"4. UNIT COLLOCATION TRACK (at most {max_unit_open} blanks): you may blank a content word ONLY IF it is "
            "from Unit Vocabulary & Collocations above AND sits in a strong, predictable collocation (e.g. `economic [slump]`). "
            "NEVER blank non-unit open-class content words.\n"
            "5. AVOID under-constrained quantifiers (`many`, `some`, `several`, `few`) and bare `and`.\n"
            "6. No duplicate `target_word` (case-insensitive) and keep >= 8 words between any two blanks.\n"
            "7. `exact_phrase`: verbatim 3-7 word span from the sentence containing `target_word`.\n"
            "8. `accepted_answers`: list `target_word` first plus all contextually valid SINGLE-word alternatives.\n"
            "9. `clue`: 1 concise student-friendly hint (do NOT reveal `target_word`).\n"
            "10. `explanation`: 1 concise sentence explaining why `target_word` (and any alternatives) fits.\n\n"
            'Return JSON: {"blanks": [{"sentence_index": 2, "exact_phrase": "...", "target_word": "...", '
            '"pillar": "Sentence Linking" | "Collocations" | "Grammar & Usage", '
            '"accepted_answers": ["..."], "clue": "...", "explanation": "..."}]}'
        )

        raw_resp: Any = None
        if llm_caller is not None:
            raw_resp = llm_caller(prompt)
        else:
            from librarian.llm import llm

            raw_resp = llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are an expert ESL assessment designer for Pure Open Cloze. "
                            "Return strict JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                json_format=True,
                task_name="cloze_slim_proposer",
                think=False,
                temperature=0.2,
            )

        if isinstance(raw_resp, str):
            raw_resp = json.loads(raw_resp)
        if not isinstance(raw_resp, dict) or not isinstance(raw_resp.get("blanks"), list):
            return []

        selected: List[Any] = []
        selected_token_indices: Set[int] = set()
        seen_target_counts: Counter = Counter()
        seen_prep_collocs: Set[Tuple[str, str]] = set()
        unit_open_count = 0

        for item in raw_resp["blanks"]:
            if not isinstance(item, dict):
                continue
            si = item.get("sentence_index")
            if not isinstance(si, int) or si < 1 or si > n_sents:
                continue
            sent_idx = si - 1
            if sent_idx == lead_in_idx or sent_idx == lead_out_idx:
                continue

            tw = str(item.get("target_word") or "").strip()
            if not re.fullmatch(r"[A-Za-z]{2,}", tw):
                continue
            tw_low = tw.lower()
            if tw_low == "and" or seen_target_counts[tw_low] >= 2:
                continue

            ep = str(item.get("exact_phrase") or "").strip()
            sent_obj = sents[sent_idx]
            tok = _locate_token_in_sentence(sent_obj, ep, tw)
            if tok is None or not tok.is_alpha or len(tok.text) < 2:
                continue

            next_tok = tok.doc[tok.i + 1] if tok.i + 1 < len(tok.doc) else None
            if tok.text.startswith(("'", "’")) or (next_tok is not None and next_tok.text.startswith(("'", "’"))):
                continue

            tok_low = tok.text.lower()
            lem_low = tok.lemma_.lower()
            prev_lem = tok.doc[tok.i - 1].lemma_.lower() if tok.i > 0 else ""
            is_prep_or_part = tok.pos_ in ("ADP", "PART")
            if is_prep_or_part:
                if seen_target_counts[tok_low] >= 1 or (tok_low, prev_lem) in seen_prep_collocs:
                    continue
            else:
                if seen_target_counts[tok_low] >= 1 or seen_target_counts[lem_low] >= 1:
                    continue

            # Buffer invariant: >= 8 tokens between any two selected blanks
            if any(abs(tok.i - existing_idx) < 8 for existing_idx in selected_token_indices):
                continue

            # POS & Unit-Vocab Gate
            is_closed = tok.pos_ in _CLOSED_POS or tok_low in _FIXED_EXPR_ADVS
            if not is_closed:
                is_unit_vocab = (tok_low in unit_vocab_lemmas) or (lem_low in unit_vocab_lemmas)
                if not is_unit_vocab or unit_open_count >= max_unit_open:
                    continue
                unit_open_count += 1

            accepted = _sanitize_accepted_answers(item.get("accepted_answers"), tok.text)
            if not accepted:
                accepted = [tok.text]

            pil_raw = str(item.get("pillar") or "Grammar & Usage").strip().lower()
            pillar_num, pillar_label = _PILLAR_MAP.get(pil_raw, (3, "Grammar & Usage"))
            clue = str(item.get("clue") or f"Fill in the missing word in '{sent_obj.text.strip()[:60]}...'").strip()
            explanation = str(item.get("explanation") or "").strip()

            cand = candidate_cls(
                token_index=tok.i,
                char_start=tok.idx,
                char_end=tok.idx + len(tok.text),
                sent_char_start=sent_obj.start_char,
                raw_text=tok.text,
                target=tok_low,
                sentence_idx=sent_idx,
                sentence_text=sent_obj.text,
                pillar=pillar_num,
                pillar_label=pillar_label,
                category="slim_neuro_cloze",
                clue=clue,
                distractor_pool_key="slim_neuro",
                priority_score=4.0,
                accepted_answers=accepted,
                head_context="",
                explanation=explanation,
            )
            selected.append(cand)
            selected_token_indices.add(tok.i)
            seen_target_counts[tok_low] += 1
            if lem_low != tok_low:
                seen_target_counts[lem_low] += 1
            if is_prep_or_part:
                seen_prep_collocs.add((tok_low, prev_lem))
            if len(selected) >= effective_target:
                break

        if selected and enable_blind_fill:
            if blind_fill_caller is not None or (
                llm_caller is None and not os.environ.get("PYTEST_CURRENT_TEST")
            ):
                cls.enrich_accepted_answers_blind_fill(
                    selected,
                    sents,
                    cefr_level,
                    llm_caller=blind_fill_caller,
                )

        return selected
