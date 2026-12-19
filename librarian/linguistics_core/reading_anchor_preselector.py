"""
Neuro-symbolic reading discourse anchor pre-selection and symbolic validation gate.

Delegates semantic/discourse role identification (which sentence best anchors
macro_gist, causal_chain, rhetorical_contrast, factual_mechanism, modality_hedging,
pragmatic_inference, or rhetorical_function) to a single batched JSON-mode LLM call,
while enforcing strict symbolic invariants (valid native sentence IDs, zero duplicates,
minimum declarative length, paragraph spread) and zero-loss fallback.
"""

from collections import defaultdict
import json
import logging
import math
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from librarian.config import MAX_READING_QUESTIONS, config

from .quiz_reading_models import DiscourseGraph

logger = logging.getLogger("librarian.linguistics")

_BASE_SKILLS: Tuple[str, ...] = (
    "macro_gist",
    "causal_chain",
    "rhetorical_contrast",
    "factual_mechanism",
    "modality_hedging",
)

_DANGLING_FOCUS_RE = re.compile(
    r"^(?:this|these|that|those|it\s+(?:is|was))\b",
    re.IGNORECASE,
)


def _get_named_section_titles(graph: DiscourseGraph) -> Dict[int, str]:
    """Return `{section_index: title}` for sections with explicit non-generic headings."""
    named: Dict[int, str] = {}
    for sec in getattr(graph, "sections", None) or []:
        title = str(getattr(sec, "title", "") or "").strip()
        if title and not title.lower().startswith("paragraph "):
            named[int(sec.section_index)] = title
    return named


def validate_preselected_anchors(
    raw_items: Any,
    graph: DiscourseGraph,
    *,
    count: int = 5,
) -> Dict[str, Any]:
    """
    Validate raw LLM-selected reading anchor records against hard symbolic invariants.

    Returns a mapping `{skill_name: ((section_idx, sent_id, sent_text), focus_proposition)}`.
    When multiple `factual_mechanism` anchors are validly supplied (e.g., for missing
    rhetorical relations or `count > 6`), the first is stored at `"factual_mechanism"`
    and any extras are appended to `"_extra_factual"`.
    """
    if not isinstance(raw_items, list) or not graph.sentence_pool:
        return {}

    target_count = max(1, min(int(count), MAX_READING_QUESTIONS))
    id_to_tuple: Dict[str, Tuple[int, str, str]] = {
        s[1]: s for s in graph.sentence_pool
    }
    num_paras = len({s[0] for s in graph.sentence_pool})

    allowed_skills: Set[str] = set(_BASE_SKILLS) | {"rhetorical_function"}
    if target_count >= 6:
        allowed_skills.add("pragmatic_inference")

    max_per_para = max(2, math.ceil(target_count / num_paras)) if num_paras >= 3 else target_count
    named_titles = _get_named_section_titles(graph)
    strict_named_sections = len(named_titles) >= 2 and num_paras >= target_count

    accepted: Dict[str, Any] = {}
    extra_factual: List[Tuple[Tuple[int, str, str], str]] = []
    used_sids: Set[str] = set()
    para_counts: Dict[int, int] = defaultdict(int)
    total_accepted = 0

    for item in raw_items:
        if total_accepted >= target_count:
            break
        if not isinstance(item, dict):
            continue

        skill = str(item.get("skill") or "").strip().lower()
        if skill not in allowed_skills:
            continue
        if skill in accepted and skill != "factual_mechanism":
            continue

        sid = str(item.get("sentence_id") or "").strip().strip("[]")
        if sid not in id_to_tuple or sid in used_sids:
            continue

        anchor = id_to_tuple[sid]
        sec_idx, _, sent_text = anchor

        # Hard physical invariants: declarative assertion of meaningful length.
        if len(sent_text.split()) < 6 or "?" in sent_text:
            continue

        # Paragraph / named-section spread invariant: prevent one paragraph or titled section from clustering items.
        if strict_named_sections and sec_idx in named_titles and para_counts[sec_idx] >= 1:
            continue
        if num_paras >= 3 and para_counts[sec_idx] >= max_per_para:
            continue

        focus = re.sub(r"\s+", " ", str(item.get("focus_proposition") or "").strip()).strip()
        if len(focus) > 160:
            focus = focus[:160].rsplit(" ", 1)[0].strip() or focus[:160].strip()
        if focus and _DANGLING_FOCUS_RE.match(focus):
            focus = ""

        if skill == "factual_mechanism" and "factual_mechanism" in accepted:
            extra_factual.append((anchor, focus))
        else:
            accepted[skill] = (anchor, focus)
        used_sids.add(sid)
        para_counts[sec_idx] += 1
        total_accepted += 1

    if extra_factual:
        accepted["_extra_factual"] = extra_factual

    return accepted


def _format_numbered_passage(graph: DiscourseGraph) -> str:
    """Render `graph.sentence_pool` grouped by paragraph (with titled headings when present)."""
    by_para: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for sec_idx, sid, sent_text in graph.sentence_pool:
        by_para[sec_idx].append((sid, sent_text))

    named_titles = _get_named_section_titles(graph)
    blocks: List[str] = []
    for sec_idx in sorted(by_para.keys()):
        title = named_titles.get(sec_idx, "")
        header = f"Paragraph {sec_idx} [{title}]:" if title else f"Paragraph {sec_idx}:"
        lines = [header]
        for sid, sent_text in by_para[sec_idx]:
            lines.append(f"[{sid}] {sent_text}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def preselect_reading_anchors(
    graph: DiscourseGraph,
    *,
    count: int = 5,
    cefr_level: str = "B2",
    enable_llm_preselect: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Use a single batched JSON-mode LLM call to pre-select discourse anchor sentences.

    Auto-skips under PYTEST_CURRENT_TEST unless `enable_llm_preselect=True` is passed
    explicitly, matching `vocab_selection_rerank`. Any LLM failure or invalid item
    cleanly falls back to `{}` (or partial accepted skills) with zero data loss.
    """
    if enable_llm_preselect is False:
        return {}
    if enable_llm_preselect is None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return {}
        if not bool(config.get("enable_llm_reading_preselect", True)):
            return {}

    target_count = max(1, min(int(count), MAX_READING_QUESTIONS))
    if len(graph.sentence_pool) < 4:
        return {}

    target_skills = list(_BASE_SKILLS)
    if target_count >= 6:
        target_skills.append("pragmatic_inference")
    target_skills = target_skills[: min(target_count, 6)]

    num_paras = len({s[0] for s in graph.sentence_pool})
    named_titles = _get_named_section_titles(graph)
    max_per_para = max(2, math.ceil(target_count / num_paras)) if num_paras >= 3 else target_count
    spread_rule = ""
    if len(named_titles) >= 2 and num_paras >= target_count:
        spread_rule = (
            f"- Named-section spread: this passage has distinct titled sections; pick AT MOST 1 sentence "
            f"from any single named section, and spread your {target_count} selections across "
            f"{target_count} distinct paragraphs/sections.\n"
        )
    elif num_paras >= 3:
        min_distinct_paras = min(num_paras, max(3, min(target_count, 5) - 1))
        spread_rule = (
            f"- Paragraph spread: pick AT MOST {max_per_para} sentences from any single paragraph, "
            f"and spread your {target_count} selections across at least "
            f"{min_distinct_paras} distinct paragraphs.\n"
        )

    numbered_passage = _format_numbered_passage(graph)
    cefr_tag = (cefr_level or "B2").strip().upper()
    is_foundational_or_short = cefr_tag in ("A1", "A2") or (cefr_tag == "B1" and num_paras <= 4)
    if is_foundational_or_short:
        selection_directive = (
            f"Select up to {target_count} DISTINCT anchor sentences: pick 1 `macro_gist` "
            f"and {max(0, target_count - 1)} additional anchors defaulting to `factual_mechanism` "
            "(multiple `factual_mechanism` anchors are expected and encouraged).\n"
            "ONLY tag a sentence as `causal_chain`, `rhetorical_contrast`, `modality_hedging`, "
            "or `rhetorical_function` when that rhetorical relation is explicitly signaled in the "
            "text (e.g., explicit `because`/`so`/`therefore`, `but`/`however`/`although`, hedging "
            "modals/conditions). NEVER force a checklist of rhetorical skills on a short foundational passage.\n\n"
        )
    else:
        opt_prag = ", `pragmatic_inference`" if target_count >= 6 else ""
        selection_directive = (
            f"Select up to {target_count} DISTINCT anchor sentences: pick 1 `macro_gist` "
            f"and {max(0, target_count - 1)} additional anchors drawn from `factual_mechanism` "
            f"and whichever rhetorical skills (`causal_chain`, `rhetorical_contrast`, "
            f"`modality_hedging`, `rhetorical_function`{opt_prag}) are genuinely present in the text. "
            "Multiple `factual_mechanism` anchors are allowed when a rhetorical relation is absent.\n\n"
        )

    sys_prompt = (
        "You are an expert reading-assessment architect analyzing a CEFR "
        f"{cefr_tag} passage whose sentences are labeled with exact IDs like [S-1].\n"
        f"{selection_directive}"
        "Skill definitions:\n"
        "- macro_gist: central thesis/controlling idea framing the whole passage.\n"
        "- causal_chain: explicit or strongly implied cause-effect mechanism.\n"
        "- rhetorical_contrast: shift, paradox, tension, or misconception-vs-reality contrast.\n"
        "- factual_mechanism: key concrete process, mechanism, or specific factual claim.\n"
        "- modality_hedging: epistemic stance, qualification, condition, attribution, or strong claim.\n"
        "- pragmatic_inference: implicit presupposition or unstated logical entailment.\n"
        "- rhetorical_function: an illustrative example or anecdote used to support a point.\n\n"
        "Evidence-First Downgrade Rule:\n"
        "- NEVER force a sentence into `causal_chain`, `rhetorical_contrast`, `modality_hedging`, "
        "or `pragmatic_inference` if the passage does not genuinely express that rhetorical relation.\n"
        "- When a rhetorical relation is absent from the passage — or when selecting additional items "
        "beyond the core skills — use `factual_mechanism` (multiple `factual_mechanism` anchors are "
        "allowed) or `rhetorical_function` instead.\n\n"
        "Constraints:\n"
        "- Pick ONLY declarative sentences of at least 6 words (NEVER questions containing '?').\n"
        "- Copy `sentence_id` verbatim from the brackets (e.g. \"S-3\"), with ZERO duplicate IDs.\n"
        f"{spread_rule}"
        "- For each anchor, provide `focus_proposition`: a concise, self-contained summary "
        "(8-16 words, paraphrased in fresh words — NEVER copy 3+ consecutive words verbatim from "
        "the anchor sentence; NO dangling pronouns like starting with 'This/These/That/Those/It is').\n\n"
        'Return ONLY valid JSON: {"anchors": [{"skill": "...", "sentence_id": "S-...", '
        '"focus_proposition": "..."}]}'
    )

    user_prompt = (
        f"NUMBERED PASSAGE (CEFR {cefr_tag}, {num_paras} paragraphs):\n\n"
        f"{numbered_passage[:12000]}"
    )

    try:
        from librarian.llm import LLMClient

        llm = LLMClient()
        resp = llm.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            task_name="reading_anchor_preselect",
            json_mode=True,
        )
        if isinstance(resp, str):
            resp = json.loads(resp)
    except Exception as exc:
        logger.warning(f"LLM reading anchor pre-selection skipped (fallback to symbolic): {exc}")
        return {}

    if not isinstance(resp, dict):
        return {}

    accepted = validate_preselected_anchors(
        resp.get("anchors"),
        graph,
        count=target_count,
    )
    all_anchors = [v for k, v in accepted.items() if k != "_extra_factual"] + list(
        accepted.get("_extra_factual", [])
    )
    distinct_paras = len({v[0][0] for v in all_anchors})
    logger.info(
        f"🎯 Neuro reading pre-selection accepted {len(all_anchors)}/{target_count} anchors "
        f"across {distinct_paras} paragraphs"
    )
    return accepted


__all__ = [
    "preselect_reading_anchors",
    "validate_preselected_anchors",
]
