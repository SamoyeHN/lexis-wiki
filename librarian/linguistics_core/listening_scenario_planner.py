"""Stage 1 Slim Neuro-Symbolic Listening Scenario Planner.

Translates a unit's macro thematic topic (or custom scenario) into a concrete
everyday micro-scene with Bait -> Real Key twists, leaving turn pacing
(Light/Heavy Turn Alternation) and dialogue generation to Stage 2.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_LECTURE_SETTING_RE = re.compile(
    r"\b(?:lecture|presentation|seminar|panel\s+discussion|academic\s+report|"
    r"explaining\s+the\s+science|keynote|symposium|speech)\b",
    re.IGNORECASE,
)

_CEFR_PER_TURN_WORD_CAP = {
    "A1": 18,
    "A2": 18,
    "B1": 24,
    "B2": 30,
    "C1": 30,
    "C2": 32,
}


def get_cefr_turn_word_cap(cefr_level: str) -> int:
    """Return the maximum recommended words per dialogue turn for a CEFR level."""
    tag = str(cefr_level or "B2").strip().upper()
    return _CEFR_PER_TURN_WORD_CAP.get(tag, 30)


def validate_listening_scenario_plan(
    raw_plan: Any,
    speaker_1_name: str,
    speaker_2_name: str,
    cefr_level: str = "B2",
) -> Optional[Dict[str, Any]]:
    """Validate and normalize Stage 1 LLM scenario JSON; return None if unusable."""
    if not isinstance(raw_plan, dict):
        return None

    title = str(raw_plan.get("title") or "").strip()
    setting = str(raw_plan.get("everyday_setting") or "").strip()
    goal = str(raw_plan.get("practical_goal") or "").strip()
    s1_role = str(raw_plan.get("speaker_1_role") or "Friend").strip()
    s2_role = str(raw_plan.get("speaker_2_role") or "Friend").strip()
    if not title or not setting or not goal:
        return None
    if _LECTURE_SETTING_RE.search(f"{title} {setting} {goal}"):
        return None

    raw_shifts = raw_plan.get("bait_and_shifts")
    if not isinstance(raw_shifts, list):
        return None
    shifts: List[Dict[str, str]] = []
    for sh in raw_shifts[:2]:
        if not isinstance(sh, dict):
            continue
        bait = str(sh.get("bait") or "").strip()
        real_key = str(sh.get("real_key") or "").strip()
        if bait and real_key:
            shifts.append({"bait": bait, "real_key": real_key})
    if not shifts:
        return None

    s1 = (speaker_1_name or "Speaker 1").strip()
    s2 = (speaker_2_name or "Speaker 2").strip()
    raw_turns = raw_plan.get("turn_plan")
    turns: List[Dict[str, Any]] = []
    if isinstance(raw_turns, list) and 6 <= len(raw_turns) <= 10:
        for idx, t in enumerate(raw_turns):
            if not isinstance(t, dict):
                turns = []
                break
            move = str(t.get("move") or "").strip()
            intent = str(t.get("intent") or "").strip()
            if not move or not intent:
                turns = []
                break
            turns.append(
                {
                    "turn": idx + 1,
                    "speaker": s1 if idx % 2 == 0 else s2,
                    "move": move,
                    "intent": intent,
                }
            )

    return {
        "title": title,
        "everyday_setting": setting,
        "speaker_1_role": s1_role,
        "speaker_2_role": s2_role,
        "practical_goal": goal,
        "bait_and_shifts": shifts,
        "turn_plan": turns,
        "cefr_level": str(cefr_level or "B2").strip().upper(),
    }


def plan_listening_scenario(
    thematic_topic: str,
    vocab_words: List[str],
    cefr_level: str,
    speaker_1_name: str,
    speaker_2_name: str,
    target_count: int = 5,
    enable_llm: bool = True,
    custom_scenario: str = "",
) -> Optional[Dict[str, Any]]:
    """Run Stage 1 LLM planner to design an everyday micro-scene."""
    if not enable_llm:
        return None

    cefr_tag = str(cefr_level or "B2").strip().upper()
    s1 = (speaker_1_name or "Aria").strip()
    s2 = (speaker_2_name or "Ryan").strip()
    word_cap = get_cefr_turn_word_cap(cefr_tag)
    custom_sc = str(custom_scenario or "").strip()

    sys_prompt = (
        "You are an expert ESL Listening Curriculum Designer. Translate an abstract textbook unit theme "
        "into a concrete, relatable EVERYDAY micro-scene between two ordinary people.\n\n"
        "Strict Rules:\n"
        "1. NEVER design a lecture, presentation, seminar, academic report, or two people explaining science.\n"
        "2. Ground the conversation in a specific everyday problem or decision (e.g. roommates checking a bill, "
        "friends sorting recycling, planning a trip, returning a broken item) tied to the unit theme.\n"
        "3. Design 1-2 natural 'bait_and_shifts' where an initial assumption/plan ('bait') is corrected or "
        "revised to a 'real_key' — these create authentic listening comprehension traps.\n"
        f"4. Keep the scene lively and practical for CEFR {cefr_tag} (Stage 2 turns will be <= {word_cap} words).\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"title": "...", "everyday_setting": "...", "speaker_1_role": "...", "speaker_2_role": "...", '
        '"practical_goal": "...", "bait_and_shifts": [{"bait": "...", "real_key": "..."}]}'
    )

    custom_block = (
        f"REQUIRED CUSTOM SCENARIO / TOPIC (must center the conversation on this): {custom_sc}\n\n"
        if custom_sc
        else ""
    )
    user_prompt = (
        f"UNIT THEME & CONTEXT (CEFR {cefr_tag}, {target_count} questions to follow):\n"
        f"{thematic_topic[:1500]}\n\n"
        f"{custom_block}"
        f"SPEAKERS: {s1} (Turn 1, 3, 5...) and {s2} (Turn 2, 4, 6...)"
    )

    try:
        from librarian.llm import LLMClient

        llm = LLMClient()
        resp = llm.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            task_name="listening_scenario_plan",
            json_mode=True,
        )
        if isinstance(resp, str):
            resp = json.loads(resp)
    except Exception as exc:
        logger.warning(f"Stage 1 listening scenario planner skipped (fallback to legacy): {exc}")
        return None

    validated = validate_listening_scenario_plan(
        resp,
        speaker_1_name=s1,
        speaker_2_name=s2,
        cefr_level=cefr_tag,
    )
    if validated:
        logger.info(
            f"🎯 Neuro listening scenario planned: '{validated['title']}' "
            f"({len(validated['bait_and_shifts'])} shifts)"
        )
    return validated


def render_slim_listening_blueprint(
    plan: Dict[str, Any],
    speaker_1_name: str,
    speaker_2_name: str,
    cefr_level: str = "B2",
    target_count: int = 5,
    vocab_words: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compile a validated Stage 1 plan into Stage 2 prompt blocks and balanced question slots."""
    cefr_tag = str(cefr_level or plan.get("cefr_level") or "B2").strip().upper()
    word_cap = get_cefr_turn_word_cap(cefr_tag)
    s1 = (speaker_1_name or "Aria").strip()
    s2 = (speaker_2_name or "Ryan").strip()
    shifts = list(plan.get("bait_and_shifts") or [])
    turn_guide = "8 turns" if cefr_tag in ("A1", "A2", "B1") else "8 to 10 turns"
    n_turns = 8 if cefr_tag in ("A1", "A2", "B1") else 10

    lines: List[str] = [
        f"### EVERYDAY MICRO-SCENE & PACING (CEFR {cefr_tag}) ###",
        f"- **Suggested Title**: {plan['title']}",
        f"- **Everyday Setting**: {plan['everyday_setting']}",
        f"- **Speaker Roles**: `{s1}` ({plan['speaker_1_role']}) & `{s2}` ({plan['speaker_2_role']})",
        f"- **Practical Goal**: {plan['practical_goal']}",
        f"- **Recommended Length & Cap**: Write {turn_guide} alternating between `{s1}` and `{s2}`. Keep EVERY turn <= **{word_cap} words**.",
        "- **Light/Heavy Turn Alternation & Spoken Breathing Room**: Vary turn lengths naturally! Mix **3–4 brief Light Turns** (4–10 words of genuine surprise, quick pushback, or short follow-up questions) with fuller **Heavy Turns** (carrying facts, reasoning, or `Bait -> Real Key` shifts). Do NOT pack every turn with heavy information.",
    ]

    lines.append("\n### BUILT-IN BAIT -> REAL KEY COMPREHENSION SHIFTS ###")
    for idx, sh in enumerate(shifts, 1):
        lines.append(
            f"- **Shift {idx}**: Initial assumption/plan (*Bait*): {sh['bait']} -> Revised truth (*Real Key*): {sh['real_key']}"
        )

    if target_count <= 3:
        cat_cycle = ["Main Idea", "Detail", "Inference"]
    elif target_count == 4:
        cat_cycle = ["Main Idea", "Detail", "Inference", "Detail"]
    else:
        cat_cycle = ["Main Idea", "Detail", "Inference", "Detail", "Inference"]

    idx_pool = [0, 1, 2, 3]
    questions: List[Dict[str, Any]] = []
    lines.append(f"\n### QUESTION BLUEPRINTS ({target_count} ITEMS) ###")

    for q_idx in range(target_count):
        cat = cat_cycle[q_idx % len(cat_cycle)]
        ans_idx = idx_pool[(q_idx * 3 + 1) % 4]
        ans_letter = chr(65 + ans_idx)
        if cat == "Main Idea":
            focus = "Summarize the speakers' shared everyday situation, problem, or main outcome."
            anchor_turn = "Whole Dialogue"
        elif q_idx == 1 and shifts:
            focus = f"Test comprehension of Shift 1 (Bait: {shifts[0]['bait']} -> Real Key: {shifts[0]['real_key']})."
            anchor_turn = f"Turns 2–{min(5, n_turns)}"
        elif cat == "Inference" and len(shifts) >= 2 and q_idx >= 3:
            focus = f"Infer the speakers' attitude or decision based on Shift 2 ({shifts[1]['real_key']})."
            anchor_turn = f"Turns {max(3, n_turns - 3)}–{n_turns}"
        elif cat == "Detail":
            t_focus = min(n_turns, max(2, (q_idx * 2) % n_turns + 1))
            focus = f"Test a concrete detail, condition, or reason established around Turn {t_focus}."
            anchor_turn = f"Turn {t_focus}"
        else:
            focus = "Infer the final agreed next step, attitude, or practical conclusion."
            anchor_turn = f"Turns {max(1, n_turns - 1)}–{n_turns}"

        q_block = (
            f"#### Question {q_idx + 1} Blueprint ####\n"
            f"- Focus ({anchor_turn}): *{focus}*\n"
            f"- Required Category (`category`): `{cat}` | Prescribed Correct Answer Index (`correct_answer_index`): `{ans_idx}` (Option {ans_letter})\n"
            f"- Distractor Traps: Rejected Bait option / Speaker Attribution Swap / Condition or Scope Shift / Plausible Unmentioned Detail"
        )
        lines.append("\n" + q_block)
        questions.append(
            {
                "item_index": q_idx + 1,
                "anchor_turn": anchor_turn,
                "target_skill": cat,
                "correct_answer_index": ans_idx,
                "micro_task_block": q_block,
            }
        )

    return {
        "combined_prompt_block": "\n".join(lines),
        "questions": questions,
        "turn_specs": [],
        "scenario_plan": plan,
        "cefr_level": cefr_tag,
        "per_turn_word_cap": word_cap,
    }
