"""Stage 1 Slim Neuro-Symbolic Listening Scenario Planner.

Translates a unit's macro thematic topic and vocabulary into a concrete everyday
micro-scene with Bait -> Real Key twists, dynamic turn intents, and a tailored
spoken toolkit, leaving dialogue generation and Act II cue extraction to Stage 2.
"""

from __future__ import annotations

import json
import logging
import os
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

    raw_turns = raw_plan.get("turn_plan")
    if not isinstance(raw_turns, list) or not (6 <= len(raw_turns) <= 10):
        return None

    s1 = (speaker_1_name or "Speaker 1").strip()
    s2 = (speaker_2_name or "Speaker 2").strip()
    turns: List[Dict[str, Any]] = []
    for idx, t in enumerate(raw_turns):
        if not isinstance(t, dict):
            return None
        move = str(t.get("move") or "").strip()
        intent = str(t.get("intent") or "").strip()
        if not move or not intent:
            return None
        expected_speaker = s1 if idx % 2 == 0 else s2
        turns.append(
            {
                "turn": idx + 1,
                "speaker": expected_speaker,
                "move": move,
                "intent": intent,
            }
        )

    raw_toolkit = raw_plan.get("spoken_toolkit")
    toolkit: List[str] = []
    if isinstance(raw_toolkit, list):
        for ph in raw_toolkit:
            p_s = str(ph or "").strip()
            if p_s and len(p_s.split()) <= 8 and p_s not in toolkit:
                toolkit.append(p_s)

    return {
        "title": title,
        "everyday_setting": setting,
        "speaker_1_role": s1_role,
        "speaker_2_role": s2_role,
        "practical_goal": goal,
        "bait_and_shifts": shifts,
        "turn_plan": turns,
        "spoken_toolkit": toolkit[:10],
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
    turn_target = "8" if cefr_tag in ("A1", "A2", "B1") else "8 to 10"
    word_cap = get_cefr_turn_word_cap(cefr_tag)
    custom_sc = str(custom_scenario or "").strip()

    sys_prompt = (
        "You are an expert ESL Listening Curriculum Designer. Translate an abstract textbook unit theme "
        "into a concrete, relatable EVERYDAY micro-scene between two ordinary people.\n\n"
        "Strict Rules:\n"
        "1. NEVER design a lecture, presentation, seminar, academic report, or two people explaining science.\n"
        "2. Ground the conversation in a specific everyday problem or decision (e.g. roommates checking a bill, "
        "friends sorting recycling, planning a commute, fixing a gadget) tied to the unit theme.\n"
        "3. Design 1-2 natural 'bait_and_shifts' where an initial assumption/plan ('bait') is corrected or "
        "revised to a 'real_key' — these create authentic listening comprehension traps.\n"
        f"4. Design {turn_target} alternating turns between {s1} (odd turns) and {s2} (even turns). "
        "Each turn's 'intent' must describe a short communicative action (not a scripted English quote), "
        "and Turn N+1 MUST directly respond to any question or proposal in Turn N.\n"
        f"5. Target dialogue turns will be <= {word_cap} words each at CEFR {cefr_tag} — keep the scene lively and practical.\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"title": "...", "everyday_setting": "...", "speaker_1_role": "...", "speaker_2_role": "...", '
        '"practical_goal": "...", "bait_and_shifts": [{"bait": "...", "real_key": "..."}], '
        '"turn_plan": [{"turn": 1, "speaker": "...", "move": "...", "intent": "..."}]}'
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
            f"({len(validated['turn_plan'])} turns, {len(validated['bait_and_shifts'])} shifts)"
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
    turns = list(plan.get("turn_plan") or [])
    shifts = list(plan.get("bait_and_shifts") or [])
    toolkit = list(plan.get("spoken_toolkit") or [])

    lines: List[str] = [
        f"### EVERYDAY MICRO-SCENE (CEFR {cefr_tag}) ###",
        f"- **Suggested Title**: {plan['title']}",
        f"- **Everyday Setting**: {plan['everyday_setting']}",
        f"- **Speaker Roles**: `{s1}` ({plan['speaker_1_role']}) & `{s2}` ({plan['speaker_2_role']})",
        f"- **Practical Goal**: {plan['practical_goal']}",
        f"- **Strict Anti-Lecture Turn Cap**: Keep EVERY turn natural, spoken, and <= **{word_cap} words** (use natural contractions; zero essay or lecture monologues).",
    ]

    lines.append("\n### BUILT-IN BAIT -> REAL KEY COMPREHENSION SHIFTS ###")
    for idx, sh in enumerate(shifts, 1):
        lines.append(f"- **Shift {idx}**: Initial assumption/plan (*Bait*): {sh['bait']} -> Revised truth (*Real Key*): {sh['real_key']}")

    lines.append("\n### DYNAMIC TURN INTENT PLAN (ANSWER EVERY QUESTION IN THE NEXT TURN) ###")
    turn_specs: List[Dict[str, Any]] = []
    for t in turns:
        t_num = int(t["turn"])
        spk = t["speaker"]
        mv = t["move"]
        intent = t["intent"]
        lines.append(f"- **Turn {t_num} ({spk} — {mv})**: {intent}")
        turn_specs.append(
            {
                "turn_number": t_num,
                "speaker": spk,
                "move_name": mv,
                "pragmatic_function": intent,
                "recommended_chunks": [],
                "optional_expressions": [],
            }
        )

    # Balanced category + correct_answer_index assignment
    if target_count <= 3:
        cat_cycle = ["Main Idea", "Detail", "Inference"]
    elif target_count == 4:
        cat_cycle = ["Main Idea", "Detail", "Inference", "Detail"]
    else:
        cat_cycle = ["Main Idea", "Detail", "Inference", "Detail", "Inference"]

    idx_pool = [0, 1, 2, 3]
    n_turns = max(len(turns), 1)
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
        "turn_specs": turn_specs,
        "scenario_plan": plan,
        "cefr_level": cefr_tag,
        "per_turn_word_cap": word_cap,
    }
