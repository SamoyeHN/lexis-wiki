"""Stage 1 Slim Neuro-Symbolic Listening Scenario Planner.

Translates a unit's macro thematic topic (or custom scenario) into a concrete
everyday micro-scene with Bait -> Real Key twists, leaving turn pacing
(Light/Heavy Turn Alternation) and dialogue generation to Stage 2.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
        f"SPEAKERS: {s1} and {s2}"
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


def _norm_ws_lower(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def ground_key_expressions_0token(
    raw_exprs: Any,
    script: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Deterministically resolve 1-based turn index for verbatim expressions; drop hallucinations."""
    if not isinstance(raw_exprs, list) or not isinstance(script, list) or not script:
        return []
    valid_cats = {"word", "phrase", "pattern"}
    kept: List[Dict[str, Any]] = []
    seen = set()
    for item in raw_exprs:
        if not isinstance(item, dict):
            continue
        expr = str(item.get("expression") or "").strip()
        if not expr:
            continue
        expr_norm = _norm_ws_lower(expr)
        if expr_norm in seen:
            continue
        matched_turn: Optional[int] = None
        for idx, turn in enumerate(script, 1):
            if not isinstance(turn, dict):
                continue
            if expr_norm in _norm_ws_lower(str(turn.get("text") or "")):
                matched_turn = idx
                break
        if matched_turn is None:
            continue
        cat = str(item.get("category") or "phrase").strip().lower()
        if cat not in valid_cats:
            cat = "phrase"
        seen.add(expr_norm)
        kept.append(
            {
                "expression": expr,
                "category": cat,
                "meaning": str(item.get("meaning") or "").strip(),
                "turn": matched_turn,
            }
        )
    return kept


def _format_numbered_script(script: List[Dict[str, Any]]) -> str:
    return "\n".join(
        f"[Turn {idx}] {t.get('speaker', '')}: {t.get('text', '')}"
        for idx, t in enumerate(script, 1)
        if isinstance(t, dict)
    )


def generate_decoupled_listening_quiz(
    listening_bp: Dict[str, Any],
    prompt_kwargs: Dict[str, Any],
    target_count: int = 5,
    llm_client: Any = None,
    max_parallel: int = 1,
) -> Optional[Dict[str, Any]]:
    """Execute decoupled Listening Stage 2:
    - 2a (`listening_dialogue_script`): pure everyday spoken dialogue
    - 2b (`listening_quiz_mcq`): pure MCQ grounded in the locked script
    - 2c (`listening_key_expressions`): pure verbatim expression extraction + 0-token turn grounding
    Returns a merged dict matching `ListeningQuiz` schema, or None to trigger monolithic fallback.
    """
    plan = listening_bp.get("scenario_plan") if isinstance(listening_bp, dict) else None
    if not isinstance(plan, dict):
        return None

    client = llm_client
    if client is None:
        from librarian.llm import llm as _default_llm

        client = _default_llm

    cefr = str(prompt_kwargs.get("cefr_level") or listening_bp.get("cefr_level") or "B2").strip().upper()
    word_cap = int(listening_bp.get("per_turn_word_cap") or get_cefr_turn_word_cap(cefr))
    s1 = str(prompt_kwargs.get("speaker_1_name") or "Aria").strip()
    s2 = str(prompt_kwargs.get("speaker_2_name") or "Ryan").strip()
    g1 = str(prompt_kwargs.get("speaker_1_gender") or "female").strip()
    g2 = str(prompt_kwargs.get("speaker_2_gender") or "male").strip()
    a1 = str(prompt_kwargs.get("speaker_1_accent") or "Accent: British").strip()
    a2 = str(prompt_kwargs.get("speaker_2_accent") or "Accent: American").strip()
    dialogue_style = str(prompt_kwargs.get("dialogue_style_guidance") or "").strip()
    stem_guidance = str(prompt_kwargs.get("question_stem_guidance") or "").strip()
    opt_guidance = str(prompt_kwargs.get("option_complexity_guidance") or "").strip()

    combined = str(listening_bp.get("combined_prompt_block") or "")
    scene_part, sep, q_bp_part = combined.partition("### QUESTION BLUEPRINTS")
    q_bp_block = f"{sep}{q_bp_part}" if sep else combined

    def _invoke_json(system: str, user: str, task_name: str) -> Dict[str, Any]:
        resp = client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            task_name=task_name,
            json_mode=True,
        )
        if isinstance(resp, str):
            resp = json.loads(resp)
        return resp if isinstance(resp, dict) else {}

    # Stage 2a: Pure Dialogue Script
    sys_2a = (
        f"You are an expert ESL Audio Script Writer crafting natural, authentic CEFR {cefr} "
        "everyday spoken dialogues. Focus 100% on conversational realism, pacing, and character voice."
    )
    user_2a = (
        f"Write ONLY the spoken dialogue between `{s1}` ({plan.get('speaker_1_role', 'Friend')}) "
        f"and `{s2}` ({plan.get('speaker_2_role', 'Friend')}).\n\n"
        f"{scene_part.strip()}\n\n"
        "STRICT SPOKEN-REALISM RULES:\n"
        "- **Light/Heavy Turn Alternation**: Mix **3–4 brief Light Turns** (2–8 words of real reaction, surprise, or quick follow-up) "
        "with fuller **Heavy Turns** (facts, reasoning, or `Bait -> Real Key` pivots). Never make every turn the same length.\n"
        "- **Strict Turn Uptake**: Every question, suggestion, or surprise in Turn N must be directly reacted to in Turn N+1.\n"
        f"- **Per-turn word cap**: EVERY turn <= **{word_cap} words**. Use natural contractions (`I'm`, `don't`, `that's`). No lectures!\n"
        f"- **Speakers**: Use ONLY `\"{s1}\"` and `\"{s2}\"`, alternating naturally (never 3+ consecutive turns by the same speaker).\n"
        f"- **Curriculum Style**: {dialogue_style}\n\n"
        'Return ONLY valid JSON: {"title": "...", "topic": "...", "speaker_1_role": "...", '
        '"speaker_2_role": "...", "script": [{"speaker": "...", "text": "..."}]}'
    )
    try:
        r_2a = _invoke_json(sys_2a, user_2a, "listening_dialogue_script")
    except Exception as exc:
        logger.warning(f"Stage 2a listening_dialogue_script failed (fallback to monolithic): {exc}")
        return None

    raw_script = r_2a.get("script")
    script = [
        {"speaker": str(t.get("speaker") or "").strip(), "text": str(t.get("text") or "").strip()}
        for t in (raw_script if isinstance(raw_script, list) else [])
        if isinstance(t, dict) and str(t.get("speaker") or "").strip() and str(t.get("text") or "").strip()
    ]
    if len(script) < 4:
        logger.warning(f"Stage 2a listening_dialogue_script returned too few turns ({len(script)}); falling back.")
        return None

    numbered_script = _format_numbered_script(script)

    # Stage 2b: Pure MCQ from locked script
    sys_2b = (
        f"You are an expert ESL Listening Assessment Designer creating CEFR {cefr} "
        "multiple-choice questions strictly grounded in a finalized dialogue transcript."
    )
    user_2b = (
        f"LOCKED DIALOGUE TRANSCRIPT:\n{numbered_script}\n\n"
        f"{q_bp_block.strip()}\n\n"
        "STRICT ASSESSMENT RULES:\n"
        f"- Generate EXACTLY {target_count} questions obeying each item's `category` and `correct_answer_index`.\n"
        f"- Refer to speakers by actual names (`{s1}` and `{s2}`), NEVER 'Turn X', 'Speaker 1', or 'Speaker 2'.\n"
        f"- Question stem guidance: {stem_guidance}\n"
        f"- Option complexity: {opt_guidance}. Provide 4 concise, parallel options.\n"
        "- Correct answer must be unambiguously supported by the locked transcript (paraphrase naturally; avoid copying 5+ consecutive words verbatim).\n"
        "- 3 plausible distractors grounded in the dialogue (rejected Bait, speaker swap, scope/condition shift, or plausible unmentioned detail; zero absurd giveaways).\n"
        "- `explanation`: contrast why the prescribed `Option A/B/C/D` is right and the other 3 are wrong.\n\n"
        'Return ONLY valid JSON: {"questions": [{"question": "...", "options": ["...", "...", "...", "..."], '
        '"correct_answer_index": 0, "category": "Main Idea|Detail|Inference", "explanation": "..."}]}'
    )

    # Stage 2c: Pure key_expressions extraction + 0-token turn grounding
    sys_2c = (
        f"You are an expert ESL Spoken English Coach extracting high-value spoken expressions "
        f"verbatim from a finalized CEFR {cefr} dialogue transcript."
    )
    user_2c = (
        f"LOCKED DIALOGUE TRANSCRIPT:\n{numbered_script}\n\n"
        "Extract 5 to 8 high-value spoken vocabulary items, idioms/phrases, or conversational sentence patterns "
        "that appear **VERBATIM** in the dialogue above (mixing `word`, `phrase`, and `pattern`).\n"
        "- Do NOT output turn numbers (Python will ground turn indices deterministically).\n"
        "- Every `expression` MUST be copied character-for-character from a speaker's line above.\n\n"
        'Return ONLY valid JSON: {"key_expressions": [{"expression": "...", "category": "word|phrase|pattern", "meaning": "..."}]}'
    )

    def _run_2b() -> Dict[str, Any]:
        return _invoke_json(sys_2b, user_2b, "listening_quiz_mcq")

    def _run_2c() -> Dict[str, Any]:
        return _invoke_json(sys_2c, user_2c, "listening_key_expressions")

    r_2b: Dict[str, Any] = {}
    r_2c: Dict[str, Any] = {}
    if int(max_parallel or 1) >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_2b = pool.submit(_run_2b)
            f_2c = pool.submit(_run_2c)
            try:
                r_2b = f_2b.result()
            except Exception as exc:
                logger.warning(f"Stage 2b listening_quiz_mcq failed (fallback to monolithic): {exc}")
                return None
            try:
                r_2c = f_2c.result()
            except Exception as exc:
                logger.warning(f"Stage 2c listening_key_expressions failed (continuing with empty expressions): {exc}")
                r_2c = {}
    else:
        try:
            r_2b = _run_2b()
        except Exception as exc:
            logger.warning(f"Stage 2b listening_quiz_mcq failed (fallback to monolithic): {exc}")
            return None
        try:
            r_2c = _run_2c()
        except Exception as exc:
            logger.warning(f"Stage 2c listening_key_expressions failed (continuing with empty expressions): {exc}")
            r_2c = {}

    questions = r_2b.get("questions") if isinstance(r_2b.get("questions"), list) else []
    if not questions:
        logger.warning("Stage 2b listening_quiz_mcq returned empty questions; falling back.")
        return None

    grounded_exprs = ground_key_expressions_0token(r_2c.get("key_expressions"), script)
    return {
        "title": str(r_2a.get("title") or plan.get("title") or "").strip(),
        "topic": str(r_2a.get("topic") or plan.get("practical_goal") or plan.get("title") or "").strip(),
        "speaker_1": s1,
        "speaker_2": s2,
        "speaker_1_gender": g1,
        "speaker_2_gender": g2,
        "speaker_1_role": str(r_2a.get("speaker_1_role") or plan.get("speaker_1_role") or "").strip(),
        "speaker_2_role": str(r_2a.get("speaker_2_role") or plan.get("speaker_2_role") or "").strip(),
        "speaker_1_accent": a1,
        "speaker_2_accent": a2,
        "script": script,
        "key_expressions": grounded_exprs,
        "questions": questions,
    }
