"""Unit tests for decoupled Listening Stage 2 (2a dialogue, 2b MCQ, 2c key expressions + 0-token turn grounding)."""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List

import pytest

from librarian.evaluator_core.log_auditor import LogEvaluator
from librarian.linguistics_core.listening_scenario_planner import (
    generate_decoupled_listening_quiz,
    ground_key_expressions_0token,
    render_slim_listening_blueprint,
)


def _sample_script() -> List[Dict[str, str]]:
    return [
        {"speaker": "Harper", "text": "The ten-day forecast looks clear, so let's book the heaters."},
        {"speaker": "Easton", "text": "Wait, really?"},
        {"speaker": "Easton", "text": "A ten-day outlook is basically a coin toss."},
        {"speaker": "Harper", "text": "Good point. Let's move it to Sunday instead."},
        {"speaker": "Easton", "text": "Sounds like a plan."},
        {"speaker": "Harper", "text": "Hold on, the radar shows a storm cell moving in fast."},
    ]


def _sample_bp() -> Dict[str, Any]:
    plan = {
        "title": "The Ruined Garden Party",
        "everyday_setting": "Two friends planning an outdoor dinner",
        "speaker_1_role": "Host",
        "speaker_2_role": "Friend",
        "practical_goal": "Decide whether to hold the party outdoors",
        "bait_and_shifts": [
            {"bait": "Book heaters for Saturday", "real_key": "Move indoors due to radar storm cell"}
        ],
        "turn_plan": [],
        "cefr_level": "B2",
    }
    return render_slim_listening_blueprint(
        plan, speaker_1_name="Harper", speaker_2_name="Easton", cefr_level="B2", target_count=2
    )


def _sample_kwargs() -> Dict[str, Any]:
    return {
        "cefr_level": "B2",
        "speaker_1_name": "Harper",
        "speaker_2_name": "Easton",
        "speaker_1_gender": "female",
        "speaker_2_gender": "male",
        "speaker_1_accent": "Accent: British",
        "speaker_2_accent": "Accent: American",
        "dialogue_style_guidance": "Natural spoken discussion.",
        "question_stem_guidance": "Clear question stems.",
        "option_complexity_guidance": "6 to 12 words",
    }


def test_ground_key_expressions_0token_dedupes_normalizes_and_drops_hallucinations():
    script = _sample_script()
    raw = [
        {"expression": "coin toss", "category": "phrase", "meaning": "a random guess"},
        {"expression": "COIN TOSS", "category": "phrase", "meaning": "duplicate"},
        {"expression": "Sounds like a plan.", "category": "pattern", "meaning": "I agree"},
        {"expression": "radar", "category": "unknown_cat", "meaning": "weather detection system"},
        {"expression": "not in dialogue at all", "category": "phrase", "meaning": "hallucinated"},
        {"expression": "   ", "category": "word", "meaning": "blank"},
    ]
    grounded = ground_key_expressions_0token(raw, script)
    assert len(grounded) == 3
    assert grounded[0] == {"expression": "coin toss", "category": "phrase", "meaning": "a random guess", "turn": 3}
    assert grounded[1]["turn"] == 5
    assert grounded[1]["category"] == "pattern"
    assert grounded[2]["turn"] == 6
    assert grounded[2]["category"] == "phrase"


class _FakeLLMClient:
    def __init__(self, script_override=None, questions_override=None):
        self.calls: List[str] = []
        self._lock = threading.Lock()
        self.script_override = script_override
        self.questions_override = questions_override

    def chat(self, messages, task_name="", json_mode=False, **kwargs):
        with self._lock:
            self.calls.append(task_name)
        if task_name == "listening_dialogue_script":
            return {
                "title": "Garden Party Plan",
                "topic": "Checking the weather forecast",
                "speaker_1_role": "Host",
                "speaker_2_role": "Friend",
                "script": self.script_override if self.script_override is not None else _sample_script(),
            }
        if task_name == "listening_quiz_mcq":
            qs = (
                self.questions_override
                if self.questions_override is not None
                else [
                    {
                        "question": "What are Harper and Easton discussing?",
                        "options": ["Party plans", "Buying a car", "Booking a flight", "Renting an office"],
                        "correct_answer_index": 0,
                        "category": "Main Idea",
                        "explanation": "Option A matches their discussion about the garden party.",
                    }
                ]
            )
            return {"questions": qs}
        if task_name == "listening_key_expressions":
            return {
                "key_expressions": [
                    {"expression": "coin toss", "category": "phrase", "meaning": "random guess"},
                    {"expression": "Wait, really?", "category": "pattern", "meaning": "express surprise"},
                    {"expression": "fake idiom", "category": "phrase", "meaning": "should be dropped"},
                ]
            }
        raise AssertionError(f"Unexpected task_name: {task_name}")


@pytest.mark.parametrize("max_parallel", [1, 2])
def test_generate_decoupled_listening_quiz_schema_and_tasks(max_parallel: int):
    fake = _FakeLLMClient()
    result = generate_decoupled_listening_quiz(
        _sample_bp(), _sample_kwargs(), target_count=2, llm_client=fake, max_parallel=max_parallel
    )
    assert result is not None
    assert set(fake.calls) == {
        "listening_dialogue_script",
        "listening_quiz_mcq",
        "listening_key_expressions",
    }
    assert fake.calls[0] == "listening_dialogue_script"
    for key in (
        "title", "topic", "speaker_1", "speaker_2",
        "speaker_1_gender", "speaker_2_gender",
        "speaker_1_role", "speaker_2_role",
        "speaker_1_accent", "speaker_2_accent",
        "script", "key_expressions", "questions",
    ):
        assert key in result
    assert len(result["script"]) == 6
    assert len(result["key_expressions"]) == 2
    assert result["key_expressions"][0]["turn"] == 3
    assert result["key_expressions"][1]["turn"] == 2
    assert len(result["questions"]) == 1


def test_generate_decoupled_listening_quiz_fallbacks_cleanly():
    short_script_client = _FakeLLMClient(script_override=[{"speaker": "Harper", "text": "Hi"}, {"speaker": "Easton", "text": "Hey"}])
    assert generate_decoupled_listening_quiz(_sample_bp(), _sample_kwargs(), llm_client=short_script_client) is None

    empty_q_client = _FakeLLMClient(questions_override=[])
    assert generate_decoupled_listening_quiz(_sample_bp(), _sample_kwargs(), llm_client=empty_q_client) is None


@pytest.mark.parametrize(
    "task_name,payload",
    [
        ("listening_dialogue_script", {"script": [{"speaker": "A", "text": "Hi there"}]}),
        ("listening_quiz_mcq", {"questions": [{"question": "Q?", "options": ["a", "b", "c", "d"], "correct_answer_index": 0}]}),
        ("listening_key_expressions", {"key_expressions": [{"expression": "hi", "category": "word", "meaning": "greeting"}]}),
    ],
)
def test_log_auditor_whitelists_decoupled_listening_tasks(task_name: str, payload: Dict[str, Any]):
    res = LogEvaluator.evaluate_log({
        "log_name": f"{task_name}.log",
        "task": f"{task_name}_JSON_MODE",
        "model": "test_model",
        "status": "SUCCESS",
        "parsed_json": payload,
        "raw_response": json.dumps(payload),
    })
    assert res["task_type"] == task_name
    assert res["composite_score"] == 100.0
    assert res["flags"] == []
    assert res["status"] == "SUCCESS"
