"""Unit tests for the Pure Grammar MCQ quiz modality (`lexis quiz <Unit> -t grammar`)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from librarian.command_spec import QUIZ_TEMPLATE_KEYS
from librarian.evaluator_core.log_auditor import LogEvaluator
from librarian.linguistics_core.quiz_grammar_mcq import (
    filter_mcq_suitable_grammar,
    generate_grammar_mcq_quiz,
    parse_grammar_items_for_mcq,
)


def test_grammar_template_registered_in_command_spec():
    assert "grammar" in QUIZ_TEMPLATE_KEYS


def test_parse_grammar_items_for_mcq_supports_list_and_markdown():
    md = (
        "## [[Fronted Negative Inversion]]\n"
        "- **Quote**: Seldom do we see such precision.\n"
        "- **Pattern Formula**: [Negative Adv] + [aux/be] + [S] + [VP]\n"
        "- **Common Mistakes**: Failing to invert auxiliary and subject.\n\n"
        "## [[Parenthetical Emdash Interruption]]\n"
        "- **Pattern Formula**: [Main 1] -- [Clause] -- [Main 2]\n"
        "- **Common Mistakes**: Using commas instead of dashes, causing punctuation confusion.\n"
    )
    items = parse_grammar_items_for_mcq(md)
    assert len(items) == 2
    assert items[0]["syntax_topic"] == "Fronted Negative Inversion"
    assert items[0]["pattern_formula"] == "[Negative Adv] + [aux/be] + [S] + [VP]"
    assert items[0]["quote"] == "Seldom do we see such precision."

    from_list = parse_grammar_items_for_mcq([
        {"syntax_topic": "Cleft Focus", "pattern_formula": "It + be + X + that", "common_mistakes": "Wrong rel pronoun"}
    ])
    assert len(from_list) == 1
    assert from_list[0]["syntax_topic"] == "Cleft Focus"


class _FakeGrammarLLM:
    def __init__(self, fail_suit: bool = False):
        self.calls: List[str] = []
        self.fail_suit = fail_suit

    def chat(self, messages, task_name="", json_mode=False, **kwargs):
        self.calls.append(task_name)
        if task_name == "grammar_mcq_suitability":
            if self.fail_suit:
                raise RuntimeError("suitability timeout")
            return {
                "items": [
                    {"id": 1, "mcq_suitable": True, "reason": "hard inversion rule"},
                    {"id": 2, "mcq_suitable": False, "reason": "stylistic appositive"},
                ]
            }
        if task_name == "grammar_mcq_generate":
            return {
                "items": [
                    {
                        "id": 1,
                        "question": "Seldom ____ such a blatant disregard for safety rules.",
                        "options": ["one witnesses", "does one witness", "one does witness", "witnesses one"],
                        "correct_answer_index": 1,
                        "explanation": "Fronted negative adverbial 'Seldom' triggers subject-auxiliary inversion.",
                    }
                ]
            }
        raise AssertionError(f"Unexpected task_name: {task_name}")


def test_filter_and_generate_grammar_mcq_end_to_end():
    raw_items = [
        {
            "syntax_topic": "Fronted Negative Inversion",
            "pattern_formula": "[Negative Adv] + [aux/be] + [S] + [VP]",
            "common_mistakes": "Failing to invert auxiliary and subject.",
        },
        {
            "syntax_topic": "Appositive Noun Phrase",
            "pattern_formula": "[S], [NP]",
            "common_mistakes": "Adding an unnecessary verb reduces rhetorical impact.",
        },
        {
            "syntax_topic": "Parenthetical Emdash Interruption",
            "pattern_formula": "[Main 1] -- [Clause] -- [Main 2]",
            "common_mistakes": "Using commas instead of dashes, causing punctuation confusion.",
        },
    ]
    fake = _FakeGrammarLLM()
    res = generate_grammar_mcq_quiz(raw_items, cefr_level="C1", target_count=5, llm_client=fake)
    assert res is not None
    assert fake.calls == ["grammar_mcq_suitability", "grammar_mcq_generate"]
    assert len(res["questions"]) == 1
    q = res["questions"][0]
    assert q["target_word"] == "does one witness"
    assert q["syntax_topic"] == "Fronted Negative Inversion"
    assert q["question"].count("____") == 1
    assert len(q["options"]) == 4
    assert q["correct_answer_index"] == 1

    # Suitability failure falls back cleanly to deterministic punctuation filter
    kept = filter_mcq_suitable_grammar(raw_items, cefr_level="C1", llm_client=_FakeGrammarLLM(fail_suit=True))
    assert [it["syntax_topic"] for it in kept] == ["Fronted Negative Inversion", "Appositive Noun Phrase"]


def test_filter_mcq_suitable_grammar_honors_all_false_verdict():
    class _RejectAllLLM:
        def chat(self, messages, task_name="", json_mode=False, **kwargs):
            return {
                "items": [
                    {"id": 1, "mcq_suitable": False, "reason": "stylistic appositive phrase"},
                    {"id": 2, "mcq_suitable": False, "reason": "parallelism rhetoric"},
                ]
            }

    items = [
        {"syntax_topic": "Appositive Noun Phrase", "pattern_formula": "[S], [NP]", "common_mistakes": "Adding a verb"},
        {"syntax_topic": "Parallel Rhythm", "pattern_formula": "[A], and [B]", "common_mistakes": "Unbalanced phrasing"},
    ]
    assert filter_mcq_suitable_grammar(items, cefr_level="C1", llm_client=_RejectAllLLM()) == []


def test_log_auditor_whitelists_grammar_mcq_tasks():
    for task in ("grammar_mcq_suitability", "grammar_mcq_generate"):
        payload: Dict[str, Any] = {"items": [{"id": 1}]}
        res = LogEvaluator.evaluate_log({
            "log_name": f"{task}.log",
            "task": f"{task}_JSON_MODE",
            "model": "test_model",
            "status": "SUCCESS",
            "parsed_json": payload,
            "raw_response": json.dumps(payload),
        })
        assert res["task_type"] == task
        assert res["composite_score"] == 100.0
        assert res["flags"] == []
