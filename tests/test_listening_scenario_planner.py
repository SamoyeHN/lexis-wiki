"""Unit tests for the 2-stage Slim Neuro-Symbolic Listening Scenario Planner and gates."""

from librarian.evaluator_core.eval_helpers import find_overlong_listening_script_turns
from librarian.linguistics_core.listening_scenario_planner import (
    render_slim_listening_blueprint,
    validate_listening_scenario_plan,
)
from librarian.schemas import ListeningKeyExpression, ListeningQuizTurn


def _sample_valid_plan():
    return {
        "title": "Splitting the Dorm Electricity Bill",
        "everyday_setting": "Two roommates notice a sharp jump in their dorm electricity bill and check what appliances are left on.",
        "speaker_1_role": "Roommate checking the bill",
        "speaker_2_role": "Roommate at the desk",
        "practical_goal": "Find out why the bill rose and cut wasted standby power.",
        "bait_and_shifts": [
            {
                "bait": "Aria thinks leaving the computer on standby saves almost all electricity.",
                "real_key": "Ryan points out the monitor and printer still draw power on standby, so they decide to unplug the strip.",
            },
            {
                "bait": "They plan to recycle old paper flyers on Friday.",
                "real_key": "The campus recycling bin is emptied Thursday night, so they move it to Thursday morning.",
            },
        ],
        "turn_plan": [
            {"turn": 1, "speaker": "Aria", "move": "Shock at Bill", "intent": "Show the high electricity bill and ask why it jumped."},
            {"turn": 2, "speaker": "Ryan", "move": "Check Habits", "intent": "Answer Aria by pointing out devices left plugged in overnight."},
            {"turn": 3, "speaker": "Aria", "move": "Standby Assumption", "intent": "Say the computer is on standby so it should not use power."},
            {"turn": 4, "speaker": "Ryan", "move": "Correct Standby Myth", "intent": "Explain standby still uses electricity and suggest using a power strip."},
            {"turn": 5, "speaker": "Aria", "move": "Agree & Pivot", "intent": "Agree to unplug the strip and ask about the pile of flyers."},
            {"turn": 6, "speaker": "Ryan", "move": "Schedule Bait", "intent": "Suggest recycling them on Friday afternoon."},
            {"turn": 7, "speaker": "Aria", "move": "Schedule Shift", "intent": "Remind Ryan the bin is emptied Thursday night, so propose Thursday morning."},
            {"turn": 8, "speaker": "Ryan", "move": "Confirm Plan", "intent": "Agree to Thursday morning and set a reminder."},
        ],
        "spoken_toolkit": [
            "No wonder it's so high!",
            "Wait, really?",
            "You're kidding!",
            "Let's unplug it tonight.",
            "Sounds like a plan.",
        ],
    }


def test_validate_listening_scenario_plan_rejects_lecture_and_accepts_everyday():
    bad_plan = _sample_valid_plan()
    bad_plan["everyday_setting"] = "Two students give an academic presentation and lecture about climate science."
    assert validate_listening_scenario_plan(bad_plan, "Aria", "Ryan", "A2") is None

    ok_plan = validate_listening_scenario_plan(_sample_valid_plan(), "Aria", "Ryan", "A2")
    assert ok_plan is not None
    assert len(ok_plan["turn_plan"]) == 8
    assert ok_plan["turn_plan"][0]["speaker"] == "Aria"
    assert ok_plan["turn_plan"][1]["speaker"] == "Ryan"

    # Also valid when Stage 1 omits turn_plan (Light/Heavy pacing handled freely in Stage 2)
    minimal_plan = _sample_valid_plan()
    minimal_plan.pop("turn_plan", None)
    ok_min = validate_listening_scenario_plan(minimal_plan, "Aria", "Ryan", "C1")
    assert ok_min is not None
    assert ok_min["turn_plan"] == []


def test_render_slim_listening_blueprint_balances_keys_and_word_caps():
    plan = validate_listening_scenario_plan(_sample_valid_plan(), "Aria", "Ryan", "A2")
    assert plan is not None
    bp = render_slim_listening_blueprint(
        plan,
        speaker_1_name="Aria",
        speaker_2_name="Ryan",
        cefr_level="A2",
        target_count=5,
        vocab_words=["electricity", "standby", "recycle"],
    )
    assert bp["per_turn_word_cap"] == 18
    assert bp["turn_specs"] == []
    assert len(bp["questions"]) == 5
    indices = [q["correct_answer_index"] for q in bp["questions"]]
    assert len(set(indices)) >= 3
    assert "Bait -> Real Key" in bp["combined_prompt_block"] or "BAIT -> REAL KEY" in bp["combined_prompt_block"]
    assert "Light/Heavy Turn Alternation" in bp["combined_prompt_block"]


def test_find_overlong_listening_script_turns_gate():
    short_ok = [{"speaker": "Aria", "text": "Hey Ryan, did you see our electricity bill this month? It's huge!"}]
    assert find_overlong_listening_script_turns(short_ok, cefr_level="A2") == []

    long_lecture = [
        {
            "speaker": "Ryan",
            "text": " ".join(["word"] * 30),
        }
    ]
    offenders = find_overlong_listening_script_turns(long_lecture, cefr_level="A2")
    assert len(offenders) == 1
    assert offenders[0][0] == 1
    assert offenders[0][1] == 30


def test_listening_quiz_turn_and_key_expression_schemas():
    t_legacy = ListeningQuizTurn(speaker="Aria", text="Long time no see!")
    assert t_legacy.speaker == "Aria"
    assert t_legacy.text == "Long time no see!"

    ke = ListeningKeyExpression(
        expression="wipe out",
        category="phrase",
        meaning="to completely eliminate or cancel out",
        turn=3,
    )
    assert ke.category == "phrase"
    assert ke.turn == 3


def test_tts_sanitize_voice_preserves_male_gender_on_fallback():
    """When a configured male voice is missing from the live catalog, fallback must stay male (never default_female)."""
    from librarian.tts import tts_service

    sanitized = tts_service._sanitize_voice_for_engine(
        "edge", "en-GB-MissingMaleVoiceNeural", expected_gender="male"
    )
    assert sanitized != "en-US-AriaNeural"
    assert tts_service.get_gender(sanitized) == "male"


def test_over_ceiling_tokens_spoken_mode_exempts_high_freq_spoken_words():
    """Listening `mode='spoken'` exempts A1/A2/core spoken words while flagging obscure C1/C2 words."""
    from librarian.linguistics import LinguisticEngine

    # Under OALD 10, `groceries` is tagged C1 (no legacy LDOCE S1/S2 tag); verify a genuine core spoken word passes.
    assert LinguisticEngine.over_ceiling_tokens("Buying fresh fruit at the shop", "A2", mode="spoken") == []
    flagged = LinguisticEngine.over_ceiling_tokens("Using ephemeral infrastructure", "A2", mode="spoken")
    assert any(tok == "ephemeral" for tok, _ in flagged), flagged


def test_plan_listening_scenario_forwards_custom_scenario():
    """Custom scenario text from Dashboard must be forwarded into Stage 1 LLM user prompt."""
    import json
    from unittest.mock import patch
    from librarian.linguistics_core.listening_scenario_planner import plan_listening_scenario

    captured = {}

    def fake_chat(messages, **kwargs):
        captured["messages"] = messages
        return json.dumps(_sample_valid_plan())

    with patch("librarian.llm.LLMClient.chat", side_effect=fake_chat):
        res = plan_listening_scenario(
            thematic_topic="Consumer Rights",
            vocab_words=[],
            cefr_level="A2",
            speaker_1_name="Aria",
            speaker_2_name="Ryan",
            custom_scenario="Returning a broken phone charger",
        )
    assert res is not None
    user_msg = captured["messages"][1]["content"]
    assert "Returning a broken phone charger" in user_msg


def test_over_ceiling_tokens_exempts_verb_trying_but_flags_adj_trying():
    """`trying` as a verb (`try` A2) must pass A2 ceiling, while `trying` as a C2 adjective must be flagged."""
    from librarian.linguistics import LinguisticEngine

    assert LinguisticEngine.over_ceiling_tokens(
        "What are Aria and Andrew trying to do?", "A2", mode="spoken"
    ) == []
    flagged = LinguisticEngine.over_ceiling_tokens(
        "This was a very trying experience.", "A2", mode="spoken"
    )
    assert any(tok == "trying" for tok, _ in flagged), flagged


def test_hydrate_listening_preserves_consecutive_valid_speakers():
    from librarian.processor import WikiProcessor

    quiz_obj = {
        "script": [
            {"speaker": "Harper", "text": "Is that okay?"},
            {"speaker": "Easton", "text": "Yes, let me update that."},
            {"speaker": "Easton", "text": "Okay, the new total is $5.25."},
            {"speaker": "Speaker 1", "text": "Perfect, thanks!"},
        ],
        "questions": [],
    }
    WikiProcessor.hydrate_listening_blueprint_items(
        quiz_obj,
        blueprint_specs=[{"target_skill": "Detail"}],
        speaker_1_name="Harper",
        speaker_2_name="Easton",
    )
    assert [t["speaker"] for t in quiz_obj["script"]] == [
        "Harper",
        "Easton",
        "Easton",
        "Harper",
    ]
