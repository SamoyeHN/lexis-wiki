"""Unit tests for local CPU multi-voice `ptts` integration and dual-speaker listening guard."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from librarian.tts import TTSService


def test_ptts_voice_catalog_has_distinct_us_and_uk_speakers():
    svc = TTSService()
    cat = svc.get_available_voices("ptts")
    assert cat["default_female"] == "Harper"
    assert cat["default_male"] == "Easton"
    assert cat["female"] and cat["male"]
    assert svc.get_speaker_name("Harper") == "Harper"
    assert svc.get_speaker_name("Easton") == "Easton"
    assert svc.get_gender("Harper") == "female"
    assert svc.get_gender("Easton") == "male"
    assert any("British" in v["accent"] for v in cat["female"])
    assert any("British" in v["accent"] for v in cat["male"])


def test_ptts_process_script_produces_dual_speaker_mp3_and_timings():
    svc = TTSService()
    fake_tts = MagicMock()
    fake_tts.sample_rate = 24000
    fake_tts.synth.side_effect = lambda text, voice: np.zeros(12000, dtype=np.float32)

    script = [
        {"speaker": "Harper", "text": "Hey, ready to practice for the presentation?"},
        {"speaker": "Easton", "text": "Yes! Let's start with the opening slide."},
    ]
    with patch.object(svc, "_get_ptts_engine", return_value=fake_tts), patch.object(
        svc, "_encode_pcm_to_mp3", return_value=b"FAKE_MP3"
    ), patch("librarian.tts.config.get") as mock_cfg:
        mock_cfg.side_effect = lambda k, default=None: {
            "tts_engine": "ptts",
            "tts_voice_a": "Harper",
            "tts_voice_b": "Easton",
        }.get(k, default)
        audio, timings = svc.process_script(
            script,
            speaker_1="Harper",
            speaker_2="Easton",
            speaker_1_gender="female",
            speaker_2_gender="male",
            return_binary=True,
            return_turn_timings=True,
        )
    assert audio == b"FAKE_MP3"
    assert len(timings) == 2
    assert timings[0]["turn"] == 1 and timings[0]["start"] == 0.0
    assert timings[1]["turn"] == 2 and timings[1]["start"] > timings[0]["end"]
    assert [c.kwargs["voice"] for c in fake_tts.synth.call_args_list] == ["Harper", "Easton"]


def test_listening_audio_alternates_collapsed_single_speaker_turns():
    from librarian.processor_core.quiz_audio import synthesize_quiz_audio

    quiz_obj = {
        "title": "Test",
        "topic": "Study",
        "speaker_1": "Harper",
        "speaker_2": "Easton",
        "script": [
            {"speaker": "Harper", "text": "Turn one."},
            {"speaker": "Harper", "text": "Turn two."},
            {"speaker": "Harper", "text": "Turn three."},
            {"speaker": "Harper", "text": "Turn four."},
        ],
    }
    fake_svc = MagicMock()
    fake_svc.voice_a = "Harper"
    fake_svc.voice_b = "Easton"
    fake_svc.get_speaker_name.side_effect = lambda v: v
    fake_svc.get_gender.side_effect = lambda v: "female" if v == "Harper" else "male"
    fake_svc.process_script.return_value = (b"FAKE_MP3", [])

    with patch("librarian.tts.tts_service", fake_svc):
        res = synthesize_quiz_audio(quiz_obj)
    assert res and res.startswith("data:audio/mp3;base64,")
    assert [t["speaker"] for t in quiz_obj["script"]] == ["Harper", "Easton", "Harper", "Easton"]


def test_ptts_preprocess_expands_medial_zero_room_gate_numbers():
    assert TTSService._preprocess_ptts_text("Meet in Room 204 on May 14, 2026.") == "Meet in Room two oh four on May 14, 2026."
    assert TTSService._preprocess_ptts_text("Go to Gate 305 for Flight 802.") == "Go to Gate three oh five for Flight eight oh two."


def test_ptts_preprocess_expands_currency_percent_and_comma_numbers():
    assert TTSService._preprocess_ptts_text("That'll be $6.50.") == "That'll be six dollars fifty."
    assert TTSService._preprocess_ptts_text("The new total is $5.25.") == "The new total is five dollars twenty-five."
    assert TTSService._preprocess_ptts_text("Just $1 please.") == "Just one dollar please."
    assert TTSService._preprocess_ptts_text("It costs £12.50 or €4.25.") == "It costs twelve pounds fifty or four euros twenty-five."
    assert TTSService._preprocess_ptts_text("About 30% and 12.5% agreed.") == "About thirty percent and twelve point five percent agreed."
    assert TTSService._preprocess_ptts_text("There were 1,084 steps.") == "There were one thousand eighty-four steps."


def test_refresh_migrates_legacy_llama_cpp_tts_to_ptts():
    svc = TTSService()
    updates = {}
    with patch("librarian.tts.config.get") as mock_get, patch(
        "librarian.tts.config.update_config", side_effect=lambda k, v: updates.__setitem__(k, v)
    ):
        mock_get.side_effect = lambda k, default=None: {
            "tts_engine": "llama_cpp",
            "tts_voice_a": "phonon-31M-en:default",
            "tts_voice_b": "phonon-31M-en:default",
        }.get(k, default)
        svc._refresh()
    assert svc.tts_engine == "ptts"
    assert svc.voice_a == "Harper"
    assert svc.voice_b == "Easton"
    assert updates["tts_engine"] == "ptts"

