"""Unit tests for syllabus-free LLM pedagogical vocabulary selection rerank."""

import json
from unittest.mock import MagicMock, patch

from librarian.evaluator import LogEvaluator
from librarian.linguistics import LinguisticEngine as LE


def _sample_cands():
    return [
        {"word": "everyday", "pos": "adj", "cefr": "B1", "quote": "Everyday life is busy."},
        {"word": "firm", "pos": "noun", "cefr": "B1", "quote": "The firm operates globally."},
        {"word": "attitude", "pos": "noun", "cefr": "B1", "quote": "A positive attitude helps."},
        {"word": "operate", "pos": "verb", "cefr": "B1", "quote": "Machines operate smoothly."},
        {"word": "happily", "pos": "adv", "cefr": "B1", "quote": "They lived happily."},
    ]


def test_vocab_selection_rerank_reorders_and_preserves_tail():
    cands = _sample_cands()
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["firm", "attitude", "operate"]}
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            "Sample passage text.", cands, target_count=3, passage_cefr="B1", enable_llm_selection=True
        )
        assert [c["word"] for c in res[:3]] == ["firm", "attitude", "operate"]
        # Unpicked candidates must remain at the tail for Gate 2 backfill
        assert [c["word"] for c in res[3:]] == ["everyday", "happily"]


def test_vocab_selection_rerank_rejects_hallucinated_words():
    cands = _sample_cands()
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["unicorn_word", "attitude", "firm"]}
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            "Sample passage text.", cands, target_count=3, passage_cefr="B1", enable_llm_selection=True
        )
        words = [c["word"] for c in res]
        assert "unicorn_word" not in words
        assert words[:2] == ["attitude", "firm"]


def test_vocab_selection_rerank_offline_fallback():
    cands = _sample_cands()
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.side_effect = RuntimeError("Connection refused")
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            "Sample passage text.", cands, target_count=3, passage_cefr="B1", enable_llm_selection=True
        )
        assert [c["word"] for c in res] == [c["word"] for c in cands]


def test_syllabus_vocab_skips_llm_selection_rerank():
    text = "The firm operates globally and builds a positive attitude among staff."
    with patch.object(LE, "_rerank_vocab_candidates_via_llm") as mock_rerank:
        LE.extract_deterministic_vocabulary(
            text,
            syllabus_vocab=["firm", "attitude"],
            target_count=2,
            enable_llm_disambiguation=True,
        )
        assert mock_rerank.call_count == 0


def test_log_auditor_scores_vocab_selection_rerank_at_100():
    parsed = {"selected": ["firm", "attitude", "operate"]}
    res = LogEvaluator.evaluate_log({
        "log_name": "20261210_235500_vocab_selection_rerank.log",
        "task": "vocab_selection_rerank_JSON_MODE",
        "model": "gemma4:12b",
        "user_prompt": "CANDIDATES (5): ...",
        "raw_response": json.dumps(parsed),
        "parsed_json": parsed,
    })
    assert res["composite_score"] == 100.0
    assert res["flags"] == []


def test_vocab_selection_rerank_formats_pos_cefr_and_full_target_quote():
    long_sent = (
        "Except for one or two places such as Zermatt and Chamonix, which had rapidly become popular, "
        "Alpine villages tended to be impoverished settlements cut off from civilization."
    )
    cands = [
        {"word": "impoverished", "part_of_speech": "adjective", "quote": long_sent},
        {"word": "rapidly", "part_of_speech": "adverb", "quote": long_sent},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["impoverished", "rapidly"]}
        mock_llm_cls.return_value = mock_inst
        LE._rerank_vocab_candidates_via_llm(
            long_sent, cands, target_count=1, passage_cefr="B1", enable_llm_selection=True
        )
        user_msg = mock_inst.chat.call_args[0][0][1]["content"]
        assert "1. impoverished (adjective" in user_msg, user_msg
        assert "tended to be impoverished settlements" in user_msg, user_msg
        assert '1. impoverished (adjective, C2) | "' not in user_msg, user_msg
