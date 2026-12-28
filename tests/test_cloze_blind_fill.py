"""Unit tests for Stage 2 Cloze masked blind-fill (`cloze_blind_fill`)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from librarian.evaluator_core.log_auditor import LogEvaluator
from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.cloze_llm_proposer import (
    SlimClozeProposer,
    compute_effective_cloze_target,
)
from librarian.linguistics_core.quiz_cloze import ClozeCandidate


def _sample_sents():
    passage = (
        "Lead in sentence keeps the opening unlocked. "
        "We should only buy what we really need for the trip. "
        "The team would leave earlier if the weather improved tomorrow. "
        "Closing sentence ends the passage."
    )
    nlp = LinguisticEngine.get_spacy()
    doc = nlp(passage)
    return list(doc.sents)


def test_enrich_accepted_answers_blind_fill_masks_targets_sanitizes_and_caps():
    sents = _sample_sents()
    seen_prompts: List[str] = []

    def _bf_caller(prompt: str) -> Dict[str, Any]:
        seen_prompts.append(prompt)
        return {
            "blanks": [
                {
                    "index": 1,
                    "all_valid_single_words": [
                        "merely", "JUST", "only", "two words", "co-op", "simply", "solely", "exclusively", "barely"
                    ],
                },
                {
                    "index": 2,
                    "all_valid_single_words": ["might", "could", "can't", "may"],
                },
            ]
        }

    raw_resp = {
        "blanks": [
            {
                "sentence_index": 2,
                "exact_phrase": "should only buy what",
                "target_word": "only",
                "pillar": "Grammar & Usage",
                "accepted_answers": ["only"],
            },
            {
                "sentence_index": 3,
                "exact_phrase": "team would leave earlier",
                "target_word": "would",
                "pillar": "Grammar & Usage",
                "accepted_answers": ["would"],
            },
        ]
    }
    eff = compute_effective_cloze_target(sents, 0, len(sents) - 1, 6)
    selected = SlimClozeProposer.propose_and_filter(
        sents=sents,
        lead_in_idx=0,
        lead_out_idx=len(sents) - 1,
        effective_target=eff,
        cefr_level="B2",
        unit_vocab_lemmas=set(),
        unit_vocab_prompts=[],
        unit_grammar_prompts=[],
        candidate_cls=ClozeCandidate,
        enable_llm=True,
        llm_caller=lambda _p: raw_resp,
        enable_blind_fill=True,
        blind_fill_caller=_bf_caller,
    )
    assert len(seen_prompts) == 1
    masked_section = seen_prompts[0].split("MASKED PASSAGE:\n", 1)[1].split("\n\nFor each blank", 1)[0]
    assert "[1] ____" in masked_section
    assert "[2] ____" in masked_section
    assert "only" not in masked_section.lower()
    assert "would" not in masked_section.lower()

    by_t = {c.raw_text.lower(): c.accepted_answers for c in selected}
    assert by_t["only"][0] == "only"
    assert len(by_t["only"]) == 6  # capped at 6
    assert "merely" in by_t["only"]
    assert "JUST" in by_t["only"]
    assert "two words" not in by_t["only"]
    assert "co-op" not in by_t["only"]
    assert by_t["would"] == ["would", "might", "could", "may"]


def test_propose_and_filter_does_not_double_call_single_mock_and_handles_bf_error():
    sents = _sample_sents()
    calls = 0

    def _single_caller(_p: str) -> Dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "blanks": [
                {
                    "sentence_index": 2,
                    "exact_phrase": "should only buy what",
                    "target_word": "only",
                    "pillar": "Grammar & Usage",
                    "accepted_answers": ["only"],
                }
            ]
        }

    sel = SlimClozeProposer.propose_and_filter(
        sents=sents,
        lead_in_idx=0,
        lead_out_idx=len(sents) - 1,
        effective_target=3,
        cefr_level="B2",
        unit_vocab_lemmas=set(),
        unit_vocab_prompts=[],
        unit_grammar_prompts=[],
        candidate_cls=ClozeCandidate,
        enable_llm=True,
        llm_caller=_single_caller,
    )
    assert calls == 1
    assert sel[0].accepted_answers == ["only"]

    # Error inside blind_fill_caller degrades cleanly
    def _boom(_p: str) -> Dict[str, Any]:
        raise RuntimeError("LLM timeout")

    res = SlimClozeProposer.enrich_accepted_answers_blind_fill(sel, sents, "B2", llm_caller=_boom)
    assert res[0].accepted_answers == ["only"]


def test_log_auditor_whitelists_cloze_blind_fill():
    payload = {"blanks": [{"index": 1, "all_valid_single_words": ["only", "merely"]}]}
    res = LogEvaluator.evaluate_log({
        "log_name": "cloze_blind_fill.log",
        "task": "cloze_blind_fill_JSON_MODE",
        "model": "test_model",
        "status": "SUCCESS",
        "parsed_json": payload,
        "raw_response": json.dumps(payload),
    })
    assert res["task_type"] == "cloze_blind_fill"
    assert res["composite_score"] == 100.0
    assert res["flags"] == []
