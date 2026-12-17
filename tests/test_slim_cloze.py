"""Hermetic unit tests for Slim Neuro-Symbolic Open Cloze."""

from __future__ import annotations

import pytest

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.cloze_llm_proposer import (
    clean_passage_for_cloze,
    compute_effective_cloze_target,
    extract_syllabus_cloze_anchors,
)
from librarian.processor import WikiProcessor


def test_clean_passage_strips_frontmatter_and_posted_metadata() -> None:
    raw = (
        "---\n"
        'title: "Test Unit"\n'
        "unit: 1\n"
        "---\n\n"
        "First sentence of the story. (Posted on 20 December, 2022 by Wu Qing)\n\n"
        "Second paragraph continues cleanly."
    )
    cleaned = clean_passage_for_cloze(raw)
    assert "title:" not in cleaned
    assert "Posted on" not in cleaned
    assert "First sentence of the story." in cleaned
    assert "Second paragraph continues cleanly." in cleaned


def test_compute_effective_cloze_target_scales_down_short_passages() -> None:
    nlp = LinguisticEngine.get_spacy()
    assert nlp is not None
    short_text = (
        "Lead in sentence opens the story cleanly. "
        "During the morning we walked to the park and talked with friends about books. "
        "Later they offered a bag of apples for the picnic under the trees. "
        "We also had our choice of games before lunch started at noon. "
        "Lead out sentence closes the story cleanly."
    )
    sents = list(nlp(short_text).sents)
    eff = compute_effective_cloze_target(sents, lead_in_idx=0, lead_out_idx=len(sents) - 1, requested_count=10)
    assert 2 <= eff <= 6


def test_slim_cloze_hard_gates_and_unit_vocab_allowance() -> None:
    passage = (
        "Opening sentence sets up the economic background clearly. "
        "The economic slump that people suffered through originated in the United States with weak rules. "
        "Many homeowners proved unable to repay their loans before the banks lost money. "
        "The crisis soon spiraled into the job market as lay-offs increased across towns. "
        "Closing sentence wraps up the broader lesson for readers."
    )
    vocab_md = (
        "## [[slump]] noun B2\n"
        "- **Collocations**: economic slump\n\n"
        "## [[spiral]] verb B2\n"
        "- **Pattern**: *spiral into*\n"
    )
    grammar_md = "## [[Relative Clause]]\n"

    def mock_llm(_prompt: str) -> dict:
        return {
            "blanks": [
                # 1. Locked S1 -> MUST be rejected
                {
                    "sentence_index": 1,
                    "exact_phrase": "sets up the economic",
                    "target_word": "up",
                    "pillar": "Collocations",
                    "accepted_answers": ["up"],
                    "clue": "Particle",
                    "explanation": "Locked sentence.",
                },
                # 2. Unit-vocab strong collocation ('slump') -> MUST be accepted
                {
                    "sentence_index": 2,
                    "exact_phrase": "The economic slump that",
                    "target_word": "slump",
                    "pillar": "Collocations",
                    "accepted_answers": ["slump", "downturn", "two words"],
                    "clue": "Noun meaning a sudden fall in business activity.",
                    "explanation": "'economic slump' is a unit collocation.",
                },
                # 3. Buffer < 8 from 'slump' ('that' is 1 token away) -> MUST be rejected
                {
                    "sentence_index": 2,
                    "exact_phrase": "economic slump that people",
                    "target_word": "that",
                    "pillar": "Sentence Linking",
                    "accepted_answers": ["that", "which"],
                    "clue": "Relative pronoun",
                    "explanation": "Too close to slump.",
                },
                # 4. Non-unit open-class word ('unable') -> MUST be rejected
                {
                    "sentence_index": 3,
                    "exact_phrase": "homeowners proved unable to",
                    "target_word": "unable",
                    "pillar": "Grammar & Usage",
                    "accepted_answers": ["unable"],
                    "clue": "Adjective",
                    "explanation": "Non-unit open-class.",
                },
                # 5. Valid bound prep ('into') -> MUST be accepted
                {
                    "sentence_index": 4,
                    "exact_phrase": "soon spiraled into the job",
                    "target_word": "into",
                    "pillar": "Collocations",
                    "accepted_answers": ["into"],
                    "clue": "Preposition following 'spiral'.",
                    "explanation": "'spiral into' means rapidly worsen into.",
                },
                # 6. Duplicate target_word ('into') -> MUST be rejected
                {
                    "sentence_index": 2,
                    "exact_phrase": "originated in the United",
                    "target_word": "slump",
                    "pillar": "Collocations",
                    "accepted_answers": ["slump"],
                    "clue": "Dup",
                    "explanation": "Dup.",
                },
                # 7. Valid subordinating conjunction ('before') -> MUST be accepted
                {
                    "sentence_index": 3,
                    "exact_phrase": "their loans before the banks",
                    "target_word": "before",
                    "pillar": "Sentence Linking",
                    "accepted_answers": ["before", "when"],
                    "clue": "Time linker.",
                    "explanation": "Shows sequence.",
                },
            ]
        }

    res = LinguisticEngine.build_discourse_cloze_assessment(
        passage,
        target_count=4,
        cefr_level="B2",
        vocab_content=vocab_md,
        grammar_content=grammar_md,
        enable_llm=True,
        llm_caller=mock_llm,
    )
    blanks = res["blanks"]
    targets = [b["target_word"] for b in blanks]
    assert "slump" in targets
    assert "into" in targets
    assert "before" in targets
    assert "unable" not in targets
    assert "up" not in targets
    assert len(targets) == len(set(targets))

    slump_item = next(b for b in blanks if b["target_word"] == "slump")
    # Multi-word accepted answer 'two words' must be sanitized out
    assert slump_item["accepted_answers"] == ["slump", "downturn"]
    assert slump_item["explanation"] == "'economic slump' is a unit collocation."

    _, defects = WikiProcessor.audit_cloze_integrity(res, passage_text=res["passage"], cefr_level="B2")
    assert defects == []


def test_slim_cloze_falls_back_to_symbolic_on_llm_error() -> None:
    passage = (
        "Opening sentence introduces the wildlife mystery. "
        "When reports came into London Zoo that a wild puma had been spotted, they were ignored. "
        "However, as the evidence began to accumulate, experts felt obliged to investigate. "
        "The hunt for the puma began in a small village where a woman saw a large cat. "
        "Closing sentence ends the passage."
    )

    def broken_llm(_prompt: str) -> dict:
        raise RuntimeError("Ollama offline")

    res = LinguisticEngine.build_discourse_cloze_assessment(
        passage,
        target_count=5,
        cefr_level="B1",
        enable_llm=True,
        llm_caller=broken_llm,
    )
    assert len(res["blanks"]) >= 3
    _, defects = WikiProcessor.audit_cloze_integrity(res, passage_text=res["passage"], cefr_level="B1")
    assert defects == []


def test_extract_syllabus_cloze_anchors_parses_markdown() -> None:
    vocab_md = "## [[slump]] noun B2\n- **Collocations**: economic slump\n"
    gram_md = "## [[Negative Inversion]]\n"
    lemmas, v_prompts, g_prompts = extract_syllabus_cloze_anchors(vocab_md, gram_md)
    assert "slump" in lemmas
    assert any("economic slump" in p for p in v_prompts)
    assert g_prompts == ["Negative Inversion"]


def test_log_auditor_scores_cloze_slim_proposer_blanks() -> None:
    from librarian.evaluator_core.log_auditor import LogEvaluator

    res = LogEvaluator.evaluate_log({
        "log_name": "20261217_122319_cloze_slim_proposer.log",
        "task": "cloze_slim_proposer_JSON_MODE",
        "model": "gemma4:31b-it-qat",
        "status": "SUCCESS",
        "parsed_json": {
            "blanks": [
                {"sentence_index": 2, "target_word": "on"},
                {"sentence_index": 3, "target_word": "as"},
                {"sentence_index": 5, "target_word": "into"},
            ]
        },
        "user_prompt": "",
        "raw_response": "",
    })
    assert res["status"] == "SUCCESS"
    assert res["task_type"] == "cloze_slim_proposer"
    assert res["n_items"] == 3
    assert res["composite_score"] == 100.0
    assert not any("No items to evaluate" in f for f in res["flags"])


def test_reaudit_routes_open_cloze_to_l1_without_llm(monkeypatch) -> None:
    from librarian import audit_batch

    cloze_data = {
        "mode": "open_cloze",
        "cefr_level": "A1",
        "passage": "In the past, it was a small stamp that helped friends keep in touch.",
        "questions": [
            {
                "blank_index": 1,
                "target_word": "in",
                "raw_word": "in",
                "accepted_answers": ["in"],
                "options": [],
                "question": "In the past, it was a small stamp that helped friends keep [1] ____ touch.",
            }
        ],
    }

    monkeypatch.setattr(audit_batch, "load_quiz_data", lambda _p, _root=None: cloze_data)
    monkeypatch.setattr(audit_batch, "resolve_source_text", lambda _u, _root=None: cloze_data["passage"])

    def _forbid_llm(*_args, **_kwargs):
        raise AssertionError("ExpertAuditor.audit_quiz must not be called for open_cloze")

    monkeypatch.setattr(audit_batch.ExpertAuditor, "audit_quiz", _forbid_llm)

    row = audit_batch.audit_one(
        {"unit": "Book_1_Unit_1_Passage_A", "template": "cloze", "path": "dummy_cloze_quiz.html"}
    )
    assert row["error"] is None
    assert row["passed"] is True
    assert row["overall_quality_score"] == 100
    assert row["blind_solve_accuracy"] is None
    assert row["report"]["audit_stage"] == "L1_DETERMINISTIC_GATE"


def test_collocation_aware_preposition_deduplication_vs_strict_that() -> None:
    """Distinct-collocate prepositions (amount of vs instead of) are allowed up to 2; `that` is strictly 1."""
    from librarian.evaluator_core.log_auditor import LogEvaluator

    passage = (
        "Lead in sentence keeps the opening unlocked. "
        "We can reduce the amount of waste we put into rivers every single week. "
        "People can ride together instead of driving alone in big cars to save fuel. "
        "Experts are afraid that pollution will rise if nobody acts soon. "
        "It is also likely that cities will adopt cleaner buses next year. "
        "Closing sentence ends the passage."
    )
    raw_resp = {
        "blanks": [
            {"sentence_index": 2, "exact_phrase": "amount of waste we", "target_word": "of", "pillar": "Grammar & Usage", "accepted_answers": ["of"]},
            {"sentence_index": 3, "exact_phrase": "instead of driving alone", "target_word": "of", "pillar": "Grammar & Usage", "accepted_answers": ["of"]},
            {"sentence_index": 4, "exact_phrase": "afraid that pollution will", "target_word": "that", "pillar": "Grammar & Usage", "accepted_answers": ["that"]},
            {"sentence_index": 5, "exact_phrase": "likely that cities will", "target_word": "that", "pillar": "Grammar & Usage", "accepted_answers": ["that"]},
        ]
    }
    res = LinguisticEngine.build_discourse_cloze_assessment(
        passage,
        target_count=6,
        cefr_level="B1",
        enable_llm=True,
        llm_caller=lambda _p: raw_resp,
    )
    targets = [b["target_word"].lower() for b in res["blanks"]]
    assert targets.count("of") == 2
    assert targets.count("that") == 1

    # LogEvaluator uniqueness scorer allows distinct exact_phrase collocations, flags identical spans
    res_ok = LogEvaluator.evaluate_log({
        "log_name": "20261217_test_cloze_slim_proposer.log",
        "task": "cloze_slim_proposer_JSON_MODE",
        "model": "gemma4:31b-it-qat",
        "status": "SUCCESS",
        "parsed_json": {"blanks": raw_resp["blanks"]},
        "user_prompt": "",
        "raw_response": "",
    })
    assert res_ok["composite_score"] == 100.0
    assert not any("duplicate" in f.lower() for f in res_ok["flags"])

    res_dup = LogEvaluator.evaluate_log({
        "log_name": "20261217_test_cloze_slim_proposer_dup.log",
        "task": "cloze_slim_proposer_JSON_MODE",
        "model": "gemma4:31b-it-qat",
        "status": "SUCCESS",
        "parsed_json": {"blanks": [raw_resp["blanks"][0], raw_resp["blanks"][0]]},
        "user_prompt": "",
        "raw_response": "",
    })
    assert any("duplicate" in f.lower() for f in res_dup["flags"])
