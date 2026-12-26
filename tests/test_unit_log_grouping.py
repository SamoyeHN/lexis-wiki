"""Tests for Scheme A per-unit log directory grouping (logs/<unit_slug>/<MMdd_HHmmss>_<task>.log)."""

from __future__ import annotations

import datetime
import re
from pathlib import Path

from librarian.config import config
from librarian.evaluator_core.log_auditor import LogEvaluator
from librarian.logger import log_task, log_wsd_session, unit_log_context


def test_unit_log_context_groups_subtask_and_strips_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "project_root", tmp_path)
    ts = datetime.datetime(2026, 12, 26, 13, 10, 41)

    with unit_log_context("NCE_Book_4_Lesson_28"):
        p_sub = Path(
            log_task(
                task_name="grammar_veto_rerank",
                system_prompt="sys",
                user_prompt="usr",
                response_text='{"vetoed": [], "selected_ids": [1]}',
                mode="JSON_MODE",
                end_time=ts,
            )
        )
        p_audit = Path(
            log_task(
                task_name="NCE_Book_4_Lesson_28_audit_vocabulary",
                system_prompt="sys",
                user_prompt="usr",
                response_text='{"questions": []}',
                mode="JSON_MODE",
                end_time=ts,
            )
        )

    assert p_sub.parent == tmp_path / "logs" / "NCE_Book_4_Lesson_28"
    assert re.fullmatch(r"1226_131041_grammar_veto_rerank\.log", p_sub.name), p_sub.name
    assert p_audit.parent == tmp_path / "logs" / "NCE_Book_4_Lesson_28"
    assert re.fullmatch(r"1226_131041_audit_vocabulary\.log", p_audit.name), p_audit.name
    assert "=== TASK: NCE_Book_4_Lesson_28_audit_vocabulary ===" in p_audit.read_text(encoding="utf-8")


def test_log_wsd_session_writes_inside_unit_subdir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "project_root", tmp_path)
    ts = datetime.datetime(2026, 12, 26, 13, 8, 32)
    records = [
        {
            "item_name": "demand",
            "sentence": "It makes no demands on the taker.",
            "candidates": [{"definition": "things required"}],
            "chosen_idx": 0,
            "raw_reply": "A",
            "cached": False,
        }
    ]
    out_path = Path(
        log_wsd_session(
            unit_name="NCE_Book_4_Lesson_28",
            model="test-model",
            records=records,
            duration=1.2,
            start_time=ts,
            end_time=ts,
        )
    )
    assert out_path.parent == tmp_path / "logs" / "NCE_Book_4_Lesson_28"
    assert out_path.name == "1226_130832_extract_wsd.log"
    assert "=== TASK: NCE_Book_4_Lesson_28_extract_wsd ===" in out_path.read_text(encoding="utf-8")


def test_log_auditor_discovers_nested_and_legacy_flat_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "project_root", tmp_path)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Legacy flat log
    log_task(
        task_name="Legacy_Unit_extract_summary",
        system_prompt="sys",
        user_prompt="usr",
        response_text='{"summary": "Legacy summary"}',
        mode="JSON_MODE",
        end_time=datetime.datetime(2026, 12, 25, 10, 0, 0),
    )
    # New nested unit log
    with unit_log_context("New_Unit"):
        log_task(
            task_name="New_Unit_extract_summary",
            system_prompt="sys",
            user_prompt="usr",
            response_text='{"summary": "New summary"}',
            mode="JSON_MODE",
            end_time=datetime.datetime(2026, 12, 26, 10, 0, 0),
        )

    res = LogEvaluator.audit_all_logs(logs_dir=logs_dir, use_cache=False)
    names = {a["log_name"] for a in res["audits"]}
    assert any("Legacy_Unit_extract_summary" in n for n in names), names
    assert any("extract_summary" in n and "New_Unit" not in n for n in names) or len(names) == 2, names
    assert len(res["audits"]) == 2


def test_log_wsd_session_defers_generic_placeholder_to_unit_context_and_skips_in_pytest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "project_root", tmp_path)
    ts = datetime.datetime(2026, 12, 26, 17, 15, 0)
    records = [
        {
            "item_name": "demand",
            "sentence": "It makes no demands on the taker.",
            "candidates": [{"definition": "things required"}],
            "chosen_idx": 0,
            "raw_reply": "A",
            "cached": False,
        }
    ]

    # Inside a real unit context, generic "vocabulary" defers to the active unit folder
    with unit_log_context("NCE_Book_4_Lesson_28"):
        out_path = Path(
            log_wsd_session(
                unit_name="vocabulary",
                model="test-model",
                records=records,
                duration=0.5,
                start_time=ts,
                end_time=ts,
            )
        )
    assert out_path.parent == tmp_path / "logs" / "NCE_Book_4_Lesson_28"
    assert not (tmp_path / "logs" / "vocabulary").exists()

    # Outside any unit context during pytest, generic "vocabulary" skips writing to logs/
    assert (
        log_wsd_session(
            unit_name="vocabulary",
            model="test-model",
            records=records,
            duration=0.5,
            start_time=ts,
            end_time=ts,
        )
        is None
    )
    assert not (tmp_path / "logs" / "vocabulary").exists()


def test_log_auditor_scores_grammar_veto_rerank_without_uniqueness_penalty():
    ev = LogEvaluator.evaluate_log(
        {
            "log_name": "1226_181855_grammar_veto_rerank.log",
            "task": "grammar_veto_rerank_JSON_MODE",
            "model": "test-model",
            "status": "SUCCESS",
            "mode": "JSON_MODE",
            "user_prompt": "CANDIDATES (2): ...",
            "raw_response": '{"vetoed": [{"id": 2, "reason": "duplicate"}], "selected_ids": [1]}',
            "parsed_json": {"vetoed": [{"id": 2, "reason": "duplicate"}], "selected_ids": [1]},
        }
    )
    assert ev["task_type"] == "grammar_veto_rerank"
    assert ev["composite_score"] == 100.0
    assert (ev.get("dimensions") or {}).get("uniqueness") is None
    assert not any("No items to evaluate for uniqueness" in f for f in ev.get("flags") or [])
