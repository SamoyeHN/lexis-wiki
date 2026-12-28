"""Tests for unified CLI, task_runner, and Dashboard capability specs."""

from __future__ import annotations

import pytest

from librarian.cli import build_parser
from librarian.command_spec import (
    COMPILE_CATEGORY_KEYS,
    QUIZ_TEMPLATE_KEYS,
    get_capabilities_payload,
    parse_compile_categories,
    parse_quiz_templates,
)
from librarian.config import config
from librarian.dashboard_core.routes_system import RoutesSystemMixin
from librarian.task_runner import run_compile, run_quiz


def test_parse_compile_categories():
    assert parse_compile_categories(None) is None
    assert parse_compile_categories("") is None
    assert parse_compile_categories("all") is None
    assert parse_compile_categories("ALL") is None
    assert parse_compile_categories("vocabulary, grammar, vocabulary") == ["vocabulary", "grammar"]
    with pytest.raises(ValueError):
        parse_compile_categories("vocabulary,bogus")


def test_parse_quiz_templates():
    assert parse_quiz_templates(None) == ["vocabulary"]
    assert parse_quiz_templates("") == ["vocabulary"]
    assert parse_quiz_templates("all") == ["all"]
    assert parse_quiz_templates("vocabulary,all") == ["all"]
    assert parse_quiz_templates("vocabulary, cloze, vocabulary") == ["vocabulary", "cloze"]
    with pytest.raises(ValueError):
        parse_quiz_templates("reading,bogus")


def test_capabilities_payload_and_api():
    payload = get_capabilities_payload(config)
    assert [c["key"] for c in payload["compile_categories"]] == list(COMPILE_CATEGORY_KEYS)
    assert [t["key"] for t in payload["quiz_templates"]] == list(QUIZ_TEMPLATE_KEYS)
    assert all(isinstance(t["default_count"], int) and t["default_count"] > 0 for t in payload["quiz_templates"])

    class _DummySystem(RoutesSystemMixin):
        pass

    api_resp = _DummySystem()._api_get_capabilities("")
    assert api_resp["success"] is True
    assert [c["key"] for c in api_resp["compile_categories"]] == list(COMPILE_CATEGORY_KEYS)
    assert [t["key"] for t in api_resp["quiz_templates"]] == list(QUIZ_TEMPLATE_KEYS)


def test_cli_parser_accepts_unified_compile_and_quiz_flags():
    parser = build_parser()
    c_args = parser.parse_args(["compile", "Book_1_Unit_1_Passage_A", "-c", "all"])
    assert c_args.command == "compile"
    assert c_args.categories == "all"

    q_all = parser.parse_args(["quiz", "Book_1_Unit_1_Passage_A", "-t", "all"])
    assert q_all.command == "quiz"
    assert q_all.template == "all"

    q_multi = parser.parse_args(["quiz", "Book_1_Unit_1_Passage_A", "-t", "vocabulary,cloze"])
    assert q_multi.template == "vocabulary,cloze"


def test_task_runner_compile_and_batch_quiz(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "project_root", tmp_path)
    unit_dir = tmp_path / "wiki" / "Demo_Unit"
    (unit_dir / "extractions").mkdir(parents=True)
    (unit_dir / "extractions" / "Demo_Unit_vocabulary.md").write_text("# Demo", encoding="utf-8")
    (unit_dir / "extractions" / "Demo_Unit_grammar.md").write_text("# Grammar", encoding="utf-8")

    class _StubProc:
        def __init__(self):
            self.calls = []

        def run_pipeline(self, filename, categories=None):
            self.calls.append(("compile", filename, categories))
            return "Pipeline completed.", [str(unit_dir / "extractions" / "Demo_Unit_vocabulary.md")]

        def generate_quiz(self, filename, count=10, template_name="vocabulary", **_kw):
            self.calls.append(("quiz", filename, template_name, count))
            return str(unit_dir / "handouts" / f"Demo_Unit_{template_name}_quiz.html")

    proc = _StubProc()
    c_res = run_compile("Demo_Unit", categories=["vocabulary"], proc=proc)
    assert c_res["success"] is True

    q_res = run_quiz("Demo_Unit", templates="all", proc=proc)
    assert q_res["success"] is True
    assert q_res["templates"] == ["vocabulary", "grammar", "cloze", "reading", "translation", "listening"]
    assert len(q_res["saved_files"]) == 6
