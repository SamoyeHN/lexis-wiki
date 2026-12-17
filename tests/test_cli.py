"""Smoke and contract tests for librarian.cli."""

import subprocess
import sys
from unittest.mock import patch
import pytest

from librarian import __version__
from librarian.cli import main


def test_cli_version_flag(capsys):
    with patch.object(sys, "argv", ["lexis", "--version"]):
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"lexis v{__version__}" in captured.out or f"lexis v{__version__}" in captured.err


def test_cli_help_flag(capsys):
    with patch.object(sys, "argv", ["lexis", "--help"]):
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "Lexis Wiki CLI Manager" in captured.out
    assert "Commands" in captured.out


def test_cli_no_args_shows_help(capsys):
    with patch.object(sys, "argv", ["lexis"]):
        main()
    captured = capsys.readouterr()
    assert "usage:" in captured.out.lower() or "commands" in captured.out.lower()


def test_cli_config_show_smoke(capsys):
    with patch.object(sys, "argv", ["lexis", "config", "--show"]):
        main()
    captured = capsys.readouterr()
    assert "Current Configuration" in captured.out or "model" in captured.out.lower()


def test_compile_and_quiz_unified_target_flag_and_all_default():
    import argparse
    from librarian.cli_core import cmd_compile, cmd_quiz

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    cmd_compile.register_subparser(sub)
    cmd_quiz.register_subparser(sub)

    assert parser.parse_args(["compile", "Unit_A"]).categories == "all"
    assert parser.parse_args(["compile", "Unit_A", "-t", "all"]).categories == "all"
    assert parser.parse_args(["compile", "Unit_A", "-t", "vocabulary,grammar"]).categories == "vocabulary,grammar"
    assert parser.parse_args(["compile", "Unit_A", "-c", "vocabulary"]).categories == "vocabulary"

    assert parser.parse_args(["quiz", "Unit_A"]).template == "all"
    assert parser.parse_args(["quiz", "Unit_A", "-t", "vocabulary"]).template == "vocabulary"
    assert parser.parse_args(["quiz", "Unit_A", "--target", "reading,cloze"]).template == "reading,cloze"


def test_reaudit_and_goldenset_normalize_unit_paths():
    from librarian.cli_core.cmd_audit import _normalize_cli_unit_arg

    assert _normalize_cli_unit_arg("Book_1_Unit_1_Passage_A") == "Book_1_Unit_1_Passage_A"
    assert _normalize_cli_unit_arg("wiki/Book_1_Unit_1_Passage_A") == "Book_1_Unit_1_Passage_A"
    assert _normalize_cli_unit_arg("wiki/Book_1_Unit_1_Passage_A/") == "Book_1_Unit_1_Passage_A"
    assert (
        _normalize_cli_unit_arg("wiki/Book_1_Unit_1_Passage_A/sources/Book_1_Unit_1_Passage_A.md")
        == "Book_1_Unit_1_Passage_A"
    )
    assert _normalize_cli_unit_arg("Book_1_Unit_1_Passage_A_vocabulary.md") == "Book_1_Unit_1_Passage_A"
