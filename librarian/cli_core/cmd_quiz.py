"""
CLI subparser and handler for interactive HTML quiz generation.
"""

import argparse
import sys

from ..command_spec import QUIZ_TEMPLATE_KEYS, parse_quiz_templates, resolve_quiz_default_count
from ..config import config
from ..processor import processor
from ..task_runner import run_quiz


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    tmpl_list = ", ".join(QUIZ_TEMPLATE_KEYS + ("all",))
    quiz_parser = subparsers.add_parser(
        "quiz",
        help="Generate interactive HTML handouts (single template, comma-separated list, or 'all')",
    )
    quiz_parser.add_argument("filename", help="Name of the unit (e.g., Book_4_Unit_1) or the vocabulary file")
    quiz_parser.add_argument("--count", type=int, help="Number of questions to generate (uses config defaults if omitted)")
    quiz_parser.add_argument(
        "-t",
        "--template",
        "--target",
        dest="template",
        default="all",
        help=f"Template(s) to generate: {tmpl_list} (supports comma-separated multi-select; default: all)",
    )
    quiz_parser.add_argument(
        "--archetype",
        "-a",
        default=None,
        help="Functional dialogue archetype to force for listening quiz (e.g. 4, arch_04, advice, seminar, options, complaint)",
    )
    quiz_parser.add_argument(
        "--scenario",
        "-s",
        default=None,
        help="Everyday scenario ID or setting keyword to force for listening quiz (e.g. arch_01_a2_inf_sc01, arch_04_b1p_form_sc01, weekend)",
    )
    quiz_parser.set_defaults(handler=handle_quiz)


def handle_quiz(args: argparse.Namespace) -> None:
    try:
        templates = parse_quiz_templates(args.template)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(2)

    from ..linguistics import LinguisticEngine

    if LinguisticEngine._is_pedlex_disabled() or not LinguisticEngine._ensure_ldoce_conn():
        print(
            "❌ PedLex dictionary database (librarian/data/pedlex.db) is required for quiz generation.",
            file=sys.stderr,
        )
        sys.exit(2)

    if len(templates) == 1 and templates[0] != "all":
        target_count = args.count if args.count is not None else resolve_quiz_default_count(config, templates[0])
        print(f"Generating quiz from {args.filename} (Target: {target_count} questions, Template: {templates[0]})...")
    else:
        print(f"Generating quizzes from {args.filename} (Templates: {', '.join(templates)})...")

    def _on_progress(_pct: int, _tmpl: str, msg: str) -> None:
        if len(templates) > 1 or templates == ["all"]:
            print(f"  {msg}")

    res = run_quiz(
        args.filename,
        templates=templates,
        count=args.count,
        listening_archetype=getattr(args, "archetype", None),
        listening_scenario=getattr(args, "scenario", None),
        on_progress=_on_progress,
        proc=processor,
    )

    for err in res.get("errors") or []:
        print(f"\n❌ [{err['template']}] {err['error']}")

    saved = res.get("saved_files") or []
    if not res["success"] or not saved:
        sys.exit(1)

    print("\nSuccessfully generated quiz handout(s):")
    for path in saved:
        print(f"  - {path}")
