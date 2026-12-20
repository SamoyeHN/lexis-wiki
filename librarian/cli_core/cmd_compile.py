"""
CLI subparser and handler for file compilation.
"""

import argparse
import sys

from ..command_spec import COMPILE_CATEGORY_KEYS, parse_compile_categories
from ..processor import processor
from ..task_runner import run_compile


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    cats_help = ", ".join(("all",) + COMPILE_CATEGORY_KEYS)
    compile_parser = subparsers.add_parser("compile", help="Process a raw file and generate wiki nodes")
    compile_parser.add_argument(
        "filename",
        help="Path to a raw source file (e.g. d:\\book 3\\unit 1.md) or name of an existing unit under wiki/",
    )
    compile_parser.add_argument(
        "-t",
        "--target",
        "-c",
        "--categories",
        dest="categories",
        default="all",
        help=f"Comma-separated list of categories to compile ({cats_help}; default: all)",
    )
    compile_parser.set_defaults(handler=handle_compile)


def handle_compile(args: argparse.Namespace) -> None:
    try:
        cats = parse_compile_categories(args.categories)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(2)

    from ..linguistics import LinguisticEngine

    if LinguisticEngine._is_pedlex_disabled() or not LinguisticEngine._ensure_ldoce_conn():
        print(
            "❌ PedLex dictionary database (librarian/data/pedlex.db) is required for compilation and extraction.",
            file=sys.stderr,
        )
        sys.exit(2)

    print(f"Compiling {args.filename} via modular pipeline (categories: {cats or 'all'})...")
    res = run_compile(args.filename, categories=cats, proc=processor)
    status = res["status"]
    saved_files = res["saved_files"]

    if res["failed_status"]:
        print(f"\n❌ {status}")
        if saved_files:
            print("Partially saved files before/outside failure:")
            for path in saved_files:
                print(f"  - {path}")
        if "timeout" in status.lower():
            print("\nTip: If you experience timeouts, you can increase the timeout in 'librarian/llm.py'.")
        sys.exit(1)
    else:
        print(f"\n{status}")
        if saved_files:
            for path in saved_files:
                print(f"  - {path}")
        else:
            print("No files were saved. Check the LLM output for formatting issues.")
            sys.exit(1)
