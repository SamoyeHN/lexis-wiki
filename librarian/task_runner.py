"""Shared task orchestration for CLI commands and Dashboard background workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .command_spec import parse_quiz_templates, resolve_quiz_default_count
from .config import config, normalize_name


def resolve_unit_dir(filename: str) -> Tuple[str, Path]:
    """Resolve canonical unit name and directory under `wiki/`."""
    unit_stem = Path(filename).stem
    wiki_dir = Path(config.project_root) / "wiki"
    unit_dir = wiki_dir / unit_stem
    if not unit_dir.exists() and wiki_dir.exists():
        norm_target = normalize_name(unit_stem)
        for child in wiki_dir.iterdir():
            if child.is_dir() and normalize_name(child.name) == norm_target:
                unit_dir = child
                unit_stem = child.name
                break
    return unit_stem, unit_dir


def run_compile(
    filename: str,
    categories: Optional[List[str]] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
    proc: Any = None,
) -> Dict[str, Any]:
    """Run modular compilation pipeline and return structured result."""
    if proc is None:
        from .processor import WikiProcessor

        proc = WikiProcessor()

    cats_str = ", ".join(categories) if categories else "all"
    if on_progress:
        on_progress(50, f"Extracting information ({cats_str})...")

    status, saved_files = proc.run_pipeline(filename, categories=categories)
    failed = "Error" in status or "failed tasks:" in status or "Pipeline failed" in status
    return {
        "success": not failed and bool(saved_files),
        "failed_status": failed,
        "status": status,
        "saved_files": list(saved_files or []),
    }


def run_quiz(
    filename: str,
    templates: Union[str, List[str]],
    count: Optional[int] = None,
    listening_archetype: Optional[str] = None,
    listening_scenario: Optional[str] = None,
    on_progress: Optional[Callable[[int, str, str], None]] = None,
    on_audit_update: Optional[Callable[..., None]] = None,
    proc: Any = None,
) -> Dict[str, Any]:
    """Generate one or more quizzes (including `'all'`) with shared prerequisite & count logic."""
    if proc is None:
        from .processor import WikiProcessor

        proc = WikiProcessor()

    parsed = parse_quiz_templates(templates) if isinstance(templates, str) else list(templates)
    if not parsed:
        parsed = ["vocabulary"]

    is_batch = parsed == ["all"] or len(parsed) > 1
    if not is_batch:
        tmpl = parsed[0]
        target_count = count if count is not None else resolve_quiz_default_count(config, tmpl)
        if on_progress:
            on_progress(60, tmpl, f"Prompting LLM with template '{tmpl}' (Target count: {target_count})...")
        result = proc.generate_quiz(
            filename,
            count=target_count,
            template_name=tmpl,
            listening_archetype=listening_archetype if tmpl == "listening" else None,
            listening_scenario=listening_scenario if tmpl == "listening" else None,
            audit_callback=on_audit_update,
        )
        if "Error" in result:
            return {
                "success": False,
                "saved_files": [],
                "errors": [{"template": tmpl, "error": result}],
                "templates": [tmpl],
            }
        return {
            "success": True,
            "saved_files": [result],
            "errors": [],
            "templates": [tmpl],
        }

    unit_name, unit_dir = resolve_unit_dir(filename)
    if parsed == ["all"]:
        media_dir = unit_dir / "sources" / "media"
        has_video = media_dir.exists() and any(media_dir.glob("*.md"))
        resolved_templates = ["vocabulary", "grammar", "cloze", "reading", "translation", "listening"]
        if has_video:
            resolved_templates.append("video")
    else:
        resolved_templates = parsed

    needs_vocab = any(t not in ("video", "grammar") for t in resolved_templates)
    needs_grammar = "grammar" in resolved_templates
    vocab_missing = needs_vocab and not (unit_dir / "extractions" / f"{unit_name}_vocabulary.md").exists()
    grammar_missing = needs_grammar and not (unit_dir / "extractions" / f"{unit_name}_grammar.md").exists()
    if vocab_missing or grammar_missing:
        if on_progress:
            on_progress(
                15,
                "compile",
                f"Prerequisite missing: compiling extractions for '{unit_name}' first...",
            )
        status, _saved = proc.run_pipeline(filename)
        still_missing_vocab = needs_vocab and not (unit_dir / "extractions" / f"{unit_name}_vocabulary.md").exists()
        still_missing_grammar = needs_grammar and not (unit_dir / "extractions" / f"{unit_name}_grammar.md").exists()
        if "Error" in status or still_missing_vocab or still_missing_grammar:
            return {
                "success": False,
                "saved_files": [],
                "errors": [{"template": "compile", "error": f"Prerequisite extraction failed: {status}"}],
                "templates": resolved_templates,
            }

    saved_files: List[str] = []
    errors: List[Dict[str, str]] = []
    total = len(resolved_templates)

    for idx, tmpl in enumerate(resolved_templates):
        pct = int(20 + (idx / max(total, 1)) * 75)
        target_count = count if count is not None else resolve_quiz_default_count(config, tmpl)
        if on_progress:
            on_progress(
                pct,
                tmpl,
                f"[{idx + 1}/{total}] Generating '{tmpl}' quiz (count: {target_count}) for '{unit_name}'...",
            )
        result = proc.generate_quiz(
            unit_name,
            count=target_count,
            template_name=tmpl,
            listening_archetype=listening_archetype if tmpl == "listening" else None,
            listening_scenario=listening_scenario if tmpl == "listening" else None,
            audit_callback=on_audit_update if total == 1 else None,
        )
        if "Error" in result:
            errors.append({"template": tmpl, "error": result})
        else:
            saved_files.append(result)

    return {
        "success": bool(saved_files),
        "saved_files": saved_files,
        "errors": errors,
        "templates": resolved_templates,
    }


__all__ = ["resolve_unit_dir", "run_compile", "run_quiz"]
