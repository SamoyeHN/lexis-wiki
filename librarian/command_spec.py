"""Shared command, category, and quiz template specifications for CLI and Dashboard."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

COMPILE_CATEGORIES: Tuple[Dict[str, str], ...] = (
    {"key": "vocabulary", "label": "Vocabulary", "icon": "bi-book", "pill": "V"},
    {"key": "grammar", "label": "Grammar", "icon": "bi-journal-text", "pill": "G"},
    {"key": "summary", "label": "Summary", "icon": "bi-list-stars", "pill": "S"},
    {"key": "mindmap", "label": "Mindmap", "icon": "bi-diagram-3", "pill": "M"},
)

COMPILE_CATEGORY_KEYS: Tuple[str, ...] = tuple(c["key"] for c in COMPILE_CATEGORIES)

QUIZ_TEMPLATES: Tuple[Dict[str, Any], ...] = (
    {
        "key": "vocabulary",
        "label": "Vocabulary",
        "icon": "bi-spellcheck",
        "default_count": 10,
        "requires_media": False,
    },
    {
        "key": "grammar",
        "label": "Grammar",
        "icon": "bi-diagram-3",
        "default_count": 5,
        "requires_media": False,
    },
    {
        "key": "cloze",
        "label": "Cloze",
        "icon": "bi-input-cursor-text",
        "default_count": 10,
        "requires_media": False,
    },
    {
        "key": "reading",
        "label": "Reading",
        "icon": "bi-book",
        "default_count": 5,
        "requires_media": False,
    },
    {
        "key": "translation",
        "label": "Translation",
        "icon": "bi-translate",
        "default_count": 5,
        "requires_media": False,
    },
    {
        "key": "listening",
        "label": "Listening",
        "icon": "bi-headphones",
        "default_count": 5,
        "requires_media": False,
    },
    {
        "key": "video",
        "label": "Video Quiz",
        "icon": "bi-film",
        "default_count": 5,
        "requires_media": True,
    },
)

QUIZ_TEMPLATE_KEYS: Tuple[str, ...] = tuple(t["key"] for t in QUIZ_TEMPLATES)
_QUIZ_TEMPLATE_DEFAULTS: Dict[str, int] = {t["key"]: int(t["default_count"]) for t in QUIZ_TEMPLATES}


def parse_compile_categories(raw: Optional[str]) -> Optional[List[str]]:
    """Parse and validate `--categories` input. None/empty/'all' means all categories."""
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "all":
        return None

    parts = [p.strip().lower() for p in cleaned.split(",") if p.strip()]
    if not parts or "all" in parts:
        return None

    deduped = list(dict.fromkeys(parts))
    invalid = [p for p in deduped if p not in COMPILE_CATEGORY_KEYS]
    if invalid:
        valid_str = ", ".join(("all",) + COMPILE_CATEGORY_KEYS)
        raise ValueError(f"Invalid compile category {invalid}. Valid choices: {valid_str}")
    return deduped


def parse_quiz_templates(raw: Optional[str]) -> List[str]:
    """Parse and validate `--template` input. Supports single, comma-separated, or 'all'."""
    if raw is None or not raw.strip():
        return ["vocabulary"]

    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        return ["vocabulary"]
    if "all" in parts:
        return ["all"]

    deduped = list(dict.fromkeys(parts))
    invalid = [p for p in deduped if p not in QUIZ_TEMPLATE_KEYS]
    if invalid:
        valid_str = ", ".join(QUIZ_TEMPLATE_KEYS + ("all",))
        raise ValueError(f"Invalid quiz template {invalid}. Valid choices: {valid_str}")
    return deduped


def resolve_quiz_default_count(cfg: Any, template_key: str) -> int:
    """Resolve configured default question count for a quiz template."""
    fallback = _QUIZ_TEMPLATE_DEFAULTS.get(template_key, 10)
    if cfg is not None and hasattr(cfg, "get_quiz_config"):
        val = cfg.get_quiz_config(template_key, "count", fallback)
        try:
            return int(val)
        except (TypeError, ValueError):
            return fallback
    defaults = (cfg.get("quiz_defaults") if cfg is not None and hasattr(cfg, "get") else None) or {}
    tmpl_val = defaults.get(template_key, fallback)
    if isinstance(tmpl_val, dict):
        return int(tmpl_val.get("count", fallback))
    return int(tmpl_val or fallback)


def get_capabilities_payload(cfg: Any) -> Dict[str, Any]:
    """Return shared compile categories and quiz templates payload for Dashboard & API."""
    quiz_list: List[Dict[str, Any]] = []
    for tmpl in QUIZ_TEMPLATES:
        item = dict(tmpl)
        item["default_count"] = resolve_quiz_default_count(cfg, tmpl["key"])
        quiz_list.append(item)

    return {
        "compile_categories": [dict(c) for c in COMPILE_CATEGORIES],
        "quiz_templates": quiz_list,
    }


__all__ = [
    "COMPILE_CATEGORIES",
    "COMPILE_CATEGORY_KEYS",
    "QUIZ_TEMPLATES",
    "QUIZ_TEMPLATE_KEYS",
    "get_capabilities_payload",
    "parse_compile_categories",
    "parse_quiz_templates",
    "resolve_quiz_default_count",
]
