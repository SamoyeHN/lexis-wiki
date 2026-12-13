"""Two-stage WSD logging session and 1-token LLM arbitration mixin."""

from __future__ import annotations

import datetime
import logging
import threading
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from .wsd_arbiter import WsdArbiter

logger = logging.getLogger("librarian.linguistics")


class WsdArbitrationMixin:
    """WSD session logging and Top-K candidate 1-token local LLM arbitration facade."""

    _wsd_session_local = threading.local()

    @classmethod
    @contextmanager
    def wsd_log_session(cls, unit_name: str = "unit"):
        """
        Context manager that aggregates all Top-K LLM WSD arbitration calls within a unit
        into a single consolidated log file (`logs/<timestamp>_extract_wsd_<unit>_TEXT_MODE.log`).
        Supports re-entrant nesting so outer unit sessions absorb inner vocabulary/expression calls.
        """
        active = getattr(cls._wsd_session_local, "session", None)
        if active is not None:
            if unit_name and unit_name not in ("unit", "vocabulary", "expressions") and active.get("unit_name") in ("unit", "vocabulary", "expressions"):
                active["unit_name"] = unit_name
            yield active
            return

        session = {
            "unit_name": unit_name or "unit",
            "model": None,
            "records": [],
            "start_time": datetime.datetime.now(),
        }
        cls._wsd_session_local.session = session
        try:
            yield session
        finally:
            cls._wsd_session_local.session = None
            records = session.get("records", [])
            # Write consolidated log only when at least one non-cached LLM arbitration ran
            has_new_llm_call = any(not r.get("cached", False) for r in records)
            if records and has_new_llm_call:
                end_time = datetime.datetime.now()
                duration = (end_time - session["start_time"]).total_seconds()
                try:
                    from librarian.config import config
                    from librarian.logger import log_wsd_session
                    log_wsd_session(
                        unit_name=session.get("unit_name") or "unit",
                        model=session.get("model") or config.get("model") or "unknown",
                        records=records,
                        duration=duration,
                        start_time=session["start_time"],
                        end_time=end_time,
                    )
                except Exception:
                    pass

    @classmethod
    def disambiguate_via_llm(
        cls,
        item_name: str,
        sentence: str,
        candidates: List[Dict[str, Any]],
        model: Optional[str] = None,
        discourse_context: str = "",
        target_pos: Optional[str] = None,
        allow_none: bool = False,
        none_label: Optional[str] = None,
    ) -> int:
        """
        Neuro-Symbolic Zero-Hallucination LLM Reranker.
        Delegates 1-token arbitration to `WsdArbiter`, returning the chosen 0-based
        candidate index or `-1` on error or explicit NONE rejection.
        """
        def _resolve_model(explicit_model: Optional[str]) -> str:
            from librarian.config import config
            return str(
                explicit_model
                or config.get("wsd_model")
                or config.get("judge_model")
                or config.get("model")
                or ""
            ).strip()

        def _call_llm(prompt: str, resolved_model: Optional[str]) -> str:
            from librarian.llm import llm
            return llm.chat(
                [{"role": "user", "content": prompt}],
                model=resolved_model,
                json_format=False,
                temperature=0.0,
                skip_log=True,
            )

        arbiter = WsdArbiter(
            llm_caller=_call_llm,
            cache_store=getattr(cls, "_wsd_llm_cache", None),
            session_getter=lambda: getattr(cls._wsd_session_local, "session", None),
            model_resolver=_resolve_model,
        )
        result = arbiter.disambiguate(
            item_name,
            sentence,
            candidates,
            model=model,
            discourse_context=discourse_context,
            target_pos=target_pos,
            allow_none=allow_none,
            none_label=none_label,
        )
        if result.error is not None:
            logger.warning(
                f"WSD LLM arbitration rejected/failed for '{item_name}' (skipping candidate): {result.error}"
            )
            return -1
        return result.chosen_idx


__all__ = ["WsdArbitrationMixin"]
