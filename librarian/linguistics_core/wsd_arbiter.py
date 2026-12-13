"""Standalone, dependency-injected 1-token WSD arbitration service."""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

_GRAM_TAGS = (
    "plural",
    "singular",
    "only before noun",
    "not before noun",
    "uncountable",
    "countable",
    "intransitive",
    "transitive",
    "disapproving",
    "approving",
    "figurative",
    "technical",
    "literary",
    "humorous",
)


@dataclass(frozen=True)
class WsdArbitrationResult:
    """Immutable outcome of a single 1-token WSD arbitration request."""

    chosen_idx: int
    raw_reply: str = ""
    prompt: str = ""
    options_text: List[str] = field(default_factory=list)
    error: Optional[str] = None
    duration: float = 0.0
    cached: bool = False
    rejected_as_none: bool = False


class WsdArbiter:
    """Zero-hallucination Top-K candidate reranker via an injected 1-token LLM caller."""

    def __init__(
        self,
        llm_caller: Callable[[str, Optional[str]], str],
        cache_store: Optional[Dict[str, Tuple[int, str]]] = None,
        session_getter: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        model_resolver: Optional[Callable[[Optional[str]], str]] = None,
    ) -> None:
        self._llm_caller = llm_caller
        self._cache_store = cache_store if cache_store is not None else {}
        self._session_getter = session_getter
        self._model_resolver = model_resolver

    def disambiguate(
        self,
        item_name: str,
        sentence: str,
        candidates: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        discourse_context: str = "",
        target_pos: Optional[str] = None,
        allow_none: bool = False,
        none_label: Optional[str] = None,
    ) -> WsdArbitrationResult:
        """Select the best candidate sense index, or `-1` on error or explicit NONE rejection."""
        if not candidates:
            return WsdArbitrationResult(chosen_idx=-1, error="No candidates")
        if len(candidates) == 1 and not allow_none:
            return WsdArbitrationResult(chosen_idx=0, raw_reply="A")

        active_model = self._model_resolver(model) if self._model_resolver else str(model or "").strip()

        cand_letters = [chr(ord("A") + i) for i in range(min(len(candidates), 20))]
        unique_poses = {
            str(c.get("pos") or "").strip()
            for c in candidates[: len(cand_letters)]
            if str(c.get("pos") or "").strip()
        }
        eff_pos_target = str(target_pos or "").strip().lower()
        shared_pos = next(iter(unique_poses)) if len(unique_poses) == 1 else ""
        if not eff_pos_target and shared_pos:
            eff_pos_target = shared_pos.lower()

        options_text: List[str] = []
        cand_sig_parts: List[str] = []
        for idx, cand in enumerate(candidates[: len(cand_letters)]):
            pos_str = (
                f"({cand.get('pos', '')}) "
                if (cand.get("pos") and (not shared_pos or len(unique_poses) > 1))
                else ""
            )
            raw_s = cand.get("raw_sense") if isinstance(cand.get("raw_sense"), dict) else {}
            defn_str = str(cand.get("definition", "")).strip()
            signpost_raw = str(cand.get("signpost") or raw_s.get("signpost") or "").strip()
            signpost_str = (
                f"[{signpost_raw.upper()}] "
                if signpost_raw and f"[{signpost_raw.lower()}]" not in defn_str.lower()
                else ""
            )
            gram_raw = str(raw_s.get("grammar") or "").strip()
            gram_str = (
                f"{gram_raw} "
                if any(tag in gram_raw.lower() for tag in _GRAM_TAGS)
                and gram_raw.lower() not in defn_str.lower()
                else ""
            )
            pats = list(cand.get("patterns") or ([cand["pattern"]] if cand.get("pattern") else []))
            if not pats and raw_s.get("collocations"):
                for col_item in (raw_s.get("collocations") or [])[:2]:
                    col_p = (
                        col_item.get("pattern")
                        if isinstance(col_item, dict)
                        else str(col_item or "")
                    )
                    if col_p:
                        pats.append(str(col_p))
            pat_str = f" [Pattern: {', '.join(str(p) for p in pats[:2] if p)}]" if pats else ""
            exs = cand.get("examples") or []
            ex_str = f' (e.g. "{str(exs[0]).strip()}")' if exs and str(exs[0]).strip() else ""
            options_text.append(
                f"{cand_letters[idx]}. {pos_str}{signpost_str}{gram_str}{defn_str}{pat_str}{ex_str}"
            )
            cand_sig_parts.append(
                f"{cand.get('pos', '')}:{signpost_str}{gram_str}{defn_str}:{pat_str}"
            )

        none_letter: Optional[str] = None
        valid_letters = list(cand_letters)
        none_text = (
            none_label
            or "None of the above — literal compositional meaning of the individual words (NOT an idiomatic sense)"
        )
        if allow_none and len(cand_letters) < 20:
            none_letter = chr(ord("A") + len(cand_letters))
            valid_letters.append(none_letter)
            options_text.append(f"{none_letter}. [NONE / LITERAL] {none_text}")

        ctx_clean = str(discourse_context or "").strip()
        pos_header = f" ({eff_pos_target or shared_pos})" if (eff_pos_target or shared_pos) else ""
        if ctx_clean and ">>" in ctx_clean and "<<" in ctx_clean:
            context_section = (
                f"Select the single best dictionary sense for '{item_name}'{pos_header}.\n\n"
                f"Passage Context (target sentence in >>...<<):\n"
                f'"{ctx_clean}"\n\n'
            )
        else:
            ctx_block = (
                f'Surrounding Context:\n"{ctx_clean}"\n\n'
                if (ctx_clean and ctx_clean != sentence.strip())
                else ""
            )
            context_section = (
                f"Select the single best dictionary sense for '{item_name}'{pos_header} as used in this sentence:\n"
                f'"{sentence}"\n\n'
                f"{ctx_block}"
            )

        pos_constraint_instruction = ""
        if eff_pos_target:
            pos_constraint_instruction = (
                f"- MANDATORY PART-OF-SPEECH INVARIANT: '{item_name}' functions as a {eff_pos_target.upper()} in this context. "
                f"You MUST select a candidate sense matching this exact part of speech ({eff_pos_target}). "
                f"NEVER choose a verb definition for a noun context or a noun definition for a verb context.\n"
            )
        elif len(unique_poses) > 1:
            pos_constraint_instruction = (
                f"- GRAMMATICAL PART-OF-SPEECH CHECK: Candidates span multiple parts of speech ({', '.join(sorted(unique_poses))}). "
                f"First verify how '{item_name}' functions syntactically in the target sentence, "
                f"and ONLY select a candidate whose (pos) tag matches that grammatical role.\n"
            )

        none_instruction = (
            f"- If NONE of the idiomatic senses fit and the words are used in their ordinary literal compositional sense, reply with {none_letter}.\n"
            if none_letter
            else ""
        )
        prompt = (
            f"{context_section}"
            f"Candidate Senses:\n" + "\n".join(options_text) + "\n\n"
            f"Instructions:\n"
            f"{pos_constraint_instruction}"
            f"- Match the candidate whose definition, [SIGNPOST], and [Pattern: ...] best fit how '{item_name}' is used in the target sentence.\n"
            f"- Match the semantic domain of the governing verb or argument in the sentence (e.g., speaking/writing/expressing an argument vs. thinking/remembering vs. seeing/hearing), rather than merely matching a preposition in an example sentence.\n"
            f"- Respect selectional restrictions (e.g., 'if a [subject] ...', animate vs. inanimate arguments) and register/domain tags ([formal], [informal], [spoken], [technical], [disapproving]).\n"
            f"- Prefer core general senses over narrow technical, legal, medical, or [spoken]/[informal] senses unless the context clearly requires them.\n"
            f"{none_instruction}"
            f"Reply with ONLY the single capital letter ({valid_letters[0]}-{valid_letters[-1]}):"
        )

        cache_raw = (
            f"{active_model}|v8|{item_name.strip().lower()}|{eff_pos_target}|"
            f"{allow_none}|{none_label or ''}|{sentence.strip()}|{ctx_clean}|{'||'.join(cand_sig_parts)}"
        )
        cache_key = hashlib.sha1(cache_raw.encode("utf-8")).hexdigest()

        active_session = self._session_getter() if self._session_getter else None
        if cache_key in self._cache_store:
            cached_idx, cached_raw = self._cache_store[cache_key]
            valid_cached_none = allow_none and cached_idx == -1
            valid_cached_cand = 0 <= cached_idx < len(candidates)
            if valid_cached_none or valid_cached_cand:
                self._record_session(
                    active_session,
                    active_model=active_model,
                    item_name=item_name,
                    sentence=sentence,
                    ctx_clean=ctx_clean,
                    candidates=candidates,
                    options_text=options_text,
                    prompt=prompt,
                    chosen_idx=cached_idx,
                    raw_reply=cached_raw,
                    error=None,
                    duration=0.0,
                    cached=True,
                )
                return WsdArbitrationResult(
                    chosen_idx=cached_idx,
                    raw_reply=cached_raw,
                    prompt=prompt,
                    options_text=options_text,
                    error=None,
                    duration=0.0,
                    cached=True,
                    rejected_as_none=valid_cached_none,
                )

        chosen_idx = -1
        raw = ""
        err_msg: Optional[str] = None
        rejected_as_none = False
        t0 = datetime.datetime.now()
        try:
            resp = self._llm_caller(prompt, active_model or None)
            call_dur = (datetime.datetime.now() - t0).total_seconds()
            raw = (resp or "").strip()
            parsed_letter = self._parse_option_letter(raw, valid_letters)
            if parsed_letter is None:
                err_msg = (
                    f"WSD LLM arbitration returned unparseable option '{raw[:80]}' "
                    f"for '{item_name}' (valid options: {', '.join(valid_letters)})"
                )
            elif none_letter and parsed_letter == none_letter:
                chosen_idx = -1
                rejected_as_none = True
            else:
                chosen_idx = cand_letters.index(parsed_letter)
        except Exception as exc:
            call_dur = (datetime.datetime.now() - t0).total_seconds()
            err_msg = str(exc)

        if err_msg is None and (0 <= chosen_idx < len(candidates) or rejected_as_none):
            self._cache_store[cache_key] = (chosen_idx, raw)

        self._record_session(
            active_session,
            active_model=active_model,
            item_name=item_name,
            sentence=sentence,
            ctx_clean=ctx_clean,
            candidates=candidates,
            options_text=options_text,
            prompt=prompt,
            chosen_idx=chosen_idx,
            raw_reply=raw,
            error=err_msg,
            duration=call_dur,
            cached=False,
        )
        return WsdArbitrationResult(
            chosen_idx=chosen_idx,
            raw_reply=raw,
            prompt=prompt,
            options_text=options_text,
            error=err_msg,
            duration=call_dur,
            cached=False,
            rejected_as_none=rejected_as_none,
        )

    @staticmethod
    def _parse_option_letter(raw: str, valid_letters: List[str]) -> Optional[str]:
        if raw.startswith("{") and raw.endswith("}"):
            try:
                data = json.loads(raw)
                for k in ("answer", "choice", "selected", "letter"):
                    val = str(data.get(k, "")).strip().upper()
                    if val in valid_letters:
                        return val
                matching_keys = [
                    k.strip().upper()
                    for k in data.keys()
                    if k.strip().upper() in valid_letters
                ]
                if len(matching_keys) == 1:
                    return matching_keys[0]
            except (json.JSONDecodeError, AttributeError, TypeError):
                pass

        raw_upper = raw.upper()
        is_refusal = any(
            ref_kw in raw_upper
            for ref_kw in ("NEITHER", "NONE OF", "NO OPTION", "NOT LISTED", "CANNOT")
        )
        if is_refusal:
            return None

        m = re.search(r"\b(?:OPTION\s+)?([A-T])\b", raw_upper)
        if m and m.group(1) in valid_letters:
            return m.group(1)
        for letter in valid_letters:
            if raw_upper.startswith(letter):
                return letter
        return None

    @staticmethod
    def _record_session(
        active_session: Optional[Dict[str, Any]],
        *,
        active_model: str,
        item_name: str,
        sentence: str,
        ctx_clean: str,
        candidates: List[Dict[str, Any]],
        options_text: List[str],
        prompt: str,
        chosen_idx: int,
        raw_reply: str,
        error: Optional[str],
        duration: float,
        cached: bool,
    ) -> None:
        if active_session is None:
            return
        active_session["model"] = active_session.get("model") or active_model
        active_session["records"].append(
            {
                "item_name": item_name,
                "sentence": sentence,
                "discourse_context": ctx_clean,
                "candidates": candidates,
                "options_text": options_text,
                "prompt": prompt,
                "chosen_idx": chosen_idx,
                "raw_reply": raw_reply,
                "error": error,
                "duration": duration,
                "cached": cached,
            }
        )


__all__ = ["WsdArbiter", "WsdArbitrationResult"]
