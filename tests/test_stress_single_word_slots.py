# -*- coding: utf-8 -*-
"""0-token deterministic stress test suite for single-word 4-POS slot frames and routing."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from librarian.config import config
from librarian.linguistics import LinguisticEngine as LE
from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer
from librarian.linguistics_core.slot_frame import SlotFrame

PEDLEX_DB = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"

pytestmark = pytest.mark.skipif(not PEDLEX_DB.exists(), reason="pedlex.db not available")

_ALLOWED_BRACKET_SLASH = (
    "[someone/something]",
    "[something/someone]",
    "a/an",
    "was/were",
    "is/are",
    "has/have",
    "do/does",
    "he/she",
    "his/her",
    "him/her",
    "s/es",
)


def _disable_llm(monkeypatch) -> None:
    orig_get = config.get
    monkeypatch.setattr(
        config,
        "get",
        lambda k, default=None: False
        if k
        in (
            "enable_llm_lexical_distractors",
            "enable_llm_distractor_rerank",
            "enable_llm_vocab_selection",
            "enable_llm_disambiguation",
        )
        else orig_get(k, default),
    )


def _stride_sample(items: List[Any], n: int) -> List[Any]:
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _extract_first_example(sense: Dict[str, Any]) -> str:
    for ex in sense.get("examples") or []:
        txt = ex.get("text") if isinstance(ex, dict) else str(ex or "")
        txt = txt.strip()
        if txt and len(txt.split()) >= 4 and len(txt.split()) <= 25:
            return txt
    return ""


def _load_stratified_single_words() -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(PEDLEX_DB))
    try:
        rows = conn.execute(
            "SELECT word, pos, data_json FROM ldoce "
            "WHERE kind = 'article' AND pos IN ('noun', 'verb', 'adjective', 'adverb') "
            "ORDER BY word"
        ).fetchall()
    finally:
        conn.close()

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for word, pos, raw in rows:
        if not word or not word.isalpha() or len(word) < 3:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        senses = data.get("senses") or []
        if not senses or not isinstance(senses[0], dict):
            continue
        s0 = senses[0]
        cefr = str(s0.get("cefr") or "").strip().upper()
        if cefr not in ("A1", "A2", "B1", "B2", "C1"):
            continue
        ex = _extract_first_example(s0)
        if not ex or not re.search(rf"\b{re.escape(word)}\w*\b", ex, re.I):
            continue
        gram = str(s0.get("grammar") or "").lower()
        defn = str(s0.get("definition") or "").strip()
        if not defn:
            continue
        pats = [str(p).strip() for p in (s0.get("patterns") or []) if str(p).strip()]
        item = {
            "word": word,
            "pos": "adj" if pos == "adjective" else ("adv" if pos == "adverb" else pos),
            "cefr": cefr,
            "grammar": gram,
            "definition": defn,
            "quote": ex,
            "pattern": pats[0] if pats else "",
        }
        if pos == "noun":
            if "uncountable" in gram and "countable" not in gram.replace("uncountable", ""):
                buckets["noun_uncountable"].append(item)
            elif "plural" in gram and "countable" not in gram and "singular" not in gram:
                buckets["noun_plural"].append(item)
            else:
                buckets["noun_regular"].append(item)
        elif pos == "verb":
            if any(" to " in p or p.endswith(" to") for p in pats):
                buckets["verb_to_or_prep"].append(item)
            else:
                buckets["verb_regular"].append(item)
        elif pos == "adjective":
            if "only before noun" in gram:
                buckets["adj_only_before"].append(item)
            elif "not before noun" in gram or "never before noun" in gram:
                buckets["adj_not_before"].append(item)
            else:
                buckets["adj_regular"].append(item)
        elif pos == "adverb":
            buckets["adv"].append(item)

    selected: List[Dict[str, Any]] = []
    quotas = [
        ("noun_uncountable", 10),
        ("noun_plural", 5),
        ("noun_regular", 20),
        ("verb_to_or_prep", 15),
        ("verb_regular", 20),
        ("adj_only_before", 8),
        ("adj_not_before", 7),
        ("adj_regular", 15),
        ("adv", 20),
    ]
    for bkey, q in quotas:
        selected.extend(_stride_sample(buckets[bkey], q))
    return selected


def test_stress_single_word_slots_and_routing(monkeypatch):
    _disable_llm(monkeypatch)
    sample = _load_stratified_single_words()
    assert len(sample) >= 80, f"Sample too small: {len(sample)}"

    proposer = LexicalDistractorProposer(LE)
    violations: Dict[str, List[str]] = defaultdict(list)
    total_built = 0
    proposer_eligible = 0

    for item in sample:
        word = item["word"]
        pos = item["pos"]
        sks = LE.build_precomputed_target_skeletons(
            [
                {
                    "word": word,
                    "part_of_speech": pos,
                    "cefr_level": item["cefr"],
                    "definition": item["definition"],
                    "quote": item["quote"],
                    "pattern": item["pattern"],
                }
            ],
            target_count=1,
            passage_level=item["cefr"],
        )
        if not sks:
            continue
        total_built += 1
        sk = sks[0]
        tw = str(sk.get("target_word") or "").strip()
        out_pos = str(sk.get("part_of_speech") or "").strip().lower()
        opts = [str(o).strip() for o in (sk.get("prescribed_options") or [])]
        o_lows = [o.lower() for o in opts]

        # 1. Option uniqueness & target presence (symbolic-owned items must strictly have 4 options;
        # proposer-eligible items may have sparse offline pools when LLM is disabled)
        is_elig = bool(proposer._collect_eligible([sk], item["cefr"]))
        if is_elig:
            proposer_eligible += 1
        if len(set(o_lows)) != len(o_lows) or (tw and tw.lower() not in o_lows):
            violations["DUPLICATE_OR_MISSING_TARGET"].append(f"[{pos}:{word}] tw={tw!r} -> {opts!r}")
        if not is_elig and len(opts) != 4:
            violations["SYMBOLIC_OWNED_SPARSE_OPTIONS"].append(f"[{pos}:{word}] tw={tw!r} -> {opts!r}")

        # 2. SlotFrame syntax invariants
        sf_raw = sk.get("cloze_slot_frame")
        sf_llm = None
        if sf_raw:
            sf_llm = SlotFrame.from_symbolic_str(sf_raw).to_llm_surface(
                example_txt=sk.get("authentic_example") or "",
                skeleton=sk,
            )[0]
        if sf_llm:
            issues: List[str] = []
            if sf_llm.count("____") != 1:
                issues.append(f"blanks={sf_llm.count('____')}")
            if "[[" in sf_llm or "]]" in sf_llm or sf_llm.count("[") != sf_llm.count("]"):
                issues.append("brackets")
            cleaned = sf_llm
            for ok_s in _ALLOWED_BRACKET_SLASH:
                cleaned = cleaned.replace(ok_s, "")
            if "/" in cleaned:
                issues.append(f"raw_slash({cleaned!r})")
            non_blank = re.sub(r"_{2,}", " ", sf_llm).lower()
            if tw and re.search(rf"\b{re.escape(tw.lower())}\b", non_blank):
                issues.append("self_leak")
            if issues:
                violations["SLOT_FRAME_SYNTAX"].append(f"[{pos}:{word}] tw={tw!r} frame={sf_llm!r} {issues}")

        # 3. Pure uncountable noun must not receive singular indefinite article before blank
        if (
            pos == "noun"
            and "uncountable" in item["grammar"]
            and "countable" not in item["grammar"].replace("uncountable", "")
            and sf_llm
            and re.search(r"\b(?:a|an|a\(n\))\s+_{2,}\b", sf_llm, re.I)
        ):
            violations["UNCOUNTABLE_ARTICLE_CLASH"].append(f"[noun:{word}] frame={sf_llm!r} gram={item['grammar']!r}")

        # 4. Attributive-only adjective must have a following word after blank
        if pos == "adj" and "only before noun" in item["grammar"] and sf_llm:
            after = sf_llm.split("____", 1)[1] if "____" in sf_llm else ""
            if not re.search(r"[a-zA-Z]{2,}", after):
                violations["ADJ_POSITION_CLASH"].append(f"[adj:{word}] only-before-noun frame={sf_llm!r}")

        # 5. No spurious `(set phrase)` tagging on ordinary single words
        if "(set phrase)" in out_pos:
            anc = str(sk.get("context_anchor") or "").strip().lower()
            if not (anc and LE.is_attested_phrase_slot(f"{anc} ____", tw.lower())):
                violations["SPURIOUS_SET_PHRASE_TAG"].append(
                    f"[{pos}:{word}] out_pos={out_pos!r} anc={anc!r} frame={sf_llm!r} mechs={sk.get('distractor_mechanisms')}"
                )

        # 6. Proposer routing coverage already counted above

    coverage = (proposer_eligible / total_built) if total_built else 0.0
    if coverage < 0.80:
        violations["PROPOSER_ROUTING_COVERAGE"].append(
            f"Only {proposer_eligible}/{total_built} ({coverage:.1%}) single words eligible for LexicalDistractorProposer (<80%)"
        )

    if violations:
        lines = [
            f"Single-word stress test ({total_built}/{len(sample)} built, proposer_eligible={proposer_eligible}/{total_built}={coverage:.1%}) found violations:"
        ]
        for kind, items in sorted(violations.items()):
            lines.append(f"  {kind}: {len(items)} violation(s)")
            for ex in items[:12]:
                lines.append(f"    - {ex}")
            if len(items) > 12:
                lines.append(f"    ... (+{len(items) - 12} more)")
        pytest.fail("\n".join(lines))


def test_stress_plural_alias_vs_article_extraction():
    plural_tantum = ["belongings", "surroundings", "goods", "earnings", "customs", "premises"]
    sent_tantum = "She packed her belongings, checked her surroundings, bought goods and collected earnings, passed customs, and left the premises."
    mined_tantum = {c["word"] for c in LE.mine_vocabulary_skeletons(sent_tantum, target_count=20)}
    missing_tantum = [w for w in plural_tantum if w not in mined_tantum]
    assert not missing_tantum, f"Plural-tantum articles dropped or singularized: {missing_tantum} (got {sorted(mined_tantum)})"

    alias_plurals = [
        ("diamonds", "diamond"),
        ("silks", "silk"),
        ("wares", "ware"),
        ("voices", "voice"),
        ("savings", "saving"),
        ("rivers", "river"),
        ("mountains", "mountain"),
        ("bridges", "bridge"),
        ("bottles", "bottle"),
        ("mirrors", "mirror"),
        ("gardens", "garden"),
        ("cameras", "camera"),
        ("engines", "engine"),
        ("candles", "candle"),
        ("helmets", "helmet"),
    ]
    surf_sent = (
        "The merchants displayed diamonds, silks, wares, bottles, mirrors, cameras, engines, candles, and helmets "
        "near rivers, mountains, bridges, and gardens while voices discussed their savings."
    )
    mined_alias = {c["word"] for c in LE.mine_vocabulary_skeletons(surf_sent, target_count=40)}
    leaked_plurals = [pl for pl, sg in alias_plurals if pl in mined_alias]
    assert not leaked_plurals, f"Plural aliases leaked without lemmatization: {leaked_plurals} (got {sorted(mined_alias)})"
