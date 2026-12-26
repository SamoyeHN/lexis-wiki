# -*- coding: utf-8 -*-
"""0-token deterministic stress test suite for the multi-word expression (MWE) symbolic pipeline."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from librarian.config import config
from librarian.linguistics import LinguisticEngine as LE
from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

PEDLEX_DB = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"

pytestmark = pytest.mark.skipif(not PEDLEX_DB.exists(), reason="pedlex.db not available")

_PREP_HEADS = {"in", "on", "at", "by", "for", "to", "under", "with", "out", "from"}
_LIGHT_VERB_HEADS = {"get", "take", "make", "have", "give", "keep", "put", "be"}
_PARTICLES_AND_PREPS = {
    "in", "off", "up", "down", "away", "back", "over", "into", "through",
    "on", "to", "for", "out", "with", "from", "around", "about",
    "by", "at", "under", "between", "against", "after", "before",
    "along", "across", "behind", "beyond", "aside", "apart", "ahead",
}
_BAD_PARTICIPLE_TARGETS = {
    "in", "on", "at", "by", "for", "with", "from", "to", "of",
    "a", "an", "the", "not", "no",
}
_ORPHAN_POSS_RE = re.compile(r"(?:^|\s)[’']s\b")
_AN_CONS_RE = re.compile(r"\ban\s+[bcdfgjklmnpqrstvwxyz]", re.I)

_ANCHOR_MWES: List[Tuple[str, str]] = [
    ("a little bit", "set phrase"),
    ("newcomer to", "collocation"),
    ("be in attendance", "set phrase"),
    ("to this day", "set phrase"),
    ("in the world", "set phrase"),
    ("no more than", "set phrase"),
    ("a hostage to fortune", "idiom"),
    ("go to great lengths", "idiom"),
    ("get rid of", "set phrase"),
    ("dates back to", "phrasal verb"),
    ("laugh out loud", "idiom"),
    ("regardless of", "set phrase"),
    ("for the first time", "set phrase"),
    ("at the time of", "set phrase"),
]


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


def _stride_sample(items: List[str], n: int) -> List[str]:
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _is_clean_phrase_key(k: str, min_w: int = 2, max_w: int = 5) -> bool:
    if not k or any(ch in k for ch in "/()[]…+") or _ORPHAN_POSS_RE.search(k):
        return False
    toks = k.split()
    if not (min_w <= len(toks) <= max_w):
        return False
    return all(t.replace("-", "").replace("'", "").replace("’", "").isalpha() for t in toks)


def _load_stratified_mwes() -> Dict[str, List[str]]:
    conn = sqlite3.connect(str(PEDLEX_DB))
    try:
        pv_rows = sorted(
            {
                r[0].strip().lower()
                for r in conn.execute("SELECT phrase_key FROM ldoce_phrase_index WHERE tier = 'phrasal_verb'")
                if r[0] and _is_clean_phrase_key(r[0].strip().lower(), 2, 3)
            }
        )
        idiom_rows = sorted(
            {
                r[0].strip().lower()
                for r in conn.execute("SELECT phrase_key FROM ldoce_phrase_index WHERE tier = 'idiom'")
                if r[0] and _is_clean_phrase_key(r[0].strip().lower(), 2, 5)
            }
        )
    finally:
        conn.close()

    prep_led = [k for k in idiom_rows if k.split()[0] in _PREP_HEADS]
    light_verb = [k for k in idiom_rows if k.split()[0] in _LIGHT_VERB_HEADS]
    general_idioms = [
        k for k in idiom_rows if k.split()[0] not in _PREP_HEADS and k.split()[0] not in _LIGHT_VERB_HEADS
    ]

    return {
        "phrasal_verb": _stride_sample(pv_rows, 50),
        "idiom": _stride_sample(general_idioms, 50),
        "prep_set_phrase": _stride_sample(prep_led, 30),
        "light_verb": _stride_sample(light_verb, 30),
    }


def _check_artifacts(text: str) -> List[str]:
    reasons: List[str] = []
    if any(tok in text for tok in ("…", "...", "+", "[", "]", "(", ")", "/")):
        reasons.append("punct")
    if _ORPHAN_POSS_RE.search(text):
        reasons.append("orphan_poss")
    if _AN_CONS_RE.search(text):
        reasons.append("an_consonant")
    return reasons


def test_stress_generate_phrase_distractors_invariants():
    strata = _load_stratified_mwes()
    pidx = LE._get_phrase_index()
    psyns = LE._get_phrase_synonyms()
    norm_poss = LE.normalize_phrase_possessives

    seen: set[str] = set()
    sample: List[Tuple[str, str]] = []
    for label, plist in strata.items():
        for p in plist:
            if p not in seen:
                seen.add(p)
                sample.append((label, p))
    for p, label in _ANCHOR_MWES:
        if p not in seen:
            seen.add(p)
            sample.append((f"anchor:{label}", p))

    violations: Dict[str, List[str]] = defaultdict(list)

    for label, phrase in sample:
        dists = LE.generate_phrase_distractors(phrase, count=3) or []
        d_lows = [str(d).strip().lower() for d in dists if str(d).strip()]

        # 1. Duplicate distractors or target echoed back
        if len(set(d_lows)) != len(d_lows) or phrase.lower() in d_lows:
            violations["DUPLICATE_OR_TARGET_IN_OPTS"].append(f"[{label}] {phrase!r} -> {dists!r}")

        # 2. pattern-tier leak
        pat_hits = [d for d in d_lows if pidx.get(d) == "pattern"]
        if pat_hits:
            violations["PATTERN_TIER_LEAK"].append(f"[{label}] {phrase!r} -> {pat_hits!r}")

        # 3. OALD punctuation / grammar artifacts
        art_hits = [(d, _check_artifacts(d)) for d in d_lows]
        art_hits = [(d, r) for d, r in art_hits if r]
        if art_hits:
            violations["ARTIFACT_LEAK"].append(f"[{label}] {phrase!r} -> {art_hits!r}")

        # 4. Synonym / possessive normalization collision
        t_syns = psyns.get(phrase.lower(), set())
        t_poss = norm_poss(phrase.lower())
        seen_poss = {t_poss}
        syn_hits: List[str] = []
        for d in d_lows:
            dp = norm_poss(d)
            if d in t_syns or dp in seen_poss:
                syn_hits.append(d)
            seen_poss.add(dp)
        if syn_hits:
            violations["SYNONYM_COLLISION"].append(f"[{label}] {phrase!r} -> {syn_hits!r} (all={dists!r})")

    if violations:
        lines = [f"MWE distractor stress test ({len(sample)} phrases) found violations:"]
        for kind, items in sorted(violations.items()):
            lines.append(f"  {kind}: {len(items)} violation(s)")
            for ex in items[:10]:
                lines.append(f"    - {ex}")
            if len(items) > 10:
                lines.append(f"    ... (+{len(items) - 10} more)")
        pytest.fail("\n".join(lines))


def test_stress_mwe_skeleton_and_half_slice_invariants(monkeypatch):
    _disable_llm(monkeypatch)
    strata = _load_stratified_mwes()
    pidx = LE._get_phrase_index()
    proposer = LexicalDistractorProposer(LE)

    subset: List[Tuple[str, str, str]] = []
    for p in strata["phrasal_verb"][:15]:
        subset.append(("phrasal verb", p, f"They decided to {p} yesterday."))
    for p in strata["idiom"][:15]:
        subset.append(("idiom", p, f"In this case, it was {p}."))
    for p in strata["prep_set_phrase"][:15]:
        subset.append(("set phrase", p, f"We noticed it {p} during the trip."))
    for p, pos in _ANCHOR_MWES[:15]:
        subset.append((pos, p, f"She mentioned {p} during the meeting."))

    violations: Dict[str, List[str]] = defaultdict(list)

    for pos, phrase, fallback_q in subset:
        sks = LE.build_precomputed_target_skeletons(
            [{"word": phrase, "part_of_speech": pos, "quote": fallback_q}],
            target_count=1,
            passage_level="B2",
        )
        if not sks:
            continue
        sk = sks[0]
        tw = str(sk.get("target_word") or "").strip()
        opts = [str(o).strip() for o in (sk.get("prescribed_options") or [])]
        o_lows = [o.lower() for o in opts]

        # 1. Unique 4 options
        if len(opts) != 4 or len(set(o_lows)) != 4:
            violations["UNIQUE_4_OPTIONS"].append(f"[{pos}] {phrase!r} (tw={tw!r}) -> {opts!r}")

        # 2. MWE must never leak into LexicalDistractorProposer (except intentionally routed open-slot half-slices)
        mechs = set((sk.get("distractor_mechanisms") or {}).values())
        _ALLOWED_PROPOSER_HALF_SLICES = (
            "half_slice_prepositional_verb_head",
            "half_slice_prep_all_noun",
            "half_slice_prep_the_noun_prep",
            "half_slice_compound_noun_modifier",
        )
        _is_routed_half_slice = any(
            any(frag in str(m or "").lower() for frag in _ALLOWED_PROPOSER_HALF_SLICES)
            for m in mechs
        )
        elig = proposer._collect_eligible([sk], "B2")
        if elig and not _is_routed_half_slice:
            violations["MWE_PROPOSER_LEAK"].append(
                f"[{pos}] {phrase!r} (out_pos={sk.get('part_of_speech')!r}, tw={tw!r})"
            )

        # 3. Slot frame invariants
        frame = sk.get("cloze_slot_frame")
        if frame:
            f_str = str(frame)
            f_issues: List[str] = []
            if f_str.count("____") != 1:
                f_issues.append(f"blanks={f_str.count('____')}")
            if "[[" in f_str or "]]" in f_str or f_str.count("[") != f_str.count("]"):
                f_issues.append("brackets")
            non_blank = re.sub(r"_{2,}", " ", f_str).lower()
            if tw and re.search(rf"\b{re.escape(tw.lower())}\b", non_blank):
                f_issues.append("self_leak")
            if f_issues:
                violations["SLOT_FRAME_LEAK"].append(f"[{pos}] {phrase!r} (tw={tw!r}) frame={f_str!r} {f_issues}")

        # 4. half_slice POS bugs
        mechs = set((sk.get("distractor_mechanisms") or {}).values())
        if "half_slice_participle_collocator" in mechs and tw.lower() in _BAD_PARTICIPLE_TARGETS:
            violations["HALF_SLICE_POS_BUG"].append(f"[{pos}] {phrase!r} -> participle target={tw!r}")
        p_toks = phrase.lower().split()
        if "half_slice_compound_noun_modifier" in mechs and len(p_toks) == 2 and p_toks[1] in _PARTICLES_AND_PREPS:
            violations["HALF_SLICE_POS_BUG"].append(f"[{pos}] {phrase!r} -> compound modifier on prep {p_toks[1]!r}")

        # 5. Option artifacts or pattern-tier leak (check distractors; input target itself may have a pattern key)
        bad_opts = []
        for o in o_lows:
            if o == tw.lower():
                continue
            rs = _check_artifacts(o)
            if pidx.get(o) == "pattern":
                rs.append("pattern_tier")
            if rs:
                bad_opts.append((o, rs))
        if bad_opts:
            violations["OPTION_ARTIFACT_OR_PATTERN"].append(f"[{pos}] {phrase!r} -> {bad_opts!r}")

    if violations:
        lines = [f"MWE skeleton stress test ({len(subset)} phrases) found violations:"]
        for kind, items in sorted(violations.items()):
            lines.append(f"  {kind}: {len(items)} violation(s)")
            for ex in items[:10]:
                lines.append(f"    - {ex}")
            if len(items) > 10:
                lines.append(f"    ... (+{len(items) - 10} more)")
        pytest.fail("\n".join(lines))


def test_phrasal_particle_double_key_guard_and_pipe_headword_cleanup():
    res_set = LE.collocation_half_slice(
        "set out",
        "After packing their bags, the explorers decided to set out for the mountains at dawn.",
        pos="phrasal verb",
    )
    assert res_set is not None
    assert res_set["target_slot"] == "out"
    assert len(res_set["distractors"]) == 3
    assert "off" not in res_set["distractors"], res_set["distractors"]

    res_fill = LE.collocation_half_slice(
        "fill in",
        "Please fill in this form carefully.",
        pos="phrasal verb",
    )
    assert res_fill is not None
    assert res_fill["target_slot"] == "in"
    assert len(res_fill["distractors"]) == 3
    assert "out" not in res_fill["distractors"], res_fill["distractors"]

    item = {
        "word": "find out (about something) | find out something (about something)",
        "part_of_speech": "phrasal verb",
        "definition": "to get some information about something/somebody by asking, reading, etc.",
        "quote": "The editor instructed him to find out the exact number of steps.",
        "example": "She didn't want her parents to find out.",
    }
    ctx = LE._preprocess_skeleton_target(
        item,
        single_word_targets=set(),
        batch_target_words=set(),
        nlp=LE.get_spacy(),
        passage_level="A2",
    )
    assert ctx is not None
    assert "|" not in ctx.w, ctx.w
    assert ctx.w == "find out", ctx.w


def test_l1_uniqueness_gate_disambiguates_distinct_phrasal_verb_particles():
    from librarian.processor import WikiProcessor

    distinct_quiz = {
        "questions": [
            {
                "target_word": "out",
                "question": "I need to find ____ what time the train leaves tomorrow.",
                "options": ["down", "up", "out", "off"],
                "correct_answer_index": 2,
            },
            {
                "target_word": "out",
                "question": "The hikers will set ____ at dawn to reach the mountain top.",
                "options": ["down", "in", "back", "out"],
                "correct_answer_index": 3,
            },
        ]
    }
    _, defects_distinct = WikiProcessor.audit_quiz_integrity(distinct_quiz)
    assert not any("Duplicate target word/lemma" in d for d in defects_distinct), defects_distinct

    dup_quiz = {
        "questions": [
            {
                "target_word": "out",
                "question": "The hikers will set ____ at dawn to reach the mountain top.",
                "options": ["down", "in", "back", "out"],
                "correct_answer_index": 3,
            },
            {
                "target_word": "out",
                "question": "Every morning she sets ____ early for the harbour.",
                "options": ["down", "in", "back", "out"],
                "correct_answer_index": 3,
            },
        ]
    }
    flagged_dup, defects_dup = WikiProcessor.audit_quiz_integrity(dup_quiz)
    assert 1 in flagged_dup and any("Duplicate target word/lemma" in d for d in defects_dup), (flagged_dup, defects_dup)


def test_bare_particle_half_slice_restores_base_headword_in_unit_headwords_and_audit(monkeypatch):
    from librarian.expert_auditor import ExpertAuditor
    from librarian.processor import WikiProcessor
    from librarian.processor_core.quiz_prompt_context import QuizPromptContext, _build_vocabulary_context

    specs = [
        {
            "target_word": "associate",
            "base_headword": "associate",
            "part_of_speech": "verb",
            "definition": "to make a connection",
            "prescribed_options": ["associate", "disregard", "dissociate", "differentiate"],
            "correct_answer_index": 0,
        },
        {
            "target_word": "up",
            "base_headword": "bring up",
            "part_of_speech": "phrasal verb",
            "definition": "to care for a child",
            "prescribed_options": ["down", "off", "up", "out"],
            "correct_answer_index": 2,
        },
    ]
    ctx = QuizPromptContext(blueprint_specs=specs)
    monkeypatch.setattr(LE, "build_precomputed_target_skeletons", classmethod(lambda cls, *a, **kw: specs))
    _build_vocabulary_context(
        WikiProcessor,
        {"cefr_level": "C1", "vocabulary": [{"word": "associate", "part_of_speech": "verb"}, {"word": "bring up", "part_of_speech": "phrasal verb"}]},
        2,
        ctx,
    )
    assert ctx.unit_headwords == ["associate", "bring up"], ctx.unit_headwords

    prompt_txt = ExpertAuditor.format_quiz_for_blind_audit(
        source_text="",
        questions=[
            {
                "target_word": "associate",
                "question": "Many people tend to ____ smell with memory.",
                "options": ["associate", "disregard", "dissociate", "differentiate"],
                "correct_answer_index": 0,
            },
            {
                "target_word": "up",
                "question": "Her grandmother helped bring ____ the children.",
                "options": ["down", "off", "up", "out"],
                "correct_answer_index": 2,
            },
        ],
        unit_headwords=ctx.unit_headwords,
    )
    assert "Target Word to Assess: bring up (blank: up)" in prompt_txt, prompt_txt
