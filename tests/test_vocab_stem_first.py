"""Unit tests for Stem-First + Abstract Distractor-Plan v2 vocabulary quiz pipeline."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from librarian.evaluator_core.log_auditor import LogEvaluator
from librarian.linguistics_core.vocab_stem_first_pipeline import (
    assemble_phrase_round_robin_distractors,
    assemble_round_robin_distractors,
    generate_stem_first_vocab_quiz,
)


def test_assemble_round_robin_keeps_plan3_opposite_and_allows_two_word_prep():
    raw = [
        {"word": "ignore", "angle": "valency_trap"},
        {"word": "dismiss", "angle": "valency_trap"},
        {"word": "concur", "angle": "orthogonal"},
        {"word": "coincide", "angle": "orthogonal"},
        {"word": "flout", "angle": "opposite"},
        {"word": "defy", "angle": "opposite"},
    ]
    picked, gates = assemble_round_robin_distractors(
        target_word="comply",
        surface_form="comply",
        pos="verb",
        stem="All staff must ____ with the new safety policy.",
        raw_distractors=raw,
        avoid_synonyms=set(),
        cefr_level="C1",
    )
    assert picked == ["ignore", "concur", "flout"]
    assert gates["fallback_backfill"] == 0

    prep_picked, _ = assemble_round_robin_distractors(
        target_word="despite",
        surface_form="despite",
        pos="preposition",
        stem="They hiked to the top ____ the heavy rain.",
        raw_distractors=[
            {"word": "because of", "angle": "reason"},
            {"word": "owing to", "angle": "result"},
            {"word": "although", "angle": "conjunction_trap"},
        ],
        avoid_synonyms={"in spite of"},
        cefr_level="C1",
    )
    assert "because of" in prep_picked
    assert "owing to" in prep_picked
    assert "although" in prep_picked


def test_assemble_round_robin_respects_avoid_synonyms_leak_and_fallback():
    raw = [
        {"word": "forecasts", "angle": "synonym_should_drop"},
        {"word": "model", "angle": "leaked_in_stem"},
        {"word": "recalls", "angle": "opposite"},
    ]
    picked, gates = assemble_round_robin_distractors(
        target_word="predicts",
        surface_form="predicts",
        pos="verb",
        stem="The latest model ____ a sharp drop in demand.",
        raw_distractors=raw,
        avoid_synonyms={"forecasts"},
        cefr_level="C1",
        fallback_options=["dismisses", "confirms", "ignores"],
    )
    assert "forecasts" not in picked
    assert "model" not in picked
    assert "recalls" in picked
    assert len(picked) == 3
    assert gates["leak_rejected"] == 1
    assert gates["fallback_backfill"] == 2


def test_assemble_round_robin_rejects_wrong_pos_distractor():
    raw = [
        {"word": "deficit", "angle": "opposite"},
        {"word": "insolvent", "angle": "opposite"},
        {"word": "prolific", "angle": "orthogonal"},
        {"word": "philanthropic", "angle": "valency_trap"},
    ]
    picked, gates = assemble_round_robin_distractors(
        target_word="profitable",
        surface_form="profitable",
        pos="adjective",
        stem="The startup struggled for years to become ____ in a saturated market.",
        raw_distractors=raw,
        avoid_synonyms=set(),
        cefr_level="C1",
    )
    assert "deficit" not in picked
    assert picked == ["insolvent", "prolific", "philanthropic"]
    assert gates["pos_rejected"] == 1

    # UK/US spelling variants of the target must be rejected, while US-spelled distractors pass POS check
    from librarian.linguistics_core.vocab_stem_first_pipeline import _matches_target_pos

    assert _matches_target_pos("analyze", "verb") is True
    picked_var, gates_var = assemble_round_robin_distractors(
        target_word="color",
        surface_form="color",
        pos="noun",
        stem="She chose a bright ____ for the living room wall.",
        raw_distractors=[
            {"word": "colour", "angle": "opposite"},
            {"word": "texture", "angle": "opposite"},
            {"word": "shape", "angle": "orthogonal"},
            {"word": "pattern", "angle": "valency_trap"},
        ],
        avoid_synonyms=set(),
        cefr_level="B1",
    )
    assert "colour" not in picked_var
    assert picked_var == ["texture", "shape", "pattern"]
    assert gates_var["family_rejected"] == 1


def test_assemble_phrase_round_robin_gates_and_soft_pedlex_priority(monkeypatch):
    import librarian.linguistics_core.vocab_stem_first_pipeline as vsp

    attested = {"in accordance with", "to the letter", "by way of"}
    monkeypatch.setattr(vsp, "_is_pedlex_attested_phrase", lambda p: p.strip().lower() in attested)

    # Blocks avoid_synonyms, single word, stem leak, syn group, and prefers PedLex-attested within angle bucket
    picked, gates = assemble_phrase_round_robin_distractors(
        target_word="of the order of",
        surface_form="of the order of",
        stem="The renovation costs for the historic manor are ____ five million dollars.",
        raw_distractors=[
            {"word": "to the tune of", "angle": "opposite"},  # in avoid_synonyms
            {"word": "approximately", "angle": "opposite"},   # single word
            {"word": "historic manor", "angle": "opposite"},  # leaked in stem
            {"word": "custom invented phrase", "angle": "opposite"},  # unattested
            {"word": "to the letter", "angle": "opposite"},   # attested -> should win bucket!
            {"word": "in accordance with", "angle": "orthogonal"},
            {"word": "on the order of", "angle": "valency_trap"},  # syn group variant -> rejected!
            {"word": "by way of", "angle": "valency_trap"},
        ],
        avoid_synonyms={"to the tune of"},
    )
    assert picked == ["to the letter", "in accordance with", "by way of"]
    assert gates["avoid_rejected"] == 1
    assert gates["shape_rejected"] == 1
    assert gates["leak_rejected"] == 1
    assert gates["syn_group_rejected"] == 1

    # Blocks _FRAME_PREP_SYNONYM_GROUPS collision
    picked_syn, gates_syn = assemble_phrase_round_robin_distractors(
        target_word="in light of",
        surface_form="in light of",
        stem="The policy was updated ____ new evidence.",
        raw_distractors=[
            {"word": "in view of", "angle": "orthogonal"},
            {"word": "in spite of", "angle": "opposite"},
            {"word": "at the expense of", "angle": "orthogonal"},
            {"word": "in accordance with", "angle": "valency_trap"},
        ],
        avoid_synonyms=set(),
    )
    assert "in view of" not in picked_syn
    assert gates_syn["syn_group_rejected"] == 1
    assert len(picked_syn) == 3

    # Blocks target substring containment ("days on end" for "on end")
    picked_sub, gates_sub = assemble_phrase_round_robin_distractors(
        target_word="on end",
        surface_form="on end",
        stem="The wooden plank was stood ____ against the wall.",
        raw_distractors=[
            {"word": "days on end", "angle": "orthogonal"},
            {"word": "flat out", "angle": "opposite"},
            {"word": "one by one", "angle": "orthogonal"},
            {"word": "on a whim", "angle": "valency_trap"},
        ],
        avoid_synonyms=set(),
    )
    assert "days on end" not in picked_sub
    assert gates_sub["substring_rejected"] == 1
    assert len(picked_sub) == 3

    # Blocks bidirectional substring / single-word headword-family overlap in fallback ("approve" for "approve of")
    # while still allowing multi-word particle contrasts ("give in" for "give up")
    picked_fb, gates_fb = assemble_phrase_round_robin_distractors(
        target_word="approve of",
        surface_form="approve of",
        stem="Her parents didn't ____ her decision to drop out.",
        raw_distractors=[],
        avoid_synonyms=set(),
        fallback_options=["approve", "approved", "object to", "frown on", "care for"],
    )
    assert "approve" not in picked_fb
    assert "approved" not in picked_fb
    assert picked_fb == ["object to", "frown on", "care for"]
    assert gates_fb["substring_rejected"] == 2

    picked_pv, _ = assemble_phrase_round_robin_distractors(
        target_word="give up",
        surface_form="give up",
        stem="Never ____ your dreams.",
        raw_distractors=[
            {"word": "give in", "angle": "opposite"},
            {"word": "carry on", "angle": "opposite"},
            {"word": "hold back", "angle": "orthogonal"},
        ],
        avoid_synonyms=set(),
    )
    assert "give in" in picked_pv

    # Blocks leading modal/negator fragments ("not mind", "can handle") in MWU distractors
    picked_mod, gates_mod = assemble_phrase_round_robin_distractors(
        target_word="care about",
        surface_form="care about",
        stem="He doesn't seem to ____ the rules.",
        raw_distractors=[
            {"word": "not mind", "angle": "opposite"},
            {"word": "can handle", "angle": "orthogonal"},
            {"word": "look after", "angle": "orthogonal"},
            {"word": "fall for", "angle": "orthogonal"},
            {"word": "turn down", "angle": "opposite"},
        ],
        avoid_synonyms=set(),
    )
    assert "not mind" not in picked_mod and "can handle" not in picked_mod
    assert gates_mod["shape_rejected"] == 2
    assert len(picked_mod) == 3


class _FakeLLM:
    def __init__(self, fail_r1: bool = False):
        self.calls: List[str] = []
        self.fail_r1 = fail_r1

    def chat(self, messages, task_name="", json_mode=False, **kwargs):
        self.calls.append(task_name)
        if task_name == "vocab_stem_and_plan":
            if self.fail_r1:
                raise RuntimeError("boom")
            return {
                "items": [
                    {
                        "id": 1,
                        "surface_form": "aware",
                        "question": "The board members were fully ____ of the risks.",
                        "distractor_plan": [
                            {"role": "valency_trap", "angle": "mental state adjective not taking of"},
                            {"role": "orthogonal", "angle": "emotional state unrelated to knowledge"},
                            {"role": "opposite", "angle": "adjective meaning completely ignorant"},
                        ],
                        "avoid_synonyms": ["conscious", "mindful", "informed"],
                    },
                    {
                        "id": 2,
                        "surface_form": "of the order of",
                        "question": "The solar farm produces ____ 500 megawatts.",
                        "distractor_plan": [
                            {"role": "opposite", "angle": "phrase expressing exact precision"},
                            {"role": "orthogonal", "angle": "phrase expressing legal compliance"},
                            {"role": "valency_trap", "angle": "prepositional frame with wrong preposition"},
                        ],
                        "avoid_synonyms": ["to the tune of", "in the region of"],
                    },
                ]
            }
        if task_name == "vocab_plan_distractors":
            return {
                "items": [
                    {
                        "id": 1,
                        "distractors": [
                            {"word": "informed", "angle": "valency_trap"},
                            {"word": "capable", "angle": "valency_trap"},
                            {"word": "anxious", "angle": "orthogonal"},
                            {"word": "reluctant", "angle": "orthogonal"},
                            {"word": "oblivious", "angle": "opposite"},
                            {"word": "ignorant", "angle": "opposite"},
                        ],
                    },
                    {
                        "id": 2,
                        "distractors": [
                            {"word": "to the tune of", "angle": "opposite"},
                            {"word": "to the letter", "angle": "opposite"},
                            {"word": "in accordance with", "angle": "orthogonal"},
                            {"word": "in the order of", "angle": "valency_trap"},
                            {"word": "in the presence of", "angle": "valency_trap"},
                        ],
                    },
                ]
            }
        if task_name == "vocab_explanations":
            return {
                "items": [
                    {"id": 1, "explanation": "Aware fits best."},
                    {"id": 2, "explanation": "Of the order of indicates approximate magnitude."},
                ]
            }
        raise AssertionError(f"Unexpected task: {task_name}")


def test_generate_stem_first_vocab_quiz_dual_track_and_fallback():
    specs = [
        {
            "target_word": "aware",
            "base_headword": "aware",
            "part_of_speech": "adjective",
            "definition": "knowing or realizing something",
            "cloze_slot_frame": "... be ____ of [something]",
            "options": ["aware", "fond", "tired", "proud"],
            "correct_answer_index": 0,
        },
        {
            "target_word": "of the order of",
            "base_headword": "of the order of",
            "part_of_speech": "phrase",
            "definition": "approximately something",
            "cloze_slot_frame": "... ____ [something]",
            "options": ["of the order of", "in the presence of", "to the tune of", "by way of"],
            "correct_answer_index": 0,
        },
    ]
    fake = _FakeLLM()
    res = generate_stem_first_vocab_quiz(specs, cefr_level="C1", vocab_content="", llm_client=fake)
    assert res is not None
    assert fake.calls == ["vocab_stem_and_plan", "vocab_plan_distractors", "vocab_explanations"]
    q0, q1 = res["questions"]
    # Single-word item used Round 2 options and blocked `informed` via avoid_synonyms
    assert q0["options"][0] == "aware"
    assert "informed" not in q0["options"]
    assert q0["options"] == ["aware", "capable", "anxious", "oblivious"]
    assert specs[0]["options"] == q0["options"]
    # Phrase item used Round 2 phrase_plan distractors, blocked `to the tune of` and `in the order of`, and synced back
    assert q1["options"][0] == "of the order of"
    assert "to the tune of" not in q1["options"]
    assert "in the order of" not in q1["options"]
    assert q1["options"] == ["of the order of", "to the letter", "in accordance with", "in the presence of"]
    assert specs[1]["options"] == q1["options"]

    assert generate_stem_first_vocab_quiz(specs, cefr_level="C1", llm_client=_FakeLLM(fail_r1=True)) is None


def test_extract_grammar_tag_prioritizes_valency_constructions():
    from librarian.linguistics import LinguisticEngine as LE
    from librarian.linguistics_core.vocab_stem_first_pipeline import _extract_grammar_tag

    def _tag(w: str) -> str:
        e = LE.get_ldoce_entry(w)
        s0 = next((s for s in (e.get("senses") or []) if "verb" in str(s.get("pos") or e.get("pos") or "").lower()), {})
        return _extract_grammar_tag(w, "verb", s0.get("definition", ""))

    t_suggest = _tag("suggest")
    assert "doing" in t_suggest and "that" in t_suggest
    t_mind = _tag("mind")
    assert "doing" in t_mind and ("that" in t_mind or "how" in t_mind)
    t_admit = _tag("admit")
    assert "+ speech" not in t_admit and "doing" in t_admit and "that" in t_admit
    t_deny = _tag("deny")
    assert "doing" in t_deny and "that" in t_deny
    t_insist = _tag("insist")
    assert "doing" in t_insist and "that" in t_insist
    t_forbid = _tag("forbid")
    assert "doing" in t_forbid and "to do" in t_forbid


def test_extract_grammar_tag_single_pattern_aligned_with_example():
    from librarian.linguistics_core.vocab_stem_first_pipeline import _extract_grammar_tag

    t_comp = _extract_grammar_tag(
        "computer",
        "noun",
        "",
        reference_example="The whole process is run and monitored by computer.",
        limit=1,
    )
    assert t_comp == "by computer"

    t_crisis = _extract_grammar_tag(
        "crisis",
        "noun",
        "",
        reference_example="The business is still in crisis but it has survived.",
        limit=1,
    )
    assert "in crisis" in t_crisis and ";" not in t_crisis

    t_app = _extract_grammar_tag(
        "approve of",
        "collocation",
        "to think that somebody/something is good, acceptable or suitable",
        reference_example="She doesn't approve of me leaving school this year.",
        limit=1,
    )
    assert "approve of somebody doing something" in t_app and ";" not in t_app

    t_prov = _extract_grammar_tag(
        "provide",
        "verb",
        "to give something to somebody or make it available for them to use",
        reference_example="The hospital provides patients with free meals.",
        limit=1,
    )
    assert "provide somebody with something" in t_prov and ";" not in t_prov

    # spaCy valency alignment on prefer variants & noisy LLM headword normalization
    p_def = "to like one thing or person better than another"
    assert _extract_grammar_tag("prefer", "verb", p_def, reference_example="I prefer tea to coffee.", limit=1) == "prefer something to something"
    assert _extract_grammar_tag("prefer", "verb", p_def, reference_example="He prefers to stay at home.", limit=1) == "prefer to do something"
    assert _extract_grammar_tag("prefer", "verb", p_def, reference_example="My parents prefer me to study medicine.", limit=1) == "prefer somebody/something to do something"
    assert _extract_grammar_tag("prefer", "verb", p_def, reference_example="They prefer their coffee black.", limit=1) == "prefer something + adj."
    assert _extract_grammar_tag("prefer to sth", "verb", p_def, reference_example="I prefer tea to coffee.", limit=1) == "prefer something to something"


def test_extract_usage_contrast_returns_concise_valency_and_object_hints():
    from librarian.linguistics_core.vocab_stem_first_pipeline import _extract_usage_contrast

    uc_app = _extract_usage_contrast("approve of", "collocation", "She doesn't approve of me leaving school.")
    assert "approve" in uc_app and len(uc_app.split()) <= 20
    uc_exp = _extract_usage_contrast("explain", "verb", "Let me explain the rules to you.")
    assert "explain" in uc_exp and "to" in uc_exp
    uc_ans_n = _extract_usage_contrast("answer", "noun", "Find an answer to this problem.")
    assert "to" in uc_ans_n and "for" in uc_ans_n
    uc_ans_v = _extract_usage_contrast("answer", "verb", "Answer my letter.")
    assert "answer" in uc_ans_v
    assert _extract_usage_contrast("crisis", "noun", "The business is still in crisis.") == ""


def test_skip_upfront_llm_distractors_when_stem_first_enabled(monkeypatch):
    from librarian.linguistics import LinguisticEngine as LE
    from librarian.linguistics_core import quiz_skeleton_builder as qsb

    captured: List[str] = []

    class _SpyProposer:
        def __init__(self, _engine):
            pass

        def propose_for_skeletons(self, skeletons, **kwargs):
            captured.extend(str(s.get("target_word") or "") for s in skeletons)
            return 0

    monkeypatch.setattr(qsb, "LexicalDistractorProposer", _SpyProposer)
    vocab_md = (
        "## [[speculative]] adjective C1\n"
        "- **Definition**: based on guessing or on opinions\n"
        "- **Quoted Sentence**: Weather forecasts are speculative.\n"
        "- **Example Usage**: The report is highly speculative.\n\n"
        "## [[of the order of]] set phrase B1\n"
        "- **Definition**: about something; approximately something\n"
        "- **Quoted Sentence**: A grid of points of the order of sixty miles apart.\n"
        "- **Example Usage**: She earns something in the order of £80,000 a year.\n"
    )
    LE.build_precomputed_target_skeletons(
        vocab_md,
        target_count=2,
        multi_word_ratio=0.5,
        passage_level="C1",
        enable_llm_rerank=False,
        skip_single_word_llm_distractors=True,
    )
    assert captured == []


def test_log_auditor_whitelists_stem_first_vocab_tasks():
    for task in ("vocab_stem_and_plan", "vocab_plan_distractors", "vocab_explanations"):
        payload: Dict[str, Any] = {"items": [{"id": 1}]}
        res = LogEvaluator.evaluate_log({
            "log_name": f"{task}.log",
            "task": f"{task}_JSON_MODE",
            "model": "test_model",
            "status": "SUCCESS",
            "parsed_json": payload,
            "raw_response": json.dumps(payload),
        })
        assert res["task_type"] == task
        assert res["composite_score"] == 100.0
        assert res["flags"] == []


def test_lookup_reference_example_never_leaks_unrelated_sense0():
    from librarian.linguistics_core.vocab_stem_first_pipeline import _lookup_reference_example

    ex = _lookup_reference_example(
        "pass",
        {},
        pos="verb",
        definition="to die. People say ‘pass away’ to avoid saying ‘die’.",
    )
    assert ex == "His mother passed away last year."
    assert "expecting to pass first time" not in ex

    # Unmatched definition must return "" instead of leaking senses[0]
    assert _lookup_reference_example("pass", {}, pos="verb", definition="completely unmatched synthetic sense xyz") == ""

    # When `authentic_example` is provided on blueprint spec, Round 1 receives it directly
    captured_items: List[Dict[str, Any]] = []

    class _SpyLLM(_FakeLLM):
        def chat(self, messages, task_name="", json_mode=False, **kwargs):
            if task_name == "vocab_stem_and_plan":
                content = messages[1]["content"]
                m = content.split("ITEMS:\n", 1)[1].split("\n\nReturn ONLY", 1)[0]
                captured_items.extend(json.loads(m))
            return super().chat(messages, task_name=task_name, json_mode=json_mode, **kwargs)

    specs = [
        {
            "target_word": "aware",
            "base_headword": "aware",
            "part_of_speech": "adjective",
            "definition": "knowing or realizing something",
            "authentic_example": "She was well aware of the danger.",
            "options": ["aware", "fond", "tired", "proud"],
            "correct_answer_index": 0,
        },
        {
            "target_word": "of the order of",
            "base_headword": "of the order of",
            "part_of_speech": "phrase",
            "definition": "approximately something",
            "authentic_example": "Costs were of the order of £2 million.",
            "options": ["of the order of", "in the presence of", "to the tune of", "by way of"],
            "correct_answer_index": 0,
        },
    ]
    res = generate_stem_first_vocab_quiz(specs, cefr_level="C1", vocab_content="", llm_client=_SpyLLM())
    assert res is not None
    assert captured_items[0]["reference_example"] == "She was well aware of the danger."
    assert captured_items[1]["reference_example"] == "Costs were of the order of £2 million."


def test_pass_on_wsd_candidates_include_separable_pass_something_on():
    from librarian.linguistics import LinguisticEngine as LE

    cands = LE.build_top_k_vocab_candidates(
        "pass on",
        "Later it was found that there was a type of mosquito which acted as the carrier of this disease and passed it on to the rabbits.",
        pos="phrasal verb",
    )
    defs = [str(c.get("definition") or "") for c in cands]
    assert any("to give something to somebody else" in d.lower() for d in defs), defs
    # Redirect `pass away` patterns must not crowd out `pass something on`
    assert not any(
        "pass away" in " ".join(str(p) for p in ((c.get("raw_sense") or {}).get("patterns") or [])).lower()
        for c in cands
    )
    give_cand = next(c for c in cands if "to give something to somebody else" in str(c.get("definition") or "").lower())
    assert any("Pass the book on to me" in str(ex) for ex in (give_cand.get("examples") or []))


def test_example_less_phrasal_verb_sense_does_not_steal_other_block_example():
    from librarian.linguistics import LinguisticEngine as LE

    pass_on_die_sense = {
        "pos": "verb",
        "definition": "to die. People say ‘pass on’ to avoid saying ‘die’.",
        "examples": [],
        "patterns": ["pass on"],
    }
    ex = LE.ensure_distinct_example(
        "pass on",
        "phrasal verb",
        "",
        "Her grandfather passed on peacefully last winter.",
        sense=pass_on_die_sense,
    )
    assert ex == ""


def test_r1_prompt_requires_contextual_clues_and_carry_out_is_lemmatizable():
    from librarian.linguistics import LinguisticEngine as LE

    captured_prompts: List[str] = []

    class _PromptSpy(_FakeLLM):
        def chat(self, messages, task_name="", json_mode=False, **kwargs):
            if task_name == "vocab_stem_and_plan":
                captured_prompts.append(messages[1]["content"])
            return super().chat(messages, task_name=task_name, json_mode=json_mode, **kwargs)

    specs = [
        {
            "target_word": "aware",
            "base_headword": "aware",
            "part_of_speech": "adjective",
            "definition": "knowing or realizing something",
            "options": ["aware", "fond", "tired", "proud"],
            "correct_answer_index": 0,
        },
        {
            "target_word": "of the order of",
            "base_headword": "of the order of",
            "part_of_speech": "phrase",
            "definition": "approximately something",
            "options": ["of the order of", "in the presence of", "to the tune of", "by way of"],
            "correct_answer_index": 0,
        },
    ]
    res = generate_stem_first_vocab_quiz(specs, cefr_level="C1", llm_client=_PromptSpy())
    assert res is not None
    assert "contextual clues" in captured_prompts[0]
    assert LE.lemma_of("carried") == "carry"
    assert LE._unit_blocks("carry out")


def test_modified_phrasal_verb_and_light_verb_phrase_grounding():
    from librarian.linguistics import LinguisticEngine as LE

    pidx = LE._get_phrase_index()
    assert pidx.get("depend on") == "phrasal_verb"
    # Direct unit test of the 1-modifier-skip & light-verb noun promotion via rerank_vocab_candidates_via_llm
    text = (
        "Modern industry has expanded without giving any consideration to its effects. "
        "Tenants depend entirely on public transport to reach the city centre."
    )
    candidates = [
        {"word": "giving", "part_of_speech": "verb", "sid": "S-1", "quote": "Modern industry has expanded without giving any consideration to its effects.", "score": 10.0},
        {"word": "consideration", "part_of_speech": "noun", "sid": "S-1", "quote": "Modern industry has expanded without giving any consideration to its effects.", "score": 25.0},
        {"word": "depend", "part_of_speech": "verb", "sid": "S-2", "quote": "Tenants depend entirely on public transport to reach the city centre.", "score": 15.0},
    ]

    class _FakeRerankLLM:
        def chat(self, messages, **kwargs):
            return {
                "core_testable": [
                    {"item": "giving any consideration to", "sid": "S-1"},
                    {"item": "depend entirely on", "sid": "S-2"},
                ],
                "domain_glossary": [],
            }

    from unittest.mock import patch

    with patch("librarian.llm.LLMClient", return_value=_FakeRerankLLM()):
        out = LE._rerank_vocab_candidates_via_llm(
            text,
            candidates,
            target_count=2,
            passage_cefr="C1",
            enable_llm_selection=True,
        )
    words = [c.get("word") for c in out]
    # Primary reranked picks (first 2) must be `consideration` and `depend on`, never bare A1 `giving`
    assert words[:2] == ["consideration", "depend on"], words
    assert "giving" not in words[:2], words


def test_grammar_formula_duplicate_slot_sanitizer():
    import re

    pat = "[Time Expression] after [V-ing/V-ing]"
    cleaned = re.sub(r"\[([^/\]]+)/\1\]", r"[\1]", pat, flags=re.IGNORECASE)
    assert cleaned == "[Time Expression] after [V-ing]"


def test_infinitive_to_spans_never_truncate_to_make_to_or_nothing_to():
    from unittest.mock import patch
    from librarian.linguistics import LinguisticEngine as LE

    text = (
        "Even really honest people are often made to feel guilty. "
        "They can still stop you when you have nothing to declare. "
        "The company is quite tolerant of minor errors."
    )
    candidates = [
        {"word": "tolerant", "part_of_speech": "adjective", "sid": "S-3", "quote": "The company is quite tolerant of minor errors.", "score": 25.0},
        {"word": "guilty", "part_of_speech": "adjective", "sid": "S-1", "quote": "Even really honest people are often made to feel guilty.", "score": 20.0},
        {"word": "declare", "part_of_speech": "verb", "sid": "S-2", "quote": "They can still stop you when you have nothing to declare.", "score": 22.0},
    ]

    class _FakeRerank:
        def chat(self, messages, **kwargs):
            return {
                "core_testable": [
                    {"item": "made to feel guilty", "sid": "S-1"},
                    {"item": "nothing to declare", "sid": "S-2"},
                    {"item": "tolerant", "sid": "S-3"},
                ],
                "domain_glossary": [],
            }

    with patch("librarian.llm.llm", _FakeRerank()):
        out = LE._rerank_vocab_candidates_via_llm(
            text,
            candidates,
            target_count=2,
            passage_cefr="B1",
            enable_llm_selection=True,
        )
    words = [str(c.get("word") or "").lower() for c in out]
    assert "make to" not in words, words
    assert "made to" not in words, words
    assert "nothing to" not in words, words
    assert "tolerant" in words, words


def test_scheme_a_three_canonical_mwu_labels():
    from librarian.linguistics import LinguisticEngine as LE

    assert LE.EXPRESSION_TYPE_LABELS == ("phrasal verb", "idiom", "collocation")
    assert LE.classify_expression_type("carry out") == "phrasal verb"
    assert LE.classify_expression_type("of the order of") == "idiom"
    assert LE.classify_expression_type("get rid of") == "idiom"
    assert LE.classify_expression_type("regardless of") == "idiom"
    assert LE.classify_expression_type("exempt from") == "collocation"
    assert LE.classify_expression_type("free of") == "collocation"
    assert LE.classify_expression_type("worry about") == "collocation"


def test_valency_prep_pair_whitelist_exception():
    from librarian.linguistics_core.vocab_stem_first_pipeline import (
        _is_valency_prep_pair,
        assemble_phrase_round_robin_distractors,
        assemble_round_robin_distractors,
    )

    assert _is_valency_prep_pair("contact", "contact", "contact with") is True
    assert _is_valency_prep_pair("obey", "obey", "obey to") is True
    assert _is_valency_prep_pair("approve of", "approve of", "approve") is True
    assert _is_valency_prep_pair("approve of", "approve of", "approve strongly") is False
    assert _is_valency_prep_pair("contact", "contact", "call him back") is False

    # Default (allow_valency_pair=False): `contact with` and `approve` remain blocked
    d_off, _ = assemble_round_robin_distractors(
        target_word="contact",
        surface_form="contact",
        pos="verb",
        stem="Please ____ our HR department directly.",
        raw_distractors=[
            {"word": "contact with", "angle": "valency_trap"},
            {"word": "ignore", "angle": "opposite"},
            {"word": "hire", "angle": "orthogonal"},
        ],
        avoid_synonyms=set(),
        cefr_level="B1",
        allow_valency_pair=False,
    )
    assert "contact with" not in d_off

    # Whitelist active: `contact with` passes, unrelated multi-word phrase stays blocked
    d_on, _ = assemble_round_robin_distractors(
        target_word="contact",
        surface_form="contact",
        pos="verb",
        stem="Please ____ our HR department directly.",
        raw_distractors=[
            {"word": "contact with", "angle": "valency_trap"},
            {"word": "call him back", "angle": "orthogonal"},
            {"word": "ignore", "angle": "opposite"},
            {"word": "hire", "angle": "orthogonal"},
        ],
        avoid_synonyms=set(),
        cefr_level="B1",
        allow_valency_pair=True,
    )
    assert "contact with" in d_on
    assert "call him back" not in d_on

    # Phrase mode: default blocks `approve` for `approve of`; whitelist allows ONLY bare verb
    p_off, _ = assemble_phrase_round_robin_distractors(
        target_word="approve of",
        surface_form="approve of",
        stem="Her parents didn't ____ her decision.",
        raw_distractors=[
            {"word": "approve", "angle": "valency_trap"},
            {"word": "object to", "angle": "opposite"},
            {"word": "rely on", "angle": "orthogonal"},
        ],
        avoid_synonyms=set(),
        allow_valency_pair=False,
    )
    assert "approve" not in p_off

    p_on, _ = assemble_phrase_round_robin_distractors(
        target_word="approve of",
        surface_form="approve of",
        stem="Her parents didn't ____ her decision.",
        raw_distractors=[
            {"word": "approve", "angle": "valency_trap"},
            {"word": "approve strongly", "angle": "orthogonal"},
            {"word": "object to", "angle": "opposite"},
            {"word": "rely on", "angle": "orthogonal"},
        ],
        avoid_synonyms=set(),
        allow_valency_pair=True,
    )
    assert "approve" in p_on
    assert "approve strongly" not in p_on


def test_phrase_blocks_inflected_target_variants():
    from librarian.linguistics_core.vocab_stem_first_pipeline import (
        assemble_phrase_round_robin_distractors,
    )

    out, gates = assemble_phrase_round_robin_distractors(
        target_word="take advantage of",
        surface_form="take advantage of",
        stem="We should ____ the free museum day.",
        raw_distractors=[
            {"word": "took advantage of", "angle": "opposite"},
            {"word": "taking advantage of", "angle": "opposite"},
            {"word": "take care of", "angle": "orthogonal"},
            {"word": "let slip", "angle": "opposite"},
            {"word": "opt for", "angle": "valency_trap"},
        ],
        avoid_synonyms=set(),
    )
    assert "took advantage of" not in out
    assert "taking advantage of" not in out
    assert "take care of" in out
    assert "let slip" in out
    assert "opt for" in out
    assert gates["substring_rejected"] == 2
