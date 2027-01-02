"""Hermetic unit tests for Neuro-Symbolic reading anchor pre-selection."""

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.quiz_reading_models import DiscourseRelationType
from librarian.linguistics_core.reading_anchor_preselector import validate_preselected_anchors


_SAMPLE_PASSAGE = (
    "Paragraph 1\n"
    "Modern urban planners face an urgent tension between rapid transit expansion and neighborhood preservation. "
    "Because downtown land prices have doubled, older workshops frequently close or relocate to distant suburbs. "
    "Why do so many historic districts lose their traditional artisans within a single decade?\n\n"
    "Paragraph 2\n"
    "However, municipal zoning reforms can protect small studios while encouraging cleaner public transport corridors. "
    "These five brief words end. "
    "Architects note that mixed-use blocks generally retain street vitality much better than sterile office towers.\n\n"
    "Paragraph 3\n"
    "For instance, a revitalized canal district in Ghent turned vacant textile mills into cooperative design labs. "
    "Cities probably achieve lasting renewal when infrastructure investments respect local social fabric."
)


def _sentence_ids_by_para(graph):
    by_para = {}
    for para_idx, sid, stext in graph.sentence_pool:
        by_para.setdefault(para_idx, []).append((sid, stext))
    return by_para


def test_validate_preselected_anchors_accepts_valid_and_strips_brackets():
    graph = LinguisticEngine.extract_discourse_graph(_SAMPLE_PASSAGE)
    by_para = _sentence_ids_by_para(graph)
    s_p1 = by_para[1][0][0]
    s_p2 = by_para[2][0][0]

    raw = [
        {
            "skill": "macro_gist",
            "sentence_id": f"[{s_p1}]",
            "focus_proposition": "  Urban planning balances transit growth with heritage preservation.  ",
        },
        {
            "skill": "RHETORICAL_CONTRAST",
            "sentence_id": s_p2,
            "focus_proposition": "This shows zoning reforms help artisans stay.",
        },
    ]

    accepted = validate_preselected_anchors(raw, graph, count=5)
    assert set(accepted.keys()) == {"macro_gist", "rhetorical_contrast"}
    assert accepted["macro_gist"][0][1] == s_p1
    assert accepted["macro_gist"][1] == "Urban planning balances transit growth with heritage preservation."
    assert accepted["rhetorical_contrast"][0][1] == s_p2
    # Dangling demonstrative opening ("This shows...") must be stripped.
    assert accepted["rhetorical_contrast"][1] == ""


def test_validate_preselected_anchors_rejects_hallucinated_duplicate_short_question_and_para_overflow():
    graph = LinguisticEngine.extract_discourse_graph(_SAMPLE_PASSAGE)
    by_para = _sentence_ids_by_para(graph)
    p1_first, p1_second, p1_question = by_para[1][0][0], by_para[1][1][0], by_para[1][2][0]
    p2_first, p2_short, p2_third = by_para[2][0][0], by_para[2][1][0], by_para[2][2][0]
    p3_first = by_para[3][0][0]

    raw = [
        # Hallucinated sentence ID -> rejected
        {"skill": "macro_gist", "sentence_id": "S-999", "focus_proposition": "Fake ID."},
        # Valid macro_gist in P1 (#1 in P1)
        {"skill": "macro_gist", "sentence_id": p1_first, "focus_proposition": "Planners balance transit and preservation."},
        # Duplicate skill -> rejected
        {"skill": "macro_gist", "sentence_id": p3_first, "focus_proposition": "Duplicate skill."},
        # Question sentence in P1 -> rejected
        {"skill": "causal_chain", "sentence_id": p1_question, "focus_proposition": "Question sentence."},
        # Valid causal_chain in P1 (#2 in P1, hitting max_per_para=2)
        {"skill": "causal_chain", "sentence_id": p1_second, "focus_proposition": "Rising land prices push workshops outward."},
        # Duplicate sentence ID -> rejected
        {"skill": "rhetorical_contrast", "sentence_id": p1_second, "focus_proposition": "Duplicate sentence ID."},
        # Valid P2 contrast (#1 in P2)
        {"skill": "rhetorical_contrast", "sentence_id": p2_first, "focus_proposition": "Zoning reforms protect studios alongside transit."},
        # Short <6-word sentence in P2 ("Short note.") -> rejected
        {"skill": "factual_mechanism", "sentence_id": p2_short, "focus_proposition": "Too short."},
        # Valid P2 factual (#2 in P2)
        {"skill": "factual_mechanism", "sentence_id": p2_third, "focus_proposition": "Mixed-use blocks preserve street vitality better."},
        # Paragraph overflow: there are 3 paragraphs and P2 already has 2 anchors,
        # so let's also verify a 3rd anchor in P1 would be rejected:
    ]
    # Add a 3rd distinct valid-length anchor attempt in P1 if needed? P1 only has 2 declarative sentences,
    # so test paragraph overflow explicitly via a 3rd valid sentence in P3-style by duplicating p2_third vs testing a custom passage:
    accepted = validate_preselected_anchors(raw, graph, count=5)
    assert accepted["macro_gist"][0][1] == p1_first
    assert accepted["causal_chain"][0][1] == p1_second
    assert accepted["rhetorical_contrast"][0][1] == p2_first
    assert accepted["factual_mechanism"][0][1] == p2_third

    # Dedicated paragraph overflow test: 3 paragraphs, P1 has 3 long declarative sentences.
    overflow_passage = (
        "Paragraph 1\n"
        "First detailed sentence in paragraph one about marine biology and coral reefs. "
        "Second detailed sentence in paragraph one explaining rising ocean acidity trends. "
        "Third detailed sentence in paragraph one describing reef bleaching events globally.\n\n"
        "Paragraph 2\n"
        "Fourth detailed sentence in paragraph two examining local fisheries recovery programs.\n\n"
        "Paragraph 3\n"
        "Fifth detailed sentence in paragraph three summarizing long-term conservation funding."
    )
    overflow_graph = LinguisticEngine.extract_discourse_graph(overflow_passage)
    o_by_para = _sentence_ids_by_para(overflow_graph)
    raw_overflow = [
        {"skill": "macro_gist", "sentence_id": o_by_para[1][0][0]},
        {"skill": "causal_chain", "sentence_id": o_by_para[1][1][0]},
        # 3rd anchor from P1 -> must be rejected by max_per_para=2 when num_paras >= 3
        {"skill": "rhetorical_contrast", "sentence_id": o_by_para[1][2][0]},
        {"skill": "factual_mechanism", "sentence_id": o_by_para[2][0][0]},
    ]
    overflow_accepted = validate_preselected_anchors(raw_overflow, overflow_graph, count=5)
    assert "rhetorical_contrast" not in overflow_accepted
    assert set(overflow_accepted.keys()) == {"macro_gist", "causal_chain", "factual_mechanism"}


def test_build_discourse_blueprints_applies_neuro_overrides_and_falls_back_cleanly(monkeypatch):
    passage = (
        "Paragraph 1\n"
        "First detailed sentence in paragraph one about marine biology and coral reefs. "
        "Because coastal temperatures keep rising, tropical reefs suffer severe annual bleaching. "
        "Third detailed sentence in paragraph one describing reef monitoring sensors deployed.\n\n"
        "Paragraph 2\n"
        "However, shaded deep lagoons frequently recover faster than exposed shallow shelves. "
        "Biologists carefully map thermal refuges across remote archipelagos every summer.\n\n"
        "Paragraph 3\n"
        "Conservation agencies suggest that local fishing bans can meaningfully slow reef decline."
    )
    graph = LinguisticEngine.extract_discourse_graph(passage)
    by_para = _sentence_ids_by_para(graph)
    s_macro = by_para[1][0][0]
    s_causal = by_para[1][1][0]
    s_p1_third = by_para[1][2][0]
    s_mod = by_para[3][0][0]

    def fake_chat(self, messages, task_name=None, json_mode=False, **kwargs):
        assert task_name == "reading_anchor_preselect"
        assert json_mode is True
        return {
            "anchors": [
                {
                    "skill": "macro_gist",
                    "sentence_id": s_macro,
                    "focus_proposition": "Coral conservation hinges on understanding reef bleaching resilience.",
                },
                {
                    "skill": "causal_chain",
                    "sentence_id": s_causal,
                    "focus_proposition": "Rising coastal water temperatures trigger severe coral bleaching.",
                },
                # Hallucinated ID for rhetorical_contrast -> symbolic fallback
                {"skill": "rhetorical_contrast", "sentence_id": "S-404", "focus_proposition": "Invalid."},
                # 3rd anchor in P1 for factual_mechanism -> rejected by para overflow
                {"skill": "factual_mechanism", "sentence_id": s_p1_third, "focus_proposition": "Overflow."},
                {
                    "skill": "modality_hedging",
                    "sentence_id": s_mod,
                    "focus_proposition": "Conservation agencies cautiously link fishing bans with slower reef decline.",
                },
            ]
        }

    monkeypatch.setattr("librarian.llm.LLMClient.chat", fake_chat)

    blueprints = LinguisticEngine.build_discourse_blueprints(
        passage,
        count=5,
        cefr_level="C1",
        enable_llm_preselect=True,
    )
    assert len(blueprints) == 5
    assert blueprints[0].skill_type == DiscourseRelationType.MACRO_GIST
    assert blueprints[0].anchor_sentence_id == s_macro
    assert "Focus proposition: Coral conservation hinges on understanding reef bleaching resilience." in blueprints[0].paraphrase_target_instruction

    by_skill = {bp.skill_type: bp for bp in blueprints}
    assert DiscourseRelationType.CAUSAL_CHAIN in by_skill
    assert by_skill[DiscourseRelationType.CAUSAL_CHAIN].anchor_sentence_id == s_causal
    assert "Focus proposition: Rising coastal water temperatures trigger severe coral bleaching." in by_skill[DiscourseRelationType.CAUSAL_CHAIN].paraphrase_target_instruction

    assert DiscourseRelationType.MODALITY_HEDGING in by_skill
    assert by_skill[DiscourseRelationType.MODALITY_HEDGING].anchor_sentence_id == s_mod
    assert "Focus proposition: Conservation agencies cautiously link fishing bans with slower reef decline." in by_skill[DiscourseRelationType.MODALITY_HEDGING].paraphrase_target_instruction

    # No duplicate anchor sentences across all 5 items
    anchor_ids = [bp.anchor_sentence_id for bp in blueprints]
    assert len(set(anchor_ids)) == 5

    # Middle local items stay sorted chronologically by paragraph index
    local_paras = [bp.target_paragraph_index for bp in blueprints[1:]]
    assert local_paras == sorted(local_paras)


def test_build_discourse_blueprints_llm_exception_falls_back_to_symbolic(monkeypatch):
    def failing_chat(self, messages, **kwargs):
        raise RuntimeError("Ollama offline")

    monkeypatch.setattr("librarian.llm.LLMClient.chat", failing_chat)

    neuro_fallback = LinguisticEngine.build_discourse_blueprints(
        _SAMPLE_PASSAGE,
        count=5,
        cefr_level="B2",
        enable_llm_preselect=True,
    )
    pure_symbolic = LinguisticEngine.build_discourse_blueprints(
        _SAMPLE_PASSAGE,
        count=5,
        cefr_level="B2",
        enable_llm_preselect=False,
    )
    assert [
        (bp.skill_type, bp.anchor_sentence_id, bp.target_paragraph_index)
        for bp in neuro_fallback
    ] == [
        (bp.skill_type, bp.anchor_sentence_id, bp.target_paragraph_index)
        for bp in pure_symbolic
    ]


def test_build_discourse_blueprints_skips_llm_under_pytest_by_default(monkeypatch):
    def forbidden_chat(self, messages, **kwargs):
        raise AssertionError("LLM must not be called by default under PYTEST_CURRENT_TEST")

    monkeypatch.setattr("librarian.llm.LLMClient.chat", forbidden_chat)

    blueprints = LinguisticEngine.build_discourse_blueprints(
        _SAMPLE_PASSAGE,
        count=5,
        cefr_level="B2",
    )
    assert len(blueprints) == 5


def test_missing_rhetorical_skills_downgrade_to_extra_factual_anchors(monkeypatch):
    narrative = (
        "Paragraph 1\n"
        "Early in the morning the bakery crew arrives to knead sourdough loaves before sunrise. "
        "Two senior bakers inspect the stone ovens while apprentices weigh flour and sea salt carefully.\n\n"
        "Paragraph 2\n"
        "Neighbors line up along the brick sidewalk as warm loaves emerge from the cooling racks. "
        "Delivery bicycles carry woven baskets of rye bread to corner cafes across the river.\n\n"
        "Paragraph 3\n"
        "By noon the shop closes its shutters and records daily grain orders for the next dawn."
    )
    graph = LinguisticEngine.extract_discourse_graph(narrative)
    by_para = _sentence_ids_by_para(graph)
    s1, s2 = by_para[1][0][0], by_para[1][1][0]
    s3, s4 = by_para[2][0][0], by_para[2][1][0]
    s5 = by_para[3][0][0]

    def narrative_chat(self, messages, **kwargs):
        return {
            "anchors": [
                {"skill": "macro_gist", "sentence_id": s1, "focus_proposition": "The bakery operates an organized daily bread-baking routine."},
                {"skill": "factual_mechanism", "sentence_id": s2, "focus_proposition": "Bakers check ovens while apprentices measure ingredients."},
                {"skill": "factual_mechanism", "sentence_id": s3, "focus_proposition": "Local residents gather outside for fresh loaves."},
                {"skill": "factual_mechanism", "sentence_id": s4, "focus_proposition": "Couriers deliver rye bread to nearby cafes."},
                {"skill": "factual_mechanism", "sentence_id": s5, "focus_proposition": "Staff close the shop at noon and reorder grain."},
            ]
        }

    monkeypatch.setattr("librarian.llm.LLMClient.chat", narrative_chat)

    blueprints = LinguisticEngine.build_discourse_blueprints(
        narrative,
        count=5,
        cefr_level="B1",
        enable_llm_preselect=True,
    )
    assert len(blueprints) == 5
    assert blueprints[0].skill_type == DiscourseRelationType.MACRO_GIST
    factual_count = sum(1 for bp in blueprints if bp.skill_type == DiscourseRelationType.FACTUAL_MECHANISM)
    assert factual_count == 4
    assert len({bp.anchor_sentence_id for bp in blueprints}) == 5


def test_reading_blueprints_scale_up_to_max_10_and_cap_on_short_passage():
    long_paras = []
    for p in range(1, 5):
        s_a = f"Paragraph {p} first scientific observation records measurable glacial retreat across mountain basins."
        s_b = f"Paragraph {p} second monitoring station logs seasonal meltwater discharge rates through autumn."
        s_c = f"Paragraph {p} third geological survey compares sediment cores collected along alpine valleys."
        long_paras.append(f"Paragraph {p}\n{s_a} {s_b} {s_c}")
    long_passage = "\n\n".join(long_paras)

    bps_8 = LinguisticEngine.build_discourse_blueprints(long_passage, count=8, cefr_level="C1")
    assert len(bps_8) == 8
    assert len({bp.anchor_sentence_id for bp in bps_8}) == 8

    # Requesting above MAX_READING_QUESTIONS (10) must cap at 10
    bps_15 = LinguisticEngine.build_discourse_blueprints(long_passage, count=15, cefr_level="C1")
    assert len(bps_15) == 10
    assert len({bp.anchor_sentence_id for bp in bps_15}) == 10

    # Short passage (6 distinct sentences) requested at count=10 must gracefully cap <= 6
    short_passage = (
        "Paragraph 1\n"
        "Mountain weather shifts rapidly above three thousand meters during late autumn afternoons. "
        "Hikers carry windproof shells because sudden gusts drop ridge temperatures sharply.\n\n"
        "Paragraph 2\n"
        "Trail rangers post storm bulletins at every trailhead kiosk before dawn each weekend. "
        "Experienced guides check barometric trends rather than relying solely on clear morning skies.\n\n"
        "Paragraph 3\n"
        "Early preparation prevents most weather emergencies along exposed alpine ridges. "
        "Respecting seasonal forecasts allows outdoor clubs to enjoy high passes safely."
    )
    bps_short = LinguisticEngine.build_discourse_blueprints(short_passage, count=10, cefr_level="B2")
    assert len(bps_short) <= 6
    assert len({bp.anchor_sentence_id for bp in bps_short}) == len(bps_short)


def test_config_clamps_reading_count_to_max_10():
    from librarian.config import Config, MAX_READING_QUESTIONS

    assert MAX_READING_QUESTIONS == 10
    clamped = Config._clamp_quiz_defaults({"reading": {"count": 25}, "vocabulary": {"count": 15}})
    assert clamped["reading"]["count"] == 10
    assert clamped["vocabulary"]["count"] == 15

    clamped_legacy = Config._clamp_quiz_defaults({"reading": 18})
    assert clamped_legacy["reading"] == 10

    cfg = Config()
    cfg.data["quiz_defaults"] = {"reading": {"count": 19}}
    assert cfg.get_quiz_config("reading", "count") == 10


def test_format_reading_micro_task_blueprints_omits_stem_guide_and_avoids_cartoonish_extremes():
    passage = (
        "Paragraph 1\n"
        "Experts investigated reports of a puma because eyewitness descriptions were extraordinarily similar. "
        "As no pumas had been reported missing from any zoo, this animal must have belonged to a private collector.\n\n"
        "Paragraph 2\n"
        "Because the puma traveled twenty miles between morning and evening, the search proved extremely difficult. "
        "However, the hunt continued for several weeks across quiet valleys and wooded hills.\n\n"
        "Paragraph 3\n"
        "People now believe that a dangerous wild animal may still roam freely through the countryside."
    )
    bps = LinguisticEngine.build_discourse_blueprints(passage, count=6, cefr_level="B2")
    assert len(bps) == 5 or len(bps) == 6
    formatted = LinguisticEngine.format_reading_micro_task_blueprints(bps)

    assert "Question Stem Guide" not in formatted
    assert "**Discourse Skill**:" in formatted
    assert "**Target Paragraph**:" in formatted
    assert "**Anchor Sentence**:" in formatted
    assert "**Paraphrase Target**:" in formatted
    assert "**Distractor Selection (Free Choice)**:" in formatted

    assert "`extreme_word`" not in formatted
    assert "`modality_escalation`" not in formatted
    assert "`scope_overclaim`" not in formatted
    assert "`certainty_overclaim`" not in formatted
    assert "Choice Trap" not in formatted

    for forbidden in (
        "will guarantee",
        "every single",
        "solely determines",
        "exclusively guarantees",
        "indisputably proves",
        "'always'",
        "'never'",
        "'only'",
        "'completely'",
        "'fundamentally precludes'",
        "universal requirement",
        "sweeping, unqualified",
    ):
        assert forbidden not in formatted.lower()

    # Passive attribution subject ("As no pumas had been reported...") must never produce "the no pumas"
    for bp in bps:
        assert "the no pumas" not in (bp.question_stem_prompt or "").lower()
        assert "attributed to no pumas" not in (bp.paraphrase_target_instruction or "").lower()


def test_log_auditor_evaluates_reading_anchor_preselect_uniqueness():
    from librarian.evaluator_core.log_auditor import LogEvaluator

    valid_entry = {
        "log_name": "test_preselect.log",
        "task": "reading_anchor_preselect_JSON_MODE",
        "model": "gemma4:31b-it-qat",
        "status": "SUCCESS",
        "parsed_json": {
            "anchors": [
                {"skill": "macro_gist", "sentence_id": "S-1", "focus_proposition": "Prop 1"},
                {"skill": "causal_chain", "sentence_id": "S-3", "focus_proposition": "Prop 2"},
                {"skill": "rhetorical_contrast", "sentence_id": "S-5", "focus_proposition": "Prop 3"},
                {"skill": "factual_mechanism", "sentence_id": "S-7", "focus_proposition": "Prop 4"},
                {"skill": "modality_hedging", "sentence_id": "S-9", "focus_proposition": "Prop 5"},
            ]
        },
        "user_prompt": "PASSAGE",
        "raw_response": "{}",
    }
    res = LogEvaluator.evaluate_log(valid_entry)
    assert res["task_type"] == "reading_anchor_preselect"
    assert res["n_items"] == 5
    assert res["composite_score"] == 100.0
    assert res["scores"]["uniqueness"] == 20.0
    assert res["flags"] == []

    dup_entry = {
        **valid_entry,
        "parsed_json": {
            "anchors": [
                {"skill": "macro_gist", "sentence_id": "S-1", "focus_proposition": "Prop 1"},
                {"skill": "causal_chain", "sentence_id": "S-1", "focus_proposition": "Prop 2"},
                {"skill": "rhetorical_contrast", "sentence_id": "S-5", "focus_proposition": "Prop 3"},
                {"skill": "factual_mechanism", "sentence_id": "S-7", "focus_proposition": "Prop 4"},
                {"skill": "modality_hedging", "sentence_id": "S-9", "focus_proposition": "Prop 5"},
            ]
        },
    }
    dup_res = LogEvaluator.evaluate_log(dup_entry)
    assert dup_res["scores"]["uniqueness"] < 20.0
    assert dup_res["composite_score"] < 100.0
    assert any("duplicate" in f.lower() for f in dup_res["flags"])


def test_hydrate_reading_never_overwrites_valid_stem_with_placeholder_template():
    from librarian.processor_core.quiz_hydrators import QuizHydratorMixin

    clean_stem = "What is one result of recycling mentioned in Paragraph 7?"
    quiz_obj = {
        "questions": [
            {
                "question": clean_stem,
                "options": ["A", "B", "C", "D"],
                "correct_answer_index": 0,
                "category": "Detail/Recall",
            }
        ]
    }
    specs = [
        {
            "item_index": 5,
            "skill_type": "factual_mechanism",
            "paragraph": 7,
            "section_title": "Recycle",
            "anchor_id": "S-19",
            "question_stem": 'In the "Recycle" section, what does the author describe about [the main subject of the anchor sentence]?',
            "prescribed_distractor_operators": [],
        }
    ]
    hydrated = QuizHydratorMixin.hydrate_reading_blueprint_items(quiz_obj, specs)
    assert hydrated["questions"][0]["question"] == clean_stem


def test_log_auditor_evaluates_lexical_distractor_propose():
    from librarian.evaluator_core.log_auditor import LogEvaluator

    entry = {
        "log_name": "test_lex_prop.log",
        "task": "lexical_distractor_propose_JSON_MODE",
        "model": "gemma4:31b-it-qat",
        "status": "SUCCESS",
        "parsed_json": {
            "items": [
                {"id": 1, "distractors": ["expand", "raise", "double"]},
                {"id": 2, "distractors": ["release", "drop", "wrap"]},
            ]
        },
        "user_prompt": "Propose distractors",
        "raw_response": "{}",
    }
    res = LogEvaluator.evaluate_log(entry)
    assert res["task_type"] == "lexical_distractor_propose"
    assert res["n_items"] == 2
    assert res["composite_score"] == 100.0
    assert res["flags"] == []


def test_causal_when_downgrade_and_focus_proposition_overlap_guard(monkeypatch):
    from librarian.linguistics import LinguisticEngine as LE
    from librarian.linguistics_core import quiz_reading_blueprints as qrb

    passage = (
        "In the past, flying carpets only appeared in myths and dreams. "
        "Nowadays, large passenger planes carry people across the world in a single day.\n\n"
        "In cities everywhere, shared bicycles and electric scooters are common travel tools. "
        "And often, they may have a big fall when they are most proud of their skills.\n\n"
        "Good rules can regulate these new tools so people enjoy safer travel."
    )
    leaky_focus = "Skateboarders often suffer falls when they are most proud of their riding skills."
    clean_focus = "New transit options give urban residents convenient ways to commute daily."
    fake_preselect = {
        "macro_gist": ((1, "S-2", "Nowadays, large passenger planes carry people across the world in a single day."), clean_focus),
        "causal_chain": ((2, "S-4", "And often, they may have a big fall when they are most proud of their skills."), leaky_focus),
    }
    monkeypatch.setattr(qrb, "preselect_reading_anchors", lambda *a, **kw: dict(fake_preselect))

    bps = LE.build_discourse_blueprints(passage, count=3, cefr_level="A2")
    s4_bp = next((bp for bp in bps if getattr(bp, "anchor_sentence_id", "") == "S-4"), None)
    assert s4_bp is not None, bps
    # Pure temporal `when` clause must downgrade to factual_mechanism
    skill_val = getattr(s4_bp.skill_type, "value", str(s4_bp.skill_type))
    assert skill_val == "factual_mechanism", skill_val
    # High 3-gram overlap focus_proposition must NOT be appended
    assert "Focus proposition:" not in (s4_bp.paraphrase_target_instruction or "")
    assert leaky_focus.lower() not in (s4_bp.paraphrase_target_instruction or "").lower()




