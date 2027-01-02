import unittest
from librarian.processor import WikiProcessor
from librarian.prompts import Prompts

SAMPLE_PASSAGE_A2 = """
In the past, it was a small stamp that helped family members and friends to keep in touch with each other.
With the coming of the telephone, people could not only read words, but also hear each other's voices.
Later, the rise of the Internet joins people in different places with instant communication software which gives people even more ways to communicate.
They want to follow the time closely, but they also long for peace of mind.
The new ways of communication make this possible.
"""

class TestReadingGateCEFRAdaptation(unittest.TestCase):
    def test_a2_clean_options_pass(self):
        """A2 reading quiz with simple vocabulary and concise options must pass audit."""
        quiz = {
            "questions": [
                {
                    "question": "What did people use in the past to keep in touch?",
                    "options": [
                        "A small stamp",
                        "A modern telephone",
                        "The instant Internet",
                        "A smart mobile phone"
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail/Recall",
                    "explanation": "Paragraph 1 mentions that a small stamp helped family members keep in touch."
                },
                {
                    "question": "What is the main topic of the passage?",
                    "options": [
                        "Changes in communication ways",
                        "The history of post offices",
                        "Why people dislike telephones",
                        "How to build internet software"
                    ],
                    "correct_answer_index": 0,
                    "category": "Main Idea",
                    "explanation": "The passage describes how communication tools developed from stamps to telephone and internet."
                }
            ]
        }
        flagged, defects = WikiProcessor.audit_reading_integrity(
            quiz,
            passage_text=SAMPLE_PASSAGE_A2,
            cefr_level="A2"
        )
        self.assertEqual(flagged, [])
        self.assertEqual(defects, [])

    def test_a2_catches_c1_c2_super_advanced_word(self):
        """A2 reading quiz must reject C1/C2 distractors like 'conceivability' or 'paramount'."""
        quiz = {
            "questions": [
                {
                    "question": "Why did people use a stamp in the past?",
                    "options": [
                        "To send letters to family",
                        "To prove the conceivability of technology",
                        "To hear voices over long distances",
                        "To surf on the Internet"
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail/Recall",
                    "explanation": "Option B contains conceivability."
                }
            ]
        }
        flagged, defects = WikiProcessor.audit_reading_integrity(
            quiz,
            passage_text=SAMPLE_PASSAGE_A2,
            cefr_level="A2"
        )
        self.assertIn(0, flagged)
        self.assertTrue(any("conceivability" in d and "exceeding CEFR A2 ceiling" in d for d in defects))

    def test_a2_catches_overly_long_option(self):
        """A2 reading quiz must reject bloated options exceeding 16 words."""
        quiz = {
            "questions": [
                {
                    "question": "What did people use in the past?",
                    "options": [
                        "A small stamp that was used every single day by almost all family members to write letters", # 17 words
                        "A telephone",
                        "The internet",
                        "A computer"
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail/Recall",
                    "explanation": "Option A is bloated."
                }
            ]
        }
        flagged, defects = WikiProcessor.audit_reading_integrity(
            quiz,
            passage_text=SAMPLE_PASSAGE_A2,
            cefr_level="A2"
        )
        self.assertIn(0, flagged)
        self.assertTrue(any("Option is overly long for CEFR A2" in d for d in defects))

    def test_meta_instructional_words_not_falsely_flagged(self):
        """Standard testing words (according, infer, paragraph, author) must not trigger false alarms."""
        quiz = {
            "questions": [
                {
                    "question": "According to the author in paragraph 1, what helped family members?",
                    "options": [
                        "A small stamp",
                        "A smart telephone",
                        "A computer device",
                        "A voice message"
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail/Recall",
                    "explanation": "Valid stem."
                }
            ]
        }
        flagged, defects = WikiProcessor.audit_reading_integrity(
            quiz,
            passage_text=SAMPLE_PASSAGE_A2,
            cefr_level="A2"
        )
        self.assertEqual(flagged, [])
        self.assertEqual(defects, [])

    def test_reading_prompt_interpolation_cefr_adaptive(self):
        """Prompt template must interpolate without KeyError for both A2 and B2 contexts."""
        raw_prompt, _ = Prompts.get("reading_quiz")
        
        # Test A2 interpolation
        kwargs_a2 = {
            "count": 5,
            "passage_content": SAMPLE_PASSAGE_A2,
            "reading_blueprints_block": "",
            "cefr_level": "A2",
            "cefr_descriptor": "Foundational English (CEFR A2)",
            "cefr_calibration_block": "   - Lexical Ceiling (Foundational A2): Use plain everyday A1-A2 words.",
            "vocab_target_guidance": "5 to 8 key functional vocabulary items",
            "skill_distribution_guidance": "Detail/Recall and Main Idea",
            "question_stem_guidance": "Direct question stems",
            "option_complexity_guidance": "Concise options <= 12 words"
        }
        formatted_a2 = raw_prompt.format(**kwargs_a2)
        self.assertIn("Foundational English (CEFR A2)", formatted_a2)
        self.assertIn("A2", formatted_a2)

        # Test B2 interpolation
        kwargs_b2 = {
            "count": 5,
            "passage_content": SAMPLE_PASSAGE_A2,
            "reading_blueprints_block": "",
            "cefr_level": "B2",
            "cefr_descriptor": "Advanced Academic English (CEFR B2)",
            "cefr_calibration_block": "   - Lexical Ceiling (Intermediate B2): Use standard accessible vocabulary up to CEFR B2.",
            "vocab_target_guidance": "5 to 8 academic vocabulary items",
            "skill_distribution_guidance": "Full skill spectrum",
            "question_stem_guidance": "Academic synthesis question stems",
            "option_complexity_guidance": "Mature options with lexical substitutions"
        }
        formatted_b2 = raw_prompt.format(**kwargs_b2)
        self.assertIn("Advanced Academic English (CEFR B2)", formatted_b2)
        self.assertIn("B2", formatted_b2)

    def test_reading_blueprint_proper_noun_stems_and_no_cartoonish_extremes(self):
        from pathlib import Path
        from librarian.linguistics import LinguisticEngine as LE

        src_path = (
            Path(__file__).resolve().parent.parent
            / "wiki"
            / "Book_3_Unit_5_Section_A"
            / "sources"
            / "Book_3_Unit_5_Section_A.md"
        )
        raw_text = src_path.read_text(encoding="utf-8")
        if raw_text.startswith("---"):
            parts = raw_text.split("---", 2)
            raw_text = parts[2].strip() if len(parts) >= 3 else raw_text

        bps = LE.build_discourse_blueprints(raw_text, count=5, cefr_level="C1")
        self.assertEqual(len(bps), 5)
        for bp in bps:
            stem = bp.question_stem_prompt or ""
            self.assertNotIn("the China", stem)
            self.assertNotIn("the Yang", stem)
            for d in bp.distractors:
                instr = (d.blueprint_instruction or "").lower()
                self.assertNotIn("catastrophic failure", instr)
                self.assertNotIn("irreversible collapse", instr)

    def test_reading_hydrator_never_replaces_duplicate_distractor_with_na(self):
        from librarian.processor_core.quiz_hydrators import QuizHydratorMixin

        quiz_obj = {
            "questions": [
                {
                    "question": "Q1",
                    "options": ["Key 1", "Duplicate distractor text", "D1b", "D1c"],
                    "correct_answer_index": 0,
                },
                {
                    "question": "Q2",
                    "options": ["Key 2", "D2a", "D2b", "Duplicate distractor text"],
                    "correct_answer_index": 0,
                },
            ]
        }
        blueprints = [
            {"prescribed_distractor_operators": [{"source_text": "n/a"}]},
            {"prescribed_distractor_operators": [{"source_text": "n/a"}]},
        ]
        res = QuizHydratorMixin.hydrate_reading_blueprint_items(quiz_obj, blueprints)
        q2_opts = res["questions"][1]["options"]
        for opt in q2_opts:
            self.assertNotEqual(opt.strip().lower(), "n/a.")
            self.assertNotEqual(opt.strip().lower(), "n/a")

    def test_causal_stems_anchor_subject_across_all_cefr_tiers(self):
        from librarian.linguistics import LinguisticEngine as LE

        passage = (
            "Many students struggle to manage their money during university.\n\n"
            "Because credit card companies send tempting offers every week, young borrowers often spend beyond their budgets and fall into debt.\n\n"
            "However, setting a clear monthly budget helps students avoid financial stress. "
            "Schools and parents also encourage learners to track every expense carefully."
        )
        for lvl in ("A2", "B1", "B2"):
            bps = LE.build_discourse_blueprints(passage, count=5, cefr_level=lvl)
            stems = [bp.question_stem_prompt or "" for bp in bps]
            for st in stems:
                self.assertNotIn("primary consequence or cause", st.lower())
                self.assertNotIn("main reason or result", st.lower())
            causal_bps = [bp for bp in bps if "CAUSAL" in str(bp.skill_type)]
            self.assertTrue(causal_bps, f"Expected causal blueprint at {lvl}")
            for cbp in causal_bps:
                self.assertIn("anchor sentence", (cbp.question_stem_prompt or "").lower())

    def test_has_genuine_contrast_excludes_not_only_but(self):
        from librarian.linguistics_core.quiz_reading_graph import QuizReadingGraphMixin

        self.assertFalse(
            QuizReadingGraphMixin._has_genuine_contrast(
                "The long hours bring with them not only the means of sustenance, but a keen appetite for pleasure."
            )
        )
        self.assertTrue(
            QuizReadingGraphMixin._has_genuine_contrast(
                "It is not only useful, but essential; however, it takes time."
            )
        )
        self.assertTrue(
            QuizReadingGraphMixin._has_genuine_contrast(
                "But Fortune's favoured children belong to the second class."
            )
        )
        self.assertTrue(
            QuizReadingGraphMixin._has_genuine_contrast(
                "Yet to both classes, the need of an alternative outlook is essential."
            )
        )

    def test_advanced_reading_stems_avoid_meta_rhetorical_jargon(self):
        from librarian.linguistics import LinguisticEngine as LE

        passage = (
            "Modern cities face rising energy demands as populations grow.\n\n"
            "Some planners argue that solar power may reduce peak grid strain over the next decade.\n\n"
            "However, battery storage remains expensive for smaller municipalities. "
            "But larger metropolitan networks are already investing in hybrid microgrids."
        )
        bps = LE.build_discourse_blueprints(passage, count=5, cefr_level="C1")
        for bp in bps:
            stem_low = (bp.question_stem_prompt or "").lower()
            self.assertNotIn("preceding assertion", stem_low)
            self.assertNotIn("epistemic stance", stem_low)

    def test_cet6_explicit_discourse_signals_detected(self):
        from librarian.linguistics import LinguisticEngine as LE

        passage = (
            "People should always read the instructions carefully before starting. "
            "According to conventional wisdom, higher wages automatically lead to higher productivity.\n\n"
            "However, a new study by economists at Harvard University found that wage growth alone rarely drives innovation.\n\n"
            "Instead of simply blaming tradition, organizations should rethink how they design everyday incentives."
        )
        g = LE.extract_discourse_graph(passage)
        self.assertTrue(any("conventional wisdom" in s[2].lower() for s in g.conventional_wisdom_spans))
        self.assertTrue(any("new study" in s[2].lower() for s in g.empirical_finding_spans))
        self.assertTrue(any("instead of simply blaming" in s[2].lower() for s in g.recommendation_spans))
        self.assertFalse(any("read the instructions" in s[2].lower() for s in g.recommendation_spans))

    def test_cefr_tiered_lexical_leakage_thresholds(self):
        """A1 allows 50% 3-gram overlap (flags >60%), A2 allows 45% (flags >50%), B1+ flags >35%."""
        anchor = "Most young people want to enjoy the warm love from their family and friends, but not too much control from them."
        bp_specs = [{"anchor_id": "S-4", "anchor_text": anchor, "section_title": "Paragraph 2"}]

        def make_quiz(key_opt: str):
            return {
                "questions": [
                    {
                        "question": "What do most young people want from their family?",
                        "options": [
                            "They prefer strict rules over warm love",
                            "They use stamps to talk to friends",
                            "All children want parents to watch them",
                            key_opt,
                        ],
                        "correct_answer_index": 3,
                        "category": "Detail/Recall",
                        "explanation": "Paragraph 2.",
                    }
                ]
            }

        # 50% overlap (3/6 3-grams: "but not too", "not too much", "too much control")
        opt_50 = "They want love but not too much control"
        flagged_a1, _ = WikiProcessor.audit_reading_integrity(
            make_quiz(opt_50), passage_text=anchor, cefr_level="A1", blueprint_specs=bp_specs
        )
        self.assertEqual(flagged_a1, [])

        flagged_b1, defects_b1 = WikiProcessor.audit_reading_integrity(
            make_quiz(opt_50), passage_text=anchor, cefr_level="B1", blueprint_specs=bp_specs
        )
        self.assertIn(0, flagged_b1)
        self.assertTrue(any("35%" in d for d in defects_b1))

        # >60% overlap still flagged at A1 (5/5 = 100% 3-grams)
        opt_80 = "warm love from their family and friends"
        flagged_a1_high, defects_a1_high = WikiProcessor.audit_reading_integrity(
            make_quiz(opt_80), passage_text=anchor, cefr_level="A1", blueprint_specs=bp_specs
        )
        self.assertIn(0, flagged_a1_high)
        self.assertTrue(any("60%" in d for d in defects_a1_high))

        # A2 allows <=50% (here 50%) and flags >50%
        flagged_a2_ok, _ = WikiProcessor.audit_reading_integrity(
            make_quiz(opt_50), passage_text=anchor, cefr_level="A2", blueprint_specs=bp_specs
        )
        self.assertEqual(flagged_a2_ok, [])
        flagged_a2_high, defects_a2_high = WikiProcessor.audit_reading_integrity(
            make_quiz(opt_80), passage_text=anchor, cefr_level="A2", blueprint_specs=bp_specs
        )
        self.assertIn(0, flagged_a2_high)
        self.assertTrue(any("50%" in d for d in defects_a2_high))

    def test_evaluate_reading_item_foundational_vs_intermediate_leakage(self):
        """QuizReadingEvaluatorMixin uses 55% threshold for FOUNDATIONAL and 35% for INTERMEDIATE."""
        from librarian.linguistics_core.quiz_reading_evaluator import QuizReadingEvaluatorMixin
        from librarian.linguistics_core.quiz_reading_models import (
            CEFRDifficultyTier,
            DiscourseRelationType,
            ReadingItemBlueprint,
        )

        anchor = "Most young people want to enjoy the warm love from their family, but not too much control."
        item = {
            "options": [
                "They prefer strict rules over love",
                "They use stamps to talk",
                "All children want parents watching",
                "They want love but not too much control",
            ],
            "correct_answer_index": 3,
        }
        bp_found = ReadingItemBlueprint(
            item_index=1,
            skill_type=DiscourseRelationType.FACTUAL_MECHANISM,
            target_paragraph_index=1,
            anchor_sentence_id="S-4",
            anchor_sentence_text=anchor,
            question_stem_prompt="What do young people want?",
            paraphrase_target_instruction="Paraphrase.",
            tier=CEFRDifficultyTier.FOUNDATIONAL,
        )
        res_found = QuizReadingEvaluatorMixin.evaluate_reading_item(item, bp_found)
        self.assertFalse(any("Lexical Leakage" in f for f in res_found.flags))

        bp_inter = ReadingItemBlueprint(
            item_index=1,
            skill_type=DiscourseRelationType.FACTUAL_MECHANISM,
            target_paragraph_index=1,
            anchor_sentence_id="S-4",
            anchor_sentence_text=anchor,
            question_stem_prompt="What do young people want?",
            paraphrase_target_instruction="Paraphrase.",
            tier=CEFRDifficultyTier.INTERMEDIATE,
        )
        res_inter = QuizReadingEvaluatorMixin.evaluate_reading_item(item, bp_inter)
        self.assertTrue(any("Lexical Leakage" in f for f in res_inter.flags))

    def test_expert_audit_prompt_consistency_and_l1_masking(self):
        """Reading expert audit prompt has no dead schema fields/duplicate headings, and L1 defects mask key quotes."""
        from unittest.mock import patch
        from librarian.expert_auditor import ExpertAuditor

        raw_prompt, _ = Prompts.get("expert_audit_reading")
        self.assertNotIn("plausibility_rating", raw_prompt)
        self.assertNotIn("elimination_rationale", raw_prompt)
        self.assertIn("Polarity Inversion / Opposite Fact", raw_prompt)
        self.assertEqual(raw_prompt.count("\n0.1 "), 1)
        self.assertIn("\n0.2 ", raw_prompt)

        captured = {}

        class DummyClient:
            model = "dummy-judge"

            def chat(self, messages, schema=None, task_name=None, **kwargs):
                captured["prompt"] = messages[1]["content"]
                return None

        with patch.object(ExpertAuditor, "get_judge_model", return_value="dummy-judge"):
            with patch("librarian.expert_auditor.LLMClient", return_value=DummyClient()):
                ExpertAuditor.audit_quiz(
                    source_text="Paragraph 1 text.",
                    quiz_data={
                        "title": "Test",
                        "questions": [
                            {
                                "question": "What do young people want?",
                                "options": ["A", "B", "C", "They want love but not too much control"],
                                "correct_answer_index": 3,
                                "category": "Detail/Recall",
                            }
                        ],
                    },
                    quiz_type="reading",
                    cefr_level="A1",
                    l1_defects=[
                        'Reading Item #1: Lexical leakage detected (50.0% 3-gram overlap > 35% with anchor [S-4]): "They want love but not too much control"'
                    ],
                )

        prompt_sent = captured.get("prompt", "")
        self.assertIn("Lexical leakage detected (50.0% 3-gram overlap > 35% with anchor [S-4])", prompt_sent)
        self.assertNotIn('anchor [S-4]): "They want love but not too much control"', prompt_sent)
        self.assertNotIn("rewrite the stem to remove echoed distractors", prompt_sent)

    def test_rejected_nonfatal_repair_does_not_invert_post_cure_score(self):
        """A rejected REPAIR cure (single_fit_valid=True) keeps original score without capping POST_CURE_SCORE below PRE_CURE_SCORE."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from librarian.processor_core.quiz_expert_audit import run_expert_audit_and_cure
        from librarian.expert_auditor import ExpertAuditor

        class DummyLLM:
            model = "gen-model"

            @staticmethod
            def unload_model(*args, **kwargs):
                pass

        class DummyProcessor:
            config = {"enable_expert_audit": True, "project_root": "."}
            llm = DummyLLM()

            @staticmethod
            def audit_reading_integrity(*args, **kwargs):
                return [], []

            @staticmethod
            def _shuffle_quiz_options(quiz_obj, preserve_blueprint_order=False):
                return quiz_obj

        quiz_obj = {
            "title": "Test",
            "questions": [
                {
                    "question": "What do young people want from their family?",
                    "options": ["Strict rules", "Stamps", "Parents watching", "Love without too much control"],
                    "correct_answer_index": 3,
                    "category": "Detail/Recall",
                    "explanation": "Paragraph 2.",
                },
                {
                    "question": "What is the main idea of the text?",
                    "options": ["Pros and cons", "Only WeChat", "Harder talks", "Stamps better"],
                    "correct_answer_index": 0,
                    "category": "Main Idea",
                    "explanation": "Paragraph 3.",
                },
            ],
        }
        prompt_ctx = SimpleNamespace(
            kwargs={"cefr_level": "A1", "target_language": "Chinese"},
            blueprint_specs=[],
            unit_headwords=[],
            unit_grammar_patterns=[],
            has_prescribed_options=False,
        )
        fake_report = {
            "overall_quality_score": 78,  # avg of 65 and 90 = 77.5 -> 78
            "questions": [
                {
                    "item_index": 1,
                    "triage_action": "REPAIR",
                    "single_fit_valid": True,
                    "pedagogical_score": 65,
                    "cured_question": {
                        "question": "What do young people want from their family?",
                        "options": ["Strict rules", "Stamps", "Parents watching", "Affection without excessive supervision"],
                        "correct_answer_index": 3,
                        "category": "Detail/Recall",
                        "explanation": "Paraphrased.",
                    },
                },
                {
                    "item_index": 2,
                    "triage_action": "PASS",
                    "single_fit_valid": True,
                    "pedagogical_score": 90,
                    "cured_question": None,
                },
            ],
        }

        with patch.object(ExpertAuditor, "resolve_available_judge_model", return_value=("judge-model", None)):
            with patch.object(ExpertAuditor, "audit_quiz", return_value=fake_report):
                with patch("librarian.processor_core.quiz_expert_audit._verify_cure_level1", return_value=True):
                    res = run_expert_audit_and_cure(
                        DummyProcessor(),
                        quiz_obj,
                        "reading",
                        "Test_Unit",
                        {"passage": "Sample passage.", "cefr_level": "A1"},
                        prompt_ctx,
                    )

        audit_meta = res["_expert_audit"]
        self.assertEqual(audit_meta["raw_generation_score"], 78)
        self.assertEqual(audit_meta["overall_quality_score"], 78)
        self.assertEqual(audit_meta["cure_stats"]["discard"], 1)

    def test_vocabulary_expert_audit_prompt_and_l1_echo_guidance(self):
        """Vocabulary expert audit prompt has no dead schema fields or 'academic words' leak, and L1 echo guides to REPAIR."""
        from unittest.mock import patch
        from librarian.expert_auditor import ExpertAuditor

        raw_prompt, _ = Prompts.get("expert_audit_vocabulary")
        self.assertNotIn("plausibility_rating", raw_prompt)
        self.assertNotIn("elimination_rationale", raw_prompt)
        self.assertNotIn("authentic academic words", raw_prompt)
        self.assertIn("Distractor Echo in Stem", raw_prompt)
        self.assertIn("CEFR {cefr_level}-appropriate words", raw_prompt)

        captured = {}

        class DummyClient:
            model = "dummy-judge"

            def chat(self, messages, schema=None, task_name=None, **kwargs):
                captured["prompt"] = messages[1]["content"]
                return None

        with patch.object(ExpertAuditor, "get_judge_model", return_value="dummy-judge"):
            with patch("librarian.expert_auditor.LLMClient", return_value=DummyClient()):
                ExpertAuditor.audit_quiz(
                    source_text="Sample passage.",
                    quiz_data={
                        "title": "Test",
                        "questions": [
                            {
                                "target_word": "telephone",
                                "question": "I will call the cinema to book two seats over the ____.",
                                "options": ["letter", "newspaper", "book", "telephone"],
                                "correct_answer_index": 3,
                            }
                        ],
                    },
                    quiz_type="vocabulary",
                    cefr_level="A1",
                    unit_headwords=["telephone"],
                    l1_defects=[
                        "Item #1 ('telephone'): Distractor option(s) echo verbatim in question stem outside blank: ['book']"
                    ],
                )

        prompt_sent = captured.get("prompt", "")
        self.assertIn("Use `REPAIR`", prompt_sent)
        self.assertIn("do NOT fabricate `-1`", prompt_sent)
        self.assertNotIn("triage each flagged item as REWRITE (or REPAIR)", prompt_sent)

    def test_reading_anchor_preselector_respects_named_sections(self):
        """Named sections appear in numbered passage headers and are capped at 1 anchor per section."""
        from librarian.linguistics_core.quiz_reading_models import DiscourseGraph, DiscourseSection
        from librarian.linguistics_core.reading_anchor_preselector import (
            _format_numbered_passage,
            validate_preselected_anchors,
        )

        graph = DiscourseGraph(
            paragraphs=[
                "Intro paragraph.",
                "Potlucks paragraph.",
                "Cards paragraph.",
                "Hats Off paragraph.",
                "Movies paragraph.",
                "Pat on the Back paragraph.",
            ],
            sentence_pool=[
                (1, "S-1", "Here are some posts online to thank those who have volunteered to offer help."),
                (2, "S-4", "I like to hold potlucks at the office and invite volunteers to join."),
                (3, "S-7", "It makes our volunteers know we are grateful for what they have done."),
                (4, "S-8", "Our library volunteers received various baskets of goodies, chocolates, and plants."),
                (4, "S-10", "The volunteers here seemed to appreciate the silent effort to recognize them."),
                (5, "S-11", "During National Volunteer Week we recognized our volunteers by taking them to movies."),
                (6, "S-17", "I simply draw around my hand on a piece of paper and print thanks."),
            ],
            causal_chains=[],
            contrast_spans=[],
            modality_spans=[],
            sections=[
                DiscourseSection(1, "Paragraph 1", "Intro"),
                DiscourseSection(2, "Potlucks for Staff and Volunteers", "Potlucks"),
                DiscourseSection(3, "Giving Cards to Volunteers", "Cards"),
                DiscourseSection(4, "Hats Off to Volunteers", "Hats"),
                DiscourseSection(5, "Afternoon at the Movies", "Movies"),
                DiscourseSection(6, "Pat on the Back", "Pat"),
            ],
        )

        formatted = _format_numbered_passage(graph)
        self.assertIn("Paragraph 4 [Hats Off to Volunteers]:", formatted)
        self.assertIn("Paragraph 1:\n", formatted)

        raw_anchors = [
            {"skill": "macro_gist", "sentence_id": "S-1", "focus_proposition": "Online posts thank volunteers for their help."},
            {"skill": "causal_chain", "sentence_id": "S-7", "focus_proposition": "Thank-you cards show volunteers they are appreciated."},
            {"skill": "factual_mechanism", "sentence_id": "S-8", "focus_proposition": "Library volunteers received baskets of goodies and chocolates."},
            {"skill": "modality_hedging", "sentence_id": "S-10", "focus_proposition": "Volunteers seemed to appreciate the silent recognition."},
            {"skill": "factual_mechanism", "sentence_id": "S-17", "focus_proposition": "Printing messages on hand-shaped paper is inexpensive."},
        ]
        accepted = validate_preselected_anchors(raw_anchors, graph, count=5)
        self.assertIn("factual_mechanism", accepted)
        # S-10 is in the same named section 4 ("Hats Off to Volunteers") as S-8, so it must be rejected.
        self.assertNotIn("modality_hedging", accepted)

    def test_section_clustering_gate_no_self_collision_or_duplicate_defects(self):
        """Section clustering gate must not flag Item #1 against itself or emit duplicate defects."""
        bp_specs = [
            {"section_title": "Hats Off to Volunteers"},
            {"section_title": "Hats Off to Volunteers"},
        ]
        quiz = {
            "questions": [
                {
                    "question": 'According to the "Hats Off to Volunteers" section, what happened?',
                    "options": [
                        "Volunteers received chocolates and flowers.",
                        "Volunteers went to a movie.",
                        "Volunteers brought potluck food.",
                        "Volunteers made paper hands.",
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail/Recall",
                },
                {
                    "question": 'In the "Hats Off to Volunteers" section, how did staff show thanks?',
                    "options": [
                        "They wore hats all week.",
                        "They sent thank-you cards.",
                        "They bought popcorn and drinks.",
                        "They cut colored paper.",
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail/Recall",
                },
            ]
        }
        flagged, defects = WikiProcessor.audit_reading_integrity(
            quiz,
            passage_text=(
                "Hats Off to Volunteers. Staff wore hats and gave chocolates and flowers. "
                "Other sections mention movie, potluck food, thank-you cards, popcorn, drinks, and colored paper."
            ),
            cefr_level="A2",
            blueprint_specs=bp_specs,
        )
        clustering_defects = [d for d in defects if "Section clustering defect" in d]
        self.assertEqual(len(clustering_defects), 1)
        self.assertIn("Reading Item #2:", clustering_defects[0])
        self.assertIn("also in Item #1", clustering_defects[0])
        self.assertNotIn(0, flagged)

    def test_hydrate_reading_enforces_paragraph_anchor_for_true_but_irrelevant(self):
        """Items using true_but_irrelevant must carry an explicit Paragraph N anchor in the stem."""
        bp_specs = [
            {
                "skill_type": "macro_gist",
                "paragraph": 1,
                "section_title": "Paragraph 1",
                "prescribed_distractor_operators": [{"operator": "true_but_irrelevant"}],
            },
            {
                "skill_type": "factual_mechanism",
                "paragraph": 5,
                "section_title": "Paragraph 5",
                "prescribed_distractor_operators": [{"operator": "true_but_irrelevant"}],
            },
            {
                "skill_type": "causal_chain",
                "paragraph": 4,
                "section_title": "Paragraph 4",
                "prescribed_distractor_operators": [{"operator": "true_but_irrelevant"}],
            },
            {
                "skill_type": "factual_mechanism",
                "paragraph": 2,
                "section_title": "Paragraph 2",
                "prescribed_distractor_operators": [{"operator": "true_but_irrelevant"}],
            },
        ]
        quiz = {
            "questions": [
                {"question": "What is the main purpose of the passage?", "options": ["a", "b", "c", "d"], "correct_answer_index": 0},
                {"question": "According to the text, what role do the Olympic Games play?", "options": ["a", "b", "c", "d"], "correct_answer_index": 0},
                {"question": "How does the use of red affect the emblem?", "options": ["a", "b", "c", "d"], "correct_answer_index": 0},
                {"question": "In Paragraph 2, what does the emblem reflect?", "options": ["a", "b", "c", "d"], "correct_answer_index": 0},
            ]
        }
        out = WikiProcessor.hydrate_reading_blueprint_items(quiz, bp_specs)
        qs = out["questions"]
        self.assertEqual(qs[0]["question"], "What is the main purpose of the passage?")
        self.assertEqual(qs[1]["question"], "According to Paragraph 5, what role do the Olympic Games play?")
        self.assertEqual(qs[2]["question"], "In Paragraph 4, how does the use of red affect the emblem?")
        self.assertEqual(qs[3]["question"], "In Paragraph 2, what does the emblem reflect?")


if __name__ == "__main__":
    unittest.main()
