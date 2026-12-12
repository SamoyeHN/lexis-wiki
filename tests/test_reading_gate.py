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
                        "A voice recorder"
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


if __name__ == "__main__":
    unittest.main()
