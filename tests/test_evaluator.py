import unittest
import tempfile
import json
from pathlib import Path
from typing import get_args

from librarian.evaluator import (
    LogEvaluator,
    _normalize_text,
    _clean_core,
    _ngram_coverage,
    _is_hallucinated_quote,
    _score_schema,
    _score_verbatim,
    _score_pedagogy,
    _score_uniqueness,
    _form_in_text,
    VALID_POS_SET,
    W_SCHEMA,
    W_VERBATIM,
    W_PEDAGOGY,
    W_UNIQUENESS,
)
from librarian.schemas import PARTS_OF_SPEECH, EXPRESSION_TYPES


class TestNormalizerAndCleanCore(unittest.TestCase):
    def test_markdown_and_punctuation_stripping(self):
        raw = '"his solemn, **secular** oath..."'
        cleaned = _clean_core(raw)
        self.assertEqual(cleaned, "his solemn secular oath")

    def test_ellipses_and_brackets(self):
        raw = "...working on the side [of] the weak…"
        cleaned = _clean_core(raw)
        self.assertEqual(cleaned, "working on the side of the weak")

    def test_smart_quotes(self):
        raw = "“He said, «hello» to everyone’s surprise”"
        cleaned = _clean_core(raw)
        self.assertEqual(cleaned, "he said hello to everyones surprise")


class TestVerbatimEvaluation(unittest.TestCase):
    def setUp(self):
        self.source = """CONTENT:
The prime minister took his solemn, secular oath before parliament.
He dedicated his entire life to public service."""

    def test_verbatim_with_markdown_in_quote(self):
        items = [{
            "word": "secular",
            "quoted_sentence": "The prime minister took his solemn, **secular** oath before parliament."
        }]
        score, flags = _score_verbatim(items, "vocabulary", self.source)
        self.assertEqual(score, W_VERBATIM)
        self.assertEqual(flags, [])

    def test_word_not_in_quote_flagged(self):
        items = [{
            "word": "oppressed",
            "quoted_sentence": "He dedicated his entire life to public service."
        }]
        score, flags = _score_verbatim(items, "vocabulary", self.source)
        self.assertEqual(score, 0.0)
        self.assertTrue(any("does not appear in quoted sentence" in f for f in flags))

    def test_hallucinated_quote_flagged(self):
        items = [{
            "word": "succinctly",
            "quoted_sentence": "*Not present in text, but inferred from the speech context.*"
        }]
        score, flags = _score_verbatim(items, "vocabulary", self.source)
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Hallucinated quote" in f for f in flags))

    def test_non_extraction_task_returns_none(self):
        items = [{"question": "What happened?"}]
        score, flags = _score_verbatim(items, "quiz", self.source)
        self.assertIsNone(score)
        self.assertEqual(flags, [])

    def test_quiz_reading_no_target_word_returns_none(self):
        # A reading/translation style quiz has no target_word -> nothing to verify -> N/A
        items = [{"question": "What is the main idea?", "options": ["A", "B", "C", "D"],
                  "correct_answer_index": 0, "explanation": "x"}]
        score, flags = _score_verbatim(items, "quiz", "Generate a reading quiz")
        self.assertIsNone(score)

    def test_quiz_target_word_in_wordlist_passes(self):
        source = "CONTENT:\n## [[tough]]\n## [[marathon]]\n## [[annual]]\n"
        items = [
            {"target_word": "tough", "options": ["a", "b", "tough", "c"], "correct_answer_index": 2},
            {"target_word": "marathon", "options": ["a", "marathon", "b", "c"], "correct_answer_index": 1},
        ]
        score, flags = _score_verbatim(items, "quiz", source)
        self.assertEqual(score, W_VERBATIM)
        self.assertEqual(flags, [])

    def test_quiz_hallucinated_target_word_flagged(self):
        source = "CONTENT:\n## [[tough]]\n## [[marathon]]\n"
        items = [
            {"target_word": "tough", "options": ["a", "b", "tough", "c"], "correct_answer_index": 2},
            {"target_word": "glaive", "options": ["glaive", "a", "b", "c"], "correct_answer_index": 0},
        ]
        score, flags = _score_verbatim(items, "quiz", source)
        self.assertEqual(score, round(W_VERBATIM / 2, 1))
        self.assertTrue(any("not found in supplied word list" in f for f in flags))

    def test_quiz_target_word_inflected_still_matches(self):
        # 'tougher' should match the headword 'tough' via shared-stem matching
        source = "CONTENT:\n## [[tough]]\n"
        items = [{"target_word": "tougher", "options": ["tougher", "a", "b", "c"], "correct_answer_index": 0}]
        score, flags = _score_verbatim(items, "quiz", source)
        self.assertEqual(score, W_VERBATIM)
        self.assertEqual(flags, [])

    def test_slot_expressions_and_lemmatized_word_in_quote(self):
        source = "CONTENT:\nExcessive exploitation of natural resources and greenhouse gas emissions pose a grave threat to the earth's essential ecology.\nWith the degradation of ecosystems, life will decline."
        items = [
            {
                "word": "pose [something] grave threat to [entity]",
                "quoted_sentence": "Excessive exploitation of natural resources and greenhouse gas emissions pose a grave threat to the earth's essential ecology."
            },
            {
                "word": "degrade",
                "quoted_sentence": "With the degradation of ecosystems, life will decline."
            }
        ]
        score, flags = _score_verbatim(items, "expressions", source)
        self.assertEqual(score, W_VERBATIM)
        self.assertEqual(flags, [])



class TestPedagogyEvaluation(unittest.TestCase):
    def test_all_schema_pos_are_valid(self):
        expected_pos = set(get_args(PARTS_OF_SPEECH))
        self.assertEqual(VALID_POS_SET, expected_pos)
        self.assertIn("noun", VALID_POS_SET)
        self.assertIn("verb", VALID_POS_SET)
        self.assertIn("adjective", VALID_POS_SET)

    def test_phrasal_verb_and_slot_headword_accepted(self):
        items = [{
            "word": "put [something] out",
            "part_of_speech": "phrasal verb",
            "definition": "to extinguish something such as a fire or cigarette",
            "quoted_sentence": "Firefighters managed to put out the blaze.",
            "example_usage": "Please put your cigarette out before entering.",
        }]
        score, flags = _score_pedagogy(items, "expressions")
        self.assertEqual(score, W_PEDAGOGY)
        self.assertEqual(flags, [])

    def test_multiword_headword_is_retyped_to_its_expression_type(self):
        """A vocabulary row labelled with the part of speech of one of its tokens ('tap
        into' -> 'verb') is re-typed to its OALD/PedLex expression type before it is scored;
        because 'tap into' is attested under tier='pattern' (no phrasal-verb block), it
        maps cleanly to 'collocation'."""
        items = [{
            "word": "tap into [something]",
            "part_of_speech": "verb",
            "definition": "to make use of a supply of something such as energy or knowledge",
            "quoted_sentence": "The company tapped into a network of former students.",
            "example_usage": "Her research tapped into archives nobody had read before.",
        }]
        score, flags = _score_pedagogy(items, "vocabulary")
        self.assertEqual(items[0]["part_of_speech"], "collocation")
        self.assertEqual(score, W_PEDAGOGY)
        self.assertEqual(flags, [])

    def test_frame_headword_is_retyped_to_a_set_phrase(self):
        """'as a whole' is a fixed frame, not a conjunction to be parsed."""
        items = [{
            "word": "as a whole",
            "part_of_speech": "conjunction",
            "definition": "considered all together",
            "quoted_sentence": "The industry as a whole reported a small gain.",
            "example_usage": "Viewed as a whole, the plan was sound.",
        }]
        score, flags = _score_pedagogy(items, "vocabulary")
        self.assertEqual(items[0]["part_of_speech"], "set phrase")
        self.assertEqual(score, W_PEDAGOGY)
        self.assertEqual(flags, [])

    def test_invalid_pos_flagged(self):
        items = [{
            "word": "alerting",
            "part_of_speech": "verb (present participle)",
            "definition": "warning someone",
            "quoted_sentence": "He was alerting the citizens.",
            "example_usage": "The guard was alerting everyone about the danger.",
        }]
        score, flags = _score_pedagogy(items, "vocabulary")
        self.assertEqual(score, 0.0)
        self.assertTrue(any("invalid PoS" in f for f in flags))

    def test_non_original_example_flagged(self):
        items = [{
            "word": "solemn",
            "part_of_speech": "adjective",
            "definition": "formal and dignified",
            "quoted_sentence": "He took a solemn oath.",
            "example_usage": "He took a solemn oath.",
        }]
        score, flags = _score_pedagogy(items, "vocabulary")
        self.assertEqual(score, 0.0)
        self.assertTrue(any("unoriginal duplicate of quoted_sentence" in f for f in flags))

    def test_quiz_pedagogy_validation(self):
        valid_quiz = [{
            "question": "Choose the correct word: _____",
            "options": ["cat", "dog", "bird", "fish"],
            "correct_answer_index": 0,
            "explanation": "Cat fits the context.",
        }]
        score, flags = _score_pedagogy(valid_quiz, "quiz")
        self.assertEqual(score, W_PEDAGOGY)
        self.assertEqual(flags, [])

    def test_quiz_with_duplicate_options_penalized(self):
        dup_quiz = [{
            "target_word": "tough",
            "question": "The run was ____.",
            "options": ["tough", "easy", "tough", "innovative"],
            "correct_answer_index": 0,
            "explanation": "Tough fits.",
        }]
        score, flags = _score_pedagogy(dup_quiz, "quiz")
        self.assertEqual(score, 0.0)
        self.assertTrue(any("duplicate options detected" in f for f in flags))

    def test_quiz_target_not_matching_options_slot_penalized(self):
        mismatch_quiz = [{
            "target_word": "tough",
            "question": "The run was ____.",
            "options": ["hard", "easy", "efficient", "innovative"],
            "correct_answer_index": 0,
            "explanation": "Hard fits.",
        }]
        score, flags = _score_pedagogy(mismatch_quiz, "quiz")
        self.assertEqual(score, 0.0)
        self.assertTrue(any("target 'tough' not matching options[0]" in f for f in flags))

    def test_quiz_target_inflected_in_correct_option_passes(self):
        inflected_quiz = [{
            "target_word": "assert",
            "question": "During the heated debate, she firmly ____ her position against the opposing council.",
            "options": ["asserted", "denied", "suggested", "questioned"],
            "correct_answer_index": 0,
            "explanation": "Asserted fits.",
        }]
        score, flags = _score_pedagogy(inflected_quiz, "quiz")
        self.assertEqual(score, W_PEDAGOGY)
        self.assertEqual(flags, [])

    def test_quiz_in_list_recycling_penalized(self):
        user_prompt = "## [[activism]]\n## [[obituary]]\n## [[specimen]]\n## [[aesthetic]]"
        recycled_quiz = [{
            "target_word": "activism",
            "question": "The people joined the ____ to promote social change.",
            "options": ["activism", "obituary", "specimen", "aesthetic"],
            "correct_answer_index": 0,
            "explanation": "Activism fits.",
        }]
        score, flags = _score_pedagogy(recycled_quiz, "quiz", user_prompt=user_prompt)
        self.assertEqual(score, 0.0)
        self.assertTrue(any("in-list distractor recycling" in f for f in flags))

    def test_quiz_multiple_blanks_flagged_and_penalized(self):
        double_blank_quiz = [{
            "target_word": "challenged",
            "question": "The defense attorney presented a novel ____ case that left the prosecution deeply ____ with unresolved ethical dilemmas.",
            "options": ["challenged", "tempted", "ordered", "disputed"],
            "correct_answer_index": 0,
            "explanation": "Challenged fits.",
        }]
        score, flags = _score_pedagogy(double_blank_quiz, "quiz")
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Multiple blanks (2) detected" in f for f in flags))
        # Ensure evaluate_log flags fatal and caps score
        log_data = {
            "log_name": "test_double_blank.log",
            "task": "quiz",
            "model": "test_model",
            "status": "SUCCESS",
            "parsed_json": {"questions": double_blank_quiz},
            "raw_response": "{}"
        }
        res = LogEvaluator.evaluate_log(log_data)
        self.assertLessEqual(res["composite_score"], 59.0)
        self.assertEqual(res["status"], "REVIEW_NEEDED")

    def test_quiz_stem_leakage_flagged_and_penalized(self):
        leak_quiz = [{
            "target_word": "challenged",
            "question": "The legal ________ was challenged by the opposing party during the hearing.",
            "options": ["challenged", "tempted", "ordered", "disputed"],
            "correct_answer_index": 0,
            "explanation": "Challenged fits.",
        }]
        score, flags = _score_pedagogy(leak_quiz, "quiz")
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Target word leaks verbatim into question stem" in f for f in flags))
        # Ensure evaluate_log flags fatal and caps score
        log_data = {
            "log_name": "test_leak.log",
            "task": "quiz",
            "model": "test_model",
            "status": "SUCCESS",
            "parsed_json": {"questions": leak_quiz},
            "raw_response": "{}"
        }
        res = LogEvaluator.evaluate_log(log_data)
        self.assertLessEqual(res["composite_score"], 59.0)
        self.assertEqual(res["status"], "REVIEW_NEEDED")

    def test_quiz_stem_leakage_deduped_and_minority_fatal_caps_at_repair_tier(self):
        leak_item = {
            "target_word": "challenged",
            "question": "The legal ____ was challenged by the opposing party during the hearing.",
            "options": ["challenged", "tempted", "ordered", "disputed"],
            "correct_answer_index": 0,
            "explanation": "Challenged fits the legal dispute context clearly.",
        }
        _score, flags = _score_pedagogy([leak_item], "quiz")
        leak_flags = [f for f in flags if "Target word leaks" in f]
        self.assertEqual(len(leak_flags), 1, leak_flags)

        clean_items = [
            {
                "target_word": f"word{i}",
                "question": f"The researcher noted a clear ____ in experiment number {i} yesterday.",
                "options": [f"word{i}", f"alpha{i}", f"bravo{i}", f"charlie{i}"],
                "correct_answer_index": 0,
                "explanation": "This option matches the context of the sentence.",
            }
            for i in range(9)
        ]
        log_data = {
            "log_name": "test_minority_leak.log",
            "task": "quiz",
            "model": "test_model",
            "status": "SUCCESS",
            "parsed_json": {"questions": clean_items + [leak_item]},
            "raw_response": "{}",
        }
        res = LogEvaluator.evaluate_log(log_data)
        self.assertEqual(res["status"], "REVIEW_NEEDED")
        self.assertGreaterEqual(res["composite_score"], 60.0)
        self.assertLessEqual(res["composite_score"], 79.0)

    def test_grammar_open_discovery_and_span_classify_auxiliary_audit(self):
        for task_name, payload in (
            ("grammar_open_discovery_JSON_MODE", {"grammar_items": [{"id": 1}]}),
            ("grammar_span_classify_JSON_MODE", {"mappings": [{"id": 1, "profile_id": "cleft_focus"}]}),
        ):
            res = LogEvaluator.evaluate_log({
                "log_name": f"{task_name}.log",
                "task": task_name,
                "model": "test_model",
                "status": "SUCCESS",
                "parsed_json": payload,
                "raw_response": "{}",
            })
            self.assertEqual(res["composite_score"], 100.0, (task_name, res))
            self.assertEqual(res["flags"], [], (task_name, res))
            self.assertEqual(res["status"], "SUCCESS", (task_name, res))


class TestNormalizedScoringAndLogAudit(unittest.TestCase):
    def test_composite_score_normalized_for_quiz(self):
        log_data = {
            "log_name": "test_quiz.log",
            "task": "quiz",
            "model": "test_model",
            "status": "SUCCESS",
            "user_prompt": "Generate a quiz",
            "parsed_json": {
                "questions": [{
                    "question": "What is the answer?",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer_index": 1,
                    "explanation": "B is correct because of reasons.",
                }]
            },
            "raw_response": '{"questions": [...]}'
        }
        eval_result = LogEvaluator.evaluate_log(log_data)
        self.assertIsNone(eval_result["scores"]["verbatim_faithfulness"])
        self.assertEqual(eval_result["composite_score"], 100.0)

    def test_failed_status_excluded_from_quality_average(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            success_log = tmp_path / "20260901_success.log"
            success_log.write_text("""=== TASK: quiz ===
=== MODEL: test_model ===
=== TIMESTAMP: Wed Sep  2 20:00:00 2026 ===
=== STATUS: SUCCESS ===

--- USER PROMPT ---
Generate quiz

--- RAW RESPONSE ---
{
  "questions": [
    {
      "question": "Q1?",
      "options": ["A", "B", "C", "D"],
      "correct_answer_index": 0,
      "explanation": "Exp"
    }
  ]
}
""", encoding="utf-8")

            failed_log = tmp_path / "20260901_failed.log"
            failed_log.write_text("""=== TASK: quiz ===
=== MODEL: test_model ===
=== TIMESTAMP: Wed Sep  2 20:01:00 2026 ===
=== STATUS: FAILED ===
=== FAILURE_CATEGORY: TIMEOUT ===

--- USER PROMPT ---
Generate quiz

--- RAW RESPONSE ---
""", encoding="utf-8")

            result = LogEvaluator.audit_all_logs(tmp_path, use_cache=False)
            hero = result["hero_board"]
            self.assertEqual(len(hero), 1)
            model_stat = hero[0]
            self.assertEqual(model_stat["model"], "test_model")
            self.assertEqual(model_stat["runs"], 2)
            self.assertEqual(model_stat["success_runs"], 1)
            self.assertEqual(model_stat["failed_runs"], 1)
            self.assertEqual(model_stat["composite_score"], 100.0)


class TestEvaluatorImprovements(unittest.TestCase):
    def test_safe_str_handles_none_and_types(self):
        from librarian.evaluator import _safe_str
        self.assertEqual(_safe_str(None), "")
        self.assertEqual(_safe_str(None, default="N/A"), "N/A")
        self.assertEqual(_safe_str("  word  "), "word")
        self.assertEqual(_safe_str(123), "123")

    def test_extract_items_skips_empty_preferred_list(self):
        from librarian.evaluator import _extract_items
        # If model outputs empty vocabulary list but valid expressions list
        parsed = {
            "vocabulary": [],
            "expressions": [{"word": "turn up", "part_of_speech": "phrasal verb"}]
        }
        items = _extract_items(parsed, "vocabulary")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["word"], "turn up")

    def test_extract_source_content_avoids_instruction_fallback(self):
        from librarian.evaluator import _extract_source_content
        # Prompt without CONTENT: or headings should return empty string
        prompt_without_content = "You are an assistant. Extract words."
        self.assertEqual(_extract_source_content(prompt_without_content), "")

        # Prompt with CONTENT: returns content correctly
        prompt_with_content = "You are an assistant.\n\nCONTENT:\nReal source sentence."
        self.assertEqual(_extract_source_content(prompt_with_content), "Real source sentence.")

class TestSyllabusParsing(unittest.TestCase):
    def test_parse_syllabus_sections_with_multiword_expressions(self):
        from librarian.processor import WikiProcessor
        sample_markdown = """# Text A
Good afternoon! Welcome to the university.
You will learn to get by on very little sleep and make the most of this unique experience.

## Syllabus Vocabulary
triumph
pledge
rewarding
remind sb. of sb. / sth.
get by (on / with)
make the most of sth.
in advance
all at once
early bird
prosperous
open the door to sth.

## Syllabus Grammar
- Inversion with negative adverbs
- Subjunctive mood in that-clauses
"""
        clean_body, vocab, grammar, expressions = WikiProcessor.parse_syllabus_sections(sample_markdown)
        
        self.assertNotIn("## Syllabus Vocabulary", clean_body)
        self.assertNotIn("## Syllabus Grammar", clean_body)
        self.assertIn("Good afternoon! Welcome to the university.", clean_body)
        
        self.assertIn("triumph", vocab)
        self.assertIn("pledge", vocab)
        self.assertNotIn("make the most of sth", vocab)
        
        self.assertEqual(len(grammar), 2)
        self.assertIn("Inversion with negative adverbs", grammar)
        
        self.assertIn("remind sb of sb / sth", expressions)
        self.assertIn("get by (on/with)", expressions)
        self.assertIn("make the most of sth", expressions)
        self.assertIn("in advance", expressions)
        self.assertIn("all at once", expressions)
        self.assertIn("early bird", expressions)
        self.assertIn("open the door to sth", expressions)
        
        self.assertNotIn("triumph", expressions)
        self.assertNotIn("pledge", expressions)
        self.assertNotIn("prosperous", expressions)

    def test_strict_single_blank_gate(self):
        from librarian.processor import WikiProcessor
        # Quiz with multiple blanks in stem
        quiz_multi_blank = {
            "questions": [
                {
                    "target_word": "remind",
                    "question": "He ____ me of ____ yesterday.",
                    "options": ["reminded", "warned", "convinced", "deprived"],
                    "correct_answer_index": 0
                },
                {
                    "target_word": "triumph",
                    "question": "The final victory was a personal ____ for the athlete.",
                    "options": ["triumph", "hazard", "obstacle", "setback"],
                    "correct_answer_index": 0
                }
            ]
        }
        flagged, msgs = WikiProcessor.audit_quiz_integrity(quiz_multi_blank)
        self.assertIn(0, flagged)
        self.assertNotIn(1, flagged)
        self.assertTrue(any("Multiple blanks" in msg for msg in msgs))


    def test_target_coverage_penalty_and_fatal_flag(self):
        user_prompt = (
            "### DETERMINISTIC TARGET PATTERNS (PRE-EXTRACTED BY COMPUTATIONAL LINGUISTICS) ###\n"
            "The following 5 academic structural patterns have been pre-identified:\n"
            "1. [S-8] (Logic & Stance) Formula: `while [Clause], [Main Clause]`\n"
            "2. [S-21] (Information Packaging) Formula: `[Subject] + [VP], [V-ing Phrase]`\n"
            "3. [S-23] (Cohesion & Framing) Formula: `, which suggests that [Clause]`\n"
            "4. [S-28] (Rhetoric & Emphasis) Formula: `not only [VP], but [VP]`\n"
            "5. [S-31] (Logic & Stance) Formula: `if [Clause], [Main Clause]`\n"
            "\n"
            "### PASSAGE ###\n"
            "[S-8] While the results were preliminary, they offered promise.\n"
            "[S-21] The team worked tirelessly, conducting several tests.\n"
            "[S-23] The rate increased, which suggests that demand grew.\n"
            "[S-28] They not only investigated the cause, but solved the issue.\n"
            "[S-31] If conditions deteriorate, action will be needed.\n"
        )
        # Model only returned 1 out of 5 patterns
        partial_json = {
            "grammar_patterns": [
                {
                    "design_audit": "AUDIT: [S-8] -> Logic & Stance -> while [Clause], [Main Clause]",
                    "pattern_formula": "while [Clause], [Main Clause]",
                    "quote": "While the results were preliminary, they offered promise.",
                    "category": "Logic & Stance",
                    "pedagogical_function": "Concessive contrast",
                    "imitation_example": "While this method is costly, it yields accurate outcomes.",
                    "common_mistakes": "Do not confuse while with although in temporal contexts.",
                    "cefr_level": "B2"
                }
            ]
        }
        log_data = {
            "task": "grammar",
            "model": "test-model",
            "user_prompt": user_prompt,
            "raw_response": json.dumps(partial_json),
            "parsed_json": partial_json,
        }
        res = LogEvaluator.evaluate_log(log_data)
        # 1/5 coverage must scale composite score to ~20%, not 100%!
        self.assertLessEqual(res["composite_score"], 25.0)
        self.assertTrue(any("Incomplete target coverage" in f for f in res["flags"]))
        self.assertTrue(any("1/5 targets" in f for f in res["flags"]))

    def test_ungrounded_formula_anchor_flag(self):
        user_prompt = (
            "### PASSAGE ###\n"
            "[S-31] If conditions deteriorate, action will be needed.\n"
        )
        # Model claims formula has [V-ing Phrase] but quote has no participle
        mismatched_json = {
            "grammar_patterns": [
                {
                    "design_audit": "AUDIT: [S-31] -> Information Packaging -> [Subject] + [VP], [V-ing Phrase]",
                    "pattern_formula": "[Subject] + [VP], [V-ing Phrase]",
                    "quote": "If conditions deteriorate, action will be needed.",
                    "category": "Information Packaging",
                    "pedagogical_function": "Participial adjunct",
                    "imitation_example": "The scientist reviewed the data, noting errors.",
                    "common_mistakes": "Avoid dangling participles.",
                    "cefr_level": "B2"
                }
            ]
        }
        log_data = {
            "task": "grammar",
            "model": "test-model",
            "user_prompt": user_prompt,
            "raw_response": json.dumps(mismatched_json),
            "parsed_json": mismatched_json,
        }
        res = LogEvaluator.evaluate_log(log_data)
        self.assertTrue(any("ungrounded in quote" in f for f in res["flags"]))


    def test_transparent_delivery_failed_blocking_frontmatter(self):
        from librarian.processor import WikiProcessor
        wp = WikiProcessor()
        # Simulated extraction data that failed QA with score 25 and fatal flag
        failed_data = {
            "title": "Test Grammar Failed",
            "overall_cefr_level": "B2",
            "grammar_patterns": [
                {
                    "name": "Defective Pattern",
                    "pattern_formula": "while [Clause], [Main Clause]",
                    "quote": "Unrelated sentence.",
                    "category": "Logic & Stance"
                }
            ],
            "_qa_audit": {
                "composite_score": 25.0,
                "flags": ["❌ [INCOMPLETE_COVERAGE] Incomplete target coverage: delivered only 1/5 targets"]
            }
        }
        md = wp._format_as_markdown(failed_data, "grammar", "TestUnit.md")
        self.assertIn("qa_status: \"failed\"", md)
        self.assertIn("qa_score: 25", md)
        self.assertIn("> [!CAUTION]", md)
        self.assertIn("Extraction Quality Gate Failed (Score: 25/100)", md)
        # Content item must NOT be rendered in body to prevent contamination
        self.assertNotIn("Defective Pattern", md)
        self.assertNotIn("Unrelated sentence", md)

    def test_transparent_delivery_passed_renders_body(self):
        from librarian.processor import WikiProcessor
        wp = WikiProcessor()
        passed_data = {
            "title": "Test Grammar Passed",
            "overall_cefr_level": "B2",
            "grammar_patterns": [
                {
                    "name": "Valid Pattern",
                    "pattern_formula": "while [Clause], [Main Clause]",
                    "quote": "While the results were preliminary, they offered promise.",
                    "category": "Logic & Stance",
                    "imitation_example": "Ex.",
                    "common_mistakes": "None."
                }
            ],
            "_qa_audit": {
                "composite_score": 92.0,
                "flags": []
            }
        }
        md = wp._format_as_markdown(passed_data, "grammar", "TestUnit.md")
        self.assertIn("qa_status: \"passed\"", md)
        self.assertIn("qa_score: 92", md)
        self.assertNotIn("> [!CAUTION]", md)
        self.assertIn("Valid Pattern", md)


    def test_verbatim_reading_vocab_context_sentence(self):
        source = "CONTENT:\nThe company aims to accelerate its digital transformation across all branches."
        items = [{
            "word": "accelerate",
            "context_sentence": "The company aims to accelerate its digital transformation across all branches."
        }]
        score, flags = _score_verbatim(items, "vocabulary", source)
        self.assertEqual(score, W_VERBATIM)
        self.assertEqual(flags, [])

    def test_comprehension_quiz_pedagogy_passes_without_blanks(self):
        items = [{
            "question": "What is the primary objective of the company's new digital strategy?",
            "options": [
                "To accelerate overall transformation",
                "To reduce operating branches",
                "To delay technological shifts",
                "To replace human resources"
            ],
            "correct_answer_index": 0,
            "explanation": "The passage directly confirms the aim is to accelerate transformation."
        }]
        score, flags = _score_pedagogy(items, "quiz")
        self.assertEqual(score, W_PEDAGOGY)
        self.assertEqual(flags, [])


    def test_mindmap_invalid_string_items_penalized(self):
        # Double-encoded string item inside branches array
        bad_mindmap = {
            "title": "Test Map",
            "root_name": "Root",
            "branches": [
                {"branch_name": "Branch 1", "sub_branches": []},
                '{"branch_name": "Branch 2", "sub_branches": []}',
                {"branch_name": "Branch 3", "sub_branches": []}
            ]
        }
        score, flags = _score_schema(bad_mindmap, task_type="mindmap")
        self.assertLess(score, W_SCHEMA)
        self.assertTrue(any("INVALID_ITEM_TYPE" in f for f in flags))

    def test_mindmap_insufficient_items_penalized(self):
        # Only 2 branches when schema requires at least 3
        short_mindmap = {
            "title": "Test Map",
            "root_name": "Root",
            "branches": [
                {"branch_name": "Branch 1", "sub_branches": []},
                {"branch_name": "Branch 2", "sub_branches": []}
            ]
        }
        score, flags = _score_schema(short_mindmap, task_type="mindmap")
        self.assertLess(score, W_SCHEMA)
        self.assertTrue(any("INSUFFICIENT_ITEMS" in f for f in flags))

    def test_example_usage_orthography_repair(self):
        import re
        data = {
            "title": "Vocab",
            "vocabulary": [
                {
                    "word": "well-kept",
                    "example_usage": "The laboratory's **wellkept** records proved essential.",
                    "quoted_sentence": "Authentic quote."
                },
                {
                    "word": "in-person",
                    "example_usage": "The workshop will be held **inperson** next week.",
                    "quoted_sentence": "Authentic quote."
                }
            ]
        }
        # Simulate LLMClient Level 1 Code Gate for orthographic hygiene
        for item in data["vocabulary"]:
            w = str(item.get("word", "")).strip()
            clean_target_w = re.sub(r'\[.*?\]|\(.*?\)', '', w).strip()
            if "-" in clean_target_w and item.get("example_usage"):
                unhyphen = clean_target_w.replace("-", "")
                if len(unhyphen) >= 4:
                    pat = r'\b' + re.escape(unhyphen) + r'\b'
                    item["example_usage"] = re.sub(pat, clean_target_w, item["example_usage"], flags=re.IGNORECASE)

        vocab = data["vocabulary"]
        self.assertIn("well-kept", vocab[0]["example_usage"])
        self.assertNotIn("wellkept", vocab[0]["example_usage"])
        self.assertIn("in-person", vocab[1]["example_usage"])
        self.assertNotIn("inperson", vocab[1]["example_usage"])


class TestQuizGateRegressions(unittest.TestCase):
    """Regression guards for the vocabulary quiz gates in _score_pedagogy."""

    def test_translation_and_comprehension_items_do_not_crash(self):
        # These item shapes never enter the lexical fill-in-the-blank branch, so every
        # blank-specific gate must still be bound or the shared pass computation crashes.
        mixed_quiz = [
            {
                "target_keyword": "in advance",
                "source_sentence": "Please book the hotel in advance.",
                "translated_sentence": "请提前预订酒店。",
                "english_skeleton": "Please book the hotel ____ .",
                "options": ["in advance", "all at once"],
                "correct_answer_index": 0,
                "explanation": "'in advance' means beforehand.",
            },
            {
                "question": "What is the main idea of the passage?",
                "options": ["A", "B", "C", "D"],
                "correct_answer_index": 1,
                "explanation": "The passage contrasts two time cultures.",
            },
        ]
        score, flags = _score_pedagogy(mixed_quiz, "quiz")
        self.assertIsNotNone(score)
        self.assertGreater(score, 0.0)

    def test_anchor_gate_waived_when_anchor_is_another_batch_target(self):
        user_prompt = (
            "## [[pay]]\n## [[punctuality]]\n"
            "### Item 1 ###\n"
            "- Target Word: pay\n"
            "- Part of Speech: verb\n"
            "- Inflectional Form: base form\n"
            "- Collocational Anchor: punctuality (verb_subject)\n"
        )
        quiz = [{
            "target_word": "pay",
            "question": "Even a small delay can ____ respect for your colleagues during a meeting.",
            "options": ["pay", "spend", "waste", "lose"],
            "correct_answer_index": 0,
            "explanation": "'pay' is the only verb that collocates with 'respect'.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=user_prompt)
        self.assertFalse(any("Anchor missing in question stem" in f for f in flags), flags)
        self.assertFalse(any("blueprint self-conflict" in f for f in flags), flags)
        self.assertFalse(any(f.startswith("❌") for f in flags), flags)
        self.assertGreater(score, 0.0)

    def test_anchor_presence_is_no_longer_a_level_one_gate(self):
        # F10 rule 1.1. 'sector' declares the anchor 'manufacture', the model writes
        # 'the manufacturing ____', a literal token search finds no 'manufacture', and that one
        # false error ate two of five repair slots and drove a 44-second regeneration round.
        # Level 1 no longer searches for a word inside a sentence; the blueprint checks its own
        # anchor against its own model sentence (LinguisticEngine blueprint_warnings) instead.
        user_prompt = (
            "## [[log]]\n## [[agenda]]\n"
            "### Item 1 ###\n"
            "- Target Word: log\n"
            "- Part of Speech: verb\n"
            "- Inflectional Form: base form\n"
            "- Collocational Anchor: into (prep)\n"
        )
        quiz = [{
            "target_word": "log",
            "question": "She forgot to ____ the meeting details before the business trip started.",
            "options": ["log", "record", "note", "enter"],
            "correct_answer_index": 0,
            "explanation": "'log' collocates with 'into' the system.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=user_prompt)
        self.assertFalse(any("Anchor missing in question stem" in f for f in flags), flags)
        self.assertFalse(any("Explanation anchor not grounded" in f for f in flags), flags)
        self.assertFalse(any("blank slot POS mismatch" in f for f in flags), flags)
        self.assertGreater(score, 0.0)

    def test_cross_target_cooccurrence_in_stem_is_allowed(self):
        user_prompt = "## [[log]]\n## [[agenda]]\n"
        quiz = [{
            "target_word": "log",
            "question": "She forgot to ____ the agenda before the business trip started.",
            "options": ["log", "record", "note", "enter"],
            "correct_answer_index": 0,
            "explanation": "'log' fits the context.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=user_prompt)
        self.assertFalse(any("cross-target leakage" in f for f in flags), flags)
        self.assertGreater(score, 0.0)


class TestBlueprintConcordanceGates(unittest.TestCase):
    """Evaluator-side gates: blueprint-owned options no longer trigger redundant post-LLM option morphology/slot audits."""

    def _prompt(self, headword, pos, inflection, anchor="general context"):
        return (
            f"## [[{headword}]]\n"
            "### Item 1 ###\n"
            f"- Target Word: {headword}\n"
            f"- Part of Speech: {pos}\n"
            f"- Inflectional Form: {inflection}\n"
            f"- Collocational Anchor: {anchor}\n"
        )

    def test_stem_that_contradicts_the_declared_form_is_no_longer_guessed(self):
        quiz = [{
            "target_word": "annoyed",
            "question": "What often ____ his colleagues most when the report arrived a day late was the tone.",
            "options": ["annoyed", "bothered", "disturbed", "irritated"],
            "correct_answer_index": 0,
            "explanation": "'annoyed' fits the context of a repeated irritation.",
        }]
        score, flags = _score_pedagogy(
            quiz, "quiz", user_prompt=self._prompt("annoyed", "verb", "past tense (VBD)")
        )
        self.assertFalse(any("requires VB/VBP" in f for f in flags), flags)
        self.assertFalse(any("Inflection discordance" in f for f in flags), flags)
        self.assertEqual(score, W_PEDAGOGY)

    def test_concordant_verb_item_raises_no_inflection_flag(self):
        quiz = [{
            "target_word": "annoyed",
            "question": "What ____ his colleagues most was that the report arrived a day late.",
            "options": ["annoyed", "bothered", "disturbed", "irritated"],
            "correct_answer_index": 0,
            "explanation": "'annoyed' fits the context of a repeated irritation.",
        }]
        score, flags = _score_pedagogy(
            quiz, "quiz", user_prompt=self._prompt("annoyed", "verb", "past tense (VBD)")
        )
        self.assertFalse(any("Inflection discordance" in f for f in flags))
        self.assertFalse(any("Verb option inflection mismatch" in f for f in flags))

    def test_verb_option_morphological_agreement_flags_base_distractors(self):
        quiz = [{
            "target_word": "protested",
            "question": "Citizens ____ against the new tax laws outside city hall.",
            "options": ["protested", "arise", "protect", "profess"],
            "correct_answer_index": 0,
            "explanation": "'protested' fits the context.",
        }]
        score, flags = _score_pedagogy(
            quiz, "quiz", user_prompt=self._prompt("protested", "verb", "past tense (VBD)")
        )
        self.assertTrue(any("Verb option inflection mismatch" in f for f in flags), flags)
        self.assertEqual(score, 0.0)

    def test_legal_noun_distractors_are_not_flagged(self):
        quiz = [{
            "target_word": "agenda",
            "question": "The committee circulated the written ____ before the quarterly meeting began.",
            "options": ["agenda", "minutes", "timetable", "proposal"],
            "correct_answer_index": 0,
            "explanation": "'agenda' is the document circulated before a meeting.",
        }]
        score, flags = _score_pedagogy(
            quiz, "quiz", user_prompt=self._prompt("agenda", "noun", "base form")
        )
        self.assertFalse(any("Distractor slot illegality" in f for f in flags))
        self.assertGreater(score, 0.0)

    def test_short_adj_pos_tag_skips_mixed_verb_inflection_gate(self):
        quiz = [{
            "target_word": "finished",
            "question": "I am finally ____ with this difficult chemistry assignment, so I can go out now.",
            "options": ["busy", "interested", "finished", "excited"],
            "correct_answer_index": 2,
            "explanation": "'finished' fits 'finished with' in the context of completing an assignment.",
        }]
        score, flags = _score_pedagogy(
            quiz, "quiz", user_prompt=self._prompt("finished", "adj", "base form")
        )
        self.assertFalse(any("Mixed verb inflections" in f for f in flags), flags)

    def test_comprehension_items_without_blanks_stay_evaluable(self):
        quiz = [
            {
                "question": "Why did the committee postpone the vote?",
                "options": ["delay", "procedure", "quorum", "pressure"],
                "correct_answer_index": 0,
                "explanation": "The passage attributes the postponement to a delay.",
            }
        ]
        score, flags = _score_pedagogy(quiz, "quiz")
        self.assertIsNotNone(score)
        self.assertFalse(any("Inflection discordance" in f for f in flags))

    def test_the_new_quiz_gates_are_registered_as_fatal(self):
        """A ❌ quiz gate must actually gate the pipeline, not just print a warning."""
        from librarian.evaluator import FATAL_QA_FLAGS
        self.assertIn("Stem verbatim from dictionary example", FATAL_QA_FLAGS)
        self.assertIn("Stem verbatim from curriculum quote", FATAL_QA_FLAGS)
        self.assertIn("Prescribed options altered", FATAL_QA_FLAGS)
        self.assertIn("Prescribed answer index altered", FATAL_QA_FLAGS)

    def test_retired_sentence_and_option_gates_are_not_fatal(self):
        """Nothing that needs a sentence read or re-audits blueprint-owned options may be a Level-1 fatal flag."""
        from librarian.evaluator import FATAL_QA_FLAGS
        for retired in (
            "blank slot POS mismatch",
            "placed the blank in a NOUN slot",
            "placed the blank in a finite VERB slot",
            "Anchor missing in question stem",
            "Explanation anchor not grounded",
            "Distractor slot illegality",
            "Inflection discordance",
            "cross-target leakage",
        ):
            self.assertNotIn(retired, FATAL_QA_FLAGS)

    def test_vocabulary_quiz_prompt_restores_the_copying_guard(self):
        prompt_path = Path(__file__).resolve().parent.parent / "librarian" / "prompts" / "vocabulary_quiz.md"
        text = prompt_path.read_text(encoding="utf-8")
        self.assertIn("NO COPYING INPUT EXAMPLES", text)
        self.assertIn("NO DISTRACTOR SELF-DEFINITION", text)
        self.assertIn("Declared Inflection Is Binding", text)

class TestQuoteProvenanceGate(unittest.TestCase):
    """
    Quote provenance on the evaluator side: a licensed quote may be emulated but never copied,
    and a display-only quote is too short to license anything at all.
    """

    def _prompt(self, headword, pos, extra_lines):
        return (
            f"## [[{headword}]]\n"
            "### Item 1 ###\n"
            f"- Target Word: {headword}\n"
            f"- Part of Speech: {pos}\n"
            "- Inflectional Form: base form\n"
            "- Collocational Anchor: general context\n"
            f"{extra_lines}"
        )

    def test_stem_that_copies_the_licensed_quote_is_flagged(self):
        prompt = self._prompt(
            "punctuality", "noun",
            "- Authentic Corpus Blueprint: 'The panel reviewed the written proposal before voting.'\n"
            "- Curriculum Quote (licensed): 'The board praised her punctuality at the quarterly review meeting.'\n",
        )
        quiz = [{
            "target_word": "punctuality",
            "question": "The board praised her ____ at the quarterly review meeting.",
            "options": ["punctuality", "accuracy", "diligence", "reliability"],
            "correct_answer_index": 0,
            "explanation": "'punctuality' names the quality the board praised.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertTrue(any("Stem verbatim from curriculum quote" in f for f in flags))
        self.assertEqual(score, 0.0)

    def test_stem_that_copies_a_display_only_quote_is_flagged(self):
        prompt = self._prompt(
            "diligence", "noun",
            "- Curriculum Quote (display-only, 2 words — too short to license the anchor or the "
            "sense, do not model the stem on it): 'Punctuality Pays'\n",
        )
        quiz = [{
            "target_word": "diligence",
            "question": "The firm's noticeboard still reads 'Punctuality Pays', which is the idea "
                         "the annual ____ award honours.",
            "options": ["diligence", "attendance", "reliability", "commitment"],
            "correct_answer_index": 0,
            "explanation": "'diligence' names the steady care the award recognises.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertTrue(any("Stem verbatim from curriculum quote" in f for f in flags))
        self.assertEqual(score, 0.0)

    def test_stem_that_copies_the_dictionary_example_is_flagged_even_beside_a_quote(self):
        # Regression: the blueprint example line and the licensed quote line coexist, and the
        # example must still be parsed as the dictionary sentence, not as the quote label.
        prompt = self._prompt(
            "serious", "adj",
            "- Collocational Anchor: about (prep)\n"
            "- Authentic Corpus Blueprint: 'Is she serious about giving up her job?'\n"
            "- Curriculum Quote (licensed): 'If you come from a culture that has a more relaxed "
            "view of time, you are likely to arrive late.'\n",
        )
        quiz = [{
            "target_word": "serious",
            "question": "Is she ____ about giving up her job to start her own small business "
                        "next month?",
            "options": ["earnest", "real", "thoughtful", "serious"],
            "correct_answer_index": 3,
            "explanation": "'serious about' is the bound-preposition frame.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertTrue(any("Stem verbatim from dictionary example" in f for f in flags))
        self.assertEqual(score, 0.0)

    def test_a_stem_that_only_alludes_to_the_weak_quote_is_not_flagged(self):
        prompt = self._prompt(
            "diligence", "noun",
            "- Curriculum Quote (display-only, 2 words — too short to license the anchor or the "
            "sense, do not model the stem on it): 'Punctuality Pays'\n",
        )
        quiz = [{
            "target_word": "diligence",
            "question": "The noticeboard notice about punctuality was pinned beside the payroll "
                         "list, and the annual ____ award honoured her for it.",
            "options": ["diligence", "attendance", "reliability", "commitment"],
            "correct_answer_index": 0,
            "explanation": "'diligence' names the steady care the award recognises.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertFalse(any("Stem verbatim" in f for f in flags))
        self.assertGreater(score, 0.0)
    def test_a_short_dictionary_example_masked_into_the_stem_is_flagged(self):
        # 'City employees cannot contribute to political campaigns.' is only 7 words, so every
        # 5-gram of it contains 'contribute'. Blanking the target used to erase the evidence.
        prompt = self._prompt(
            "contribute", "verb",
            "- Authentic Corpus Blueprint: 'City employees cannot contribute to political campaigns.'\n",
        )
        quiz = [{
            "target_word": "contribute",
            "question": "City employees cannot ____ to political campaigns during working hours.",
            "options": ["contribute", "donate", "belong", "react"],
            "correct_answer_index": 0,
            "explanation": "'contribute to' is the bound-preposition frame.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertTrue(any("Stem verbatim from dictionary example" in f for f in flags))
        self.assertEqual(score, 0.0)

    def test_a_short_licensed_quote_masked_into_the_stem_is_flagged(self):
        prompt = self._prompt(
            "invite", "verb",
            "- Authentic Corpus Blueprint: 'We invited some neighbours over for dinner.'\n"
            "- Curriculum Quote (licensed): 'Who should we invite to the party?'\n",
        )
        quiz = [{
            "target_word": "invite",
            "question": "Who should we ____ to the party now that the whole office has been asked?",
            "options": ["invite", "escort", "summon", "introduce"],
            "correct_answer_index": 0,
            "explanation": "'invite someone to an event' is the frame.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertTrue(any("Stem verbatim from curriculum quote" in f for f in flags))

    def test_an_original_stem_built_on_a_short_example_is_not_flagged(self):
        # Same blueprint, but the stem borrows only the syntactic frame and reuses no wording.
        prompt = self._prompt(
            "contribute", "verb",
            "- Authentic Corpus Blueprint: 'City employees cannot contribute to political campaigns.'\n",
        )
        quiz = [{
            "target_word": "contribute",
            "question": "Although the new recruits were eager to help, none of them were allowed to "
                        "____ money to the mayoral race while still on the payroll.",
            "options": ["contribute", "donate", "lend", "commit"],
            "correct_answer_index": 0,
            "explanation": "'contribute money to' is the bound-preposition frame.",
        }]
        score, flags = _score_pedagogy(quiz, "quiz", user_prompt=prompt)
        self.assertFalse(any("Stem verbatim from" in f for f in flags))
        self.assertGreater(score, 0.0)




class TestSharedFormMatcher(unittest.TestCase):
    """Backlog A1: the evaluator kept three private copies of the same substring
    heuristic for 'does the headword appear in this quote', so an inflected occurrence
    ('attaches' for the headword 'attach') was not counted as evidence. All three now
    delegate to one matcher built on LinguisticEngine's legal-form generator."""

    def test_inflected_occurrence_counts_as_evidence(self):
        self.assertTrue(_form_in_text("attach", "the firm attaches itself to a purpose"))
        self.assertTrue(_form_in_text("take", "he took the lead in the negotiation"))
        self.assertTrue(_form_in_text("child", "the children were waiting outside"))

    def test_derivational_stem_heuristic_is_preserved(self):
        # No inflection table covers 'degrade' -> 'degradation'; the historical
        # stem-prefix heuristic must keep accepting it.
        self.assertTrue(_form_in_text("degrade", "years of slow degradation"))

    def test_absent_word_is_still_absent(self):
        self.assertFalse(_form_in_text("attach", "the firm keeps its distance"))
        self.assertFalse(_form_in_text("", "an empty token"))
        self.assertFalse(_form_in_text("attach", ""))


class TestPrescribedOptionsAlignmentGate(unittest.TestCase):
    """Backlog D1: the blueprint owns the options and the answer index.

    `prescribed_options` and `correct_answer_index` are computed deterministically
    (zero-collision distractors, CRC32 option positions). The writer is allowed to
    author the stem, the explanation and the audit — nothing else. A shuffled or
    substituted option set silently invalidates every distractor guarantee the
    lexicon just made, so it is fatal, not a warning.
    """

    def _prompt(self, options="prune, trim, cut, carve", index=0):
        return (
            "## [[prune]]\n"
            "### Item 1 ###\n"
            "- Target Word: prune\n"
            "- Part of Speech: verb\n"
            "- Inflectional Form: base form\n"
            "- Collocational Anchor: back (prep)\n"
            f"- Prescribed Options: [{options}]\n"
            f"- Correct Answer Index: {index}\n"
            "- Contextual Definition: to cut away the unwanted parts of a plant.\n"
        )

    def _quiz(self, options, index=0):
        return [{
            "target_word": "prune",
            "question": "The gardener had to ____ back the overgrown roses before spring.",
            "options": options,
            "correct_answer_index": index,
            "explanation": "'prune back' is the bound frame; the alternatives do not take 'back'.",
        }]

    def test_verbatim_options_pass(self):
        score, flags = _score_pedagogy(
            self._quiz(["prune", "trim", "cut", "carve"]), user_prompt=self._prompt(), task_type="quiz"
        )
        self.assertEqual(score, 25.0)
        self.assertFalse(any("Prescribed options altered" in f for f in flags), flags)
        self.assertFalse(any("Prescribed answer index altered" in f for f in flags), flags)

    def test_substituted_option_is_flagged(self):
        score, flags = _score_pedagogy(
            self._quiz(["prune", "trim", "carve", "slice"]), user_prompt=self._prompt(), task_type="quiz"
        )
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Prescribed options altered" in f for f in flags), flags)
        self.assertTrue(any("introduced: ['slice']" in f for f in flags), flags)

    def test_shuffled_options_are_flagged(self):
        """Same four words, different order: the answer index no longer points at the target."""
        score, flags = _score_pedagogy(
            self._quiz(["prune", "trim", "carve", "cut"]), user_prompt=self._prompt(), task_type="quiz"
        )
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Prescribed options altered" in f for f in flags), flags)

    def test_moved_answer_index_is_flagged(self):
        score, flags = _score_pedagogy(
            self._quiz(["prune", "trim", "cut", "carve"], index=1),
            user_prompt=self._prompt(), task_type="quiz",
        )
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Prescribed answer index altered" in f for f in flags), flags)

    def test_altered_options_cannot_ship_as_passing(self):
        log_data = {
            "task": "quiz_vocabulary_Book_1_Unit_1_Passage_A",
            "model": "test-model",
            "user_prompt": self._prompt(),
            "raw_response": json.dumps({"questions": self._quiz(["prune", "trim", "carve", "slice"])}),
            "parsed_json": {"questions": self._quiz(["prune", "trim", "carve", "slice"])},
        }
        res = LogEvaluator.evaluate_log(log_data)
        self.assertLess(res["composite_score"], 60.0)
        self.assertEqual(res["status"], "REVIEW_NEEDED")
        self.assertTrue(any("Prescribed options altered" in f for f in res["flags"]), res["flags"])

    def test_alignment_gates_are_registered_as_fatal(self):
        from librarian.evaluator import FATAL_QA_FLAGS
        self.assertIn("Prescribed options altered", FATAL_QA_FLAGS)
        self.assertIn("Prescribed answer index altered", FATAL_QA_FLAGS)


class TestExpertAuditSchemaAndTruncationGate(unittest.TestCase):
    """
    Regression tests for:
    1. Elimination of pre-audit top-level summary fields ('未审先判') from all expert_audit*.json schemas.
    2. Nullable cured_question ('type': ['object', 'null']) preserved across Prompts.sync_factory_from_code().
    3. Cardinality deficit / early truncation gate when LLM audits fewer items than presented.
    """

    def test_expert_audit_schemas_have_no_pre_audit_fields_and_allow_null_cured_question(self):
        prompts_dir = Path(__file__).resolve().parent.parent / "librarian" / "prompts"
        schema_names = [
            "expert_audit.json",
            "expert_audit_vocabulary.json",
            "expert_audit_reading.json",
            "expert_audit_translation.json",
            "expert_audit_listening.json",
            "expert_audit_video.json",
        ]
        for fname in schema_names:
            schema = json.loads((prompts_dir / fname).read_text(encoding="utf-8"))
            self.assertEqual(list(schema["properties"].keys()), ["questions", "summary_verdict"], fname)
            self.assertEqual(schema["required"], ["questions", "summary_verdict"], fname)
            cured_prop = schema["properties"]["questions"]["items"]["properties"]["cured_question"]
            self.assertEqual(cured_prop["type"], ["object", "null"], fname)
            if fname != "expert_audit.json":
                self.assertIn("properties", cured_prop, fname)

    def test_truncated_audit_is_penalized_and_flagged(self):
        from librarian.expert_auditor import ExpertAuditor
        report = {
            "questions": [
                {"item_index": 1, "blind_solved_index": 2, "confidence": "Definite", "single_fit_valid": True, "pedagogical_score": 92, "triage_action": "PASS", "cured_question": None},
                {"item_index": 2, "blind_solved_index": 0, "confidence": "Definite", "single_fit_valid": True, "pedagogical_score": 92, "triage_action": "PASS", "cured_question": None},
            ],
            "summary_verdict": "Both audited items are solid.",
        }
        reconciled = ExpertAuditor.reconcile_report_scores(report, quiz_type="vocabulary", total_items=10)
        self.assertFalse(reconciled["pass_audit"])
        self.assertEqual(reconciled["missing_audit_items"], 8)
        self.assertEqual(reconciled["overall_quality_score"], 18)
        self.assertIn("audit truncated (2/10 items evaluated)", reconciled["summary_verdict"])


class TestRequiredStemFrameOrderGate(unittest.TestCase):
    def test_left_prep_frame_inversion_rejected_and_valid_accepted(self):
        user_prompt = """### Item 1 ###
- Target Word: surprise
- Part of Speech: noun
- Contextual Definition: the feeling you have when something unexpected or unusual happens
- Required Stem Frame: ... in ____
- Prescribed Options: [surprise, smile, stress, laugh]
- Correct Answer Index: 0
"""
        bad_items = [{
            "target_word": "surprise",
            "question": "When my sister walked into the room with a huge bouquet of flowers, I was filled with ____ in.",
            "options": ["surprise", "smile", "stress", "laugh"],
            "correct_answer_index": 0,
            "definition": "the feeling you have when something unexpected or unusual happens",
            "explanation": "The correct answer is 'surprise' rather than 'smile', 'stress', or 'laugh'.",
        }]
        score_bad, flags_bad = _score_pedagogy(bad_items, "quiz", user_prompt=user_prompt)
        self.assertLess(score_bad, W_PEDAGOGY)
        self.assertTrue(any("Required Stem Frame" in f for f in flags_bad), flags_bad)

        good_items = [{
            "target_word": "surprise",
            "question": "When my sister walked into the room with a huge bouquet of flowers, I gasped in ____.",
            "options": ["surprise", "smile", "stress", "laugh"],
            "correct_answer_index": 0,
            "definition": "the feeling you have when something unexpected or unusual happens",
            "explanation": "The correct answer is 'surprise' rather than 'smile', 'stress', or 'laugh'.",
        }]
        score_good, _ = _score_pedagogy(good_items, "quiz", user_prompt=user_prompt)
        self.assertEqual(score_good, W_PEDAGOGY)

        # Valid PP after blank ('in her eyes') must NOT trigger a false-alarm inversion
        valid_pp_items = [{
            "target_word": "surprise",
            "question": "When the guests walked into the room and saw the decorations, there was a look of ____ in her eyes.",
            "options": ["surprise", "smile", "stress", "laugh"],
            "correct_answer_index": 0,
            "definition": "the feeling you have when something unexpected or unusual happens",
            "explanation": "The correct answer is 'surprise' rather than 'smile', 'stress', or 'laugh'.",
        }]
        score_pp, flags_pp = _score_pedagogy(valid_pp_items, "quiz", user_prompt=user_prompt)
        self.assertEqual(score_pp, W_PEDAGOGY, flags_pp)

    def test_right_prep_frame_inversion_rejected(self):
        user_prompt = """### Item 1 ###
- Target Word: insight
- Part of Speech: noun
- Contextual Definition: a clear understanding of something
- Required Stem Frame: ... ____ into
- Prescribed Options: [insight, opinion, thought, view]
- Correct Answer Index: 0
"""
        bad_items = [{
            "target_word": "insight",
            "question": "The researcher looked carefully into ____ during the study.",
            "options": ["insight", "opinion", "thought", "view"],
            "correct_answer_index": 0,
            "definition": "a clear understanding of something",
            "explanation": "The correct answer is 'insight' rather than 'opinion', 'thought', or 'view'.",
        }]
        score_bad, flags_bad = _score_pedagogy(bad_items, "quiz", user_prompt=user_prompt)
        self.assertLess(score_bad, W_PEDAGOGY)
        self.assertTrue(any("Required Stem Frame" in f for f in flags_bad), flags_bad)

        good_items = [{
            "target_word": "insight",
            "question": "The report offered valuable ____ into the causes of the crisis.",
            "options": ["insight", "opinion", "thought", "view"],
            "correct_answer_index": 0,
            "definition": "a clear understanding of something",
            "explanation": "The correct answer is 'insight' rather than 'opinion', 'thought', or 'view'.",
        }]
        score_good, _ = _score_pedagogy(good_items, "quiz", user_prompt=user_prompt)
        self.assertEqual(score_good, W_PEDAGOGY)

    def test_pure_adjective_in_bare_np_slot_flagged(self):
        from librarian.linguistics import LinguisticEngine
        from librarian.processor import WikiProcessor

        bad_quiz = {
            "questions": [{
                "target_word": "parliamentary",
                "question": "The new bill must be debated and voted upon by the ____ before it can become law.",
                "options": ["judicial", "executive", "parliamentary", "municipal"],
                "correct_answer_index": 2,
            }]
        }
        flagged_bad, msgs_bad = WikiProcessor.audit_quiz_integrity(bad_quiz)
        if not LinguisticEngine._is_ldoce_disabled():
            self.assertIn(0, flagged_bad, msgs_bad)
        else:
            self.assertEqual(flagged_bad, [])

        good_quiz = {
            "questions": [
                {
                    "target_word": "parliamentary",
                    "question": "The ____ committee debated the new bill before voting.",
                    "options": ["judicial", "executive", "parliamentary", "municipal"],
                    "correct_answer_index": 2,
                },
                {
                    "target_word": "subject",
                    "question": "Every outdoor event is ____ to cancellation.",
                    "options": ["untouched", "aware", "subject", "conscious"],
                    "correct_answer_index": 2,
                },
                {
                    "target_word": "accusation",
                    "question": "The famous athlete denied a(n) ____ of using banned substances.",
                    "options": ["view", "interest", "accusation", "conversation"],
                    "correct_answer_index": 2,
                },
            ]
        }
        flagged_good, msgs_good = WikiProcessor.audit_quiz_integrity(good_quiz)
        self.assertEqual(flagged_good, [], msgs_good)

    def test_listening_l1_gate_flags_empty_script_turn(self):
        from librarian.processor import WikiProcessor

        listening_payload = {
            "title": "Lab Prep",
            "script": [
                {"speaker": "Aria", "text": "Could we use the simulation lab before the deadline?"},
                {"speaker": "Ryan", "text": "Sure, we just need to check the schedule first."},
                {"speaker": "Aria", "text": "Does the schedule require mission control sign-off beforehand?"},
                {"speaker": "Ryan", "text": ""},
                {"speaker": "Aria", "text": "Good catch, let's build that into our timeline."},
                {"speaker": "Ryan", "text": "Sounds good, I can verify that on Friday."},
            ],
            "questions": [
                {
                    "question": "Why does Aria mention the simulation lab?",
                    "options": [
                        "To run early checks before the deadline",
                        "To cancel the experiment permanently",
                        "To complain about equipment costs",
                        "To reschedule Friday's team meeting",
                    ],
                    "correct_answer_index": 0,
                    "category": "Detail",
                    "explanation": "Option A reflects what Aria says in her opening question.",
                }
            ],
        }
        _, gate_msgs = WikiProcessor.audit_listening_integrity(listening_payload, cefr_level="B1")
        self.assertTrue(
            any("Listening Script Gate: Turn 4" in m for m in gate_msgs),
            f"Expected empty Turn 4 to be flagged by audit_listening_integrity, got: {gate_msgs}",
        )

        res = LogEvaluator.evaluate_log({
            "log_name": "test_listening_empty_turn.log",
            "task": "Unit_quiz_listening_JSON_MODE",
            "model": "test-model",
            "status": "SUCCESS",
            "user_prompt": "Generate listening quiz",
            "parsed_json": listening_payload,
            "raw_response": json.dumps(listening_payload),
        })
        self.assertLess(res["composite_score"], 80.0)
        self.assertEqual(res["status"], "REVIEW_NEEDED")
        self.assertTrue(
            any("Listening Script Gate: Turn 4" in f for f in res["flags"]),
            res["flags"],
        )

    def test_distractor_stem_echo_prompt_and_l1_to_l2_handoff(self):
        from pathlib import Path
        from unittest.mock import patch
        from librarian.expert_auditor import ExpertAuditor
        from librarian.processor import WikiProcessor

        prompt_txt = (
            Path(__file__).resolve().parent.parent / "librarian" / "prompts" / "vocabulary_quiz.md"
        ).read_text(encoding="utf-8")
        self.assertIn("NO STEM TARGET OR DISTRACTOR LEAKAGE", prompt_txt)

        bad_quiz = {
            "title": "Echo Test",
            "questions": [
                {
                    "target_word": "courted",
                    "question": "The ministers knew that if they had ignored public anger, they would have ____ political disaster.",
                    "options": ["courted", "ignored", "stopped", "separated"],
                    "correct_answer_index": 0,
                    "definition": "to behave in a way that makes danger more likely",
                    "explanation": "Courted fits the context.",
                }
            ],
        }
        flagged, msgs = WikiProcessor.audit_quiz_integrity(bad_quiz)
        self.assertEqual(flagged, [0])
        self.assertTrue(any("ignored" in m and "echo verbatim" in m for m in msgs), msgs)

        # Irregular/distinct cognate forms (e.g. 'sunken' vs 'sunk') must pass L1 verbatim echo gate
        cognate_quiz = {
            "title": "Cognate Pass Test",
            "questions": [
                {
                    "target_word": "dredged",
                    "question": "The salvage crew has ____ the sunken chest up from the riverbed using a heavy-duty crane.",
                    "options": ["dug", "dredged", "sunk", "rigged"],
                    "correct_answer_index": 1,
                    "definition": "to bring something up from the bottom of a river",
                    "explanation": "Dredged fits the context.",
                }
            ],
        }
        flagged_c, msgs_c = WikiProcessor.audit_quiz_integrity(cognate_quiz)
        self.assertEqual(flagged_c, [], msgs_c)

        captured_prompts = []

        def fake_chat(self_llm, messages, **kwargs):
            captured_prompts.append(messages[-1]["content"])
            return {
                "overall_quality_score": 65,
                "blind_solve_accuracy": 1.0,
                "pass_audit": True,
                "summary_verdict": "Flagged L1 echo.",
                "questions": [{
                    "item_index": 1,
                    "blind_solved_index": 0,
                    "confidence": "Definite",
                    "single_fit_valid": True,
                    "triage_action": "REWRITE",
                    "pedagogical_score": 65,
                    "diagnostic_feedback": "Stem echoes distractor 'ignored'.",
                    "cured_question": {
                        "target_word": "courted",
                        "question": "The ministers knew that dismissing public protests would have ____ political disaster.",
                        "options": ["courted", "ignored", "stopped", "separated"],
                        "correct_answer_index": 0,
                        "definition": "to behave in a way that makes danger more likely",
                        "explanation": "Courted fits the context.",
                    },
                    "distractors": [],
                }],
            }

        with patch("librarian.expert_auditor.LLMClient.chat", new=fake_chat):
            ExpertAuditor.audit_quiz(
                "Sample passage.",
                bad_quiz,
                judge_model="mock-judge",
                quiz_type="vocabulary",
                l1_defects=msgs,
            )

        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("PRE-AUDIT LEVEL-1 DETERMINISTIC DEFECTS (MUST CURE)", captured_prompts[0])
        self.assertIn("ignored", captured_prompts[0])

    def test_reading_dangling_anaphor_prompt_and_l1_gate_sync(self):
        from pathlib import Path
        from librarian.processor import WikiProcessor

        prompt_txt = (
            Path(__file__).resolve().parent.parent / "librarian" / "prompts" / "reading_quiz.md"
        ).read_text(encoding="utf-8")
        self.assertIn("NO Dangling Anaphors", prompt_txt)

        bad_reading = {
            "title": "Reading Anaphor Gate",
            "questions": [
                {
                    "question": "According to Paragraph 2, what direct outcome results from accepting adolescent reactions?",
                    "options": [
                        "Adolescents stop developing independent judgment and obey rules quietly.",
                        "Parents avoid creating conflict by not fighting their child's growth.",
                        "This is the only way to ensure children never feel disillusioned.",
                        "Children stop praising the homes of their close school friends.",
                    ],
                    "correct_answer_index": 1,
                    "category": "Inference",
                    "explanation": "Paragraph 2 explains parents avoid conflict.",
                }
            ],
        }
        flagged, msgs = WikiProcessor.audit_reading_integrity(bad_reading, cefr_level="B2")
        self.assertIn(0, flagged, msgs)
        self.assertTrue(any("dangling anaphor 'This is'" in m for m in msgs), msgs)

    def test_listening_light_turn_passes_and_scenario_plan_audits_cleanly(self):
        from librarian.evaluator_core.eval_helpers import find_short_listening_script_turns

        script = [
            {"speaker": "Aria", "text": "Why are there so many plastic bags on the counter?"},
            {"speaker": "Andrew", "text": "Oh, I thought I grabbed our reusable ones from the car."},
            {"speaker": "Aria", "text": "Wait, really?"},
            {"speaker": "Andrew", "text": "Actually, they are still in the trunk!"},
        ]
        self.assertEqual(find_short_listening_script_turns(script), [])

        plan_payload = {
            "title": "Forgotten Reusable Bags",
            "everyday_setting": "Aria notices plastic bags on the kitchen counter after Andrew returns from shopping.",
            "speaker_1_role": "roommate",
            "speaker_2_role": "roommate",
            "bait_and_shifts": [
                {
                    "bait": "Andrew thought he brought the reusable bags inside.",
                    "real_key": "They are still in the car trunk.",
                }
            ],
        }
        plan_res = LogEvaluator.evaluate_log({
            "log_name": "test_listening_scenario_plan.log",
            "task": "listening_scenario_plan_JSON_MODE",
            "model": "test-model",
            "status": "SUCCESS",
            "user_prompt": "Plan listening scenario",
            "parsed_json": plan_payload,
            "raw_response": json.dumps(plan_payload),
        })
        self.assertEqual(plan_res["task_type"], "listening_scenario_plan")
        self.assertEqual(plan_res["composite_score"], 100.0)
        self.assertEqual(plan_res["flags"], [])

    def test_vbz_verb_options_like_burns_ignores_do_not_trigger_inflection_mismatch(self):
        vbz_quiz = {
            "title": "VBZ Inflection Test",
            "questions": [
                {
                    "target_word": "recycles",
                    "question": "The city council ____ thirty percent of all household waste.",
                    "options": ["recycles", "burns", "dumps", "ignores"],
                    "correct_answer_index": 0,
                    "explanation": "Option A is correct.",
                }
            ],
        }
        res = LogEvaluator.evaluate_log({
            "log_name": "test_vbz_inflection.log",
            "task": "Unit_quiz_vocabulary_JSON_MODE",
            "model": "test-model",
            "status": "SUCCESS",
            "user_prompt": "- Target Word: recycles\n- Part of Speech: verb",
            "parsed_json": vbz_quiz,
            "raw_response": json.dumps(vbz_quiz),
        })
        self.assertFalse(
            any("Verb option inflection mismatch" in f for f in res["flags"]),
            res["flags"],
        )

        vbd_quiz = {
            "title": "VBD Inflection Test",
            "questions": [
                {
                    "target_word": "inherited",
                    "question": "She ____ problems from her predecessor.",
                    "options": ["created", "invented", "inherited", "abandoned"],
                    "correct_answer_index": 2,
                    "explanation": "Option C is correct.",
                }
            ],
        }
        res_vbd = LogEvaluator.evaluate_log({
            "log_name": "test_vbd_inflection.log",
            "task": "Unit_quiz_vocabulary_JSON_MODE",
            "model": "test-model",
            "status": "SUCCESS",
            "user_prompt": "- Target Word: inherited\n- Part of Speech: verb",
            "parsed_json": vbd_quiz,
            "raw_response": json.dumps(vbd_quiz),
        })
        self.assertFalse(
            any("Verb option inflection mismatch" in f for f in res_vbd["flags"]),
            res_vbd["flags"],
        )


    def test_grammar_formula_anchor_ignores_metalanguage_tokens(self):
        from librarian.evaluator_core.scorer_pedagogy_extraction import validate_grammar_item

        ok, reasons = validate_grammar_item(
            {
                "design_audit": "AUDIT: ok",
                "pattern_formula": "modal + have + past participle",
                "quote": "They could have prevented the outbreak earlier.",
                "imitation_example": "They must have missed the early train.",
                "pedagogical_function": "Expresses deduction or unrealized possibility in the past.",
                "common_mistakes": "Using a bare base verb instead of a past participle after 'have'.",
            },
            align_formula_fn=lambda p, c: (True, p),
        )
        self.assertTrue(ok, reasons)
        self.assertFalse(any("formula anchor" in r.lower() for r in reasons), reasons)

        # Compound metalanguage token `to-infinitive` maps to surface anchor `to`
        ok_inf, reasons_inf = validate_grammar_item(
            {
                "design_audit": "AUDIT: ok",
                "pattern_formula": "[S] + [be] + made + to-infinitive",
                "quote": "Even really honest people are often made to feel guilty.",
                "imitation_example": "The students were made to complete the assignment before noon.",
                "pedagogical_function": "Expresses passive obligation using causative make with a to-infinitive.",
                "common_mistakes": "Omitting 'to' in passive causative 'be made to do'.",
            },
            align_formula_fn=lambda p, c: (True, p),
        )
        self.assertTrue(ok_inf, reasons_inf)
        self.assertFalse(any("to-infinitive" in r.lower() for r in reasons_inf), reasons_inf)


if __name__ == "__main__":
    unittest.main()
