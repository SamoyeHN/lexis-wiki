import unittest
import dataclasses
from librarian.processor import WikiProcessor
from librarian.expert_auditor import ExpertAuditor
from librarian.schemas import TranslationQuestion, TranslationQuiz


class TestAnchoredTranslation(unittest.TestCase):
    def setUp(self):
        pass

    def test_schema_instantiation(self):
        """Verify TranslationQuestion supports english_skeleton and target_keyword."""
        q = TranslationQuestion(
            translated_sentence="尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
            english_skeleton="Despite facing immense pressure, they [ ____ ] unjust orders.",
            target_keyword="defy",
            correct_english_answer="Despite facing immense pressure, they summoned the courage to defy unjust orders.",
            options=[
                "summoned the courage to defy",
                "summoned the courage for defying",
                "summoned the courage defy",
                "summoned courage to defying"
            ],
            correct_answer_index=0,
            hint="锁定词: defy; 注意不定式搭配",
            explanation="Option A 正确。summon the courage to do 是固定搭配，to 后接动词原形 defy。",
            design_audit="AUDIT: [中文 -> Target Keyword: defy + 不定式搭配] -> [English Skeleton Slot] -> [Trap 1: ...] [Trap 2: ...] [Trap 3: ...] -> [Why Distractors Fail]"
        )
        self.assertEqual(q.target_keyword, "defy")
        self.assertIn("[ ____ ]", q.english_skeleton)
        self.assertEqual(len(q.options), 4)

    def test_l1_audit_anchored_skeleton_success(self):
        """Verify anchored skeleton quiz passes Level 1 integrity gate without defects."""
        questions = [
            {
                "translated_sentence": "尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
                "english_skeleton": "Despite facing immense pressure, they [ ____ ] unjust orders.",
                "target_keyword": "defy",
                "correct_english_answer": "Despite facing immense pressure, they summoned the courage to defy unjust orders.",
                "options": [
                    "summoned the courage to defy",
                    "summoned courage for defying",
                    "summoned courage defy",
                    "summoned courage to defying"
                ],
                "correct_answer_index": 0,
                "hint": "锁定词: defy",
                "explanation": "Option A is correct.",
                "design_audit": "AUDIT: [违抗 -> Target Keyword: defy] -> [...]"
            }
        ]
        flagged, defects = WikiProcessor.audit_translation_integrity(
            {"questions": questions},
            unit_headwords=["defy", "pressure"],
            target_language="Chinese"
        )
        self.assertEqual(flagged, [])
        self.assertEqual(defects, [])

    def test_l1_audit_missing_skeleton_slot(self):
        """Verify Level 1 gate catches skeleton missing the [ ____ ] blank."""
        questions = [
            {
                "translated_sentence": "尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
                "english_skeleton": "Despite facing immense pressure, they defied unjust orders.",  # Missing slot!
                "target_keyword": "defy",
                "correct_english_answer": "Despite facing immense pressure, they defied unjust orders.",
                "options": ["defied", "defying", "to defy", "defies"],
                "correct_answer_index": 0,
                "explanation": "A is correct."
            }
        ]
        flagged, defects = WikiProcessor.audit_translation_integrity(
            {"questions": questions},
            unit_headwords=["defy"],
            target_language="Chinese"
        )
        self.assertIn(0, flagged)
        self.assertTrue(any("must contain exactly one '[ ____ ]' slot" in d for d in defects))

    def test_l1_audit_missing_keyword(self):
        """Verify Level 1 gate catches declared keyword missing in correct translation/options."""
        questions = [
            {
                "translated_sentence": "尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
                "english_skeleton": "Despite facing immense pressure, they [ ____ ] unjust orders.",
                "target_keyword": "hinder",  # Keyword declared but not present!
                "correct_english_answer": "Despite facing immense pressure, they summoned the courage to defy unjust orders.",
                "options": [
                    "summoned the courage to defy",
                    "summoned courage for defying",
                    "summoned courage defy",
                    "summoned courage to defying"
                ],
                "correct_answer_index": 0,
                "explanation": "A is correct."
            }
        ]
        flagged, defects = WikiProcessor.audit_translation_integrity(
            {"questions": questions},
            unit_headwords=["hinder", "defy"],
            target_language="Chinese"
        )
        self.assertIn(0, flagged)
        self.assertTrue(any("missing in correct translation/option" in d for d in defects))

    def test_l1_audit_legacy_full_sentence_backward_compatibility(self):
        """Verify legacy full-sentence translation quizzes without skeleton still pass smoothly."""
        questions = [
            {
                "translated_sentence": "随着人工智能技术的飞速发展，教育范式正在经历前所未有的深刻变革。",
                "correct_english_answer": "With the rapid advancement of artificial intelligence technology, educational paradigms are undergoing an unprecedented profound transformation.",
                "options": [
                    "With the rapid advancement of artificial intelligence technology, educational paradigms are undergoing an unprecedented profound transformation.",
                    "Along with rapid advancement for artificial intelligence technology, educational paradigms are undergoing an unprecedented profound transformation.",
                    "With the rapid advancement of artificial intelligence technology, educational paradigms undergo an unprecedented profound transformation.",
                    "Followed by rapid advancement of artificial intelligence technology, educational paradigms are undergoing an unprecedented profound transformation."
                ],
                "correct_answer_index": 0,
                "hint": "advancement",
                "explanation": "Option A is pristine.",
                "design_audit": "AUDIT: [人工智能飞速发展 -> Target Vocab: advancement + Prepositional Modifier] -> [...]"
            }
        ]
        flagged, defects = WikiProcessor.audit_translation_integrity(
            {"questions": questions},
            unit_headwords=["advancement", "transformation"],
            target_language="Chinese"
        )
        self.assertEqual(flagged, [])
        self.assertEqual(defects, [])

    def test_format_quiz_for_blind_audit_includes_skeleton_and_keyword(self):
        """Verify format_quiz_for_blind_audit outputs Target Keyword and English Skeleton anchors."""
        questions = [
            {
                "translated_sentence": "尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
                "english_skeleton": "Despite facing immense pressure, they [ ____ ] unjust orders.",
                "target_keyword": "defy",
                "options": [
                    "summoned the courage to defy",
                    "summoned courage for defying",
                    "summoned courage defy",
                    "summoned courage to defying"
                ],
                "correct_answer_index": 0
            }
        ]
        formatted = ExpertAuditor.format_quiz_for_blind_audit(
            source_text="Test source text",
            questions=questions,
            is_translation=True
        )
        self.assertIn("Target Keyword: defy", formatted)
        self.assertIn("English Skeleton: Despite facing immense pressure, they [ ____ ] unjust orders.", formatted)
        self.assertIn("[A] summoned the courage to defy  <-- [DECLARED TARGET TRANSLATION]", formatted)

    def test_auto_heal_index_desync_via_skeleton_and_explanation(self):
        """Verify sanitize_and_balance_quiz_keys auto-heals an LLM index desync (e.g. overbooking vs overbooks)."""
        quiz_data = {
            "title": "Translation Assessment",
            "questions": [
                {
                    "translated_sentence": "为了吸引更多客户，航空公司过度预订客票导致旅客排长队。",
                    "english_skeleton": "The airline [ ____ ] flights to meet demand, even though it caused inconvenience to passengers.",
                    "target_keyword": "overbook",
                    "correct_english_answer": "The airline overbooks flights to meet demand, even though it caused inconvenience to passengers.",
                    "options": [
                        "overbook",
                        "overbooking",
                        "overbooked",
                        "overbooks"
                    ],
                    "correct_answer_index": 1,  # Erroneous index pointing at 'overbooking'
                    "explanation": "Option D ‘overbooks’ is the only form that matches the present-simple tense required by the singular subject ‘airline’. Option A lacks the s-ending... Option B uses a noun form... Option C presents a past-tense..."
                }
            ]
        }
        healed_quiz = WikiProcessor.shuffle_quiz_options(quiz_data)
        q0 = healed_quiz["questions"][0]
        # In the healed quiz, the correct answer index must point to 'overbooks' (which matches the skeleton and explanation)
        correct_option_text = q0["options"][q0["correct_answer_index"]]
        self.assertEqual(correct_option_text, "overbooks")
        self.assertNotEqual(correct_option_text, "overbooking")

    def test_evaluator_translation_distractor_recycling_false_positive_prevention(self):
        """Verify evaluator does not flag morphological distractors of target keyword as in-list recycling."""
        from librarian.evaluator import _score_pedagogy
        items = [
            {
                "translated_sentence": "作为对传统文化的保护，学者们呼吁各方共同努力。",
                "english_skeleton": "As is argued in the study, \"The community must [ ____ ] the cultural heritage to prevent its loss.\",",
                "target_keyword": "preserve",
                "correct_english_answer": "As is argued in the study, \"The community must preserve the cultural heritage to prevent its loss.\",",
                "hint": "锁定词: preserve；注意动词原形与引语搭配。",
                "options": [
                    "preserve",
                    "to preserve",
                    "preserving the cultural heritage",
                    "preserves"
                ],
                "correct_answer_index": 0,
                "explanation": "Option A correctly supplies the base verb 'preserve' after modal 'must'."
            }
        ]
        # Unit study list contains 'preserve'
        user_prompt = "Vocabulary Study List: preserve, overbook, delegate, prune, raid"
        score, flags = _score_pedagogy(items, task_type="quiz", user_prompt=user_prompt)
        # Should not flag in-list distractor recycling
        recycling_flags = [f for f in flags if "in-list distractor recycling" in f]
        self.assertEqual(recycling_flags, [])
        self.assertGreaterEqual(score, 20.0)

    def test_evaluator_translation_target_keyword_in_skeleton(self):
        """Verify that target_keyword located in skeleton/answer (not options) passes pedagogy check."""
        from librarian.evaluator import _score_pedagogy
        items = [
            {
                "translated_sentence": "尽管我们想保留所有的记录，但为了简化流程，必须消除不必要的文件。",
                "english_skeleton": "We must eliminate unnecessary documents, even though [ ____ ].",
                "target_keyword": "eliminate",
                "correct_english_answer": "We must eliminate unnecessary documents, even though the staff prefers to keep them.",
                "hint": "锁定词: eliminate (消除); 记得在‘even though’后使用主语谓语一致的结构。",
                "options": [
                    "the staff prefer keep them",
                    "the staff prefers keeping them",
                    "the staff prefers to keep them",
                    "the staff prefer to keep them"
                ],
                "correct_answer_index": 2,
                "explanation": "Option C correctly uses singular verb with collective noun staff."
            }
        ]
        score, flags = _score_pedagogy(items, task_type="quiz")
        # Ensure it does not report target 'eliminate' not matching options[2]
        target_mismatch_flags = [f for f in flags if "target 'eliminate' not matching" in f]
        self.assertEqual(target_mismatch_flags, [])
        self.assertGreaterEqual(score, 25.0)


    def test_scheme_b_comparative_translation_appraisal(self):
        """Verify that Scheme B (idiomatic vs flawed translation appraisal) passes L1 Gate and Evaluator."""
        from librarian.evaluator import _score_pedagogy
        from librarian.schemas import TranslationQuestion, TranslationQuiz

        q = TranslationQuestion(
            translated_sentence="尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
            target_keyword="defy",
            target_grammar="Concessive clause",
            idiomatic_translation="Despite facing immense pressure, they summoned the courage to defy the unjust directives.",
            flawed_translation="Although facing immense pressure, but they summoned the courage to defy the unjust directives.",
            flaw_type="Chinglish syntax & redundant connective (Although... but)",
            diagnostic_critique="Version B commits an L1 negative-transfer error by pairing 'Although' with 'but'."
        )
        self.assertEqual(q.target_keyword, "defy")
        self.assertEqual(q.idiomatic_translation, "Despite facing immense pressure, they summoned the courage to defy the unjust directives.")

        # Test L1 Gate auto-synthesis and validation
        quiz_data = {"questions": [dataclasses.asdict(q)]}
        flagged, defects = WikiProcessor.audit_translation_integrity(
            quiz_data,
            unit_headwords=["defy", "pressure"],
            target_language="Chinese"
        )
        self.assertEqual(flagged, [])
        self.assertEqual(defects, [])
        # Verify options were synthesized
        self.assertEqual(len(quiz_data["questions"][0]["options"]), 2)
        self.assertEqual(quiz_data["questions"][0]["correct_answer_index"], 0)

        # Test Evaluator pedagogy scoring
        score, flags = _score_pedagogy(quiz_data["questions"], task_type="quiz")
        self.assertEqual([f for f in flags if "failed pedagogy check" in f], [])
        self.assertGreaterEqual(score, 25.0)

    def test_render_handout_comparative_appraisal(self):
        """Verify _render_handout correctly produces an interactive HTML handout for Scheme B."""
        from librarian.schemas import TranslationQuestion, TranslationQuiz
        processor = WikiProcessor()
        q = TranslationQuestion(
            translated_sentence="尽管面临重重阻力，他们依然鼓起勇气违抗不公的指令。",
            target_keyword="defy",
            target_grammar="Concessive clause",
            idiomatic_translation="Despite facing immense pressure, they summoned the courage to defy the unjust directives.",
            flawed_translation="Although facing big pressure, but they took courage to defy the unjust orders.",
            flaw_type="Chinglish redundant connective (Although... but)",
            diagnostic_critique="Version B commits an L1 negative-transfer error by pairing Although with but.",
            options=[
                "Despite facing immense pressure, they summoned the courage to defy the unjust directives.",
                "Although facing big pressure, but they took courage to defy the unjust orders."
            ],
            correct_answer_index=0
        )
        quiz = TranslationQuiz(
            title="Unit Test Translation Handout",
            questions=[q]
        )
        html = processor._render_handout(quiz, "translation", language="Chinese")
        self.assertIn("Unit Test Translation Handout", html)
        self.assertIn("defy", html)
        self.assertIn("appraisal-target-bar", html)
        self.assertIn("idiomatic_translation", html)
        self.assertIn("flawed_translation", html)
        self.assertIn("diagnostic_critique", html)

    def test_step1_and_step2_translation_micro_task_blueprint_generation(self):
        """
        Verify Step 1 (Register-Aligned Lexical & Syntactic Pairing) and
        Step 2 (Single-Point Minimal-Pair Corruption Operator) in build_translation_micro_task_blueprints.
        """
        from librarian.linguistics import LinguisticEngine

        vocab_items = [
            {
                "word": "pack up",
                "part_of_speech": "phrasal verb",
                "definition": "[spoken, informal] to stop working or operating properly",
                "quote": "The old printer packed up right before the deadline.",
                "example_usage": "My car engine packed up on the motorway.",
            },
            {
                "word": "accuse",
                "part_of_speech": "verb",
                "definition": "[formal] to say that someone has done something wrong or illegal",
                "quote": "They accused him of cheating.",
                "example_usage": "They accused him of cheating.",
            },
        ]
        grammar_items = [
            {
                "name": "Negative Adverbial Inversion",
                "formula": "Never / Seldom / Rarely + Auxiliary + Subject + Main Verb",
                "pedagogical_function": "Creates formal academic emphasis at the clause front.",
                "common_mistakes": "Grammar Warning (NEGATIVE INVERSION): Never keep normal declarative Subject + Verb order after fronted 'Seldom' or 'Never'.",
            },
            {
                "name": "Concessive Clause",
                "formula": "Although / Even though + Subject + Verb, Main Clause",
                "pedagogical_function": "Frames an everyday contrast between an obstacle and an outcome.",
                "common_mistakes": "Grammar Warning (CONCESSIVE CONNECTIVES): Never pair 'Although / Even though' with 'but' in the same sentence.",
            },
        ]

        blueprints = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=vocab_items,
            grammar_content=grammar_items,
            target_count=2,
            target_language="Simplified Chinese",
            cefr_level="B2",
        )
        self.assertEqual(len(blueprints), 2)

        bp_syn = next(bp for bp in blueprints if bp["focus_type"] == "syntactic")
        bp_lex = next(bp for bp in blueprints if bp["focus_type"] == "lexical")

        self.assertEqual(bp_syn["target_grammar_name"], "Negative Adverbial Inversion")
        self.assertEqual(bp_syn["target_keyword"], "")
        self.assertEqual(bp_syn["flaw_category"], "syntactic")

        self.assertEqual(bp_lex["target_keyword"], "accuse")
        self.assertEqual(bp_lex["target_grammar"], "")
        self.assertEqual(bp_lex["flaw_category"], "lexical")
        self.assertTrue(any(t in bp_lex["flaw_type"] for t in ("Preposition Trap", "Usage Trap", "Collocation")))

        for bp in blueprints:
            self.assertIn(bp["correct_answer_index"], (0, 1))
            self.assertIn("### Item", bp["micro_task_block"])
            self.assertIn("🎯 Micro-Task for LLM:", bp["micro_task_block"])
            self.assertIn("Minimal Pair", bp["micro_task_block"])

    def test_translation_fallback_to_syntax_when_no_authentic_traps(self):
        """
        Verify that when a unit's vocabulary items lack authentic error traps in pedlex_error_traps
        or L1_FALSE_COLLOCATION_CATALOG for their locked sense and CEFR level:
        1. Words without authentic traps are skipped (zero synthetic fake prepositions).
        2. External catalog words are NOT injected.
        3. All blueprint items fall back 100% smoothly to Unit Grammar Structure patterns.
        """
        from librarian.linguistics import LinguisticEngine

        vocab_items = [
            {
                "word": "carpet",
                "part_of_speech": "noun",
                "definition": "heavy woven material for covering floors",
                "quote": "A red carpet was laid out.",
                "example_usage": "My bedroom has a blue carpet.",
            },
            {
                "word": "wheel",
                "part_of_speech": "noun",
                "definition": "one of the round things under a car, bicycle, etc.",
                "quote": "The car has four wheels.",
                "example_usage": "He turned the steering wheel.",
            },
        ]
        grammar_items = [
            {
                "name": "Concessive Clause",
                "formula": "Although / Even though + Subject + Verb, Main Clause",
                "pedagogical_function": "Frames an everyday contrast between an obstacle and an outcome.",
                "common_mistakes": "Grammar Warning (CONCESSIVE CONNECTIVES): Never pair 'Although / Even though' with 'but' in the same sentence.",
            },
            {
                "name": "Inanimate Causation and Enablement",
                "formula": "[Inanimate Subject] + enable/allow/permit + [Object] + to + [VP]",
                "pedagogical_function": "Expresses causal enablement with an inanimate instrument as grammatical subject.",
                "common_mistakes": "Grammar Warning (Instrumental Fronting vs. Inanimate Causation): Do NOT use 'With [Tool], people can...'.",
            },
        ]

        blueprints = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=vocab_items,
            grammar_content=grammar_items,
            target_count=4,
            target_language="Chinese",
            cefr_level="B2",
        )
        self.assertEqual(len(blueprints), 4)

        # 100% of items must be syntactic items
        for bp in blueprints:
            self.assertEqual(bp["focus_type"], "syntactic")
            self.assertEqual(bp["flaw_category"], "syntactic")
            self.assertIn(bp["target_grammar_name"], ["Concessive Clause", "Inanimate Causation and Enablement"])
            self.assertEqual(bp["target_keyword"], "")

        # External catalog items (knowledge, suggestion, within, etc.) must NEVER be injected
        all_keywords = [bp.get("target_keyword") for bp in blueprints if bp.get("target_keyword")]
        self.assertEqual(all_keywords, [])

    def test_step3_zero_redundancy_schema_and_hydration(self):
        """
        Verify Step 3:
        1. translation_quiz.json schema requires only the 5 pruned LLM keys.
        2. hydrate_translation_blueprint_items deterministically populates target_keyword,
           target_grammar, flaw_type, CRC32-ordered options, correct_answer_index, and explanation.
        3. audit_translation_integrity enforces the >=85% Minimal-Pair overlap contract.
        """
        import json
        from pathlib import Path
        from librarian.linguistics import LinguisticEngine

        schema_path = Path("librarian/prompts/translation_quiz.json")
        schema_data = json.loads(schema_path.read_text(encoding="utf-8"))
        item_schema = schema_data["properties"]["questions"]["items"]
        expected_keys = {
            "translated_sentence",
            "idiomatic_translation",
            "flawed_translation",
            "diagnostic_critique",
        }
        self.assertEqual(set(item_schema["required"]), expected_keys)
        self.assertEqual(set(item_schema["properties"].keys()), expected_keys)

        blueprints = [
            {
                "item_index": 1,
                "target_keyword": "originate",
                "target_grammar": "Concessive Clause: Although / Even though + Subject + Verb, Main Clause",
                "flaw_type": "L1 Conjunction Redundancy (`Although ... but ...` double conjunction)",
                "correct_answer_index": 1,
            }
        ]
        raw_llm_output = {
            "title": "Translation Appraisal Quiz",
            "questions": [
                {
                    "translated_sentence": "虽然许多圣诞传统起源于德国，但它们如今已传播到世界各地。",
                    "idiomatic_translation": "Although many Christmas traditions originated in Germany, they have now spread around the world.",
                    "flawed_translation": "Although many Christmas traditions originated in Germany, but they have now spread around the world.",
                    "diagnostic_critique": "The flawed translation commits an L1 conjunction redundancy error by adding 'but' after an 'Although' clause, whereas the idiomatic version uses 'originated in' and a clean main clause.",
                }
            ],
        }

        hydrated = WikiProcessor.hydrate_translation_blueprint_items(raw_llm_output, blueprints)
        q0 = hydrated["questions"][0]
        self.assertTrue(q0.get("design_audit", "").startswith("AUDIT:"))
        self.assertEqual(q0["target_keyword"], "originate")
        self.assertEqual(
            q0["target_grammar"],
            "Concessive Clause: Although / Even though + Subject + Verb, Main Clause",
        )
        self.assertEqual(
            q0["flaw_type"],
            "L1 Conjunction Redundancy (`Although ... but ...` double conjunction)",
        )
        self.assertEqual(q0["correct_answer_index"], 1)
        self.assertEqual(q0["options"][1], q0["idiomatic_translation"])
        self.assertEqual(q0["options"][0], q0["flawed_translation"])
        self.assertEqual(q0["explanation"], q0["diagnostic_critique"])

        flagged, defects = WikiProcessor.audit_translation_integrity(
            hydrated,
            unit_headwords=["originate"],
            target_language="Chinese",
            cefr_level="B2",
            enforce_minimal_pair=True,
        )
        self.assertEqual(flagged, [])
        self.assertEqual(defects, [])

    def test_pruned_schema_evaluator_and_blueprint_isolation(self):
        """
        Regression test for:
        1. _score_pedagogy on pruned 5-field LLM output (before hydrate_translation_blueprint_items).
        2. POS & sense_idx isolation in get_word_error_traps ('interior' noun vs adj; 'cram' sense 0 vs sense 3).
        3. Syntactic trap resolution for passive/unaccusative (ignoring incidental 'never' in common_mistakes)
           and causative 'let sb. do' (avoiding truncation at 'sb.').
        """
        from librarian.evaluator import _score_pedagogy
        from librarian.linguistics import LinguisticEngine

        raw_pruned_items = [
            {
                "design_audit": "AUDIT: [interior] + [S VP, V-ing Phrase] -> Lexical Valency Trap",
                "translated_sentence": "参观完大厅后，我们注意到教堂的内部很昏暗。",
                "idiomatic_translation": "Having visited the hall, we noticed that the interior of the church was dark.",
                "flawed_translation": "Having visited the hall, we noticed that the interior from the church was dark.",
                "diagnostic_critique": "The flawed version uses 'interior from' instead of 'the interior of [sth]'.",
            },
            {
                "design_audit": "AUDIT: [cram] + [S let O Bare Inf] -> Causative Infinitive Trap (let sb to do)",
                "translated_sentence": "她允许我们挤进那辆小汽车，尽管空间很紧张。",
                "idiomatic_translation": "She let us cram into the small car, even though space was tight.",
                "flawed_translation": "She let us to cram into the small car, even though space was tight.",
                "diagnostic_critique": "The flawed version adds 'to' after causative 'let'.",
            },
        ]
        user_prompt = (
            "### Item 1 Specification ###\n"
            "- Target Keyword: interior (noun) — \"[written] the inner part or inside of something\"\n"
            "### Item 2 Specification ###\n"
            "- Target Keyword: cram (verb) — \"if a lot of people cram into a place or vehicle\"\n"
        )
        score, flags = _score_pedagogy(raw_pruned_items, task_type="quiz", user_prompt=user_prompt)
        self.assertEqual(flags, [])
        self.assertEqual(score, 25.0)

        interior_res = LinguisticEngine._resolve_translation_lexical_trap(
            word="interior",
            pos="noun",
            definition="[written] the inner part or inside of something",
            example_usage="The interior of the church was dark.",
        )
        self.assertEqual(interior_res["required_frame"], "the interior of [sth]")
        if interior_res.get("trap"):
            self.assertNotEqual(interior_res["trap"].get("trap_type"), "GRAM_ATTRIBUTIVE_ONLY")

        cram_res = LinguisticEngine._resolve_translation_lexical_trap(
            word="cram",
            pos="verb",
            definition="if a lot of people cram into a place or vehicle, they go into it so it is then full",
            example_usage="We all crammed in and Pete started the car.",
        )
        self.assertNotIn("week", cram_res["required_frame"].lower())
        self.assertIn("cram", cram_res["required_frame"].lower())

        passive_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "[S] + [be/modal be] + [V3]",
            "formula": "[S] + [be/modal be] + [V3]",
            "common_mistakes": (
                "Grammar Warning (Unaccusative Verbs in Passive Voice): Learners frequently passivize "
                "intransitive change-of-state verbs. Intransitive verbs like 'take place' never form a passive voice."
            ),
        })
        self.assertIn("Passive Voice", passive_trap["flaw_label"])
        self.assertNotIn("Inversion", passive_trap["flaw_label"])

        causative_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "[S] + let + [NP] + [Bare Infinitive]",
            "formula": "[S] + let + [NP] + [Bare Infinitive]",
            "common_mistakes": (
                "Grammar Warning (Causative 'Let' vs. 'Allow'): Learners frequently blend 'let sb. do' with 'allow sb. to do'."
            ),
        })
        self.assertIn("Causative Infinitive Trap", causative_trap["flaw_label"])
        self.assertNotIn("blend 'let sb)", causative_trap["flaw_label"])

        conj_adv_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "Discourse Stance & Transition Adverbs",
            "formula": "However, [Subject] + [Modal/VP]",
            "common_mistakes": (
                "Grammar Warning (Punctuating Conjunctive Adverbs): Learners frequently use a comma "
                "instead of a semicolon or period before 'however / nevertheless / therefore' when joining two independent clauses."
            ),
        })
        self.assertIn("Conjunctive Adverb Comma Splice", conj_adv_trap["flaw_label"])
        self.assertNotIn("before 'however /)", conj_adv_trap["flaw_label"])

        # Derived -ly adverb guard: 'effectively' must NOT be satisfied by base adjective 'effective'
        bad_adv_item = [{
            "translated_sentence": "由于被有效的管理策略所驱动，该项目实现了增长。",
            "target_keyword": "effectively",
            "idiomatic_translation": "Driven by effective management strategies, the project achieved growth.",
            "flawed_translation": "Driving by effective management strategies, the project achieved growth.",
            "options": [
                "Driven by effective management strategies, the project achieved growth.",
                "Driving by effective management strategies, the project achieved growth.",
            ],
            "correct_answer_index": 0,
        }]
        flagged, defects = WikiProcessor.audit_translation_integrity(
            {"questions": bad_adv_item},
            unit_headwords=["effectively"],
            target_language="Simplified Chinese",
        )
        self.assertIn(0, flagged)
        self.assertTrue(any("effectively" in d for d in defects))

    def test_l1_traps_inanimate_and_collocation_resolution(self):
        """Verify L1 transfer traps: Inanimate Subject, Because...so, and L1 Collocation False Friends."""
        from librarian.linguistics import LinguisticEngine

        # 1. Because ... so ... conjunction redundancy trap
        causal_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "Explanatory Causal Clause",
            "formula": "Because / Since + [Cause], [Result]",
            "common_mistakes": "Grammar Warning (L1 Conjunction Redundancy): Never pair 'Because' or 'Since' with 'so' in the same sentence.",
        })
        self.assertIn("Because / Since ... so ...", causal_trap["flaw_label"])
        self.assertIn("redundant `so`", causal_trap["corruption_step"])
        self.assertEqual(causal_trap["zh_cue"], "因为...，所以...")

        # 2. Inanimate Subject Packaging
        inanimate_pack_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "Inanimate Subject Propositional Packaging",
            "formula": "[Inanimate/Abstract Subject] + [reveal/demonstrate/show] + that + [Clause]",
            "common_mistakes": "Grammar Warning (Inanimate Subject vs. Circumstantial Fronting): Avoid 'Through this study, researchers found...'.",
        })
        self.assertIn("Inanimate Subject Packaging", inanimate_pack_trap["flaw_label"])
        self.assertIn("Through + [Study/Data]", inanimate_pack_trap["corruption_step"])
        self.assertEqual(inanimate_pack_trap["zh_cue"], "通过……，研究人员发现……")

        # 3. Inanimate Causation & Enablement
        inanimate_enable_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "Inanimate Causation and Enablement",
            "formula": "[Inanimate Subject] + enable/allow/permit + [Object] + to + [VP]",
            "common_mistakes": "Grammar Warning (Instrumental Prepositional Fronting): Avoid 'With the sensor, doctors can...'.",
        })
        self.assertIn("Inanimate Causation vs. Instrumental Prepositional Fronting", inanimate_enable_trap["flaw_label"])
        self.assertIn("With / By + [NP]", inanimate_enable_trap["corruption_step"])
        self.assertEqual(inanimate_enable_trap["zh_cue"], "凭借/借助……，人们能够……")

        # 4. L1 Collocation False Friend: acquire / knowledge
        knowledge_res = LinguisticEngine._resolve_translation_lexical_trap(
            word="knowledge",
            pos="noun",
            definition="the facts, skills, and understanding that you have gained through learning or experience",
        )
        self.assertEqual(knowledge_res["trap"]["trap_type"], "L1_COLLOC_FALSE_FRIEND")
        self.assertEqual(knowledge_res["required_frame"], "acquire / gain knowledge")
        self.assertEqual(knowledge_res["trap"]["wrong_frame"], "*learn knowledge*")
        self.assertIn("L1 False Collocation", knowledge_res["flaw_label"])

        # 5. L1 Collocation False Friend: suggestion
        sugg_res = LinguisticEngine._resolve_translation_lexical_trap(
            word="suggestion",
            pos="noun",
            definition="an idea, plan, or piece of advice that is given",
        )
        self.assertEqual(sugg_res["trap"]["trap_type"], "L1_COLLOC_FALSE_FRIEND")
        self.assertEqual(sugg_res["required_frame"], "make a suggestion")
        self.assertEqual(sugg_res["trap"]["wrong_frame"], "*raise / propose suggestions*")

        # 6. Blueprints generation integration with L1 traps
        vocab_items = [
            {"word": "knowledge", "part_of_speech": "noun", "definition": "skills and understanding gained"},
            {"word": "suggestion", "part_of_speech": "noun", "definition": "advice or recommendation"},
        ]
        grammar_items = [
            {
                "name": "Inanimate Subject Propositional Packaging",
                "formula": "[Inanimate/Abstract Subject] + [reveal/demonstrate/show] + that + [Clause]",
                "pedagogical_function": "Packages findings into authoritative inanimate subject.",
                "common_mistakes": "Grammar Warning (Inanimate Subject): Avoid 'Through...'.",
            },
            {
                "name": "Explanatory Causal Clause",
                "formula": "Because / Since + [Cause], [Result]",
                "pedagogical_function": "Connects cause and result without double conjunction.",
                "common_mistakes": "Grammar Warning (Double Conjunction): Never use 'Because... so...'.",
            },
        ]
        blueprints = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=vocab_items,
            grammar_content=grammar_items,
            target_count=4,
            target_language="Chinese",
            cefr_level="B2",
        )
        self.assertEqual(len(blueprints), 4)
        syntactic_bps = [b for b in blueprints if b["focus_type"] == "syntactic"]
        lexical_bps = [b for b in blueprints if b["focus_type"] == "lexical"]
        self.assertGreaterEqual(len(syntactic_bps), 1)
        self.assertGreaterEqual(len(lexical_bps), 1)
        self.assertTrue(any("Inanimate" in b["flaw_type"] or "Because" in b["flaw_type"] for b in syntactic_bps))
        self.assertTrue(any("False Collocation" in b["flaw_type"] for b in lexical_bps))
        # Ensure zh_cue appears in the micro_task_block
        self.assertTrue(any("通过" in b["micro_task_block"] or "因为" in b["micro_task_block"] for b in syntactic_bps))
        self.assertTrue(any("知识" in b["micro_task_block"] or "建议" in b["micro_task_block"] for b in lexical_bps))

    def test_l1_trap_parataxis_verb_stacking_resolution(self):
        """Verify L1 transfer trap: Parataxis Verb-Stack Trap (flat coordinate verb chain instead of participial subordination)."""
        from librarian.linguistics import LinguisticEngine

        # 1. Syntactic trap resolution
        parataxis_trap = LinguisticEngine._resolve_translation_syntactic_trap({
            "name": "Hierarchical Participial Subordination",
            "formula": "[V-ing / Having V-ed Phrase], [Subject] + [V2] and [V3]",
            "common_mistakes": "Grammar Warning (Parataxis Verb-Stacking Trap): Learners frequently string three verbs together with 'and' instead of using a participle.",
        })
        self.assertIn("Parataxis Verb-Stack Trap", parataxis_trap["flaw_label"])
        self.assertIn("flattening the hierarchical participial clause into a mechanical coordinate verb chain", parataxis_trap["corruption_step"])
        self.assertEqual(parataxis_trap["zh_cue"], "……（动作一），……（动作二）并……（动作三）")

        # 2. Minimal-pair word-overlap similarity >= 85% contract verification
        idiomatic = "Entering the laboratory, the researchers sanitized their equipment and commenced the experiment."
        flawed = "The researchers entered the laboratory, sanitized their equipment and commenced the experiment."
        sim = LinguisticEngine.calculate_minimal_pair_similarity(idiomatic, flawed)
        self.assertGreaterEqual(sim, 0.85)

        # 3. Blueprint generation integration
        grammar_items = [
            {
                "name": "Hierarchical Participial Subordination",
                "formula": "[V-ing / Having V-ed Phrase], [Subject] + [V2] and [V3]",
                "pedagogical_function": "Subordinates initial action into fronted participle.",
                "common_mistakes": "Grammar Warning (Parataxis Verb-Stacking): Avoid flat coordinate verb chains.",
            },
        ]
        blueprints = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=[{"word": "knowledge", "part_of_speech": "noun", "definition": "skills"}],
            grammar_content=grammar_items,
            target_count=2,
            target_language="Chinese",
            cefr_level="B2",
        )
        syn_bp = next(b for b in blueprints if b["focus_type"] == "syntactic")
        self.assertIn("Parataxis Verb-Stack", syn_bp["flaw_type"])
        self.assertIn("动作一", syn_bp["micro_task_block"])
        self.assertIn("NO flat coordinate verb stacking", syn_bp["micro_task_block"])

    def test_single_constituent_syntactic_parallelism_minimal_pair(self):
        """
        Verify that single-constituent syntactic parallelism edits (e.g. nominalization vs clause)
        in academic sentences (14/18 shared tokens = 77.8%) satisfy the Minimal-Pair contract.
        """
        from librarian.linguistics import LinguisticEngine

        idiomatic = "The key to success lies not in mere capital investment, but in the effective utilization of those resources."
        flawed = "The key to success lies not in mere capital investment, but in how to effectively utilize those resources."
        sim = LinguisticEngine.calculate_minimal_pair_similarity(idiomatic, flawed)
        self.assertGreaterEqual(sim, 0.85)

    def test_grambox_rule_trap_fascinate_progressive_activated(self):
        """GRAMBOX_RULE_TRAP full-sentence bad_example must not be filtered out by phrase-length check."""
        from librarian.linguistics import LinguisticEngine

        bps = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=[
                {
                    "word": "fascinate",
                    "part_of_speech": "verb",
                    "definition": "if someone or something fascinates you, you are attracted to them and think they are extremely interesting",
                    "example": "The idea of travelling through time fascinated him.",
                    "quote": "One of the things that fascinates us most about cats is the popular belief that they have nine lives.",
                }
            ],
            grammar_content=None,
            target_count=2,
            cefr_level="B1",
        )
        lex_bps = [b for b in bps if b.get("focus_type") == "lexical" and b.get("target_keyword") == "fascinate"]
        self.assertTrue(lex_bps, f"Expected lexical blueprint for fascinate, got: {bps}")
        bp = lex_bps[0]
        self.assertIn("Dolphins are fascinating me", bp["flaw_type"])
        self.assertIn("use `fascinate`, NOT `are fascinating`", bp["micro_task_block"])
        self.assertIn("progressive", bp["micro_task_block"])

    def test_reverse_indexed_common_error_corpus_and_a_an_trivia_exclusion(self):
        """Reverse-indexed COMMON_ERROR_CORPUS (abolish <- abandoned) must activate; a/an trivia must stay disabled."""
        from librarian.linguistics import LinguisticEngine

        # 'a' only has a/an trivia in COMMON_ERROR_CORPUS -> translation_ready == 0
        a_traps = LinguisticEngine.get_word_error_traps("a", pos="determiner")
        self.assertTrue(all(t.get("translation_ready", 0) == 0 for t in a_traps), a_traps)

        # 'abolish' (rescued from 'abandon' wrong-word-indexed row) must activate cleanly
        bps = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=[
                {
                    "word": "abolish",
                    "part_of_speech": "verb",
                    "definition": "to officially end a law, system, or institution",
                    "example": "Slavery was abolished in the US in 1865.",
                }
            ],
            grammar_content=None,
            target_count=2,
            cefr_level="B2",
        )
        lex_bps = [b for b in bps if b.get("focus_type") == "lexical" and b.get("target_keyword") == "abolish"]
        self.assertTrue(lex_bps, f"Expected lexical blueprint for abolish, got: {bps}")
        self.assertIn("use `abolished`, NOT `abandoned`", lex_bps[0]["micro_task_block"])

    def test_interchangeable_traps_disabled_frame_reset_and_grammar_isolation(self):
        """
        1) Interchangeable confused_with traps (recently vs lately, behave vs act) must have translation_ready == 0.
        2) _resolve_translation_lexical_frame must reset unrelated LDOCE patterns[0] ('More recently')
           to 'recently' when a COMMON_ERROR_CORPUS trap's good_example does not contain 'More recently'.
        3) _build_translation_context must not leak ✗/✓ grammar examples into kwargs['grammar_content']
           while preserving unit_grammar_patterns for L2 audit.
        """
        from types import SimpleNamespace
        from unittest.mock import patch
        from librarian.linguistics import LinguisticEngine
        from librarian.processor import WikiProcessor
        from librarian.processor_core.quiz_prompt_context import QuizPromptContext, _build_translation_context

        for w, forb in [("recently", "confused_with:lately"), ("behave", "confused_with:act")]:
            traps = [t for t in LinguisticEngine.get_word_error_traps(w) if t.get("forbidden_frame") == forb]
            self.assertTrue(traps, f"Expected {forb} row for {w}")
            self.assertTrue(all(t.get("translation_ready", 0) == 0 for t in traps), traps)

        mock_trap = [
            {
                "trap_type": "COMMON_ERROR_CORPUS",
                "forbidden_frame": "learner_error",
                "bad_example": "Lately someone told me the news.",
                "good_example": "Recently someone told me the news.",
                "rule_note": "Use recently for a point in time.",
                "diff_pair": "Lately -> Recently",
                "translation_ready": 1,
                "correct_frame": "Recently someone told me the news.",
                "wrong_frame": "Lately someone told me the news.",
                "dont_say": "Lately someone told me the news.",
            }
        ]
        with patch.object(LinguisticEngine, "get_word_error_traps", return_value=mock_trap):
            bps = LinguisticEngine.build_translation_micro_task_blueprints(
                vocab_content=[
                    {
                        "word": "recently",
                        "part_of_speech": "adverb",
                        "definition": "not long ago",
                        "example": "Recently the New York Animal Medical Center made a study of 132 cats.",
                    }
                ],
                grammar_content=None,
                target_count=2,
                cefr_level="B1",
            )
        rec_bps = [b for b in bps if b.get("focus_type") == "lexical" and b.get("target_keyword") == "recently"]
        self.assertTrue(rec_bps, f"Expected lexical blueprint for recently, got: {bps}")
        self.assertEqual(rec_bps[0]["required_lexical_frame"], "recently")
        self.assertIn("Use `recently` in its idiomatic usage above.", rec_bps[0]["micro_task_block"])
        self.assertNotIn("More recently", rec_bps[0]["micro_task_block"])

        dummy_proc = SimpleNamespace(
            _sanitize_vocab_for_quiz=WikiProcessor._sanitize_vocab_for_quiz,
            _sanitize_grammar_for_quiz=WikiProcessor._sanitize_grammar_for_quiz,
            config={"target_language": "Chinese"},
        )
        ctx = QuizPromptContext()
        _build_translation_context(
            dummy_proc,
            {
                "vocab_list": [
                    {
                        "word": "fascinate",
                        "part_of_speech": "verb",
                        "definition": "if someone or something fascinates you, you are attracted to them",
                    }
                ],
                "grammar_list": [
                    {
                        "syntax_topic": "Causal & Explanatory Subordinate Clauses (Because / Since / As)",
                        "pattern_formula": "because/since/as + [Cause Clause], [Result Clause]",
                        "pedagogical_function": "Explains the clear reason behind an action.",
                        "common_mistakes": (
                            "(Because ... So Redundancy) Learners frequently pair 'because' with 'so':\n"
                            "    ✗ *Because the heavy rain, so the match was delayed*.\n"
                            "    ✓ Because it rained heavily, the match was delayed."
                        ),
                    }
                ],
                "cefr_level": "B1",
            },
            count=2,
            ctx=ctx,
        )
        self.assertNotIn("✗", ctx.kwargs["grammar_content"])
        self.assertNotIn("✓", ctx.kwargs["grammar_content"])
        self.assertNotIn("Because it rained heavily", ctx.kwargs["grammar_content"])
        self.assertTrue(any("Because it rained heavily" in p for p in ctx.unit_grammar_patterns))

    def test_c1_syntactic_traps_and_punctuation_only_guard(self):
        """
        1) detect_comparative_translation_defect rejects optional-comma-only contrasts
           while allowing semicolon-vs-comma-splice contrasts.
        2) _resolve_translation_syntactic_trap gives concrete anti-double-key operators
           for Correlative Parallelism, With-Absolute, and Participial Adjuncts.
        """
        from librarian.linguistics import LinguisticEngine

        comma_defect = LinguisticEngine.detect_comparative_translation_defect(
            "The new policy not only improves productivity but also enhances morale.",
            "The new policy not only improves productivity, but also enhances morale.",
        )
        self.assertIsNotNone(comma_defect)
        self.assertIn("punctuation-only", comma_defect)

        semi_defect = LinguisticEngine.detect_comparative_translation_defect(
            "The current situation is severe; nevertheless, we must persist.",
            "The current situation is severe, nevertheless, we must persist.",
        )
        self.assertIsNone(semi_defect)

        corr = LinguisticEngine._resolve_translation_syntactic_trap(
            {
                "name": "Correlative Coordination Parallelism",
                "formula": "[S] + not only + [VP], but also + [VP]",
                "common_mistakes": "",
            }
        )
        self.assertIn("Not only", corr["corruption_step"])
        self.assertIn("comma", corr["corruption_step"])

        with_abs = LinguisticEngine._resolve_translation_syntactic_trap(
            {
                "name": "Prepositional 'With' Absolute Construction",
                "formula": "with + [NP] + [Participle]",
                "common_mistakes": "",
            }
        )
        self.assertIn("finite verb", with_abs["corruption_step"])

        part = LinguisticEngine._resolve_translation_syntactic_trap(
            {
                "name": "Non-Finite Participial Adjuncts",
                "formula": "[V-ing Phrase], [S] + [VP]",
                "common_mistakes": "",
            }
        )
        self.assertIn("Facing X", part["corruption_step"])

        contrastive_while = LinguisticEngine._resolve_translation_syntactic_trap(
            {
                "name": "Subordinate Contrastive Clauses (while / whereas)",
                "formula": "[S] + [VP], while + [S]",
                "common_mistakes": (
                    "Grammar Warning (Contrastive 'While / Whereas' Punctuation & Parallelism): "
                    "Learners frequently confuse contrastive ', while' with temporal 'while' or omit the contrasting subject."
                ),
            }
        )
        self.assertFalse(contrastive_while["flaw_label"].rstrip(")").endswith("with"))
        self.assertIn("omitting the contrasting subject", contrastive_while["corruption_step"])
        self.assertIn("NEVER merely dropping a comma", contrastive_while["corruption_step"])

        bps = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=[
                {
                    "word": "severe",
                    "part_of_speech": "adj",
                    "definition": "very bad or serious",
                }
            ],
            grammar_content=[
                {
                    "syntax_topic": "Resultative Degree Constructions (So + Adj / Such + NP + that ...)",
                    "pattern_formula": "[S] + [be/V] + such + [NP] + that + [Result Clause]",
                    "common_mistakes": "Grammar Warning (So vs. Such): confusing so and such",
                }
            ],
            target_count=1,
            cefr_level="B2",
        )
        self.assertTrue(bps)
        block = bps[0]["micro_task_block"]
        self.assertIn("[S] + [be/V] + such + [NP] + that + [Result Clause]", block)
        self.assertNotIn("reverse-translationese", block)
        self.assertNotIn("≥85% shared wording", block)

    def test_all_grammar_profiles_route_cleanly_without_p0_hijack(self):
        import json
        from pathlib import Path
        from librarian.linguistics import LinguisticEngine

        profiles_path = Path(__file__).resolve().parent.parent / "librarian" / "data" / "grammar_profiles.json"
        profiles = json.loads(profiles_path.read_text(encoding="utf-8")).get("profiles", {})

        routed = {}
        for pid, prof in profiles.items():
            cm = ((prof.get("tiers") or {}).get("B1_B2") or {}).get("common_mistakes", "")
            routed[pid] = LinguisticEngine._resolve_translation_syntactic_trap(
                {
                    "name": prof.get("name", ""),
                    "formula": prof.get("pattern_formula", ""),
                    "common_mistakes": cm,
                }
            )

        expected_prefixes = {
            "manner_similarity_clause": "Manner / Analogy Clause Trap",
            "subordinate_concessive": "L1 Conjunction Redundancy (`Although",
            "absolute_construction": "Nominative Absolute Finite-Verb",
            "object_complement_noun": "Nominal Object Complement Trap",
            "inverted_conditional_subjunctive": "Inverted Conditional Subjunctive Trap",
            "purpose_infinitive_adjunct": "Purpose Infinitive Trap",
            "prepositional_means_by_ving": "Prepositional Means Gerund Trap",
            "epistemic_stance_hedging": "Reporting / Stance Verb Complementation Trap",
            "proportional_comparative": "Proportional Comparative Word-Order & Tense Trap",
            "antithesis_parallelism": "Antithesis Parallelism Trap",
        }
        for pid, prefix in expected_prefixes.items():
            self.assertIn(pid, routed)
            self.assertTrue(
                routed[pid]["flaw_label"].startswith(prefix),
                f"{pid} routed to {routed[pid]['flaw_label']!r}, expected prefix {prefix!r}",
            )
            self.assertTrue(routed[pid].get("zh_cue"), f"{pid} missing zh_cue")

    def test_grammar_profiles_translation_trap_schema_and_profile_id_isolation(self):
        import json
        from pathlib import Path
        from librarian.linguistics import LinguisticEngine

        profiles_path = Path(__file__).resolve().parent.parent / "librarian" / "data" / "grammar_profiles.json"
        profiles = json.loads(profiles_path.read_text(encoding="utf-8")).get("profiles", {})
        self.assertGreaterEqual(len(profiles), 37)

        # 1. Every profile must define complete translation_trap and isolate 100% by profile_id
        for pid, prof in profiles.items():
            t_trap = prof.get("translation_trap")
            self.assertIsInstance(t_trap, dict, f"{pid} missing translation_trap")
            for k in ("flaw_label", "corruption_step", "constraint_note", "zh_cue"):
                self.assertTrue(str(t_trap.get(k) or "").strip(), f"{pid}.translation_trap.{k} is empty")
            resolved = LinguisticEngine._resolve_translation_syntactic_trap(
                {
                    "profile_id": pid,
                    "name": "Adversarial Synthetic Name",
                    "formula": "although despite make v-ing",
                    "common_mistakes": "despite as though comma splice",
                }
            )
            self.assertEqual(resolved, t_trap, f"profile_id={pid} leaked or cross-talked!")

        # 2. Markdown Profile ID parsing in build_translation_micro_task_blueprints
        md_grammar = (
            "## [[Adversarial Unrelated Title]]\n"
            "- **Pattern Formula**: [S] + [VP], as if + [S]\n"
            "- **Pedagogical Function**: Analogy\n"
            "- **Common Mistakes**: although despite comma splice\n"
            "- **Profile ID**: manner_similarity_clause\n"
        )
        bps = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=[{"word": "fascinate", "part_of_speech": "verb", "definition": "attract"}],
            grammar_content=md_grammar,
            target_count=1,
            cefr_level="B2",
        )
        self.assertEqual(len(bps), 1)
        self.assertEqual(
            bps[0]["flaw_type"],
            profiles["manner_similarity_clause"]["translation_trap"]["flaw_label"],
        )

        # 3. Lexical/syntactic deduplication: 'suggest' in syntactic track suppresses 'suggest' in lexical track
        bps_dedup = LinguisticEngine.build_translation_micro_task_blueprints(
            vocab_content=[
                {
                    "word": "suggest",
                    "part_of_speech": "verb",
                    "definition": "to tell someone your ideas about what they should do",
                    "example": "I suggest that you wait.",
                },
                {
                    "word": "abolish",
                    "part_of_speech": "verb",
                    "definition": "to officially end a law, system, or institution",
                    "example": "Slavery was abolished in 1865.",
                },
            ],
            grammar_content=[
                {
                    "syntax_topic": "Epistemic Stance & Clausal Hedging",
                    "pattern_formula": "[Evidence] + suggest + that + [Clause]",
                    "profile_id": "epistemic_stance_hedging",
                }
            ],
            target_count=2,
            cefr_level="B2",
        )
        lex_words = [b["target_keyword"] for b in bps_dedup if b["focus_type"] == "lexical"]
        self.assertNotIn("suggest", lex_words)
        self.assertIn("abolish", lex_words)



if __name__ == "__main__":
    import dataclasses
    unittest.main()





