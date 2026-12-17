"""Unit tests for PedLex v3 (OALD 10) compatibility & runtime adapters."""

import copy
import unittest

from librarian.linguistics import LinguisticEngine


class TestPedlexV3Compat(unittest.TestCase):
    def test_normalize_v3_entry_compat_adapts_v3_and_preserves_v2(self):
        v3_row = {
            "word": "obligation",
            "pos": "noun",
            "pos_all": "noun",
            "core_level": "B2",
            "senses": [
                {
                    "pos": "noun",
                    "sensenum": 1,
                    "cefr": "B2",
                    "grammar": ["U", "C"],
                    "patterns": ["obligation to do something"],
                    "examples": ["You are under no obligation to buy anything."],
                }
            ],
        }
        norm = LinguisticEngine._normalize_v3_entry_compat(copy.deepcopy(v3_row))
        self.assertEqual(norm["pos_all"], ["noun"])
        self.assertEqual(norm["cefr"], "B2")
        self.assertEqual(norm["core_level"], 2)
        self.assertEqual(norm["entry_status"], "active")
        s0 = norm["senses"][0]
        self.assertEqual(s0["syntax_codes"], ["U", "C"])
        self.assertEqual(s0["grammar"], "[uncountable, countable]")
        self.assertEqual(s0["sensenum"], "1")
        self.assertEqual(s0["pattern_bundles"], [])

        v2_row = {
            "word": "obligation",
            "pos": "noun",
            "pos_all": ["noun"],
            "core_level": 2,
            "entry_status": "active",
            "senses": [
                {
                    "pos": "noun",
                    "sensenum": "1",
                    "grammar": "[countable, uncountable]",
                    "syntax_codes": ["C", "U"],
                }
            ],
        }
        v2_copy = LinguisticEngine._normalize_v3_entry_compat(copy.deepcopy(v2_row))
        self.assertEqual(v2_copy["senses"][0]["grammar"], "[countable, uncountable]")
        self.assertEqual(v2_copy["core_level"], 2)

    def test_get_sense_snippet_collocations_guards_shared_dedicated_valency(self):
        celebration_s2 = {
            "patterns": ["celebration of something", "in celebration of something"],
            "collocations": {"verb_obj": ["have", "hold", "join"]},
            "is_shared_snippet": True,
        }
        self.assertEqual(LinguisticEngine.get_sense_snippet_collocations(celebration_s2), {})

        accumulate_s0 = {
            "patterns": [],
            "collocations": {"phrases": ["accumulate over the years", "accumulate over time"]},
            "is_shared_snippet": False,
        }
        self.assertEqual(
            LinguisticEngine.get_sense_snippet_collocations(accumulate_s0),
            {"phrases": ["accumulate over the years", "accumulate over time"]},
        )

    def test_select_verb_2a_2b_concrete_frame_unwraps_partitives_and_prefers_non_possessive(self):
        recycle_s0 = {
            "examples": ["Denmark recycles nearly 85% of its paper."],
            "collocations": {"phrases": ["can be recycled", "recycled waste, paper, materials, etc."]},
        }
        self.assertEqual(
            LinguisticEngine.select_verb_2a_2b_concrete_frame(recycle_s0, "recycle", "recycles", "VBZ"),
            "... ____ paper",
        )

        restart_s1 = {
            "examples": ["The doctors struggled to restart his heart.", "to restart a game"],
            "collocations": {},
        }
        self.assertEqual(
            LinguisticEngine.select_verb_2a_2b_concrete_frame(restart_s1, "restart", "restart", "VB"),
            "... to ____ a game",
        )

        absorb_s0 = {
            "examples": ["Plants absorb carbon dioxide from the air."],
            "collocations": {},
        }
        self.assertEqual(
            LinguisticEngine.select_verb_2a_2b_concrete_frame(absorb_s0, "absorb", "absorb", "VB"),
            "... ____ carbon dioxide",
        )

    def test_attributive_adjective_excludes_noun_sense_from_wsd_candidates(self):
        from unittest.mock import patch

        fake_entry = {
            "word": "unfortunate",
            "pos": "adjective",
            "kind": "article",
            "senses": [
                {"pos": "adjective", "definition": "having bad luck; caused by bad luck", "examples": ["It was an unfortunate accident."]},
                {"pos": "noun", "definition": "a person who does not have much luck, money, etc.", "examples": ["one of life's unfortunates"]},
            ],
        }
        with patch.object(LinguisticEngine, "get_pedlex_entry", return_value=fake_entry):
            cands = LinguisticEngine.build_top_k_vocab_candidates(
                "unfortunate",
                "A man without an education is an unfortunate victim of adverse circumstances.",
                pos="adjective",
                k=8,
            )
            cands_untyped = LinguisticEngine.build_top_k_vocab_candidates(
                "unfortunate",
                "A man without an education is an unfortunate victim of adverse circumstances.",
                pos=None,
                k=8,
            )
        self.assertTrue(cands)
        self.assertTrue(all(c.get("pos") == "adjective" for c in cands), cands)
        self.assertTrue(cands_untyped)
        self.assertTrue(all(c.get("pos") == "adjective" for c in cands_untyped), cands_untyped)

    def test_oald_synonym_group_double_key_guard_and_card_enrichment(self):
        self.assertEqual(
            LinguisticEngine.double_key_collision("abandon", "evacuate", pos="verb"),
            (True, "double_key_synonym_group"),
        )
        self.assertEqual(
            LinguisticEngine.double_key_collision("duty", "obligation", pos="noun"),
            (True, "double_key_synonym_group"),
        )
        self.assertFalse(
            LinguisticEngine.double_key_collision("abandon", "continue", pos="verb")[0]
        )

        duty_enr = LinguisticEngine.get_vocab_card_enrichment(
            "duty",
            pos="noun",
            definition="something that you feel you have to do because it is your moral or legal responsibility",
        )
        self.assertTrue(duty_enr["ipa"].startswith("/"), duty_enr)
        self.assertIn("Synonyms (responsibility)", duty_enr["thesaurus_note"])
        self.assertIn("obligation", duty_enr["thesaurus_note"])

        again_ent = LinguisticEngine.get_ldoce_entry("again")
        self.assertFalse(bool((again_ent or {}).get("is_awl")))

    def test_core_dictionary_and_syllabus_pattern_priority_for_pay(self) -> None:
        pay_ent = LinguisticEngine.get_ldoce_entry("pay")
        self.assertIsNotNone(pay_ent)
        s0 = pay_ent["senses"][0]

        b_no_pref = LinguisticEngine.pick_atomic_pattern_bundle(s0, "pay")
        self.assertIsNotNone(b_no_pref)
        self.assertEqual(b_no_pref["pattern"], "pay for something")

        b_with_pref = LinguisticEngine.pick_atomic_pattern_bundle(
            s0, "pay", preferred_pattern="pay for something"
        )
        self.assertIsNotNone(b_with_pref)
        self.assertEqual(b_with_pref["pattern"], "pay for something")

        for w, expected_sub in (("manage", "to do"), ("avoid", "doing")):
            ent = LinguisticEngine.get_ldoce_entry(w)
            v_sense = next(
                s for s in ent["senses"]
                if "verb" in str(s.get("pos", "")).lower()
                and any(expected_sub in str(p).lower() for p in (s.get("patterns") or []))
            )
            b = LinguisticEngine.pick_atomic_pattern_bundle(v_sense, w)
            self.assertIsNotNone(b)
            self.assertIn(expected_sub, b["pattern"].lower(), b)

        vocab_md = (
            "## [[pay]] verb A1 `[intransitive, transitive]` /peɪ/\n"
            "- **Definition**: to give somebody money for work, goods, services, etc.\n"
            "- **Quoted Sentence**: **Punctuality Pays!\n"
            "- **Example Usage**: I'll pay for the tickets.\n"
            "- **Collocations**: ability to pay; pay for something\n"
            "- **Pattern**: *pay for something*\n"
        )
        skels = LinguisticEngine.build_precomputed_target_skeletons(
            vocab_md, target_count=1, multi_word_ratio=0.0, passage_level="A2"
        )
        self.assertEqual(len(skels), 1)
        frame = str(skels[0].get("cloze_slot_frame") or "")
        self.assertTrue(frame, skels[0])
        self.assertNotIn("to sit", frame.lower(), skels[0])
        self.assertNotIn("demand", [o.lower() for o in skels[0].get("prescribed_options", [])])

    def test_npi_polarity_sense_detection_and_bear_frame_guard(self) -> None:
        bear_ent = LinguisticEngine.get_ldoce_entry("bear")
        afford_ent = LinguisticEngine.get_ldoce_entry("afford")
        pay_ent = LinguisticEngine.get_ldoce_entry("pay")
        admit_ent = LinguisticEngine.get_ldoce_entry("admit")
        self.assertTrue(LinguisticEngine.is_npi_polarity_sense(bear_ent["senses"][0]))
        self.assertFalse(LinguisticEngine.is_npi_polarity_sense(bear_ent["senses"][1]))
        self.assertTrue(LinguisticEngine.is_npi_polarity_sense(afford_ent["senses"][1]))
        self.assertFalse(LinguisticEngine.is_npi_polarity_sense(pay_ent["senses"][0]))
        self.assertFalse(LinguisticEngine.is_npi_polarity_sense(admit_ent["senses"][0]))

        bear_md = (
            "## [[bear]] verb B1 `[transitive]`\n"
            "- **Definition**: to be able to accept and deal with something unpleasant\n"
            "- **Quoted Sentence**: I can't bear the thought of losing you.\n"
            "- **Example Usage**: I can't bear having cats in the house.\n"
        )
        skels = LinguisticEngine.build_precomputed_target_skeletons(
            bear_md, target_count=1, multi_word_ratio=0.0, passage_level="B1"
        )
        self.assertEqual(len(skels), 1)
        frame = str(skels[0].get("cloze_slot_frame") or "")
        self.assertNotIn("thought", frame.lower(), skels[0])
        self.assertEqual(str(skels[0].get("micro_task") or "").count("Negative/modal polarity usage"), 1)

    def test_oald_idiom_expression_candidates_and_grammar_box_body(self) -> None:
        cands_htdw = LinguisticEngine.build_top_k_expression_candidates(
            "have to do with", "One of the things has to do with punctuality.", expr_type="collocation"
        )
        self.assertTrue(cands_htdw, "Expected OALD idiom candidates for 'have to do with'")
        defs_htdw = " ".join(str(c.get("definition") or "").lower() for c in cands_htdw)
        self.assertTrue("connected" in defs_htdw or "about" in defs_htdw, cands_htdw)
        self.assertNotIn("needing to do", defs_htdw, cands_htdw)

        cands_adv = LinguisticEngine.build_top_k_expression_candidates(
            "in advance", "Schedule meetings in advance.", expr_type="set phrase"
        )
        self.assertTrue(cands_adv, "Expected OALD idiom candidates for 'in advance'")

        cands_hand = LinguisticEngine.build_top_k_expression_candidates(
            "at hand", "Finish the business at hand.", expr_type="set phrase"
        )
        self.assertTrue(cands_hand, "Expected OALD idiom candidates for 'at hand'")

        likely_enr = LinguisticEngine.get_vocab_card_enrichment(
            "likely",
            pos="adjective",
            definition="having a good chance of happening or being something; probable or expected",
        )
        gb_note = likely_enr.get("grammar_box_note", "")
        self.assertNotEqual(gb_note.strip(), "**Grammar Point likely**")
        self.assertNotIn("likelyIn", gb_note)

    def test_hyphenated_pv_collision_and_cranberry_idiom_entries(self) -> None:
        sb_ent = LinguisticEngine.get_ldoce_entry("stand-by")
        self.assertIsNotNone(sb_ent)
        self.assertTrue(sb_ent.get("senses"), "Expected merged noun/adj senses for 'stand-by'")
        self.assertTrue(sb_ent.get("phrasal_verbs"), "Expected phrasal_verbs preserved for 'stand-by'")

        bo_ent = LinguisticEngine.get_ldoce_entry("burn-out")
        self.assertIsNotNone(bo_ent)
        self.assertTrue(bo_ent.get("senses"), "Expected merged noun senses for 'burn-out'")

        pv_cands = LinguisticEngine.build_top_k_expression_candidates(
            "stand by", "I will always stand by you.", expr_type="phrasal verb"
        )
        self.assertTrue(pv_cands)
        pv_defs = " ".join(str(c.get("definition") or "").lower() for c in pv_cands)
        self.assertTrue("help somebody" in pv_defs or "ready for action" in pv_defs, pv_cands)

        for w in ("accordance", "door-to-door"):
            ent = LinguisticEngine.get_ldoce_entry(w)
            self.assertIsNotNone(ent, w)
            senses = ent.get("senses") or []
            self.assertTrue(senses, f"Expected projected idiom senses for {w!r}")
            self.assertTrue(any(str(s.get("definition") or "").strip() for s in senses), senses)

    def test_oald_pattern_normalization_and_example_paren_unwrapping(self) -> None:
        # 1. User's join (A and B) (up) + Draw a line joining (up) all the crosses.
        proj_join_up = LinguisticEngine._project_dictionary_pattern_to_frame(
            "join (A and B) (up)", "join", "join", "verb"
        )
        self.assertEqual(proj_join_up, "... ____ [something] and [something] up")

        sf_join_up = LinguisticEngine.derive_cloze_slot_frame_from_example(
            "Draw a line joining (up) all the crosses.",
            "join",
            "join",
            "verb",
            best_pattern="join (A and B) (up)",
        )
        self.assertIsNotNone(sf_join_up)
        self.assertNotIn("(up)", sf_join_up)

        # 2. Representative OALD 10 notations across all 7 categories
        cases = [
            ("join", "verb", "join A to/onto B", "... ____ [something] to [something]"),
            ("accompany", "verb", "accompany somebody/something + adv./prep.", "... ____ [something/someone]"),
            ("allow", "verb", "allow somebody/something + adv.prep.", "... ____ [something/someone]"),
            ("hold", "verb", "hold somebody/something + adv./prep./adj.", "... ____ [something/someone]"),
            ("abbreviate", "verb", "(be) abbreviated (to something)", "... is ____ to [something]"),
            ("accept", "verb", "accept that…", "... ____ that"),
            ("acknowledge", "verb", "acknowledge something to be, have, etc. something", "... ____ [something] to [verb] [something]"),
            ("amused", "adjective", "amused to see, find, learn, etc.", "... ____ to [verb]"),
            ("account", "verb", "be accounted + noun", "... is ____ [noun]"),
            ("accrue", "verb", "accrue (to somebody) (from something)", "... ____ to [someone]"),
            ("absent", "adjective", "absent (from…)", "... ____ from [something]"),
            ("accord", "verb", "accord somebody/something sth", "... ____ [something/someone] [something]"),
            ("advise", "verb", "advise somebody what, which, whether, etc…", "... ____ [someone] [wh-clause]"),
        ]
        for w, pos, pat, expected in cases:
            got = LinguisticEngine._project_dictionary_pattern_to_frame(pat, w, w, pos)
            self.assertEqual(got, expected, f"Failed on {w} | {pat!r}")

    def test_slot_slicing_rejects_degenerate_adv_than_of_and_bare_to_inf(self) -> None:
        # 1. Adverb `online` before `than` must keep left verb `go` instead of `... ____ than`
        sf_online = LinguisticEngine.derive_cloze_slot_frame_from_example(
            "Many children would rather go online than watch television.",
            "online",
            "online",
            "adv",
        )
        self.assertEqual(sf_online, "... go ____")

        # 2. Temporal `then` before `because` must not slice as `... ____ because`
        sf_then = LinguisticEngine.derive_cloze_slot_frame_from_example(
            "Life was harder then because neither of us had a job.",
            "then",
            "then",
            "adv",
        )
        self.assertNotEqual(sf_then, "... ____ because")

        # 3. Genuine focusing adverb before `because` still keeps `... ____ because`
        sf_precisely = LinguisticEngine.derive_cloze_slot_frame_from_example(
            "She left precisely because she was tired.",
            "precisely",
            "precisely",
            "adv",
        )
        self.assertEqual(sf_precisely, "... ____ because")

        # 4. Noun `appetite` in `loss of appetite` keeps governing noun `loss`
        sf_appetite = LinguisticEngine.derive_cloze_slot_frame_from_example(
            "He suffered from headaches and loss of appetite.",
            "appetite",
            "appetite",
            "noun",
        )
        self.assertEqual(sf_appetite, "... loss of ____")

        # 5. Roundtrip gate blocks all three degenerate fragments
        ok_of, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... of ____", "appetite", "noun")
        ok_than, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... ____ than", "online", "adv")
        ok_to, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... ____ to learn", "teens", "noun")
        self.assertFalse(ok_of)
        self.assertFalse(ok_than)
        self.assertFalse(ok_to)

    def test_verb_frame_first_reconciles_sb_to_do_and_blocks_warn_urge(self) -> None:
        self.assertEqual(
            LinguisticEngine._reconcile_verb_anchor_with_frame("... ____ [someone] to axe", "him", "object"),
            ("to", "sb_to_do"),
        )
        self.assertEqual(
            LinguisticEngine._reconcile_verb_anchor_with_frame("... ____ to learn", "learn", "object"),
            ("to", "to_inf"),
        )
        self.assertEqual(
            LinguisticEngine._reconcile_verb_anchor_with_frame("... ____ the door", "door", "object"),
            ("door", "object"),
        )

        sk = LinguisticEngine.build_precomputed_target_skeletons(
            [
                {
                    "word": "warned",
                    "part_of_speech": "verb",
                    "quote": 'Maybe you\'ll just warn him, "Hey, obey the traffic rules!"',
                    "definition": "to strongly advise somebody to do or not to do something in order to avoid danger or punishment",
                }
            ],
            target_count=1,
        )[0]
        opts_low = [o.lower() for o in (sk.get("prescribed_options") or [])]
        self.assertNotIn("urged", opts_low)
        self.assertNotIn("urge", opts_low)

    def test_expression_allow_none_trigger_is_selective(self) -> None:
        from librarian.linguistics_core.extraction_expressions_extractor import (
            _should_use_none_arbitration,
        )

        # Lexicalized set phrases and non-spatial phrasal verbs must NOT get allow_none=True
        self.assertFalse(_should_use_none_arbitration("set phrase", "as long as", [{"definition": "only if"}]))
        self.assertFalse(_should_use_none_arbitration("set phrase", "on the basis of [sth]", [{"definition": "reason"}]))
        self.assertFalse(_should_use_none_arbitration("set phrase", "at ease", [{"definition": "relaxed"}]))
        self.assertFalse(_should_use_none_arbitration("phrasal verb", "get ahead", [{"definition": "make progress"}]))
        self.assertFalse(_should_use_none_arbitration("phrasal verb", "call upon [sth/sb]", [{"definition": "ask"}]))

        # Spatial PVs, passive set phrases, spatial PPs, and idioms keep allow_none=True
        self.assertTrue(_should_use_none_arbitration("phrasal verb", "turn around", [{"definition": "change direction"}]))
        self.assertTrue(_should_use_none_arbitration("set phrase", "be taken with [sth/sb]", [{"definition": "like"}]))
        self.assertTrue(_should_use_none_arbitration("set phrase", "on the surface", [{"definition": "apparently"}]))
        self.assertTrue(_should_use_none_arbitration("idiom", "break the ice", [{"definition": "start talking"}]))

    def test_quantifier_lot_in_a_lot_of_skipped_from_vocab(self) -> None:
        items = LinguisticEngine.extract_deterministic_vocabulary(
            "And now the shared bikes provide a lot of convenience.",
            target_count=5,
            enable_llm_disambiguation=False,
        )
        words = {str(it.get("word") or "").lower() for it in items}
        self.assertNotIn("lot", words)
