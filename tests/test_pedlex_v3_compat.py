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

    def test_spelling_variants_and_verb_forms_wiring(self) -> None:
        # 1. Spelling variants distinguish spelling vs lexical pairs
        self.assertEqual(LinguisticEngine.get_uk_spelling("color"), "colour")
        self.assertEqual(LinguisticEngine.get_uk_spelling("favor"), "favour")
        self.assertEqual(LinguisticEngine.get_uk_spelling("analyze"), "analyse")
        self.assertIsNone(LinguisticEngine.get_uk_spelling("counter"))
        self.assertIsNone(LinguisticEngine.get_uk_spelling("custom"))

        # 2. Cleaned verb forms route misplaced -ing back to prespart
        comprise_vf = LinguisticEngine.get_pedlex_verb_forms("comprise")
        self.assertIsNotNone(comprise_vf)
        self.assertEqual(comprise_vf["prespart"], ["comprising"])
        self.assertNotIn("comprising", comprise_vf.get("past") or [])

        # 3. _inflect_verb & inflected_forms use OALD 10 pedlex_verb_forms (UK-first + US recognition)
        self.assertEqual(LinguisticEngine._inflect_verb("travel", "VBD"), "travelled")
        self.assertEqual(LinguisticEngine._inflect_verb("cancel", "VBG"), "cancelling")
        self.assertIn("traveled", LinguisticEngine.inflected_forms("travel", "verb"))
        self.assertIn("canceled", LinguisticEngine.inflected_forms("cancel", "verb"))

    def test_sense_topics_and_wiki_card_enrichment_wiring(self) -> None:
        # Track A: sense-level topics isolate bank (money vs geography)
        money_peers = set(
            LinguisticEngine.get_oxford_topic_peers(
                "bank", "noun", max_cefr="B2", limit=10, sense_topics=[{"slug": "money", "cefr": "A1"}]
            )
        )
        geo_peers = set(
            LinguisticEngine.get_oxford_topic_peers(
                "bank", "noun", max_cefr="B2", limit=10, sense_topics=[{"slug": "geography", "cefr": "B1"}]
            )
        )
        self.assertTrue(money_peers and geo_peers)
        self.assertFalse(money_peers & geo_peers, f"Overlap between money and geo: {money_peers & geo_peers}")

        # Track B: wordfinder is strictly sense-isolated; homophones & which_word populated cleanly
        enr_bank_fin = LinguisticEngine.get_vocab_card_enrichment(
            "bank", "noun", definition="an organization that provides various financial services"
        )
        self.assertIn("[[afford]]", enr_bank_fin["wordfinder"])
        self.assertIn("[[capital]]", enr_bank_fin["wordfinder"])

        enr_bank_geo = LinguisticEngine.get_vocab_card_enrichment(
            "bank", "noun", definition="the side of a river, canal, etc. and the land near it"
        )
        self.assertEqual(enr_bank_geo["wordfinder"], "")

        enr_break = LinguisticEngine.get_vocab_card_enrichment("break", "verb")
        self.assertEqual(enr_break["homophones"], "[[brake]]")

        enr_effect = LinguisticEngine.get_vocab_card_enrichment("effect", "noun")
        self.assertIn("affect / effect", enr_effect["which_word_note"])

    def test_oxford_thesaurus_1hop_bidirectional_antonym_rescue(self) -> None:
        _, ants_enormous = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms(
            "enormous", pos="a", definition="extremely large"
        )
        self.assertIn("small", ants_enormous)
        self.assertIn("tiny", ants_enormous)

        _, ants_pedestrian = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms(
            "pedestrian", pos="a", definition="without any imagination or excitement; dull"
        )
        self.assertIn("creative", ants_pedestrian)
        self.assertIn("imaginative", ants_pedestrian)

    def test_antonym_noise_cleanup_and_ly_adverb_bridge(self) -> None:
        _, ants_allow = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("allow", pos="v")
        self.assertIn("ban", ants_allow)
        self.assertNotIn("ban verb", ants_allow)

        _, ants_adv = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("advantage", pos="n")
        self.assertNotIn("weakness 1", ants_adv)

        _, ants_shortage = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("shortage", pos="n")
        self.assertNotIn("excess adj.", ants_shortage)

        _, ants_approve = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("approve", pos="v")
        self.assertNotIn("sth", ants_approve)
        self.assertNotIn("against sb", ants_approve)

        _, ants_rapidly = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("rapidly", pos="r")
        self.assertIn("slowly", ants_rapidly)

        _, ants_perm = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("permanently", pos="r")
        self.assertIn("temporarily", ants_perm)

        _, ants_grad = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("gradually", pos="r")
        self.assertIn("suddenly", ants_grad)

        _, ants_delib = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("deliberately", pos="r")
        self.assertIn("accidentally", ants_delib)
