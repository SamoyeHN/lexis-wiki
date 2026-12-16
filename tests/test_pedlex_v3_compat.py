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
