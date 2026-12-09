"""Unit tests for single-construct SEMANTIC_ANTONYM batched LLM distractor reranking."""

from unittest.mock import MagicMock, patch

from librarian.linguistics import LinguisticEngine as LE


def test_rerank_semantic_distractors_updates_options_and_syncs_article():
    md_grave = """## [[grave]] adj B1
- **Definition**: grave problems, situations, or worries are very great or bad
- **Quoted Sentence**: A grave situation developed quickly.
- **Example Usage**: A grave situation developed quickly.
"""
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        # Pick 3 valid candidates from grave's pure-semantic pool, including vowel-initial 'upset'
        mock_inst.chat.return_value = {
            "items": [{"id": 1, "picked": ["trivial", "painful", "upset"]}]
        }
        mock_llm_cls.return_value = mock_inst

        skels = LE.build_precomputed_target_skeletons(
            md_grave,
            target_count=1,
            multi_word_ratio=0.0,
            passage_level="B1",
            enable_llm_rerank=True,
        )
        assert len(skels) == 1
        opts = {o.lower() for o in skels[0]["prescribed_options"]}
        assert opts == {"grave", "trivial", "painful", "upset"}, opts

    # Also verify Lock 3: 'a ____' upgrades to 'a(n) ____' when rerank introduces a vowel-initial option
    sk_sync = [
        {
            "target_word": "grave",
            "base_headword": "grave",
            "part_of_speech": "adj",
            "definition": "grave problems, situations, or worries are very great or bad",
            "cloze_slot_frame": "... a ____ situation",
            "prescribed_options": ["grave", "trivial", "painful", "cheerful"],
        }
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "items": [{"id": 1, "picked": ["trivial", "safe", "intense"]}]
        }
        mock_llm_cls.return_value = mock_inst
        cnt = LE._rerank_semantic_distractors_via_llm(
            sk_sync, passage_level="B1", enable_llm_rerank=True
        )
        assert cnt == 1
        assert "a(n) ____" in sk_sync[0]["cloze_slot_frame"]


def test_rerank_rejects_hallucinated_out_of_pool_word():
    md_grave = """## [[grave]] adj B1
- **Definition**: grave problems, situations, or worries are very great or bad
- **Quoted Sentence**: The patient was in grave danger.
- **Example Usage**: A grave situation developed quickly.
"""
    baseline = LE.build_precomputed_target_skeletons(
        md_grave, target_count=1, multi_word_ratio=0.0, passage_level="B1", enable_llm_rerank=False
    )
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "items": [{"id": 1, "picked": ["trivial", "safe", "unicorn_hallucinated"]}]
        }
        mock_llm_cls.return_value = mock_inst

        skels = LE.build_precomputed_target_skeletons(
            md_grave, target_count=1, multi_word_ratio=0.0, passage_level="B1", enable_llm_rerank=True
        )
        assert sorted(skels[0]["prescribed_options"]) == sorted(baseline[0]["prescribed_options"])


def test_rerank_skips_protected_grammar_fixed_skeletons():
    protected_skels = [
        {
            "target_word": "equipment",
            "part_of_speech": "noun",
            "distractor_mechanisms": {
                "tool": "countability_contrast_countable",
                "jewellery": "coordinate",
                "luggage": "coordinate",
            },
            "prescribed_options": ["equipment", "tool", "jewellery", "luggage"],
        },
        {
            "target_word": "virtually",
            "part_of_speech": "adv",
            "anchor_type": "modifies_adj",
            "distractor_mechanisms": {"extremely": "gradability"},
            "prescribed_options": ["virtually", "extremely", "highly", "fairly"],
        },
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_llm_cls.return_value = mock_inst
        cnt = LE._rerank_semantic_distractors_via_llm(
            protected_skels, passage_level="B1", enable_llm_rerank=True
        )
        assert cnt == 0
        assert mock_inst.chat.call_count == 0


def test_rerank_offline_exception_falls_back_cleanly():
    md_grave = """## [[grave]] adj B1
- **Definition**: grave problems, situations, or worries are very great or bad
- **Quoted Sentence**: The patient was in grave danger.
- **Example Usage**: A grave situation developed quickly.
"""
    baseline = LE.build_precomputed_target_skeletons(
        md_grave, target_count=1, multi_word_ratio=0.0, passage_level="B1", enable_llm_rerank=False
    )
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.side_effect = RuntimeError("Connection refused")
        mock_llm_cls.return_value = mock_inst

        skels = LE.build_precomputed_target_skeletons(
            md_grave, target_count=1, multi_word_ratio=0.0, passage_level="B1", enable_llm_rerank=True
        )
        assert sorted(skels[0]["prescribed_options"]) == sorted(baseline[0]["prescribed_options"])


def test_rerank_anti_recycling_lock_replaces_third_duplicate():
    skels = [
        {
            "target_word": "w1",
            "part_of_speech": "adj",
            "anchor_type": "quantifier",
            "prescribed_options": ["w1", "safe", "d1", "d2"],
        },
        {
            "target_word": "w2",
            "part_of_speech": "adj",
            "anchor_type": "quantifier",
            "prescribed_options": ["w2", "safe", "d3", "d4"],
        },
        {
            "target_word": "grave",
            "base_headword": "grave",
            "part_of_speech": "adj",
            "definition": "grave problems, situations, or worries are very great or bad",
            "cloze_slot_frame": "... a ____ situation",
            "prescribed_options": ["grave", "trivial", "direct", "bad"],
        },
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        # 'safe' is already used twice (w1, w2); anti-recycling lock must replace it for item 3
        mock_inst.chat.return_value = {
            "items": [{"id": 1, "picked": ["trivial", "safe", "intense"]}]
        }
        mock_llm_cls.return_value = mock_inst
        count = LE._rerank_semantic_distractors_via_llm(
            skels, passage_level="B1", enable_llm_rerank=True
        )
        assert count == 1
        opts_low = [o.lower() for o in skels[2]["prescribed_options"]]
        assert "safe" not in opts_low, opts_low
        assert "trivial" in opts_low and "intense" in opts_low
