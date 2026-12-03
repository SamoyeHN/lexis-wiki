import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from librarian.glossary_ledger import GlossaryLedger, _unit_sort_key
from librarian.linguistics import LinguisticEngine


def test_unit_sort_key_handles_unit_and_lesson_naturally():
    assert _unit_sort_key("3", "NCE_Book_3_Lesson_02") < _unit_sort_key("3", "NCE_Book_3_Lesson_10")
    assert _unit_sort_key("1", "Book_1_Unit_2_Passage_A") < _unit_sort_key("1", "Book_1_Unit_10_Passage_A")
    assert _unit_sort_key("1", "Book_1_Unit_1_Passage_A") < _unit_sort_key("1", "Book_1_Unit_1_Passage_B")


def test_classify_cross_book_role_detects_same_pos_sense_shift(tmp_path):
    b1 = GlossaryLedger("Test NCE", 1, project_root=tmp_path)
    b1.record_unit_extraction(
        "Test_Book_1_Lesson_01",
        [
            {
                "word": "strike",
                "part_of_speech": "verb",
                "definition": "to hit someone or something with your hand or a weapon",
                "example_usage": "The clock used to strike the hours.",
            },
            {
                "word": "observe",
                "part_of_speech": "verb",
                "definition": "to watch someone or something carefully",
                "example_usage": "The puma was observed in the morning.",
            },
        ],
    )

    b2 = GlossaryLedger("Test NCE", 2, project_root=tmp_path)
    shift_res = b2.classify_cross_book_role(
        "strike",
        "verb",
        definition="to refuse to work because of a disagreement over pay or conditions",
    )
    assert shift_res["acquisition_tier"] == "recycled_sense_shift"

    review_res = b2.classify_cross_book_role(
        "observe",
        "verb",
        definition="to watch something carefully in order to learn about it",
    )
    assert review_res["acquisition_tier"] == "recycled_spaced_review"


def test_get_prior_exposure_sets_respects_chronological_order(tmp_path):
    b1 = GlossaryLedger("Test NCE", 1, project_root=tmp_path)
    b1.record_unit_extraction(
        "NCE_Book_1_Lesson_01",
        [{"word": "pioneer", "part_of_speech": "noun", "definition": "early explorer"}],
    )

    b2 = GlossaryLedger("Test NCE", 2, project_root=tmp_path)
    b2.record_unit_extraction(
        "NCE_Book_2_Lesson_01",
        [
            {"word": "accumulate", "part_of_speech": "verb", "definition": "gather together"},
            {"word": "at large", "part_of_speech": "set phrase", "definition": "free"},
        ],
    )
    b2.record_unit_extraction(
        "NCE_Book_2_Lesson_03",
        [{"word": "future_word", "part_of_speech": "noun", "definition": "later unit"}],
    )

    prior = b2.get_prior_exposure_sets("NCE_Book_2_Lesson_02")
    assert "pioneer#noun" in prior["word_pos"]
    assert "accumulate#verb" in prior["word_pos"]
    assert "at large" in prior["expressions"]
    assert "future_word#noun" not in prior["word_pos"]


def test_vocab_mining_demotes_prior_repeats_and_enforces_stop_loss_floor():
    text = (
        "However, as the evidence began to accumulate, experts from the Zoo felt obliged to investigate, "
        "for the descriptions given by people who claimed to have seen the puma were extraordinarily similar. "
        "They live in a small church and wonder how to explain the local problem."
    )
    fresh = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=15, passage_cefr="B2")
    fresh_words = [x["word"] for x in fresh]
    assert "accumulate" in fresh_words
    assert "oblige" in fresh_words

    # With accumulate#verb and oblige#verb already taught, they drop in rank;
    # and elementary negative-score A1/A2 words ('live', 'explain', 'church') should not pad past 10.
    deduped = LinguisticEngine.mine_vocabulary_skeletons(
        text,
        target_count=20,
        passage_cefr="B2",
        prior_words={"accumulate", "oblige"},
        prior_word_pos={"accumulate#verb", "oblige#verb"},
    )
    deduped_words = [x["word"] for x in deduped]
    if "accumulate" in deduped_words and "investigate" in deduped_words:
        assert deduped_words.index("investigate") < deduped_words.index("accumulate")
    # Every item selected past the 10-item floor must have non-negative score
    for item in deduped[10:]:
        assert item["score"] >= 0.0


def test_expression_mining_demotes_prior_expressions():
    text = (
        "The crew decided to set out at dawn and carry out the rescue mission without delay."
    )
    fresh = LinguisticEngine.mine_expression_skeletons(text, target_count=1)
    assert len(fresh) == 1
    first_phrase = fresh[0]["phrase"].lower()

    demoted = LinguisticEngine.mine_expression_skeletons(
        text,
        target_count=1,
        prior_expressions={first_phrase},
    )
    assert len(demoted) == 1
    assert demoted[0]["phrase"].lower() != first_phrase
