import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from librarian.linguistics import LinguisticEngine


def test_oald_pos_cefr_lookup():
    assert LinguisticEngine.get_word_pos_cefr("spring", "verb") == "B2"
    assert LinguisticEngine.get_word_pos_cefr("spring", "noun") == "A1"
    assert LinguisticEngine.get_word_pos_cefr("table", "verb") == "C2"
    assert LinguisticEngine.get_word_pos_cefr("table", "noun") == "A1"
    assert LinguisticEngine.get_word_pos_cefr("corner", "verb") == "C1"
    assert LinguisticEngine.get_word_pos_cefr("corner", "noun") == "A2"


def test_vocab_mining_recalls_secondary_pos_conversions():
    text = (
        "Experts confirmed that a wild puma will not attack a human being unless it is cornered.\n\n"
        "The committee decided to table the controversial proposal until the next session, "
        "while new challenges continue to spring from rapid automation."
    )
    skels = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=20, passage_cefr="B1")
    words = {x["word"] for x in skels}
    assert "corner" in words
    assert "table" in words
    assert "spring" in words


def test_expression_mining_recalls_discontinuous_collocations():
    text = (
        "When reports came into London Zoo that a wild puma had been spotted, they were not taken seriously.\n\n"
        "We must keep this critical safety rule in mind at all times.\n\n"
        "His reckless decision put the entire expedition at risk, though the inquiry brought the facts to light."
    )
    exprs = LinguisticEngine.mine_expression_skeletons(text, target_count=12)
    phrases = {x["phrase"].lower() for x in exprs}
    assert "take seriously" in phrases
    assert "keep in mind" in phrases
    assert "put at risk" in phrases
    assert "bring to light" in phrases
