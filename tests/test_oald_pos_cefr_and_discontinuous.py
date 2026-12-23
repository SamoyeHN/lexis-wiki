import sys
from pathlib import Path

import pytest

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


def test_trivial_words_exempt_advanced_oald_pos_senses():
    """Words in TRIVIAL_WORDS (e.g. house, air) must not be dropped when used in B2/C1/C2 OALD POS senses."""
    sk_house = LinguisticEngine.mine_vocabulary_skeletons(
        "The museum will house the rare manuscripts in a climate-controlled vault.",
        target_count=10,
        passage_cefr="B2",
    )
    assert "house" in {x["word"] for x in sk_house}, sk_house

    sk_air = LinguisticEngine.mine_vocabulary_skeletons(
        "The committee decided to air their concerns publicly during the hearing.",
        target_count=10,
        passage_cefr="B2",
    )
    assert "air" in {x["word"] for x in sk_air}, sk_air

    sk_basic = LinguisticEngine.mine_vocabulary_skeletons(
        "The house had fresh air every morning.",
        target_count=10,
        passage_cefr="B2",
    )
    basic_words = {x["word"] for x in sk_basic}
    assert "house" not in basic_words and "air" not in basic_words, sk_basic


def test_oald_reverse_cefr_guard_and_book1_u3_a2():
    """OALD A1/A2/B1 lemmas must not be falsely inflated to B2 by cefrpy or homograph -s nouns."""
    analyzer = LinguisticEngine.get_cefr_analyzer()
    _, energy_sc = LinguisticEngine._fast_cefr_lemma_and_score("energy", analyzer)
    _, means_sc = LinguisticEngine._fast_cefr_lemma_and_score("means", analyzer)
    assert energy_sc is not None and energy_sc <= 2.0
    assert means_sc is not None and means_sc <= 2.5

    passage = (
        "In the past, flying carpets and wind-fire wheels only appeared in myths or people's dreams. "
        "Nowadays, many travel tools better than them have become reality. Large passenger planes fly over our heads. "
        "Within one day, they can carry people to nearly any corner of the earth. So, if you send your selfies "
        "in five different countries in three days, don't expect anyone to feel surprised.\n\n"
        "Similarly, if a friend sends you a photo of himself riding on a single wheel self-balance car, "
        "you won't find it too cool. Maybe you'll just warn him, \"Hey, obey the traffic rules!\" "
        "That's why nowadays \"being on wheels\" no longer just means \"riding a car.\" "
        "In cities all over the world, new transportation tools give a unique view: for example, "
        "the shared bicycles, both convenient and energy-saving. Of course, you may say, "
        "\"Is that new? Shared electric scooters are common now!\" Yes, even skateboards that only appeared "
        "in playgrounds seem to have become a travel tool for some college students. Sometimes they turn around "
        "like a lone ranger in crowds. And often, they may have a big fall when they are most proud of their skills.\n\n"
        "Yes, these new generation tools have pros and cons. But they are the results of human efforts to realize "
        "their dreams. As long as good rules could regulate the production and use of them, we can enjoy more "
        "interesting ways of transportation. So, why not?\n\n"
        "## Syllabus Vocabulary\ncarpet\nwheel\nappear\n"
    )
    assert LinguisticEngine.calculate_text_cefr(passage) == "A2"


def test_calculate_text_cefr_uses_pos_specific_oald_cefr():
    """Same words in C1/C2/B2 POS senses must rate higher than A1/A2 POS senses."""
    order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
    easy_passage = (
        "In spring, the boy sits at a clean table in the quiet corner of the room. "
        "He drinks fresh water and eats a warm meal after school. "
        "His mother calls him from the kitchen and asks what the new words mean. "
        "They talk about spring flowers, a wooden table, and a sunny corner near the door. "
        "Every child understands what simple stories mean and enjoys reading them each day."
    )
    hard_passage = (
        "The board decided to table the controversial bill while rivals tried to corner the market. "
        "Several sudden disputes continued to spring from a mean spirit inside the old group. "
        "Later, critics chose to table another plan and corner the firm with harsh claims. "
        "Such mean tactics often spring from fear and rarely help leaders solve real problems. "
        "Observers warned that leaders must not table urgent talks or corner weak partners."
    )
    easy_lvl = LinguisticEngine.calculate_text_cefr(easy_passage)
    hard_lvl = LinguisticEngine.calculate_text_cefr(hard_passage)
    assert order[hard_lvl] > order[easy_lvl], (easy_lvl, hard_lvl)


def test_oald_ssot_word_cefr_prevents_cefrpy_downgrades():
    """POS-aware `get_word_pos_cefr` (used by LexicalDistractorProposer) returns OALD 10 C1 grades."""
    for word, pos in (
        ("excess", "adjective"),
        ("availability", "noun"),
        ("escalate", "verb"),
        ("unparalleled", "adjective"),
        ("detrimental", "adjective"),
        ("devastating", "adjective"),
        ("interlink", "verb"),
    ):
        assert LinguisticEngine.get_word_pos_cefr(word, pos) == "C1", (word, pos)
    assert LinguisticEngine.get_word_pos_cefr("infrastructure", "noun") == "B2"  # official OALD 10 fkcefr="b2"
    assert LinguisticEngine.get_word_cefr("unparalleled") == "C1"
    assert LinguisticEngine.get_word_cefr("detrimental") == "C1"
    assert LinguisticEngine.get_word_cefr("happy") == "A1"
    assert LinguisticEngine.get_word_cefr("book") == "A1"
    assert LinguisticEngine.get_word_cefr("water") == "A1"
    assert LinguisticEngine.get_word_cefr("evidence") == "A2"
