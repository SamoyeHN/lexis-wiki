import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from librarian.linguistics import LinguisticEngine


def test_vocab_mining_does_not_deinflect_noun_danger_to_dang():
    text = (
        "The Cutty Sark took the lead.\n\n"
        "There was a terrible storm and she was a danger to other ships in the area."
    )
    skels = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=20)
    words = {x["word"] for x in skels}
    assert "dang" not in words


def test_vocab_mining_excludes_hyphenated_numbers_and_about():
    text = (
        "A puma at large\n\n"
        "A wild puma had been spotted forty-five miles south of London, and there is nothing we can do about it."
    )
    skels = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=20)
    words = {x["word"] for x in skels}
    assert "forty-five" not in words
    assert "about" not in words


def test_vocab_mining_recalls_academic_derived_nouns_and_title_words():
    text = (
        "Finding fossil man\n\n"
        "Anthropologists wondered where the remote ancestors of the Polynesian peoples came from. "
        "Archaeologists have neither history nor legends to measure the effectiveness of ancient tools."
    )
    skels = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=25)
    words = {x["word"] for x in skels}
    assert "anthropologist" in words or "anthropologists" in words
    assert "archaeologist" in words or "archaeologists" in words
    assert "effectiveness" in words
    assert "fossil" in words

    title_verb_text = (
        "Thirteen equals one\n\n"
        "Our vicar is always raising money for the church clock which was damaged many years ago."
    )
    skels_v = LinguisticEngine.mine_vocabulary_skeletons(title_verb_text, target_count=20)
    assert "equal" in {x["word"] for x in skels_v}


def test_expression_mining_blocks_nsfw_locative_and_spurious_prep_matches():
    text = (
        "The great ship went down on her first voyage in icy waters.\n\n"
        "The captain realized to his horror that four compartments had been flooded.\n\n"
        "What on earth are you doing up here in the dark?\n\n"
        "The sailor woke up with a start when the ship set out from port.\n\n"
        "Stories were handed down from one generation to another, though some were reported missing from the archive."
    )
    exprs = LinguisticEngine.mine_expression_skeletons(text, target_count=15)
    phrases = {x["phrase"].lower() for x in exprs}
    for bad in ("go down on", "realize to", "do up", "wake with", "set from", "hand from", "miss from"):
        assert bad not in phrases


def test_expression_mining_blocks_literal_as_good_as_and_be_used_to_purpose():
    text = (
        "Thirteen is not as good as one, the vicar said with a smile.\n\n"
        "The fast sailing ship was used to carry tea from China to London."
    )
    exprs = LinguisticEngine.mine_expression_skeletons(text, target_count=15)
    phrases = {x["phrase"].lower() for x in exprs}
    assert "as good as" not in phrases
    assert "be used to" not in phrases


def test_expression_mining_recalls_at_large_and_ranks_idioms_above_a1_prep_phrases():
    text = (
        "A puma at large\n\n"
        "The puma was often observed at one place in the morning and at another place in the country.\n\n"
        "The clock used to strike the hours day and night and has been silent ever since.\n\n"
        "Armed with a torch, the vicar caught sight of a figure in the tower and woke with a start."
    )
    exprs = LinguisticEngine.mine_expression_skeletons(text, target_count=10)
    phrases = [x["phrase"].lower() for x in exprs]
    assert "at large" in phrases
    assert "day and night" in phrases
    assert "catch sight of" in phrases
    if "in the morning" in phrases and "day and night" in phrases:
        assert phrases.index("day and night") < phrases.index("in the morning")


def test_vocab_mining_preserves_modest_excludes_ordinals_and_surnames():
    text = (
        "In the nineteenth and twentieth centuries, Carver Mead was a pioneer in integrated circuits. "
        "Mead notes that modest goals and eightieth anniversaries still inspire researchers."
    )
    skels = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=20)
    words = {x["word"] for x in skels}
    assert "modest" in words
    assert "mod" not in words
    assert "nineteenth" not in words
    assert "eightieth" not in words
    assert "mead" not in words


def test_expression_mining_excludes_be_adj_and_be_adv_fragments():
    text = (
        "They believed their assumptions could be wrong, though the station was miles away along the valley.\n\n"
        "It is possible that we have taken our own path and have to offer a new solution."
    )
    exprs = LinguisticEngine.mine_expression_skeletons(text, target_count=15)
    phrases = {x["phrase"].lower() for x in exprs}
    for bad in ("be wrong", "be along", "it is possible", "have taken", "our own", "have to offer"):
        assert bad not in phrases


def test_expression_mining_demotes_a1_prep_and_connector_phrases_below_b2_c1():
    text = (
        "For example, many tools such as hammers are kept in the air at the same time.\n\n"
        "Scientists must depend upon precise instruments, and by means of careful observation their ideas live on.\n\n"
        "This situation clearly calls for patience."
    )
    exprs = LinguisticEngine.mine_expression_skeletons(text, target_count=5)
    phrases = [x["phrase"].lower() for x in exprs]
    assert "by means of" in phrases or "live on" in phrases or "call for" in phrases
    for low_val in ("for example", "such as", "in the air", "at the same time"):
        if low_val in phrases:
            for hi_val in ("by means of", "live on", "call for"):
                if hi_val in phrases:
                    assert phrases.index(hi_val) < phrases.index(low_val)


def test_vocab_mining_ranks_core3_c1_verbs_nouns_above_ungraded_derivatives():
    text = (
        "Though they may attain considerable accuracy, they fail to comprehend completeness.\n\n"
        "The solid shape displaces volume in the air, evoking a vague reminiscence.\n\n"
        "The old view was delightfully uncomplicated, yet he drew conclusions fearlessly and justly, "
        "which would later distort theoretical familiarity and generalize prejudice."
    )
    cands = LinguisticEngine.mine_vocabulary_skeletons(text, target_count=10, passage_cefr="C1")
    words = [c["word"].lower() for c in cands]
    for hi in ("attain", "displace", "reminiscence", "distort", "generalize", "theoretical", "familiarity"):
        assert hi in words
    for deriv in ("delightfully", "fearlessly", "justly", "completeness"):
        if deriv in words:
            assert words.index("attain") < words.index(deriv)
            assert words.index("displace") < words.index(deriv)
