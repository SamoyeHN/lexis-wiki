"""Regression tests for PedLex five-source example selection hygiene and sense isolation."""

from librarian.linguistics import LinguisticEngine as LE


def _select(word, pos, definition, quote, lock=True, **kw):
    entry = LE.get_ldoce_entry(word)
    idx, sense = None, None
    if entry and lock:
        idx = LE._lock_sense(entry, definition=definition, quote=quote, target_pos=pos)
        if idx is not None:
            sense = entry["senses"][idx]
    return LE.select_optimal_five_source_example(
        word, word, pos, entry, sense, idx, definition=definition, quote=quote, **kw
    )


def test_dirty_example_gate_spares_mc_names():
    assert LE._is_dirty_example("votes to make a difference in the DornanSanchez contest.")
    assert not LE._is_dirty_example("That, says McKinsey, is because they spend money where it is needed.")
    assert not LE._is_dirty_example("He met MacDonald and DeVito at the station.")
    assert LE._is_dirty_example("Male speaker so what did you do then")


def test_unlocked_polysemous_word_never_harvests_cross_sense_examples():
    ex, _pat, tier = _select(
        "bank", "noun", "an organization that keeps money",
        "I need to go to the bank to get some money.", lock=False,
    )
    assert ex is None
    assert tier == "none"


def test_locked_polysemous_word_keeps_locked_sense_example():
    ex, _pat, _tier = _select(
        "bank", "noun", "an organization that keeps money",
        "I need to go to the bank to get some money.",
    )
    assert ex and "river" not in ex.lower() and "steep" not in ex.lower()


def test_scavenged_examples_are_labelled_as_fallback_not_curated_sense():
    # Pass an empty-example sense explicitly to verify fallback tier labelling under OALD 10.
    entry = {"word": "punctuality", "senses": [{"pos": "noun", "definition": "the quality of arriving on time", "examples": []}]}
    _ex, _pat, tier = LE.select_optimal_five_source_example(
        "punctuality", "punctuality", "noun", entry, entry["senses"][0], 0,
        definition="the quality of arriving on time",
        quote="Punctuality is important in Germany.",
    )
    assert tier in ("corpus_fallback", "oxford_thesaurus_fallback", "wordnet_fallback", "none")


def test_passage_quote_near_duplicate_is_rejected():
    entry = LE.get_ldoce_entry("reluctant")
    idx = LE._lock_sense(entry, definition="slow and unwilling", target_pos="adj")
    sense = entry["senses"][idx]
    native = str((sense.get("examples") or [""])[0])
    quote = native.rstrip(".!?").upper()
    ex, _pat, _tier = LE.select_optimal_five_source_example(
        "reluctant", "reluctant", "adj", entry, sense, idx,
        definition="slow and unwilling", quote=quote,
    )
    assert (ex or "").strip().lower().rstrip(".!?") != native.strip().lower().rstrip(".!?")


def test_mwu_phrase_row_skips_glued_name_example():
    _defn, ex, _src = LE.expression_definition_evidence(
        "make a difference", "collocation",
        context_sentence="Small daily habits can make a difference to your health.",
    )
    assert ex and "DornanSanchez" not in ex
