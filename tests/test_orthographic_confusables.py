"""Unit and regression tests for deterministic orthographic/morphological confusables and fallback ontology guards."""

from librarian.linguistics import LinguisticEngine


def test_get_orthographic_confusables_freedom_filters_concrete_freezer():
    confs = LinguisticEngine.get_orthographic_confusables("freedom", pos="noun", limit=8)
    assert confs
    assert "wisdom" in confs or "kingdom" in confs
    assert "freezer" not in confs
    assert "gas" not in confs


def test_get_orthographic_confusables_preserve_attention_silent():
    preserve_c = LinguisticEngine.get_orthographic_confusables("preserve", pos="verb", limit=8)
    assert any(w in preserve_c for w in ("reserve", "deserve", "observe"))

    attention_c = LinguisticEngine.get_orthographic_confusables("attention", pos="noun", limit=8)
    assert any(w in attention_c for w in ("intention", "invention"))

    silent_c = LinguisticEngine.get_orthographic_confusables("silent", pos="adjective", limit=8)
    assert any(w in silent_c for w in ("violent", "fluent", "simple"))


def test_corpus_fallback_blocks_concrete_gas_and_adj_raw_for_abstract_noun():
    fb = LinguisticEngine.get_corpus_fallback_candidates("freedom", pos="noun", target_count=10, passage_level="A2")
    assert fb
    assert "gas" not in fb
    assert "raw" not in fb


def test_concrete_leakage_and_adjunct_prep_double_key_guards():
    assert LinguisticEngine._is_primarily_adj_or_verb("ruin") is False
    assert LinguisticEngine._is_primarily_adj_or_verb("crash") is False
    assert LinguisticEngine._is_primarily_adj_or_verb("raw") is True
    assert LinguisticEngine.is_noun_ontology_compatible("freedom", "gas") is False
    has_clash, _ = LinguisticEngine.evaluate_syntactic_slot_clash(
        "unparalleled",
        "extraordinary",
        anchor="during",
        anchor_type="prep",
        pos="adj",
        quote="Her performance was unparalleled during the tournament.",
    )
    assert has_clash is False
    dists = LinguisticEngine.generate_vocab_distractors(
        "freedom",
        pos="noun",
        context_anchor="of",
        anchor_type="prep",
        definition="the right or ability to choose whatever you want to do or have",
        quote="the freedom of working when they prefer",
        passage_level="A2",
    )
    assert len(dists) == 3
    assert "gas" not in dists
    assert "hurry" not in dists


def test_generate_vocab_distractors_open_slot_antonym_and_confusables():
    cases = [
        (
            "freedom", "noun", "total", "adj_noun",
            "the right to do what you want without being controlled or restricted by anyone",
            "Riding a motorbike gives me a feeling of total freedom.",
            "A2",
        ),
        (
            "preserve", "verb", "tradition", "verb_obj",
            "to save something or someone from being harmed or destroyed",
            "Local groups are working hard to preserve the old traditions.",
            "B2",
        ),
        (
            "attention", "noun", "pay", "verb_obj",
            "special care or interest that you give to someone or something",
            "You should pay more attention to your spelling.",
            "A2",
        ),
        (
            "silent", "adjective", "room", "adj_noun",
            "not speaking or making any noise",
            "The whole room went silent when the teacher walked in.",
            "B1",
        ),
        (
            "simple", "adjective", "life", "adj_noun",
            "not difficult or complicated to do or understand",
            "They live a simple life in a quiet village.",
            "A2",
        ),
    ]
    for word, pos, anchor, a_type, defn, quote, lvl in cases:
        dists = LinguisticEngine.generate_vocab_distractors(
            word,
            pos=pos,
            context_anchor=anchor,
            anchor_type=a_type,
            definition=defn,
            quote=quote,
            passage_level=lvl,
        )
        assert len(dists) == 3, f"Expected 3 distractors for {word}, got {dists}"
        assert word not in dists
        for d in dists:
            assert LinguisticEngine.is_cefr_compliant_distractor(d, word, passage_level=lvl)
            assert not LinguisticEngine.double_key_collision(
                word, d, anchor=anchor, anchor_type=a_type, pos=pos, quote=quote
            )[0]


def test_freedom_definitional_genus_blocks_ability_and_frame_retains_pobj():
    # 1. Definitional genus gate blocks 'ability' as near-synonym double key for 'freedom'
    assert LinguisticEngine.double_key_collision("freedom", "ability", anchor="of", anchor_type="prep", pos="noun")[0] is True

    # 2. Frame slicing retains prepositional object and does not insert bogus 'the' before comparative 'more'
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="Patients should have more freedom of choice.",
        final_target="freedom",
        base_word="freedom",
        canonical_pos="noun",
        anchor="of",
        anchor_type="prep",
    )
    assert frame in ("... have more ____ of choice", "... have ____ of choice")

    # 3. facility_place ontology gate blocks 'kingdom' from non-place abstract noun 'freedom'
    assert LinguisticEngine.is_noun_ontology_compatible("freedom", "kingdom") is False

    # 4. End-to-end distractor generation for freedom excludes ability and kingdom
    dists = LinguisticEngine.generate_vocab_distractors(
        target_word="freedom",
        pos="noun",
        context_anchor="of",
        anchor_type="prep",
        definition="the right or ability to choose whatever you want to do or have",
        quote="However, the new ways of communication could give them freedom and chance to make smart choices.",
    )
    assert "ability" not in dists
    assert "kingdom" not in dists
    assert "freedom" not in dists
    assert len(dists) == 3


def test_orthographic_confusables_reject_noisy_suffix_and_length_mismatches():
    """Tight similarity & length-diff bounds must block noisy hits like refreshment/solar/graded/money."""
    assert "refreshment" not in LinguisticEngine.get_orthographic_confusables("equipment", pos="noun", limit=8)
    assert "solar" not in LinguisticEngine.get_orthographic_confusables("solitary", pos="adj", limit=8)
    grave_confs = LinguisticEngine.get_orthographic_confusables("grave", pos="adj", limit=8)
    assert "graceful" not in grave_confs
    assert "money" not in LinguisticEngine.get_orthographic_confusables("tone", pos="noun", limit=8)

    grave_dists, grave_meta = LinguisticEngine.generate_vocab_distractors(
        "grave",
        pos="adj",
        definition="grave problems, situations, or worries are very great or bad",
        passage_level="B1",
        return_metadata=True,
    )
    assert "graded" not in grave_dists and "graceful" not in grave_dists
    assert sum(1 for v in grave_meta.values() if v == "orthographic_confusable") <= 1

    eq_dists, eq_meta = LinguisticEngine.generate_vocab_distractors(
        "equipment",
        pos="noun",
        definition="the tools, machines, clothes etc that you need to do a particular job or activity",
        passage_level="B1",
        return_metadata=True,
    )
    assert "refreshment" not in eq_dists
    assert sum(1 for v in eq_meta.values() if v == "orthographic_confusable") <= 1


def test_principle_blocks_person_paronym_and_academic_discipline_crossover():
    assert LinguisticEngine.is_noun_ontology_compatible("principle", "princess") is False
    assert LinguisticEngine.is_noun_ontology_compatible("principle", "geology") is False
    assert LinguisticEngine.is_noun_ontology_compatible("physics", "geology") is True

    dists = LinguisticEngine.generate_vocab_distractors(
        "principle",
        pos="noun",
        context_anchor="physics",
        definition="a rule which explains the way something such as a machine works, or which explains a natural force in the universe",
        passage_level="B2",
    )
    assert len(dists) == 3
    assert "princess" not in dists
    assert "geology" not in dists
    assert "printout" not in dists


def test_abstract_and_physical_artifact_nouns_isolated():
    assert LinguisticEngine.is_noun_ontology_compatible("principle", "printout") is False
    assert LinguisticEngine.is_noun_ontology_compatible("principle", "hammer") is False
    assert LinguisticEngine.is_noun_ontology_compatible("hammer", "principle") is False
    assert LinguisticEngine.is_noun_ontology_compatible("principle", "hypothesis") is True
    assert LinguisticEngine.is_noun_ontology_compatible("principle", "trial") is True
