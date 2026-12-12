"""Regression tests for Stage 1 symbolic frame-consistency veto and Stage 2 1-token idiom arbitration."""

from unittest.mock import patch

from librarian.linguistics import LinguisticEngine as LE
from librarian.linguistics_core.extraction_phrase_frame_veto import (
    has_determiner_sibling,
    vet_sense_unit_frame,
)


def _find_wt_span(sent: str, key: str):
    nlp = LE.get_spacy()
    doc = nlp(sent)
    wt = [t for t in doc if not t.is_punct and not t.is_space]
    low = [t.lower_ for t in wt]
    kt = key.split()
    for i in range(len(low) - len(kt) + 1):
        if all(
            low[i + j] == kt[j]
            or wt[i + j].lemma_.lower() == kt[j]
            or (kt[j] == "be" and wt[i + j].lemma_.lower() == "be")
            for j in range(len(kt))
        ):
            return wt, i
    return wt, None


def test_stage1_vetoes_known_misanchors_deterministically():
    assert LE._ensure_in_memory_phrase_index()
    by_key = LE._phrase_by_key_cache

    misanchors = [
        (
            "good sport",
            "Modern alpinists try to climb mountains by a route which will give them good sport.",
            "sport",
            3,
        ),
        (
            "as good as",
            "Thirteen is not as good as one, but it's better than nothing.",
            "good",
            23,
        ),
        (
            "be used to",
            "Ships like the Cutty Sark were used to carry tea from China and wool from Australia.",
            "used",
            0,
        ),
        (
            "for a change",
            "She's been campaigning for a change in the law to ban smoking and vaping.",
            "change",
            22,
        ),
        (
            "be made up",
            "The 10-foot tall dyno is made up of 53 bones and is very special.",
            "made",
            7,
        ),
    ]
    for key, sent, host, s_idx in misanchors:
        wt, start = _find_wt_span(sent, key)
        assert start is not None, f"Span {key!r} not found in {sent!r}"
        hard, _ = vet_sense_unit_frame(LE, key, wt, start, host, s_idx, by_key)
        assert hard, f"Expected Stage 1 hard veto for {key!r} in {sent!r}"


def test_stage1_preserves_valid_idioms_and_phrase_frames():
    assert LE._ensure_in_memory_phrase_index()
    by_key = LE._phrase_by_key_cache

    positives = [
        ("a good sport", "He is a good sport and never complains when he loses.", "sport", 4),
        ("for a change", "Let's eat out tonight for a change.", "change", 22),
        ("at a glance", "One can tell the difference almost at a glance.", "glance", 1),
        ("be used to", "She is used to working late at night.", "used", 0),
        ("as good as", "The project is as good as finished.", "good", 23),
    ]
    for key, sent, host, s_idx in positives:
        wt, start = _find_wt_span(sent, key)
        assert start is not None, f"Span {key!r} not found in {sent!r}"
        hard, _ = vet_sense_unit_frame(LE, key, wt, start, host, s_idx, by_key)
        assert not hard, f"Unexpected Stage 1 hard veto for {key!r} in {sent!r}: {hard}"


def test_end_to_end_mine_expression_skeletons_blocks_good_sport_and_upgrades_be_made_up_of():
    sent_sport = "Modern alpinists try to climb mountains by a route which will give them good sport."
    ex_sport = LE.mine_expression_skeletons(sent_sport, target_count=5)
    phrases_sport = {it["phrase"].lower() for it in ex_sport}
    assert "good sport" not in phrases_sport, phrases_sport

    sent_made = "The skeleton is made up of 53 bones."
    ex_made = LE.mine_expression_skeletons(sent_made, target_count=5)
    phrases_made = {it["phrase"].lower() for it in ex_made}
    assert "be made up of" in phrases_made, phrases_made
    assert "be made up" not in phrases_made, phrases_made


def test_stage2_1token_arbitration_resolves_isomorphic_literal_vs_idiom():
    assert LE._ensure_in_memory_phrase_index()
    by_key = LE._phrase_by_key_cache
    assert has_determiner_sibling("a good sport", by_key) is True
    assert has_determiner_sibling("good sport", by_key) is True

    text_literal = "Football is a good sport for kids."
    skels = LE.mine_expression_skeletons(text_literal, target_count=5)
    sport_cands = [c for c in skels if c["phrase"].lower() == "a good sport"]
    assert sport_cands and sport_cands[0].get("needs_idiom_arbitration") is True, sport_cands

    # Mock 1-token LLM picking the appended 'literal' option -> dropped
    def _pick_literal(_formula, _quote, cand_pool, **_kwargs):
        return len(cand_pool) - 1

    with patch.object(LE, "disambiguate_via_llm", side_effect=_pick_literal) as mock_arb:
        items_dropped = LE.extract_deterministic_expressions(
            text_literal, target_count=5, enable_llm_disambiguation=True
        )
        assert mock_arb.called
        _, _, pool_arg = mock_arb.call_args[0][:3]
        assert len(pool_arg) >= 2 and pool_arg[-1]["pos"] == "literal"
        assert not any(str(it.get("word") or "").lower() == "a good sport" for it in items_dropped)

    # Mock 1-token LLM returning 0 (idiomatic fixed sense) -> kept
    text_idiom = "He is a good sport and never complains."
    with patch.object(LE, "disambiguate_via_llm", return_value=0) as mock_arb_keep:
        items_kept = LE.extract_deterministic_expressions(
            text_idiom, target_count=5, enable_llm_disambiguation=True
        )
        assert mock_arb_keep.called
        assert any(str(it.get("word") or "").lower() == "a good sport" for it in items_kept)


def test_expression_wsd_and_have_got_to_regressions():
    """Verify take part in, the world over, and have got to + V regressions."""
    defn_tpi, _, _ = LE.expression_definition_evidence(
        "take part in",
        "collocation",
        "By the time he is grown and able to take part in its activities, its habits are his habits.",
    )
    assert "involved in an activity" in defn_tpi.lower(), defn_tpi
    assert "to move or go with" not in defn_tpi.lower(), defn_tpi

    defn_two, _, _ = LE.expression_definition_evidence(
        "the world over",
        "collocation",
        "Traditional custom, taken the world over, is a mass of detailed behaviour.",
    )
    assert defn_two.lower().startswith("in all parts of "), defn_two

    skels_two = LE.mine_expression_skeletons(
        "Traditional custom, taken the world over, is a mass of detailed behaviour.",
        target_count=5,
    )
    for sk in skels_two:
        if sk["phrase"].lower() == "the world over":
            assert sk["pattern_formula"].lower() == "the world over", sk

    skels_modal = LE.mine_expression_skeletons(
        "It is no use doing what you like; you have got to like what you do.",
        target_count=5,
    )
    assert all(sk["phrase"].lower() != "get to like" for sk in skels_modal), skels_modal

    skels_idiom = LE.mine_expression_skeletons(
        "After a while, I got to like him.",
        target_count=5,
    )
    assert any(sk["phrase"].lower() == "get to like" for sk in skels_idiom), skels_idiom


def test_vocab_card_collocations_block_cross_sense_and_ed_adj_leakage():
    """Tier D cross_collocations must enforce sense_indices, align_status, and verb-vs-ed_adj POS guards."""
    acc = LE.get_vocab_card_enrichment(
        "accommodation",
        pos="noun",
        definition="an agreement between people or groups who have different views or opinions, that satisfies everyone",
        quote="The life history of the individual is first and foremost an accommodation to the patterns and standards traditionally handed down in his community.",
    )
    acc_col = str(acc.get("collocations") or "").lower()
    for bad in ("temporary accommodation", "self-catering", "sheltered", "hotel"):
        assert bad not in acc_col, acc_col

    sub = LE.get_vocab_card_enrichment(
        "subdue",
        pos="verb",
        definition="to defeat or control a person or group, especially using force",
        quote="But even the mosquito has been subdued by attention to drainage and by chemical sprays.",
    )
    sub_col = str(sub.get("collocations") or "").lower()
    assert "lighting" not in sub_col, sub_col
    assert "subdued/dim" not in sub_col, sub_col


def test_light_verb_collocation_stress_regressions():
    """Light-verb + [art] + noun + prep collocations must lock to the content noun sense, not idioms or light verbs."""
    d_harm, _, _ = LE.expression_definition_evidence(
        "do harm to", "collocation", "Excessive noise can do harm to marine wildlife.", enable_llm_disambiguation=False
    )
    assert any(k in d_harm.lower() for k in ("damage", "injury", "harm")), d_harm
    assert "used to suggest" not in d_harm.lower(), d_harm

    d_dmg, _, _ = LE.expression_definition_evidence(
        "do damage to", "collocation", "The frost did severe damage to the young crops.", enable_llm_disambiguation=False
    )
    assert any(k in d_dmg.lower() for k in ("harm", "bad effect")), d_dmg
    assert "particular effect" not in d_dmg.lower(), d_dmg

    d_pres, _, _ = LE.expression_definition_evidence(
        "put pressure on", "collocation", "Rising costs put pressure on small local businesses.", enable_llm_disambiguation=False
    )
    assert any(k in d_pres.lower() for k in ("persuade", "anxiety", "force")), d_pres
    assert "to do something that affects" not in d_pres.lower(), d_pres

    d_imp, _, _ = LE.expression_definition_evidence(
        "have an impact on", "collocation", "Sleep deprivation can have an impact on memory.", enable_llm_disambiguation=False
    )
    assert any(k in d_imp.lower() for k in ("effect", "influence")), d_imp


def test_homograph_joint_pos_and_sense_llm_arbitration():
    """Uninflected multi-POS homographs must include cross-POS candidates and allow 1-token LLM to correct mistagged POS."""
    def _pick_adj(_w, _sent, pool, **_kwargs):
        if _w == "minute":
            assert _kwargs.get("target_pos") is None
            poses = {LE._pos_code(c.get("pos")) for c in pool}
            assert {"n", "adj"} <= poses, poses
            for i, c in enumerate(pool):
                if LE._pos_code(c.get("pos")) == "adj":
                    return i
        return 0

    with patch.object(LE, "disambiguate_via_llm", side_effect=_pick_adj):
        items_min = LE.extract_deterministic_vocabulary(
            "The microscope revealed minute cracks across the metal surface.",
            syllabus_vocab=["minute"],
            target_count=5,
            enable_llm_disambiguation=True,
        )
    min_item = next((it for it in items_min if it["word"] == "minute"), None)
    assert min_item is not None, items_min
    assert min_item["part_of_speech"] == "adjective", min_item
    assert "extremely small" in min_item["definition"].lower(), min_item

    def _pick_noun(_w, _sent, pool, **_kwargs):
        if _w == "refuse":
            assert _kwargs.get("target_pos") is None
            poses = {LE._pos_code(c.get("pos")) for c in pool}
            assert {"v", "n"} <= poses, poses
            for i, c in enumerate(pool):
                if LE._pos_code(c.get("pos")) == "n":
                    return i
        return 0

    with patch.object(LE, "disambiguate_via_llm", side_effect=_pick_noun):
        items_ref = LE.extract_deterministic_vocabulary(
            "Municipal trucks collect household refuse every Tuesday morning.",
            target_count=10,
            enable_llm_disambiguation=True,
        )
    ref_item = next((it for it in items_ref if it["word"] == "refuse"), None)
    assert ref_item is not None, items_ref
    assert ref_item["part_of_speech"] == "noun", ref_item
    assert "waste" in ref_item["definition"].lower(), ref_item


def test_cross_genre_pat_on_the_back_date_back_and_hyphen_cefr_gates():
    """Verify idiom units outrank literal headword senses, A2 hyphenated distractors block technical terms, and prep-sibling exprs dedup."""
    cands = LE.build_top_k_expression_candidates(
        "a pat on the back",
        "When someone does something nice for you, give them a pat on the back.",
        expr_type="set phrase",
        k=4,
    )
    assert cands and "praise" in cands[0]["definition"].lower(), cands[0]

    dists = LE.generate_vocab_distractors(
        "thank-you",
        pos="noun",
        definition="an expression of thanks",
        quote="Write a thank-you note after the dinner.",
        passage_level="A2",
    )
    assert "class-action" not in dists and "man-year" not in dists, dists

    exprs = LE.extract_deterministic_expressions(
        "These ancient carvings date back to 196 BC. Other relics also date back centuries.",
        target_count=5,
        enable_llm_disambiguation=False,
    )
    date_back_hits = [e["word"] for e in exprs if "date back" in e["word"].lower()]
    assert len(date_back_hits) <= 1, date_back_hits

    d_imp_part, ex_imp_part, _ = LE.expression_definition_evidence(
        "play an important part in",
        "collocation",
        "Custom plays an important part in shaping human behaviour.",
        enable_llm_disambiguation=False,
    )
    assert "involved in it" in d_imp_part.lower(), d_imp_part
    assert ex_imp_part == "Pictures play an important part in publishing.", ex_imp_part

    d_big_part, ex_big_part, _ = LE.expression_definition_evidence(
        "play a big part in",
        "collocation",
        "Custom plays a big part in shaping human behaviour.",
        enable_llm_disambiguation=False,
    )
    assert "involved in it" in d_big_part.lower(), d_big_part
    assert ex_big_part, ex_big_part
