from pathlib import Path
import pytest

from librarian.linguistics import LinguisticEngine


def test_bbi_valency_lookup_and_disabled_fallback(monkeypatch):
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_valency_cache.clear()

    sug = LinguisticEngine.get_bbi_valency("suggest", "verb")
    assert sug is not None
    for code in ("B", "G", "K", "L", "L_subj", "Q"):
        assert code in sug["verb_codes"]

    av = LinguisticEngine.get_bbi_valency("avoid", "verb")
    assert av is not None
    assert "G" in av["verb_codes"]

    ins = LinguisticEngine.get_bbi_valency("insist", "verb")
    assert ins is not None
    assert "D" in ins["verb_codes"]
    assert "L" in ins["verb_codes"]
    assert "on" in ins["prep_patterns"]

    raid = LinguisticEngine.get_bbi_valency("raid", "noun")
    assert raid is not None
    assert "carry out" in raid["verb_collocs"]
    assert "conduct" in raid["verb_collocs"]
    assert "on" in raid["prep_patterns"]
    assert "into" in raid["prep_patterns"]

    hard = LinguisticEngine.get_bbi_valency("hard", "adjective")
    assert hard is not None
    assert "cannot_stand_alone" in hard["comp_patterns"]
    assert "to_inf" in hard["comp_patterns"]

    # Graceful None fallback when DISABLE_PEDLEX=1
    monkeypatch.setenv("DISABLE_PEDLEX", "1")
    LinguisticEngine._bbi_valency_cache.clear()
    assert LinguisticEngine.get_bbi_valency("suggest", "verb") is None
    LinguisticEngine._bbi_valency_cache.clear()


def test_bbi_valency_gate_integration():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_valency_cache.clear()

    # 1. Governed prepositions (with misc idiom exclusion on verbs without D/d)
    raid_preps = LinguisticEngine.get_governed_prepositions("raid", pos="noun")
    assert "into" in raid_preps
    assert "on" in raid_preps

    insist_preps = LinguisticEngine.get_governed_prepositions("insist", pos="verb")
    assert "on" in insist_preps

    avoid_preps = LinguisticEngine.get_governed_prepositions("avoid", pos="verb")
    assert "at" not in avoid_preps
    assert "like" not in avoid_preps

    # 2. Non-finite verb complement clash (gerund vs to-infinitive)
    clash_g, reason_g = LinguisticEngine.evaluate_syntactic_slot_clash(
        "avoid", "decide", anchor_type="gerund", pos="verb"
    )
    assert clash_g is True
    assert reason_g == "bbi_gerund_vs_infinitive_clash"

    clash_inf, reason_inf = LinguisticEngine.evaluate_syntactic_slot_clash(
        "decide", "postpone", anchor_type="to_inf", pos="verb"
    )
    assert clash_inf is True
    assert reason_inf == "bbi_infinitive_vs_gerund_clash"

    # 3. BBI V+N collocation double-key guard
    # (`affirm` vs `uphold`: both strictly transitive with `decision` in OALD & BBI;
    #  BrE OALD marks `appeal` intransitive -> `appeal against a decision`)
    is_dk, dk_kind = LinguisticEngine.double_key_collision(
        "affirm", "uphold", anchor="decision", anchor_type="object", pos="verb"
    )
    assert is_dk is True
    assert dk_kind in ("double_key_collocation", "double_key_synonym", "double_key_slot")

    # 4. Polysemous adjectives with BBI cannot_stand_alone (e.g. 'hard') must NOT be barred in bare predicative slots
    clash_hard, reason_hard = LinguisticEngine.evaluate_syntactic_slot_clash(
        "soft", "hard", pos="adjective", quote="The surface is soft."
    )
    assert clash_hard is False
    assert reason_hard == ""

    # 5. Cleaned BBI noun collocations contain no preposition-headed strings or smb/smt placeholders
    for w in ("raid", "decision", "advice"):
        rec = LinguisticEngine.get_bbi_valency(w, "noun")
        assert rec is not None
        assert not any(x.startswith(("in ", "on ", "at ", "under")) for x in rec["adj_collocs"])
        assert not any("smb" in x or "smt" in x for x in rec["verb_collocs"])

    # 6. Refined BBI tr/intr verb prep split, noun verb-colloc prep isolation, and adj simile/to-inf isolation
    acc = LinguisticEngine.get_bbi_valency("accompany", "verb")
    assert acc is not None
    assert "to" in acc["tr_prep_patterns"]
    assert "to" not in acc["prep_patterns"]
    assert "intr" not in acc["comp_patterns"]
    cl_acc, rs_acc = LinguisticEngine.evaluate_syntactic_slot_clash(
        "attend", "accompany", anchor="to", anchor_type="prep", pos="verb"
    )
    assert cl_acc is True
    assert rs_acc == "unattested_prepositional_government_clash"

    ins = LinguisticEngine.get_bbi_valency("insist", "verb")
    assert ins is not None
    assert "intr" in ins["comp_patterns"]
    assert "tr" not in ins["comp_patterns"]

    cruelty = LinguisticEngine.get_bbi_valency("cruelty", "noun")
    assert cruelty is not None
    assert "on" not in cruelty["prep_patterns"]
    assert "to" in cruelty["prep_patterns"]

    hard = LinguisticEngine.get_bbi_valency("hard", "adjective")
    assert hard is not None
    assert "as" not in hard["prep_patterns"]
    assert "on" in hard["prep_patterns"]
    assert "for" in hard["prep_patterns"]


def test_valency_profile_covers_former_hardcoded_to_adjectives_and_bbi_health():
    import sqlite3

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_valency_cache.clear()

    with sqlite3.connect(db_path) as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM pedlex_bbi_valency").fetchone()[0]
    assert row_count > 10000

    former_hardcoded_to_adjs = (
        "inaudible", "audible", "invisible", "visible", "imperceptible",
        "immune", "allergic", "susceptible", "proportional", "akin",
        "analogous", "adjacent", "prior", "subsequent", "preferable",
        "superior", "inferior", "identical", "relevant", "loyal",
        "secondary", "accustomed",
    )
    missing = [
        w for w in former_hardcoded_to_adjs
        if "to" not in LinguisticEngine.get_valency_profile(w, pos="adj").post_head_preps(mode="recall")
    ]
    assert missing == [], f"Missing 'to' in ValencyProfile recall preps: {missing}"

    assert "G" in LinguisticEngine.get_valency_profile("avoid", pos="verb").verb_codes
    assert "E" in LinguisticEngine.get_valency_profile("refuse", pos="verb").verb_codes
    assert "to" in LinguisticEngine.get_valency_profile("accompany", pos="verb").tr_prep_patterns
    assert LinguisticEngine.get_valency_profile("hard", pos="adjective").has_comp_pattern("cannot_stand_alone")

    clash, reason = LinguisticEngine.evaluate_syntactic_slot_clash(
        "happy", "devoid", pos="adjective", quote="She felt very happy."
    )
    assert clash is True
    assert reason == "adj_cannot_stand_alone_in_bare_predicative_slot"


def test_bbi_mdx_sense_blocks_usage_notes_and_fixed_headwords():
    import json
    import sqlite3

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_valency_cache.clear()

    # Fixed multi-word comma variants (no ghost single-word verbs)
    assert LinguisticEngine.get_bbi_valency("abroad", "verb") is None
    assert LinguisticEngine.get_bbi_valency("around", "verb") is None

    # Adverb verb_collocs restored
    abroad_adv = LinguisticEngine.get_bbi_valency("abroad", "adverb")
    assert abroad_adv is not None
    for v in ("go", "live", "study", "travel", "work"):
        assert v in abroad_adv["verb_collocs"]

    # (AE)/(BE) variant headers recovered
    assert LinguisticEngine.get_bbi_valency("airplane", "noun") is not None
    assert LinguisticEngine.get_bbi_valency("aeroplane", "noun") is not None

    # 'does not stand alone' mapped to cannot_stand_alone
    abreast = LinguisticEngine.get_bbi_valency("abreast", "adjective")
    assert abreast is not None
    assert "cannot_stand_alone" in abreast["comp_patterns"]
    assert "of" in abreast["prep_patterns"]

    # Glued MDX entry ('behind' inside 'behest') recovered & example '~ to' does not leak into 'hard'
    behind_adv = LinguisticEngine.get_bbi_valency("behind", "adverb")
    assert behind_adv is not None
    for p in ("by", "in", "with"):
        assert p in behind_adv["prep_patterns"]
    for v in ("fall", "lag", "leave", "remain", "stay"):
        assert v in behind_adv["verb_collocs"]

    hard_adj = LinguisticEngine.get_bbi_valency("hard", "adjective")
    assert hard_adj is not None
    assert "to" not in hard_adj["prep_patterns"]

    # sense_blocks & usage_note columns populated from MDX DOM
    with sqlite3.connect(db_path) as conn:
        acc_row = conn.execute(
            "SELECT sense_blocks FROM pedlex_bbi_valency WHERE word = 'account' AND pos = 'noun'"
        ).fetchone()
        assert acc_row is not None
        acc_blocks = json.loads(acc_row[0])
        assert len(acc_blocks) >= 5
        glosses = {b.get("gloss", "").lower() for b in acc_blocks}
        assert "dispute" in glosses
        assert "sake" in glosses

        able_row = conn.execute(
            "SELECT usage_note FROM pedlex_bbi_valency WHERE word = 'able' AND pos = 'adjective'"
        ).fetchone()
        assert able_row is not None
        assert "passive" in (able_row[0] or "").lower()


def test_bbi_sense_blocks_alignment_and_usage_note_api():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_meta_cache.clear()

    bank_blocks = LinguisticEngine.get_bbi_sense_blocks(
        "account", "noun", definition="an arrangement with a bank to keep your money"
    )
    assert bank_blocks
    bank_vcol = {v for b in bank_blocks for v in (b.get("verb_collocs") or [])}
    assert "audit" in bank_vcol or "close" in bank_vcol
    assert "render" not in bank_vcol

    report_blocks = LinguisticEngine.get_bbi_sense_blocks(
        "account", "noun", definition="a written or spoken description or report"
    )
    assert report_blocks
    report_vcol = {v for b in report_blocks for v in (b.get("verb_collocs") or [])}
    assert "give" in report_vcol
    assert "render" in report_vcol
    assert "audit" not in report_vcol

    assert "passive" in LinguisticEngine.get_bbi_usage_note("able", "adjective").lower()


def test_bbi_hot_path_sense_alignment_and_vocab_card_usage_note():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_meta_cache.clear()

    # Sense-aligned double_key_collision: 'audit' belongs to account[bank], NOT account[report];
    # 'render' belongs to account[report], NOT account[bank]
    dk_bank_audit, dk_kind = LinguisticEngine.double_key_collision(
        "open",
        "audit",
        anchor="account",
        anchor_type="object",
        pos="verb",
        definition="an arrangement with a bank to keep your money",
    )
    assert dk_bank_audit is True
    assert dk_kind in ("double_key_collocation", "double_key_synonym", "double_key_slot")

    dk_bank_render, _ = LinguisticEngine.double_key_collision(
        "open",
        "render",
        anchor="account",
        anchor_type="object",
        pos="verb",
        definition="an arrangement with a bank to keep your money",
    )
    assert dk_bank_render is False

    dk_report_audit, _ = LinguisticEngine.double_key_collision(
        "open",
        "audit",
        anchor="account",
        anchor_type="object",
        pos="verb",
        definition="a written or spoken description or report",
    )
    assert dk_report_audit is False

    # Wiki vocab card enrichment surfaces BBI usage_note when no LDOCE grammar box is present
    card = LinguisticEngine.get_vocab_card_enrichment("able", pos="adjective")
    if card and not LinguisticEngine.get_ldoce_grammar_alert("able", pos="adjective"):
        assert "passive" in (card.get("bbi_usage_note") or "").lower()
        assert "Usage:" in (card.get("pattern_note") or "")


def test_branch_a_symbolic_prep_trap_and_word_takes_prep_alignment():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    proposer = LexicalDistractorProposer(LinguisticEngine)

    # _word_takes_prep aligned with ValencyProfile ('attraction for' is attested)
    assert proposer._word_takes_prep("attraction", "noun", "for") is True

    # facility + for must NOT bypass target_syns to leak direct synonym 'feature'
    facility_entry = {
        "pos": "noun",
        "base_w": "facility",
        "target_word": "facility",
        "is_plural": False,
        "countability": "countable",
        "anchor": "for",
        "anchor_type": "prep",
        "quote": "The software includes a helpful facility for cataloguing.",
        "frame": "... ____ for cataloguing",
        "sense_gloss": "a special feature of a machine, service, etc. that makes it possible to do something extra",
        "cefr": "B1",
        "syntax_mode": "prep",
        "syntax_prep": "for",
    }
    f_seeds, _ = proposer._collect_symbolic_branch_a_seeds(facility_entry, set(), Counter(), "B1")
    assert "feature" not in {s.lower() for s in f_seeds}

    # talent + for (non-artifact) recovers 'ability' because 'ability' has positive competing valency (at/in, to_inf)
    talent_entry = {
        "pos": "noun",
        "base_w": "talent",
        "target_word": "talent",
        "is_plural": False,
        "countability": "countable",
        "anchor": "for",
        "anchor_type": "prep",
        "quote": "She has a natural talent for painting.",
        "frame": "... ____ for [doing something]",
        "sense_gloss": "a natural ability to do something well",
        "cefr": "B1",
        "syntax_mode": "prep",
        "syntax_prep": "for",
    }
    t_seeds, _ = proposer._collect_symbolic_branch_a_seeds(talent_entry, set(), Counter(), "B1")
    assert "ability" in {s.lower() for s in t_seeds}

    # insight + into (B2) yields verified non-'into' synonym valency traps
    insight_entry = {
        "pos": "noun",
        "base_w": "insight",
        "target_word": "insight",
        "is_plural": False,
        "countability": "countable",
        "anchor": "into",
        "anchor_type": "prep",
        "quote": "The book gives us a fascinating insight into life in Japan.",
        "frame": "... ____ into [something]",
        "sense_gloss": "an understanding of what something is like",
        "cefr": "B2",
        "syntax_mode": "prep",
        "syntax_prep": "into",
    }
    i_seeds, i_mechs = proposer._collect_symbolic_branch_a_seeds(insight_entry, set(), Counter(), "B2")
    assert len(i_seeds) >= 2
    for sw in i_seeds:
        if i_mechs.get(sw.lower()) == "symbolic_prep_trap":
            assert proposer._word_takes_prep(sw.lower(), "noun", "into") is False

    # sympathy + for (B2) must NOT co-select same-family 'humanity' and 'inhumanity'
    sympathy_entry = {
        "pos": "noun",
        "base_w": "sympathy",
        "target_word": "sympathy",
        "is_plural": False,
        "countability": "uncountable",
        "anchor": "for",
        "anchor_type": "prep",
        "quote": "We felt great sympathy for the victims.",
        "frame": "... ____ for [somebody]",
        "sense_gloss": "the feeling of being sorry for somebody; showing that you understand and care about their problems",
        "cefr": "B2",
        "syntax_mode": "prep",
        "syntax_prep": "for",
    }
    s_seeds, _ = proposer._collect_symbolic_branch_a_seeds(sympathy_entry, set(), Counter(), "B2")
    s_low = {s.lower() for s in s_seeds}
    assert not ({"humanity", "inhumanity"} <= s_low)

    # passion + for (B1) with liking sense excludes 'talent', 'attraction', and unrelated 'pain'
    passion_entry = {
        "pos": "noun",
        "base_w": "passion",
        "target_word": "passion",
        "is_plural": False,
        "countability": "uncountable",
        "anchor": "for",
        "anchor_type": "prep",
        "quote": "She has a deep passion for acting.",
        "frame": "... ____ for [doing something]",
        "sense_gloss": "a very strong feeling of liking something",
        "cefr": "B1",
        "syntax_mode": "prep",
        "syntax_prep": "for",
    }
    p_seeds, p_mechs = proposer._collect_symbolic_branch_a_seeds(passion_entry, set(), Counter(), "B1")
    p_low = {s.lower() for s in p_seeds}
    assert "talent" not in p_low
    assert "attraction" not in p_low
    assert "pain" not in p_low
    for sw in p_seeds:
        if p_mechs.get(sw.lower()) == "symbolic_prep_trap":
            assert proposer._word_takes_prep(sw.lower(), "noun", "for") is False


def test_noun_of_bundle_deprioritized_below_stronger_construction():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    entry = LinguisticEngine.get_ldoce_entry("reminder") or {}
    s0 = (entry.get("senses") or [{}])[0]
    assert s0

    # Without an 'of' quote, prefer stronger `reminder that…` over generic `reminder of something`
    best_no_q = LinguisticEngine.pick_atomic_pattern_bundle(s0, "reminder", quote="")
    assert best_no_q is not None
    assert "that" in str(best_no_q.get("pattern") or "").lower()

    # With a quote explicitly attesting `reminder of`, respect the quote and select `reminder of something`
    best_of_q = LinguisticEngine.pick_atomic_pattern_bundle(
        s0, "reminder", quote="It is a constant reminder of his kindness."
    )
    assert best_of_q is not None
    assert str(best_of_q.get("prep") or "").lower() == "of"


def test_pos_aware_target_cefr_for_learned_and_singular_slot_plural_guard():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    # Independent high-level adjective 'learned' must NOT collapse to verb 'learn' (A1)
    assert LinguisticEngine.get_word_pos_cefr("learned", "adj") == "C1"
    assert LinguisticEngine.is_cefr_compliant_distractor(
        "strict", "learned", passage_level="B1", pos="adj"
    ) is True

    # Plural noun 'results' must be rejected from singular slot `... a(n) ____ against [something]`
    proposer = LexicalDistractorProposer(LinguisticEngine)
    triumph_entry = {
        "pos": "noun",
        "base_w": "triumph",
        "target_word": "triumph",
        "is_plural": False,
        "countability": "countable",
        "anchor": "against",
        "anchor_type": "prep",
        "quote": "The team celebrated a triumph against the disease.",
        "frame": "... a(n) ____ against [something]",
        "sense_gloss": "a great success, achievement or victory",
        "cefr": "B2",
        "syntax_mode": "prep",
        "syntax_prep": "against",
    }
    surv = proposer._filter_candidates(
        [
            {"word": "battle", "role": "opposite"},
            {"word": "results", "role": "valency_trap", "_symbolic_prep_trap": True},
            {"word": "achievement", "role": "valency_trap", "_symbolic_prep_trap": True},
        ],
        triumph_entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert "results" not in {s.lower() for s in surv}
    assert "achievement" in {s.lower() for s in surv}


def test_adv_prep_motion_verb_blocks_intransitive_valency_traps_and_deprioritizes_prep_orthos():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    proposer = LexicalDistractorProposer(LinguisticEngine)
    assert proposer._verb_has_adv_prep("plunge") is True
    assert proposer._verb_has_adv_prep("rush") is True
    assert proposer._verb_has_adv_prep("crawl") is True
    # Transitive / passive `sb./sth. + adv./prep.` verbs must NOT be misclassified
    assert proposer._verb_has_adv_prep("allow") is False
    assert proposer._verb_has_adv_prep("ask") is False
    assert proposer._verb_has_adv_prep("put") is False

    # rush + into must NOT emit can_i=True motion synonyms ('dash', 'race', 'speed') as symbolic_prep_trap
    rush_entry = {
        "pos": "verb",
        "base_w": "rush",
        "target_word": "rush",
        "verb_form_tag": "VB",
        "is_plural": False,
        "anchor": "into",
        "anchor_type": "prep",
        "quote": "Do not rush into making a decision.",
        "frame": "... ____ into [doing something]",
        "sense_gloss": "to move or to do something with great speed, often too fast",
        "cefr": "B1",
        "transitivity": "intransitive",
        "syntax_mode": "prep",
        "syntax_prep": "into",
    }
    r_seeds, _ = proposer._collect_symbolic_branch_a_seeds(rush_entry, set(), Counter(), "B1")
    assert not ({"dash", "race", "speed"} & {s.lower() for s in r_seeds})

    # plunge + into prefers 'hesitate'/'withdraw'/'retreat' over 'into'-taking 'venture'
    plunge_entry = {
        "pos": "verb",
        "base_w": "plunge",
        "target_word": "plunge",
        "verb_form_tag": "VB",
        "is_plural": False,
        "anchor": "into",
        "anchor_type": "prep",
        "quote": "Sarah decided to plunge into starting her own company.",
        "frame": "... ____ into",
        "sense_gloss": "to start doing something in an enthusiastic way, especially without thinking carefully about what you are doing",
        "cefr": "B2",
        "transitivity": "intransitive",
        "syntax_mode": "prep",
        "syntax_prep": "into",
    }
    surv = proposer._filter_candidates(
        [
            {"word": "venture", "role": "orthogonal"},  # takes 'into' -> pushed behind safe orthos
            {"word": "hesitate", "role": "opposite"},
            {"word": "avoid", "role": "orthogonal"},     # does NOT take 'into'
            {"word": "postpone", "role": "orthogonal"},  # does NOT take 'into'
        ],
        plunge_entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert "venture" not in {s.lower() for s in surv}
    assert set(s.lower() for s in surv) == {"hesitate", "avoid", "postpone"}

    # Even with only 'opposite' + '+adv./prep.' motion orthos, '+adv./prep.' non-opposites ('venture', 'leap')
    # are dropped and multiple opposites ('hesitate', 'resist') rank ahead of any orthos
    surv2 = proposer._filter_candidates(
        [
            {"word": "venture", "role": "orthogonal"},
            {"word": "leap", "role": "orthogonal"},
            {"word": "hesitate", "role": "opposite"},
            {"word": "resist", "role": "opposite"},
            {"word": "avoid", "role": "orthogonal"},
        ],
        plunge_entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert not ({"venture", "leap"} & {s.lower() for s in surv2})
    assert set(s.lower() for s in surv2) == {"hesitate", "resist", "avoid"}

    # _apply_survivors must NOT backfill '+adv./prep.' 'leap' from old prescribed_options
    sk_backfill = {
        "prescribed_options": ["plunge", "leap", "induce", "avoid"],
        "distractor_mechanisms": {"leap": "symbolic_fallback", "induce": "symbolic_fallback"},
    }
    final_d, _ = proposer._apply_survivors(
        sk_backfill,
        "plunge",
        "verb",
        ["hesitate", "resist"],
        Counter(),
        skip_old_dist_fn=proposer._verb_has_adv_prep,
    )
    assert "leap" not in {d.lower() for d in final_d}
    assert set(d.lower() for d in final_d) == {"hesitate", "resist", "induce"}


def test_branch_a_adj_to_blocks_synonym_valency_trap_leaks():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    proposer = LexicalDistractorProposer(LinguisticEngine)
    detrimental_entry = {
        "pos": "adj",
        "base_w": "detrimental",
        "target_word": "detrimental",
        "is_plural": False,
        "countability": None,
        "anchor": "to",
        "anchor_type": "prep",
        "quote": "Noise exposure was detrimental to the employees' mental health.",
        "frame": "... ____ to [someone/something]",
        "sense_gloss": "harmful",
        "cefr": "C1",
        "syntax_mode": "prep",
        "syntax_prep": "to",
    }
    seeds, _ = proposer._collect_symbolic_branch_a_seeds(detrimental_entry, set(), Counter(), "C1")
    seed_set = {s.lower() for s in seeds}
    assert "destructive" not in seed_set
    assert "pernicious" not in seed_set
    assert "beneficial" in seed_set

    surv = proposer._filter_candidates(
        [
            {"word": "destructive", "role": "valency_trap", "_symbolic_prep_trap": True},
            {"word": "pernicious", "role": "valency_trap", "_symbolic_prep_trap": True},
            {"word": "beneficial", "role": "opposite"},
            {"word": "indifferent", "role": "orthogonal"},
        ],
        detrimental_entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="C1",
    )
    surv_set = {s.lower() for s in surv}
    assert "destructive" not in surv_set
    assert "pernicious" not in surv_set
    assert {"beneficial", "indifferent"} <= surv_set


def test_branch_a_verb_prep_blocks_empty_valency_and_adv_prep_traps():
    from collections import Counter
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    proposer = LexicalDistractorProposer(LinguisticEngine)
    emerge_entry = {
        "pos": "verb",
        "base_w": "emerge",
        "target_word": "emerge",
        "is_plural": False,
        "countability": None,
        "anchor": "from",
        "anchor_type": "prep",
        "quote": "New evidence may emerge from the ongoing investigation.",
        "frame": "... ____ from [something]",
        "sense_gloss": "to become known",
        "cefr": "C1",
        "syntax_mode": "prep",
        "syntax_prep": "from",
    }
    seeds, _ = proposer._collect_symbolic_branch_a_seeds(emerge_entry, set(), Counter(), "C1")
    seed_set = {s.lower() for s in seeds}
    assert "transpire" not in seed_set
    assert "appear" not in seed_set
    assert seed_set & {"disappear", "vanish"}

    # Even if LLM proposes transpire/appear as role='valency_trap' (without _symbolic_prep_trap),
    # _filter_candidates must reject both due to empty valency / +adv./prep.
    surv = proposer._filter_candidates(
        [
            {"word": "transpire", "role": "valency_trap"},
            {"word": "appear", "role": "valency_trap"},
            {"word": "vanish", "role": "opposite"},
            {"word": "proceed", "role": "orthogonal"},
        ],
        emerge_entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="C1",
    )
    surv_set = {s.lower() for s in surv}
    assert "transpire" not in surv_set
    assert "appear" not in surv_set
    assert {"vanish", "proceed"} <= surv_set


def test_tier2c_frame_prioritizes_bbi_prep_and_blocks_vt_only_bare_adverb():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    p_ent = LinguisticEngine.get_ldoce_entry("prejudice") or {}
    p_s0 = (p_ent.get("senses") or [])[0]
    p_frame = LinguisticEngine._project_sense_minimal_slot(
        p_s0,
        "prejudices",
        "prejudice",
        "noun",
        is_plural_noun=True,
    )
    assert p_frame is not None and "against" in p_frame
    assert "about" not in p_frame

    c_ent = LinguisticEngine.get_ldoce_entry("confine") or {}
    c_s0 = (c_ent.get("senses") or [])[0]
    c_frame = LinguisticEngine._project_sense_minimal_slot(
        c_s0,
        "confine",
        "confine",
        "verb",
    )
    assert c_frame is None or "exclusively" not in c_frame


def test_often_passive_verb_promotes_to_vbn_be_pattern_from_dictionary():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    sks = LinguisticEngine.build_precomputed_target_skeletons(
        [
            {
                "word": "confine",
                "part_of_speech": "verb",
                "definition": "to keep somebody/something inside the limits of a particular activity, subject, area, etc.",
                "quoted_sentence": "Our knowledge of the oceans was confined to the surface.",
                "example_usage": "The work will not be confined to the Glasgow area.",
            }
        ],
    )
    assert len(sks) == 1
    sk = sks[0]
    assert sk["target_word"] == "confined"
    assert sk["verb_form_tag"] == "VBN"
    assert "to" in (sk.get("cloze_slot_frame") or "")
    assert "confined" in (sk.get("authentic_example") or "").lower()


def test_vocab_selection_prioritizes_rich_dictionary_entries_over_sparse_ones():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    candidates = [
        {"target_word": "superimpose", "part_of_speech": "verb   /ˌsuːpərɪmˈpəʊz/", "best_pattern": "superimpose something on something"},
        {"target_word": "continental", "part_of_speech": "adjective  /ˌkɒntɪˈnentl/", "context_anchor": "geography"},
        {"target_word": "establish", "part_of_speech": "verb   /ɪˈstæblɪʃ/", "best_pattern": "establish something"},
        {"target_word": "assume", "part_of_speech": "verb   /əˈsjuːm/", "best_pattern": "assume that"},
    ]
    selected = LinguisticEngine._balance_single_and_multi_word(candidates, target_count=2, multi_word_ratio=0.0)
    words = [s["target_word"] for s in selected]
    assert "superimpose" not in words
    assert set(words) == {"establish", "assume"}


def test_vocab_selection_balances_pos_and_preserves_b2_academic_in_c1():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    token = LinguisticEngine.set_current_passage_cefr("C1")
    try:
        candidates = [
            {"target_word": "establish", "part_of_speech": "verb", "best_pattern": "establish something"},
            {"target_word": "assume", "part_of_speech": "verb", "best_pattern": "assume that"},
            {"target_word": "enable", "part_of_speech": "verb", "best_pattern": "enable [someone/something] to do something"},
            {"target_word": "confine", "part_of_speech": "verb", "best_pattern": "be confined to (doing) something"},
            {"target_word": "erode", "part_of_speech": "verb", "best_pattern": "be eroded (away)"},
            {"target_word": "burst", "part_of_speech": "noun", "best_pattern": "in bursts"},
            {"target_word": "hazard", "part_of_speech": "noun", "context_anchor": "of"},
            {"target_word": "crust", "part_of_speech": "noun", "context_anchor": "of"},
            {"target_word": "terrace", "part_of_speech": "noun", "context_anchor": "dig"},
            {"target_word": "magnitude", "part_of_speech": "noun", "context_anchor": "features"},
            {"target_word": "considerable", "part_of_speech": "adj", "context_anchor": "amount"},
            {"target_word": "continental", "part_of_speech": "adj", "context_anchor": "geography"},
        ]
        selected = LinguisticEngine._balance_single_and_multi_word(candidates, target_count=10, multi_word_ratio=0.0)
        words = [s["target_word"] for s in selected]
        assert "enable" in words
        assert "considerable" in words
        pos_counts = {}
        for s in selected:
            p = s["part_of_speech"]
            pos_counts[p] = pos_counts.get(p, 0) + 1
        assert all(cnt <= 4 for cnt in pos_counts.values())
    finally:
        LinguisticEngine.reset_current_passage_cefr(token)


def test_stage1_filters_offensive_slang_and_lifts_written_freq():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    cands = LinguisticEngine.mine_vocabulary_skeletons(
        "He rolled balls down inclined planes and helped establish a reliable method.",
        target_count=10,
    )
    words = [c["word"] for c in cands]
    assert "balls" not in words
    assert "establish" in words


def test_partitive_of_frame_catches_burst_vs_surge_even_when_anchor_is_in():
    collides, kind = LinguisticEngine.double_key_collision(
        "burst",
        "surge",
        anchor="in",
        anchor_type="prep",
        pos="noun",
        quote="... a sudden ____ of activity",
        definition="a short period of a particular activity or strong emotion that often starts suddenly",
    )
    assert collides is True
    assert kind == "double_key_slot"

    collides2, kind2 = LinguisticEngine.double_key_collision(
        "burst",
        "surge",
        anchor="in",
        anchor_type="prep",
        pos="noun",
        quote="... a sudden burst of activity",
        definition="a short period of a particular activity or strong emotion that often starts suddenly",
    )
    assert collides2 is True
    assert kind2 == "double_key_slot"


def test_dual_collocation_slot_catches_sudden_of_double_keys_without_blocking_lull_or_in_of():
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    # 'flurry' and 'outburst' attest BOTH adjective 'sudden' and '<w> of' in LDOCE -> blocked
    for dk_w in ("flurry", "outburst"):
        c_dk, _ = LinguisticEngine.double_key_collision(
            "burst", dk_w, pos="noun", quote="... a sudden ____ of activity"
        )
        assert c_dk is True, f"Expected {dk_w} to be flagged in 'a sudden ____ of activity'"

    # 'lull' and 'streak' do NOT attest both -> valid distractors preserved
    for ok_w in ("lull", "streak"):
        c_ok, _ = LinguisticEngine.double_key_collision(
            "burst", ok_w, pos="noun", quote="... a sudden ____ of activity"
        )
        assert c_ok is False, f"Expected {ok_w} not to be flagged in 'a sudden ____ of activity'"

    # Functional preposition prefix 'in ____ of' must NOT falsely collide unrelated nouns
    c_in_of, _ = LinguisticEngine.double_key_collision(
        "fear", "aid", anchor="in", anchor_type="prep", pos="noun", quote="... in ____ of"
    )
    assert c_in_of is False


def test_l1_verb_inflection_gate_accepts_irregular_homograph_vbd_like_found():
    from librarian.evaluator import _score_pedagogy

    items = [
        {
            "target_word": "ranged",
            "question": "The commander ____ the troops along the ridge.",
            "options": ["differed", "journeyed", "ranged", "found"],
            "correct_answer_index": 2,
            "definition": "to arrange people or things in a particular position or order",
            "explanation": "ranged fits; differed, journeyed, found do not.",
        }
    ]
    defects = []
    _score_pedagogy(items, task_type="quiz_vocabulary", defects=defects)
    assert not any("Verb option inflection mismatch" in str(d) for d in defects), defects


def test_phrasal_verb_half_slice_preserves_transitive_object_placeholder():
    hs = LinguisticEngine.collocation_half_slice(
        "take (sb/sth) up",
        "He takes up his duties next week.",
        pos="phrasal verb",
    )
    assert hs is not None
    assert hs["cloze_slot_frame"] == "... takes ____ [someone/something]"

    hs_intrans = LinguisticEngine.collocation_half_slice(
        "shut down",
        "The factory had to shut down after the storm.",
        pos="phrasal verb",
    )
    assert hs_intrans is not None
    assert hs_intrans["cloze_slot_frame"] == "... shut ____"

    hs_pron = LinguisticEngine.collocation_half_slice(
        "bear somebody/something out",
        "The other witnesses will bear me out.",
        pos="phrasal verb",
    )
    assert hs_pron is not None
    assert hs_pron["cloze_slot_frame"] == "... bear me ____"


def test_possessive_prep_idiom_half_slice_at_ones_disposal():
    hs = LinguisticEngine.collocation_half_slice(
        "at one's disposal",
        "The lead researcher has a vast array of tools at his disposal.",
        pos="idiom",
    )
    assert hs is not None
    assert hs["target_slot"] == "disposal"
    assert hs["cloze_slot_frame"] == "... at [someone's] ____"
    assert len(hs["distractors"]) == 3


def test_compound_noun_half_slice_uses_ldoce_adjective_collocations_for_dividing_line():
    hs = LinguisticEngine.collocation_half_slice(
        "dividing line",
        "The river forms a dividing line between the two towns.",
        pos="collocation",
    )
    assert hs is not None
    assert hs["target_slot"] == "dividing"
    assert hs["cloze_slot_frame"] == "... ____ line"
    assert len(hs["distractors"]) == 3
    assert not any(d in ("long", "short", "thick") for d in hs["distractors"])
