"""Unit tests for OALD 10 Oxford Topics and LLOCE offline syntax_codes integration."""

from __future__ import annotations

from librarian.linguistics import LinguisticEngine


def test_oald10_oxford_topics_peers_and_modern_coverage():
    """Verify get_oxford_topic_peers returns CEFR-bounded, same-POS peers including modern A1-B1 words."""
    hosp_peers = LinguisticEngine.get_oxford_topic_peers("hospital", "noun", max_cefr="B1", limit=12)
    assert len(hosp_peers) >= 3
    assert "hospital" not in hosp_peers
    assert "doctor" in hosp_peers or "building" in hosp_peers

    # Modern A1-B1 tech vocabulary missing in LLOCE (1981) must be covered by OALD 10
    net_peers = LinguisticEngine.get_oxford_topic_peers("internet", "noun", max_cefr="B1", limit=12)
    assert len(net_peers) >= 3
    assert "internet" not in net_peers
    assert any(w in net_peers for w in ("blog", "address", "email", "website"))


def test_lloce_syntax_codes_enriched_in_gram_profile():
    """Verify LLOCE offline syntax_codes enrich get_word_gram_profile without polluting dirty entries."""
    # Adjective F_of (e.g. aware / mindful)
    aware_prof = LinguisticEngine.get_word_gram_profile("aware", pos="adj")
    assert "F_of" in aware_prof["allowed_frames"]

    # Verb V3 (e.g. compel / challenge)
    compel_prof = LinguisticEngine.get_word_gram_profile("compel", pos="verb")
    assert "V3" in compel_prof["allowed_frames"]

    # Non-gradable Wa5 (monosemous 'adjacent' -> True; polysemous 'atomic' without all-sense Wa5 -> False)
    adjacent_prof = LinguisticEngine.get_word_gram_profile("adjacent", pos="adj")
    assert adjacent_prof["non_gradable"] is True
    atomic_prof = LinguisticEngine.get_word_gram_profile("atomic", pos="adj")
    assert atomic_prof["non_gradable"] is False

    # Collective GU (monosemous 'bourgeoisie' -> 'GU')
    bourg_prof = LinguisticEngine.get_word_gram_profile("bourgeoisie", pos="noun")
    assert bourg_prof["collective_type"] == "GU"

    # Dirty entry opiate (noun [C] inside LLOCE E100 verbs) must NOT have verb syntax_codes
    opiate_entry = LinguisticEngine.get_ldoce_entry("opiate")
    assert opiate_entry is not None
    verb_senses = [s for s in (opiate_entry.get("senses") or []) if "verb" in str(s.get("pos") or "").lower()]
    assert not verb_senses


def test_oxford_topics_sense_gating_and_cross_domain_block():
    """Verify Oxford Topics sense-gating prevents cross-domain distractor leakage."""
    # 1. Polysemous 'group' in human social context retrieves society/organization, NEVER 'advert'
    group_peers = LinguisticEngine.get_oxford_topic_peers(
        "group",
        "noun",
        max_cefr="B1",
        quote="A group of students gathered in the hall.",
        definition="several people or things that are connected with each other",
        limit=12,
    )
    assert "advert" not in group_peers
    assert "accident" not in group_peers
    assert any(w in group_peers for w in ("society", "class", "race", "generation", "organization", "princess"))

    # 2. Polysemous 'plant' in botanical context retrieves flora, NEVER 'advert'
    plant_peers = LinguisticEngine.get_oxford_topic_peers(
        "plant",
        "noun",
        max_cefr="B1",
        quote="She watered the house plant on the windowsill.",
        definition="a living thing that has leaves and roots and grows in earth, especially one that is smaller than a tree",
        limit=12,
    )
    assert "advert" not in plant_peers
    assert any(w in plant_peers for w in ("grass", "mushroom", "tree", "flower", "leaf", "seed", "branch"))

    # 3. Polysemous 'bank' in river context retrieves geography, NEVER 'money' or 'bicycle'
    bank_peers = LinguisticEngine.get_oxford_topic_peers(
        "bank",
        "noun",
        max_cefr="B1",
        quote="They sat on the grassy river bank watching the sunset.",
        definition="land along the side of a river or lake",
        limit=12,
    )
    assert "money" not in bank_peers
    assert any(w in bank_peers for w in ("coast", "lake", "ocean", "valley", "forest", "pool", "waterfall", "river", "beach", "island", "mountain"))


def test_verb_ontology_compatibility_and_inflection_symmetry():
    """Verify is_verb_ontology_compatible blocks cross-domain verbs (e.g. fried for warned)."""
    # 1. Negative domain filter: communication vs change/cooking/consumption
    assert not LinguisticEngine.is_verb_ontology_compatible("warn", "fry")
    assert not LinguisticEngine.is_verb_ontology_compatible("warn", "boil")
    assert not LinguisticEngine.is_verb_ontology_compatible("eat", "talk")
    assert not LinguisticEngine.is_verb_ontology_compatible("rain", "cook")

    # Positive domain matches
    assert LinguisticEngine.is_verb_ontology_compatible("warn", "advise")
    assert LinguisticEngine.is_verb_ontology_compatible("warn", "suggest")
    assert LinguisticEngine.is_verb_ontology_compatible("warn", "praise")
    assert LinguisticEngine.is_verb_ontology_compatible("eat", "drink")
    assert LinguisticEngine.is_verb_ontology_compatible("rain", "snow")

    # 2. Prescribed inflection reconciliation: zero-marked 'let' for 'warned' replaced by Oxford peer 'advised'
    res = LinguisticEngine._reconcile_prescribed_inflection(
        base_options=["warn", "let", "agree", "decide"],
        target_index=0,
        target_word="warn",
        canonical_pos="verb",
        inflection_desc="base form",
        authentic_example="The scientists warned that climate change would accelerate.",
        quote="The report warned governments of rising temperatures.",
    )
    desc, options, new_target, tag = res
    assert desc == "past tense (VBD)"
    assert new_target == "warned"
    assert "let" not in options
    assert "fried" not in options
    assert "advised" in options
    assert all(opt.endswith("ed") for opt in options)


def test_preposition_gerund_cloze_frame_slicing():
    """Verify prepositional verbal complements are sliced as gerunds (-ing) rather than past participles."""
    # 1. Perfect gerund 'having saved many lives' -> slices as gerund 'saving many lives' (never ungrammatical 'saved')
    ex_perf = "He was recognized for having saved many lives."
    frame_perf = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text=ex_perf,
        final_target="recognized",
        base_word="recognize",
        canonical_pos="verb",
        anchor="for",
        verb_form_tag="VBN",
    )
    assert frame_perf == "... was ____ for saving many lives"
    assert "saved" not in frame_perf
    assert "saving" in frame_perf

    # 2. Simple gerund 'saving lives' -> slices as 'saving lives'
    ex_simp = "She was recognized for saving lives."
    frame_simp = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text=ex_simp,
        final_target="recognized",
        base_word="recognize",
        canonical_pos="verb",
        anchor="for",
        verb_form_tag="VBN",
    )
    assert frame_simp == "... was ____ for saving lives"


def test_causative_psych_verb_annoy_selects_same_argument_emotion_verbs():
    """Verify OE causative psych verbs filter out SE verbs (fancy/fear) and harvest same-frame psych peers."""
    assert LinguisticEngine.is_causative_psych_verb("annoy") is True
    assert LinguisticEngine.is_causative_psych_verb("fancy") is False
    assert LinguisticEngine.is_causative_psych_verb("fear") is False
    assert LinguisticEngine.is_causative_psych_verb("shake") is False

    dists = LinguisticEngine.generate_vocab_distractors(
        "annoy",
        pos="verb",
        definition="to make someone feel slightly angry and unhappy about something",
        quote="Arriving late may annoy your hosts.",
        target_count=3,
        passage_level="A2",
    )
    assert len(dists) == 3
    for bad in ("fancy", "fear", "shake", "jump", "belong"):
        assert bad not in dists
    assert all(LinguisticEngine.is_causative_psych_verb(d) for d in dists)


def test_hyphenated_compound_adj_cefr_and_distractors():
    """Verify hyphenated compound adjectives derive compositional CEFR and select symmetric compound peers."""
    for w in ("well-known", "well-paid", "well-dressed"):
        cefr = LinguisticEngine.get_word_cefr(w)
        assert cefr in ("A1", "A2", "B1"), f"Expected A1-B1 CEFR for {w}, got {cefr}"

    dists, meta = LinguisticEngine.generate_vocab_distractors(
        "well-kept",
        pos="adj",
        definition="kept in good condition and clean and tidy",
        quote="A well-kept house shows pride.",
        context_anchor="garden",
        anchor_type="modified_noun",
        target_count=3,
        return_metadata=True,
        passage_level="A2",
    )
    assert len(dists) == 3
    assert all("-" in d for d in dists)
    for bad in ("broken", "gone", "fallen"):
        assert bad not in dists
    assert all(meta.get(d) == "compound_adj_peer" for d in dists)


def test_book1_unit5_double_key_root_causes():
    """Verify noun post-head prep government, modified_noun collocation sync, and neutral SVA notes."""
    from pathlib import Path
    from librarian.linguistics_core.slot_frame import SlotFrame

    # 1. Pre-nominal 'in crisis' must NOT exempt near-synonym 'problem' via post-head prep clash
    is_dk, _ = LinguisticEngine.double_key_collision(
        "crisis", "problem", anchor="in", anchor_type="prep", pos="noun"
    )
    assert is_dk is True

    # 2. Verify Book_1_Unit_5_Passage_A skeletons
    raw = Path("wiki/Book_1_Unit_5_Passage_A/extractions/Book_1_Unit_5_Passage_A_vocabulary.md").read_text()
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        raw, target_count=10, multi_word_ratio=0.0, passage_level="A2"
    )
    by_tw = {s["target_word"].lower(): s for s in skels}

    if "crisis" in by_tw:
        assert "problem" not in {o.lower() for o in by_tw["crisis"]["prescribed_options"]}

    if "corporate" in by_tw and "responsibility" in (by_tw["corporate"].get("cloze_slot_frame") or "").lower():
        assert "social" not in {o.lower() for o in by_tw["corporate"]["prescribed_options"]}

    if "swollen" in by_tw:
        _, notes = SlotFrame.from_symbolic_str(
            by_tw["swollen"].get("cloze_slot_frame") or ""
        ).to_llm_surface(skeleton=by_tw["swollen"])
        notes_txt = " ".join(notes).lower()
        assert "years of neglect" not in notes_txt
        assert "the pipes" not in notes_txt


def test_book1_unit6_ontology_pos_and_inlist_bleed_fixes():
    """Verify noun.artifact vs noun.person, non-adj POS gate, not_before_noun gate, and zero in-list bleed."""
    from pathlib import Path

    wn = LinguisticEngine.get_wordnet()
    assert LinguisticEngine.is_noun_ontology_compatible(
        "emblem", "adviser", target_synsets=wn.synsets("emblem", "n")[:1]
    ) is False
    assert LinguisticEngine._pos_ok("ago", wn_pos="a") is False

    raw = Path("wiki/Book_1_Unit_6_Passage_A/extractions/Book_1_Unit_6_Passage_A_vocabulary.md").read_text()
    skels = LinguisticEngine.build_precomputed_target_skeletons(
        raw, target_count=10, multi_word_ratio=0.0, passage_level="A2"
    )
    all_targets = {s["target_word"].lower() for s in skels} | {
        str(s.get("base_headword") or "").lower() for s in skels if s.get("base_headword")
    }
    by_tw = {s["target_word"].lower(): s for s in skels}

    if "emblem" in by_tw:
        e_opts = {o.lower() for o in by_tw["emblem"]["prescribed_options"]}
        assert not (e_opts & {"adviser", "celebrity", "champion"})

    if "ancient" in by_tw:
        a_opts = {o.lower() for o in by_tw["ancient"]["prescribed_options"]}
        assert "ago" not in a_opts
        if by_tw["ancient"].get("anchor_type") == "modified_noun":
            assert "gone" not in a_opts

    for s in skels:
        tw_l = s["target_word"].lower()
        bw_l = str(s.get("base_headword") or tw_l).lower()
        for opt in s.get("prescribed_options", []):
            o_l = opt.lower()
            if o_l not in (tw_l, bw_l):
                assert o_l not in all_targets, f"In-list bleed '{o_l}' in '{tw_l}'"


def test_unified_noun_ontology_gates_applied_to_oxford_topics():
    """Verify collective noun.group, bio-domain, pluralia tantum, and role_agent gates apply universally."""
    assert LinguisticEngine.is_noun_ontology_compatible("crisis", "staff") is False
    assert LinguisticEngine.is_noun_ontology_compatible("emotion", "blood") is False
    assert LinguisticEngine.is_noun_ontology_compatible("emotion", "elbow") is False
    assert LinguisticEngine.is_noun_ontology_compatible("shirt", "trousers") is False
    assert LinguisticEngine.is_noun_ontology_compatible("emblem", "adviser") is False
    assert LinguisticEngine.is_noun_ontology_compatible("doctor", "job") is False
    assert LinguisticEngine.is_noun_ontology_compatible("volunteer", "unemployment") is False
    assert LinguisticEngine.is_noun_ontology_compatible("equipment", "chemistry") is False


def test_thread_local_readonly_sqlite_connections():
    import sqlite3
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from librarian.linguistics import LinguisticEngine

    LinguisticEngine._close_all_ldoce_conns()
    words = ["principle", "device", "severe", "rotate"]
    barrier = threading.Barrier(len(words), timeout=10)

    def _worker(w: str):
        barrier.wait()
        assert LinguisticEngine._ensure_ldoce_conn() is True
        entry = LinguisticEngine.get_ldoce_entry(w)
        conn = LinguisticEngine._ldoce_conn
        assert entry is not None and conn is not None
        return id(conn), conn

    with ThreadPoolExecutor(max_workers=len(words)) as pool:
        results = list(pool.map(_worker, words))

    conn_ids = {cid for cid, _ in results}
    assert len(conn_ids) == len(words)

    assert LinguisticEngine._ensure_ldoce_conn() is True
    main_conn = LinguisticEngine._ldoce_conn
    assert main_conn is not None
    assert id(main_conn) not in conn_ids
    try:
        try:
            main_conn.execute("CREATE TABLE _ro_probe (x INT)")
            raise AssertionError("Expected readonly sqlite3.OperationalError")
        except sqlite3.OperationalError as exc:
            assert "readonly" in str(exc).lower()
    finally:
        LinguisticEngine._close_all_ldoce_conns()



