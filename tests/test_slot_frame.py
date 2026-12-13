"""Unit tests for the SlotFrame domain dataclass and surface frame rendering."""

import pytest
from librarian.linguistics import SlotFrame
from librarian.processor_core.quiz_hydrators import QuizHydratorMixin


def test_slot_frame_initialization():
    frame = SlotFrame(
        left_anchor="their",
        right_anchor="achievement",
        prep="",
        ontology_hint="",
        constraints=[],
    )
    assert frame.left_anchor == "their"
    assert frame.right_anchor == "achievement"
    assert frame.to_symbolic_str() == "... their ____ achievement"


def test_slot_frame_equality_and_str_compatibility():
    raw_str = "... their ____ achievement"
    frame = SlotFrame.from_symbolic_str(raw_str)

    # String conversion compatibility
    assert str(frame) == raw_str

    # Equality against str
    assert frame == raw_str
    assert raw_str == frame
    assert frame != "... some other ____"

    # Equality against another SlotFrame
    frame2 = SlotFrame.from_symbolic_str(raw_str)
    assert frame == frame2

    # Set and hashability
    s = {frame, frame2}
    assert len(s) == 1
    assert frame in s


def test_slot_frame_from_symbolic_str_parsing():
    # 1. Trailing preposition
    f1 = SlotFrame.from_symbolic_str("... ____ into the market")
    assert f1.prep == "into"
    assert f1.right_anchor == "the market"

    # 2. Auxiliary lock
    f2 = SlotFrame.from_symbolic_str("... [is] ____ to")
    assert f2.aux_lock == "is"
    assert f2.prep == "to"

    # 3. Ontology hint
    f3 = SlotFrame.from_symbolic_str("... ____ [process/activity, e.g. production / distribution]")
    assert "[process/activity, e.g. production / distribution]" in f3.ontology_hint

    # 4. Constraints
    f4 = SlotFrame.from_symbolic_str("... ____ to do [sth]")
    assert "to-infinitive" in f4.constraints

    f5 = SlotFrame.from_symbolic_str("... that [sb] (should) [V-base]")
    assert "mandative-subjunctive" in f5.constraints


def test_slot_frame_to_llm_surface_ontology():
    frame = SlotFrame.from_symbolic_str("... ____ [concrete object, e.g. hammer / saw]")
    surface, notes = frame.to_llm_surface()
    assert "hammer" in surface
    assert any("concrete object" in n for n in notes)


def test_slot_frame_to_llm_surface_infinitive():
    frame = SlotFrame.from_symbolic_str("... ____ to do [sth]")
    # With example sentence containing an infinitive
    surface, notes = frame.to_llm_surface(example_txt="She wanted to explore new opportunities.")
    assert "to explore" in surface

    # Without example sentence
    surface2, notes2 = frame.to_llm_surface(example_txt="")
    assert "to" in surface2
    assert any("Follow 'to' with a specific action verb" in n for n in notes2)

    # When example sentence's infinitive verb IS the target word itself, it must NOT leak into the frame
    skel_offer = {
        "target_word": "offer",
        "base_headword": "offer",
        "prescribed_options": ["consider", "practice", "offer", "enjoy"],
    }
    surface3, notes3 = frame.to_llm_surface(
        example_txt="I don't need any help, but it was nice of you to offer.",
        skeleton=skel_offer,
    )
    assert surface3 == "... ____ to"
    assert "offer" not in surface3
    assert any("Follow 'to' with a specific action verb" in n for n in notes3)


def test_slot_frame_to_llm_surface_mandative_subjunctive():
    frame = SlotFrame.from_symbolic_str("... that [sb] (should) [V-base]")
    surface, notes = frame.to_llm_surface()
    assert "that the committee review" in surface
    assert any("subjunctive" in n.lower() for n in notes)


def test_slot_frame_to_llm_surface_passive_vbn():
    frame = SlotFrame.from_symbolic_str("... ____ by the team")
    skeleton = {
        "verb_form_tag": "VBN",
        "target_word": "discovered",
        "example_sentence": "The anomaly was discovered by researchers last year.",
    }
    surface, notes = frame.to_llm_surface(
        example_txt=skeleton["example_sentence"],
        skeleton=skeleton,
    )
    assert "was ____" in surface
    assert any("passive auxiliary" in n.lower() for n in notes)


def test_quiz_hydrator_render_llm_surface_frame_delegation():
    # Verify QuizHydratorMixin._render_llm_surface_frame works with both str and SlotFrame
    raw = "... their ____ achievement"
    skel = {"example_sentence": "This was their greatest achievement."}

    surf_from_str, notes_str = QuizHydratorMixin._render_llm_surface_frame(raw, skel)
    frame_obj = SlotFrame.from_symbolic_str(raw)
    surf_from_obj, notes_obj = QuizHydratorMixin._render_llm_surface_frame(frame_obj, skel)

    assert surf_from_str == surf_from_obj
    assert notes_str == notes_obj


def test_slot_frame_to_llm_surface_body_part_noun():
    frame = SlotFrame.from_symbolic_str("... ____ [body part, e.g. shoulders]")
    surface, notes = frame.to_llm_surface()
    assert surface == "... ____ shoulders"
    assert "the shoulders" not in surface
    assert any("subject-matching possessive" in n and "shoulders" in n for n in notes)


def test_slot_frame_to_llm_surface_open_person_object():
    # 1. With trailing preposition and generic someone
    f1 = SlotFrame.from_symbolic_str("... ____ [person/group, e.g. someone] as")
    surf1, notes1 = f1.to_llm_surface()
    assert surf1 == "... ____ [someone] as"
    assert not any("concrete person or group noun phrase" in n for n in notes1)

    # 2. Bare [person/group] without exemplars
    f2 = SlotFrame.from_symbolic_str("... ____ [person/group] into")
    surf2, notes2 = f2.to_llm_surface()
    assert surf2 == "... ____ [someone] into"
    assert "[person/group]" not in surf2
    assert not any("concrete person or group noun phrase" in n for n in notes2)

    # 3. Trailing [person/group] at clause end
    f3 = SlotFrame.from_symbolic_str("... ____ [person/group]")
    surf3, notes3 = f3.to_llm_surface()
    assert surf3 == "... ____ [someone]"
    assert not any("concrete person or group noun phrase" in n for n in notes3)

    # 4. Paired open-slot frame must never inject example_txt nouns (e.g. 'the labour')
    f4 = SlotFrame.from_symbolic_str("... to ____ [something] for [something]")
    surf4, _ = f4.to_llm_surface(
        example_txt="A Labour government chose to sacrifice defence for welfare."
    )
    assert surf4 == "... to ____ [something] for [something]"
    assert "labour" not in surf4.lower()

    # 5. Dictionary somebody/something & sth/sb normalize cleanly; concrete nouns stay intact
    f5 = SlotFrame.from_symbolic_str("... ____ somebody/something with something")
    surf5, _ = f5.to_llm_surface()
    assert surf5 == "... ____ [something/someone] with [something]"

    f6 = SlotFrame.from_symbolic_str("... to ____ curiosity")
    surf6, _ = f6.to_llm_surface(example_txt="A Labour government chose to sacrifice defence.")
    assert surf6 == "... to ____ curiosity"


def test_slot_frame_to_llm_surface_aux_agreement():
    f_have = SlotFrame.from_symbolic_str("... have ____ over time")
    surf, notes = f_have.to_llm_surface()
    assert surf == "... have ____ over time"
    assert any("plural subject" in n for n in notes)


def test_wordnet_abstract_slot_classification():
    from librarian.linguistics import LinguisticEngine
    assert LinguisticEngine._classify_abstract_slot_category(["confidence"]) == ("feeling/state", "feeling_state")
    assert LinguisticEngine._classify_abstract_slot_category(["problem"]) == ("problem/issue", "problem_issue")
    assert LinguisticEngine._classify_abstract_slot_category(["funds"]) == ("funds/resources", "funds_resources")
    assert LinguisticEngine._classify_abstract_slot_category(["negotiation"]) == ("process/activity", "process_activity")


def test_patient_ontology_no_forced_the_on_poss_uncountable_or_plural():
    from librarian.linguistics import LinguisticEngine
    slot_conf = LinguisticEngine._extract_verb_patient_ontology(
        word="corrode",
        canonical_pos="verb",
        target_entry=None,
        locked_sense=None,
        definition="to gradually make something weaker",
        authentic_example="Corruption has corroded our confidence in the police force.",
    )
    assert slot_conf is not None
    assert slot_conf["exemplars"][0] == "confidence"

    slot_plural = LinguisticEngine._extract_verb_patient_ontology(
        word="ignore",
        canonical_pos="verb",
        target_entry=None,
        locked_sense=None,
        definition="to pay no attention to something",
        authentic_example="They ignored his warnings.",
    )
    assert slot_plural is not None
    assert slot_plural["exemplars"][0] == "warnings"

    slot_sg = LinguisticEngine._extract_verb_patient_ontology(
        word="express",
        canonical_pos="verb",
        target_entry=None,
        locked_sense=None,
        definition="to state what you think",
        authentic_example="She expressed her opinion.",
    )
    assert slot_sg is not None
    assert slot_sg["exemplars"][0] == "the opinion"


def test_slot_frame_to_llm_surface_possessive_placeholder_and_exert_collision():
    from librarian.linguistics import LinguisticEngine
    f_poss = SlotFrame.from_symbolic_str("... ____ someone's displeasure")
    surf, notes = f_poss.to_llm_surface()
    assert surf == "... ____ [someone's] displeasure"
    assert "[[" not in surf
    assert any("never write literal 'someone's'" in n for n in notes)

    for raw, expected in [
        ("... ____ somebody's mind", "... ____ [someone's] mind"),
        ("... ____ sb's eye", "... ____ [someone's] eye"),
        ("... come to ____ one's aid", "... come to ____ [someone's] aid"),
        ("... ____ their hats to [something]", "... ____ their hats to [something]"),
        ("... ____ your hat", "... ____ your hat"),
    ]:
        s_out, _ = SlotFrame.from_symbolic_str(raw).to_llm_surface()
        assert s_out == expected

    cands, _ = LinguisticEngine.get_construction_contrast_distractors(
        "exert", pos="verb", context_anchor="pressure", anchor_type="lv_triad"
    )
    assert "exercise" not in cands
    assert "impose" not in cands
    is_dk, _ = LinguisticEngine.double_key_collision("exert", "exercise", pos="verb")
    assert is_dk is True


def test_adj_quote_unattested_noun_falls_back_to_five_source():
    from pathlib import Path
    from librarian.linguistics import LinguisticEngine
    p = Path("wiki/Book_4_Unit_6_Section_A/extractions/Book_4_Unit_6_Section_A_vocabulary.md")
    if not p.exists():
        pytest.skip("Book_4_Unit_6_Section_A_vocabulary.md not present")
    skels = LinguisticEngine.build_precomputed_target_skeletons(p.read_text(), target_count=20, passage_level="B2")
    c_skel = next((s for s in skels if s.get("target_word", "").lower() == "controversial"), None)
    assert c_skel is not None
    assert "uranium" not in str(c_skel.get("cloze_slot_frame") or "").lower()

    m_skel = next((s for s in skels if s.get("target_word", "").lower() == "monopoly"), None)
    if m_skel is not None:
        frame_str = str(m_skel.get("cloze_slot_frame") or "").lower()
        assert "each ____" not in frame_str
        assert "____ of power" in frame_str or "have a ____ on" in frame_str
        m_opts = {o.lower() for o in m_skel.get("prescribed_options") or []}
        assert "ascendant" not in m_opts
        # All options must start with consonant when indefinite article 'a' could precede the blank
        for opt in m_opts:
            assert opt[0] not in "aeiou", f"Vowel initial option '{opt}' causes article leakage"

    l_skel = next((s for s in skels if s.get("target_word", "").lower() == "lump"), None)
    assert l_skel is not None
    assert "____ of" in str(l_skel.get("cloze_slot_frame") or l_skel.get("cloze_frame_prototype") or "").lower()
    l_opts = {o.lower() for o in l_skel.get("prescribed_options") or []}
    assert "banana" not in l_opts
    assert "massif" not in l_opts


def test_adverb_functional_classes_and_transitive_verb_fallback_frame():
    from librarian.linguistics import LinguisticEngine
    items = [
        {
            "word": "certainly",
            "pos": "adv",
            "definition": "[spoken] used to agree or give your permission",
            "quote": "'You certainly did give me a surprise!' said the vicar.",
        },
        {
            "word": "fortunately",
            "pos": "adv",
            "definition": "happening because of good luck",
            "quote": "Fortunately, the train arrived on time.",
        },
        {
            "word": "generously",
            "pos": "adv",
            "definition": "in a generous way",
            "quote": "He generously gave all his spare money to the shelter.",
        },
    ]
    skels = LinguisticEngine.build_precomputed_target_skeletons(items, passage_level="B1")
    by_word = {s["target_word"].lower(): s for s in skels}

    assert by_word["certainly"]["anchor_type"] == "sentence_adv"
    assert by_word["certainly"]["cloze_slot_frame"] == "... will ____ [verb phrase]"
    assert "... give ____" not in by_word["certainly"]["cloze_slot_frame"]

    assert by_word["fortunately"]["anchor_type"] == "discourse"
    assert by_word["fortunately"]["cloze_slot_frame"] == "____, ..."

    # Authentic example 'Please give generously to the refugee fund.' uses intransitive 'give'
    assert by_word["generously"]["cloze_slot_frame"] == "... give ____"

    # When fallback runs with a strictly transitive verb anchor (no example), it must emit '... repair [sth] ____'
    from librarian.linguistics_core.quiz_skeleton_context import SkeletonContext
    nlp = LinguisticEngine._get_nlp() if hasattr(LinguisticEngine, "_get_nlp") else None
    ctx = SkeletonContext(
        w="carefully",
        w_lower="carefully",
        raw_w_item="carefully",
        raw_pos="adv",
        canonical_pos="adv",
        it={"word": "carefully", "pos": "adv", "definition": "with attention", "quote": "He carefully repaired the clock."},
        final_target="carefully",
        anchor="repair",
        anchor_type="modifies_verb",
        anchor_source="quote",
        final_options=["carefully", "loudly", "brightly", "heavily"],
        correct_answer_index=0,
        dist_list=["loudly", "brightly", "heavily"],
        dist_str="loudly, brightly, heavily",
        skeleton_definition="with attention",
    )
    res = LinguisticEngine._assemble_skeleton_micro_task(ctx, set(), set(), nlp)
    assert res is not None
    assert res["cloze_slot_frame"] != "... repair ____"
    assert res["cloze_slot_frame"] != "... folded ____"
    assert any(tok in res["cloze_slot_frame"] for tok in ("[sth]", "something", "letter", "clock"))


def test_post_wsd_isolation_wall_ignores_quote_in_slot_frame():
    f_inf = SlotFrame.from_symbolic_str("... ____ to do [sth]")
    surf_inf, _ = f_inf.to_llm_surface(
        example_txt="",
        skeleton={"quote": "They decided to demolish the old barn."},
    )
    assert surf_inf == "... ____ to"
    assert "demolish" not in surf_inf

    f_ger = SlotFrame.from_symbolic_str("... ____ [doing sth]")
    surf_ger, _ = f_ger.to_llm_surface(
        example_txt="",
        skeleton={"quote": "She avoided mentioning the incident."},
    )
    assert "mentioning" not in surf_ger
    assert surf_ger == "... ____ [action in -ing form]"


def test_principle2_pattern_first_projection():
    from librarian.linguistics import LinguisticEngine

    # 1. Finite-ize leading `be` (prevents raw `be` and noun ambiguity)
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "be subject to something", "subject", "subject", "adj"
        )
        == "... is ____ to [something]"
    )
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "be absorbed in something", "absorbed", "absorb", "verb", verb_form_tag="VBN"
        )
        == "... is ____ in [something]"
    )

    # 2. Verbs with open slots & possessives
    urge_fr = LinguisticEngine._project_dictionary_pattern_to_frame(
        "urge somebody to do something", "urged", "urge", "verb"
    )
    assert urge_fr == "... ____ [someone] to do [sth]"
    urge_surf, _ = SlotFrame.from_symbolic_str(urge_fr).to_llm_surface(example_txt="")
    assert urge_surf == "... ____ [someone] to"

    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "sacrifice something for something", "sacrifice", "sacrifice", "verb"
        )
        == "... ____ [something] for [something]"
    )
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "catch somebody's eye", "catch", "catch", "verb"
        )
        == "... ____ [someone's] eye"
    )

    # 3. Gloss stripping, slash first-option, etc stripping, adverb pattern
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "fall into abeyance (=no longer be used)", "abeyance", "abeyance", "noun"
        )
        == "... fall into ____"
    )
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "abortive attempt/effort", "abortive", "abortive", "adj"
        )
        == "... ____ attempt"
    )
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "abstract idea/concept etc", "abstract", "abstract", "adj"
        )
        == "... ____ idea"
    )
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "acutely aware/conscious (of/that)", "acutely", "acutely", "adv"
        )
        == "... ____ aware"
    )

    # 4. Pre-projection skip guards (must return None without blind deletion)
    assert LinguisticEngine._project_dictionary_pattern_to_frame("abandoned ... attempt", "abandoned", "abandon", "adj") is None
    assert LinguisticEngine._project_dictionary_pattern_to_frame("away", "absent", "absent", "adj") is None
    assert LinguisticEngine._project_dictionary_pattern_to_frame("is short for", "abbreviation", "abbreviation", "noun") is None
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "absurdly low/high Prices seem absurdly low to Western tourists.", "absurdly", "absurdly", "adv"
        )
        is None
    )
    assert LinguisticEngine._project_dictionary_pattern_to_frame("eye for an eye", "eye", "eye", "noun") is None


def test_principle3_complete_slicing_and_readonly_assertion_gate():
    from librarian.linguistics import LinguisticEngine

    # 1. Principle 3B Read-Only Assertion Gate: reject unnormalized artifacts & slice-level cognates
    for bad_frame, target, pos in [
        ("... abandoned ... ____", "attempt", "noun"),
        ("... fall into ____ (=unused)", "abeyance", "noun"),
        ("... ____ attempt/effort", "abortive", "adj"),
        ("... be ____ to [something]", "subject", "adj"),
        ("... achieve his ____", "achievement", "noun"),
    ]:
        ok, reasons = LinguisticEngine.validate_cloze_slot_frame_roundtrip(bad_frame, target, pos)
        assert not ok, f"Expected reject for {bad_frame!r}, got ok=True"
        assert reasons

    for good_frame, target, pos in [
        ("... ____ [something] upon [someone]", "urged", "verb"),
        ("... is ____ to [something]", "subject", "adj"),
        ("... ____ [someone's] eye", "catch", "verb"),
        ("In all ____, ...", "likelihood", "noun"),
    ]:
        ok, reasons = LinguisticEngine.validate_cloze_slot_frame_roundtrip(good_frame, target, pos)
        assert ok, f"Expected pass for {good_frame!r}, got reasons={reasons}"

    # 2. Principle 3A Complete Fallback Slicing: copula/predicate & parenthetical PP preservation
    fr_avail = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="Rooms are offered subject to availability.",
        final_target="availability",
        base_word="availability",
        canonical_pos="noun",
    )
    assert fr_avail == "... are offered subject to ____"

    fr_change = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="Prices are subject to change.",
        final_target="change",
        base_word="change",
        canonical_pos="noun",
    )
    assert fr_change == "... are subject to ____"

    fr_lik = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="If I refused, it would in all likelihood mean I'd lose my job.",
        final_target="likelihood",
        base_word="likelihood",
        canonical_pos="noun",
    )
    assert fr_lik == "In all ____, ..."


def test_main_entry_over_lla_and_three_slicing_guards():
    import json
    import sqlite3
    from pathlib import Path
    from librarian.linguistics import LinguisticEngine

    # 1. Main-entry finite sentence must outrank language_activator (e.g. impatient)
    db_path = Path("librarian/data/pedlex.db")
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT data_json FROM ldoce WHERE word='impatient'").fetchone()
        conn.close()
        if row:
            d = json.loads(row[0])
            s0 = (d.get("senses") or [None])[0]
            win_ex, _, win_tier = LinguisticEngine.select_optimal_five_source_example(
                "impatient", "impatient", "adj", d, s0, 0
            )
            assert win_tier == "sense_example"
            assert any(k in (win_ex or "") for k in ("growing impatient with", "impatient gesture"))

    # 2. innovation: never slice truncated hyphenated compound plural subject into '... the kids is a(n) ____'
    fr_innov = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="The kids-only Internet service is a great innovation which will help parents control their children's access to the Internet.",
        final_target="innovation",
        base_word="innovation",
        canonical_pos="noun",
    )
    assert fr_innov is None or "kids" not in fr_innov.lower()
    ok_kids, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... the kids is a(n) ____", "innovation", "noun"
    )
    assert not ok_kids

    # 3. emergence: never freeze PROPN ('Japan') into pobj_phrase
    fr_emerge = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="the emergence of Japan as a world leader",
        final_target="emergence",
        base_word="emergence",
        canonical_pos="noun",
    )
    assert fr_emerge == "... the ____ of"

    # 4. intersection: never emit truncated vague pronominal 'is one'
    fr_inter = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="The intersection is one of the busiest in the city.",
        final_target="intersection",
        base_word="intersection",
        canonical_pos="noun",
    )
    assert fr_inter is None or "is one" not in fr_inter.lower()


def test_batch2_root_causes_wander_pavement_annoyance():
    from librarian.linguistics import LinguisticEngine

    # 1. wander: active verb must never place Patient ('the streets') in subject position or leak "'ll"
    fr_wander = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="I'll wander around the mall for half an hour.",
        final_target="wander",
        base_word="wander",
        canonical_pos="verb",
        patient_ontology_slot="[physical person or concrete object, e.g. the streets / the corridor]",
    )
    assert fr_wander is not None
    assert "streets" not in fr_wander.lower()
    assert "'ll" not in fr_wander

    # 2. pavement: quantifier 'most' must never become '... on a most ____'
    fr_pave = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="A Great Tightness lies on most pavements unleashing itself round all passing ankles.",
        final_target="pavement",
        base_word="pavement",
        canonical_pos="noun",
    )
    assert fr_pave is None or "a most" not in fr_pave.lower()
    ok_most, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... on a most ____", "pavement", "noun"
    )
    assert not ok_most

    # 3. annoyance: verbless 'NOUN + a(n) + NOUN' rejected by 3B, while valid example slice succeeds
    ok_ann, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... traffic a(n) ____", "annoyance", "noun"
    )
    assert not ok_ann
    fr_ann = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="Alan found the constant noise of the traffic an annoyance.",
        final_target="annoyance",
        base_word="annoyance",
        canonical_pos="noun",
    )
    assert fr_ann == "... found [something] an ____"


def test_adj_in_and_adv_prep_double_key_guards():
    from librarian.linguistics import LinguisticEngine

    is_dk_adj, kind_adj = LinguisticEngine.double_key_collision(
        "conventional", "traditional", anchor="in", anchor_type="prep", pos="adj"
    )
    assert is_dk_adj is True
    assert kind_adj == "double_key_prep"

    is_dk_adv, kind_adv = LinguisticEngine.double_key_collision(
        "independently", "separately", anchor="of", anchor_type="prep", pos="adv"
    )
    assert is_dk_adv is True
    assert kind_adv in ("double_key_prep", "double_key_slot")


def test_vbn_active_object_no_passive_was_and_pronoun_only_frame_rejected():
    from librarian.linguistics import LinguisticEngine

    # 1. VBN verb with direct open-slot object must get active 'has ____', never passive 'was ____'
    surf_active, _ = SlotFrame.from_symbolic_str("... ____ [something] for [something]").to_llm_surface(
        example_txt="The meeting was rescheduled for Friday.",
        skeleton={"verb_form_tag": "VBN", "target_word": "rescheduled"},
    )
    assert surf_active == "... has ____ [something] for [something]"

    # 2. VBN passive agent frame without direct object keeps passive 'was ____'
    surf_passive, _ = SlotFrame.from_symbolic_str("... ____ by the team").to_llm_surface(
        example_txt="The anomaly was discovered by researchers.",
        skeleton={"verb_form_tag": "VBN", "target_word": "discovered"},
    )
    assert surf_passive == "... was ____ by the team"

    # 3. Bare pronoun-only frame ('... you ____') rejected across all POS including phrase
    ok_pron, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... you ____", "peace of mind", "phrase"
    )
    assert not ok_pron


def test_microtask_audit_verified_bugs():
    import re
    from librarian.linguistics import LinguisticEngine

    # 1. 'on the job' (sense_idx=None in lookup_ldoce_phrase) must not raise TypeError
    sks = LinguisticEngine.build_precomputed_target_skeletons(
        [
            {
                "word": "on the job",
                "pos": "set phrase",
                "definition": "while working at a job",
                "quote": "He learned his skills on the job.",
            }
        ],
        target_count=1,
    )
    assert isinstance(sks, list)

    # 2. Apostrophe inside [someone's] must not break Fit-into-frame stripping
    stripped = re.sub(
        r"^Fit into (?:frame\s+'.+?'\.|the Required Stem Frame above\.)\s*",
        "",
        "Fit into frame '... with [someone's] ____'. Keep it natural.",
    ).strip()
    assert stripped == "Keep it natural."

    # 3. Modal + 'be' passive ('will be commercialized') preserves 'will be', never bare 'launches be'
    fr_comm = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="Some space launches will be commercialized in the next decade.",
        final_target="commercialized",
        base_word="commercialize",
        canonical_pos="verb",
        verb_form_tag="VBN",
    )
    assert fr_comm is not None
    assert "will be" in fr_comm.lower()


def test_findings_systemic_fixes():
    import json
    import sqlite3
    from pathlib import Path
    from librarian.linguistics import LinguisticEngine

    # 1. [usually plural] usage tag must NOT suppress pluralization on singular headwords
    assert LinguisticEngine.is_morphological_plural_noun("headlight") is False
    assert LinguisticEngine.is_morphological_plural_noun("stocking") is False
    assert LinguisticEngine.is_morphological_plural_noun("goody") is False
    assert LinguisticEngine.is_morphological_plural_noun("headlights") is True
    assert LinguisticEngine.is_morphological_plural_noun("children") is True

    # 2. Grammar extraction composite uniqueness (quote + pattern_formula) passes _score_uniqueness
    src_p = Path("wiki/NCE_Book_3_Lesson_06/sources/NCE_Book_3_Lesson_06.md")
    if src_p.exists():
        from librarian.evaluator_core.scorer_uniqueness import _score_uniqueness
        g_items = LinguisticEngine.extract_deterministic_grammar(src_p.read_text(encoding="utf-8"))
        earned, flags = _score_uniqueness(g_items, "grammar")
        assert earned == 20.0
        assert flags == []

    # 3. Contiguous pre-nominal modifier subtrees preserved & locative 'in' + PROPN dropped
    fr_raid = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="The police accused the woman of planning a huge armed bank raid in Scotland.",
        final_target="raid",
        base_word="raid",
        canonical_pos="noun",
    )
    assert fr_raid == "... plan a huge armed bank ____"

    # 3b. Nested compound, hyphenated compound, and coordinated adjectives remain contiguous
    fr_sys = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="They installed an advanced automated early warning system.",
        final_target="system",
        base_word="system",
        canonical_pos="noun",
    )
    assert fr_sys == "... installed an advanced automated early warning ____"

    fr_res = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="She conducts cutting-edge clinical cancer research.",
        final_target="research",
        base_word="research",
        canonical_pos="noun",
    )
    assert fr_res == "... conduct cutting-edge clinical cancer ____"

    fr_close = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="She had never had the physical or emotional closeness that she needed.",
        final_target="closeness",
        base_word="closeness",
        canonical_pos="noun",
    )
    assert fr_close == "... had the physical or emotional ____"

    # 4. Rich main-entry noun NP fragment ('an armed raid on a shop in Glasgow') retained over LLA
    db_path = Path("librarian/data/pedlex.db")
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT data_json FROM ldoce WHERE word='raid'").fetchone()
        conn.close()
        if row:
            d = json.loads(row[0])
            s2 = d["senses"][2]
            win_ex, _, win_tier = LinguisticEngine.select_optimal_five_source_example(
                "raid", "raid", "noun", d, s2, 2
            )
            assert win_tier != "language_activator"
            assert "armed raid" in (win_ex or "").lower()


def test_audit_double_key_and_studio_prefix_fixes():
    import json
    import sqlite3
    from pathlib import Path
    from librarian.linguistics import LinguisticEngine

    # 1. Polysemous Oxford Thesaurus synonym blindspot ('scramble' vs 'scurry' under 'into')
    dk1, kind1 = LinguisticEngine.double_key_collision(
        "scramble", "scurry", anchor="into", anchor_type="prep", pos="verb"
    )
    assert dk1 is True
    assert kind1 in ("double_key_prep", "double_key_slot")

    dk2, kind2 = LinguisticEngine.double_key_collision(
        "scrambled", "scurried", anchor="into", anchor_type="prep", pos="verb"
    )
    assert dk2 is True
    assert kind2 in ("double_key_prep", "double_key_slot")

    # 2. Broadcast stage-direction prefix ('Read in studio ') stripped from LDOCE examples
    db_path = Path("librarian/data/pedlex.db")
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT data_json FROM ldoce WHERE word='raid'").fetchone()
        conn.close()
        if row:
            d = json.loads(row[0])
            s2 = d["senses"][2]
            win_ex, _, _ = LinguisticEngine.select_optimal_five_source_example(
                "raid", "raid", "noun", d, s2, 2
            )
            assert not (win_ex or "").lower().startswith("read in studio")

    # 3. Clean non-redundant notes: Sense Guard (raid sense 2), oxford_topic verb transitivity (scrambled into), and no stale Polarity/Semantic Guard boilerplate
    v_p = Path("wiki/NCE_Book_3_Lesson_06/extractions/NCE_Book_3_Lesson_06_vocabulary.md")
    if v_p.exists():
        skels = LinguisticEngine.build_precomputed_target_skeletons(
            v_p.read_text(encoding="utf-8"), target_count=15, multi_word_ratio=0.2
        )
        by_t = {s.get("target_word"): s for s in skels}
        if "upstairs" in by_t:
            mt_up = by_t["upstairs"].get("micro_task") or ""
            assert "Polarity Guard" not in mt_up
            assert "downstairs" in (by_t["upstairs"].get("prescribed_options") or [])
        if "raid" in by_t:
            assert "Sense Guard" in (by_t["raid"].get("micro_task") or "")
        if "scrambled" in by_t:
            opts = set(by_t["scrambled"].get("prescribed_options") or [])
            assert not (opts & {"chopped", "grilled", "flavoured"})
        if "busily" in by_t:
            assert "Semantic Exclusion Guard" not in (by_t["busily"].get("micro_task") or "")

    # 4. 1st/2nd-person possessives ('my'/'your'/'our') generalized to '[someone's]' in single-noun frames
    fr_hl = LinguisticEngine.derive_cloze_slot_frame_from_example(
        example_text="Suddenly, a figure appeared in my headlights.",
        final_target="headlights",
        base_word="headlight",
        canonical_pos="noun",
    )
    assert fr_hl == "... in [someone's] ____"


def test_pedlex_plural_noun_headword_and_pattern_fixes():
    from librarian.linguistics import LinguisticEngine

    # 1. Independent PedLex plural-noun headwords ('remains', 'belongings', 'surroundings', 'goods')
    ex_rem = LinguisticEngine.mine_vocabulary_skeletons(
        "They examined the remains and John got all his money back.",
        target_count=10,
    )
    by_w_rem = {it["word"]: it for it in ex_rem}
    assert "remains" in by_w_rem
    assert by_w_rem["remains"]["part_of_speech"] == "noun"
    assert "remain" not in by_w_rem

    ex_pl = LinguisticEngine.mine_vocabulary_skeletons(
        "She packed all her belongings and moved to quiet surroundings to sell luxury goods.",
        target_count=10,
    )
    by_w_pl = {it["word"]: it for it in ex_pl}
    for pw in ("belongings", "surroundings", "goods"):
        assert pw in by_w_pl
        assert by_w_pl[pw]["part_of_speech"] == "noun"

    # 2. Both 'remains' (noun) and 'remain' (verb) preserved when both appear in the same passage
    ex_both = LinguisticEngine.mine_vocabulary_skeletons(
        "The ancient remains still remain untouched in the valley.",
        target_count=10,
    )
    by_w_both = {it["word"]: it for it in ex_both}
    assert "remains" in by_w_both and by_w_both["remains"]["part_of_speech"] == "noun"
    assert "remain" in by_w_both and by_w_both["remain"]["part_of_speech"] == "verb"

    # 3. 'savings' locks to the [plural] money sense on singular headword 'saving'
    sav_ent = LinguisticEngine.get_ldoce_entry("saving")
    if sav_ent:
        s_idx = LinguisticEngine._lock_sense(
            sav_ent,
            quote="He spent all his life savings on a small cottage.",
            target_pos="noun",
        )
        assert s_idx is not None
        assert "money" in (sav_ent["senses"][s_idx].get("definition") or "").lower()

    # 4. 'So long as' conditional clause must NOT be misclassified as Comparative Manner ('As + [Clause]')
    g_so_long = LinguisticEngine.extract_deterministic_grammar(
        "'So long as there's something to identify, we will give people their money back,' said a spokeswoman for the Bank."
    )
    assert g_so_long
    assert g_so_long[0]["category"] == "Logic & Stance"
    assert "so long as" in g_so_long[0]["pattern_formula"].lower()
    assert "Comparative Manner" not in g_so_long[0].get("syntax_topic", "")


def test_regular_plural_nouns_and_amod_participle_exact_headword_guard():
    from librarian.linguistics import LinguisticEngine

    # Regular plural nouns whose PedLex lookup falls back to a singular headword
    # must be lemmatized to singular rather than kept as plural surface forms.
    ex_reg = LinguisticEngine.mine_vocabulary_skeletons(
        "Unlike some other insect eaters, beasts, flocks, herds, and enemies cannot destroy our crops.",
        target_count=12,
    )
    by_w_reg = {it["word"]: it for it in ex_reg}
    for sing, plur in (("eater", "eaters"), ("beast", "beasts"), ("flock", "flocks"), ("herd", "herds"), ("enemy", "enemies")):
        assert sing in by_w_reg, f"Expected singular lemma {sing!r}, got {sorted(by_w_reg)}"
        assert plur not in by_w_reg, f"Unexpected plural surface {plur!r} in {sorted(by_w_reg)}"

    # Participial amod whose PedLex lookup falls back to base verb/adj ('freed' -> 'free')
    # must not be kept as 'freed', while true participial adjectives ('crowded', 'dried') remain intact.
    ex_amod = LinguisticEngine.mine_vocabulary_skeletons(
        "The freed prisoner walked through the crowded street past dried flowers.",
        target_count=10,
    )
    by_w_amod = {it["word"]: it for it in ex_amod}
    assert "freed" not in by_w_amod
    assert "crowded" in by_w_amod
    assert "dried" in by_w_amod


def test_adverb_clause_anchor_and_comparative_rbr_exclusion():
    from librarian.linguistics import LinguisticEngine
    from librarian.linguistics_core.quiz_frames_slot_slicing import _SlotSlicingContext

    sent = (
        "Women in these jobs are paid less precisely because "
        "most of the jobs are held by women rather than men."
    )
    frame_plain = LinguisticEngine.derive_cloze_slot_frame_from_example(
        sent, "precisely", "precisely", "adv"
    )
    frame_pat = LinguisticEngine.derive_cloze_slot_frame_from_example(
        sent, "precisely", "precisely", "adv", best_pattern="precisely because"
    )
    assert frame_plain == "... ____ because"
    assert frame_pat == "... ____ because"

    # pattern_anchor_bounds must not self-reject SCONJ/CCONJ anchors like 'because'
    nlp = LinguisticEngine.get_spacy()
    if nlp is not None:
        doc = nlp(sent)
        ctx = _SlotSlicingContext(
            engine_cls=LinguisticEngine,
            nlp=nlp,
            doc=doc,
            ex_clean=sent,
            ft_low="precisely",
            bw_low="precisely",
            t_forms={"precisely"},
            canonical_pos="adv",
            anchor=None,
            anchor_type=None,
            is_copula_adj=False,
            is_attributive_only_adj=False,
            is_plural_noun=False,
            is_pure_uncountable_target=False,
            is_target_strictly_countable=False,
            is_singular_only_noun=False,
            has_mixed_vc_initials=False,
            has_uncountable_contrast_foil=False,
            verb_form_tag=None,
            forbidden_words=None,
            patient_ontology_slot=None,
            best_pattern="precisely because",
            t_start_i=7,
            t_end_i=8,
            t_tok=doc[7],
        )
        assert ctx.pattern_anchor_bounds() == (7, 9)

    # Comparative RBR ('less' / 'more') before an adverb must not yield '... less ____' or '... more ____'
    for comp_sent in (
        "She spoke less carefully during the second interview.",
        "He reacted more calmly when the alarm sounded.",
    ):
        adv_word = "carefully" if "carefully" in comp_sent else "calmly"
        comp_word = "less" if "less" in comp_sent else "more"
        frame_comp = LinguisticEngine.derive_cloze_slot_frame_from_example(
            comp_sent, adv_word, adv_word, "adv"
        )
        if frame_comp:
            assert f"{comp_word} ____" not in frame_comp.lower(), frame_comp


def test_possessive_collocations_preserve_noun_possessive_instead_of_their():
    from librarian.linguistics import LinguisticEngine
    from librarian.linguistics_core.quiz_frames_slot_slicing import _SlotSlicingContext

    nlp = LinguisticEngine.get_spacy()
    assert nlp is not None

    for sent, head_word, expected_poss in (
        ("The report's findings were published yesterday.", "findings", "the report's"),
        ("A child's early development depends on care.", "development", "a child's"),
    ):
        doc = nlp(sent)
        head_tok = next(t for t in doc if t.text.lower() == head_word)
        poss_tok = next(t for t in head_tok.children if t.dep_ == "poss")
        ctx = _SlotSlicingContext(
            engine_cls=LinguisticEngine,
            nlp=nlp,
            doc=doc,
            ex_clean=sent,
            ft_low=head_word,
            bw_low=head_word,
            t_forms={head_word},
            canonical_pos="noun",
            anchor=None,
            anchor_type=None,
            is_copula_adj=False,
            is_attributive_only_adj=False,
            is_plural_noun=False,
            is_pure_uncountable_target=False,
            is_target_strictly_countable=False,
            is_singular_only_noun=False,
            has_mixed_vc_initials=False,
            has_uncountable_contrast_foil=False,
            verb_form_tag=None,
            forbidden_words=None,
            patient_ontology_slot=None,
            t_tok=head_tok,
        )
        assert ctx.normalize_det(poss_tok.text, det_tok_obj=poss_tok) == expected_poss
        assert ctx.normalize_det("report's") == "report's"

    doc_person = nlp("John's initiative helped the entire project.")
    init_tok = next(t for t in doc_person if t.text.lower() == "initiative")
    john_tok = next(t for t in init_tok.children if t.dep_ == "poss")
    if john_tok.ent_type_ == "PERSON":
        ctx_p = _SlotSlicingContext(
            engine_cls=LinguisticEngine,
            nlp=nlp,
            doc=doc_person,
            ex_clean=doc_person.text,
            ft_low="initiative",
            bw_low="initiative",
            t_forms={"initiative"},
            canonical_pos="noun",
            anchor=None,
            anchor_type=None,
            is_copula_adj=False,
            is_attributive_only_adj=False,
            is_plural_noun=False,
            is_pure_uncountable_target=False,
            is_target_strictly_countable=False,
            is_singular_only_noun=False,
            has_mixed_vc_initials=False,
            has_uncountable_contrast_foil=False,
            verb_form_tag=None,
            forbidden_words=None,
            patient_ontology_slot=None,
            t_tok=init_tok,
        )
        assert ctx_p.det_surface(john_tok, head_tok=init_tok) == "[someone's]"

    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "The company's profit rose sharply after the reform.",
        "profit",
        "profit",
        "noun",
    )
    if frame:
        assert "their" not in frame.lower(), frame



