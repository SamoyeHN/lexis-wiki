"""
Neuro-symbolic regression tests for Book 3 Units 1-6 semantic, metadata,
collocation/example, and grammar extraction quality fixes.
"""

import pytest
from librarian.linguistics import LinguisticEngine as LE
from librarian.processor import WikiProcessor


def test_british_cross_reference_sizeable_and_derived_projection():
    """Module 1: British cross-reference spelling redirect ('sizeable' -> 'sizable')
    and strict derived exclusion ('weightlessness', 'furiously' do not scavenge base-word senses)."""
    # 1. 'sizeable' redirects to 'sizable' and gets genuine adjective definition & examples
    e_size = LE.get_ldoce_entry("sizeable")
    assert e_size is not None and e_size.get("senses")
    s0 = e_size["senses"][0]
    assert "fairly large" in s0.get("definition", "").lower()
    assert s0.get("examples")

    # 2. Run-on derived entries ('weightlessness', 'furiously') have kind='derived' and do not project base-word senses
    e_weight = LE.get_ldoce_entry("weightlessness")
    assert e_weight is not None and e_weight.get("kind") == "derived"
    assert not any("floating in space or water" in s.get("definition", "").lower() for s in e_weight.get("senses", []))

    e_fur = LE.get_ldoce_entry("furiously")
    assert e_fur is not None and e_fur.get("kind") == "derived"
    assert not any("very angry" in s.get("definition", "").lower() for s in e_fur.get("senses", []))


def test_tablet_sense_anchored_corpus_rescue_and_domain_wsd():
    """Module 1: 'tablet' locks to stone/wood/metal inscription sense and enforces strict sense-isolated example gate."""
    e_tab = LE.get_ldoce_entry("tablet")
    quote_tab = "The ancient laws were carved on stone tablets and displayed in the city center."
    idx_tab = LE._lock_sense(e_tab, quote=quote_tab, target_pos="noun")
    locked_tab = e_tab["senses"][idx_tab]
    assert "stone" in locked_tab.get("definition", "").lower()
    # Sense 2 ('tablet' = stone/clay slab) verifies aligned sense-isolated examples (never scavenging cross-sense pill/medicine examples)
    ex_tab = LE.ensure_distinct_example("tablet", "noun", "", quote_tab, sense=locked_tab)
    if ex_tab:
        assert any(w in ex_tab.lower() for w in ("stone", "clay", "tablets"))
        assert not any(w in ex_tab.lower() for w in ("pill", "medicine", "sleeping", "vitamin", "headache", "anaemia"))


def test_phrase_grounding_make_room_wind_up_take_back_train_for():
    """Module 1: Multi-word expression sense grounding and definition composition."""
    # 1. 'make room for [sth/sb]' composes a full verb phrase definition (not bare noun 'room')
    def_mr, src_mr, _ = LE.expression_definition_evidence(
        "make room for [sth/sb]",
        "We need to make room for the new equipment in the laboratory.",
    )
    assert def_mr.lower().startswith("to ")
    assert "space" in def_mr.lower()

    # 2. 'wind up' locks to end up / finish in a state or place, not wind up a watch
    cands_wu = LE.build_top_k_expression_candidates(
        "wind up",
        "If he keeps spending money like that, he will wind up in debt.",
        expr_type="phrasal verb",
    )
    assert cands_wu
    assert "watch" not in cands_wu[0]["definition"].lower()
    assert "machine" not in cands_wu[0]["definition"].lower()

    # 3. 'take [sb] back to [sth]' includes the memory/past-time sense in the Top-K symbolic candidate pool
    cands_tb = LE.build_top_k_expression_candidates(
        "take [sb] back to [sth]",
        "Hearing that old song always takes me back to my childhood summers.",
        expr_type="phrasal verb",
    )
    assert cands_tb
    assert any(
        any(w in c["definition"].lower() for w in ("remember", "past", "time", "memory"))
        for c in cands_tb
    )

    # 4. 'train for [sth/sb]' locks to sports preparation sense
    cands_tf = LE.build_top_k_expression_candidates(
        "train for [sth/sb]",
        "She has been training for the marathon for six months.",
        expr_type="collocation",
    )
    assert cands_tf
    assert "prepare" in cands_tf[0]["definition"].lower() or "sport" in cands_tf[0]["definition"].lower()


def test_vocab_card_enrichment_hygiene_and_grammar_box():
    """Module 2 & 3: Grammar Box stripping on attributive quotes, verb noun-unit pattern filtering,
    bare V-ing collocation filtering, and cross-sense collocation filtering."""
    # 1. Attributive noun modifier quote ('contentious issue') strips '[not before noun]' from Grammar Box
    e_cont = LE.get_ldoce_entry("contentious")
    s_cont = e_cont["senses"][0]
    enr_cont = LE.get_vocab_card_enrichment(
        "contentious",
        pos="adjective",
        definition=s_cont.get("definition", ""),
        quote="Water pricing remains a deeply contentious issue in the region.",
    )
    assert "[not before noun]" not in enr_cont.get("grammar_tag", "")
    assert "[not before noun]" not in enr_cont.get("grammar_usage", "")

    # 2. Verb card 'exile' filters out noun unit 'go into exile / be in exile' from Pattern
    e_exile = LE.get_ldoce_entry("exile")
    verb_senses = [s for s in e_exile.get("senses", []) if s.get("pos") == "verb"]
    if verb_senses:
        enr_exile = LE.get_vocab_card_enrichment(
            "exile",
            pos="verb",
            definition=verb_senses[0].get("definition", ""),
        )
        assert "in exile" not in enr_exile.get("pattern_note", "").lower()
        assert "into exile" not in enr_exile.get("pattern_note", "").lower()

    # 3. Thesaurus notes do not have trailing colons before —
    e_spec = LE.get_ldoce_entry("spectator")
    if e_spec and e_spec.get("senses"):
        enr_spec = LE.get_vocab_card_enrichment(
            "spectator",
            pos="noun",
            definition=e_spec["senses"][0].get("definition", ""),
        )
        assert ": —" not in enr_spec.get("thesaurus_note", "")


def test_grammar_gerund_subject_vs_fronted_participle_and_so_that():
    """Module 4: Subjectless copula + fronted VBG is classified as gerund_subject_nominalization,
    and purpose 'so that' is not misclassified as resultative 'so ... that'."""
    from librarian.grammar_patterns import GrammarPatternEngine

    nlp = LE.get_spacy()
    g_engine = GrammarPatternEngine.get_engine(nlp)
    # 1. Subjectless copula + fronted VBG ('Being on wheels also means having a tiny kitchen.')
    sent_ger = "That is why being on wheels also means having a tiny kitchen and very little storage space."
    doc_ger = nlp(sent_ger)
    matches_ger = g_engine.match_sentence(doc_ger)
    ids_ger = [m["pattern_id"] for m in matches_ger]
    assert "nonfinite_participial_adjunct" not in ids_ger
    prof_ger = LE.match_cobuild_grammar_profile(
        LE.generate_cobuild_formula(sent_ger, category="Information Packaging"),
        sent_ger,
        category="Information Packaging",
    )
    assert prof_ger["profile_key"] == "gerund_subject_nominalization"

    # 2. Purpose 'so that' ('... so that he could ...') is not matched as resultative 'so ... that'
    doc_purp = nlp("He spoke very slowly and clearly so that everyone in the hall could understand him.")
    matches_purp = g_engine.match_sentence(doc_purp)
    ids_purp = [m["pattern_id"] for m in matches_purp]
    assert "resultative_so_such_that" not in ids_purp


def test_book3_unit6_section_a_distractor_and_skeleton_fixes():
    """
    Regression tests for Book 3 Unit 6 Section A:
    1. Plural NNS countability gate ('subsidiaries' must never produce 'pharmas' or 'subsidences').
    2. Polysemous WordNet synset domain disambiguation ('loan' must never produce 'contraction' or 'synonym').
    3. Hypernym coordinate domain tightening ('slump' must never produce 'celibacy' or 'juncture').
    4. Slash-pattern modified_noun normalization ('regulatory body/authority/agency') and
       possessive placeholder preservation ('a roof over (one's) head' -> "a roof over one's head").
    """
    from librarian.linguistics import LinguisticEngine

    # 1. Plural noun countability & morphological gate
    assert not LinguisticEngine.can_pluralize_noun_distractor("pharma")
    assert not LinguisticEngine.can_pluralize_noun_distractor("subsidence")
    assert not LinguisticEngine.can_pluralize_noun_distractor("subspecies")
    assert LinguisticEngine.can_pluralize_noun_distractor("distributor")

    # 2. 'loan' (financial sense) must not match metalinguistic 'loanword' synset ('contraction', 'synonym')
    loan_dists = LinguisticEngine.generate_vocab_distractors(
        "loan",
        pos="noun",
        target_count=3,
        definition="an amount of money that you borrow from a bank etc.",
        quote="She took out a loan of 10,000 pounds.",
        context_anchor="of",
        anchor_type="prep",
    )
    assert "contraction" not in loan_dists
    assert "synonym" not in loan_dists
    assert any(w in loan_dists for w in ("overdraft", "credit", "load"))

    # 3. 'slump' (economic recession) must not pull mega-bucket grand-hypernym 'condition' -> 'celibacy'
    slump_dists = LinguisticEngine.generate_vocab_distractors(
        "slump",
        pos="noun",
        target_count=3,
        definition="a period when there is a big reduction in sales or business activity",
        quote="The country was in an economic slump.",
        context_anchor="economic",
        anchor_type="adj",
    )
    assert "celibacy" not in slump_dists
    assert "juncture" not in slump_dists
    assert "boom" in slump_dists

    # 4. 'a roof over (one's) head' normalization & phrase distractors
    roof_dists = LinguisticEngine.generate_phrase_distractors("a roof over one's head", count=3)
    assert len(roof_dists) == 3
    assert "a roof over your head" not in roof_dists
    assert "a roof over one's head" not in roof_dists
    assert all(d.startswith(("a ", "an ", "the ")) for d in roof_dists)
    # No two distractors should share the exact same 4-word prefix ('a mine of information ...')
    prefixes = [" ".join(d.split()[:-1]) for d in roof_dists]
    assert len(set(prefixes)) == len(prefixes)

    # 5. End-to-end skeleton check for 'subsidiaries', 'regulatory', and "a roof over (one's) head"
    items = [
        {
            "word": "subsidiary",
            "part_of_speech": "noun",
            "definition": "a company that is owned or controlled by another larger company",
            "quote": "Many foreign subsidiaries operate in the region.",
        },
        {
            "word": "regulatory",
            "part_of_speech": "adjective",
            "definition": "having the purpose of controlling an activity or process, especially by means of rules",
            "quote": "The plan must be approved by the regulatory authority.",
        },
        {
            "word": "a roof over (one's) head",
            "part_of_speech": "idiom",
            "definition": "a place to live",
            "quote": "At least we have a roof over our heads.",
        },
    ]
    skeletons = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=3)
    skeleton_md = str(skeletons)
    assert "pharmas" not in skeleton_md
    assert "subsidences" not in skeleton_md
    reg_skel = next(s for s in skeletons if s["target_word"] == "regulatory")
    assert "body/authority/agency" not in reg_skel["micro_task"]
    assert "____ authority" in reg_skel["micro_task"]
    assert "a roof over his head" in skeleton_md


def test_possessive_idiom_whole_preservation_and_pronoun_tense_sync():
    """
    Whole-Idiom Preservation + Concrete Possessive Pronoun & Tense Synchronization:
    - Idioms with internal `one's` slots keep the entire idiom in `options` (no single-word splitting that destroys idiomatic meaning).
    - All 4 options synchronize `one's` to a concrete 3rd-person possessive (`her`/`his`/`their`/`its`) and synchronize leading verb inflection (`VBD`/`VBZ`/`VB`).
    - Strategy A2 never returns truncated phrasal-verb prefixes (`keep one's hands`, `let one's guard`), near-synonym double-keys (`do one's best` vs `do one's utmost`, `turn one's mind to` vs `turn one's attention to`), or undignified idioms (`pick one's nose`).
    """
    from librarian.linguistics import LinguisticEngine
    items = [
        {
            "word": "come to one's aid",
            "part_of_speech": "idiom",
            "definition": "to help someone who is in trouble or difficulty",
            "quote": "Friends came to her aid.",
        },
        {
            "word": "a roof over one's head",
            "part_of_speech": "idiom",
            "definition": "a place to live",
            "quote": "Struggling for years to make ends meet and keep a roof over their heads.",
        },
        {
            "word": "come into one's mind",
            "part_of_speech": "idiom",
            "definition": "if an idea or thought comes into your mind, you suddenly think of it",
            "quote": "Then a story she had heard as a child came into her mind.",
        },
        {
            "word": "turn one's attention to",
            "part_of_speech": "collocation",
            "definition": "to begin to think about, deal with, or look at something else",
            "quote": "He then turned his attention to the financial crisis.",
        },
        {
            "word": "do one's utmost",
            "part_of_speech": "collocation",
            "definition": "to try as hard as you can to do something",
            "quote": "She did her utmost to protect the children.",
        },
    ]
    skeletons = LinguisticEngine.build_precomputed_target_skeletons(items, target_count=5)
    by_base = {s["base_headword"]: s for s in skeletons}

    # 1. come to one's aid -> synchronized to VBD + 'her'
    aid_skel = by_base["come to one's aid"]
    assert aid_skel["target_word"] == "came to her aid"
    assert all("one's" not in opt and " her " in opt for opt in aid_skel["prescribed_options"])
    assert "to ____" not in (aid_skel["cloze_slot_frame"] or "")

    # 2. a roof over one's head -> singular head noun guard normalizes 'their' -> 'his'
    roof_skel = by_base["a roof over one's head"]
    assert roof_skel["target_word"] == "a roof over his head"
    assert all("one's" not in opt and " his " in opt for opt in roof_skel["prescribed_options"])

    # 3. come into one's mind -> kept whole, synchronized to VBD + 'her'
    mind_skel = by_base["come into one's mind"]
    assert mind_skel["target_word"] == "came into her mind"
    assert all("one's" not in opt and " her " in opt for opt in mind_skel["prescribed_options"])

    # 4. turn one's attention to -> relational prep 'to' preserved across all 4 options, no 'turn his mind to' or 'turn his nose up'
    att_skel = by_base["turn one's attention to"]
    assert att_skel["target_word"] == "turned his attention to"
    assert all("one's" not in opt and " his " in opt for opt in att_skel["prescribed_options"])
    assert all("mind to" not in opt and "nose up" not in opt for opt in att_skel["prescribed_options"])

    # 5. do one's utmost -> 3-word idiom distractors are complete idioms (no 'keep her hands', 'let her guard', 'do her best')
    utmost_skel = by_base["do one's utmost"]
    assert utmost_skel["target_word"] == "did her utmost"
    assert all("one's" not in opt and " her " in opt for opt in utmost_skel["prescribed_options"])
    for bad_frag in ("hands", "guard", "faith", "confidence", "best", "bit", "part"):
        assert all(not opt.endswith(" " + bad_frag) for opt in utmost_skel["prescribed_options"])


def test_catch_up_with_patient_ontology_and_frame():
    """Verify that phrasal/prepositional verbs like 'catch up with' do not leak base-verb direct
    object collocations (e.g. 'the act', 'the attention' from 'catch') into patient ontology,
    and resolve the human patient from prepositional pronoun objects ('her', 'him') and definition."""
    res = LE._extract_verb_patient_ontology(
        word="catch up with",
        canonical_pos="phrase",
        target_entry=None,
        locked_sense=None,
        definition="if something bad from the past catches up with you, you cannot avoid dealing with it any longer",
        authentic_example="At the end of the movie his murky past catches up with him.",
        quote="Eventually, the bureaucracy caught up with her, and she was given 10 days to leave her apartment for good.",
    )
    assert res is not None
    assert res["ontology_type"] == "person_group"
    assert "person" in res["slot_label"].lower() or "someone" in res["slot_label"].lower()
    assert "act" not in res["slot_label"].lower()
    assert "attention" not in res["slot_label"].lower()

    frame = LE.derive_cloze_slot_frame_from_example(
        example_text="At the end of the movie his murky past catches up with him.",
        final_target="catch up with",
        base_word="catch up with",
        canonical_pos="phrase",
        patient_ontology_slot=res.get("slot_label"),
    )
    assert frame is not None
    assert "act" not in frame
    assert "attention" not in frame
    assert "person" in frame or "someone" in frame


def test_five_paradigm_verb_preposition_patient_ontology():
    """
    Verify the 5 structural paradigms of verb/phrase + preposition patient ontology:
    1. Transitive phrasal verb ('pack up', 'clean up'): physical action on 'things/something'
       never hijacked by locative/purpose adjunct prepositions ('into cases', 'for a trip').
    2. Prepositional verb ('run into (sb)', 'consult with (sb)'): resolves human patient
       without being hijacked by manner adjuncts ('by chance').
    3. Phrasal-prepositional verb ('run out of', 'come down with'): traverses 2-step
       dependency chain ('run -> out -> of -> fuel').
    4. Verb + Noun + Prep idiom ('take care of', 'make sense of', 'pay attention to', 'pose a threat to'):
       blocks internal noun self-cannibalization ('the care', 'the sense', 'the attention', 'the threat')
       and resolves the external prepositional object.
    5. Closed / intransitive idioms ('make a difference', "come to (one's) aid", 'wind up', 'turn up'):
       return None instead of fabricating a post-phrase object slot.
    """
    # Paradigm I: 'pack up' -> concrete_physical (never 'the cases / the trip')
    res_pack = LE._extract_verb_patient_ontology(
        word="pack up",
        canonical_pos="phrase",
        target_entry=None,
        locked_sense={"definition": "to put things into cases, bags etc ready for a trip somewhere"},
        definition="to put things into cases, bags etc ready for a trip somewhere",
        authentic_example="Most of the holidaymakers had packed up and gone.",
        quote="Facing tenant eviction after several months of unpaid rent, Sue Johnson packed up whatever she could fit into her two-door automobile and drove out of town.",
    )
    assert res_pack is not None
    assert res_pack["ontology_type"] == "concrete_physical"
    assert "cases" not in res_pack["slot_label"]
    assert "trip" not in res_pack["slot_label"]
    assert "concrete physical object" in res_pack["slot_label"]

    frame_pack = LE.derive_cloze_slot_frame_from_example(
        example_text="Facing tenant eviction after several months of unpaid rent, Sue Johnson packed up whatever she could fit into her two-door automobile and drove out of town.",
        final_target="pack up",
        base_word="pack up",
        canonical_pos="phrase",
        patient_ontology_slot=res_pack["slot_label"],
    )
    assert frame_pack == f"... ____ {res_pack['slot_label']}"

    # Paradigm II: 'run into (sb)' -> person_group (never 'the chance' from 'by chance')
    res_run_into = LE._extract_verb_patient_ontology(
        word="run into (sb)",
        canonical_pos="phrase",
        target_entry=None,
        locked_sense={"definition": "[informal] to meet someone by chance"},
        definition="[informal] to meet someone by chance",
        authentic_example="I ran into an old friend at the station.",
    )
    assert res_run_into is not None
    assert res_run_into["ontology_type"] == "person_group"
    assert "chance" not in res_run_into["slot_label"]
    assert "station" not in res_run_into["slot_label"]

    # Paradigm III: 'run out of' -> traverses 'run -> out -> of -> fuel'
    res_run_out = LE._extract_verb_patient_ontology(
        word="run out of",
        canonical_pos="phrase",
        target_entry=None,
        locked_sense={"definition": "to use all of something so that there is none left"},
        definition="to use all of something so that there is none left",
        authentic_example="They had run out of fuel in the desert.",
    )
    assert res_run_out is not None
    assert res_run_out["ontology_type"] == "concrete_physical"
    assert any(x in res_run_out["exemplars"] for x in ("fuel", "the fuel"))
    assert "the desert" not in res_run_out["exemplars"]

    # Paradigm IV: 'take care of', 'make sense of', 'pay attention to', 'pose a threat to'
    for phrase, defn, ex, banned_internal in [
        ("take care of", "to look after someone or something", "Who is taking care of the dog while you are away?", "the care"),
        ("make sense of", "to understand something that is complicated", "Can you make sense of these instructions?", "the sense"),
        ("pay attention to", "to listen, look at, or think about something carefully", "Please pay attention to the safety briefing.", "the attention"),
        ("pose a threat to (sth/sb)", "to exist in a way that may cause a problem, danger, or harm", "Pollution poses a threat to the marine ecology.", "the threat"),
    ]:
        res_idm = LE._extract_verb_patient_ontology(
            word=phrase,
            canonical_pos="phrase",
            target_entry=None,
            locked_sense={"definition": defn},
            definition=defn,
            authentic_example=ex,
        )
        assert res_idm is not None, f"Expected patient ontology for {phrase}"
        assert banned_internal not in res_idm["exemplars"], f"Internal noun {banned_internal} leaked for {phrase}"

    # Paradigm V / Closed intransitive idioms -> return None
    for closed_phrase, defn, ex in [
        ("make a difference", "to have an important effect or influence on something", "Exercise can make a big difference to your health."),
        ("come to (one's) aid", "help someone", "Passers-by came to her aid after the accident."),
        ("wind up", "[informal] to be in an unpleasant situation or place after doing something", "He wound up in a cheap motel."),
        ("turn up", "to arrive at a place, especially in a way that is unexpected", "She turned up late for the meal."),
    ]:
        res_closed = LE._extract_verb_patient_ontology(
            word=closed_phrase,
            canonical_pos="phrase",
            target_entry=None,
            locked_sense={"definition": defn},
            definition=defn,
            authentic_example=ex,
        )
        assert res_closed is None, f"Expected None for closed/intransitive phrase {closed_phrase}, got {res_closed}"


def test_tumble_verb_sense_isolation_and_frame():
    """
    Verify that polysemous verbs whose sense-locked LDOCE examples contain only inflected
    forms (e.g. 'tumble' Sense 0 verb: 'She lost her balance and tumbled backwards.')
    are not falsely flagged as sparse, never scavenge cross-POS noun examples
    ('take a tumble next year'), and never slice temporal determiners ('... ____ next').
    """
    items = [
        {
            "word": "tumble",
            "part_of_speech": "verb",
            "definition": "to fall down quickly and suddenly, especially with a rolling movement",
            "quote": "Sue and her two kids tumbled into a motel micro-apartment, which had no stove or refrigerator.",
        }
    ]
    skels = LE.build_precomputed_target_skeletons(items, target_count=1)
    assert len(skels) == 1
    skel = skels[0]
    assert "take a tumble" not in skel["authentic_example"].lower()
    assert skel["cloze_slot_frame"] != "... ____ next"
    assert skel["cloze_slot_frame"] in ("... ____ backwards", "... ____ down the cliff")


def test_orthographic_equivalence_closure_ame_bre():
    """
    Verify 100% Orthographic Equivalence Closure across American <-> British English pairs:
    - `orthographic_variants(us)` and `orthographic_variants(uk)` mutually include each other.
    - `get_pedlex_and_oxford_synonyms_antonyms`, `get_strict_pedlex_and_oxford_synonyms`,
      `semantic_fields`, `get_ldoce_preps`, `get_word_cxn_specs`, and `get_word_error_traps`
      return identical sets/counts for AmE and BrE spellings.
    - Pattern bundle extraction and phrase lookups bridge regional spelling differences
      (e.g. 'skeptical' matches 'sceptical about/of', 'in favor of' matches 'in favour of').
    """
    pairs = [
        ("enroll", "enrol"), ("fulfill", "fulfil"), ("instill", "instil"), ("distill", "distil"), ("appall", "appal"),
        ("skeptical", "sceptical"), ("skeptic", "sceptic"), ("artifact", "artefact"),
        ("color", "colour"), ("behavior", "behaviour"), ("favor", "favour"), ("honor", "honour"), ("labor", "labour"),
        ("center", "centre"), ("theater", "theatre"), ("fiber", "fibre"), ("meter", "metre"), ("liter", "litre"),
        ("organize", "organise"), ("realize", "realise"), ("recognize", "recognise"), ("analyze", "analyse"), ("paralyze", "paralyse"),
        ("defense", "defence"), ("offense", "offence"), ("pretense", "pretence"),
        ("catalog", "catalogue"), ("dialog", "dialogue"),
        ("traveler", "traveller"), ("counselor", "counsellor"), ("marvelous", "marvellous"),
        ("gray", "grey"), ("inquire", "enquire"), ("inquiry", "enquiry"), ("program", "programme"),
        ("sizable", "sizeable"), ("judgment", "judgement"), ("acknowledgment", "acknowledgement"),
    ]
    for us, uk in pairs:
        assert uk in LE.orthographic_variants(us), f"{uk} missing from orthographic_variants({us})"
        assert us in LE.orthographic_variants(uk), f"{us} missing from orthographic_variants({uk})"
        syns_us, ants_us = LE.get_pedlex_and_oxford_synonyms_antonyms(us)
        syns_uk, ants_uk = LE.get_pedlex_and_oxford_synonyms_antonyms(uk)
        assert syns_us == syns_uk, f"Synonym mismatch for {us}/{uk}: {syns_us ^ syns_uk}"
        assert set(ants_us) == set(ants_uk), f"Antonym mismatch for {us}/{uk}: {ants_us} vs {ants_uk}"
        assert LE.get_strict_pedlex_and_oxford_synonyms(us) == LE.get_strict_pedlex_and_oxford_synonyms(uk)
        assert LE.semantic_fields(us) == LE.semantic_fields(uk), f"semantic_fields mismatch for {us}/{uk}"
        assert set(LE.get_ldoce_preps(us)) == set(LE.get_ldoce_preps(uk)), f"Preps mismatch for {us}/{uk}"
        assert len(LE.get_word_cxn_specs(us)) == len(LE.get_word_cxn_specs(uk)), f"CXN mismatch for {us}/{uk}"
        assert len(LE.get_word_error_traps(us)) == len(LE.get_word_error_traps(uk)), f"Traps mismatch for {us}/{uk}"

    # Verify 'skeptical' extracts 'about'/'of' from British pattern 'sceptical about/of'
    s_skep = LE.get_ldoce_entry("skeptical")["senses"][0]
    bundles = LE.extract_sense_pattern_bundles(s_skep, target_word="skeptical")
    assert bundles and bundles[0]["prep"] == "about" and set(bundles[0]["preps"]) == {"about", "of"}
    assert LE.lookup_ldoce_phrase("curry favor with") is not None
    assert LE.lookup_ldoce_phrase("without fear or favor") is not None
    assert LE.is_attested_phrase("in favor of") is True


def test_enroll_qualia_scenario_preposition_valency_distractors():
    """
    Verify Pustejovsky Qualia Scenario Lifecycle Verb Bridge + Intransitive Preposition Valency Clash:
    - For `enroll` (`... ____ in [classes/school]`), `build_precomputed_target_skeletons` and
      `generate_vocab_distractors` harvest same-scenario education lifecycle verbs with contrasting
      valency (`apply` [+for/to], `attend` [transitive V+N], `withdraw` [+from]) plus 1 polar antonym (`leave`),
      and never fall back to unrelated corpus verbs (`worship`, `orbit`).
    - `verb_requires_object` is False when the selected cloze slot is an intransitive prepositional frame (`... ____ in`).
    """
    items = [
        {
            "word": "enroll",
            "part_of_speech": "verb",
            "definition": "to officially arrange to join a school, university, or course, or to arrange for someone else to do this",
            "quote": "Sue enrolled her kids in a nearby public school.",
        }
    ]
    skels = LE.build_precomputed_target_skeletons(items, target_count=1)
    assert len(skels) == 1
    skel = skels[0]
    assert skel["cloze_slot_frame"].startswith(("... ____ in", "... to ____ in"))
    assert skel["verb_requires_object"] is False
    opts = set(skel["prescribed_options"])
    assert "enroll" in opts
    assert "worship" not in opts and "orbit" not in opts
    assert "corpus_fallback" not in skel["distractor_mechanisms"].values()
    assert "enroll" in opts and ("leave" in opts or "expel" in opts) and any(
        v in opts for v in ("apply", "attend", "withdraw")
    )
    assert any(v in opts for v in ("attend", "recruit", "withdraw"))


def test_relational_and_deverbal_adjective_tier3b_distractors():
    """
    Verify Tier 3b Relational Adjective Pertainym / Derivation Graph Traversal (Noun + Verb roots)
    and Second Defense `-ory`/`-ive` morphological peers:
    - `regulatory` (`... the ____ authority`), `compensatory`, and `descriptive` must never fall back to
      unrelated `corpus_fallback` words (`instinctive`, `blind`, `reassuring`, `asleep`).
    """
    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "regulatory",
                "part_of_speech": "adjective",
                "definition": "[formal] a regulatory authority has the official power to control an activity and to make sure that it is done in a satisfactory way",
                "quote": "The plan must be approved by the regulatory authority.",
            }
        ],
        target_count=1,
    )
    reg_skel = skels[0]
    assert reg_skel["cloze_slot_frame"] == "... the ____ authority"
    assert "corpus_fallback" not in reg_skel["distractor_mechanisms"].values()
    assert "instinctive" not in reg_skel["prescribed_options"]
    assert "blind" not in reg_skel["prescribed_options"]
    assert "regulatory" in reg_skel["prescribed_options"]
    assert len(reg_skel["prescribed_options"]) == 4

    for w in ("compensatory", "descriptive"):
        dists, meta = LE.generate_vocab_distractors(w, pos="adj", target_count=3, return_metadata=True)
        assert len(dists) == 3
        assert "corpus_fallback" not in meta.values(), f"{w} fell back to corpus_fallback: {meta}"


def test_originated_intransitive_preposition_and_valency_distractors():
    """
    Verify Intransitive Preposition Valency Contrast + Antonym Fallback + Paronym Blending:
    - For `originated` (`... ____ in`), `build_precomputed_target_skeletons` produces:
      1 polar antonym (`terminated`),
      1 preposition valency clash / thesaurus peer (`derived` [+from vs +in]),
      1 Latinate prefix/suffix paronym (`orientated`),
      with 0 corpus fallback and 0 double-key leak (`occurred in` intercepted by `double_key_prep`).
    """
    items = [
        {
            "word": "originate",
            "part_of_speech": "verb",
            "definition": "to begin to happen or exist, especially in a particular place or situation",
            "quote": "The economic slump that so many people suffered through originated in the United States and quickly spread to Europe.",
        }
    ]
    skels = LE.build_precomputed_target_skeletons(items, target_count=1)
    assert len(skels) == 1
    skel = skels[0]
    assert skel["target_word"] == "originated"
    assert skel["cloze_slot_frame"].startswith(("... ____ in", "... to ____ in"))
    assert skel["verb_requires_object"] is False
    opts = set(skel["prescribed_options"])
    assert {"originated", "terminated", "orientated"}.issubset(opts) and len(opts) == 4
    assert "occurred" not in opts
    assert any(v in opts for v in ("derived", "hailed", "stemmed"))
    assert "corpus_fallback" not in skel["distractor_mechanisms"].values()
    assert "occurred" not in opts
    assert skel["distractor_mechanisms"]["terminated"] == "antonym"
    peer_w = next(v for v in ("derived", "hailed", "stemmed") if v in opts)
    assert skel["distractor_mechanisms"][peer_w] in ("ldoce_thesaurus", "preposition_valency")
    assert skel["distractor_mechanisms"]["orientated"] == "orthographic_paronym"


def test_esp_financial_distractor_mechanisms_and_frame_slicing():
    """
    Verify ESP Financial/Commercial Lexicon Computation:
    1. Information Gain Frame Slicing:
       - Delexical verb 'get' in 'get a mortgage of £60,000' promotes bound prep 'of' to anchor,
         yielding the two-sided constraint frame '... get a ____ of'.
    2. Continuous CEFR Cognitive Reachability:
       - Obscure C2 terms like 'lien' (CEFR float 5.42, no core level) are mathematically penalized
         and excluded in favor of B1/B2 pedagogical core words ('credit', 'scholarship', 'fee').
    3. Strict Synonym vs Domain Co-Hyponym separation:
       - LDOCE Thesaurus domain coordinates are not falsely suppressed by the synonym-pile gate.
    """
    items = [
        {
            "word": "mortgage",
            "part_of_speech": "noun",
            "definition": "the amount of money you borrow in the form of a mortgage",
            "quote": "The economic slump that so many people suffered through originated in the United States, with a regulatory failure of mortgages rated less risky than they turned out to be.",
        }
    ]
    skels = LE.build_precomputed_target_skeletons(items, target_count=1)
    assert len(skels) == 1
    skel = skels[0]
    assert skel["target_word"] in ("mortgage", "mortgages")
    assert skel["base_headword"] == "mortgage"
    opts = skel["prescribed_options"]
    assert any(m in opts for m in ("mortgage", "mortgages"))
    assert len(opts) == 4
    # Obscure C2 legal terms must be absent
    assert "lien" not in opts
    assert "pledge" not in opts
    # Prescribed options must be pedagogical core terms
    for dist in [o for o in opts if o not in ("mortgage", "mortgages")]:
        c_prof = LE._lexicon_profile(dist)
        assert c_prof[2] in ("A1", "A2", "B1", "B2"), f"Distractor {dist} exceeded B2 ceiling: {c_prof[2]}"


def test_lla_get_off_definition_repair():
    """
    Verify Longman Language Activator (LLA) gloss repair:
    'get off' under concept 'to get off a bus, plane etc' was truncated to 'to'.
    Now restored to full authentic gloss:
    'to leave a bus, train, etc at the end of a journey' across target entries.
    """
    EXPECTED_GLOSS = "to leave a bus, train, etc at the end of a journey"
    for w in ["disembark", "dismount", "get", "leave"]:
        entry = LE.get_ldoce_entry(w)
        assert entry is not None, f"Entry {w} not found"
        found = False
        for la in entry.get("language_activator", []):
            for item in la.get("words", []):
                if item.get("word") == "get off" and "bus" in la.get("concept", ""):
                    assert item.get("definition") == EXPECTED_GLOSS, (
                        f"Expected {EXPECTED_GLOSS!r} for {w}, got {item.get('definition')!r}"
                    )
                    found = True
                    break
            if found:
                break
        assert found, f"'get off' bus concept not found in LLA for {w}"


def test_hoping_not_lemmatized_to_hop():
    """Verify morphological round-trip check prevents spaCy from lemmatizing 'hoping' -> 'hop'."""
    cands = LE.mine_vocabulary_skeletons("You see, I was hoping to give you a surprise.", target_count=5)
    mined = {c.get("word", "").lower() for c in cands}
    assert "hop" not in mined, f"'hoping' was falsely lemmatized to 'hop': {mined}"


def test_delexical_verbs_filtered_from_wsd_meta_stopwords():
    """Verify light verbs like 'give' do not inflate spurious sense overlap in Stage 1 WSD."""
    entry = LE.get_pedlex_entry("certainly")
    assert entry is not None
    idx, score, margin, conf, trace = LE._lock_sense(
        entry,
        quote="'You certainly did give me a surprise!' said the vicar.",
        target_pos="adv",
        return_scores=True,
    )
    assert idx == 0, f"Expected sense 0 ('without any doubt'), got idx={idx} (trace={trace[:3]})"


def test_polysemous_wsd_always_invokes_llm_arbitration(monkeypatch):
    """Verify Stage 2 1-token LLM arbitration is invoked even when Stage 1 margin is >= 15."""
    called = []

    def fake_disambiguate(item_name, sentence, candidates, **kwargs):
        called.append(item_name)
        return 0

    monkeypatch.setattr(LE, "disambiguate_via_llm", classmethod(lambda cls, *a, **kw: fake_disambiguate(*a, **kw)))
    # 'recognize' in 'recognized as Bill Wilkins' previously had margin=61 and bypassed LLM
    text = "In the torchlight, he caught sight of a figure whom he immediately recognized as Bill Wilkins, our local grocer."
    LE.extract_deterministic_vocabulary(text, target_count=5, enable_llm_disambiguation=True)
    assert "recognize" in called, f"Expected 'recognize' to invoke Stage 2 LLM arbitration, got called={called}"


def test_nce_b3_l01_blueprint_and_double_key_guards():
    """Verify 4 architectural fixes from NCE_Book_3_Lesson_01_quiz_vocabulary.log."""
    # 1 & 2: double_key_collision catches LDOCE thesaurus + shared prep ('convinced' vs 'positive')
    # and evaluative/degree booster overlap ('extraordinarily' vs 'surprisingly'), while keeping 'reasonably'
    dk_conv, kind_conv = LE.double_key_collision("convinced", "positive", anchor="of", anchor_type="prep", pos="adj")
    assert dk_conv is True and kind_conv == "double_key_prep"

    dk_adv, _ = LE.double_key_collision("extraordinarily", "surprisingly", anchor="lucky", anchor_type="modifies_adj", pos="adv")
    assert dk_adv is True
    dk_adv_ok, _ = LE.double_key_collision("extraordinarily", "reasonably", anchor="lucky", anchor_type="modifies_adj", pos="adv")
    assert dk_adv_ok is False

    items = [
        {
            "word": "expert", "pos": "noun",
            "definition": "someone who has a special skill or special knowledge of a subject, gained as a result of training or experience",
            "quote": "Experts confirmed that a puma will not attack a human being.",
        },
        {
            "word": "accumulate", "pos": "verb",
            "definition": "to gradually increase in numbers or amount until there is a large quantity in one place",
            "quote": "However, as the evidence began to accumulate, experts felt obliged to investigate.",
        },
        {
            "word": "hunt", "pos": "noun",
            "definition": "a search for someone or something that is difficult to find",
            "quote": "The hunt went on for several weeks, but the puma was not caught.",
        },
        {
            "word": "convinced", "pos": "adj",
            "definition": "feeling certain that something is true",
            "quote": "The experts were now fully convinced that the animal was a puma.",
        },
        {
            "word": "extraordinarily", "pos": "adv",
            "definition": "[especially British English] extremely",
            "quote": "The descriptions were extraordinarily similar.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, passage_level="B1")
    by_w = {s["target_word"].lower(): s for s in skels}

    assert "doctor" not in {o.lower() for o in by_w["expert"]["prescribed_options"]}
    assert "____ on" in str(by_w["expert"]["cloze_slot_frame"]).lower()
    assert "funds/resources" not in str(by_w["accumulate"]["cloze_slot_frame"]).lower()
    assert "amount" not in str(by_w["accumulate"]["cloze_slot_frame"]).lower()
    assert by_w["hunt"]["cloze_slot_frame"] in ("... a(n) ____ for", "... the ____ for")
    assert "positive" not in {o.lower() for o in by_w["convinced"]["prescribed_options"]}
    assert "surprisingly" not in {o.lower() for o in by_w["extraordinarily"]["prescribed_options"]}


def test_noun_blueprint_pipeline_refinements():
    """Verify noun pipeline fixes: leading clitic expansion, concrete-noun idiom guard, and sense-isolated prep."""
    items = [
        {
            "word": "expert", "pos": "noun",
            "definition": "someone who has a special skill or special knowledge of a subject, gained as a result of training or experience",
            "quote": "Experts confirmed that a puma will not attack a human being.",
        },
        {
            "word": "equipment", "pos": "noun",
            "definition": "the tools, machines, clothes etc that you need to do a particular job or activity",
            "quote": "The equipment arrived yesterday morning.",
        },
        {
            "word": "torch", "pos": "noun",
            "definition": "[British English] a small electric lamp that you carry in your hand",
            "quote": "Armed with a torch, the vicar went up into the clock tower.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, passage_level="B1")
    by_w = {s["target_word"].lower(): s for s in skels}

    assert str(by_w["expert"]["cloze_slot_frame"]).startswith("... is ")
    assert by_w["equipment"]["context_anchor"] != "of"
    assert "freedom" not in str(by_w["torch"]["authentic_example"]).lower()
    assert "freedom" not in str(by_w["torch"].get("cloze_slot_frame") or "").lower()


def test_verb_blueprint_invariants():
    """Verify verb morphological-auxiliary alignment, copular VBN hint suppression, and classroom safety."""
    items = [
        {
            "word": "accuse", "pos": "verb",
            "definition": "to say that you believe someone is guilty of a crime or of doing something bad",
            "quote": "The police accused him of stealing the painting.",
        },
        {
            "word": "recognize", "pos": "verb",
            "definition": "to know who someone is or what something is, because you have seen, heard, experienced, or learned about them in the past",
            "quote": "He immediately recognized the figure as Bill Wilkins, our local grocer.",
        },
        {
            "word": "damage", "pos": "verb",
            "definition": "to cause physical harm to something or to part of someone's body",
            "quote": "The big clock was damaged many years ago.",
        },
        {
            "word": "oblige", "pos": "verb",
            "definition": "[formal] if you are obliged to do something, you have to do it because the situation, the law, a duty etc makes it necessary",
            "quote": "Experts from the Zoo felt obliged to investigate.",
        },
        {
            "word": "insist", "pos": "verb",
            "definition": "to say firmly and often that something is true, especially when other people think it may not be true",
            "quote": "She insisted on paying for the dinner.",
        },
        {
            "word": "complain", "pos": "verb",
            "definition": "to say that you are annoyed, not satisfied, or unhappy about something or someone",
            "quote": "Several people complained of cat-like noises at night.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, passage_level="B1")
    by_w = {s["target_word"].lower(): s for s in skels}

    # VB 'accuse' must NEVER get passive 'was/were ____'
    assert "was/were" not in str(by_w["accuse"]["cloze_slot_frame"]).lower()

    # VBN 'recognized' must NOT get bare proper noun 'Lee ____' without auxiliary
    rec_frame = str(by_w["recognized"]["cloze_slot_frame"])
    assert "Lee" not in rec_frame
    assert "had" in rec_frame.lower() or "have" in rec_frame.lower()

    # VB 'damage' must keep modal 'can' (never bare '... smoking ____ your health')
    dmg_frame = str(by_w["damage"]["cloze_slot_frame"]).lower()
    assert dmg_frame != "... smoking ____ your health"
    assert "can" in dmg_frame or "smoking" not in dmg_frame

    # VBN 'obliged' with 'feel ____ to' must NOT emit conflicting 'has/have/had' hint
    assert "place 'has/have/had'" not in str(by_w["obliged"]["micro_task"])

    # VBG 'insisting' preserves 'kept'
    assert "kept" in str(by_w["insisting"]["cloze_slot_frame"]).lower()

    # Classroom safety filter blocks 'sexual harassment'
    comp_sk = by_w.get("complained") or by_w.get("complain") or by_w.get("complains")
    assert comp_sk is not None
    assert "sexual harassment" not in str(comp_sk["authentic_example"]).lower()
    assert "sexual harassment" not in str(comp_sk.get("cloze_slot_frame") or "").lower()


def test_adjective_blueprint_invariants():
    """Verify adjective right-complement preservation (worth), pronominal 'one' guard (similar), quantifier 'of' strip (valuable), and classroom safety (alive)."""
    items = [
        {
            "word": "worth", "pos": "adj",
            "definition": "used to say that something is interesting, useful, or helpful",
            "quote": "The museum is definitely worth a visit.",
        },
        {
            "word": "similar", "pos": "adj",
            "definition": "almost the same",
            "quote": "The descriptions given by witnesses were extraordinarily similar.",
        },
        {
            "word": "alive", "pos": "adj",
            "definition": "still living and not dead",
            "quote": "The rescuers hoped to find the hikers still alive.",
        },
        {
            "word": "valuable", "pos": "adj",
            "definition": "very useful and important",
            "quote": "The report offered valuable advice to young entrepreneurs.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, passage_level="B1")
    by_w = {s["target_word"].lower(): s for s in skels}

    assert str(by_w["worth"]["cloze_slot_frame"]).strip() != "... the film is ____"
    assert "seeing" in str(by_w["worth"]["cloze_slot_frame"]).lower()

    assert "[number/amount]" not in str(by_w["similar"]["cloze_slot_frame"]).lower()
    assert not str(by_w["similar"]["cloze_slot_frame"]).lower().rstrip().endswith(" to one")

    assert "burned alive" not in str(by_w["alive"]["authentic_example"]).lower()
    assert "burned" not in str(by_w["alive"].get("cloze_slot_frame") or "").lower()

    assert not str(by_w["valuable"]["cloze_slot_frame"]).startswith("... of ____")
    assert any(k in str(by_w["valuable"]["cloze_slot_frame"]).lower() for k in ("advice", "contribution"))


def test_adverb_blueprint_invariants():
    """Verify epistemic/frequency/conjunctive/inversion adverb framing invariants."""
    items = [
        {
            "word": "apparently", "pos": "adv",
            "definition": "used to say that you have heard that something is true, although you are not completely sure about it",
            "quote": "Apparently, the train was delayed by a signal failure.",
        },
        {
            "word": "seldom", "pos": "adv",
            "definition": "very rarely or almost never",
            "quote": "Seldom had the village seen such a severe storm.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, passage_level="B1")
    by_w = {s["target_word"].lower(): s for s in skels}

    assert by_w["apparently"]["anchor_type"] == "sentence_adv"
    assert "... delay ____" not in str(by_w["apparently"]["cloze_slot_frame"])

    assert by_w["seldom"]["anchor_type"] == "fronted_inv"
    assert by_w["seldom"]["cloze_slot_frame"] == "____ + Aux + Subj + V"

    for conj_w, conj_q, conj_d in [
        ("however", "One night, however, our vicar woke up with a start.", "used when you are adding a fact or piece of information that seems surprising, or seems very different from what you have just said"),
        ("therefore", "The bridge was damaged; therefore, the road was closed.", "as a result of something that has just been mentioned"),
    ]:
        c_sk = LE.build_precomputed_target_skeletons(
            [{"word": conj_w, "pos": "adv", "definition": conj_d, "quote": conj_q}],
            passage_level="B1",
        )[0]
        assert c_sk["cloze_slot_frame"] == "____, ..."


def test_preposition_and_function_word_invariants():
    """Verify prepositions never degrade to noun, clausal subordinators get [clause], and exact synonyms are excluded."""
    for prep_w, prep_q, prep_d in [
        ("unlike", "Unlike his brother, Tom is very quiet.", "different from a particular person or thing"),
        ("beneath", "They found ancient coins beneath the floor.", "in or to a lower position than something, or directly under something"),
        ("amid", "The speech was delivered amid loud cheers.", "while exciting, busy, or noisy events are happening"),
        ("via", "We flew to London via Paris.", "travelling through a place on the way to another place"),
        ("against", "The committee voted against the proposal.", "used to say that someone opposes or disagrees with something"),
    ]:
        sk = LE.build_precomputed_target_skeletons(
            [{"word": prep_w, "pos": "preposition", "definition": prep_d, "quote": prep_q}],
            passage_level="B1",
        )[0]
        assert sk["part_of_speech"] == "function_word", f"{prep_w} misclassified as {sk['part_of_speech']}"
        assert not ({"benefit", "bench", "agent", "wire", "aid"} & {o.lower() for o in sk["prescribed_options"]})

    wh_sk = LE.build_precomputed_target_skeletons(
        [{"word": "whereas", "pos": "conjunction", "definition": "used to say that although something is true of one thing, it is not true of another", "quote": "He prefers classical music, whereas his sister loves jazz."}],
        passage_level="B1",
    )[0]
    assert wh_sk["cloze_slot_frame"] == "... ____ [clause]"

    reg_sk = LE.build_precomputed_target_skeletons(
        [{"word": "regarding", "pos": "preposition", "definition": "concerning or about a particular subject", "quote": "She wrote a letter regarding the new policy."}],
        passage_level="B1",
    )[0]
    reg_opts = {o.lower() for o in reg_sk["prescribed_options"]}
    assert "concerning" not in reg_opts and "about" not in reg_opts

    des_sk = LE.build_precomputed_target_skeletons(
        [{"word": "despite", "pos": "preposition", "definition": "without being affected or prevented by something", "quote": "Despite the heavy rain, the match continued."}],
        passage_level="B1",
    )[0]
    assert des_sk["cloze_slot_frame"] == "... ____ [noun phrase]"


def test_sense_example_collocation_bridge_parliamentary_democracy():
    """Verify 3-signal collocate preference bridges sense fragment ('parliamentary democracy') to full corpus sentence."""
    if LE._is_ldoce_disabled():
        return
    sk = LE.build_precomputed_target_skeletons(
        [{
            "word": "parliamentary",
            "pos": "adj",
            "definition": "relating to or governed by a parliament",
            "quote": "He may gently reprimand an official or even suggest to parliament that a law be altered.",
        }],
        passage_level="B1",
    )[0]
    assert "democracy" in str(sk.get("cloze_slot_frame") or "").lower()
    assert "constituency" not in str(sk.get("cloze_slot_frame") or "").lower()
    assert "democracy" in str(sk.get("authentic_example") or "").lower()


def test_corpus_fallback_excludes_inflected_verb_crossrefs():
    """Verify pure inflection cross-reference headwords ('underwent', 'broken', 'written', etc.)
    are excluded from corpus_fallback['v'] while homonymous base verbs ('found', 'lay') remain."""
    if LE._is_ldoce_disabled():
        return
    LE._CORPUS_FALLBACK_INDEX = None
    idx = LE._ensure_corpus_fallback_index()
    all_v = set(idx["tier1"]["v"]["all"]) | set(idx["tier2"]["v"]["all"])
    for inflected in ("underwent", "broken", "spoken", "written", "known", "given", "stolen"):
        assert inflected not in all_v, f"Inflected cross-ref '{inflected}' leaked into corpus_fallback['v']"
    assert "found" in all_v and "lay" in all_v

    sk = LE.build_precomputed_target_skeletons(
        [{
            "word": "regard",
            "part_of_speech": "verb",
            "definition": "to think about someone or something in a particular way",
            "quote": "Modern alpinists try to climb mountains by a route which will give them good sport, and the more difficult it is, the more highly it is regarded.",
        }],
        target_count=1,
        passage_level="B1",
    )[0]
    assert sk["verb_form_tag"] == "VB"
    assert "underwent" not in {o.lower() for o in sk["prescribed_options"]}


def test_get_rich_does_not_prepend_verb_prefix_to_full_clause_definition():
    """Verify full-clause Cobuild definitions ('someone who ...') are not mangled by 'to become or feel '."""
    if LE._is_ldoce_disabled():
        return
    defn, _, _ = LE.expression_definition_evidence(
        "get rich", expr_type="collocation", context_sentence="Everybody wants to get rich quickly."
    )
    assert "to become or feel someone" not in defn.lower()













