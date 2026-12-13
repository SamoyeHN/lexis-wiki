"""Regression tests for NCE Book 3 Lesson 04 vocabulary audit & blueprint defects."""

from librarian.linguistics import LinguisticEngine
from librarian.processor_core.quiz_shuffler import QuizShufflerMixin


def test_willing_xcomp_preserves_infinitive_to_and_rejects_bare_infinitive():
    frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "He was willing to admit that he was wrong.",
        "willing",
        "willing",
        "adj",
    )
    assert frame is not None
    assert "to admit" in frame

    ok, reasons = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... was ____ admit", "willing", "adj"
    )
    assert ok is False
    assert any("missing 'to'" in r for r in reasons)


def test_participial_adjective_does_not_inflect_adj_distractors():
    quiz = {
        "questions": [
            {
                "target_word": "embarrassed",
                "question": "She felt ____ about being the only person who didn't know how to use the new software.",
                "options": ["embarrassed", "ashamed", "proud", "keen"],
                "correct_answer_index": 0,
                "definition": "(adj) feeling uncomfortable or nervous and worrying about what people think of you",
                "explanation": "Embarrassed fits the social awkwardness context.",
            }
        ]
    }
    res = QuizShufflerMixin.shuffle_quiz_options(quiz, preserve_blueprint_order=True)
    opts = res["questions"][0]["options"]
    assert "keen" in opts
    assert "keened" not in opts


def test_singular_s_noun_not_misclassified_as_plural_countable():
    is_clash, reason = LinguisticEngine.evaluate_syntactic_slot_clash(
        "status", "standing", pos="noun"
    )
    assert reason != "uncountable_noun_in_countable_slot"

    is_dk, dk_kind = LinguisticEngine.double_key_collision(
        "status", "standing", pos="noun", anchor="social", anchor_type="adj_mod"
    )
    assert is_dk is True


def test_embarrassed_vs_ashamed_not_masked_by_prep_clash():
    is_dk, _ = LinguisticEngine.double_key_collision(
        "embarrassed",
        "ashamed",
        pos="adj",
        anchor="about",
        anchor_type="prep",
        quote="She felt embarrassed about being late.",
    )
    assert is_dk is True


def test_nce_book3_lesson04_grammar_extraction_yields_five_genuine_patterns():
    passage = (
        "These days, people who do manual work often receive far more money than people who work in offices. "
        "People who work in offices are frequently referred to as 'white-collar workers' for the simple reason "
        "that they usually wear a collar and tie to go to work. "
        "Such is human nature, that a great many people are often willing to sacrifice higher pay for the privilege "
        "of becoming white-collar workers. "
        "When he got married, Alf was too embarrassed to say anything to his wife about his job. "
        "Every morning, he left home dressed in a smart black suit. "
        "He will be earning only half as much as he used to, but he feels that his rise in status is well worth "
        "the loss of money."
    )
    res = LinguisticEngine.extract_deterministic_grammar(passage, target_count=5, cefr_band="B1_B2")
    assert len(res) == 5

    topics_by_quote = {item["quote"]: item["syntax_topic"] for item in res}
    assert any(
        "Such is human nature" in q and "Resultative Degree" in t
        for q, t in topics_by_quote.items()
    )
    assert any(
        "for the simple reason" in q and ("Shell-Noun" in t or "Agentless Passive" in t)
        for q, t in topics_by_quote.items()
    )
    assert not any(
        "got married" in q and "Passive" in t
        for q, t in topics_by_quote.items()
    )
    assert any(
        ("dressed in a smart black suit" in q and "Participial" in t)
        or ("half as much as he used to" in q and "Comparative" in t)
        for q, t in topics_by_quote.items()
    )


def test_is_morphological_plural_noun_without_suffix_lists():
    for singular_s in ("status", "lens", "chaos", "gas", "alias", "series", "species", "crisis"):
        assert LinguisticEngine.is_morphological_plural_noun(singular_s) is False, singular_s
    for plural_n in ("overalls", "students", "children", "criteria", "phenomena"):
        assert LinguisticEngine.is_morphological_plural_noun(plural_n) is True, plural_n


def test_blueprint_preserve_order_never_mutates_options():
    quiz = {
        "questions": [
            {
                "target_word": "embarrassed",
                "question": "She felt ____ about being late.",
                "options": ["embarrassed", "ashamed", "proud", "keen"],
                "correct_answer_index": 0,
                "explanation": "Embarrassed fits.",
            }
        ]
    }
    res = QuizShufflerMixin.shuffle_quiz_options(quiz, preserve_blueprint_order=True)
    assert res["questions"][0]["options"] == ["embarrassed", "ashamed", "proud", "keen"]

    res_non_bp = QuizShufflerMixin.shuffle_quiz_options(quiz, preserve_blueprint_order=False)
    assert "keen" in res_non_bp["questions"][0]["options"]
    assert "keened" not in res_non_bp["questions"][0]["options"]


def test_shell_noun_complement_detects_unlisted_shell_nouns_and_rejects_relcl():
    from librarian.grammar_patterns import GrammarPatternEngine

    nlp = LinguisticEngine.get_spacy()
    gp = GrammarPatternEngine.get_engine(nlp)

    positives = [
        "People are referred to as white-collar workers for the simple reason that they wear a collar.",
        "The rumor that the company will merge spread quickly.",
        "Many people hold the illusion that money buys happiness.",
        "Workers demanded a guarantee that no jobs would be cut.",
        "Science has debunked the myth that humans use only ten percent of their brains.",
    ]
    for s in positives:
        ids = {m["pattern_id"] for m in gp.match_sentence(nlp(s))}
        assert "shell_noun_complement" in ids, s

    negatives = [
        "The book that I read yesterday was fascinating.",
        "The man that came to dinner left early.",
        "I still remember the day that he left the village.",
        "She liked the way that he explained the problem.",
        "It was such a shock that he almost fainted.",
    ]
    for s in negatives:
        ids = {m["pattern_id"] for m in gp.match_sentence(nlp(s))}
        assert "shell_noun_complement" not in ids, s


def test_dictionary_and_nlp_grounded_helpers_replace_static_lists():
    assert LinguisticEngine.is_ditransitive_prep_verb("rob", "of") is True
    assert LinguisticEngine.is_ditransitive_prep_verb("remind", "of") is True
    assert LinguisticEngine.is_ditransitive_prep_verb("deprive", "of") is True
    assert LinguisticEngine.is_ditransitive_prep_verb("accuse", "of") is True
    assert LinguisticEngine.is_ditransitive_prep_verb("sleep", "on") is False

    for w in ("dustman", "architect", "plumber", "team", "government"):
        assert LinguisticEngine.is_human_noun(w, include_groups=True) is True, w
    for w in ("table", "bridge", "software"):
        assert LinguisticEngine.is_human_noun(w, include_groups=True) is False, w

    for w in ("married", "embarrassed", "exhausted", "relieved", "addicted"):
        assert LinguisticEngine.is_stative_participle(w) is True, w
    for w in ("referred", "chosen", "built", "written", "discovered"):
        assert LinguisticEngine.is_stative_participle(w) is False, w


def test_primary_verb_head_and_spacy_past_participle_adjunct_gate():
    for w in ("take", "make", "pay", "solve", "achieve", "create"):
        assert LinguisticEngine.is_primary_verb_head(w) is True, w
    for w in ("study", "control", "credit", "traffic", "business", "social"):
        assert LinguisticEngine.is_primary_verb_head(w) is False, w

    gram = "Post-Positioned Past Participial Adjuncts ([V-ed Phrase])"
    err_ing = LinguisticEngine.detect_comparative_translation_defect(
        idiomatic="The bridge collapsed, causing severe delays.",
        flawed="The bridge collapsed, caused severe delays.",
        target_grammar=gram,
    )
    assert err_ing is not None and "past participle" in err_ing

    ok_built = LinguisticEngine.detect_comparative_translation_defect(
        idiomatic="The ancient jar survived, built in 1920.",
        flawed="The ancient jar survived, building in 1920.",
        target_grammar=gram,
    )
    assert ok_built is None

    ok_written = LinguisticEngine.detect_comparative_translation_defect(
        idiomatic="The report arrived, written by experts.",
        flawed="The report arrived, writing by experts.",
        target_grammar=gram,
    )
    assert ok_written is None

    err_speed = LinguisticEngine.detect_comparative_translation_defect(
        idiomatic="The crowd waited, needing speed.",
        flawed="The crowd waited, needed speed.",
        target_grammar=gram,
    )
    assert err_speed is not None and "past participle" in err_speed


def test_lesson20_grammar_false_positives_and_translation_traps():
    from librarian.grammar_patterns import GrammarPatternEngine

    nlp = LinguisticEngine.get_spacy()
    gp = GrammarPatternEngine.get_engine(nlp)

    for s in (
        "Over a year passed before the first attempt was made.",
        "The 'Antoinette' floated on the water until Latham was picked up by a ship.",
    ):
        ids = {m["pattern_id"] for m in gp.match_sentence(nlp(s))}
        assert "absolute_construction" not in ids, s
        assert "nonfinite_participial_adjunct" not in ids, s
        assert "passive_voice_agentless" in ids, s

    as_if_sent = "It looked as if there would be an exciting race across the Channel."
    as_if_ids = {m["pattern_id"] for m in gp.match_sentence(nlp(as_if_sent))}
    assert "conditional_clausal" not in as_if_ids

    eq_trap = LinguisticEngine._resolve_translation_syntactic_trap(
        {
            "name": "Equative & Comparative Correlatives (As ... as / More ... than)",
            "formula": "[Subject] + [VP] + as + [Adj/Adv] + as + [Clause/NP]",
            "common_mistakes": "",
        }
    )
    assert "not only" not in eq_trap["flaw_label"].lower()
    assert "equative" in eq_trap["flaw_label"].lower()

    so_trap = LinguisticEngine._resolve_translation_syntactic_trap(
        {
            "name": "Resultative Degree Constructions (So + Adj / Such + NP + that ...)",
            "formula": "so + [Adj/Adv] + that + [Result Clause]",
            "common_mistakes": "(Resultative Inversion) Never forget to invert...",
        }
    )
    assert "inversion" not in so_trap["flaw_label"].lower()
    assert "so vs. such" in so_trap["flaw_label"].lower()


def test_bare_incidental_frames_rejected_and_prepositional_round_not_verb():
    ok_bare, r_bare = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... ____", "pence", "noun")
    assert ok_bare is False
    assert any("bare blank" in r for r in r_bare)

    ok_adv, r_adv = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... then ____", "round", "verb")
    assert ok_adv is False
    assert any("incidental adverb" in r for r in r_adv)

    ok_phr, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... ____", "at large", "phrase")
    assert ok_phr is True

    pos_round = LinguisticEngine.determine_contextual_pos(
        "round",
        "A crowd of people gathered round him and a lady rubbed his arm.",
    )
    assert pos_round != "verb"


def test_noun_only_pedlex_entries_blocked_from_verbs_and_adj_rejects_advmod_slot():
    assert LinguisticEngine.is_attested_pedlex_verb("pencil") is False
    assert LinguisticEngine.is_attested_pedlex_verb("gift") is False
    assert LinguisticEngine.is_attested_pedlex_verb("set") is True
    assert LinguisticEngine.is_attested_pedlex_verb("float") is True
    assert LinguisticEngine.is_attested_pedlex_verb("follow") is True

    set_dists = LinguisticEngine.generate_vocab_distractors("set", pos="verb", passage_level="A2")
    assert "pencil" not in set_dists

    overland_frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "They decided to go overland.",
        "overland",
        "overland",
        "adj",
    )
    assert overland_frame is None


def test_book4_grammar_inflection_pos_and_gerund_subject_regressions():
    from librarian.grammar_patterns import GrammarPatternEngine

    nlp = LinguisticEngine.get_spacy()
    gp = GrammarPatternEngine.get_engine(nlp)

    wall_sent = (
        "Although an ocean wave gives the impression of a wall of water moving in your direction, "
        "in actuality it is not."
    )
    assert "shell_noun_complement" not in {m["pattern_id"] for m in gp.match_sentence(nlp(wall_sent))}

    cleft_fp = (
        "In fact, it would be an assistance to all carnivores though it would be a two-edged weapon "
        "when they fought each other."
    )
    assert "cleft_it_be_relcl" not in {m["pattern_id"] for m in gp.match_sentence(nlp(cleft_fp))}

    assert LinguisticEngine._inflect_verb("fulfil", "VBD") == "fulfilled"

    assert LinguisticEngine.is_attested_pedlex_pos("defensive", "noun") is False
    mentality_dists = LinguisticEngine.generate_vocab_distractors(
        "mentality", pos="noun", passage_level="B2"
    )
    assert "defensive" not in mentality_dists

    undulating_frame = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "They walked across the undulating hills.",
        "undulating",
        "undulate",
        "verb",
    )
    assert undulating_frame is None

    gerund_trap = LinguisticEngine._resolve_translation_syntactic_trap(
        {
            "name": "Gerundial Subject Nominalization",
            "formula": "[V-ing / Gerund Phrase] + [Predicate Verb] + [Complement/Object]",
            "common_mistakes": "",
        }
    )
    assert "dangling participle" not in gerund_trap["flaw_label"].lower()
    assert "gerund subject" in gerund_trap["flaw_label"].lower()


def test_reading_topic_extends_adj_chunks_and_strips_leading_any():
    passage_continental = (
        "## Section 1\n\n"
        "From the shore line, out to a distance which may be anywhere from a few miles to a few hundred miles, "
        "runs the continental shelf, a gently sloping plateau that actually belongs to the continent.\n\n"
        "## Section 2\n\n"
        "For instance, if you are older you have less time to recover from any major losses, "
        "and you may want to avoid risky investments.\n"
    )
    bps = LinguisticEngine.build_discourse_blueprints(passage_continental, count=4, cefr_level="B2")
    stems = [bp.question_stem_prompt for bp in bps]
    assert not any("the continental in" in s.lower() for s in stems), stems
    assert not any("regarding any " in s.lower() or "mentioning any " in s.lower() for s in stems), stems


def test_irregular_plural_pence_no_singular_determiner_or_double_plural():
    ok, reasons = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
        "... close a ____", "pence", "noun"
    )
    assert ok is False
    assert any("singular determiner before plural noun" in r for r in reasons)

    sks = LinguisticEngine.build_precomputed_target_skeletons(
        [{"word": "pence", "part_of_speech": "noun", "definition": "[British English] a plural of penny"}],
        target_count=1,
        passage_level="A2",
    )
    assert len(sks) == 1
    sk = sks[0]
    assert sk["target_word"] == "pence"
    assert sk.get("cloze_slot_frame") == "... close at [number] ____"
    if sk.get("cloze_slot_frame"):
        ok_sk, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip(
            sk["cloze_slot_frame"], sk["target_word"], "noun"
        )
        assert ok_sk is True
    assert "dollar" not in (sk.get("prescribed_options") or [])


def test_currency_unit_detection_and_quiz_exclusion():
    for w in ("pence", "dollar", "euro", "cent", "shilling", "franc"):
        assert LinguisticEngine.is_currency_unit_word(w) is True, w
    assert LinguisticEngine.is_currency_unit_word(
        "pound", definition="the standard unit of money in the UK"
    ) is True
    assert LinguisticEngine.is_currency_unit_word("pound") is False
    for w in ("coin", "pay", "price", "sum", "salary", "profit", "money"):
        assert LinguisticEngine.is_currency_unit_word(w) is False, w

    batch = [
        {"word": "pence", "part_of_speech": "noun", "definition": "[British English] a plural of penny"},
        {"word": "thrifty", "part_of_speech": "adj", "definition": "careful to spend money wisely"},
        {"word": "sum", "part_of_speech": "noun", "definition": "an amount of money"},
    ]
    sks = LinguisticEngine.build_precomputed_target_skeletons(batch, target_count=3, passage_level="A2")
    targets = [sk["target_word"] for sk in sks]
    assert "pence" not in targets
    assert "thrifty" in targets and "sum" in targets


def test_untestable_quiz_target_excludes_seven_categories_and_keeps_general_concepts():
    should_block = [
        # 1. Currency
        ("pence", "noun", None),
        ("shilling", "noun", None),
        ("euro", "noun", None),
        # 2. Measurement units
        ("inch", "noun", None),
        ("ounce", "noun", None),
        ("hectare", "noun", None),
        ("kilogram", "noun", None),
        ("litre", "noun", None),
        # 3. Proper / geo nouns
        ("france", "noun", None),
        ("celsius", "noun", None),
        # 4. Calendar names
        ("monday", "noun", None),
        ("january", "noun", None),
        # 5. Abbreviations
        ("kg", "noun", "the written abbreviation of kilogram or kilograms"),
        # 6. Chemical elements / minerals / alkaloids
        ("nicotine", "noun", None),
        ("tungsten", "noun", None),
        ("granite", "noun", None),
        # 7. Specific flowers / plants / animal species
        ("puma", "noun", None),
        ("deer", "noun", None),
        ("viper", "noun", None),
        ("porpoise", "noun", None),
        ("tulip", "noun", None),
        ("orchid", "noun", None),
        ("carnation", "noun", None),
        ("blackberry", "noun", None),
        ("oak", "noun", None),
        ("pine", "noun", None),
        ("daisy", "noun", None),
    ]
    for w, pos, defn in should_block:
        assert LinguisticEngine.is_untestable_quiz_target(w, pos=pos, definition=defn) is True, w

    should_keep = [
        ("predator", "noun", None),
        ("prey", "noun", None),
        ("carnivore", "noun", None),
        ("herbivore", "noun", None),
        ("mammal", "noun", None),
        ("species", "noun", None),
        ("wildlife", "noun", None),
        ("livestock", "noun", None),
        ("parasite", "noun", None),
        ("crop", "noun", None),
        ("weed", "noun", None),
        ("vegetation", "noun", None),
        ("metal", "noun", "a hard, usually shiny substance such as iron, gold, or steel"),
        ("anniversary", "noun", "a date on which something special or important happened"),
        ("photon", "noun", "[technical] a unit of energy that carries light and has zero mass"),
        ("vicar", "noun", None),
        ("monastery", "noun", None),
        ("ashtray", "noun", None),
        ("status", "noun", None),
        # Non-noun POS uses must never be blocked
        ("plant", "verb", None),
        ("inch", "verb", None),
        ("rose", "verb", None),
        ("pound", "verb", None),
    ]
    for w, pos, defn in should_keep:
        assert LinguisticEngine.is_untestable_quiz_target(w, pos=pos, definition=defn) is False, (w, pos)

    batch = [
        {"word": "pence", "part_of_speech": "noun", "definition": "[British English] a plural of penny"},
        {"word": "inch", "part_of_speech": "noun", "definition": "a unit of length"},
        {"word": "puma", "part_of_speech": "noun", "definition": "a large wild cat"},
        {"word": "tulip", "part_of_speech": "noun", "definition": "a brightly coloured flower"},
        {"word": "nicotine", "part_of_speech": "noun", "definition": "a poisonous substance found in tobacco"},
        {"word": "status", "part_of_speech": "noun", "definition": "social or professional position"},
        {"word": "predator", "part_of_speech": "noun", "definition": "an animal that kills and eats other animals"},
        {"word": "metal", "part_of_speech": "noun", "definition": "a hard, usually shiny substance such as iron, gold, or steel"},
        {"word": "anniversary", "part_of_speech": "noun", "definition": "a date on which something special happened in a previous year"},
    ]
    sks = LinguisticEngine.build_precomputed_target_skeletons(batch, target_count=10, passage_level="B2")
    targets = {sk["target_word"] for sk in sks}
    assert targets.isdisjoint({"pence", "inch", "puma", "tulip", "nicotine"})
    assert {"status", "predator", "metal", "anniversary"}.issubset(targets)


def test_pedlex_pluralization_zero_anchor_frames_and_archaic_paronyms():
    # 1. PedLex-first & -woman/-man compound pluralization
    assert LinguisticEngine.pluralize_noun("sportswoman") == "sportswomen"
    assert LinguisticEngine.pluralize_noun("policeman") == "policemen"
    assert LinguisticEngine.pluralize_noun("spokeswoman") == "spokeswomen"
    assert LinguisticEngine.pluralize_noun("ox") == "oxen"
    assert LinguisticEngine.pluralize_noun("goose") == "geese"
    assert LinguisticEngine.pluralize_noun("human") == "humans"
    assert LinguisticEngine.pluralize_noun("roman") == "romans"
    assert LinguisticEngine.pluralize_noun("talisman") == "talismans"

    # 2. Zero-anchor determiner-only / generic placeholder / bare 'to ____' frames rejected
    ok_det, r_det = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... the ____", "skiers", "noun")
    assert ok_det is False and any("determiner-only" in r for r in r_det)
    ok_obj, r_obj = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... ____ [object]", "invigorate", "verb")
    assert ok_obj is False and any("generic placeholder" in r for r in r_obj)
    ok_pg, r_pg = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... ____ [person/group]", "astonished", "verb")
    assert ok_pg is False and any("generic placeholder" in r for r in r_pg)
    ok_to, r_to = LinguisticEngine.validate_cloze_slot_frame_roundtrip("... to ____", "adopt", "verb")
    assert ok_to is False and any("bare 'to ____'" in r for r in r_to)

    # 3. Severed PROPN subject or punctuation-separated PROPN never leaks into cloze frame
    f_paradigm = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Pius XII remained the paradigm of being a great leader.",
        "paradigm",
        "paradigm",
        "noun",
    )
    assert f_paradigm is None or "XII" not in f_paradigm
    f_tanker = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "Donson and Frudd - tanker drivers - were convicted of thefts.",
        "tanker",
        "tanker",
        "noun",
    )
    assert f_tanker is None or "frudd" not in f_tanker.lower()

    # 4. Archaic/literary low-frequency paronyms blocked when PedLex is enabled
    if LinguisticEngine.get_ldoce_entry("paramour"):
        assert LinguisticEngine.is_safe_orthographic_paronym("paradigm", "paramour", pos="n") is False


def test_paired_open_slot_frame_projection_and_pobj_preservation():
    f_raw = LinguisticEngine.derive_cloze_slot_frame_from_example(
        "A Labour government chose to sacrifice defence for welfare.",
        "sacrifice",
        "sacrifice",
        "verb",
    )
    assert f_raw == "... to ____ defence for welfare"

    sks = LinguisticEngine.build_precomputed_target_skeletons(
        [
            {
                "word": "sacrifice",
                "part_of_speech": "verb",
                "definition": (
                    "to willingly stop having something you want or doing something you like "
                    "in order to get something more important"
                ),
            }
        ],
        target_count=1,
        passage_level="B1",
    )
    assert len(sks) == 1
    fr = sks[0].get("cloze_slot_frame") or ""
    assert "____ [something] for [something]" in fr
    assert "defence" not in fr.lower()
    ok_rt, _ = LinguisticEngine.validate_cloze_slot_frame_roundtrip(fr, "sacrifice", "verb")
    assert ok_rt is True


def test_pronouns_never_indexed_or_selected_as_noun_distractors():
    """Pronouns like 'none' must never leak into noun fallback pools via `'noun' in 'pronoun'` or obscure WN synsets."""
    LinguisticEngine._CORPUS_FALLBACK_INDEX = None
    idx = LinguisticEngine._ensure_corpus_fallback_index()
    noun_pool = set(idx["tier1"]["n"]["all"]) | set(idx["tier2"]["n"]["all"])
    for pron in ("none", "someone", "nothing", "myself"):
        assert pron not in noun_pool, f"Pronoun '{pron}' leaked into noun fallback pool"

    assert LinguisticEngine._pos_ok("none", wn_pos="n") is False

    opts = LinguisticEngine.generate_vocab_distractors(
        "tone",
        "noun",
        definition="the general feeling or attitude expressed in a piece of writing, a speech, an activity etc",
        passage_level="B1",
    )
    assert "none" not in [o.lower() for o in opts], opts


def test_temporal_nouns_blocked_from_abstract_noun_collocation_peers():
    """Temporal nouns like 'winter' must not leak into 'penalty' distractors via shared adjectives."""
    assert LinguisticEngine.is_noun_ontology_compatible("penalty", "winter") is False

    md_penalty = """## [[penalty]] noun B1 `[countable]`
- **Definition**: a punishment for breaking a law, rule, or legal agreement
- **Quoted Sentence**: Make sure you pay immediately or a further penalty will apply.
- **Example Usage**: He could face the death penalty.
"""
    sks = LinguisticEngine.build_precomputed_target_skeletons(
        md_penalty, target_count=1, multi_word_ratio=0.0, passage_level="B1"
    )
    assert sks
    opts = [o.lower() for o in sks[0]["prescribed_options"]]
    assert "winter" not in opts, opts


def test_non_primary_sense_genus_bridging_and_pattern_anchor():
    """Secondary senses missing in WordNet ('toil' movement, 'spasm' emotion) must not drift to primary-sense distractors."""
    toil_opts = [
        o.lower()
        for o in LinguisticEngine.generate_vocab_distractors(
            "toiled",
            pos="verb",
            context_anchor="up",
            anchor_type="prep",
            definition="[literary] to move slowly and with great effort",
            passage_level="C1",
        )
    ]
    assert not ({"subcontract", "subcontracted", "occupy", "occupied"} & set(toil_opts)), toil_opts

    spasm_opts = [
        o.lower()
        for o in LinguisticEngine.generate_vocab_distractors(
            "spasm",
            pos="noun",
            context_anchor="of",
            anchor_type="prep",
            definition="a sudden strong feeling or reaction that you have for a short period of time",
            passage_level="C1",
        )
    ]
    assert not ({"bend", "sore", "limp"} & set(spasm_opts)), spasm_opts

    md_spasm = """## [[spasm]] noun C2
- **Definition**: a sudden strong feeling or reaction that you have for a short period of time
- **Quoted Sentence**: Worry is a spasm of the emotion; the mind catches hold of something and will not let it go.
- **Example Usage**: I felt a spasm of fear.
- **Collocations**: spasm of grief/laughter/coughing etc
- **Pattern**: *spasm of grief/laughter/coughing etc*
"""
    sks = LinguisticEngine.build_precomputed_target_skeletons(
        md_spasm, target_count=1, multi_word_ratio=0.0, passage_level="C1"
    )
    assert sks
    assert sks[0].get("context_anchor") == "of", sks[0]
    sk_opts = [o.lower() for o in sks[0]["prescribed_options"]]
    assert not ({"bend", "sore", "limp"} & set(sk_opts)), sk_opts


def test_partitive_of_family_blocks_double_key_and_harvests_safe_distractors():
    """Partitive `a ____ of` families block same-family double-keys and harvest safe cross-family partitives."""
    assert LinguisticEngine.double_key_collision("spasm", "spark", anchor="of", pos="noun")[0] is True
    assert LinguisticEngine.double_key_collision("spasm", "wave", anchor="of", pos="noun")[0] is True

    res_opts, res_meta = LinguisticEngine.generate_vocab_distractors(
        "spasm",
        pos="noun",
        context_anchor="of",
        anchor_type="prep",
        definition="a sudden strong feeling or reaction that you have for a short period of time",
        return_metadata=True,
        passage_level="C1",
    )
    opts = [o.lower() for o in res_opts]
    assert len(opts) == 3
    assert "relaxation" not in opts, opts
    emotion_burst = {"spark", "wave", "surge", "pang", "fit", "burst", "bout", "outburst", "flash"}
    assert not (emotion_burst & set(opts)), opts
    safe_cross = {"pinch", "absence", "batch", "routine", "lump", "shortage", "cluster", "habit", "slab", "deficit", "chunk", "remnant", "lack", "residue"}
    assert set(opts) <= safe_cross, opts
    assert all(res_meta.get(o) == "partitive_of_family" for o in res_opts), res_meta


def test_dynamic_prefix_swap_peers_harvest_same_root_families():
    """Dynamic prefix-swap recall harvests same-root different-prefix and same-compound-prefix peers."""
    displace_peers = set(LinguisticEngine.get_prefix_swap_peers("displace", pos="verb", limit=3))
    assert displace_peers & {"misplace", "replace"}, displace_peers

    persist_peers = set(LinguisticEngine.get_prefix_swap_peers("persist", pos="verb", limit=3))
    assert persist_peers & {"insist", "resist", "consist"}, persist_peers

    outlook_peers = set(LinguisticEngine.get_prefix_swap_peers("outlook", pos="noun", limit=3))
    assert outlook_peers & {"outcome", "outlet", "outline", "outbreak", "outset", "outrage"}, outlook_peers


def test_confusable_derivational_clusters_harvest_false_friends():
    """Curated derivational false-friend clusters surface high-value confusables without family false-positives."""
    ind_opts = {
        o.lower()
        for o in LinguisticEngine.generate_vocab_distractors("industrial", pos="adj", passage_level="C1")
    }
    assert "industrious" in ind_opts, ind_opts

    comp_opts = {
        o.lower()
        for o in LinguisticEngine.generate_vocab_distractors("comparable", pos="adj", passage_level="C1")
    }
    assert "comparative" in comp_opts, comp_opts

    consc_opts = {
        o.lower()
        for o in LinguisticEngine.generate_vocab_distractors("conscience", pos="noun", passage_level="C1")
    }
    assert consc_opts & {"consciousness", "consensus"}, consc_opts


def test_processor_core_has_no_raw_spacy_or_wordnet_calls():
    """Architectural gate: processor_core must never call get_spacy/get_wordnet directly."""
    from pathlib import Path

    proc_dir = Path(__file__).resolve().parent.parent / "librarian" / "processor_core"
    forbidden = ("get_spacy(", "get_wordnet(", "_wordnet_pos(")
    for py_path in sorted(proc_dir.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in src, f"{py_path.name} still calls {pat}"


def test_has_lexicon_entry_strict_pedlex_when_available():
    """When PedLex is active, has_lexicon_entry strictly requires PedLex senses without WordNet fallback."""
    assert LinguisticEngine.has_lexicon_entry("concern") is True
    assert LinguisticEngine.has_lexicon_entry("nonexistent_zxqv_word") is False


def test_vocab_distractors_lazy_wordnet_wsd_fallback():
    """High-tier PedLex items skip secondary WordNet WSD; disabled/sparse cases trigger fallback."""
    from unittest.mock import patch

    calls = []
    orig_fn = LinguisticEngine._populate_wordnet_wsd_fallback.__func__

    @classmethod
    def spy_fallback(cls, wsd_ctx):
        calls.append(wsd_ctx["clean_target"])
        return orig_fn(cls, wsd_ctx)

    LinguisticEngine._populate_wordnet_wsd_fallback = spy_fallback
    try:
        # 1. Strong Tier-0 PedLex items should produce 3 distractors without invoking Phase 1B WordNet WSD
        for w, p, defn in (
            ("concern", "noun", "something that is important to you or that involves you"),
            ("illustrate", "verb", "to make the meaning of something clearer by giving examples"),
        ):
            calls.clear()
            dists = LinguisticEngine.generate_vocab_distractors(
                w, pos=p, definition=defn, passage_level="B1"
            )
            assert len(dists) == 3, (w, dists)
            assert calls == [], f"Expected lazy WordNet WSD skip for '{w}', got calls={calls}"

        # 2. Abstract-noun ontology guard must still block physical artifacts even when WSD is skipped
        calls.clear()
        prin_dists = LinguisticEngine.generate_vocab_distractors(
            "principle",
            pos="noun",
            definition="a moral rule or belief about what is right and wrong",
            passage_level="B2",
        )
        assert len(prin_dists) == 3
        for d in prin_dists:
            assert LinguisticEngine.is_noun_ontology_compatible("principle", d)

        # 3. Disabling PedLex forces WordNet WSD fallback
        calls.clear()
        with patch.object(LinguisticEngine, "_is_pedlex_disabled", return_value=True):
            fb_dists = LinguisticEngine.generate_vocab_distractors(
                "concern",
                pos="noun",
                definition="something that is important to you or that involves you",
                passage_level="B1",
            )
            assert len(fb_dists) == 3
            assert calls == ["concern"]
    finally:
        LinguisticEngine._populate_wordnet_wsd_fallback = classmethod(orig_fn)
