import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.quiz_reading_models import (
    DiscourseRelationType,
    DistractorFallacyOperator,
    INFERENCE_TRIGGER_REGEX,
)


def test_nce_b3l01_extracts_causal_and_modality_spans():
    txt = Path("wiki/NCE_Book_3_Lesson_01/sources/NCE_Book_3_Lesson_01.md").read_text(encoding="utf-8").split("---", 2)[2]
    graph = LinguisticEngine.extract_discourse_graph(txt)
    assert len(graph.causal_chains) >= 2
    assert len(graph.modality_spans) >= 2


def test_nce_reading_blueprints_have_clean_topic_subjects():
    for u in ("NCE_Book_3_Lesson_01", "NCE_Book_3_Lesson_05", "NCE_Book_3_Lesson_10", "NCE_Book_4_Lesson_01"):
        txt = Path(f"wiki/{u}/sources/{u}.md").read_text(encoding="utf-8").split("---", 2)[2]
        cefr = LinguisticEngine.calculate_text_cefr(txt)
        bps = LinguisticEngine.build_discourse_blueprints(txt, count=5, cefr_level=cefr)
        stems = " ".join(bp.question_stem_prompt for bp in bps)
        assert "the any zoo" not in stems
        assert "regarding African?" not in stems
        assert "regarding Hundreds?" not in stems
        assert "regarding Polynesian?" not in stems


def test_neutral_narrative_downgrades_missing_causal_and_modality_to_factual():
    neutral_text = (
        "Paragraph one.\n\n"
        "John walked down the quiet street and opened the wooden gate before noon. "
        "He placed the old parcel beside the stone bench and checked his watch.\n\n"
        "Mary arrived at the small station and bought a ticket to York. "
        "She sat near the window and read a short letter from her brother.\n\n"
        "Later they met at the market square and carried the baskets home together."
    )
    graph = LinguisticEngine.extract_discourse_graph(neutral_text)
    assert len(graph.causal_chains) == 0
    assert len(graph.modality_spans) == 0

    bps = LinguisticEngine.build_discourse_blueprints(neutral_text, count=5, cefr_level="B1")
    for bp in bps:
        if bp.item_index in (2, 5):
            assert bp.skill_type == DiscourseRelationType.FACTUAL_MECHANISM


def test_topic_noun_skips_discourse_pobj_and_lowercases_initial_determiner():
    text = (
        "On the other hand, noise in modern hospitals can delay recovery because patients lose sleep.\n\n"
        "In front of the clinic, tall trees block traffic sounds. "
        "However, sirens still disturb the ward at night, so doctors must adjust schedules.\n\n"
        "Another patient reported headaches after the construction began. "
        "As a result, the hospital installed acoustic panels to protect patients."
    )
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B2")
    stems = "\n".join(bp.question_stem_prompt for bp in bps)
    assert "other hand" not in stems
    assert "the front" not in stems
    assert "Another patient" not in stems


def test_causal_clause_spacy_gate_rejects_pp_for_and_as():
    text = (
        "The search proved difficult, for the puma was often observed miles away.\n\n"
        "As no pumas had been reported missing from any zoo, this one must have escaped.\n\n"
        "Mrs. Eleanor Ramsay has shared a flat with her cat, Rastus, for a great many years.\n\n"
        "As a shipbuilder, Cockerell was trying to find a solution to wave resistance.\n\n"
        "As it happens, a razor that is safe in Europe is unlikely to electrocute Americans.\n\n"
        "As we were walking past a shop, he held a diamond firmly against the window.\n\n"
        "He waited, for a long time, and then left the station quietly.\n\n"
        "Many firms, for instance, have great difficulty finding technical books."
    )
    graph = LinguisticEngine.extract_discourse_graph(text)
    causal_texts = "\n".join(s for _, _, s in graph.causal_chains)
    assert "for the puma was often observed" in causal_texts
    assert "As no pumas had been reported" in causal_texts
    assert "for a great many years" not in causal_texts
    assert "As a shipbuilder" not in causal_texts
    assert "As it happens" not in causal_texts
    assert "As we were walking" not in causal_texts
    assert "for a long time" not in causal_texts
    assert "for instance" not in causal_texts


def test_causal_since_and_leads_distinction_and_inference_triggers():
    text = (
        "Rastus leads an orderly life in the quiet suburb.\n\n"
        "Ever since, people have disagreed about the ship.\n\n"
        "Since that time, various types of hovercraft have appeared.\n\n"
        "Since the road was flooded, we turned back to the village.\n\n"
        "So, for the time being, biomass has too many costly drawbacks.\n\n"
        "So far, researchers have found no simple answer.\n\n"
        "Only recently has it become profitable to pump water from this depth."
    )
    graph = LinguisticEngine.extract_discourse_graph(text)
    causal_texts = "\n".join(s for _, _, s in graph.causal_chains)
    assert "Rastus leads an orderly life" not in causal_texts
    assert "Ever since" not in causal_texts
    assert "Since that time" not in causal_texts
    assert "Since the road was flooded" in causal_texts
    assert "So, for the time being" in causal_texts
    assert "So far, researchers" not in causal_texts

    inf_texts = "\n".join(s for _, _, s in graph.inference_spans)
    assert "Only recently has it become profitable" in inf_texts


def test_cet4_exposed_topic_noun_question_and_attribution_fixes():
    p_aquifers = (
        "California has been facing a drought for many years now, with certain areas pumping freshwater. "
        "The problem is growing as the population of the state continues to expand. "
        "New research has found deep water reserves under the state which could help solve their drought crisis. "
        "Previous drilling of wells could only reach depths of 1,000 feet, but due to new pumping practices, water deeper than this can now be extracted.\n\n"
        "As the water is pumped out, the vacant space left is compacted by the weight of the earth above.\n\n"
        "Even though pumping from these depths is expensive, it is still cheaper than desalinating ocean water.\n\n"
        "One problem with these sources is that the deep water also has a higher level of salt than shallower aquifers."
    )
    bps1 = LinguisticEngine.build_discourse_blueprints(p_aquifers, count=5, cefr_level="B2")
    stems1 = "\n".join(bp.question_stem_prompt for bp in bps1)
    assert "New research" not in stems1
    assert "One problem" not in stems1
    assert "author's perspective" not in stems1

    p_women = (
        "According to a new Pew Research Center survey, most Americans find women indistinguishable from men.\n\n"
        "According to the public, at least, it is not that they lack toughness or proper skill sets.\n\n"
        "Although economic research has shown that career interruptions may make it harder, few cite this.\n\n"
        "Similar shares say the electorate and corporate America are just not ready to put more women in top positions."
    )
    bps2 = LinguisticEngine.build_discourse_blueprints(p_women, count=5, cefr_level="B2")
    stems2 = "\n".join(bp.question_stem_prompt for bp in bps2)
    assert "regarding the public" not in stems2
    assert "regarding America?" not in stems2

    p_ai = (
        "The AlphaGo program's victory is an example of how smart computers have become.\n\n"
        "But can artificial intelligence (AI) machines act ethically, meaning can they be honest and fair?\n\n"
        "As driverless cars improve, they will save lives and make fewer mistakes than human drivers.\n\n"
        "Microsoft's chatbot Taylor was designed to learn from the messages she received from young users. "
        "When she started repeating offensive messages, Microsoft turned her off immediately.\n\n"
        "The unpredictability of the real world may bring to the surface a troubling software problem.\n\n"
        "Eric Schmidt thinks advances in AI will make human beings smarter and more able."
    )
    bps3 = LinguisticEngine.build_discourse_blueprints(p_ai, count=5, cefr_level="B2")
    assert all("?" not in bp.anchor_sentence_text for bp in bps3)


def test_while_vbg_not_contrast_and_fallback_anchor_downgrades_skill():
    text = (
        "It is due to your honorable bodies to explain why we love our country.\n\n"
        "The land on which we stand was received as an inheritance from our ancestors.\n\n"
        "Dr. Sasaki re-ran the experiment while presenting the sleeping participants with beeps.\n\n"
        "We know it is said of late by the State of Georgia that we have forfeited this right.\n\n"
        "Our children have kept this land peacefully for many generations."
    )
    graph = LinguisticEngine.extract_discourse_graph(text)
    assert all("while presenting" not in s for _, _, s in graph.contrast_spans)

    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B2")
    item2 = next(bp for bp in bps if bp.item_index == 2)
    assert item2.skill_type == DiscourseRelationType.FACTUAL_MECHANISM
    assert "consequence or cause" not in item2.question_stem_prompt

    stems = "\n".join(bp.question_stem_prompt for bp in bps)
    if "State of Georgia" in stems:
        assert "the State of Georgia" in stems


def test_topic_noun_whales_corporate_america_and_approximators():
    text = (
        "Whales might also use sound to detect the seabed or polar ice packs.\n\n"
        "Similar shares say the electorate and corporate America are just not ready to put more women in top positions.\n\n"
        "Nearly twice as many women than men ages 18-44 reported feeling exhausted, according to a recent study.\n\n"
        "However, these patterns may change as workplace policies evolve over the next decade.\n\n"
        "Because economic conditions vary widely, researchers continue to track long-term trends."
    )
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B2")
    stems = "\n".join(bp.question_stem_prompt for bp in bps)
    assert "Whales" not in stems
    assert "regarding America?" not in stems
    assert "the nearly twice" not in stems


def test_but_contrast_and_epistemic_vs_ability_could():
    text = (
        "But the school system had not done all it could to keep the schools open.\n\n"
        "America's injured workers could sue for damages in a court of law, but they still faced tough legal barriers.\n\n"
        "This difference in handling conflict could be the deciding factor in promotions.\n\n"
        "She was not only talented, but also hardworking."
    )
    graph = LinguisticEngine.extract_discourse_graph(text)
    contrast_texts = "\n".join(s for _, _, s in graph.contrast_spans)
    modality_texts = "\n".join(s for _, _, s in graph.modality_spans)

    assert "But the school system" in contrast_texts
    assert "injured workers could sue" in contrast_texts
    assert "not only talented, but also" not in contrast_texts

    assert "But the school system" not in modality_texts
    assert "injured workers could sue" not in modality_texts
    assert "could be the deciding factor" in modality_texts


def test_rhetorical_function_example_purpose_and_literal_off_purpose():
    text = (
        "Modern artificial intelligence systems have achieved remarkable success in structured games.\n\n"
        "The AlphaGo program's victory is an example of how smart computers have become.\n\n"
        "Driverless cars are already tested on public highways to reduce human driving errors.\n\n"
        "Software engineers continue to refine safety protocols for real-world deployment.\n\n"
        "The unpredictability of real environments may bring troubling problems to the surface."
    )
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B2")
    rf_bps = [bp for bp in bps if bp.skill_type == DiscourseRelationType.RHETORICAL_FUNCTION]
    assert len(rf_bps) == 1
    rf = rf_bps[0]
    ops = [d.operator for d in rf.distractors]
    assert DistractorFallacyOperator.LITERAL_BUT_OFF_PURPOSE in ops
    assert DistractorFallacyOperator.TRUE_BUT_IRRELEVANT in ops
    assert "illustrate" in rf.question_stem_prompt.lower() or "mention" in rf.question_stem_prompt.lower()


def test_attributed_modality_names_explicit_source():
    text = (
        "Artificial intelligence is transforming modern workplaces across many industries.\n\n"
        "According to a new Pew Research Center survey, women may outperform men in organized leadership.\n\n"
        "However, structural barriers continue to limit executive promotions in many firms.\n\n"
        "Because workplace norms evolve slowly, companies must review their evaluation practices.\n\n"
        "Eric Schmidt thinks advances in AI will likely make human beings more capable.\n\n"
        "Overall, organizations need to adapt thoughtfully to emerging workplace technologies."
    )
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B2")
    mod_bps = [bp for bp in bps if bp.skill_type == DiscourseRelationType.MODALITY_HEDGING]
    assert len(mod_bps) == 1
    stem = mod_bps[0].question_stem_prompt
    assert ("Pew Research Center survey" in stem) or ("Eric Schmidt" in stem)
    assert "author's perspective" not in stem


def test_true_but_irrelevant_prefers_non_adjacent_paragraphs():
    from pathlib import Path

    src_p = Path("wiki/Book_2_Unit_1_Section_A/sources/Book_2_Unit_1_Section_A.md")
    text = src_p.read_text(encoding="utf-8")
    graph = LinguisticEngine.extract_discourse_graph(text)
    sent_to_para = {sid: sec_idx for sec_idx, sid, _sent in graph.sentence_pool}

    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B1")
    checked = 0
    for bp in bps:
        if bp.target_paragraph_index >= 1 and bp.skill_type != DiscourseRelationType.MACRO_GIST:
            for d in bp.distractors:
                if d.operator == DistractorFallacyOperator.TRUE_BUT_IRRELEVANT and d.source_reference:
                    ref_para = sent_to_para.get(d.source_reference)
                    assert ref_para is not None
                    assert abs(ref_para - bp.target_paragraph_index) >= 2, (
                        f"Expected non-adjacent ref (>=2 paras apart), got target={bp.target_paragraph_index}, "
                        f"ref={ref_para} ({d.source_reference})"
                    )
                    checked += 1
    assert checked >= 3


def test_topic_np_skips_partitive_bulk_and_quantifier_little():
    from pathlib import Path

    src_p = Path("wiki/Book_2_Unit_1_Section_A/sources/Book_2_Unit_1_Section_A.md")
    text = src_p.read_text(encoding="utf-8")
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B1")
    stems = [bp.question_stem_prompt.lower() for bp in bps]
    assert not any("the bulk" in s for s in stems), stems
    assert not any("the little grammar" in s for s in stems), stems


def test_concessive_but_does_not_emit_contrast_stem_while_explicit_contrast_does():
    concessive_text = (
        "Training elephants requires clear rules and consistent daily routines across every stage.\n\n"
        "Because young elephants feel anxious near new handlers, trainers start with quiet feeding. "
        "Caregivers keep loud noises away from the stalls during the first week.\n\n"
        "Such extreme cases must probably be taken with a grain of salt, "
        "but they do underline the general principle that the relationship between elephant "
        "and mahout is the key to successful training. "
        "Handlers check rope tension every morning before walking to the yard.\n\n"
        "Each trainer carries a wooden staff while guiding animals to the river."
    )
    bps_conc = LinguisticEngine.build_discourse_blueprints(
        concessive_text, count=5, cefr_level="B2"
    )
    rc_conc = [
        bp for bp in bps_conc if bp.skill_type == DiscourseRelationType.RHETORICAL_CONTRAST
    ]
    assert len(rc_conc) == 1
    stem_conc = rc_conc[0].question_stem_prompt.lower()
    assert "what contrast" not in stem_conc
    assert "what difference or contrast" not in stem_conc
    assert "key point or qualification" not in stem_conc
    assert "what must happen" in stem_conc or "what specific claim" in stem_conc

    explicit_contrast_text = (
        "Modern power grids balance renewable generation across interconnected regional stations.\n\n"
        "Because transmission lines lose voltage over long distances, engineers place transformers nearby.\n\n"
        "Solar batteries store daytime sunlight reliably, whereas wind output varies across hours. "
        "Operators log hourly turbine output from coastal weather towers.\n\n"
        "Maintenance crews inspect copper cables across rural substations every autumn."
    )
    bps_exp = LinguisticEngine.build_discourse_blueprints(
        explicit_contrast_text, count=5, cefr_level="B2"
    )
    rc_exp = [
        bp for bp in bps_exp if bp.skill_type == DiscourseRelationType.RHETORICAL_CONTRAST
    ]
    assert len(rc_exp) == 1
    assert "contrast" in rc_exp[0].question_stem_prompt.lower()


def test_strong_evaluative_modality_does_not_claim_cautious_view_and_no_hardcoded_riders():
    strong_text = (
        "Inspectors examined older steel bridges after winter floods weakened northern highways.\n\n"
        "Because salt water corroded several main joints, crews closed two outer lanes early.\n\n"
        "City engineers installed fresh sensors along concrete arches instead of waiting for spring.\n\n"
        "Crews photographed every concrete pillar along the river bank from dawn until noon.\n\n"
        "Unfortunately, the tragic collapse was disturbing and convinced inspectors that delayed repairs failed commuters.\n\n"
        "Officials scheduled permanent steel reinforcement across nearby crossings throughout the region."
    )
    bps_c1 = LinguisticEngine.build_discourse_blueprints(
        strong_text, count=5, cefr_level="C1"
    )
    mod_c1 = [
        bp for bp in bps_c1 if bp.skill_type == DiscourseRelationType.MODALITY_HEDGING
    ]
    assert len(mod_c1) == 1
    assert "attitude or evaluation" in mod_c1[0].question_stem_prompt.lower()
    assert "cautious view" not in mod_c1[0].question_stem_prompt.lower()

    bps_a2 = LinguisticEngine.build_discourse_blueprints(
        strong_text, count=5, cefr_level="A2"
    )
    mod_a2 = [
        bp for bp in bps_a2 if bp.skill_type == DiscourseRelationType.MODALITY_HEDGING
    ]
    assert len(mod_a2) == 1
    for d in mod_a2[0].distractors:
        assert "riders" not in d.blueprint_instruction.lower()


def test_inference_trigger_regex_excludes_low_signal_literal_words():
    assert not INFERENCE_TRIGGER_REGEX.search("Trains carry passengers without luggage this year.")
    assert not INFERENCE_TRIGGER_REGEX.search("An inexpensive budget plan helps new readers.")
    assert INFERENCE_TRIGGER_REGEX.search("This technique is no longer used unless tested.")
    assert INFERENCE_TRIGGER_REGEX.search("Only recently did engineers find the leak.")


def test_example_function_fallback_avoids_bare_this_example():
    text = (
        "Early steam engines needed constant cleaning and skilled daily care in factories.\n\n"
        "Because coal dust clogged narrow valves, workers brushed the pipes every evening.\n\n"
        "For example, older pistons often overheat during long shifts at textile mills.\n\n"
        "Foremen checked water gauges every hour before starting heavy looms."
    )
    for lvl in ("A2", "B2", "C1"):
        bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level=lvl)
        rf_bps = [bp for bp in bps if bp.skill_type == DiscourseRelationType.RHETORICAL_FUNCTION]
        assert len(rf_bps) >= 1
        for bp in rf_bps:
            assert "this example" not in bp.question_stem_prompt.lower()


def test_lesson36_reading_causal_contrast_stems_and_distant_ref_hygiene():
    text = (
        "If a nation is essentially disunited, it is left to the government to hold it together. "
        "This increases the expense of government, and reduces correspondingly the amount of economic resources "
        "that could be used for developing the country. "
        "Where the cost of government is high, resources for development are correspondingly low.\n\n"
        "This may be illustrated by comparing the position of a nation with that of a private business enterprise. "
        "An enterprise has to incur certain costs and expenses in order to stay in business. "
        "It will be low because it will be necessary to have only one man looking after each job, "
        "without having another man to check upon what he is doing.\n\n"
        "It is precisely the same with a nation. "
        "But if a nation is disunited, the government cannot be sure that the actions of the people will be in the "
        "interests of the nation; and it will have to watch, check, and control the people accordingly. "
        "A disunited nation therefore has to incur unduly high costs of government."
    )
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B1")
    causal_bps = [bp for bp in bps if bp.skill_type == DiscourseRelationType.CAUSAL_CHAIN]
    assert len(causal_bps) == 1
    c_stem = causal_bps[0].question_stem_prompt.lower()
    assert "reason or outcome" not in c_stem
    assert "main reason" in c_stem or "why does" in c_stem

    rc_bps = [bp for bp in bps if bp.skill_type == DiscourseRelationType.RHETORICAL_CONTRAST]
    assert len(rc_bps) == 1
    r_stem = rc_bps[0].question_stem_prompt.lower()
    assert "key point or qualification" not in r_stem
    tbi = [d for d in rc_bps[0].distractors if d.operator == DistractorFallacyOperator.TRUE_BUT_IRRELEVANT]
    assert len(tbi) == 1
    assert not tbi[0].source_text.lower().startswith("this increases the expense")


def test_l1_reading_gate_rejects_vague_template_stem_and_dangling_anaphor():
    from librarian.evaluator_core.scorer_pedagogy_quiz import validate_quiz_item

    vague_item = {
        "question": "Based on Paragraph 2, what specific reason or outcome is explained regarding overheads?",
        "options": [
            "Overheads stay low when one worker handles each task.",
            "Only one worker per job guarantees maximum profit.",
            "The state must maintain unity across divided regions.",
            "Checkers always reduce the cost of management.",
        ],
        "correct_answer_index": 0,
        "explanation": "Paragraph 2 explains why overheads stay low.",
    }
    defects_v = []
    ok_v, _flags_v = validate_quiz_item(vague_item, set(), {}, item_index=0, defects=defects_v)
    assert not ok_v
    assert any(d.get("code") == "vague_template_stem" for d in defects_v)

    anaphor_item = {
        "question": "In Paragraph 3, what must the government do when national unity is lacking?",
        "options": [
            "This increases the expense of government and reduces development resources.",
            "The government must closely monitor and regulate citizens' actions.",
            "Leaders can rely completely on citizens acting responsibly.",
            "Authorities never need to inspect public activities.",
        ],
        "correct_answer_index": 1,
        "explanation": "Paragraph 3 states that the government must watch, check, and control people.",
    }
    defects_a = []
    ok_a, _flags_a = validate_quiz_item(anaphor_item, set(), {}, item_index=1, defects=defects_a)
    assert not ok_a
    assert any(d.get("code") == "dangling_anaphor_option" for d in defects_a)


def test_reading_prompt_places_passage_first_and_strips_internal_sentence_ids():
    import pathlib

    prompt_md = pathlib.Path("librarian/prompts/reading_quiz.md").read_text(encoding="utf-8")
    assert prompt_md.index("PASSAGE:") < prompt_md.index("DISCOURSE COMPREHENSION BLUEPRINTS & MICRO-TASKS:")

    text = (
        "If a nation is essentially disunited, it is left to the government to hold it together. "
        "Where the cost of government is high, resources for development are correspondingly low.\n\n"
        "An enterprise has to incur certain costs and expenses in order to stay in business. "
        "It will be low because it will be necessary to have only one man looking after each job.\n\n"
        "It is precisely the same with a nation. "
        "But if a nation is disunited, the government must watch, check, and control the people accordingly."
    )
    bps = LinguisticEngine.build_discourse_blueprints(text, count=5, cefr_level="B1")
    formatted = LinguisticEngine.format_reading_micro_task_blueprints(bps)
    assert "[S-" not in formatted
    assert "(Reference:" not in formatted
    assert "3-gram" not in formatted
    assert "zero 3-gram" not in formatted.lower()
    assert "the above anchor sentence" in formatted
    assert "from a DIFFERENT paragraph (NOT Paragraph" in formatted
    assert "minor local detail from one paragraph" in formatted

    item_blocks = [blk for blk in formatted.split("### Item ") if blk.strip()]
    for blk in item_blocks[1:]:
        anchor_line = [ln for ln in blk.splitlines() if ln.startswith("- **Anchor Sentence**: ")][0]
        anchor_val = anchor_line.split(": ", 1)[1].strip('"')
        assert blk.count(anchor_val) == 1


