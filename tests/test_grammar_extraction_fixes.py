import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from librarian.grammar_patterns import GrammarPatternEngine
from librarian.linguistics import LinguisticEngine


def test_precision_fixes_eliminate_five_nce_false_positives():
    nlp = LinguisticEngine.get_spacy()
    gp = GrammarPatternEngine.get_engine(nlp)

    # 1. Post-nominal 'picking blackberries' must NOT be Gerundial Subject Nominalization
    s_gerund_fp = "The hunt for the puma began in a small village where a woman picking blackberries saw 'a large cat' only five yards away from her."
    f_gerund = LinguisticEngine.generate_cobuild_formula(s_gerund_fp)
    assert "Gerund" not in f_gerund

    # 2. Human subject 'experts' must NOT trigger inanimate_subject_packaging
    s_inanim_fp = "It immediately ran away when she saw it, and experts confirmed that a puma will not attack a human being unless it is cornered."
    m_inanim = gp.match_sentence(nlp(s_inanim_fp))
    assert all(m["pattern_id"] != "inanimate_subject_packaging" for m in m_inanim)

    # 3. 'get used to' must NOT be classified as Agentless Passive
    s_used_fp = "'We'll get used to that, Bill,' said the vicar."
    assert LinguisticEngine.classify_grammar_dependency(s_used_fp) is None
    assert "[be/modal be] + [V-ed]" not in LinguisticEngine.generate_cobuild_formula(s_used_fp)

    # 4. 'made tools of stone, especially flint, because this is easier to shape' must NOT match complex_transitive_adj_complement
    s_comp_fp = "Fortunately, however, ancient men made tools of stone, especially flint, because this is easier to shape than other kinds."
    m_comp = gp.match_sentence(nlp(s_comp_fp))
    assert all(m["pattern_id"] != "complex_transitive_adj_complement" for m in m_comp)

    # 5. 'Looking at his watch, he saw..., but the bell struck...' must NOT emit both parataxis_verb_stacking and nonfinite_participial_adjunct
    s_part = "Looking at his watch, he saw that it was one o'clock, but the bell struck thirteen times before it stopped."
    m_part = [m["pattern_id"] for m in gp.match_sentence(nlp(s_part))]
    assert not ("parataxis_verb_stacking" in m_part and "nonfinite_participial_adjunct" in m_part)


def test_recall_upgrades_detect_separated_appositive_causative_modal_and_neither():
    # 1. Separated appositive that-clause
    s_appos = "When reports came into London Zoo that a wild puma had been spotted forty-five miles south of London, they were not taken seriously."
    assert "[Shell Noun: report]" in LinguisticEngine.generate_cobuild_formula(s_appos, category="Cohesion & Framing")

    # 2. Causative passive have + Object + V-ed
    s_caus = "Our vicar has never managed to get enough money to have the church clock repaired."
    assert "have + [Object] + [V-ed]" in LinguisticEngine.generate_cobuild_formula(s_caus, category="Information Packaging")

    # 3. Modal perfect deduction
    s_mod = "This one must have been in the possession of a private collector and somehow managed to escape."
    assert "must + have + [V-ed]" in LinguisticEngine.generate_cobuild_formula(s_mod, category="Logic & Stance")

    # 4. Correlative neither... nor... & extended so... that...
    s_neith = "So archaeologists have neither history nor legends to help them to find out where the first 'modern men' came from."
    assert LinguisticEngine.generate_cobuild_formula(s_neith, category="Rhetoric & Emphasis") == "neither + [NP/VP] + nor + [NP/VP]"

    s_so = "But the first people who were like ourselves lived so long ago that even their sagas, if they had any, are forgotten."
    assert LinguisticEngine.generate_cobuild_formula(s_so, category="Rhetoric & Emphasis") == "[S] + [be/V] + so + [Adj/Adv] + that + [Result Clause]"

    s_such = "The exhibition was such a massive event that it attracted thousands of visitors."
    assert LinguisticEngine.generate_cobuild_formula(s_such, category="Rhetoric & Emphasis") == "[S] + [be/V] + such + [NP] + that + [Result Clause]"


def test_profile_mapping_and_new_precision_and_inversion_guards():
    nlp = LinguisticEngine.get_spacy()
    gp = GrammarPatternEngine.get_engine(nlp)

    # 1. Pied-piped relative with leading 'However,' must map to relative clause, not Discourse Stance
    prof_rel = LinguisticEngine.match_cobuild_grammar_profile(
        "[NP] + in + which + [Clause]",
        "However, he had at last been allowed to send a fax in which he informed the editor that he had been arrested.",
        category="Information Packaging",
    )
    assert "Relative" in prof_rel["name"]

    # 2. Causative passive & Modal perfect with ', but' must NOT map to Adversative Coordination
    prof_caus = LinguisticEngine.match_cobuild_grammar_profile(
        "[Subject] + have + [Object] + [V-ed]",
        "Our vicar is always raising money, but he has never managed to have the church clock repaired.",
        category="Information Packaging",
    )
    assert "Causative Passive" in prof_caus["name"]

    prof_mod = LinguisticEngine.match_cobuild_grammar_profile(
        "[Subject] + may + have + [V-ed]",
        "They may also have used wood and skins, but these have rotted away.",
        category="Logic & Stance",
    )
    assert "Modal Perfect" in prof_mod["name"]

    # 3. Interrupted progressive 'we are, in part, admitting' must NOT be participial adjunct
    s_prog = "When we use a phrase like 'it serves him right', we are, in part, admitting that a certain set of circumstances has enabled us to say this."
    assert all(m["pattern_id"] != "nonfinite_participial_adjunct" for m in gp.match_sentence(nlp(s_prog)))

    # 4. 'We're got more garages' must NOT be passive; 'Let us get down to' must NOT be causative bare infinitive
    assert LinguisticEngine.classify_grammar_dependency("'We're got more garages with smart people,' Mead observes.") is None
    s_let = "Let us get down to fundamentals and agree that the young are after all human beings."
    assert all(m["pattern_id"] != "causative_bare_infinitive" for m in gp.match_sentence(nlp(s_let)))

    # 5. Conditional if-omission inversion & concessive as-inversion
    s_if_inv = "Had he known the truth, he would have acted differently."
    assert "Had + [Subject]" in LinguisticEngine.generate_cobuild_formula(s_if_inv, category="Rhetoric & Emphasis")
    g_if = LinguisticEngine.mine_grammar_skeletons({"S-1": s_if_inv}, target_count=5)
    assert any("Had + [Subject]" in it["pattern_formula"] for it in g_if)

    s_as_inv = "Young as he is, he has great experience in this field."
    assert LinguisticEngine.classify_grammar_dependency(s_as_inv) == "Rhetoric & Emphasis"
    assert "[Adj/Adv/Noun] + as + [Subject]" in LinguisticEngine.generate_cobuild_formula(s_as_inv, category="Rhetoric & Emphasis")


def test_grammar_extraction_finite_passive_no_matter_and_nonrestrictive_who():
    """Finite passive clauses must not be mislabeled as V-ed adjuncts; No matter how & , who must match anchors."""
    s_passive = "Broadly speaking, human beings may be divided into three classes: those who are toiled to death, those who are worried to death,and those who are bored to death."
    formula_p = LinguisticEngine.generate_cobuild_formula(s_passive, category="Information Packaging")
    assert "[V-ed Phrase]" not in formula_p, formula_p

    s_nomatter = "Traditional custom, taken the world over, is a mass of detailed behaviour more astonishing than what any one person can ever evolve in individual actions, no matter how aberrant."
    prof_nm = LinguisticEngine.match_cobuild_grammar_profile(
        "No matter how + [S], [S] + [VP]",
        s_nomatter,
        category="Logic & Stance",
    )
    imit_nm, _ = LinguisticEngine._select_profile_variant(
        prof_nm, s_nomatter, s_nomatter, set(), set(), formula="No matter how + [S], [S] + [VP]"
    )
    assert "no matter how" in imit_nm.lower(), imit_nm

    s_who = "It is no use inviting the politician or the professional or business man, who has been working or worrying about serious things for six days, to work or worry about trifling things at the weekend."
    prof_who = LinguisticEngine.match_cobuild_grammar_profile(
        "[NP], who + [VP]",
        s_who,
        category="Cohesion & Framing",
    )
    imit_who, _ = LinguisticEngine._select_profile_variant(
        prof_who, s_who, s_who, set(), set(), formula="[NP], who + [VP]"
    )
    assert ", who " in imit_who.lower(), imit_who
    assert ", which " not in imit_who.lower(), imit_who


def test_pattern_id_deterministic_profile_routing_immune_to_quote_crosstalk():
    """Passing pattern_id must deterministically select profile_key regardless of adversarial quote/formula prose."""
    adversarial_quote = "Although he spoke as though despite everything, which made them leave."
    expected = {
        "manner_analogy_as_if": "manner_similarity_clause",
        "fronted_negative_inversion": "fronted_negative_inversion",
        "inverted_conditional_subjunctive": "inverted_conditional_subjunctive",
        "antithesis_not_but": "antithesis_parallelism",
        "with_compound_construction": "with_absolute_adjunct",
        "absolute_construction": "absolute_construction",
        "nonfinite_participial_adjunct": "participial_adjunct",
    }
    for pat_id, expected_pkey in expected.items():
        prof = LinguisticEngine.match_cobuild_grammar_profile(
            "unrelated formula",
            adversarial_quote,
            category="Information Packaging",
            pattern_id=pat_id,
        )
        assert prof.get("profile_key") == expected_pkey, (pat_id, prof.get("profile_key"))


def test_mine_grammar_skeletons_preserves_pattern_id_and_blocks_cleft_hijack():
    sent = (
        "If we glimpse the unutterable, it is unwise to try to utter it, "
        "nor should we seek to invest with significance that which we cannot grasp."
    )
    sks = LinguisticEngine.mine_grammar_skeletons({"S-1": sent}, cefr_band="C1")
    pids = {s.get("pattern_id") for s in sks}
    assert "fronted_negative_inversion" in pids, sks
    assert "evaluative_dummy_it_subject" in pids, sks

    prof_nor = LinguisticEngine.match_cobuild_grammar_profile(
        "Nor + [Aux/be] + [Subject] + [VP]",
        sent,
        category="Rhetoric & Emphasis",
        cefr_band="C1",
    )
    assert prof_nor.get("profile_key") != "cleft_focus", prof_nor
