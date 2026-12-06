import pytest
import spacy
from librarian.grammar_patterns import GrammarPatternEngine, DECLARATIVE_GRAMMAR_PATTERNS


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


@pytest.fixture(scope="module")
def engine(nlp):
    return GrammarPatternEngine.get_engine(nlp)


def test_declarative_grammar_patterns_integrity():
    """Verify that all patterns have required fields and valid schema."""
    assert len(DECLARATIVE_GRAMMAR_PATTERNS) >= 10
    valid_categories = {
        "Rhetoric & Emphasis",
        "Logic & Stance",
        "Cohesion & Framing",
        "Information Packaging"
    }
    for pat in DECLARATIVE_GRAMMAR_PATTERNS:
        assert "id" in pat
        assert pat["category"] in valid_categories
        assert "priority" in pat and isinstance(pat["priority"], int)
        assert "formula" in pat
        assert len(pat["tree_patterns"]) >= 1


def test_match_cleft_sentence(nlp, engine):
    """Test accurate detection of It-cleft sentences."""
    sent = "It was in the library that John found the ancient manuscript."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "cleft_it_be_relcl" for m in matches)
    top_match = next(m for m in matches if m["pattern_id"] == "cleft_it_be_relcl")
    assert top_match["category"] == "Rhetoric & Emphasis"


def test_match_fronted_inversion(nlp, engine):
    """Test detection of negative adverb fronted inversion."""
    sent = "Never had he witnessed such an extraordinary spectacle."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "fronted_negative_inversion" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "fronted_negative_inversion")
    assert match["category"] == "Rhetoric & Emphasis"


def test_match_concessive_clause(nlp, engine):
    """Test detection of concessive subordinate clauses."""
    sent = "Although the experiment faced severe technical obstacles, the research team persevered."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "concession_clausal" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "concession_clausal")
    assert match["category"] == "Logic & Stance"


def test_match_conditional_clause(nlp, engine):
    """Test detection of conditional subordinate clauses."""
    sent = "If the temperature drops below zero, the water in the pipes will freeze."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "conditional_clausal" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "conditional_clausal")
    assert match["category"] == "Logic & Stance"


def test_match_propositional_encapsulation(nlp, engine):
    """Test detection of ', which + interpretive verb + that' framing."""
    sent = "The unemployment rate dropped significantly, which suggests that the economic reform is taking effect."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "propositional_encapsulation_which" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "propositional_encapsulation_which")
    assert match["category"] == "Cohesion & Framing"


def test_match_complex_transitive(nlp, engine):
    """Test detection of complex transitive structure (make/find/keep + obj + adj)."""
    sent = "The experienced teacher easily made the restless classroom quiet."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "complex_transitive_adj_complement" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "complex_transitive_adj_complement")
    assert match["category"] == "Information Packaging"


def test_match_nonfinite_participial_adjunct(nlp, engine):
    """Test detection of non-finite participial adjuncts."""
    sent = "Arriving at the summit before dawn, the hikers watched the sunrise in complete silence."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "nonfinite_participial_adjunct" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "nonfinite_participial_adjunct")
    assert match["category"] == "Information Packaging"


def test_match_inverted_conditional(nlp, engine):
    """Test detection of inverted conditionals (Had/Were/Should)."""
    sent = "Had I known about the changes earlier, I would have planned differently."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "inverted_conditional_subjunctive" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "inverted_conditional_subjunctive")
    assert match["category"] == "Logic & Stance"
    assert "Had" in match["formula"]


def test_match_with_compound_construction(nlp, engine):
    """Test detection of with + NP + participle construction."""
    sent = "With so many projects pending, the manager worked late into the night."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "with_compound_construction" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "with_compound_construction")
    assert match["category"] == "Information Packaging"


def test_match_absolute_construction(nlp, engine):
    """Test detection of nominative absolute construction."""
    sent = "Weather permitting, we will set out at dawn tomorrow."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "absolute_construction" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "absolute_construction")
    assert match["category"] == "Information Packaging"


def test_fronted_inversion_does_not_match_normal_negation(nlp, engine):
    """Ensure fronted_negative_inversion does not trigger on normal subject-verb-not sentences."""
    sent = "Similarly, if a friend sends you a photo of himself, you won't find it too cool."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert not any(m["pattern_id"] == "fronted_negative_inversion" for m in matches)


def test_match_causal_clause(nlp, engine):
    """Test detection of causal subordinate clauses (because/since/as)."""
    sent = "Because the preliminary data contained anomalies, the research team postponed publication."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "causal_clausal" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "causal_clausal")
    assert match["category"] == "Logic & Stance"


def test_match_inanimate_subject_packaging(nlp, engine):
    """Test detection of inanimate subject propositional packaging."""
    sent = "The five-year longitudinal study demonstrates that regular exercise significantly reduces cardiovascular risks."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "inanimate_subject_packaging" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "inanimate_subject_packaging")
    assert match["category"] == "Information Packaging"


def test_match_inanimate_causation_enablement(nlp, engine):
    """Test detection of inanimate subject causation and enablement."""
    sent = "The high resolution of the new sensor enables physicians to detect minute lesions at an early stage."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "inanimate_causation_enablement" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "inanimate_causation_enablement")
    assert match["category"] == "Information Packaging"


def test_match_parataxis_verb_stacking(nlp, engine):
    """Test detection of parataxis verb-stacking counter-pattern (hierarchical participial subordination)."""
    sent = "Entering the laboratory, the researchers sanitized their equipment and commenced the experiment."
    doc = nlp(sent)
    matches = engine.match_sentence(doc)
    assert any(m["pattern_id"] == "parataxis_verb_stacking" for m in matches)
    match = next(m for m in matches if m["pattern_id"] == "parataxis_verb_stacking")
    assert match["category"] == "Information Packaging"


def test_shell_noun_complement_precision_and_recall(nlp, engine):
    """Shell noun complements must accept true appositive clauses and reject relative/cleft/conjunction FPs."""
    true_positives = [
        "The idea that modern art can only be seen in museums is mistaken.",
        "Acting on the contention that facts are sacred, reporters publish details.",
        "There is no doubt that she would have won.",
    ]
    for sent in true_positives:
        matches = engine.match_sentence(nlp(sent))
        assert any(m["pattern_id"] == "shell_noun_complement" for m in matches), f"Missed TP: {sent}"

    true_negatives = [
        "One of the things that fascinates us most about cats is sleep.",
        "From this the captain was able to piece together all the information that had come to light.",
        "The sorry-looking, blackened figure that emerged admitted everything.",
        "An unexpected discovery that lures people down to the earth.",
        "Modern industry is based on low cost, in order that an individual may profit.",
        "It is only by chance that we met.",
    ]
    for sent in true_negatives:
        matches = engine.match_sentence(nlp(sent))
        assert not any(m["pattern_id"] == "shell_noun_complement" for m in matches), f"False positive: {sent}"

    from librarian.linguistics import LinguisticEngine
    if not LinguisticEngine._is_ldoce_disabled():
        pedlex_only_neg = "The captain learnt from the letter that the name of the lost ship was the Karen."
        matches = engine.match_sentence(nlp(pedlex_only_neg))
        assert not any(m["pattern_id"] == "shell_noun_complement" for m in matches)


def test_match_mandative_subjunctive(nlp, engine):
    """Test BBI-backed mandative subjunctive detection across verb/noun/adj triggers and indicative rejection."""
    true_positives = [
        "He may gently reprimand an official or even suggest to parliament that a law be altered.",
        "He always insisted that it should be written out in full.",
        "The committee demanded that the director resign immediately.",
        "The committee demanded that the report not be released.",
        "There is a requirement that every candidate submit two references.",
        "It is essential that the patient be monitored closely.",
    ]
    for sent in true_positives:
        matches = engine.match_sentence(nlp(sent))
        assert any(m["pattern_id"] == "mandative_subjunctive" for m in matches), f"Missed subjunctive: {sent}"

    true_negatives = [
        "The evidence suggests that the reform is taking effect.",
        "She insisted that she was completely innocent.",
        "Studies suggest that people eat too much sugar.",
        "He insisted that he would attend the meeting.",
    ]
    for sent in true_negatives:
        matches = engine.match_sentence(nlp(sent))
        assert not any(m["pattern_id"] == "mandative_subjunctive" for m in matches), f"False positive: {sent}"


def test_complex_transitive_bbi_nm_recall(nlp, engine):
    """BBI N/M verbs beyond the core 6 should match complex_transitive_adj_complement when PedLex is enabled."""
    from librarian.linguistics import LinguisticEngine
    if LinguisticEngine._is_ldoce_disabled():
        pytest.skip("PedLex BBI valency disabled")
    bbi_sentences = [
        ("We deemed it necessary to make sure all children share the knowledge.", "deem"),
        ("As soon as he does so, a porpoise knocks him flat.", "knock"),
        ("They named it Angouleme.", "name"),
    ]
    for sent, expected_verb in bbi_sentences:
        matches = engine.match_sentence(nlp(sent))
        ct = [m for m in matches if m["pattern_id"] == "complex_transitive_adj_complement"]
        assert ct, f"Missed BBI N/M complex transitive: {sent}"
        assert expected_verb in ct[0]["formula"]


def test_grammar_four_precision_fixes(nlp, engine):
    """Verify precision fixes for causative_bare_infinitive, as_as, inanimate_subject_packaging, and absolute."""
    cases = [
        ("causative_bare_infinitive", "They let the current carry them to the other side.", True),
        ("causative_bare_infinitive", "This deeply shocks them and makes them resolve to change.", True),
        ("causative_bare_infinitive", "The lorry driver had to sweep up hundreds of broken bottles.", False),
        ("causative_bare_infinitive", "For once, Harry had to admit defeat.", False),
        ("causative_bare_infinitive", "Young men who have reason to fear that they will be killed may feel bitter.", False),
        ("correlative_comparative_as_as", "Some of them were as big as marbles.", True),
        ("correlative_comparative_as_as", "Moreover, as soon as new knowledge is acquired, it is turned to practical account.", False),
        ("inanimate_subject_packaging", "Other experiments showed that her knees had a similar sensitivity.", True),
        ("inanimate_subject_packaging", "The contents of the chest proved them wrong.", False),
        ("inanimate_subject_packaging", "This result merely confirms earlier studies.", False),
        ("absolute_construction", "Apart from an interesting-looking carved dagger, the box was full of crockery, much of it broken.", True),
        ("absolute_construction", "Small boats loaded with wares sped to the great liner.", False),
    ]
    for pid, sent, should_match in cases:
        matches = engine.match_sentence(nlp(sent))
        matched = any(m["pattern_id"] == pid for m in matches)
        assert matched is should_match, f"{pid} expected {should_match} on: {sent}"


def test_nce_textbook_five_grammar_upgrades(nlp, engine):
    """Verify Only/Neither inversions, No matter concession, purpose_clausal, manner_analogy_as_if, and too...to."""
    cases = [
        ("fronted_negative_inversion", "Only when he saw the policeman did he realize they had gone.", True),
        ("fronted_negative_inversion", "Neither was I surprised when the train stopped at Widley.", True),
        ("fronted_negative_inversion", "Neither John nor Mary attended the meeting.", False),
        ("concession_clausal", "No matter how hard I tried, it was impossible to fill this pen.", True),
        ("purpose_clausal", "It had been purchased by a local authority so that a pie could be baked.", True),
        ("purpose_clausal", "Modern industry is based on low cost, in order that an individual may profit.", True),
        ("manner_analogy_as_if", "It looked as if there would be an exciting race across the Channel.", True),
        ("manner_analogy_as_if", "He acted as though nothing had happened.", True),
        ("degree_result_too_to", "Alf was too embarrassed to say anything to his wife.", True),
        ("degree_result_too_to", "The box was too heavy for him to lift.", True),
        ("degree_result_too_to", "Too many people arrived at the station.", False),
    ]
    for pid, sent, should_match in cases:
        matches = engine.match_sentence(nlp(sent))
        matched = any(m["pattern_id"] == pid for m in matches)
        assert matched is should_match, f"{pid} expected {should_match} on: {sent}"


def test_causative_bare_infinitive_bbi_i_code(nlp, engine):
    """BBI I-code perception/causative verbs should match bare infinitives and reject finite that-clauses."""
    from librarian.linguistics import LinguisticEngine
    if LinguisticEngine._is_ldoce_disabled():
        pytest.skip("PedLex BBI valency disabled")
    tp = [
        ("One winter we watched the river creep up the lower meadows.", "watch"),
        ("She heard the door slam behind her.", "hear"),
        ("We saw the train leave the station.", "see"),
    ]
    for sent, expected_v in tp:
        matches = [m for m in engine.match_sentence(nlp(sent)) if m["pattern_id"] == "causative_bare_infinitive"]
        assert matches, f"Missed BBI I-code bare infinitive: {sent}"
        assert expected_v in matches[0]["formula"]

    tn = [
        "She knew that it must be the baker.",
        "He saw that the train would leave soon.",
    ]
    for sent in tn:
        matches = [m for m in engine.match_sentence(nlp(sent)) if m["pattern_id"] == "causative_bare_infinitive"]
        assert not matches, f"False positive on finite clause: {sent}"


def test_match_preparatory_object_it_clause(nlp, engine):
    """Verify preparatory object 'it' extraposition (see to it that, take it for granted, owe it, appreciate it)."""
    tp = [
        ("Please see to it that the doors are locked before you leave.", "see to it + that"),
        ("You can rely on it that he will keep his promise.", "rely on it + that"),
        ("We take it for granted that clean water is always available.", "take it for granted + that"),
        ("I owe it to my teacher that I passed the exam.", "owe it to [sb] + that"),
        ("I would appreciate it if you could reply promptly.", "appreciate it + if"),
        ("She hates it when people interrupt her.", "hate it + when"),
    ]
    for sent, expected_frag in tp:
        matches = [m for m in engine.match_sentence(nlp(sent)) if m["pattern_id"] == "preparatory_object_it_clause"]
        assert matches, f"Missed preparatory_object_it_clause: {sent}"
        assert matches[0]["category"] == "Information Packaging"
        assert expected_frag in matches[0]["formula"]

    tn = [
        "He bought it when he visited Paris.",
        "They fixed it so that it would work.",
    ]
    for sent in tn:
        matches = [m for m in engine.match_sentence(nlp(sent)) if m["pattern_id"] == "preparatory_object_it_clause"]
        assert not matches, f"False positive on referential it: {sent}"


def test_cleft_rejects_it_seems_and_matches_the_the_comparative(nlp, engine):
    """It seems that... must never be misclassified as cleft, and The ..., the ... proportional comparatives match."""
    from librarian.linguistics import LinguisticEngine as LE

    sent_nce09 = "It seems that the further cats fall, the less they are likely to injure themselves."
    matches = engine.match_sentence(nlp(sent_nce09))
    pids = {m["pattern_id"] for m in matches}
    assert "cleft_it_be_relcl" not in pids
    assert "correlative_comparative_the_the" in pids
    assert LE.generate_cobuild_formula(sent_nce09, category="Rhetoric & Emphasis") != "It + [be] + [Focal Element] + that/who + [Clause]"
    assert LE.classify_grammar_dependency("It seems that he was right.") != "Rhetoric & Emphasis"

    assert any(
        m["pattern_id"] == "correlative_comparative_the_the"
        for m in engine.match_sentence(nlp("The more you practice, the better you become."))
    )
    assert not any(
        m["pattern_id"] == "correlative_comparative_the_the"
        for m in engine.match_sentence(nlp("The more expensive kind of antique shop is usually quiet."))
    )



