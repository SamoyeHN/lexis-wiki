"""Tests for Pure Open Cloze Level-1 gate routing and Level-2 bypass in QuizGenerator."""

from pathlib import Path
from unittest.mock import PropertyMock, patch

from librarian.processor import WikiProcessor


def test_open_cloze_runs_l1_gate_and_bypasses_l2_vocab_auditor(tmp_path):
    """Pure Open Cloze (mode='open_cloze', options=[]) must run L1 audit_cloze_integrity
    and must NOT invoke ExpertAuditor.audit_quiz (which expects 4-option MCQ)."""
    unit_dir = tmp_path / "wiki" / "Sample_Unit"
    (unit_dir / "sources").mkdir(parents=True)
    (unit_dir / "extractions").mkdir(parents=True)
    (unit_dir / "handouts").mkdir(parents=True)

    passage = (
        "Although modern cities rely heavily on digital networks, many residents still struggle with "
        "everyday communication. Engineers have been working on new protocols for years, yet reliable "
        "access remains scarce in rural areas. Because infrastructure costs keep rising, local governments "
        "often turn to community partnerships to bridge the gap. In terms of long-term resilience, "
        "investment in local training makes a decisive difference. Ultimately, technology succeeds only "
        "when people themselves feel confident enough to use it."
    )
    (unit_dir / "sources" / "Sample_Unit.md").write_text(f"---\ntitle: Sample Unit\n---\n\n{passage}\n", encoding="utf-8")
    (unit_dir / "extractions" / "Sample_Unit_vocabulary.md").write_text("# Vocabulary\n", encoding="utf-8")
    (unit_dir / "extractions" / "Sample_Unit_grammar.md").write_text("# Grammar\n", encoding="utf-8")

    proc = WikiProcessor()
    orig_get = proc.config.get

    with patch.object(type(proc.config), "wiki_content_path", new_callable=PropertyMock, return_value=tmp_path / "wiki"), \
         patch.object(proc.config, "get", side_effect=lambda k, d=None: True if k == "enable_expert_audit" else orig_get(k, d)), \
         patch("librarian.expert_auditor.ExpertAuditor.audit_quiz") as mock_l2, \
         patch.object(proc, "audit_cloze_integrity", wraps=proc.audit_cloze_integrity) as mock_l1:
        out_path = proc.generate_quiz("Sample_Unit", count=5, template_name="cloze")

    assert Path(out_path).exists()
    assert mock_l1.call_count == 1
    assert mock_l2.call_count == 0

    import json, re
    html_text = Path(out_path).read_text(encoding="utf-8")
    m = re.search(r"const quizData = (.*?);\n", html_text)
    assert m is not None
    payload = json.loads(m.group(1))
    assert payload["mode"] == "open_cloze"
    assert len(payload["blanks"]) > 0
    for b in payload["blanks"]:
        marker = f"[{b['blank_index']}] ____"
        assert marker in payload["masked_passage"]
        assert any(marker in p for p in payload["paragraphs"])


def test_open_cloze_that_contraction_each_and_transition_guards():
    """Verify non-relative 'that' never accepts 'which', contractions are never half-blanked,
    singular 'each' accepts 'every', and discourse transitions outrank relative pronouns."""
    from librarian.linguistics import LinguisticEngine as LE

    nlp = LE.get_spacy()

    # 1. Demonstrative 'that', complementizer 'that', and contraction "That's"
    for s in (
        "The formula does not work, but that has not affected its popularity.",
        "The team finds that the majority of editors are male.",
        "That's mostly because the risk is lower.",
    ):
        doc = nlp(s)
        for tok in doc:
            if tok.text.lower() == "that":
                cand = LE._categorize_cloze_token(tok, 0, 1)
                if cand is not None:
                    assert "which" not in [a.lower() for a in cand.accepted_answers], (s, cand)

    # 2. Genuine restrictive relative 'that' still accepts 'which'
    rel_doc = nlp("Most large animals that eat meat live in fragmented landscapes.")
    rel_that = next(t for t in rel_doc if t.text.lower() == "that")
    rel_cand = LE._categorize_cloze_token(rel_that, 0, 1)
    assert rel_cand is not None and rel_cand.category == "relative_pronoun"
    assert [a.lower() for a in rel_cand.accepted_answers] == ["that", "which"]

    # 3. Singular determiner 'each' accepts 'every'
    each_doc = nlp("There were more male editors at each level of seniority.")
    each_tok = next(t for t in each_doc if t.text.lower() == "each")
    each_cand = LE._categorize_cloze_token(each_tok, 0, 1)
    assert each_cand is not None
    assert [a.lower() for a in each_cand.accepted_answers] == ["each", "every"]

    # 4. Discourse transition priority >= relative_pronoun
    trans_doc = nlp("However, the team reached a different conclusion.")
    trans_tok = next(t for t in trans_doc if t.text.lower() == "however")
    trans_cand = LE._categorize_cloze_token(trans_tok, 0, 1)
    assert trans_cand is not None and trans_cand.category == "discourse_transition"
    assert trans_cand.priority_score > rel_cand.priority_score


def test_open_cloze_excludes_several_and_classifies_adverbial_when_and_antecedent():
    from librarian.linguistics import LinguisticEngine as LE

    passage = (
        "The first essential in elephant training is to assign to the animal a single mahout who will be entirely "
        "responsible for the job. Elephants like to have one master just as dogs do, and are capable of a "
        "considerable degree of personal affection. There are even stories of half-trained elephant calves who "
        "have refused to feed and pined to death when by some unavoidable circumstance they have been deprived of "
        "their own trainer. Such extreme cases must probably be taken with a grain of salt, but they do underline "
        "the general principle that the relationship between elephant and mahout is the key to successful training.\n\n"
        "The most economical age to capture an elephant for training is between fifteen and twenty years, for it is "
        "then almost ready to undertake heavy work and can begin to earn its keep straight away. But animals of "
        "this age do not easily become subservient to man, and a very firm hand must be employed in the early "
        "stages. The captive elephant, still roped to a tree, plunges and screams every time a man approaches, and "
        "for several days will probably refuse all food through anger and fear. Sometimes a tame elephant is "
        "tethered nearby to give the wild one confidence, and in most cases the captive gradually quietens down "
        "and begins to accept its food."
    )
    res = LE.build_discourse_cloze_assessment(passage, target_count=10)
    blanks = res.get("blanks") or []
    questions = res.get("questions") or []
    targets = [str(b.get("target_word") or "").lower() for b in blanks]

    # 1. Ambiguous plural quantifier 'several' must NOT be selected as an Open Cloze blank
    assert "several" not in targets

    # 2. Adverbial 'when' must be subordinating_conjunction, never relative_pronoun with 'by'
    when_qs = [q for q in questions if str(q.get("target_word") or "").lower() == "when"]
    assert len(when_qs) == 1
    assert when_qs[0]["category"] == "subordinating_conjunction"
    assert "with 'by'" not in str(when_qs[0].get("explanation") or "")
    when_blank = next(b for b in blanks if str(b.get("target_word") or "").lower() == "when")
    assert [a.lower() for a in when_blank.get("accepted_answers") or []] == ["when", "whenever"]

    # 3. Relative 'who' must refer to noun antecedent 'calves', never verb 'refused'
    who_qs = [q for q in questions if str(q.get("target_word") or "").lower() == "who"]
    assert len(who_qs) == 1
    assert "with 'calves'" in str(who_qs[0].get("explanation") or "")
    assert "with 'refused'" not in str(who_qs[0].get("explanation") or "")


def test_open_cloze_multifunction_equivalents_and_light_verb_pronoun_filter():
    from librarian.linguistics import LinguisticEngine as LE

    nlp = LE.get_spacy()

    # 1. Concessive degree 'however + adj/adv' must NOT receive 'nevertheless'/'nonetheless'
    c_doc = nlp("Disillusionment with the parents, however good and adequate they may be, is inevitable.")
    c_tok = next(t for t in c_doc if t.text.lower() == "however")
    c_cand = LE._categorize_cloze_token(c_tok, 0, 1)
    assert c_cand is not None
    assert c_cand.category == "subordinating_conjunction"
    assert [a.lower() for a in c_cand.accepted_answers] == ["however"]

    # Discourse transition 'However, ...' still receives nevertheless/nonetheless
    t_doc = nlp("However, the team disagreed.")
    t_tok = next(t for t in t_doc if t.text.lower() == "however")
    t_cand = LE._categorize_cloze_token(t_tok, 0, 1)
    assert t_cand is not None and t_cand.category == "discourse_transition"
    assert t_cand.accepted_answers == ["However", "Nevertheless", "Nonetheless"]

    # 2. Fronted-inversion / clause-final 'though' must NOT accept 'although'
    th_doc = nlp("Hard though he tried, he failed.")
    th_tok = next(t for t in th_doc if t.text.lower() == "though")
    th_cand = LE._categorize_cloze_token(th_tok, 0, 1)
    assert th_cand is not None
    assert [a.lower() for a in th_cand.accepted_answers] == ["though"]

    # 3. Cleft/negated/prepositional 'because' must NOT accept 'since'/'as'
    for s in ("It is because she worked hard.", "She left not because of the rain."):
        b_doc = nlp(s)
        b_tok = next(t for t in b_doc if t.text.lower() == "because")
        b_cand = LE._categorize_cloze_token(b_tok, 0, 1)
        if b_cand is not None:
            assert [a.lower() for a in b_cand.accepted_answers] == ["because"], (s, b_cand)

    # 4. Fixed phrase 'Thus far' must NOT accept 'Therefore'/'Consequently'
    tf_doc = nlp("Thus far, results are positive.")
    tf_tok = next(t for t in tf_doc if t.text.lower() == "thus")
    tf_cand = LE._categorize_cloze_token(tf_tok, 0, 1)
    assert tf_cand is not None
    assert tf_cand.accepted_answers == ["Thus"]

    # 5. Light verb with pronoun object ('brought this on themselves') must not extract head_context='this'
    lv_doc = nlp("Parents seldom realize that they have brought this on themselves.")
    lv_tok = next(t for t in lv_doc if t.text.lower() == "brought")
    lv_cand = LE._categorize_cloze_token(lv_tok, 0, 1)
    assert lv_cand is None or lv_cand.head_context.lower() != "this"
