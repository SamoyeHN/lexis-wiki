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
