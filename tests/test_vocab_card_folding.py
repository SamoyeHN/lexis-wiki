"""Tests for sense-locked vocab card enrichment (IPA, Grammar Box, Word Family) and HTML folding."""

from librarian.exporter_core.markdown_renderer import render_markdown_to_standalone_html
from librarian.glossary_ledger import GlossaryLedger
from librarian.linguistics import LinguisticEngine


def test_vocab_card_enrichment_ipa_sense_locked_grammar_box_and_word_family():
    # 1. 'make' produce sense (sense 0) -> gets GRAMMAR: Comparison (be made of / from) + IPA
    e_make_produce = LinguisticEngine.get_vocab_card_enrichment(
        word="make",
        pos="verb",
        definition="to produce something, for example by putting the different parts of it together",
        quote="The table is made of wood.",
    )
    assert e_make_produce["ipa"].startswith("/") and e_make_produce["ipa"].endswith("/")
    assert "be made of" in e_make_produce["grammar_box_note"].lower()
    assert "be made from" in e_make_produce["grammar_box_note"].lower()

    # 2. 'make' do sense (sense 1) -> must NOT get GRAMMAR: Comparison
    e_make_do = LinguisticEngine.get_vocab_card_enrichment(
        word="make",
        pos="verb",
        definition="used with some nouns to say that someone does something",
        quote="Don't make a mistake on the form.",
    )
    assert "be made of" not in e_make_do["grammar_box_note"].lower()

    # 3. 'corporate' -> word_family is populated in legacy LDOCE6; OALD 10 omits it
    e_corp = LinguisticEngine.get_vocab_card_enrichment(
        word="corporate",
        pos="adjective",
        definition="shared by or involving all the members of a group",
        quote="Corporate responsibility is essential.",
    )
    if e_corp.get("word_family"):
        assert "corporation" in e_corp["word_family"].lower()


def test_glossary_ledger_parses_heading_with_inline_ipa():
    md = """---
title: "Unit"
---

## [[obituary]] noun B2 `[countable]` /əˈbɪtʃuəri/
- **Definition**: an article in a newspaper about the life of someone who has just died
- **Example Usage**: I spotted Stephenson's name in the obituary column.
"""
    ledger = GlossaryLedger.__new__(GlossaryLedger)
    items = ledger._parse_vocabulary_markdown(md)
    assert len(items) == 1
    assert items[0]["lemma"] == "obituary"
    assert items[0]["pos"] == "noun"
    assert items[0]["cefr"] == "B2"


def test_markdown_renderer_folds_grammar_thesaurus_and_word_family_for_vocabulary():
    md = """---
title: "Book 1 Unit 5"
overall_cefr_level: "B1"
item_count: 1
---

# Vocabulary: Book 1 Unit 5

## [[cause]] noun B1 `[countable]` /kɔːz/
- **Definition**: a person, event, or thing that makes something happen
- **Quoted Sentence**: What is the cause of global warming?
- **Example Usage**: Smoking is a major cause of lung cancer.
- **Grammar & Usage**:
    **GRAMMAR: Comparison**
    **cause** — *Smoking is a major cause of lung cancer.*
- **Thesaurus Note**:
    **reason** a fact that explains why something happens
- **Word Family**: noun: cause | verb: cause
"""
    html_out = render_markdown_to_standalone_html(md, category="vocabulary")
    assert '<span class="lex-ipa">/kɔːz/</span>' in html_out
    assert '<span class="lex-pill lex-pill-pos">noun</span>' in html_out
    assert '<span class="lex-pill lex-pill-cefr">B1</span>' in html_out
    assert '<details class="lex-fold lex-fold-grammar">' in html_out
    assert '<details class="lex-fold lex-fold-thesaurus">' in html_out
    assert '<details class="lex-fold lex-fold-family">' in html_out
    assert "lex-fold-toggle-all" in html_out
    # Default collapsed (no 'open' attribute on <details>)
    assert "<details class=" in html_out and "<details open" not in html_out


def test_sanitize_source_markdown_separates_syllabus_and_cleans_spacy_noise():
    raw = (
        "---\n"
        'title: "Unit 5"\n'
        "---\n"
        "The \ufb01rst di\ufb00erent envi\u00adron\u200bment warming\u00b9 affects climate[1].\n"
        "## Syllabus Vocabulary\n"
        "do one\u2019s part\n"
    )
    cleaned = LinguisticEngine.sanitize_source_markdown(raw)
    assert "first different environment warming affects climate." in cleaned
    assert "\n\n## Syllabus Vocabulary\n" in cleaned
    assert "do one's part" in cleaned


def test_export_source_strips_markdown_syllabus_section(tmp_path):
    from pathlib import Path
    import pytest
    from librarian.config import config
    from librarian.exporter import export_unit_to_directory

    if not (Path(config.project_root) / "wiki" / "Book_1_Unit_5_Passage_A").exists():
        pytest.skip("Local wiki unit not present")
    res = export_unit_to_directory("Book_1_Unit_5_Passage_A", custom_target_dir=tmp_path)
    assert res["success"]
    src_html = (Path(res["export_path"]) / "extractions" / "Book_1_Unit_5_Passage_A_source.html").read_text(encoding="utf-8")
    assert "Syllabus Vocabulary" not in src_html
    assert "Facing the Global Climate" in src_html
