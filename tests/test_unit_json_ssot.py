"""Regression tests for unit-level structured JSON Single Source of Truth (<Unit>_data.json)."""

import json
from types import SimpleNamespace

from librarian.linguistics import LinguisticEngine
from librarian.processor import WikiProcessor
from librarian.schemas import (
    GrammarExtraction,
    GrammarItem,
    VocabularyExtraction,
    VocabularyItem,
)


def test_save_extraction_persists_lossless_unit_json_and_renders_md(tmp_path):
    proc = WikiProcessor()
    proc.config = SimpleNamespace(wiki_content_path=tmp_path, project_root=tmp_path)
    proc._last_source_content = (
        "It seemed as though the committee would suggest that the team devise a new plan."
    )

    unit_dir = tmp_path / "Unit_SSOT"
    (unit_dir / "sources").mkdir(parents=True, exist_ok=True)
    (unit_dir / "sources" / "Unit_SSOT.md").write_text(
        proc._last_source_content, encoding="utf-8"
    )

    v_item = VocabularyItem(
        word="devise",
        definition="to plan or invent a new way of doing something",
        quoted_sentence="It seemed as though the committee would suggest that the team devise a new plan.",
        example_usage="Engineers must devise an efficient cooling mechanism.",
        design_audit="AUDIT: [S-1] -> [devise] -> [VERBATIM_CONFIRMED]",
    )
    setattr(v_item, "part_of_speech", "verb")
    setattr(v_item, "pattern", "devise a plan")

    g_item = GrammarItem(
        quote="It seemed as though the committee would suggest that the team devise a new plan.",
        pattern_formula="[S] + [VP] + as if/as though + [Clause]",
        pedagogical_function="Frames counterfactual analogy.",
        design_audit="AUDIT: [S-1] -> [manner_analogy_as_if] -> [VERBATIM_CONFIRMED]",
        imitation_example="He spoke as though he knew every detail.",
        common_mistakes="Grammar Warning: replacing as though with like.",
    )
    setattr(g_item, "profile_id", "manner_similarity_clause")
    setattr(g_item, "syntax_topic", "Manner & Similarity Clauses (as if / as though)")
    setattr(g_item, "category", "Logic & Stance")

    v_saved = proc._save_extraction_results(
        VocabularyExtraction(title="Unit SSOT Vocabulary", vocabulary=[v_item]),
        "Unit_SSOT.md",
        category_override="vocabulary",
    )
    g_saved = proc._save_extraction_results(
        GrammarExtraction(title="Unit SSOT Grammar", grammar_patterns=[g_item]),
        "Unit_SSOT.md",
        category_override="grammar",
    )

    json_path = unit_dir / "extractions" / "Unit_SSOT_data.json"
    assert json_path.exists()
    assert str(json_path) in v_saved
    assert str(json_path) in g_saved
    assert (unit_dir / "extractions" / "Unit_SSOT_vocabulary.md").exists()
    assert (unit_dir / "extractions" / "Unit_SSOT_grammar.md").exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["vocabulary"][0]["word"] == "devise"
    assert payload["vocabulary"][0]["part_of_speech"] == "verb"
    assert payload["vocabulary"][0]["pattern"] == "devise a plan"
    assert payload["grammar"][0]["profile_id"] == "manner_similarity_clause"
    assert payload["grammar"][0]["syntax_topic"] == "Manner & Similarity Clauses (as if / as though)"


def test_load_wiki_data_prefers_unit_json_even_without_md_and_preserves_profile_id(
    tmp_path,
):
    proc = WikiProcessor()
    proc.config = SimpleNamespace(wiki_content_path=tmp_path, project_root=tmp_path)

    unit_dir = tmp_path / "Unit_JSON_Only"
    ext_dir = unit_dir / "extractions"
    ext_dir.mkdir(parents=True, exist_ok=True)

    data_json = {
        "schema_version": 1,
        "unit": "Unit_JSON_Only",
        "overall_cefr_level": "B2",
        "vocabulary": [
            {
                "word": "abolish",
                "part_of_speech": "verb",
                "definition": "to officially end a law, system, or institution",
                "quoted_sentence": "The reform sought to abolish outdated tariffs.",
                "example_usage": "Slavery was abolished in the US in 1865.",
            }
        ],
        "grammar": [
            {
                "syntax_topic": "Adversarial Unrelated Title",
                "pattern_formula": "[S] + [VP] + as if/as though + [Clause]",
                "pedagogical_function": "Analogy",
                "common_mistakes": "although despite comma splice",
                "profile_id": "manner_similarity_clause",
            }
        ],
    }
    (ext_dir / "Unit_JSON_Only_data.json").write_text(
        json.dumps(data_json, ensure_ascii=False), encoding="utf-8"
    )

    vocab_data = proc._load_wiki_data("Unit_JSON_Only", "vocabulary_quiz")
    assert vocab_data is not None
    assert vocab_data["cefr_level"] == "B2"
    assert isinstance(vocab_data["content"], list)
    assert vocab_data["content"][0]["word"] == "abolish"

    trans_data = proc._load_wiki_data("Unit_JSON_Only", "translation")
    assert trans_data is not None
    assert isinstance(trans_data["vocab_list"], list)
    assert isinstance(trans_data["grammar_list"], list)
    bps = LinguisticEngine.build_translation_micro_task_blueprints(
        trans_data["vocab_list"],
        trans_data["grammar_list"],
        target_count=1,
        cefr_level=trans_data["cefr_level"],
    )
    assert len(bps) == 1
    assert "Manner / Analogy Clause Trap" in bps[0]["flaw_type"]


def test_load_wiki_data_legacy_markdown_fallback_when_no_data_json(tmp_path):
    proc = WikiProcessor()
    proc.config = SimpleNamespace(wiki_content_path=tmp_path, project_root=tmp_path)

    unit_dir = tmp_path / "Legacy_Unit"
    ext_dir = unit_dir / "extractions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / "Legacy_Unit_vocabulary.md").write_text(
        "---\noverall_cefr_level: \"B1\"\n---\n\n## [[devise]] verb B1\n- **Definition**: to invent a plan\n",
        encoding="utf-8",
    )
    (ext_dir / "Legacy_Unit_grammar.md").write_text(
        "## [[Cleft Sentences & Rhetorical Focus]]\n- **Pattern Formula**: It + [be] + [Focal Element] + that/who + [S]\n",
        encoding="utf-8",
    )

    vocab_data = proc._load_wiki_data("Legacy_Unit", "vocabulary")
    assert vocab_data is not None
    assert vocab_data["cefr_level"] == "B1"
    assert isinstance(vocab_data["content"], str)

    trans_data = proc._load_wiki_data("Legacy_Unit", "translation")
    assert trans_data is not None
    assert trans_data["cefr_level"] == "B1"
    assert isinstance(trans_data["grammar_list"], str)
