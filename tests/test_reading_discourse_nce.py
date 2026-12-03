import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.quiz_reading_models import DiscourseRelationType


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
