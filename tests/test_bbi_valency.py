from pathlib import Path
import pytest

from librarian.linguistics import LinguisticEngine


def test_bbi_valency_lookup_and_disabled_fallback(monkeypatch):
    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        pytest.skip("pedlex.db not present")

    LinguisticEngine._bbi_valency_cache.clear()

    sug = LinguisticEngine.get_bbi_valency("suggest", "verb")
    assert sug is not None
    for code in ("B", "G", "K", "L", "L_subj", "Q"):
        assert code in sug["verb_codes"]

    av = LinguisticEngine.get_bbi_valency("avoid", "verb")
    assert av is not None
    assert "G" in av["verb_codes"]

    ins = LinguisticEngine.get_bbi_valency("insist", "verb")
    assert ins is not None
    assert "D" in ins["verb_codes"]
    assert "L" in ins["verb_codes"]
    assert "on" in ins["prep_patterns"]

    raid = LinguisticEngine.get_bbi_valency("raid", "noun")
    assert raid is not None
    assert "carry out" in raid["verb_collocs"]
    assert "conduct" in raid["verb_collocs"]
    assert "on" in raid["prep_patterns"]
    assert "into" in raid["prep_patterns"]

    hard = LinguisticEngine.get_bbi_valency("hard", "adjective")
    assert hard is not None
    assert "cannot_stand_alone" in hard["comp_patterns"]
    assert "to_inf" in hard["comp_patterns"]

    # Graceful None fallback when DISABLE_PEDLEX=1
    monkeypatch.setenv("DISABLE_PEDLEX", "1")
    LinguisticEngine._bbi_valency_cache.clear()
    assert LinguisticEngine.get_bbi_valency("suggest", "verb") is None
    LinguisticEngine._bbi_valency_cache.clear()
